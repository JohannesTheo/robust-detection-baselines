import io
import os.path as osp
import copy
import tempfile
import logging
from pathlib import Path
from collections import OrderedDict
from typing import Dict, List, Optional, Sequence, Tuple
from contextlib import redirect_stdout

import torch
import numpy as np
from pycocotools.coco import COCO
from boundary_iou.utils import mask_to_boundary
from boundary_iou.utils.boundary_utils import coco_add_boundaries_and_save_as_annotation_file
from tidecv import TIDE

from mmdet.registry import METRICS
from mmdet.evaluation.metrics import CocoMetric
from mmdet.structures.mask import encode_mask_results
from mmengine.evaluator import BaseMetric
from mmengine.fileio import dump
from mmengine.logging import MMLogger, print_log
from mmengine.dist import is_main_process, barrier, collect_results, broadcast_object_list
from mmengine.fileio import dump
from mmengine.evaluator.metric import _to_cpu

from .utils import coco_eval, tide_eval, tide_summary


@METRICS.register_module()
class CocoMetric_RDB(BaseMetric):

    default_prefix: Optional[str] = 'CocoMetric_RDB'
    def __init__(self,
                 data_root: str,
                 ann_files: dict,
                 metrics: dict = None,
                 tide: dict = None,
                 format_only: bool = False,
                 outfile_prefix: Optional[str] = None,
                 file_client_args: dict = None,
                 backend_args: dict = None,
                 collect_device: str = 'cpu',
                 prefix: Optional[str] = None,
                 use_mp_eval: bool = True):
        super().__init__(collect_device=collect_device, prefix=prefix)

        self.data_root = data_root
        self.allowed_metrics = ['bbox', 'segm', 'boundary']
        self.metrics = metrics if metrics is not None else {}
        self.tide = tide if tide is not None else {}

        # ensure all required annotations are present
        self._assert_ann_files_match(ann_files)
        self._assert_cat_ids_match(ann_files)
        self._ann_files = copy.deepcopy(ann_files)  # save to init cat_ids later
        self.cat_ids = None  # lazy init (needs self.dataset_meta which is set by ValLoop after Evaluator init)

        # expand annotation mappings (per iou_type) and prepare results structure
        self.ann_files = {}
        self.results = {}
        for dataset, anns in ann_files.items():

            # set some defaults if not defined explicitly
            if dataset not in self.metrics:
                self.metrics[dataset] = ['bbox']

            if dataset not in self.tide:
                self.tide[dataset] = False

            # if the dataset has only one dataloader, make it a fake subset so things get easier later on
            # e.g. {'ms-coco': { 'ms-coco': anns }}
            # e.g. {'coco-o':  { 'weather': anns, 'comic': anns, ...}}
            if isinstance(anns, list):
                anns = { dataset: anns }

            self.ann_files[dataset] = {}
            self.results[dataset] = {}
            for sub_dataset, sub_anns in anns.items():
                self.ann_files[dataset][sub_dataset] = self._expand_anns(sub_anns, self.metrics[dataset])
                self.results[dataset][sub_dataset] = []

            if dataset == 'nao':
                # get list of imIds that actually contain annotations (nao without ood-images)
                with redirect_stdout(io.StringIO()):
                    coco = COCO(self.ann_files[dataset]['nao'][0][1]['bbox'])
                imgIdsA = [a['image_id'] for a in coco.loadAnns(coco.getAnnIds())]
                imgIds = sorted(coco.getImgIds())
                imgIds = [i for i in imgIds if i in imgIdsA]
                self.nao_wo_imgIds = imgIds

        self.format_only = format_only
        if self.format_only:
            assert outfile_prefix is not None, (
                'outfile_prefix must not be None when format_only is True, '
                'otherwise the result files will be saved to a temp directory '
                'which will be cleaned up at the end.'
            )
            outfile_prefix = Path(outfile_prefix).expanduser().resolve()
            assert outfile_prefix.exists() and outfile_prefix.is_dir(), f"'{outfile_prefix}' does not exist or is not a directory!"
        else:
            assert outfile_prefix is None, "Only use 'outfile_prefix' for 'format_only=True'"

        self.outfile_prefix = outfile_prefix

        self.backend_args = backend_args
        if file_client_args is not None:
            raise RuntimeError(
                'The `file_client_args` is deprecated, '
                'please use `backend_args` instead, please refer to'
                'https://github.com/open-mmlab/mmdetection/blob/main/configs/_base_/datasets/coco_detection.py'  # noqa: E501
            )

        self.use_mp_eval = use_mp_eval
        # NOTE: workers will be set to a multiprocessing.pool.Pool by ValLoop_RDB.__init__ in _init_eval_workers()
        #       we have to do this hacky init so that train.py can gracefully shut down...
        self.workers = None
        self.num_workers = 0


    def _expand_anns(self, list_of_ann_files: List, iou_metrics: List):
        anns = []
        for ann_name, ann_file in list_of_ann_files:
            ann_map = {}
            for iou_type in iou_metrics:
                assert iou_type in self.allowed_metrics, f"Supported metrics are {self.allowed_metrics} but got: '{iou_type}'"

                a = (Path(self.data_root) / ann_file).expanduser().resolve()
                if iou_type == 'boundary':
                    ab = a.parent / (a.stem + '_b' + a.suffix)
                    if is_main_process():
                        if not Path(ab).exists():
                            coco_add_boundaries_and_save_as_annotation_file(a, stem_addon='_b')
                    barrier()
                    a = ab

                assert a.exists(), f"Annotation file {a} does not exist!"
                ann_map[iou_type] = str(a)
            anns.append((ann_name, ann_map))
        return anns


    def _assert_ann_files_match(self, ann_files: dict):
        # TODO: this can be done better, maybe refactor the whole datastes/extra_datasets/anns thing...
        potential_main_val_datasets = ['ms-coco', 'sama-coco', 'coco-rem']

        # coco-o requires ms-coco annotations
        if 'coco-o' in ann_files.keys():
            for d in potential_main_val_datasets:
                ann_names = [a[0] for a in ann_files[d]]
                assert 'ms-coco' in ann_names, f"Dataset 'coco-o' requires '{d}' to include 'ms-coco' anns, pls check cfg.val_evaluator.ann_files"

        # coco-c requires ms-coco, sama-coco and coco-rem annotations
        if 'coco-c' in ann_files.keys():
            anns_c = [a[0] for a in ann_files['coco-c']]
            anns_c.sort()
            for d in potential_main_val_datasets:
                ann_names = [a[0] for a in ann_files[d]]
                ann_names.sort()
                assert anns_c == ann_names, f"Dataset 'coco-c' requires same anns as: '{d}', pls check cfg.val_evaluator.ann_files"


    def _get_first_ann_file(self, ann_files: dict):
        dataset, anns = next(iter(ann_files.items()))
        if isinstance(anns, dict):
            sub_dataset, anns = next(iter(anns.items()))  # might be sub-dataset, e.g. coco-o
        else:
            sub_dataset = None
        ann_name, ann_file = anns[0]
        return dataset, sub_dataset, ann_name, ann_file


    def _assert_cat_ids_match(self, ann_files: dict):

        # first, load categories from the first annotation file
        dataset, sub_dataset, ann_name, ann_file = self._get_first_ann_file(ann_files)
        with redirect_stdout(io.StringIO()):
            cats = COCO((Path(self.data_root) / ann_file).expanduser().resolve()).cats

        # compare every annotation file with the first one to ensure they use the same cat_ids
        def _compare(name, cats, ann_files: dict):
            for dataset, anns in ann_files.items():
                if isinstance(anns, dict):
                    _compare(name, cats, anns)
                else:
                    for ann_name, ann_file in anns:
                        with redirect_stdout(io.StringIO()):
                            cats_ = COCO((Path(self.data_root) / ann_file).expanduser().resolve()).cats
                        assert cats == cats_, (
                            f"Category IDs of {name} and {dataset} ({ann_name}) do not match! "
                            f"We don't allow this right now. Please check the respective files in cfg.ann_files "
                            f"and compare their COCO(ann_file).cats dictionaries."
                            )
        name = f"{dataset}" + (f".{sub_dataset}" if sub_dataset is not None else "") + f" ({ann_name})"
        _compare(name, cats, ann_files)


    def _get_cat_ids(self, ann_files: dict):
        # NOTE: ValLoop ensures that all datasets have the same dataset_meta['classes']
        dataset, sub_dataset, ann_name, ann_file = self._get_first_ann_file(ann_files)
        with redirect_stdout(io.StringIO()):
            coco_api = COCO((Path(self.data_root) / ann_file).expanduser().resolve())
        cats = coco_api.getCatIds(catNms=self.dataset_meta['classes'])
        assert len(cats) == 80, f"Expected 80 categories but got {len(cats)}!"
        return cats


    def xyxy2xywh(self, bbox: np.ndarray):
        return CocoMetric.xyxy2xywh(self, bbox)


    def results2json(self,
                     dataset: str,
                     results: Sequence[dict],
                     outfile_prefix: str) -> dict:
        """
        Same as CocoMetric.results2json but also converts boundaries
        """
        bbox_json_results = []
        segm_json_results = [] if 'masks' in results[0] else None
        for idx, result in enumerate(results):
            image_id = result.get('img_id', idx)
            labels = result['labels']
            bboxes = result['bboxes']
            scores = result['scores']
            # bbox results
            for i, label in enumerate(labels):
                data = dict()
                data['image_id'] = image_id
                data['bbox'] = self.xyxy2xywh(bboxes[i])
                data['score'] = float(scores[i])
                data['category_id'] = self.cat_ids[label]
                bbox_json_results.append(data)

            if segm_json_results is None:
                continue

            # segm results
            masks = result['masks']
            mask_scores = result.get('mask_scores', scores)
            boundaries = result.get('boundaries', None)
            for i, label in enumerate(labels):
                data = dict()
                data['image_id'] = image_id
                data['bbox'] = self.xyxy2xywh(bboxes[i])
                data['score'] = float(mask_scores[i])
                data['category_id'] = self.cat_ids[label]
                if isinstance(masks[i]['counts'], bytes):
                    masks[i]['counts'] = masks[i]['counts'].decode()
                data['segmentation'] = masks[i]
                if boundaries is not None:
                    if isinstance(boundaries[i]['counts'], bytes):
                        boundaries[i]['counts'] = boundaries[i]['counts'].decode()
                    data['boundary'] = boundaries[i]
                segm_json_results.append(data)

        result_files = dict()
        result_files['bbox'] = f'{outfile_prefix}.bbox.json'
        result_files['proposal'] = f'{outfile_prefix}.bbox.json'
        dump(bbox_json_results, result_files['bbox'])

        if segm_json_results is not None:
            result_files['segm'] = f'{outfile_prefix}.segm.json'
            dump(segm_json_results, result_files['segm'])

            if 'boundary' in self.metrics[dataset]:
                result_files['boundary'] = f'{outfile_prefix}.segm.json'

        return result_files

    def _derive_single_bbox_xyxy(self, m: np.array):

            if m.size == 0:
                return np.array([], dtype=float)

            if np.sum(m) == 0:
                return np.array([0., 0., 0., 0.], dtype=float)

            y_indices, x_indices = m.nonzero()
            return np.array([x_indices.min(), y_indices.min(), x_indices.max(), y_indices.max()], dtype=float)

    def _derive_bbox_from_mask(self, mask_list: torch.Tensor):
            masks = mask_list.detach().cpu().numpy()
            return [self._derive_single_bbox_xyxy(m) for m in masks]

    def process(self, data_samples: Sequence[dict], dataset: str, sub_dataset=None, derive_bbox_from_mask=False) -> None:
        """
        Similar to CocoMetric.process but can add boundaries
        """
        sub_dataset = dataset if sub_dataset is None else sub_dataset
        for data_sample in data_samples:
            result = dict()
            pred = data_sample['pred_instances']
            result['img_id'] = data_sample['img_id']
            if derive_bbox_from_mask:
                # For models like SOLO which only predict mask segmentations
                result['bboxes'] = self._derive_bbox_from_mask(pred['masks'])
            else:
                result['bboxes'] = pred['bboxes'].cpu().numpy()
            result['scores'] = pred['scores'].cpu().numpy()
            result['labels'] = pred['labels'].cpu().numpy()
            # encode mask to RLE
            if 'masks' in pred:
                if isinstance(pred['masks'], torch.Tensor):
                    masks = pred['masks'].detach().cpu().numpy()
                    result['masks'] = encode_mask_results(masks)
                    if 'boundary' in self.metrics[dataset]:
                        boundaries = [mask_to_boundary(mask.astype(np.uint8)) for mask in masks]
                        result['boundaries'] = encode_mask_results(boundaries)
                else:
                    raise TypeError(f"pred['masks'] must be torch.Tensor but got {type(pred['masks'])}")

            # some detectors use different scores for bbox and mask
            if 'mask_scores' in pred:
                result['mask_scores'] = pred['mask_scores'].cpu().numpy()

            self.results[dataset][sub_dataset].append(result)


    def _print_eval_info(self, logger, dataset, results_dict, data_info=None):
        # datasets is the main dataset that is evaluated e.g. 'ms-coco', 'coco-o', 'nao' etc.
        # with _data_info, we show additional of subsets, e.g. with coco-c, -> coco-c.corruption.severity
        # ms-coco, sama-coco, coco-rem can have multiple annotations so we show info which ann files are used
        _data_info = f"{dataset}"
        if data_info is not None:
            _data_info = f"{_data_info}.{data_info}"
        if dataset in ['ms-coco', 'sama-coco', 'coco-rem', 'coco-c', 'train']:
            ann_info = f" annotations: {[e for e, a in self.ann_files[dataset][list(results_dict.keys())[0]]]}"
        else:
            ann_info = ''
        logger.info(f"Evaluating Results ({_data_info}) - metrics: {self.metrics[dataset]} tide: {self.tide[dataset]}{ann_info}")


    def compute_metrics(self, dataset, results_dict: dict, data_info=None) -> Dict[str, float]:
        logger: MMLogger = MMLogger.get_current_instance()
        self._print_eval_info(logger, dataset, results_dict, data_info)

        # split gt and prediction list
        result_files_per_sub_dataset = {}
        tmp_dir = None
        for sub_dataset, results in results_dict.items():
            out_name = f"{sub_dataset}" if sub_dataset == dataset else f"{dataset}_{sub_dataset}"
            if self.outfile_prefix is None:
                if tmp_dir is None:
                    tmp_dir = tempfile.TemporaryDirectory()
                outfile_prefix = osp.join(tmp_dir.name, f'{out_name}_results')
            else:
                outfile_prefix = self.outfile_prefix / f'{out_name}_results'

            # required to map model outputs to coco categories
            if self.cat_ids is None:
                self.cat_ids = self._get_cat_ids(self._ann_files)

            # convert predictions to coco format and dump to json file
            result_files_per_sub_dataset[sub_dataset] = self.results2json(dataset, results, outfile_prefix)

        eval_results = OrderedDict()
        if self.format_only:
            logger.info(f'Results are saved in {osp.dirname(outfile_prefix)}')
            for k,v in result_files_per_sub_dataset.items():
                logger.info(f"Detection results for '{k}':")
                for _k, _v in v.items():
                    logger.info(f"{_k:<9}: {_v}")
            return { dataset: {} }

        metrics = []
        def collect(m: Tuple[str, str, str, str, dict]):  # (dataset, eval_name, iou_type, type, summary)
            metrics.append(m)

        eval_jobs = []
        for sub_dataset, result_files in result_files_per_sub_dataset.items():
            for eval_name, ann_files in self.ann_files[dataset][sub_dataset]:
                for iou_type in self.metrics[dataset]:
                    eval_jobs.append((coco_eval, (sub_dataset, eval_name, ann_files[iou_type], result_files[iou_type], iou_type), collect))

                    if sub_dataset == 'nao':
                        eval_jobs.append((coco_eval,
                                          (sub_dataset, 'nao-wo', ann_files[iou_type], result_files[iou_type],
                                           iou_type, self.nao_wo_imgIds),
                                          collect))

                    if self.tide[dataset]:
                        for t in TIDE.COCO_THRESHOLDS:
                            eval_jobs.append((tide_eval, (sub_dataset, eval_name, ann_files[iou_type], result_files[iou_type], iou_type, t), collect))

                            if sub_dataset == 'nao':
                                eval_jobs.append((tide_eval,
                                                  (sub_dataset, 'nao-wo', ann_files[iou_type], result_files[iou_type],
                                                   iou_type, t, self.nao_wo_imgIds),
                                                  collect))

        if self.use_mp_eval:
            logger.info(f"Starting {len(eval_jobs)} eval jobs on {self.num_workers} workers.")
            processes = []
            for job in eval_jobs:
                eval_fn, args, collect_fn = job
                processes.append(self.workers.apply_async(eval_fn, args, callback=collect_fn))
            for p in processes:
                p.get()
        else:
            for job in eval_jobs:
                eval_fn, args, collect_fn = job
                iou_setting = f"'{args[4]}'" if eval_fn == coco_eval else args[4:6]
                logger.info(f"Evaluating dataset: '{args[0]}' annotations: '{args[1]}' - {str(eval_fn.__name__)}: {iou_setting}")
                metrics.append(eval_fn(*args, verbose=True))

        # do a little sanity check
        assert len(metrics) == len(eval_jobs), f"Started {len(eval_jobs)} jobs but got only results for {len(metrics)} " \
                                               f"metrics, something is wrong!"

        # merge the results to a dict
        metrics_dict = {}
        for m in metrics:
            sub_dataset, eval_name, iou_type, eval_type, summary = m
            dataset_dict = metrics_dict.setdefault(sub_dataset, {})
            eval_name_dict = dataset_dict.setdefault(eval_name, {})
            iou_type_dict = eval_name_dict.setdefault(iou_type, {})
            if eval_type == 'AP':
                iou_type_dict.update(summary)
            elif eval_type == 'tide':
                tide_dict = iou_type_dict.setdefault('tide', {})
                tide_dict.update(summary)
            else:
                raise NotImplementedError(f"Unknown eval_type: {eval_type}")

        # add tide mean and relative errors
        if self.tide[dataset]:
            for sub_dataset, dm in metrics_dict.items():
                for eval_name, em in dm.items():
                    for iou_type, im in em.items():
                        im['tide'] = tide_summary(im['tide'])

        if tmp_dir is not None:
            tmp_dir.cleanup()
        # unwrap datasets with only one subset
        if len(metrics_dict.keys()) == 1 and list(metrics_dict.keys())[0] == dataset:
            metrics_dict = metrics_dict[dataset]
        return { dataset: metrics_dict }


    def evaluate(self, dataset, size_map: dict, data_info=None) -> dict:

        synced_results = {}
        for sub_dataset, results in self.results[dataset].items():
            if len(results) == 0:
                print_log(
                    f'{self.__class__.__name__} got empty `results`. Please '
                    'ensure that the processed results are properly added into '
                    '`results` in `process` method.',
                    logger='current',
                    level=logging.WARNING)

            size = size_map[sub_dataset]
            if self.collect_device == 'cpu':
                results = collect_results(
                    results,
                    size,
                    self.collect_device,
                    tmpdir=self.collect_dir)
            else:
                results = collect_results(results, size, self.collect_device)
            synced_results[sub_dataset] = results
        if is_main_process():
            # cast all tensors in results list to cpu
            for sub_dataset, results in synced_results.items():
                synced_results[sub_dataset] = _to_cpu(results)

            _metrics = self.compute_metrics(dataset, synced_results, data_info)  # type: ignore
            metrics = [_metrics]
        else:
            metrics = [None]  # type: ignore
        broadcast_object_list(metrics)

        # reset the results list
        for sub_dataset, results in self.results[dataset].items():
            results.clear()

        return metrics[0]
