import time
import datetime
import copy
import json
import multiprocessing
from pathlib import Path
from typing import Sequence

import torch
from mmengine.model import is_model_wrapper
from mmengine.runner import ValLoop
from mmengine.registry import LOOPS
from mmengine.dist import barrier
from mmengine.runner.amp import autocast
from mmengine.logging import MMLogger
from mmengine.dist import barrier, is_main_process
from mmdet.datasets.transforms.loading import LoadImageFromFile, LoadAnnotations
from mmdet.datasets.transforms.transforms import Corrupt
from mmdet.datasets.coco import CocoDataset

from robdet.evaluation import Evaluator_RDB, CocoMetric_RDB, print_summaries, coco_o_summary, coco_c_summary, ocs_coco_summary, accumulate_means
from robdet.models.seg_heads import MaskFormerFusionHead_RDB
from robdet.engine.runner.utils import set_random_seed


@LOOPS.register_module()
class ValLoop_RDB(ValLoop):
    """Loop for validation. It allows to evaluate on multiple extra datasets.
    """
    def __init__(self, *args, data_root, main_val_dataset, test_pipeline_name, train_val_dataloader=None,
                 extra_val_datasets=None, dry_run=False, re_evaluate_main=False, with_fixed_random_seed=None, **kwargs):
        super().__init__(*args, **kwargs)
        assert isinstance(self.evaluator, Evaluator_RDB), "Only Evaluator_RDB supported by ValLoop_RDB for now!"
        assert isinstance(self.dataloader.dataset, CocoDataset), "Only mmdet.datasets.coco.CocoDataset supported for now!"
        # default args set in ValLoop/BaseLoop
        # self.runner
        # self.dataloader (cfg val_dataloader)
        # self.evaluator (cfg val_evaluator)
        # self.evaluator.dataset_meta (if self.dataloader.dataset has 'metainfo')
        self.main_val_dataset = main_val_dataset
        self.main_dataloader = self.dataloader
        self.extra_datasets = {}
        self.dry_run = dry_run
        assert test_pipeline_name is not None, "test_pipeline_name must be provided to ValLoop_RDB!"
        self.test_pipeline_name = test_pipeline_name
        if train_val_dataloader is not None:
            self.train_val_dataloader = self.runner.build_dataloader(train_val_dataloader)
            assert isinstance(self.train_val_dataloader.dataset, CocoDataset), "Only mmdet.datasets.coco.CocoDataset supported for now!"
        else:
            self.train_val_dataloader = None

        self.re_evaluate_main = re_evaluate_main
        self.with_fixed_random_seed = with_fixed_random_seed
        if self.with_fixed_random_seed is not None:
            from robdet.models.detectors import DiffusionDet
            model = self._get_model_module()
            assert isinstance(model, DiffusionDet), "Fixed seed evaluation is only supported (and necessary) for DiffusionDet!"


        if extra_val_datasets is not None and len(extra_val_datasets) > 0:
            # NOTE: Since we re-use the main dataloader, we can be sure it has the same dataset_meta.
            #       If this will be changed in the future, we might want to introduce asserts here.
            # copy dl and ds from main to ensure same settings (e.g. pipeline)
            dataloader_cfg = copy.deepcopy(kwargs['dataloader'])
            dataset_cfg = copy.deepcopy(dataloader_cfg['dataset'])
            for dataset_name in extra_val_datasets:
                if dataset_name == 'coco-o':
                    dataloader = self._build_coco_o_dataloader(data_root, dataloader_cfg, dataset_cfg)
                elif  dataset_name == 'nao':
                    dataloader = self._build_nao_dataloader(data_root, dataloader_cfg, dataset_cfg)
                elif dataset_name == 'coco-c':
                    dataloader = self._build_coco_c_dataloader(data_root, dataloader_cfg, dataset_cfg)
                elif dataset_name == 'ocs-coco':
                    dataloader = self._build_ocs_coco_dataloader(data_root, dataloader_cfg, dataset_cfg)
                else:
                    raise NotImplementedError(f"Extra dataset {dataset_name} is not supported!")
                self.extra_datasets[dataset_name] = dataloader

        self._init_eval_workers()  # reference to eval_workers is handed to CocoMetric_RDB here


    def _build_coco_o_dataloader(self, data_root, base_dataloader_cfg, base_dataset_cfg):
        assert self.main_val_dataset in ['ms-coco', 'sama-coco', 'coco-rem'], (
            f"COCO-O requires main_val_dataset to be one of ms-coco, sama-coco, coco-rem "
            f"but got : {self.main_val_dataset}"
        )
        data_root = Path(data_root).expanduser().resolve()
        coco_o_dataloader = {}
        for version in ['sketch', 'weather', 'cartoon', 'painting', 'tattoo', 'handmake']:
            dataloader = copy.deepcopy(base_dataloader_cfg)
            dataset = copy.deepcopy(base_dataset_cfg)
            # coco-o specific settings
            dataset['data_root'] = str(data_root / 'ood_coco' / version)
            dataset['ann_file'] = 'annotations/instances_val2017.json'
            dataset['data_prefix'] = dict(img='val2017/')
            for transform in dataset['pipeline']:
                # coco-o has no masks, so we have to update LoadAnnotations
                if transform['type'] == LoadAnnotations:
                    transform['with_mask'] = False
                # coco-o has some images with alpha channels that are not supported by cv2
                if transform['type'] == LoadImageFromFile:
                    transform['imdecode_backend'] = 'pillow'
            dataloader['dataset'] = dataset
            coco_o_dataloader[version] = self.runner.build_dataloader(dataloader)
        return coco_o_dataloader


    def _build_nao_dataloader(self, data_root, base_dataloader_cfg, base_dataset_cfg):
        data_root = Path(data_root).expanduser().resolve()
        dataloader = copy.deepcopy(base_dataloader_cfg)
        dataset = copy.deepcopy(base_dataset_cfg)
        # nao specific settings
        dataset['data_root'] = str(data_root / 'nao')
        dataset['ann_file'] = 'annotations/instances_all.json'
        dataset['data_prefix'] = dict(img='images/')
        for transform in dataset['pipeline']:
            # nao has no masks, so we have to update LoadAnnotations
            if transform['type'] == LoadAnnotations:
                transform['with_mask'] = False
        dataloader['dataset'] = dataset
        return self.runner.build_dataloader(dataloader)


    def _build_coco_c_dataloader(self, data_root, base_dataloader_cfg, base_dataset_cfg):
        assert self.main_val_dataset in ['ms-coco', 'sama-coco', 'coco-rem'], (
            f"COCO-C is only supported for ms-coco, sama-coco, coco-rem "
            f"but got main_val_dataset: {self.main_val_dataset}"
        )
        from imagecorruptions import get_corruption_names
        data_root = Path(data_root).expanduser().resolve()
        coco_c_dataloader = {}
        for corruption in get_corruption_names(subset='common'):
            coco_c_dataloader[corruption] = {}
            for severity in range(1,6):
                if self.dry_run and severity not in [1, 5]: continue  # speed up dry runs

                dataloader = copy.deepcopy(base_dataloader_cfg)
                dataset = copy.deepcopy(base_dataset_cfg)
                # coco-c specific settings
                dataloader['persistent_workers'] = False
                if corruption == 'zoom_blur':  # zoom_blur is very slow, so we use more workers
                    dataloader['num_workers'] = 8
                corruption_transform = dict(type=Corrupt,
                                            corruption=corruption,
                                            severity=severity)
                # corruption has to come after LoadImage
                assert dataset['pipeline'][0]['type'] == LoadImageFromFile, (
                    f"COCO-C expects LoadImageFromFile as first transform, "
                    f"please check the pipeline cfg of {self.main_val_dataset}"
                )
                dataset['pipeline'].insert(1, corruption_transform)
                dataloader['dataset'] = dataset
                coco_c_dataloader[corruption][severity] = dataloader
                # NOTE: we don't build the dls here but lazy load them later
                #       building 75 dls right away is heavy on memory and not
                #       possible on every system!
        return coco_c_dataloader


    def _build_ocs_coco_dataloader(self, data_root, base_dataloader_cfg, base_dataset_cfg):
        assert self.main_val_dataset in ['ms-coco'], (
            f"OCS-COCO is only supported for ms-coco"
            f"but got main_val_dataset: {self.main_val_dataset}"
        )
        data_root = Path(data_root).expanduser().resolve()
        ocs_coco_dataloader = {}
        for version in ['stylized_coco', 'stylized_coco_objects',  'stylized_coco_background']:
            ocs_coco_dataloader[version] = {}
            #for blend_space in ['feature_space', ' pixel_space']:
            for blend_space in ['feature_space']:
                ocs_coco_dataloader[version][blend_space] = {}
                alphas = {
                    'pixel_space':   [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
                    'feature_space': [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
                    #'feature_space': [0.1, 1.0]
                }
                for alpha in alphas[blend_space]:

                    dataloader = copy.deepcopy(base_dataloader_cfg)
                    dataset = copy.deepcopy(base_dataset_cfg)
                    # ocs-coco specific settings
                    dataloader['persistent_workers'] = False
                    dataset['data_root'] = str(data_root / 'ocs-coco' / version)
                    dataset['ann_file'] = 'annotations/instances_val2017.json'
                    dataset['data_prefix'] = dict(img=f'{blend_space}/{alpha}/')
                    dataloader['dataset'] = dataset
                    alpha_str = str(alpha).replace('.','_')  # easier as dict keys
                    ocs_coco_dataloader[version][blend_space][alpha_str] = dataloader
                    # NOTE: we don't build the dls here but lazy load them later
                    #       building many dls right away is heavy on memory and not
                    #       possible on every system!
        return ocs_coco_dataloader


    def _init_eval_workers(self):
        # forward reference of eval_workers from runner to metric
        # see train.py and CocoMetric_RDB for details
        for metric in self.evaluator.metrics:
            if isinstance(metric, CocoMetric_RDB) and metric.use_mp_eval:
                if self.runner.eval_workers is None:
                    logger: MMLogger = MMLogger.get_current_instance()
                    logger.warning("Fallback to sequential evaluation for CocoMetric_RDB because 'runner.eval_workers' is None")
                    metric.use_mp_eval = False
                elif is_main_process():
                    assert isinstance(self.runner.eval_workers, multiprocessing.pool.Pool)
                    metric.workers = self.runner.eval_workers
                    metric.num_workers = metric.workers._processes


    @torch.no_grad()
    def run_iter(self, idx, data_batch: Sequence[dict], dataset: str, sub_dataset:str=None):
        """Iterate one mini-batch.

        Args:
            data_batch (Sequence[dict]): Batch of data
                from dataloader.
        """
        self.runner.call_hook('before_val_iter', batch_idx=idx, data_batch=data_batch)
        with autocast(enabled=self.fp16):
            outputs = self.runner.model.val_step(data_batch)
        self.evaluator.process(data_samples=outputs, dataset=dataset, sub_dataset=sub_dataset)
        self.runner.call_hook(
            'after_val_iter',
            batch_idx=idx,
            data_batch=data_batch,
            outputs=outputs)


    def _get_model_module(self):
        if is_model_wrapper(self.runner.model):
            model = self.runner.model.module
        else:
            model = self.runner.model
        return model


    def _disable_mask_predictions(self):
        model = self._get_model_module()
        if hasattr(model, 'roi_head') and hasattr(model.roi_head, 'mask_head'):
            _mask_head = model.roi_head.mask_head
            model.roi_head.mask_head = None
            return _mask_head

        if hasattr(model, 'panoptic_fusion_head') and isinstance(model.panoptic_fusion_head,  MaskFormerFusionHead_RDB):
            model.panoptic_fusion_head.only_bbox = True
            return None


    def _enable_mask_predictions(self, mask_head=None):
        model = self._get_model_module()
        if hasattr(model, 'roi_head') and hasattr(model.roi_head, 'mask_head'):
            model.roi_head.mask_head = mask_head
            return

        if hasattr(model, 'panoptic_fusion_head') and isinstance(model.panoptic_fusion_head,  MaskFormerFusionHead_RDB):
            model.panoptic_fusion_head.only_bbox = False
            return


    def run_dataloader(self, dataloader, dataset:str, sub_dataset:str=None, only_box_heads=False,
                       logger=None, data_info=None):
        if logger is None:
            logger: MMLogger = MMLogger.get_current_instance()

        # prepare run
        _dataloader = self.dataloader
        del_dl_after_use = False
        if isinstance(dataloader, dict):
            # for coco-c, we build the dls dynamically and deleted them afterwards to free memory
            dataloader = self.runner.build_dataloader(copy.deepcopy(dataloader))
            del_dl_after_use = True

        self.dataloader = dataloader
        size = len(self.dataloader.dataset)

        # disable mask head if necessary
        if only_box_heads and not self.evaluator.derive_bbox_from_mask:
            _mask_head = self._disable_mask_predictions()

        # run
        _data_info = f"{dataset}" if sub_dataset is None else f"{dataset}.{sub_dataset}"
        if data_info is not None:
            _data_info = f"{_data_info}.{data_info}"

        if self.with_fixed_random_seed is not None:
            _data_info += f' with_fixed_random_seed: {self.with_fixed_random_seed}'
            set_random_seed(seed=self.with_fixed_random_seed, deterministic=True, diff_rank_seed=False)

        logger.info(f"Collect Results ({_data_info})")

        run_time = time.time()
        for idx, data_batch in enumerate(self.dataloader):
            self.run_iter(idx, data_batch, dataset=dataset, sub_dataset=sub_dataset)

        barrier()  # wait for all processes to finish so we get correct runtimes
        run_time = time.time() - run_time

        # reset everything
        if del_dl_after_use:
            # https://github.com/pytorch/pytorch/blob/2f712c452ebc1074d434e998a7fe0112bcef01cd/torch/utils/data/dataloader.py#L1327-L1328
            del self.dataloader._iterator  # will shutdown the workers
            del self.dataloader
        self.dataloader = _dataloader

        # enable mask head if necessary
        if only_box_heads and not self.evaluator.derive_bbox_from_mask:
            self._enable_mask_predictions(_mask_head)

        return size, run_time


    def _log_runtime_info(self, logger, dataset, run_time, metric_time, total_time):
        run_time = datetime.timedelta(seconds=run_time).total_seconds()
        metric_time = datetime.timedelta(seconds=metric_time).total_seconds()
        total_time = datetime.timedelta(seconds=total_time).total_seconds()
        logger.info(f"Runtimes (in seconds): Results: {run_time:.1f} | Metrics: {metric_time:.1f} | Total: {total_time:.1f}")
        return { dataset: {'results': run_time,
                           'metrics': metric_time,
                           'total': total_time}}


    def init_metrics(self, results_dir: str | Path, file_name: str):
        metrics_file = Path(results_dir).expanduser().resolve() / file_name
        if not metrics_file.exists():
            metrics = {self.test_pipeline_name: {'train': {}, 'val': {}, 'runtimes': {}}}
        else:
            with open(metrics_file, 'r') as f:
                metrics = json.load(f)
            if self.test_pipeline_name not in metrics.keys():
                metrics[self.test_pipeline_name] = {'train': {}, 'val': {}, 'runtimes': {}}

        if self.with_fixed_random_seed is not None:
            for s in ['train', 'val', 'runtimes']:
                if f"{s}_{self.with_fixed_random_seed}" not in metrics[self.test_pipeline_name].keys():
                    metrics[self.test_pipeline_name][f"{s}_{self.with_fixed_random_seed}"] = {}

        return metrics


    def skip(self, main_or_train: str, prev_metrics, logger):
        assert main_or_train in ['ms-coco', 'sama-coco', 'coco-rem', 'train'], "Partial skip only supports main or train!"

        split = 'train' if main_or_train == 'train' else 'val'
        if self.with_fixed_random_seed is not None:
            split = f"{split}_{self.with_fixed_random_seed}"

        ann_files_list = self.evaluator.metrics[0].ann_files[main_or_train][main_or_train]
        keep = []
        for dataset, ann_files in ann_files_list:
            if dataset in prev_metrics[split].keys():
                logger.info(f"Found results for '{split}.{dataset}' in metrics[{self.test_pipeline_name}], skipping evaluation.")
                continue
            keep.append((dataset, ann_files))
        if len(keep) == 0:
            return True
        else:
            self.evaluator.metrics[0].ann_files[main_or_train][main_or_train] = keep
            return False


    def _run_main_eval(self, dataset: str, dataloader, metrics, timings, logger):
        split = 'train' if dataset == 'train' else 'val'
        if self.with_fixed_random_seed is not None:
            split = f"{split}_{self.with_fixed_random_seed}"

        data_info=self.main_val_dataset if dataset == 'train' else None

        if self.re_evaluate_main and 'val' in split and dataset in metrics[split]:
            logger.info(f"Re-evaluate main val dataset!")
        else:
            logger.info(f"")

        total_time = time.time()
        size, run_time = self.run_dataloader(dataloader, dataset, logger=logger, data_info=data_info)
        metric, metric_time = self.evaluator.evaluate(dataset, { dataset: size }, data_info=data_info)

        if self.re_evaluate_main and 'val' in split and dataset in metrics[split]:

            from robdet.engine.runner.utils import get_diffs, check_diffs

            # main can have keys: { 'ms-coco', 'sama-coco', 'coco-rem'}
            old_metrics = dict([(k, metrics[split][k]) for k in metric[dataset].keys()])
            new_metrics = metric[dataset]

            # check the differences
            # NOTE: check_diffs will raise an error if any main metric (AP) 
            #       differs more than 0.1 on a 0 - 100 scale!
            logger.info(f"Compare differences old/new:")
            for k in old_metrics.keys():
                logger.info(f"{k}")
                diff_dict = get_diffs(old_metrics[k], new_metrics[k], path=k)
                check_diffs(diff_dict, logger, decimal=2, check_secondary=True, check_others=False)

        else:
            metrics[split].update(metric[dataset])
            ts = self._log_runtime_info(logger, dataset, run_time, metric_time, time.time() - total_time)
            if dataset not in timings.keys():
                timings.update(ts)  # when adding extra anns in a resumed run, don't overwrite the original timings


    def run(self) -> dict:
        """Launch validation."""
        self.runner.call_hook('before_val')
        self.runner.call_hook('before_val_epoch')
        self.runner.model.eval()
        logger: MMLogger = MMLogger.get_current_instance()
        if self.fp16:
            logger.info(f"\nRunning eval with fp16!")

        # 0. init metrics, will load existing metrics file or return new dict {}
        #    similar epoch trick as used in LoogerHook.after_val_epoch to avoid
        #    initializing train_dataloader in val only mode
        if (isinstance(self.runner._train_loop, dict) or self.runner._train_loop is None):
            epoch = 0
        else:
            epoch = self.runner.epoch
        logger.info(f"Start evaluation for epoch {epoch} with test pipeline: {self.test_pipeline_name}")
        metrics_dict = self.init_metrics(self.runner.work_dir, f'metrics/metrics_{epoch}.json')
        metrics = copy.deepcopy(metrics_dict[self.test_pipeline_name])
        if self.with_fixed_random_seed is not None:
            timings = metrics[f'runtimes_{self.with_fixed_random_seed}']
        else:
            timings = metrics['runtimes']

        # 1. run train dataset
        if not self.skip('train', metrics, logger) and self.train_val_dataloader is not None:
           torch.cuda.empty_cache()
           self._run_main_eval('train', self.train_val_dataloader, metrics, timings, logger)

        # 2. run main dataset
        if not self.skip(self.main_val_dataset, metrics, logger) or self.re_evaluate_main:
            torch.cuda.empty_cache()
            self._run_main_eval(self.main_val_dataset, self.main_dataloader, metrics, timings, logger)

        # 3. run extra datasets
        split = 'val'
        if self.with_fixed_random_seed is not None:
            split = f"{split}_{self.with_fixed_random_seed}"

        for dataset, extra_dataloader in self.extra_datasets.items():
            if dataset in metrics[split].keys():
                logger.info(f"Found results for '{dataset}' in metrics, skipping evaluation.")
                continue
            total_time = time.time()
            if dataset == 'coco-o':
                logger.info(f"")
                size = {}
                for version, dataloader in extra_dataloader.items():
                    torch.cuda.empty_cache()
                    s, _ = self.run_dataloader(dataloader, dataset, version, only_box_heads=True, logger=logger)
                    size[version] = s
                run_time = time.time() - total_time
                metric, metric_time = self.evaluator.evaluate(dataset, size)
                if metric['coco-o']:  # this will be empty when format_only
                    AP = metrics[split]['ms-coco']['bbox']['AP']
                    metrics[split].update(coco_o_summary(metric, AP))
            elif dataset == 'nao':
                logger.info(f"")
                torch.cuda.empty_cache()
                size, run_time = self.run_dataloader(extra_dataloader, dataset, only_box_heads=True, logger=logger)
                metric, metric_time = self.evaluator.evaluate(dataset, { dataset: size })
                metrics[split].update(metric[dataset])
            elif dataset == 'coco-c':
                metrics_c = {}
                timings_c = {}
                tr, tm = 0, 0
                for corruption, severities in extra_dataloader.items():
                    logger.info(f"")
                    metrics_c[corruption] = {}
                    timings_c[corruption] = {}
                    ttc, trc, tmc, data_info_c = time.time(), 0, 0, f"{corruption}"
                    for severity, dataloader in severities.items():
                        torch.cuda.empty_cache()
                        tts, data_info_s = time.time(), f"{corruption}.{severity}"
                        size, run_time = self.run_dataloader(dataloader, dataset, logger=logger, data_info=data_info_s)
                        metric, metric_time = self.evaluator.evaluate(dataset, { dataset: size }, data_info_s)
                        metrics_c[corruption][severity] = metric[dataset]
                        tr += run_time
                        tm += metric_time
                        trc += run_time
                        tmc += metric_time
                        timings_c[corruption][severity] = self._log_runtime_info(logger, dataset, run_time, metric_time, time.time() - tts)[dataset]
                    run_time, metric_time = trc, tmc
                    timings_c[corruption].update(self._log_runtime_info(logger, dataset, run_time, metric_time, time.time() - ttc)[dataset])
                metrics[split].update(coco_c_summary(metrics_c, metrics[split]))
                run_time, metric_time = tr, tm
            elif dataset == 'ocs-coco':
                metrics_ocs = {}
                timings_ocs = {}
                tr, tm = 0, 0
                for version, blend_spaces in extra_dataloader.items():
                    logger.info(f"")
                    metrics_ocs[version] = {}
                    timings_ocs[version] = {}
                    ttc, trc, tmc, data_info_ocs = time.time(), 0, 0, f"{version}"
                    for blend_space, alphas in blend_spaces.items():
                        metrics_ocs[version][blend_space] = {}
                        timings_ocs[version][blend_space] = {}
                        for alpha, dataloader in alphas.items():
                            torch.cuda.empty_cache()
                            tts, data_info_s = time.time(), f"{version}.{blend_space}.{alpha}"
                            size, run_time = self.run_dataloader(dataloader, dataset, logger=logger, data_info=data_info_s)
                            metric, metric_time = self.evaluator.evaluate(dataset, { dataset: size }, data_info_s)
                            metrics_ocs[version][blend_space][alpha] = metric[dataset]
                            tr += run_time
                            tm += metric_time
                            trc += run_time
                            tmc += metric_time
                            timings_ocs[version][blend_space][alpha] = self._log_runtime_info(logger, dataset, run_time, metric_time, time.time() - tts)[dataset]
                    run_time, metric_time = trc, tmc
                    timings_ocs[version].update(self._log_runtime_info(logger, dataset, run_time, metric_time, time.time() - ttc)[dataset])
                metrics[split].update(ocs_coco_summary(metrics_ocs, metrics[split]))
                run_time, metric_time = tr, tm
            timings.update(self._log_runtime_info(logger, dataset, run_time, metric_time, time.time() - total_time))
            if dataset == 'coco-c':
                timings['coco-c'].update(timings_c)
            if dataset == 'ocs-coco':
                timings['ocs-coco'].update(timings_ocs)

        if self.with_fixed_random_seed is not None:
            metrics[f'runtimes_{self.with_fixed_random_seed}'] = timings

            # store mean averages of seeded evals in 'train', 'val', 'runtimes':
            for split_name in ['train', 'val', 'runtimes']:
                metrics[split_name] = accumulate_means(
                    [copy.deepcopy(s) for k, s in metrics.items() if (split_name in k and '_' in k)]
                    )
        else:
            metrics['runtimes'] = timings

        metrics_dict[self.test_pipeline_name] = metrics
        self.runner.call_hook('after_val_epoch', metrics=metrics_dict)
        self.runner.call_hook('after_val')

        return metrics_dict
