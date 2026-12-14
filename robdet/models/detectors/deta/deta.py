# Source: https://github.com/jozhang97/DETA
# Original License: Apache-2.0 (https://github.com/jozhang97/DETA/blob/master/LICENSE)
# Modified for robdet (ported by Johannes Theodoridis): MMDet 3.x BaseDetector wrapper around DETA with checkpoint loading and category mapping support.
from abc import ABCMeta, abstractmethod
from typing import Dict, List, Tuple, Union

import torch
from torch import Tensor

from mmdet.registry import MODELS
from mmdet.structures import OptSampleList, SampleList
from mmdet.utils import ConfigType, OptConfigType, OptMultiConfig
from mmengine.config import ConfigDict

from mmdet.models.detectors import BaseDetector
from mmengine.model.base_module import BaseModule
from ._default_args import get_default_args

from mmengine.logging import print_log
from mmengine.model.weight_init import PretrainedInit
from mmengine.runner.checkpoint import (_load_checkpoint, _load_checkpoint_with_prefix, _load_checkpoint_to_model)
from mmengine.structures import InstanceData
from mmdet.structures.bbox.transforms import bbox_xyxy_to_cxcywh
from robdet.models.detectors.deta.util.misc import _max_by_axis, NestedTensor


def normalize(boxes, img_shape):
    boxes = bbox_xyxy_to_cxcywh(boxes)
    h,w = img_shape
    boxes = boxes / torch.tensor([w, h, w, h], dtype=torch.float32, device=boxes.device)
    return boxes


def nested_tensor_from_tensor_list_RDB(tensor_list: List[Tensor], batch_data_samples: SampleList):
    # NOTE: masking for the transformer happens here. We have to use the
    #       img_shape information from batch_data_samples here with mmdet!

    # TODO make this more general
    if tensor_list[0].ndim == 3:
        # TODO make it support different-sized images
        max_size = _max_by_axis([list(img.shape) for img in tensor_list])
        # min_size = tuple(min(s) for s in zip(*[img.shape for img in tensor_list]))
        batch_shape = [len(tensor_list)] + max_size
        b, c, h, w = batch_shape
        dtype = tensor_list[0].dtype
        device = tensor_list[0].device
        tensor = torch.zeros(batch_shape, dtype=dtype, device=device)
        mask = torch.ones((b, h, w), dtype=torch.bool, device=device)

        for img, pad_img, m, ds in zip(tensor_list, tensor, mask, batch_data_samples):
            pad_img[: img.shape[0], : img.shape[1], : img.shape[2]].copy_(img)
            #m[: img.shape[1], :img.shape[2]] = False
            ih,iw = ds.img_shape
            # if torch.distributed.get_rank() == 0:
            #     print(img.shape[1], img.shape[2], ih, iw)
            m[:ih, :iw] = False
    else:
        raise ValueError('not supported')
    return NestedTensor(tensor, mask)


@MODELS.register_module()
class DETA(BaseDetector):
    """
    A simple 'wrapper' for the DETA implementation to be compliant with the
    mmdet api. Note that in the original implementation, loss, predict, pre-
    and post-processing etc. happens inside the train and eval loops. We do
    everything within the model itself.

    NOTE: Their implementation is 'based' on detectron2, but they do not
          actually use d2 anywhere (they just re-used some code from d2).

    TODO: set to train in init?
    TODO: remark about train_cfg defaults which are hard coded right now.
    TODO: param wise lr
    """

    def __init__(self,
                 data_preprocessor = None,
                 backbone = None,
                 with_box_refine = True,
                 two_stage = True,
                 num_feature_levels = 5,
                 num_queries = 900,
                 dim_feedforward = 2048,
                 dropout = 0.0,
                 cls_loss_coef = 1.0,
                 assign_first_stage = True,
                 assign_second_stage = True,
                 init_cfg = None):

        super().__init__(data_preprocessor, init_cfg)

        # default args (we fake argparse and use a mmengine ConfigDict instead)
        # https://github.com/jozhang97/DETA/blob/f47e50efeb194357fb93a119f196a2e485fffdb5/main.py#L29-L130
        args = get_default_args()
        # TODO: move all default args here

        # DETA 'default' cfg
        # https://github.com/jozhang97/DETA/blob/f47e50efeb194357fb93a119f196a2e485fffdb5/configs/deta.sh
        # args.with_box_refine = True
        # args.two_stage = True
        # args.num_feature_levels = 5
        # args.num_queries = 900
        # args.dim_feedforward = 2048
        # args.dropout = 0.0
        # args.cls_loss_coef = 1.0
        # args.assign_first_stage = True
        # args.assign_second_stage = True
        args.with_box_refine = with_box_refine
        args.two_stage = two_stage 
        args.num_feature_levels = num_feature_levels
        args.num_queries = num_queries
        args.dim_feedforward = dim_feedforward 
        args.dropout = dropout
        args.cls_loss_coef = cls_loss_coef
        args.assign_first_stage = assign_first_stage 
        args.assign_second_stage = assign_second_stage 

        # missing in the default cfg atm
        args.dataset_file = 'coco'
        args.device = 'cuda'
        args.lr_backbone = 2e-5

        if 'd2_type' in backbone:
            args.backbone = backbone['d2_type']
            mm_backbone=None
            mm_categories=False  # NOTE: this also requires do deactivate mapping in COCO metric...
        else:
            mm_backbone = backbone
            mm_categories=True

        # https://github.com/jozhang97/DETA/blob/f47e50efeb194357fb93a119f196a2e485fffdb5/main.py#L149
        # https://github.com/jozhang97/DETA/blob/f47e50efeb194357fb93a119f196a2e485fffdb5/models/__init__.py
        from .deformable_detr import build
        model, criterion, postprocessors = build(args, mm_backbone=mm_backbone, mm_categories=mm_categories)
        self.model = model
        self.criterion = criterion
        self.postprocessors = postprocessors


    def loss(self, batch_inputs: Tensor,
             batch_data_samples: SampleList) -> Union[dict, tuple]:
        """Calculate losses from a batch of inputs and data samples."""
        # https://github.com/jozhang97/DETA/blob/f47e50efeb194357fb93a119f196a2e485fffdb5/engine.py#L42-L45
        # predictions
        samples = nested_tensor_from_tensor_list_RDB(batch_inputs, batch_data_samples)
        outputs = self.model(samples)

        # targets
        # translate the mmdet format to simple dict per img targets, but
        # also: absolute (x1, y1, x2, y2) -> normalized (cx, cy, w, h)
        targets = [dict(labels=ds.gt_instances.labels,
                        boxes=normalize(ds.gt_instances.bboxes, ds.img_shape))
                   for ds in batch_data_samples]

        # loss
        loss_dict = self.criterion(outputs, targets)
        weight_dict = self.criterion.weight_dict

        # NOTE: We only apply the loss weights, the sum reduction is done in train_step in mmdetection!
        #       See: train_step and parse_losses in mmengine.model.base_model.BaseModel
        #       Note that only keys that contain 'loss' will be used for training.
        #losses = sum(loss_dict[k] * weight_dict[k] for k in loss_dict.keys() if k in weight_dict)  # original code
        losses = dict([(k, loss_dict[k] * weight_dict[k]) for k in loss_dict.keys() if k in weight_dict])
        log_vars = dict([(k, loss_dict[k]) for k in loss_dict.keys() if (k not in weight_dict and 'loss' not in k)])
        losses.update(log_vars)

        return losses


    def predict(self, batch_inputs: Tensor,
                batch_data_samples: SampleList) -> SampleList:
        """Predict results from a batch of inputs and data samples with post-
        processing."""

        # predict
        # https://github.com/jozhang97/DETA/blob/f47e50efeb194357fb93a119f196a2e485fffdb5/engine.py#L107-L109
        samples = nested_tensor_from_tensor_list_RDB(batch_inputs, batch_data_samples)
        outputs = self.model(samples)

        # NOTE: they calculate the loss on val data here but we do this with a Hook during training
        #loss_dict = self.criterion(outputs, targets)
        #weight_dict = self.criterion.weight_dict

        # rescale
        # https://github.com/jozhang97/DETA/blob/f47e50efeb194357fb93a119f196a2e485fffdb5/engine.py#L122-L127
        #orig_target_sizes = torch.stack([t["orig_size"] for t in targets], dim=0)
        orig_target_sizes = torch.tensor([ds.ori_shape for ds in batch_data_samples], device=batch_inputs.device)
        results = self.postprocessors['bbox'](outputs, orig_target_sizes)

        # NOTE: we disable segmentation for now
        # if 'segm' in self.postprocessors.keys():
        #     target_sizes = torch.stack([t["size"] for t in targets], dim=0)
        #     results = self.postprocessors['segm'](results, outputs, orig_target_sizes, target_sizes)

        # results
        # res = {target['image_id'].item(): output for target, output in zip(targets, results)}
        for data_sample, r in zip(batch_data_samples, results):
            pred_instances = InstanceData()
            pred_instances.bboxes = r['boxes']
            pred_instances.scores = r['scores']
            pred_instances.labels = r['labels']
            data_sample.pred_instances = pred_instances

        return batch_data_samples


    def _forward(self,
                 batch_inputs: Tensor,
                 batch_data_samples: OptSampleList = None):
        """Network forward process.

        Usually includes backbone, neck and head forward without any post-
        processing.
        """
        samples = nested_tensor_from_tensor_list_RDB(batch_inputs, batch_data_samples)
        outputs = self.model(samples)
        return list(outputs.values())


    def extract_feat(self, batch_inputs: Tensor):
        """Extract features from images."""
        raise NotImplementedError()


    # NEW
    def init_weights(self):
        if self.init_cfg is None:
                # The DETA DeformableDETR uses a 'Joiner' which is a sequential model
                # so the actual backbone is at index 0
                if isinstance(self.model.backbone[0], BaseModule):
                    self.model.backbone[0].init_weights()
        else:
            init_fn = self.init_cfg.get('type', None)
            if init_fn is PretrainedInit:
                # from here, we replicate what PretrainedInit does but,
                # we modify the state_dict before loading it to the model!
                checkpoint = self.init_cfg.pop('checkpoint', None)
                prefix = self.init_cfg.pop('prefix', None)
                map_location = self.init_cfg.pop('map_location', 'cpu')

                if prefix is None:
                    print_log(f'load model from: {checkpoint}', logger='current')
                    checkpoint = _load_checkpoint(checkpoint, map_location=map_location)
                else:
                    print_log(f'load {prefix} in model from: {checkpoint}', logger='current')
                    checkpoint = _load_checkpoint_with_prefix(prefix, checkpoint, map_location=map_location)

                # allow loading of official checkpoints:
                if not list(checkpoint['state_dict'].keys())[0].startswith('model.'):
                    state_dict, _state_dict = {}, checkpoint['state_dict']
                    for k,v in _state_dict.items():
                        state_dict[f"model.{k}"] = v
                    checkpoint['state_dict'] = state_dict

                # finally, load the modified state_dict to the model
                _load_checkpoint_to_model(self, checkpoint, strict=False, logger='current')
                self._is_init = True
            else:
                if isinstance(self.model.backbone[0], BaseModule):
                    self.model.backbone[0].init_weights()
