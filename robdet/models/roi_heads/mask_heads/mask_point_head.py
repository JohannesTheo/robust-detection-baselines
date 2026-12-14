# Adapted from MMDetection (Apache-2.0): guard MaskPointHead against empty RoI tensors.
from typing import List

import torch
from torch import Tensor

from mmdet.models.task_modules.samplers import SamplingResult

from mmdet.registry import MODELS
from mmdet.structures.bbox import bbox2roi
from mmdet.utils import ConfigType, InstanceList

from mmdet.models.roi_heads.mask_heads.mask_point_head import MaskPointHead

MODELS.register_module()
class MaskPointHead_RDB(MaskPointHead):
    """
    Same as MaskPointHead but can handle the empty prediction case
    """
    def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)

    def loss_and_target(self,
                        point_pred: Tensor, 
                        rel_roi_points: Tensor,
                        sampling_results: List[SamplingResult],
                        batch_gt_instances: InstanceList,
                        cfg: ConfigType) -> dict:

        rois = bbox2roi([res.pos_bboxes for res in sampling_results])
        pos_labels = torch.cat([res.pos_gt_labels for res in sampling_results])

        point_target = self.get_targets(rois, rel_roi_points, sampling_results,
                                        batch_gt_instances, cfg)

        # NEW: handle the empty case, similar to fcn_mask_head
        if point_pred.size(0) == 0:
            loss_point = point_pred.sum()
        else:
            if self.class_agnostic:
                loss_point = self.loss_point(point_pred, point_target,
                                            torch.zeros_like(pos_labels))
            else:
                loss_point = self.loss_point(point_pred, point_target, pos_labels)

        return dict(loss_point=loss_point, point_target=point_target)
