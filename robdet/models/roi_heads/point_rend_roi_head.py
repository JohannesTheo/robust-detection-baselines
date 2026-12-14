# Adapted from MMDetection (Apache-2.0): guard PointRendRoIHead against empty RoI tensors.
from typing import Tuple

import torch
from torch import Tensor

from mmengine.logging import print_log
from mmdet.registry import MODELS
from mmdet.models.roi_heads.point_rend_roi_head import PointRendRoIHead

@MODELS.register_module()
class PointRendRoIHead_RDB(PointRendRoIHead):
    """
    Same as PointRendRoIHead but can handle the empty roi case.

    This can happen if no positive priors (i.e. rois) are part
    of the sampling_results which can happen with Large Scale
    Jitter data augmentation (no gt in the cropped image etc.)

    The problem starts in the assigner when no gt could be assigned,
    but the error can be enforced/debugged by adding:

    pos_inds = torch.tensor([], dtype=pos_inds.dtype, device=pos_inds.device)

    before:

    sampling_result = SamplingResult(

    see: from mmdet.models.task_modules.samplers.base_sampler import BaseSampler
    """

    def __init__(self, point_head, *args, **kwargs):
        super().__init__(point_head, *args, **kwargs)

    def _get_fine_grained_point_feats(
            self,
            x: Tuple[Tensor],
            rois: Tensor,
            rel_roi_points: Tensor
            ) -> Tensor:

        # In this case, we return an 'empty' zero tensor with matching shape
        if rois.shape[0] == 0:
            print_log("WARNING: PointRendRoIHead_RDB got an empty roi tensor. If this happens often, check your training pipeline!")
            return torch.zeros(size=(0, x[0].shape[1], rel_roi_points.shape[1]), device=rois.device, dtype=torch.float32)
        else:
            return super()._get_fine_grained_point_feats(x, rois, rel_roi_points)
