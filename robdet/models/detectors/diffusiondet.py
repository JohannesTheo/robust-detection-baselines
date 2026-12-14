# Source: https://github.com/open-mmlab/mmdetection/blob/main/projects/DiffusionDet/diffusiondet/diffusiondet.py
# Original License: CC-BY-NC 4.0 (ShoufaChen/DiffusionDet, see licenses/DIFFUSIONDET_LICENSE) & Apache-2.0 (OpenMMLab)
# Modified for robdet (ported by Johannes Theodoridis): Added FLOP-counting forward support.
# Copyright (c) OpenMMLab. All rights reserved.
from mmdet.models import SingleStageDetector
from mmdet.registry import MODELS
from mmdet.utils import ConfigType, OptConfigType, OptMultiConfig

from typing import List, Tuple, Union
from torch import Tensor
from mmdet.structures import OptSampleList, SampleList

@MODELS.register_module()
class DiffusionDet(SingleStageDetector):
    """Implementation of `DiffusionDet <>`_"""

    def __init__(self,
                 backbone: ConfigType,
                 neck: ConfigType,
                 bbox_head: ConfigType,
                 train_cfg: OptConfigType = None,
                 test_cfg: OptConfigType = None,
                 data_preprocessor: OptConfigType = None,
                 init_cfg: OptMultiConfig = None) -> None:
        super().__init__(
            backbone=backbone,
            neck=neck,
            bbox_head=bbox_head,
            train_cfg=train_cfg,
            test_cfg=test_cfg,
            data_preprocessor=data_preprocessor,
            init_cfg=init_cfg)

    # NEW: Added for flop counting, SingleStageDetector only does forward(x) but
    #      DynamicDiffusionDetHead requires batch_data_samples as well...
    def _forward(
            self,
            batch_inputs: Tensor,
            batch_data_samples: OptSampleList = None) -> Tuple[List[Tensor]]:
        """Network forward process. Usually includes backbone, neck and head
        forward without any post-processing.

         Args:
            batch_inputs (Tensor): Inputs with shape (N, C, H, W).
            batch_data_samples (list[:obj:`DetDataSample`]): Each item contains
                the meta information of each image and corresponding
                annotations.

        Returns:
            tuple[list]: A tuple of features from ``bbox_head`` forward.
        """
        x = self.extract_feat(batch_inputs)
        results = self.bbox_head.forward(x, batch_data_samples)
        return results
