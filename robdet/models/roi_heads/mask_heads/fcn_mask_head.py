# Adapted from MMDetection (Apache-2.0): override FCNMaskHead conv_logits init to match Detectron2 normal_(std=0.001).
import torch.nn as nn
from mmdet.models.roi_heads.mask_heads.fcn_mask_head import FCNMaskHead

class FCNMaskHead_D2_init(FCNMaskHead):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def init_weights(self):
        super().init_weights()
        # MMDetection uses kaiming_normal_ but D2 uses normal_ os override here:
        nn.init.normal_(self.conv_logits.weight, std=0.001)
