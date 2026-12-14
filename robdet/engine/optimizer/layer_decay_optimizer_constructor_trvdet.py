# Source: https://github.com/facebookresearch/detectron2/blob/main/detectron2/modeling/backbone/vit.py
#         https://github.com/baaivision/EVA/blob/master/EVA-02/det/detectron2/modeling/backbone/vit.py
# Original License: Apache-2.0 / MIT (see licenses/THIRD_PARTY.md)
# Modified for robdet (ported by Johannes Theodoridis): Subclassed ViTDet layer-decay optimizer constructor for EVA-02 TrVDet.
from mmdet.registry import OPTIM_WRAPPER_CONSTRUCTORS

from .layer_decay_optimizer_constructor_vitdet import LearningRateDecayOptimizerConstructor_ViTDet

# Same as in ViTDet: https://github.com/facebookresearch/detectron2/blob/main/detectron2/modeling/backbone/vit.py#L506
#     EVA02 TrV ViT: https://github.com/baaivision/EVA/blob/master/EVA-02/det/detectron2/modeling/backbone/vit.py#L580

@OPTIM_WRAPPER_CONSTRUCTORS.register_module()
class LearningRateDecayOptimizerConstructor_TrVDet(LearningRateDecayOptimizerConstructor_ViTDet):

    def __init__(self, optim_wrapper_cfg, paramwise_cfg = None):
        super().__init__(optim_wrapper_cfg, paramwise_cfg)
