# NOTE: see mask_rcnn_maxvit_t_w7_sbn_fpn.py for more details
#       896/32 -> window_size=28

from mmengine.config import read_base

from robdet.models.backbones.timm_backbone import TIMMBackbone
# import not required, but useful for quick access via IDEs
from timm.models.maxxvit import maxvit_small_tf_224

with read_base():
    from .mask_rcnn_maxvit_s_w7_sbn_fpn import *

model_backbone_name = 'maxvit_s_w28_sbn'  # short name used for wandb logging and run_name

model.update(
    data_preprocessor=dict(pad_size_divisor=896),
    backbone=dict(img_size=896)
)
