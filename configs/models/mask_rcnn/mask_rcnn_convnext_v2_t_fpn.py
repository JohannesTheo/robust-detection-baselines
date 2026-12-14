# Source: https://github.com/open-mmlab/mmdetection/blob/main/projects/ConvNeXt-V2/configs/mask-rcnn_convnext-v2-b_fpn_lsj-3x-fcmae_coco.py
#         https://github.com/open-mmlab/mmpretrain/blob/main/mmpretrain/models/backbones/convnext.py#L130
# Changes from upstream: Adapted from upstream ConvNeXt-V2 Base config to Tiny (arch='tiny', num_layers=6, in_channels=[96, 192, 384, 768]).

from mmengine.config import read_base

from mmpretrain.models import ConvNeXt
from mmdet.engine.optimizers import LearningRateDecayOptimizerConstructor

with read_base():
    from ._mask_rcnn_fpn import model, model_framework_name, model_neck_name, train_pipeline_LA, test_pipeline_LA

model_backbone_name = 'convnext_v2_t'  # short name used for wandb logging and run_name
compatible_backbone_weights = 'mmpre.convnext_v2_t'
sync_bn = None
assert_sync_bn = sync_bn  # protect against overrides somewhere else in the config

model.update(
    backbone=dict(
        type=ConvNeXt,
        arch='tiny',
        out_indices=[0, 1, 2, 3],
        drop_path_rate=0.4,
        layer_scale_init_value=0.0,  # disable layer scale when using GRN
        frozen_stages=0,
        gap_before_final_norm=False,
        use_grn=True,  # V2 uses GRN
        init_cfg=dict(resolve='mmpre.convnext_v2_t.mm_in1k', prefix='backbone.')),
        #init_cfg=dict(type='Pretrained', checkpoint=checkpoint_file, prefix='backbone.')),
    neck=dict(in_channels=[96, 192, 384, 768])
)

# This model requires a different optimizer wrapper/settings.
# Config will be merged with/will override, the selected schedule config in train.py
optim_wrapper = dict(
    constructor=LearningRateDecayOptimizerConstructor,
    paramwise_cfg=dict(
        _delete_=True,
        decay_rate=0.95,
        decay_type='layer_wise',
        num_layers=6)
)
