from mmengine.config import read_base

from robdet.models.backbones.timm_backbone import TIMMBackbone
# import not required, but useful for quick access via IDEs
from timm.models.efficientnet import tf_efficientnet_b4

with read_base():
    from ._mask_rcnn_fpn import model, model_framework_name, model_neck_name, train_pipeline_LA, test_pipeline_LA

model_backbone_name = 'efficientnet_b4_sbn'  # short name used for wandb logging and run_name
compatible_backbone_weights = 'timm.tf_efficientnet_b4'
sync_bn = 'torch'
assert_sync_bn = sync_bn  # protect against overrides somewhere else in the config

model.update(
    backbone=dict(
        type=TIMMBackbone,
        model_name='tf_efficientnet_b4',
        drop_rate=0.0,
        drop_path_rate=0.2,
        #bn_momentum=,  # eps=1e-3, momentum=0.01 from efficient det?
        #bn_eps=, # eps=1e-3, momentum=0.01 from efficient det?
        frozen_stages=-1,
        freeze_stages_fn = None,
        feature_out_norm_cfg=dict(type='LN2d', eps=1e-6),
        out_indices=(1, 2, 3, 4),
        init_cfg=dict(resolve='timm.tf_efficientnet_b4.aa_in1k')),
    neck=dict(in_channels=[32, 56, 160, 448])
)

# This model requires a different optimizer wrapper/settings.
# Config will be merged with/will override, the selected schedule config in train.py
optim_wrapper = dict(
    paramwise_cfg=dict(
        _delete_=True,
        custom_keys=dict(bn=dict(decay_mult=0.))
    )
)
