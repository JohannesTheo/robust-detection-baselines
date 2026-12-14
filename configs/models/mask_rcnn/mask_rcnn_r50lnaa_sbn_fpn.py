from mmengine.config import read_base
from robdet.models.backbones.resnet import ResNet_RDB

with read_base():
    from .mask_rcnn_r50_fpn import *

model_backbone_name = 'r50lnaa_sbn'  # short name used for wandb logging and run_name
sync_bn = 'torch'
assert_sync_bn = sync_bn  # protect against overrides somewhere else in the config
model.update(
    backbone=dict(
        type=ResNet_RDB,
        norm_eval=False,  # SyncBN!
        frozen_stages=-1,
        feature_out_norm_cfg=dict(type='LN2d', eps=1e-6),
        feature_out_channels=[256, 512, 1024, 2048],
        features_before_act=False,
    )
)

optim_wrapper = dict(
    paramwise_cfg=dict(
        _delete_=True,
        custom_keys=dict(
            bn=dict(decay_mult=0.),
            )
    )
)
