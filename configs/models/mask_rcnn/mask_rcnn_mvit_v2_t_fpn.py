# Source: https://github.com/facebookresearch/detectron2/blob/9604f5995cc628619f0e4fd913453b4d7d61db3f/detectron2/modeling/backbone/mvit.py#L271
#         https://github.com/facebookresearch/detectron2/blob/main/projects/MViTv2/configs/mask_rcnn_mvitv2_t_3x.py

from mmengine.config import read_base

from torch import nn
from robdet.models.backbones.mvit import MViT
from mmengine.model.weight_init import PretrainedInit

with read_base():
    from ._mask_rcnn_fpn import model, model_framework_name, model_neck_name, train_pipeline_LA, test_pipeline_LA

model_backbone_name = 'mvit_v2_t'  # short name used for wandb logging and run_name
compatible_backbone_weights = 'd2.mvit_v2_t'
sync_bn = None
assert_sync_bn = sync_bn  # protect against overrides somewhere else in the config

model.update(
    backbone=dict(
        type=MViT,
        embed_dim=96,
        depth=10,
        num_heads=1,
        last_block_indexes=(0, 2, 7, 9),
        residual_pooling=True,
        drop_path_rate=0.2,
        norm_layer=dict(type=nn.LayerNorm, eps=1e-6),
        out_features=("scale2", "scale3", "scale4", "scale5"),
        frozen_stages=-1,
        init_cfg=dict(resolve='d2.mvit_v2_t.fb_in1k')),
        #init_cfg=dict(type=PretrainedInit, checkpoint='https://dl.fbaipublicfiles.com/detectron2/ImageNetPretrained/mvitv2/MViTv2_T_in1k.pyth')),
        #init_cfg=None),
    neck=dict(in_channels=[96, 192, 384, 768]),
    roi_head=dict(
        bbox_roi_extractor=dict(roi_layer=dict(use_torchvision=True)),
        mask_roi_extractor=dict(roi_layer=dict(use_torchvision=True))
    )
)

# This model requires a different optimizer wrapper/settings.
# Config will be merged with/will override, the selected schedule config in train.py
optim_wrapper = dict(
    paramwise_cfg=dict(
        _delete_=True,
        custom_keys=dict(
                pos_embed=dict(decay_mult=0.0),
                rel_pos_h=dict(decay_mult=0.0),
                rel_pos_w=dict(decay_mult=0.0),
                norm=dict(decay_mult=0.0))
    )
)
