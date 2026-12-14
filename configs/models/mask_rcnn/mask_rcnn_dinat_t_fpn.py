# Source: https://github.com/SHI-Labs/Neighborhood-Attention-Transformer/blob/main/detection/configs/dinat/mask_rcnn_dinat_tiny_3x_coco.py
#         https://github.com/SHI-Labs/Neighborhood-Attention-Transformer/blob/main/detection/configs/_base_/models/mask_rcnn_dinat.py
#         https://github.com/SHI-Labs/Neighborhood-Attention-Transformer/blob/main/detection/nat.py#L218

from mmengine.config import read_base

from robdet.models.backbones.nat import DiNAT

with read_base():
    from ._mask_rcnn_fpn import model, model_framework_name, model_neck_name, train_pipeline_LA, test_pipeline_LA

model_backbone_name = 'dinat_t'  # short name used for wandb logging and run_name
compatible_backbone_weights = 'mmdet.dinat_t'
sync_bn = None
assert_sync_bn = sync_bn  # protect against overrides somewhere else in the config

model.update(
    backbone=dict(
        type=DiNAT,
        embed_dim=64,
        mlp_ratio=3.0,
        depths=[3, 4, 18, 5],
        num_heads=[2, 4, 8, 16],
        drop_path_rate=0.2,
        kernel_size=7,
        dilations=[[1, 28, 1], [1, 7, 1, 14], [1, 3, 1, 5, 1, 7, 1, 3, 1, 5, 1, 7, 1, 3, 1, 5, 1, 7], [1, 3, 1, 3, 1]],
        # ARGS from _base_ cfg
        out_indices=(0, 1, 2, 3),
        qkv_bias=True,
        qk_scale=None,
        drop_rate=0.,
        attn_drop_rate=0.,
        in_patch_size=4,
        frozen_stages=-1,
        init_cfg=dict(resolve='mmdet.dinat_t.sl_in1k')),
        #init_cfg=dict(type=PretrainedInit, checkpoint="...")),
    neck=dict(in_channels=[64, 128, 256, 512])
)

# This model requires a different optimizer wrapper/settings.
# Config will be merged with/will override, the selected schedule config in train.py
optim_wrapper = dict(
    paramwise_cfg=dict(
        _delete_=True,
        norm_decay_mult=0.,
        custom_keys=dict(
            rpb=dict(decay_mult=0.),
            norm=dict(decay_mult=0.)
            )
    )
)
