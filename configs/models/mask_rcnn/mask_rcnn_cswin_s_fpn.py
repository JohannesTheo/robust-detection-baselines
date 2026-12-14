# NOTE: we use the cfg from segmentation which, according to the paper, is the same as used for detection
#       see Appendix: Experiment Details https://arxiv.org/pdf/2107.00652
# Source: https://github.com/microsoft/CSWin-Transformer/blob/main/segmentation/configs/cswin/upernet_cswin_small.py
#         https://github.com/microsoft/CSWin-Transformer/blob/main/segmentation/configs/_base/upernet_cswin.py
#         https://github.com/microsoft/CSWin-Transformer/blob/main/segmentation/backbone/cswin_transformer.py#L269

from mmengine.config import read_base

from robdet.models.backbones.cswin_transformer import CSWin
import torch.nn as nn

with read_base():
    from ._mask_rcnn_fpn import model, model_framework_name, model_neck_name, train_pipeline_LA, test_pipeline_LA

model_backbone_name = 'cswin_s'  # short name used for wandb logging and run_name
compatible_backbone_weights = 'mmdet.cswin_s'
sync_bn = None
assert_sync_bn = sync_bn  # protect against overrides somewhere else in the config

model.update(
    backbone=dict(
        type=CSWin,
        embed_dim=64,
        patch_size=4,
        depth=[2,4,32,2],
        num_heads=[2,4,8,16],
        split_size=[1,2,7,7],
        mlp_ratio=4.,
        qkv_bias=True,
        qk_scale=None,
        drop_rate=0.,
        attn_drop_rate=0.,
        drop_path_rate=0.4,
        hybrid_backbone=None,
        norm_layer=nn.LayerNorm,
        use_chk=False,
        frozen_stages=-1,
        init_cfg=dict(resolve='mmdet.cswin_s.ms_in1k')),
        #init_cfg=dict(type='Pretrained', checkpoint=checkpoint_file)),
    neck=dict(in_channels=[64, 128, 256, 512])
)

# This model requires a different optimizer wrapper/settings.
# Config will be merged with/will override, the selected schedule config in train.py
optim_wrapper = dict(
    paramwise_cfg=dict(
        _delete_=True,
        custom_keys=dict(
            absolute_pos_embed=dict(decay_mult=0.),
            relative_position_bias_table=dict(decay_mult=0.),
            norm=dict(decay_mult=0.))
    )
)
