from mmengine.config import read_base

with read_base():
    from .mask_rcnn_r50_fpn import *

model_backbone_name = 'r50f_sbn'  # short name used for wandb logging and run_name
sync_bn = 'torch'
assert_sync_bn = sync_bn  # protect against overrides somewhere else in the config
model.update(
    backbone=dict(
        norm_eval=False  # SyncBN!
    )
)

# Mask R-CNN with ResNet doesn't do this but almost every other model, including Swin Transformer, does.
# Let's test this :)
optim_wrapper = dict(
    paramwise_cfg=dict(
        _delete_=True,
        custom_keys=dict(
            bn=dict(decay_mult=0.)
            )
    )
)
