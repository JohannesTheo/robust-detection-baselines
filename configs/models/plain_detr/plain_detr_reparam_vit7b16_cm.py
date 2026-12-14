# Source: https://github.com/facebookresearch/dinov3/blob/main/dinov3/eval/detection/config.py

from mmdet.models.data_preprocessors.data_preprocessor import \
    DetDataPreprocessor

from robdet.models.detectors.dinov3_plain_detr_wrapper import Dinov3PlainDETRWrapper

# used for wandb logging and run_name
model_framework_name = 'plain_detr_reparam'
model_neck_name = 'cm'
model_backbone_name = 'vit7b16'
compatible_backbone_weights = 'mmdet.vit7b16'  # ignored
sync_bn = None
assert_sync_bn = sync_bn  # protect against overrides somewhere else in the config

# This will be checked against the pipelines and merged in train.py
train_pipeline_LA=dict(with_bbox=True)
test_pipeline_LA=dict(with_bbox=True)

model = dict(
    type=Dinov3PlainDETRWrapper,
    data_preprocessor=dict(
        type=DetDataPreprocessor,
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        bgr_to_rgb=True,
        pad_size_divisor=1),
    repo_or_dir='ext/dinov3',
    model_str='dinov3_vit7b16_de',
    weights="weights/dinov3/dinov3_vit7b16_coco_detr_head-b0235ff7.pth",
    backbone_weights="weights/dinov3/dinov3_vit7b16_pretrain_lvd1689m-a955f4ea.pth",
    # just to make train.py happy
    backbone=dict(
        type=None,                                        # ignored
        frozen_stages=-1,                                 # ignored
        init_cfg=dict(resolve='mmdet.vit7b16.dinov3')) # ignored
)
