# Source: https://github.com/facebookresearch/detectron2/blob/main/MODEL_ZOO.md

from robdet.models.detectors.d2_wrapper import FileDetectron2Wrapper



model_framework_name = 'd2_mask_rcnn'
model_backbone_name = 'r50'
model_neck_name = 'd2_fpn'

# This will be checked against the pipelines and merged in train.py
train_pipeline_LA=dict(with_bbox=True, with_mask=True)
test_pipeline_LA=dict(with_bbox=True, with_mask=True)

compatible_backbone_weights = 'mmdet.resnet50'
sync_bn = None
assert_sync_bn = sync_bn  # protect against overrides somewhere else in the config

model = dict(
    type=FileDetectron2Wrapper,
    bgr_to_rgb = False,
    rgb_to_bgr = False,
    d2_config_file='ext/detectron2/configs/COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml',
    checkpoint="https://dl.fbaipublicfiles.com/detectron2/COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x/137849600/model_final_f10217.pkl",
    backbone=dict(  # not use, but implemented some checks in train.py so we have to mock this here...
        frozen_stages=-1,
        init_cfg=None)
)
