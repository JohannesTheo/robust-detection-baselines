# Source: https://github.com/facebookresearch/detectron2/blob/main/MODEL_ZOO.md

from robdet.models.detectors.d2_wrapper import FileDetectron2Wrapper
from robdet.models.detectors.solo_v2_adet.solov2 import SOLOv2  # trigger d2 registry
from robdet.models.detectors.solo_v2_adet.adet import get_cfg

model_framework_name = 'd2_solo_v2'
model_backbone_name = 'r50'
model_neck_name = 'fpn'

# This will be checked against the pipelines and merged in train.py
train_pipeline_LA=dict(with_bbox=True, with_mask=True)
test_pipeline_LA=dict(with_bbox=True, with_mask=True)

derive_bbox_from_mask = True

compatible_backbone_weights = 'mmdet.resnet50'
sync_bn = None
assert_sync_bn = sync_bn  # protect against overrides somewhere else in the config

model = dict(
    type=FileDetectron2Wrapper,
    get_cfg=get_cfg,
    bgr_to_rgb = False,
    rgb_to_bgr = False,
    d2_config_file='configs/models/detectron2/SOLOv2_R50_3x.yaml',
    checkpoint="https://huggingface.co/ZjuCv/AdelaiDet/resolve/main/SOLOv2_R50_3x.pth",
    adet_checkpoint = True,
    backbone=dict(  # not use, but implemented some checks in train.py so we have to mock this here...
        frozen_stages=-1,
        init_cfg=None)
)
