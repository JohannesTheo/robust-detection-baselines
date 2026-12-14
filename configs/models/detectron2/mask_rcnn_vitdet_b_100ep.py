# Source: https://github.com/facebookresearch/detectron2/blob/main/projects/ViTDet/configs/COCO/mask_rcnn_vitdet_b_100ep.py

from robdet.models.detectors.d2_wrapper import LazyDetectron2Wrapper



model_framework_name = 'd2_mask_rcnn'
model_backbone_name = 'vitdet_b'
model_neck_name = 'd2_sfp'

# This will be checked against the pipelines and merged in train.py
train_pipeline_LA=dict(with_bbox=True, with_mask=True)
test_pipeline_LA=dict(with_bbox=True, with_mask=True)

compatible_backbone_weights = 'mmdet.resnet50'
sync_bn = None
assert_sync_bn = sync_bn  # protect against overrides somewhere else in the config

model = dict(
    type=LazyDetectron2Wrapper,
    d2_lazy_config_file='ext/detectron2/projects/ViTDet/configs/COCO/mask_rcnn_vitdet_b_100ep.py',
    checkpoint="https://dl.fbaipublicfiles.com/detectron2/ViTDet/COCO/mask_rcnn_vitdet_b/f325346929/model_final_61ccd1.pkl",
    backbone=dict(  # not use, but implemented some checks in train.py so we have to mock this here...
        frozen_stages=-1,
        init_cfg=None)
)

# NOTE: Resize backend makes a difference!
# 51.6	45.9  - reported
# 51.67 45.92 - cv2      0.5167145570094998 - better
# 51.64 45.92 - pillow   0.5164192711586026
