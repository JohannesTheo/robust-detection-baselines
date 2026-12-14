# Source: https://github.com/facebookresearch/detectron2/blob/main/projects/ViTDet/configs/COCO/cascade_mask_rcnn_swin_b_in21k_50ep.py

from robdet.models.detectors.d2_wrapper import LazyDetectron2Wrapper



model_framework_name = 'd2_cascade_mask_rcnn'
model_backbone_name = 'vitdet_h'
model_neck_name = 'd2_sfp'

# This will be checked against the pipelines and merged in train.py
train_pipeline_LA=dict(with_bbox=True, with_mask=True)
test_pipeline_LA=dict(with_bbox=True, with_mask=True)

compatible_backbone_weights = 'mmdet.resnet50'
sync_bn = None
assert_sync_bn = sync_bn  # protect against overrides somewhere else in the config

model = dict(
    type=LazyDetectron2Wrapper,
    d2_lazy_config_file='ext/detectron2/projects/ViTDet/configs/COCO/cascade_mask_rcnn_swin_b_in21k_50ep.py',
    checkpoint="https://dl.fbaipublicfiles.com/detectron2/ViTDet/COCO/cascade_mask_rcnn_swin_b_in21k/f342979038/model_final_246a82.pkl",
    backbone=dict(  # not use, but implemented some checks in train.py so we have to mock this here...
        frozen_stages=-1,
        init_cfg=None)
)
