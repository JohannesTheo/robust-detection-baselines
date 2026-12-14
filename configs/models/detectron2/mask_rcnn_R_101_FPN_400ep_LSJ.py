# Source: https://github.com/facebookresearch/detectron2/blob/main/configs/new_baselines/mask_rcnn_R_101_FPN_400ep_LSJ.py

from robdet.models.detectors.d2_wrapper import LazyDetectron2Wrapper



model_framework_name = 'd2_mask_rcnn'
model_backbone_name = 'r101'
model_neck_name = 'd2_fpn'

# This will be checked against the pipelines and merged in train.py
train_pipeline_LA=dict(with_bbox=True, with_mask=True)
test_pipeline_LA=dict(with_bbox=True, with_mask=True)

compatible_backbone_weights = 'mmdet.resnet50'
sync_bn = None
assert_sync_bn = sync_bn  # protect against overrides somewhere else in the config

model = dict(
    type=LazyDetectron2Wrapper,
    bgr_to_rgb = False,
    rgb_to_bgr = False,
    d2_lazy_config_file='ext/detectron2/configs/new_baselines/mask_rcnn_R_101_FPN_400ep_LSJ.py',
    checkpoint="https://dl.fbaipublicfiles.com/detectron2/new_baselines/mask_rcnn_R_101_FPN_400ep_LSJ/42073830/model_final_f96b26.pkl",
    backbone=dict(  # not use, but implemented some checks in train.py so we have to mock this here...
        frozen_stages=-1,
        init_cfg=None)
)
#
# NOTE: Resize backend makes a difference!
# 48.9	43.7  - reported
# 48.84 43.72 - cv2      0.48842480106969255
# 48.9  43.74 - pillow   0.48901179179669324 - better
