from mmengine.config import read_base

with read_base():
    from .dino_r50_cm import *

model_backbone_name = 'r50_sbn'  # short name used for wandb logging and run_name
sync_bn = 'torch'
assert_sync_bn = sync_bn  # protect against overrides somewhere else in the config
model.update(
    backbone=dict(
        norm_eval=False  # SyncBN!
    )
)

#  {"coco/bbox_mAP": [1]  0.281,
#  {"coco/bbox_mAP": [2]  0.358,
#  {"coco/bbox_mAP": [3]  0.394,
#  {"coco/bbox_mAP": [4]  0.405,
#  {"coco/bbox_mAP": [5]  0.424,
#  {"coco/bbox_mAP": [6]  0.435,
#  {"coco/bbox_mAP": [7]  0.445,
#  {"coco/bbox_mAP": [8]  0.448,
#  {"coco/bbox_mAP": [9]  0.455,
#  {"coco/bbox_mAP": [10] 0.456,
#  {"coco/bbox_mAP": [11] 0.461,
#  {"coco/bbox_mAP": [12] 0.501,
