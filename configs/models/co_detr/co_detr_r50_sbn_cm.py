from mmengine.config import read_base

with read_base():
    from .co_detr_r50_cm import *

model_backbone_name = 'r50_sbn'  # short name used for wandb logging and run_name
sync_bn = 'torch'
assert_sync_bn = sync_bn  # protect against overrides somewhere else in the config
model.update(
    backbone=dict(
        norm_eval=False  # SyncBN!
    )
)

# {"coco/bbox_mAP": [1]  0.343,
# {"coco/bbox_mAP": [2]  0.393,
# {"coco/bbox_mAP": [3]  0.423,
# {"coco/bbox_mAP": [4]  0.435,
# {"coco/bbox_mAP": [5]  0.447,
# {"coco/bbox_mAP": [6]  0.462,
# {"coco/bbox_mAP": [7]  0.467,
# {"coco/bbox_mAP": [8]  0.474,
# {"coco/bbox_mAP": [9]  0.474,
# {"coco/bbox_mAP": [10] 0.482,
# {"coco/bbox_mAP": [11] 0.491,
# {"coco/bbox_mAP": [12] 0.52,
