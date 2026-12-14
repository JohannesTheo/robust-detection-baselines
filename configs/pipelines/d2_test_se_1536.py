# Default test pipeline with shortest edge resize, see test_ms_* for multiscale testing!
# Source: https://github.com/open-mmlab/mmdetection/blob/main/mmdet/configs/_base_/datasets/coco_instance.py#L38

from mmcv.transforms.loading import LoadImageFromFile
from mmdet.datasets.transforms.formatting import PackDetInputs
from mmdet.datasets.transforms.loading import LoadAnnotations
from mmdet.datasets.transforms.transforms import Resize

test_pipeline_name = 'se_1536'  # used for wandb logging and run_name
test_pipeline = [
    dict(type=LoadImageFromFile, backend_args=None),  # update dynamically in train.py
    dict(type=Resize, scale=(50000, 1536), keep_ratio=True, backend='pillow'),  # NOTE: Detectron 2 uses pillow to for Resize!
    dict(type=LoadAnnotations), # with_bbox=, with_mask= and with_segm= will be set in train.py as it depends on the model!
    dict(type=PackDetInputs,
         meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape', 'scale_factor'))
]
'''
FOR DINOv2: Put this to mmcv/mmcv/image/gemoemtric.py in imrescale in between rescale_size and imresize!!!

# NEW - DINOv3 rounding up to patch size
new_h, new_w = new_size
new_h = math.ceil(new_h / 16) * 16
new_w = math.ceil(new_w / 16) * 16
new_size = (new_h, new_w)
#######################
'''
