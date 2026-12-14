from mmengine.config import read_base
from robdet.models.roi_heads.mask_heads.fcn_mask_head import FCNMaskHead_D2_init

with read_base():
    from ._mask_rcnn_fpn import model, model_framework_name, model_neck_name, train_pipeline_LA, test_pipeline_LA

# same as mmdetection but slightly different weight init
model.update(
    neck=dict(init_cfg=dict(type='Caffe2Xavier', layer='Conv2d')),
    roi_head=dict(
        bbox_head=dict(
            init_cfg = [
                dict(type='Normal', std=0.01, override=dict(name='fc_cls')),
                dict(type='Normal', std=0.001, override=dict(name='fc_reg')),
                dict(type='Caffe2Xavier', override=[dict(name='shared_fcs'), dict(name='cls_fcs'), dict(name='reg_fcs')])
            ]),
        mask_head=dict(type=FCNMaskHead_D2_init)
    )
)
