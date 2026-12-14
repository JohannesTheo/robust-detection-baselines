# Adapted from Detectron2 (Apache-2.0): MMDet 3.x BaseModule wrapper around Detectron2 ViT / ViT_deit_3 with multi-scale out_indices and PretrainedInit.
from functools import partial
from mmengine.model import BaseModule
from detectron2.modeling.backbone import ViT as ViT_d2
from detectron2.modeling.backbone.utils import get_abs_pos

from mmengine.model.weight_init import PretrainedInit
from mmengine.logging import print_log
from mmengine.runner.checkpoint import (_load_checkpoint, _load_checkpoint_with_prefix, _load_checkpoint_to_model)

from robdet.models.backbones.vit_deit3 import ViT_deit_3 as ViT_d3


class ViT_d2_RDB(ViT_d2):
    '''
    NOTE: Detectron 2 ViT only returns last feature map as ViTDet uses SimpleFeaturePyramid.
          We extend the forward function to return other intermediates as well if requested.
          This allows us to run experiments with different FPN variants as done in the paper.

        When using as '4-stages' variant:

            XCiT: (https://github.com/facebookresearch/xcit/tree/main/detection/configs/xcit)
                - 3,  5,  7, 11 (depth=12)
                - 7, 11, 15, 23 (depth=24)

            VitDet: (global attention layers):
                - 2,  5,  8, 11 (depth=12)
                - 5, 11, 17, 23 (depth=24)
                - 7, 15, 23, 31 (depth=32)
    '''
    def __init__(self, *args, out_indices=(11,), **kwargs):
        super().__init__(*args, **kwargs)
        self.out_indices = out_indices

    def forward(self, x):

        x = self.patch_embed(x)
        if self.pos_embed is not None:
            x = x + get_abs_pos(
                self.pos_embed, self.pretrain_use_cls_token, (x.shape[1], x.shape[2])
            )
        outputs = []
        for i, blk in enumerate(self.blocks):
            x = blk(x)
            if i in self.out_indices:
                outputs.append(x.permute(0, 3, 1, 2).contiguous())  # BHWC -> BCHW
        return outputs


class ViT_d3_RDB(ViT_d3):
    '''
    Same as d2 implementation but adapted for deit 3 models v2, uses layer scale
    '''
    def __init__(self, *args, out_indices=(11,), **kwargs):
        super().__init__(*args, **kwargs)
        self.out_indices = out_indices

    def forward(self, x):

        x = self.patch_embed(x)
        if self.pos_embed is not None:
            x = x + get_abs_pos(
                self.pos_embed, self.pretrain_use_cls_token, (x.shape[1], x.shape[2])
            )
        outputs = []
        for i, blk in enumerate(self.blocks):
            x = blk(x)
            if i in self.out_indices:
                outputs.append(x.permute(0, 3, 1, 2).contiguous())  # BHWC -> BCHW
        return outputs


class ViTDet(BaseModule):
    def __init__(self, *args, frozen_stages=-1, **kwargs):

        # We can't use partial in mm configs, so we resolve this here
        if kwargs.get('norm_layer', None) is not None:
            norm_class = kwargs['norm_layer'].pop('type')
            kwargs['norm_layer'] = partial(norm_class, **kwargs['norm_layer'])

        init_cfg = kwargs.pop('init_cfg', None)
        super().__init__(init_cfg=init_cfg)
        if kwargs.pop('use_deit3_blocks', False):
            self.d2_model = ViT_d3_RDB(*args, **kwargs)
        else:
            self.d2_model = ViT_d2_RDB(*args, **kwargs)
        self.frozen_stages = frozen_stages

    def forward(self, x):
        return self.d2_model.forward(x)


    def init_weights(self):
        if self.init_cfg is None:
                super().init_weights()
        else:
            #from detectron2.checkpoint import DetectionCheckpointer
            #checkpointer = DetectionCheckpointer(model=self.d2_model)
            #checkpointer.load(self.init_cfg['checkpoint'], checkpointables=[])
            init_fn = self.init_cfg.get('type', None)
            if init_fn is PretrainedInit:
                # from here, we replicate what PretrainedInit does but,
                # we modify the state_dict before loading it to the model!
                checkpoint = self.init_cfg.pop('checkpoint', None)
                prefix = self.init_cfg.pop('prefix', None)
                map_location = self.init_cfg.pop('map_location', 'cpu')
                if prefix is None:
                    print_log(f'load model from: {checkpoint}', logger='current')
                    checkpoint = _load_checkpoint(checkpoint, map_location=map_location)
                else:
                    print_log(f'load {prefix} in model from: {checkpoint}', logger='current')
                    checkpoint = _load_checkpoint_with_prefix(prefix, checkpoint, map_location=map_location)
                _load_checkpoint_to_model(self.d2_model, checkpoint, strict=False, logger='current')
                self._is_init = True
            else:
                super().init_weights()


    def train(self, mode=True):
        """Convert the model into training mode while keep layers freezed."""
        super(ViTDet, self).train(mode)
        self.d2_model.train(mode)
        self._freeze_stages()


    def _freeze_stages(self):
        if self.frozen_stages >= 0:
            raise NotImplementedError("Freezing the stages is not implemented yet.")
            # TODO: implement this if needed
