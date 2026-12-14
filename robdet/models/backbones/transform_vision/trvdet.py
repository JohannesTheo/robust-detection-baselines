# Source: https://github.com/facebookresearch/detectron2/blob/main/detectron2/modeling/backbone/vit.py
#         https://github.com/baaivision/EVA/tree/master/EVA-02/det
# Original License: Apache-2.0 / MIT (see licenses/THIRD_PARTY.md)
# Modified for robdet (ported by Johannes Theodoridis): Wrapped EVA-02 TrV backbone in an MMDet 3.x BaseModule with multi-scale out_indices, frozen_stages/_freeze_stages()/train(), PretrainedInit, and patch/pos/window interpolation.
import copy
from functools import partial
from mmengine.model import BaseModule
from .trv import TrV as TrV_d2
from detectron2.modeling.backbone.utils import get_abs_pos

import torch
from mmengine.model.weight_init import PretrainedInit
from mmengine.logging import print_log
from mmengine.runner.checkpoint import (_load_checkpoint, _load_checkpoint_with_prefix, _load_checkpoint_to_model)


class TrV_d2_RDB(TrV_d2):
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


class TrVDet(BaseModule):
    def __init__(self, *args, unpack_swiglu_weights=False, interpolate_14to16=False, pop_rope_buffers=True, frozen_stages=-1, **kwargs):

        # We can't use partial in mm configs, so we resolve this here
        if kwargs.get('norm_layer', None) is not None:
            norm_kwargs = copy.deepcopy(kwargs['norm_layer'])
            norm_class = norm_kwargs.pop('type')
            kwargs['norm_layer'] = partial(norm_class, **norm_kwargs)

        init_cfg = kwargs.pop('init_cfg', None)
        super().__init__(init_cfg=init_cfg)
        self.d2_model = TrV_d2_RDB(*args, **kwargs)
        self.frozen_stages = frozen_stages
        self.interpolate_14to16 = interpolate_14to16
        self.unpack_swiglu_weights = unpack_swiglu_weights
        self.pop_rope_buffers = pop_rope_buffers

    def forward(self, x):
        return self.d2_model.forward(x)


    def init_weights(self):

        # https://github.com/baaivision/EVA/blob/5623d08bb08a8268c7bc18e1d9b8b4bd651fe4d9/EVA-01/eva/interpolate_patch_14to16.py#L52
        def interpolate_patch_embed(patch_embed, new_size=(16,16)):
            old_shape = patch_embed.shape
            patch_embed = torch.nn.functional.interpolate(patch_embed.float(), size=new_size, mode='bicubic', align_corners=False)
            new_shape = patch_embed.shape
            #print(f"Interpolate patch_embed: {old_shape} -> {new_shape}")
            return patch_embed

        # https://github.com/baaivision/EVA/blob/5623d08bb08a8268c7bc18e1d9b8b4bd651fe4d9/EVA-01/eva/interpolate_patch_14to16.py#L18
        def interpolate_pos_embed(old_pos_embed, new_size=16):
            embedding_size = old_pos_embed.shape[-1]
            num_patches = 196
            num_extra_tokens = 1
            # height (== width) for the checkpoint position embedding
            orig_size = int((old_pos_embed.shape[-2] - num_extra_tokens) ** 0.5)
            # height (== width) for the new position embedding
            new_size = int(num_patches ** 0.5)
            # class_token and dist_token are kept unchanged
            if orig_size != new_size:
                print("Position interpolate from %dx%d to %dx%d" % (orig_size, orig_size, new_size, new_size))
            extra_tokens = old_pos_embed[:, :num_extra_tokens]
            # only the position tokens are interpolated
            pos_tokens = old_pos_embed[:, num_extra_tokens:]
            pos_tokens = pos_tokens.reshape(-1, orig_size, orig_size, embedding_size).permute(0, 3, 1, 2)
            pos_tokens = torch.nn.functional.interpolate(
                pos_tokens.float(), size=(new_size, new_size), mode='bicubic', align_corners=False)
            pos_tokens = pos_tokens.permute(0, 2, 3, 1).flatten(1, 2)
            new_pos_embed = torch.cat((extra_tokens, pos_tokens), dim=1)
            #print(f"Interpolate pos_embed: {old_pos_embed.shape} -> {new_pos_embed.shape}")
            return new_pos_embed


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

                # 0. Unconverted (not interpolated) checkpoints only have 'module' key
                state_dict = checkpoint['state_dict'] if 'state_dict' in checkpoint else checkpoint['module']

                # 1. unpack xops.SwiGLU weights (xformers) - tiny and small pretrained models
                if self.unpack_swiglu_weights:
                    for k in list(state_dict.keys()):
                        if 'w12' in k:
                            w12_weights_or_biases = state_dict.pop(k, None)
                            assert w12_weights_or_biases is not None

                            in_features = w12_weights_or_biases.shape[0]
                            state_dict[k.replace('w12', 'w1')] = w12_weights_or_biases[:int(in_features/2)]
                            state_dict[k.replace('w12', 'w2')] = w12_weights_or_biases[int(in_features/2):]

                # 2. interpolate checkpoint for new window size - tiny and small pretrained models (or larger raw)
                if self.interpolate_14to16:
                    state_dict['patch_embed.proj.weight'] = interpolate_patch_embed(state_dict['patch_embed.proj.weight'])
                    state_dict['pos_embed'] = interpolate_pos_embed(state_dict['pos_embed'])

                # 3. remove rope buffers to avoid unnecessary shape warnings
                if self.pop_rope_buffers:
                    for k in list(state_dict.keys()):
                        if 'rope' in k:
                            state_dict.pop(k)

                _load_checkpoint_to_model(self.d2_model, state_dict, strict=False, logger='current')
                self._is_init = True
            else:
                super().init_weights()


    def train(self, mode=True):
        """Convert the model into training mode while keep layers freezed."""
        super(TrVDet, self).train(mode)
        self.d2_model.train(mode)
        self._freeze_stages()


    def _freeze_stages(self):
        if self.frozen_stages >= 0:
            raise NotImplementedError("Freezing the stages is not implemented yet.")
            # TODO: implement this if needed
