# Source: https://github.com/rayleizhu/BiFormer/blob/public_release/object_detection/models_mm/biformer_mm.py
# Original License: MIT (https://github.com/rayleizhu/BiFormer/blob/public_release/LICENSE)
# Modified for robdet (ported by Johannes Theodoridis): Ported to MMDet 3.x / MMEngine; added use_fused_sdpa, out_indices, frozen_stages, _freeze_stages(), and PretrainedInit checkpoint loading.
# --------------------------------------------------------
import torch
import torch.nn as nn
#from mmcv_custom import load_checkpoint
#from mmdet.models.builder import BACKBONES
from mmdet.registry import MODELS
#from mmdet.utils import get_root_logger
#from models_cls.biformer import BiFormer
from .biformer import BiFormer
#from timm.models.layers import LayerNorm2d
from timm.layers import LayerNorm2d


from mmengine.registry import MODELS
from mmengine.logging import print_log, MMLogger
from mmengine.model.weight_init import PretrainedInit
from mmengine.runner.checkpoint import (_load_checkpoint, _load_checkpoint_with_prefix, _load_checkpoint_to_model)

@MODELS.register_module()
class BiFormer_mm(BiFormer):
    def __init__(self, pretrained=None, norm_eval=True, disable_bn_grad=False, use_fused_sdpa=True, frozen_stages=-1,
                 out_indices=(0, 1, 2, 3), **kwargs):
        super().__init__(use_fused_sdpa=use_fused_sdpa, **kwargs)
        self.frozen_stages = frozen_stages
        self.out_indices = out_indices

        # step 1: remove unused segmentation head & norm
        del self.head # classification head
        del self.norm # head norm

        # step 2: add extra norms for dense tasks
        self.extra_norms = nn.ModuleList()
        for i in range(4):
            if i in self.out_indices:
                self.extra_norms.append(LayerNorm2d(self.embed_dim[i]))
            else:
                self.extra_norms.append(None)

        # step 3: initialization & load ckpt
        self.apply(self._init_weights)
        #self.init_weights(pretrained=pretrained)

        # step 4: freeze bn
        self.norm_eval = norm_eval
        if disable_bn_grad:
            for m in self.modules():
                if isinstance(m, nn.BatchNorm2d):
                    for param in m.parameters():
                        param.requires_grad = False

        # NEW: step 5: freeze stages
        self._freeze_stages()

    # NEW:
    def _freeze_stages(self):
        if self.frozen_stages >= 0:
            raise NotImplementedError("Freezing the stages is not implemented yet.")
            # TODO: implement this if needed

    # NEW
    def init_weights(self):
        if self.init_cfg is None:
                super().init_weights()
        else:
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

                checkpoint = _mmcv_custom_checkpoint_modification(checkpoint, self)

                # finally, load the modified state_dict to the model
                _load_checkpoint_to_model(self, checkpoint, strict=False, logger='current')
                self._is_init = True
            else:
                super().init_weights()


    # OLD
    '''
    def init_weights(self, pretrained):
        if isinstance(pretrained, str):
            logger = get_root_logger()
            logger.info(f'Load pretrained model from {pretrained}') 
            load_checkpoint(self, pretrained, map_location='cpu', strict=False, logger=logger)
    '''

    def forward_features(self, x: torch.Tensor):
        out = []
        for i in range(4):
            x = self.downsample_layers[i](x)
            x = self.stages[i](x)
            # NOTE: in the version before submission:
            # x = self.extra_norms[i](x)
            # out.append(x)
            if i in self.out_indices:
                out.append(self.extra_norms[i](x).contiguous())
        return tuple(out)

    def forward(self, x:torch.Tensor):
        return self.forward_features(x)

    def train(self, mode=True):
        """Convert the model into training mode while keep normalization layer
        freezed."""
        super().train(mode)
        if mode and self.norm_eval:
            for m in self.modules():
                # trick: eval have effect on BatchNorm only
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()


def _mmcv_custom_checkpoint_modification(checkpoint, model):
    # https://github.com/rayleizhu/BiFormer/blob/public_release/object_detection/mmcv_custom/checkpoint.py#L286
    logger = MMLogger.get_current_instance()

    # get state_dict from checkpoint
    if 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    elif 'model' in checkpoint:
        state_dict = checkpoint['model']
    else:
        state_dict = checkpoint
    # strip prefix of state_dict
    if list(state_dict.keys())[0].startswith('module.'):
        state_dict = {k[7:]: v for k, v in state_dict.items()}

    # for MoBY, load model of online branch
    if sorted(list(state_dict.keys()))[0].startswith('encoder'):
        state_dict = {k.replace('encoder.', ''): v for k, v in state_dict.items() if k.startswith('encoder.')}

    # reshape absolute position embedding
    if state_dict.get('absolute_pos_embed') is not None:
        absolute_pos_embed = state_dict['absolute_pos_embed']
        N1, L, C1 = absolute_pos_embed.size()
        N2, C2, H, W = model.absolute_pos_embed.size()
        if N1 != N2 or C1 != C2 or L != H*W:
            logger.warning("Error in loading absolute_pos_embed, pass")
        else:
            state_dict['absolute_pos_embed'] = absolute_pos_embed.view(N2, H, W, C2).permute(0, 3, 1, 2)

    # interpolate position bias table if needed
    relative_position_bias_table_keys = [k for k in state_dict.keys() if "relative_position_bias_table" in k]
    for table_key in relative_position_bias_table_keys:
        table_pretrained = state_dict[table_key]
        table_current = model.state_dict()[table_key]
        L1, nH1 = table_pretrained.size()
        L2, nH2 = table_current.size()
        if nH1 != nH2:
            logger.warning(f"Error in loading {table_key}, pass")
        else:
            if L1 != L2:
                S1 = int(L1 ** 0.5)
                S2 = int(L2 ** 0.5)
                table_pretrained_resized = F.interpolate(
                     table_pretrained.permute(1, 0).view(1, nH1, S1, S1),
                     size=(S2, S2), mode='bicubic')
                state_dict[table_key] = table_pretrained_resized.view(nH2, L2).permute(1, 0)

    return dict(state_dict=state_dict)
