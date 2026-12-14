from mmdet.registry import MODELS
from mmpretrain.models import TIMMBackbone as TIMMBackbone_mmpretrain
from torch.nn.modules.batchnorm import _BatchNorm
from mmpretrain.models.utils import build_norm_layer
from timm.models._pretrained import PretrainedCfg

from robdet.engine.runner.checkpoint import load_from_safer_google_drive
from timm.layers import set_fused_attn


@MODELS.register_module()
class TIMMBackbone(TIMMBackbone_mmpretrain):
    """
    This wrapper extends the mmpretrain wrapper with additional features for mmdetection.

    - We can load local checkpoints which makes features_only=True easier for custom models, see below.
    - We can freeze batch norm layers
    - We can apply a normalization layer to the output features
    - We can freeze stages of the backbone
    - We can convert NHWC to NCHW (some models require this)

    NOTE: loading from a local checkpoint is not necessary for all models, but it makes features_only=True easier for
          custom models that are not registered in timm, e.g. RobustCNN. Also if you work in offline environments.

    NOTE: Not all timm models can be used right away just with features_only=True!
          In particular, ViT models such as MViTv2 have a slightly different implementation
          for detection tasks. Make sure to check and ensure that the model is actually compatible!
    """

    def __init__(self,
                 *args,
                 batch_norm_eval=False,
                 batch_norm_grad=True,
                 frozen_stages=-1,
                 freeze_stages_fn=None,
                 feature_out_norm_cfg=None, #e.g. dict(type='LN2d', eps=1e-6) from a cfg
                 nhwc_to_nchw=False,
                 use_fused_sdpa=True,
                 **kwargs):

        # configure timm sdpa usage
        set_fused_attn(use_fused_sdpa)

        # translate mmdet init_cfg to timm kwargs
        init_cfg = kwargs.pop('init_cfg', None)
        assert (init_cfg is None or isinstance(init_cfg, str)), f"init_cfg must be a string or None for TIMMBackbone_RDB, not {type(init_cfg)}"

        if init_cfg is None:
            pretrained = False
            pretrained_cfg = None
            pretrained_cfg_overlay = None
        else:
            pretrained = True

            # we distinguish between timm native weights and weights loaded explicitly from a source, e.g. gdrive
            # the latter case is required when a model uses timm but the weights are not part of the timm registry!
            if init_cfg.startswith('gdrive://'):
                pretrained_cfg = PretrainedCfg()
                pretrained_cfg_overlay = dict(file=load_from_safer_google_drive(init_cfg, only_download=True))
            else:
                # native timm weights, init_cfg should be a pretrained_tag, e.g. 'in1k'
                pretrained_cfg = init_cfg
                pretrained_cfg_overlay = None

        # Ensure custom timm-registered backbones (e.g. hieradet) are registered on demand
        model_name = args[0] if args else kwargs.get('model_name', '')
        if isinstance(model_name, str) and model_name.startswith('hieradet'):
            from . import hieradet  # noqa: F401

        # TIMM kwargs and init
        kwargs['pretrained'] = pretrained                           # True or False
        kwargs['pretrained_cfg'] = pretrained_cfg                   # String or empty cfg for custom load
        kwargs['pretrained_cfg_overlay']=pretrained_cfg_overlay     #   None or dict      for custom load 
        kwargs['init_cfg'] = None                                   # always None
        super().__init__(*args, features_only=True, **kwargs)

        # EXTRA FEATURES
        self.batch_norm_eval = batch_norm_eval
        self.batch_norm_grad = batch_norm_grad
        self.frozen_stages = frozen_stages
        self.freeze_stages_fn = freeze_stages_fn
        self.feature_out_norm_cfg=feature_out_norm_cfg
        self.nhwc_to_nchw = nhwc_to_nchw

        # If requested, apply a norm to the output features
        if self.feature_out_norm_cfg is not None:
            feature_info = getattr(self.timm_model, 'feature_info', None)
            assert feature_info is not None, "Feature info is not available for this model."

            for i, channels in enumerate(feature_info.channels()):
                norm_layer = build_norm_layer(self.feature_out_norm_cfg, channels)
                self.add_module(f'norm{i}', norm_layer)

        # If requested, freeze the batch norm layers (similar to FrozenBatchNorm2d)
        if not self.batch_norm_grad:
            for m in self.modules():
                if isinstance(m, _BatchNorm):
                    for param in m.parameters():
                        param.requires_grad = False

        self._freeze_stages()


    def forward(self, x):
        features = super().forward(x)

        if self.nhwc_to_nchw:
            features = [f.permute(0, 3, 1, 2).contiguous() for f in features]

        if self.feature_out_norm_cfg is not None:
            out = []
            for i, f in enumerate(features):
                out.append(getattr(self, f'norm{i}')(f))
            features = tuple(out)
        return features


    def train(self, mode=True):
        """Convert the model into training mode while keep layers freezed."""
        super(TIMMBackbone, self).train(mode)
        self.timm_model.train(mode)
        self._freeze_stages()

        if mode and self.batch_norm_eval:
            for m in self.modules():
                # trick: eval have effect on BatchNorm only
                if isinstance(m, _BatchNorm):
                    m.eval()


    def _freeze_stages(self):
        if self.frozen_stages >= 0:
            if self.freeze_stages_fn is None:
                raise NotImplementedError(f"Please provide a freeze_stages_fn for this model.")
            self.freeze_stages_fn(self.timm_model, self.frozen_stages)
