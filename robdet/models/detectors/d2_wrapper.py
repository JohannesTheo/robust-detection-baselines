
from collections.abc import Mapping
from typing import Callable, List, Optional, Union

from torch import nn
from mmdet.registry import MODELS
from mmdet.utils import ConfigType, OptMultiConfig, OptConfigType
from mmdet.models.detectors import Detectron2Wrapper
from mmdet.models.detectors.d2_wrapper import _to_cfgnode_list

from mmengine.model.weight_init import PretrainedInit
from mmengine.logging import print_log
from mmengine.runner.checkpoint import (_load_checkpoint, _load_checkpoint_with_prefix, _load_checkpoint_to_model)

try:
    import detectron2
    from detectron2.config import get_cfg as d2_get_cfg, CfgNode
    from detectron2.modeling import build_model as d2_build_model, MMDetBackbone, BACKBONE_REGISTRY
    from detectron2.layers import ShapeSpec
    from detectron2.utils.events import EventStorage

    class MMDetBackbone_RDB(MMDetBackbone):
        """
        They wrote a wrapper but forgot size_divisibility and padding_constraints so we add that here...

        NOTE: both can we unused when using mmdet preprocessor but are required to avoid runtime errors.
        """
        def __init__(
            self,
            backbone: Union[nn.Module, Mapping],
            neck: Union[nn.Module, Mapping, None] = None,
            *,
            output_shapes: List[ShapeSpec],
            output_names: Optional[List[str]] = None,
            size_divisibility: int = 0,
            square_pad: int| bool = 0,
        ):
            super().__init__(backbone=backbone,
                             neck=neck,
                             output_shapes=output_shapes,
                             output_names=output_names)
            self._size_divisibility = size_divisibility
            self._square_pad = square_pad

        @property
        def size_divisibility(self):
            return self._size_divisibility

        @property
        def padding_constraints(self):
            return { "size_divisibility": self._size_divisibility, "square_size": self._square_pad }


    @BACKBONE_REGISTRY.register()
    def build_mmdet_backbone_and_neck(cfg, input_shape: ShapeSpec):
        """
        Args:
            cfg: a detectron2 CfgNode

        Returns:
            backbone (Backbone): backbone module, must be a subclass of :class:`Backbone`.
        """
        # We build mmdet backbone and neck here because the d2 MMDetBackbone wrapper
        # uses an outdated mmdet API otherwise...
        backbone = MMDetBackbone_RDB(
            backbone=MODELS.build(cfg.MODEL.MM_BACKBONE),
            neck=MODELS.build(cfg.MODEL.MM_NECK),
            output_shapes=cfg.MODEL.MM_OUTPUT_SHAPES,
            output_names=cfg.MODEL.MM_OUTPUT_NAMES,
        )
        return backbone
except ImportError:
    detectron2 = None
    d2_get_cfg = None


class Detectron2Wrapper_RDB(Detectron2Wrapper):
    """
    Wrapper for detectron2 detectors with mmdet backbone + neck (wrapped again for d2)

    Checkpoint loading is done with mmdet init_cfg!
    """
    def __init__(self,
                 backbone: ConfigType,
                 neck: ConfigType,
                 output_strides: List[int],
                 output_names: List[str],
                 detector: ConfigType,
                 data_preprocessor: OptConfigType = None,
                 bgr_to_rgb: bool = False,
                 rgb_to_bgr: bool = False,
                 #size_divisibility: int = 32,
                 get_cfg: Callable = d2_get_cfg,
                 init_cfg: OptMultiConfig = None
                 ) -> None:
        # New asserts
        assert detector['BACKBONE']['NAME'] == 'build_mmdet_backbone_and_neck', 'This d2 wrapper only supports mmdet backbones'
        assert neck['num_outs'] == len(output_names), 'Neck num_outs must match len(output_names)'

        # This part is similar to Detectron2Wrapper.__init__ but, we skip its __init__ and call
        # the grandparent directly to avoid Detectron2Wrapper building a model already.
        # We also allow to use mmdet data_preprocessor instead of d2 normalization, see also assert later.
        if detectron2 is None:
            raise ImportError('Please install Detectron2 first')
        assert not (bgr_to_rgb and rgb_to_bgr), ('`bgr2rgb` and `rgb2bgr` cannot be set to True at the same time')
        super(Detectron2Wrapper, self).__init__(data_preprocessor=data_preprocessor, init_cfg=init_cfg)
        self._channel_conversion = (rgb_to_bgr or bgr_to_rgb) and (data_preprocessor is None)

        # This part is again similar to Detectron2Wrapper but, different get_cfg functions can be passed as arg and,
        # mmdet backbone and neck cfgs are inserted as dicts here to avoid errors in merging.
        # In general, reading a cfg and initialize the model is done as documented here:
        # https://github.com/facebookresearch/detectron2/blob/main/tools/train_net.py#L116
        # https://github.com/facebookresearch/detectron2/blob/main/tools/train_net.py#L128
        # https://github.com/open-mmlab/mmdetection/blob/main/mmdet/models/detectors/d2_wrapper.py#L124
        self.cfg = get_cfg()
        cfgnode_list, _ = _to_cfgnode_list(detector, father_name='MODEL')
        self.cfg.merge_from_list(cfgnode_list)

        # We add the mmdet backbone and neck settings manually to avoid errors during merging
        self.cfg.MODEL.MM_BACKBONE = CfgNode(backbone.to_dict())
        self.cfg.MODEL.MM_NECK = CfgNode(neck.to_dict())
        self.cfg.MODEL.MM_OUTPUT_SHAPES = [ShapeSpec(channels=neck['out_channels'], stride=s) for s in output_strides]
        self.cfg.MODEL.MM_OUTPUT_NAMES = output_names

        if data_preprocessor is not None:
            assert all([m == 0.0 for m in self.cfg.MODEL.PIXEL_MEAN]), "Either use mmdet data_preprocessor OR d2 normalization but not both!"
            assert all([m == 1.0 for m in self.cfg.MODEL.PIXEL_STD]),  "Either use mmdet data_preprocessor OR d2 normalization but not both!"

        self.cfg.freeze()
        self.d2_model = d2_build_model(self.cfg)
        self.storage = EventStorage()


    def init_weights(self) -> None:

        if self.init_cfg is None:
            # actually redundant because d2s MMDetBackbone wrapper will have called these already
            self.d2_model.backbone.backbone.init_weights()
            self.d2_model.backbone.neck.init_weights()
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
                _load_checkpoint_to_model(self.d2_model, checkpoint, strict=False, logger='current')
                self._is_init = True
            else:
                # actually redundant because d2s MMDetBackbone wrapper will have called these already
                self.d2_model.backbone.backbone.init_weights()
                self.d2_model.backbone.neck.init_weights()



class LazyDetectron2Wrapper(Detectron2Wrapper):

    def __init__(self,
                 d2_lazy_config_file: str,
                 checkpoint: str,
                 bgr_to_rgb: bool = True,
                 rgb_to_bgr: bool = False,
                 init_cfg: OptMultiConfig = None,
                 **kwargs) -> None:
        if detectron2 is None:
            raise ImportError('Please install Detectron2 first')
        assert not (bgr_to_rgb and rgb_to_bgr), (
            '`bgr2rgb` and `rgb2bgr` cannot be set to True at the same time')
        super(Detectron2Wrapper, self).__init__(init_cfg=init_cfg)
        self._channel_conversion = rgb_to_bgr or bgr_to_rgb
        self.checkpoint = checkpoint

        from detectron2.config import LazyConfig, instantiate
        # https://github.com/facebookresearch/detectron2/blob/main/tools/lazyconfig_train_net.py#L113
        # https://github.com/facebookresearch/detectron2/blob/main/tools/lazyconfig_train_net.py#L119
        self.cfg = LazyConfig.load(d2_lazy_config_file)
        #self.cfg.freeze()
        self.d2_model = instantiate(self.cfg.model)

        self.storage = EventStorage()


    def init_weights(self) -> None:

        from detectron2.checkpoint import DetectionCheckpointer
        DetectionCheckpointer(self.d2_model).load(self.checkpoint)


class FileDetectron2Wrapper(Detectron2Wrapper):

    def __init__(self,
                 d2_config_file: str,
                 checkpoint: str,
                 bgr_to_rgb: bool = True,
                 rgb_to_bgr: bool = False,
                 init_cfg: OptMultiConfig = None,
                 get_cfg: Callable = d2_get_cfg,
                 adet_checkpoint: bool = False,
                 **kwargs) -> None:
        if detectron2 is None:
            raise ImportError('Please install Detectron2 first')
        assert not (bgr_to_rgb and rgb_to_bgr), (
            '`bgr2rgb` and `rgb2bgr` cannot be set to True at the same time')
        super(Detectron2Wrapper, self).__init__(init_cfg=init_cfg)
        self._channel_conversion = rgb_to_bgr or bgr_to_rgb
        self.checkpoint = checkpoint
        self.adet_checkpoint = adet_checkpoint

        from detectron2.modeling import build_model
        self.cfg = get_cfg()
        self.cfg.merge_from_file(d2_config_file)
        self.cfg.freeze()
        self.d2_model = build_model(self.cfg)

        self.storage = EventStorage()


    def init_weights(self) -> None:

        if self.adet_checkpoint:
            from robdet.models.detectors.solo_v2_adet.adet import AdetCheckpointer as DetectionCheckpointer
        else:
            from detectron2.checkpoint import DetectionCheckpointer
        DetectionCheckpointer(self.d2_model).load(self.checkpoint)

