from typing import List

import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from mmcv.cnn import ConvModule
from mmpretrain.models.utils import build_norm_layer, LayerNorm2d
from mmengine.model import BaseModule
from mmengine.logging import print_log
from mmdet.utils import MultiConfig, OptConfigType
from mmdet.registry import MODELS


def build_resampling_layer(scale_factor, dim, scale_dim=True, norm_cfg=dict(type='LN2d', eps=1e-6)):
    '''
    Re-scale layer to build hierarchical feature maps as used in e.g. VitDet SimpleFeaturePyramid.
    In VitDet, when HW is 'upscaled', C will be 'downscaled' by scale_factor. We also allow to
    leave C unchanged if not required, e.g. RobustCNN.

    See the following examples:

    Case 1 - ViTDet:
        from: strides [16, 16, 16, 16] and dims [768, 768, 768, 768]
          to: strides [ 4,  8, 16, 32] and dims [192, 384, 768, 768]

    Case 2 - RobustCNN:
        from: strides [16, 16, 16, 32] and dims [96, 192, 384, 768]
          to: strides [ 4,  8, 16, 32] and dims [96, 192, 384, 768]

    NOTE: XCiT uses SyncBatchNorm in the 4-stages upsampling:
    https://arxiv.org/abs/2106.09681
    https://github.com/facebookresearch/xcit/blob/main/detection/backbone/xcit.py#L361

    NOTE: ViTDet uses LayerNorm in the SimpleFeaturePyramid upsampling:
    https://arxiv.org/abs/2203.16527
    https://github.com/facebookresearch/detectron2/blob/main/detectron2/modeling/backbone/vit.py#L410
    https://github.com/open-mmlab/mmdetection/blob/main/projects/ViTDet/vitdet/simple_fpn.py

    NOTE: See also 'Benchmarking Detection Transfer Learning with Vision Transformers'
    https://arxiv.org/pdf/2111.11429

    TODO: add dim_scale_factor that acts independent of the spatial scale_factor
    '''

    if scale_factor == 8.0:
        # Up-scale HW (and eventually down-scale C) by 8 but in three stages
        out_dim_one = dim // 2 if scale_dim else dim
        out_dim_two = dim // 4 if scale_dim else dim
        out_dim_three = dim // 8 if scale_dim else dim
        return nn.Sequential(
            nn.ConvTranspose2d(in_channels=dim, out_channels=out_dim_one, kernel_size=2, stride=2),
            build_norm_layer(norm_cfg, num_features=out_dim_one),
            nn.GELU(),
            nn.ConvTranspose2d(in_channels=out_dim_one, out_channels=out_dim_two, kernel_size=2, stride=2),
            build_norm_layer(norm_cfg, num_features=out_dim_two),
            nn.GELU(),
            nn.ConvTranspose2d(in_channels=out_dim_two, out_channels=out_dim_three, kernel_size=2, stride=2),
        ), out_dim_three
    if scale_factor == 4.0:
        # Up-scale HW (and eventually down-scale C) by 4 but in two stages
        out_dim_one = dim // 2 if scale_dim else dim
        out_dim_two = dim // 4 if scale_dim else dim
        return nn.Sequential(
            nn.ConvTranspose2d(in_channels=dim, out_channels=out_dim_one, kernel_size=2, stride=2),
            build_norm_layer(norm_cfg, num_features=out_dim_one),
            nn.GELU(),
            nn.ConvTranspose2d(in_channels=out_dim_one, out_channels=out_dim_two, kernel_size=2, stride=2),
        ), out_dim_two
    elif scale_factor == 2.0:
        out_dim = dim // 2 if scale_dim else dim
        return nn.ConvTranspose2d(in_channels=dim, out_channels=out_dim, kernel_size=2, stride=2), out_dim
    elif scale_factor == 1.0:
        return nn.Identity(), dim
    elif scale_factor == 0.5:
        return nn.MaxPool2d(kernel_size=2, stride=2), dim
    else:
        raise NotImplementedError(f"scale_factor={scale_factor} is not supported yet.")


@MODELS.register_module()
class FeatureMapResamplingWrapper(BaseModule):
    """
    A wrapper that can resample non hierarchical feature maps before running them through the actual Neck!

    NOTE: The actual neck becomes a submodule which allows us to use any existing neck implementation without
          modifications, we simply wrap it in here with a matching re-sampling strategy.

    Args:
        backbone_channels (int | List[int]): 'last_map' resampling if int,
                                             '4-stages' resampling if List[int] (actually as many stages as provided)
    """
    def __init__(self,
                 backbone_channels: int | List[int],
                 scale_factors: List[float],
                 neck: MultiConfig,
                 scale_dims: bool = True,  # TODO: make this configurable per stage? No need for now.
                 scale_norm_cfg: OptConfigType = dict(type='LN2d', eps=1e-6),
                 out_norm_cfg: OptConfigType = None,
                 init_cfg: MultiConfig = None) -> None:
        super().__init__(init_cfg)

        num_feature_maps = len(neck['in_channels'])
        assert scale_norm_cfg is not None, "Please provide a valid scale_norm_cfg, e.g. dict(type='LN2d')"
        assert isinstance(scale_factors, list) and num_feature_maps == len(scale_factors)
        self.scale_factors = scale_factors
        self.scale_dims = scale_dims

        if isinstance(backbone_channels, int):
            self.backbone_channels = [backbone_channels] * num_feature_maps
            self.mode = 'last_map'
        else:
            assert isinstance(backbone_channels, list)
            assert len(backbone_channels) == num_feature_maps, (
                "Please provide either a matching List[int] of backbone_channels or a single int for 'last_map' mode")
            self.backbone_channels = backbone_channels
            self.mode = '4-stages'  # can actually be more but let's keep the name :D

        print_log(f"Resampling feature maps mode: '{self.mode}' scale_factors: {self.scale_factors} scale_dims: {self.scale_dims}")

        # resampling layers and norm on outputs if requested
        self.resample_layers = nn.ModuleList()
        self.out_norm_layers = nn.ModuleList()
        for i in range(num_feature_maps):
            r_layer, out_dim = build_resampling_layer(
                scale_factor=self.scale_factors[i],
                dim=self.backbone_channels[i],
                scale_dim=self.scale_dims,
                norm_cfg=scale_norm_cfg)

            assert neck['in_channels'][i] == out_dim, f"{neck['in_channels'][i]} != {out_dim}"
            n_layer = build_norm_layer(out_norm_cfg, out_dim) if out_norm_cfg is not None else nn.Identity()

            self.resample_layers.append(r_layer)
            self.out_norm_layers.append(n_layer)

        # the actual neck
        self.neck = MODELS.build(neck)


    def forward(self, inputs: List[Tensor]) -> tuple:

        # resample the non-hierarchical feature maps
        feature_maps = []
        for i, (resample_layer, norm_layer) in enumerate(zip(self.resample_layers, self.out_norm_layers)):
            x = inputs[-1] if self.mode == 'last_map' else inputs[i]
            x = norm_layer(resample_layer(x))
            feature_maps.append(x)
        # run the neck with the now hierarchical feature map
        return self.neck(feature_maps)


@MODELS.register_module()
class _SimpleFeaturePyramid(BaseModule):
    '''
    A partial SimpleFeaturePyramid **without resampling**! The decomposed implementation allows us to build
    uncommon configurations without code duplication. For instance, the default for SFP is to use 'last_map'
    resampling, but this implementation leaves this decision to the FeatureMapResamplingWrapper so we could
    also do something like '4-stages' resampling with SFP.

    NOTE: The VitDet paper does not include the latter variant, i.e. 4-stages with SFP (only 4-stages FPN)

    Paper: https://arxiv.org/abs/2203.16527
    Adapted  mm implementation: https://github.com/open-mmlab/mmdetection/blob/main/projects/ViTDet/vitdet/simple_fpn.py
    Official d2 implementation: https://github.com/facebookresearch/detectron2/blob/main/detectron2/modeling/backbone/vit.py#L363
    '''

    def __init__(self,
                 in_channels: List[int],
                 out_channels: int,
                 num_outs: int,
                 conv_cfg: OptConfigType = None,
                 norm_cfg: OptConfigType = dict(type=LayerNorm2d, eps=1e-6),
                 act_cfg: OptConfigType = None,
                 init_cfg: MultiConfig = None) -> None:
        super().__init__(init_cfg)
        assert norm_cfg is not None and 'type' in norm_cfg and not isinstance(norm_cfg['type'], str), (
            "Please use explicit cls reference instead of string for norm_cfg type in _SimpleFeaturePyramid"
            "so we don't have to mess with registry entries (if LN, use a BCHW i.e. channel-first impl.)"
            )
        assert isinstance(in_channels, list)

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_ins = len(in_channels)
        self.num_outs = num_outs

        self.lateral_convs = nn.ModuleList()
        self.fpn_convs = nn.ModuleList()
        for i in range(self.num_ins):
            l_conv = ConvModule(
                in_channels[i],
                out_channels,
                1,
                conv_cfg=conv_cfg,
                norm_cfg=norm_cfg,
                act_cfg=act_cfg,
                inplace=False)
            fpn_conv = ConvModule(
                out_channels,
                out_channels,
                3,
                padding=1,
                conv_cfg=conv_cfg,
                norm_cfg=norm_cfg,
                act_cfg=act_cfg,
                inplace=False)

            self.lateral_convs.append(l_conv)
            self.fpn_convs.append(fpn_conv)


    def forward(self, inputs: List[Tensor]) -> tuple:
        """Forward function.

        NOTE: This implementation does NOT resample the feature maps, this must be done by FeatureMapResamplingWrapper!
              Technically, it will work on any input HW size though...

        Args:
            inputs (List[Tensor]): List of **hierarchical** feature maps, each is a 4D-tensor (BCHW, channel-first!).
        Returns:
            tuple: Feature maps, each is a 4D-tensor (BCHW).
        """
        # build FPN -> Done by FeatureMapResamplingWrapper

        # build laterals
        laterals = [
            lateral_conv(inputs[i])
            for i, lateral_conv in enumerate(self.lateral_convs)
        ]

        # build outputs
        # part 1: from original levels
        outs = [self.fpn_convs[i](laterals[i]) for i in range(self.num_ins)]

        # part 2: add extra levels
        if self.num_outs > len(outs):
            for i in range(self.num_outs - self.num_ins):
                outs.append(F.max_pool2d(outs[-1], 1, stride=2))
        return tuple(outs)
