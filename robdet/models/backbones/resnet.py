# Adapted from MMDetection (Apache-2.0): subclass ResNet / Bottleneck with non-inplace ReLU and configurable conv_cfg / norm_cfg.
from mmdet.registry import MODELS
from mmdet.models.backbones.resnet import ResNet

from mmpretrain.models.utils import build_norm_layer
from mmdet.models.backbones.resnet import BasicBlock, Bottleneck
import torch.utils.checkpoint as cp
import torch.nn as nn

class Bottleneck_RDB(Bottleneck):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.relu = nn.ReLU(inplace=False)

    def forward(self, x):
        """Forward function."""
        if isinstance(x, tuple):
            x, f = x

        def _inner_forward(x):
            identity = x
            out = self.conv1(x)
            out = self.norm1(out)
            out = self.relu(out)

            if self.with_plugins:
                out = self.forward_plugin(out, self.after_conv1_plugin_names)

            out = self.conv2(out)
            out = self.norm2(out)
            out = self.relu(out)

            if self.with_plugins:
                out = self.forward_plugin(out, self.after_conv2_plugin_names)

            out = self.conv3(out)
            out = self.norm3(out)

            if self.with_plugins:
                out = self.forward_plugin(out, self.after_conv3_plugin_names)

            if self.downsample is not None:
                identity = self.downsample(x)

            out += identity

            return out

        if self.with_cp and x.requires_grad:
            out = cp.checkpoint(_inner_forward, x)
        else:
            out = _inner_forward(x)

        #out = self.relu(out)
        return (self.relu(out), out)


@MODELS.register_module()
class ResNet_RDB(ResNet):
    """
    ResNet but we can add LN on feature output and use outs before activation for that!

    TODO: LN still comes directly after BN, not sure if this makes sense?
          For now, we don't want to change ResNet architecture so we accept this.
    """
    arch_settings = {
        18: (BasicBlock, (2, 2, 2, 2)),
        34: (BasicBlock, (3, 4, 6, 3)),
        50: (Bottleneck_RDB, (3, 4, 6, 3)),
        101: (Bottleneck_RDB, (3, 4, 23, 3)),
        152: (Bottleneck_RDB, (3, 8, 36, 3))
    }
    def __init__(self,
                 *args,
                 feature_out_norm_cfg=None, #e.g. dict(type='LN2d', eps=1e-6) from a cfg , 
                 feature_out_channels=None,
                 features_before_act=False,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.feature_out_norm_cfg = feature_out_norm_cfg
        self.feature_out_channels = feature_out_channels
        self.features_before_act = features_before_act

        if self.feature_out_norm_cfg is not None:
            assert feature_out_channels is not None, "Please provide 'feature_out_channels' as list."

            for i, channels in enumerate(self.feature_out_channels):
                norm_layer = build_norm_layer(self.feature_out_norm_cfg, channels)
                self.add_module(f'feat_our_norm_{i}', norm_layer)

    def forward(self, x):
        """Forward function."""
        if self.deep_stem:
            x = self.stem(x)
        else:
            x = self.conv1(x)
            x = self.norm1(x)
            x = self.relu(x)
        x = self.maxpool(x)
        outs = []
        for i, layer_name in enumerate(self.res_layers):
            res_layer = getattr(self, layer_name)
            x, f = res_layer(x)
            if i in self.out_indices:
                outs.append(f if self.features_before_act else x)

        if self.feature_out_norm_cfg is not None:
            outs_ = []
            for i, f in enumerate(outs):
                outs_.append(getattr(self, f'feat_our_norm_{i}')(f))
            outs = outs_

        return tuple(outs)
