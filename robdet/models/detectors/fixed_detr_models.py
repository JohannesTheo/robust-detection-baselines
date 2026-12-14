# Adapted from MMDetection (Apache-2.0): subclass DETR-family detectors so top-level init_weights() does not overwrite pretrained checkpoints.
"""
The DETR models have param init code at the top-level after the super().init_weights call
For any submodule, this is fine. At the top-level however, this will override any pre-trained
weights that might have been loaded from the init_cfg, causing 0 AP performance...

We fix this with a simple check. However, it would be better to put the init code in the
respective model parts, i.e. move it to the encoder and decoder code.
"""

from torch import nn
from torch.nn.init import normal_
from mmengine.model import xavier_init
from mmcv.cnn.bricks.transformer import MultiScaleDeformableAttention
from mmdet.registry import MODELS
from mmdet.models.detectors import DETR, ConditionalDETR, DABDETR, DeformableDETR, DINO, DDQDETR

# NOTE: We skip the parent in the super call to avoid the mentioned problem but retain the 
#       original init functionality when it is wanted.

@MODELS.register_module()
class DETR_RDB(DETR):

    def init_weights(self) -> None:
        """Initialize weights for Transformer and other components."""
        super(DETR, self).init_weights()
        if self.init_cfg is None:
            for coder in self.encoder, self.decoder:
                for p in coder.parameters():
                    if p.dim() > 1:
                        nn.init.xavier_uniform_(p)


@MODELS.register_module()
class ConditionalDETR_RDB(ConditionalDETR):

    def init_weights(self) -> None:
        """Initialize weights for Transformer and other components."""
        super(DETR, self).init_weights()
        if self.init_cfg is None:
            for coder in self.encoder, self.decoder:
                for p in coder.parameters():
                    if p.dim() > 1:
                        nn.init.xavier_uniform_(p)


@MODELS.register_module()
class DABDETR_RDB(DABDETR):

    def init_weights(self) -> None:
        """Initialize weights for Transformer and other components."""
        super(DETR, self).init_weights()
        if self.init_cfg is None:
            for coder in self.encoder, self.decoder:
                for p in coder.parameters():
                    if p.dim() > 1:
                        nn.init.xavier_uniform_(p)


@MODELS.register_module()
class DeformableDETR_RDB(DeformableDETR):

    def init_weights(self) -> None:
        """Initialize weights for Transformer and other components."""
        super(DeformableDETR, self).init_weights()
        if self.init_cfg is None:
            for coder in self.encoder, self.decoder:
                for p in coder.parameters():
                    if p.dim() > 1:
                        nn.init.xavier_uniform_(p)
            for m in self.modules():
                if isinstance(m, MultiScaleDeformableAttention):
                    m.init_weights()
            if self.as_two_stage:
                nn.init.xavier_uniform_(self.memory_trans_fc.weight)
                nn.init.xavier_uniform_(self.pos_trans_fc.weight)
            else:
                xavier_init(
                    self.reference_points_fc, distribution='uniform', bias=0.)
            normal_(self.level_embed)


@MODELS.register_module()
class DINO_RDB(DINO):

    def init_weights(self) -> None:
        """Initialize weights for Transformer and other components."""
        super(DeformableDETR, self).init_weights()
        if self.init_cfg is None:
            for coder in self.encoder, self.decoder:
                for p in coder.parameters():
                    if p.dim() > 1:
                        nn.init.xavier_uniform_(p)
            for m in self.modules():
                if isinstance(m, MultiScaleDeformableAttention):
                    m.init_weights()
            nn.init.xavier_uniform_(self.memory_trans_fc.weight)
            nn.init.xavier_uniform_(self.query_embedding.weight)
            normal_(self.level_embed)


@MODELS.register_module()
class DDQDETR_RDB(DDQDETR):

    def init_weights(self) -> None:
        """Initialize weights for Transformer and other components."""
        super(DeformableDETR, self).init_weights()
        if self.init_cfg is None:
            for coder in self.encoder, self.decoder:
                for p in coder.parameters():
                    if p.dim() > 1:
                        nn.init.xavier_uniform_(p)
            for m in self.modules():
                if isinstance(m, MultiScaleDeformableAttention):
                    m.init_weights()
            nn.init.xavier_uniform_(self.memory_trans_fc.weight)
            normal_(self.level_embed)
