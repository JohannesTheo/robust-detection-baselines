# Source: https://github.com/zht8506/UniHead/blob/main/mmdet/models/dense_heads/ATSSHead_Uni.py
# Original License: Apache-2.0 (https://github.com/zht8506/UniHead/blob/main/LICENSE)
# Modified for robdet (ported by Johannes Theodoridis): Ported UniHead ATSS head from MMDet 2.x to MMDet 3.x / MMEngine.

# Copyright (c) OpenMMLab. All rights reserved.
import torch
import torch.nn as nn
from mmcv.cnn import ConvModule, Scale, build_conv_layer, is_norm
#from mmcv.runner import force_fp32

#from mmdet.core import (anchor_inside_flags, build_assigner, build_sampler,
#                        images_to_levels, multi_apply, reduce_mean, unmap)
from mmdet.models.task_modules import anchor_inside_flags #, build_assigner, build_sampler
from mmdet.models.utils import images_to_levels, multi_apply, unmap
from mmdet.utils import reduce_mean

#from ..builder import HEADS, build_loss
from mmdet.registry import MODELS,  TASK_UTILS

#from .anchor_head import AnchorHead
#from mmdet.models.dense_heads.anchor_head import AnchorHead
from mmdet.models.dense_heads import ATSSHead

#from mmcv.cnn import build_conv_layer, bias_init_with_prob, constant_init, is_norm, normal_init
from mmengine.model.weight_init import bias_init_with_prob, constant_init, normal_init

from .DAT_Transformer import DAT
from .CIT_Transformer import CIT,PosCNN
from timm.layers import trunc_normal_


@MODELS.register_module()
class ATSSHead_Uni(ATSSHead):
    """Bridging the Gap Between Anchor-based and Anchor-free Detection via
    Adaptive Training Sample Selection.

    ATSS head structure is similar with FCOS, however ATSS use anchor boxes
    and assign label by Adaptive Training Sample Selection instead max-iou.

    https://arxiv.org/abs/1912.02424
    """

    def __init__(self,
                 num_classes,
                 in_channels,
                 pred_kernel_size=3,
                 stacked_convs=4,
                 conv_cfg=None,
                 norm_cfg=dict(type='GN', num_groups=32, requires_grad=True),
                 reg_decoded_bbox=True,
                 loss_centerness=dict(
                     type='CrossEntropyLoss',
                     use_sigmoid=True,
                     loss_weight=1.0),
                 init_cfg=dict(
                     type='Normal',
                     layer='Conv2d',
                     std=0.01,
                     override=dict(
                         type='Normal',
                         name='atss_cls',
                         std=0.01,
                         bias_prob=0.01)),
                 **kwargs):
        self.pred_kernel_size = pred_kernel_size
        self.stacked_convs = stacked_convs
        self.conv_cfg = conv_cfg
        self.norm_cfg = norm_cfg
        super(ATSSHead, self).__init__(
            num_classes,
            in_channels,
            reg_decoded_bbox=reg_decoded_bbox,
            init_cfg=init_cfg,
            **kwargs)

        self.sampling = False
        if self.train_cfg:
            #self.assigner = build_assigner(self.train_cfg.assigner)
            self.assigner = TASK_UTILS.build(self.train_cfg.assigner)
            # SSD sampling=False so use PseudoSampler
            sampler_cfg = dict(type='PseudoSampler')
            #self.sampler = build_sampler(sampler_cfg, context=self)
            self.sampler = TASK_UTILS.build(sampler_cfg)
        #self.loss_centerness = build_loss(loss_centerness)
        self.loss_centerness = MODELS.build(loss_centerness)

    def _init_layers(self):
        """Initialize layers of the head."""
        self.relu = nn.ReLU(inplace=True)
        dcn_cfg=dict(type='DCNv2', deform_groups=1)
        self.stem = build_conv_layer(
            dcn_cfg,
            self.in_channels,
            self.feat_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            dilation=1,
            bias=False)

        self.Csw_block1 = DAT(self.feat_channels,16 ,1)
        self.Csw_block2 = DAT(self.feat_channels, 16, 1)

        self.pos_ca_cls=PosCNN(self.feat_channels,self.feat_channels)
        self.pos_ca_reg=PosCNN(self.feat_channels,self.feat_channels)

        self.cls_convs = nn.ModuleList()
        self.reg_convs = nn.ModuleList()
        self.cls_convs_2 = nn.ModuleList()
        self.reg_convs_2 = nn.ModuleList()

        self.cls_convs.append(
            CIT(self.feat_channels, 2, mlp_ratio=2, reducedim=False,out=True)
        )
        self.cls_convs_2.append(
            CIT(self.feat_channels, 2, mlp_ratio=2, reducedim=False,out=True)
        )
        self.reg_convs.append(
            CIT(self.feat_channels, 2, mlp_ratio=2, reducedim=False,out=True)
        )
        self.reg_convs_2.append(
            CIT(self.feat_channels, 2, mlp_ratio=2, reducedim=False,out=True)
        )
        pred_pad_size = self.pred_kernel_size // 2
        self.atss_cls = nn.Conv2d(
            self.feat_channels,
            self.num_anchors * self.cls_out_channels,
            self.pred_kernel_size,
            padding=pred_pad_size)
        self.atss_reg = nn.Conv2d(
            self.feat_channels,
            self.num_base_priors * 4,
            self.pred_kernel_size,
            padding=pred_pad_size)
        self.atss_centerness = nn.Conv2d(
            self.feat_channels,
            self.num_base_priors * 1,
            self.pred_kernel_size,
            padding=pred_pad_size)
        self.scales = nn.ModuleList(
            [Scale(1.0) for _ in self.prior_generator.strides])

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                normal_init(m, mean=0, std=0.01)
            if is_norm(m):
                constant_init(m, 1)

            ####add by davina
            if isinstance(m, nn.Linear):
                trunc_normal_(m.weight, std=.02)
                if isinstance(m, nn.Linear) and m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.bias, 0)
                nn.init.constant_(m.weight, 1.0)

        # Use prior in model initialization to improve stability
        bias_cls = bias_init_with_prob(0.01)
        torch.nn.init.constant_(self.atss_cls.bias, bias_cls)


    def forward_single(self, x, scale):
        """Forward feature of a single scale level.

        Args:
            x (Tensor): Features of a single scale level.
            scale (:obj: `mmcv.cnn.Scale`): Learnable scale module to resize
                the bbox prediction.

        Returns:
            tuple:
                cls_score (Tensor): Cls scores for a single scale level
                    the channels number is num_anchors * num_classes.
                bbox_pred (Tensor): Box energies / deltas for a single scale
                    level, the channels number is num_anchors * 4.
                centerness (Tensor): Centerness for a single scale level, the
                    channel number is (N, num_anchors * 1, H, W).
        """
        x=self.stem(x)
        decouple_x=self.Csw_block1(x)
        decouple_x = self.Csw_block2(decouple_x)
        cls_feat, reg_feat=decouple_x,decouple_x
        cls_feat=self.pos_ca_cls(cls_feat)
        reg_feat=self.pos_ca_reg(reg_feat)
        cls_feat_=None
        reg_feat_=None


        for cls_conv in self.cls_convs:
            cls_feat_ = cls_conv(cls_feat,reg_feat)
        for reg_conv in self.reg_convs:
            reg_feat_ = reg_conv(reg_feat,cls_feat)

        for cls_conv in self.cls_convs_2:
            cls_feat = cls_conv(cls_feat_,reg_feat_)
        for reg_conv in self.reg_convs_2:
            reg_feat = reg_conv(reg_feat_,cls_feat_)

        # for cls_conv in self.cls_convs_3:
        #     cls_feat_ = cls_conv(cls_feat,reg_feat)
        # for reg_conv in self.reg_convs_3:
        #     reg_feat_ = reg_conv(reg_feat,cls_feat)

        cls_score = self.atss_cls(cls_feat)
        # we just follow atss, not apply exp in bbox_pred
        bbox_pred = scale(self.atss_reg(reg_feat)).float()
        centerness = self.atss_centerness(reg_feat)
        return cls_score, bbox_pred, centerness
