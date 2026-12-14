# Source: https://github.com/MCG-NJU/AdaMixer/blob/a50e33d766c68e0df9ac592913ed40a528914fab/mmdet/models/dense_heads/query_generator.py
# Original License: MIT (root LICENSE) / Apache-2.0 (README; see licenses/THIRD_PARTY.md)
# Modified for robdet (ported by Johannes Theodoridis): Ported AdaMixer InitialQueryGenerator from MMDet 2.x to MMDet 3.x / MMEngine.
from typing import List

import torch
from torch import Tensor

from mmdet.registry import MODELS
from mmdet.structures.bbox import bbox_cxcywh_to_xyxy
from mmdet.structures.det_data_sample import SampleList
from mmdet.models.dense_heads.embedding_rpn_head import EmbeddingRPNHead
from mmdet.utils import InstanceList, OptConfigType
from mmengine.structures import InstanceData

import torch.nn as nn

@MODELS.register_module()
class InitialQueryGenerator(EmbeddingRPNHead):
    """
    We include their changes in the new version of EmbeddingRPNHead!
    """
    def __init__(self,
                 num_query: int = 100,
                 content_dim: int = 256,
                 init_cfg: OptConfigType = None,
                  **kwargs) -> None:
            self.num_query = num_query
            self.content_dim = content_dim
            super().__init__(
                 num_proposals=num_query,
                 proposal_feature_channel=content_dim, 
                 init_cfg=init_cfg, **kwargs)

            # xyzr **not** learnable
            # NOTE: This seems required after porting and with new torch version.
            #       In the original implementation they just used the detach below.
            #       They also used find_unused_parameter=True which is not necessary
            #       anymore...
            self.init_proposal_bboxes.weight.requires_grad = False


    def _init_layers(self) -> None:
        """Initialize a sparse set of proposal boxes and proposal features."""
        self.init_proposal_bboxes = nn.Embedding(self.num_query, 4)
        self.init_content_features = nn.Embedding(
            self.num_query, self.content_dim)


    def _decode_init_proposals(self, x: List[Tensor],
                               batch_data_samples: SampleList) -> InstanceList:
        """Decode init_proposal_bboxes according to the size of images and
        expand dimension of init_proposal_features to batch_size.

        Args:
            x (list[Tensor]): List of FPN features.
            batch_data_samples (List[:obj:`DetDataSample`]): The Data
                Samples. It usually includes information such as
                `gt_instance`, `gt_panoptic_seg` and `gt_sem_seg`.

        Returns:
            List[:obj:`InstanceData`:] Detection results of each image.
            Each item usually contains following keys.

            - proposals: Decoded proposal bboxes,
              has shape (num_proposals, 4).
            - features: init_proposal_features, expanded proposal
              features, has shape
              (num_proposals, proposal_feature_channel).
            - imgs_whwh: Tensor with shape
              (num_proposals, 4), the dimension means
              [img_width, img_height, img_width, img_height].
        """
        batch_img_metas = []
        for data_sample in batch_data_samples:
            batch_img_metas.append(data_sample.metainfo)

        proposals = self.init_proposal_bboxes.weight.clone()
        proposals = bbox_cxcywh_to_xyxy(proposals)
        imgs_whwh = []
        for meta in batch_img_metas:
            h, w = meta['img_shape'][:2]
            imgs_whwh.append(x[0].new_tensor([[w, h, w, h]]))
        imgs_whwh = torch.cat(imgs_whwh, dim=0)
        imgs_whwh = imgs_whwh[:, None, :]
        proposals = proposals * imgs_whwh

        # NOTE: their additional 'HACK'
        xy = 0.5 * (proposals[..., 0:2] + proposals[..., 2:4])
        wh = proposals[..., 2:4] - proposals[..., 0:2]
        z = (wh).prod(-1, keepdim=True).sqrt().log2()
        r = (wh[..., 1:2]/wh[..., 0:1]).log2()

        # NOTE: xyzr **not** learnable
        xyzr = torch.cat([xy, z, r], dim=-1).detach()

        rpn_results_list = []
        for idx in range(len(batch_img_metas)):
            rpn_results = InstanceData()
            #rpn_results.bboxes = proposals[idx]
            rpn_results.bboxes = xyzr[idx]
            rpn_results.imgs_whwh = imgs_whwh[idx].repeat(
                self.num_proposals, 1)
            #rpn_results.features = self.init_proposal_features.weight.clone()
            # NOTE: their additional 'HACK'
            rpn_results.features = torch.layer_norm(self.init_content_features.weight.clone(),
                                                    normalized_shape=[self.proposal_feature_channel])
            rpn_results_list.append(rpn_results)

        return rpn_results_list
