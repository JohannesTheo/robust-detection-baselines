# Adapted from MMDetection (Apache-2.0): extend SparseRoIHead with dynamic mask head support.
from typing import Tuple

import torch
from torch import Tensor

from mmengine.structures import InstanceData
from mmdet.utils import InstanceList
from mmdet.structures import SampleList
from mmdet.structures.bbox import bbox2roi
from mmdet.models.roi_heads.sparse_roi_head import SparseRoIHead
from mmdet.models.roi_heads.mask_heads import DynamicMaskHead


class SparseRoIHead_RDB(SparseRoIHead):
    """
    - NEW predict for queryinst (enables post-processing)
    - NEW forward for correct FLOP counting
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def predict(self,
        x: Tuple[Tensor],
        rpn_results_list: InstanceList,
        batch_data_samples: SampleList,
        rescale: bool = False) -> InstanceList:
        """
        For queryinst, we reduce the number of predictions afterwards because the mask head
        requires test_cfg.max_per_img == num_proposals!
        """
        results_list = super().predict(x, rpn_results_list, batch_data_samples, rescale)

        # extra post-processing for queryinst DynamicMaskHead
        if self.with_mask and 'max_per_img_post' in self.test_cfg:
            if self.test_cfg.max_per_img != self.test_cfg.max_per_img_post:
                _results_list = []
                for r in results_list:
                    results = InstanceData()
                    score_values, topk_inds = r.scores.topk(self.test_cfg.max_per_img_post, sorted=False)
                    results.scores = score_values
                    results.bboxes = r.bboxes[topk_inds]
                    results.labels = r.labels[topk_inds]
                    if hasattr(r, 'masks'):
                        results.masks  = r.masks[topk_inds]
                    _results_list.append(results)
                results_list = _results_list

        return results_list


    def forward(self, x: Tuple[Tensor], rpn_results_list: InstanceList,
                batch_data_samples: SampleList) -> tuple:
        """
        TLDR: This function is only called when jit traced (e.g. for flop counts)

        NOTE: The roi_head.forward function is ONLY called by a detector in its _forward
              function. For training or normal testing, a detector calls loss or predict.

              For jit tracing (e.g. flop counting), we need this function however so we 
              simply replicate predict but without post-processing...

              Implements bbox_forward but without post-processing
              Returns tensors instead of InstanceData for jit...

        NOTE: The SparseRoIHead in mmdet implements a forward which calls loss...
              This is inconsistent with other roi heads and does cause jit problems
              when the distributed environment was initialized because the DIIHead
              loss function calls: reduce_mean (from mmdet.utils import reduce_mean)
        """
        batch_img_metas = [
            data_samples.metainfo for data_samples in batch_data_samples
        ]
        proposal_list = [res.bboxes for res in rpn_results_list]
        object_feats = torch.cat(
            [res.pop('features')[None, ...] for res in rpn_results_list])

        all_stage_results = []
        for stage in range(self.num_stages):
            rois = bbox2roi(proposal_list)
            bbox_results = self._bbox_forward(stage, x, rois, object_feats,
                                              batch_img_metas)
            object_feats = bbox_results['object_feats']
            cls_score = bbox_results['cls_score']
            proposal_list = bbox_results['detached_proposals']

            all_stage_results.append(bbox_results)

        if self.with_mask:
            attn_feats = bbox_results['attn_feats']
            rois = bbox2roi(proposal_list)
            last_stage = self.num_stages - 1
            mask_results = self._mask_forward(last_stage, x, rois, attn_feats)

            all_stage_results.append(mask_results)

        return all_stage_results
