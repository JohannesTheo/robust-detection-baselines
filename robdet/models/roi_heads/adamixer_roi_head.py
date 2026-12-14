# Source: https://github.com/MCG-NJU/AdaMixer/blob/a50e33d766c68e0df9ac592913ed40a528914fab/mmdet/models/roi_heads/adamixer_decoder.py
# Original License: MIT (root LICENSE) / Apache-2.0 (README & OpenMMLab; see licenses/THIRD_PARTY.md)
# Modified for robdet (ported by Johannes Theodoridis): Ported AdaMixer decoder RoI head from MMDet 2.x to MMDet 3.x / MMEngine and added forward() for FLOP counting.
# Copyright (c) OpenMMLab. All rights reserved.
from typing import List, Tuple

import torch
from mmengine.config import ConfigDict
from mmengine.structures import InstanceData
from torch import Tensor

from mmdet.models.task_modules.samplers import PseudoSampler
from mmdet.registry import MODELS
from mmdet.structures import SampleList
from mmdet.structures.bbox import bbox2roi
from mmdet.utils import ConfigType, InstanceList, OptConfigType
#from ..utils.misc import empty_instances, unpack_gt_instances
from mmdet.models.utils.misc import empty_instances, unpack_gt_instances
#from .cascade_roi_head import CascadeRoIHead
from mmdet.models.roi_heads.cascade_roi_head import CascadeRoIHead


@MODELS.register_module()
class AdaMixerRoIHead(CascadeRoIHead):
    """
    Essentially SparseRoIHead with a few modifications.
    Ported to mmdet 3 starting from here:
    https://github.com/MCG-NJU/AdaMixer/blob/a50e33d766c68e0df9ac592913ed40a528914fab/mmdet/models/roi_heads/adamixer_decoder.py
    """

    def __init__(self,
                 num_stages: int = 6,
                 stage_loss_weights: Tuple[float] = (1, 1, 1, 1, 1, 1),
                #  proposal_feature_channel: int = 256,
                 content_dim: int = 256,
                 featmap_strides=[4, 8, 16, 32],
                #  bbox_roi_extractor: ConfigType = dict(
                #      type='SingleRoIExtractor',
                #      roi_layer=dict(
                #          type='RoIAlign', output_size=7, sampling_ratio=2),
                #      out_channels=256,
                #      featmap_strides=[4, 8, 16, 32]),
                 #mask_roi_extractor: OptConfigType = None,
                 bbox_head: OptConfigType = None,
                 #mask_head: OptConfigType = None,
                 train_cfg: OptConfigType = None,
                 test_cfg: OptConfigType = None,
                 init_cfg: OptConfigType = None) -> None:
        #assert bbox_roi_extractor is not None
        assert bbox_head is not None
        assert len(stage_loss_weights) == num_stages
        self.featmap_strides = featmap_strides
        self.num_stages = num_stages
        self.stage_loss_weights = stage_loss_weights
        #self.proposal_feature_channel = proposal_feature_channel
        self.content_dim = content_dim

        dummy_bbox_roi_extractor = dict(
                # This does not mean that our method need RoIAlign. We put this
                # as a placeholder to satisfy the argument for the parent class
                # 'CascadeRoIHead'.
                type='SingleRoIExtractor',
                roi_layer=dict(
                    type='RoIAlign', output_size=7, sampling_ratio=2),
                out_channels=256,
                featmap_strides=[4, 8, 16, 32])

        super().__init__(
            num_stages=num_stages,
            stage_loss_weights=stage_loss_weights,
            bbox_roi_extractor=dummy_bbox_roi_extractor,  # NOTE: this is not actually used by the model
            #mask_roi_extractor=mask_roi_extractor,
            bbox_head=bbox_head,
            #mask_head=mask_head,
            train_cfg=train_cfg,
            test_cfg=test_cfg,
            init_cfg=init_cfg)
        # train_cfg would be None when run the test.py
        if train_cfg is not None:
            for stage in range(num_stages):
                assert isinstance(self.bbox_sampler[stage], PseudoSampler), \
                    'Sparse R-CNN and QueryInst only support `PseudoSampler`'


    def bbox_loss(self, stage: int, x: Tuple[Tensor],
                  results_list: InstanceList, query_content: Tensor,
                  batch_img_metas: List[dict],
                  batch_gt_instances: InstanceList) -> dict:
        """Perform forward propagation and loss calculation of the bbox head on
        the features of the upstream network.

        Args:
            stage (int): The current stage in iterative process.
            x (tuple[Tensor]): List of multi-level img features.
            results_list (List[:obj:`InstanceData`]) : List of region
                proposals.
            object_feats (Tensor): The object feature extracted from
                the previous stage.
            batch_img_metas (list[dict]): Meta information of each image.
            batch_gt_instances (list[:obj:`InstanceData`]): Batch of
                gt_instance. It usually includes ``bboxes``, ``labels``, and
                ``masks`` attributes.

        Returns:
            dict[str, Tensor]: Usually returns a dictionary with keys:

            - `cls_score` (Tensor): Classification scores.
            - `bbox_pred` (Tensor): Box energies / deltas.
            - `bbox_feats` (Tensor): Extract bbox RoI features.
            - `loss_bbox` (dict): A dictionary of bbox loss components.
        """
        #proposal_list = [res.bboxes for res in results_list]
        #rois = bbox2roi(proposal_list)
        query_xyzr = torch.stack([res.bboxes for res in results_list])
        bbox_results = self._bbox_forward(stage,
                                          x,
                                          query_xyzr=query_xyzr,
                                          query_content=query_content,
                                          batch_img_metas=batch_img_metas)
        imgs_whwh = torch.cat(
            [res.imgs_whwh[None, ...] for res in results_list])
        cls_pred_list = bbox_results['detached_cls_scores']
        proposal_list = bbox_results['detached_proposals']

        sampling_results = []
        bbox_head = self.bbox_head[stage]
        for i in range(len(batch_img_metas)):
            pred_instances = InstanceData()
            # TODO: Enhance the logic
            pred_instances.bboxes = proposal_list[i]  # for assinger
            pred_instances.scores = cls_pred_list[i]
            pred_instances.priors = proposal_list[i]  # for sampler

            assign_result = self.bbox_assigner[stage].assign(
                pred_instances=pred_instances,
                gt_instances=batch_gt_instances[i],
                gt_instances_ignore=None,
                img_meta=batch_img_metas[i])

            sampling_result = self.bbox_sampler[stage].sample(
                assign_result, pred_instances, batch_gt_instances[i])
            sampling_results.append(sampling_result)

        bbox_results.update(sampling_results=sampling_results)

        cls_score = bbox_results['cls_score']
        decoded_bboxes = bbox_results['decoded_bboxes']
        cls_score = cls_score.view(-1, cls_score.size(-1))
        decoded_bboxes = decoded_bboxes.view(-1, 4)
        bbox_loss_and_target = bbox_head.loss_and_target(
            cls_score,
            decoded_bboxes,
            sampling_results,
            self.train_cfg[stage],
            imgs_whwh=imgs_whwh,
            concat=True)
        bbox_results.update(bbox_loss_and_target)

        # propose for the new proposal_list
        proposal_list = []
        for idx in range(len(batch_img_metas)):
            results = InstanceData()
            results.imgs_whwh = results_list[idx].imgs_whwh
            results.bboxes = bbox_results['query_xyzr'][idx]
            proposal_list.append(results)
        bbox_results.update(results_list=proposal_list)
        return bbox_results


    def _bbox_forward(self,
                      stage: int,
                      x: Tuple[Tensor],
                      query_xyzr: Tensor,
                      query_content: Tensor,
                      batch_img_metas: List[dict]) -> dict:

        num_imgs = len(batch_img_metas)
        bbox_head = self.bbox_head[stage]
        cls_score, delta_xyzr, query_content = bbox_head(
            x,
            query_xyzr,
            query_content,
            featmap_strides=self.featmap_strides
        )
        query_xyzr, decoded_bboxes = self.bbox_head[stage].refine_xyzr(
            query_xyzr,
            delta_xyzr
        )

        #bboxes_list = [bboxes for bboxes in decoded_bboxes]
        bbox_results = dict(
            cls_score=cls_score,                                           # for loss calculation
            decoded_bboxes=decoded_bboxes,                                 # for loss calculation
            query_content=query_content,                                   # for next stage
            query_xyzr=query_xyzr.detach(),                                # for next stage
            detached_cls_scores=[                                          # for assign and sample
                cls_score[i].detach() for i in range(num_imgs)
            ],
            detached_proposals=[item.detach() for item in decoded_bboxes], # for assign and sample
            #bboxes_list=bboxes_list,                                      # unused
        )

        return bbox_results


    def loss(self, x: Tuple[Tensor], rpn_results_list: InstanceList,
             batch_data_samples: SampleList) -> dict:
        """Perform forward propagation and loss calculation of the detection
        roi on the features of the upstream network.

        Args:
            x (tuple[Tensor]): List of multi-level img features.
            rpn_results_list (List[:obj:`InstanceData`]): List of region
                proposals.
            batch_data_samples (list[:obj:`DetDataSample`]): The batch
                data samples. It usually includes information such
                as `gt_instance` or `gt_panoptic_seg` or `gt_sem_seg`.

        Returns:
            dict: a dictionary of loss components of all stage.
        """
        outputs = unpack_gt_instances(batch_data_samples)
        batch_gt_instances, batch_gt_instances_ignore, batch_img_metas \
            = outputs

        query_content = torch.cat(
            [res.pop('features')[None, ...] for res in rpn_results_list])
        results_list = rpn_results_list
        losses = {}
        for stage in range(self.num_stages):
            stage_loss_weight = self.stage_loss_weights[stage]

            # bbox head forward and loss
            bbox_results = self.bbox_loss(
                stage=stage,
                x=x,
                query_content=query_content,
                results_list=results_list,
                batch_img_metas=batch_img_metas,
                batch_gt_instances=batch_gt_instances)

            for name, value in bbox_results['loss_bbox'].items():
                losses[f's{stage}.{name}'] = (
                    value * stage_loss_weight if 'loss' in name else value)

            query_content = bbox_results['query_content']
            results_list = bbox_results['results_list']
        return losses


    def predict_bbox(self,
                     x: Tuple[Tensor],
                     batch_img_metas: List[dict],
                     rpn_results_list: InstanceList,
                     rcnn_test_cfg: ConfigType,
                     rescale: bool = False) -> InstanceList:
        """Perform forward propagation of the bbox head and predict detection
        results on the features of the upstream network.

        Args:
            x(tuple[Tensor]): Feature maps of all scale level.
            batch_img_metas (list[dict]): List of image information.
            rpn_results_list (list[:obj:`InstanceData`]): List of region
                proposals.
            rcnn_test_cfg (obj:`ConfigDict`): `test_cfg` of R-CNN.
            rescale (bool): If True, return boxes in original image space.
                Defaults to False.

        Returns:
            list[:obj:`InstanceData`]: Detection results of each image
            after the post process.
            Each item usually contains following keys.

            - scores (Tensor): Classification scores, has a shape
              (num_instance, )
            - labels (Tensor): Labels of bboxes, has a shape
              (num_instances, ).
            - bboxes (Tensor): Has a shape (num_instances, 4),
              the last dimension 4 arrange as (x1, y1, x2, y2).
        """
        #proposal_list = [res.bboxes for res in rpn_results_list]
        query_xyzr = torch.stack([res.bboxes for res in rpn_results_list])
        query_content = torch.cat(
            [res.pop('features')[None, ...] for res in rpn_results_list])
        if all([proposal.shape[0] == 0 for proposal in query_xyzr]):
            raise NotImplementedError("Empty query_xyzr: This should not happen, pls check. We just kept this part of the code from porting from Sparse R-CNN...")
            # There is no proposal in the whole batch
            return empty_instances(
                batch_img_metas, x[0].device, task_type='bbox')

        for stage in range(self.num_stages):
            #rois = bbox2roi(proposal_list)
            bbox_results = self._bbox_forward(stage, x, query_xyzr, query_content,
                                              batch_img_metas)
            query_content = bbox_results['query_content']
            cls_score = bbox_results['cls_score']
            proposal_list = bbox_results['detached_proposals']
            query_xyzr = bbox_results['query_xyzr']

        num_classes = self.bbox_head[-1].num_classes

        if self.bbox_head[-1].loss_cls.use_sigmoid:
            cls_score = cls_score.sigmoid()
        else:
            cls_score = cls_score.softmax(-1)[..., :-1]

        topk_inds_list = []
        results_list = []
        for img_id in range(len(batch_img_metas)):
            cls_score_per_img = cls_score[img_id]
            scores_per_img, topk_inds = cls_score_per_img.flatten(0, 1).topk(
                self.test_cfg.max_per_img, sorted=False)
            labels_per_img = topk_inds % num_classes
            bboxes_per_img = proposal_list[img_id][topk_inds // num_classes]
            topk_inds_list.append(topk_inds)
            if rescale and bboxes_per_img.size(0) > 0:
                assert batch_img_metas[img_id].get('scale_factor') is not None
                scale_factor = bboxes_per_img.new_tensor(
                    batch_img_metas[img_id]['scale_factor']).repeat((1, 2))
                bboxes_per_img = (
                    bboxes_per_img.view(bboxes_per_img.size(0), -1, 4) /
                    scale_factor).view(bboxes_per_img.size()[0], -1)

            results = InstanceData()
            results.bboxes = bboxes_per_img
            results.scores = scores_per_img
            results.labels = labels_per_img
            results_list.append(results)

        return results_list


    def forward(self,
                x: Tuple[Tensor],
                rpn_results_list: InstanceList,
                batch_data_samples: SampleList) -> tuple:
        """
        TLDR: This function is only called when jit traced (e.g. for flop counts)

        NOTE: The roi_head.forward function is ONLY called by a detector in its _forward
              function. For training or normal testing, a detector calls loss or predict.

              For jit tracing (e.g. flop counting), we need this function however so we 
              simply replicate predict but without post-processing...

              Implements bbox_forward but without post-processing
              Returns tensors instead of InstanceData for jit...
        """
        batch_img_metas = [
            data_samples.metainfo for data_samples in batch_data_samples
        ]

        query_xyzr = torch.stack([res.bboxes for res in rpn_results_list])
        query_content = torch.cat(
            [res.pop('features')[None, ...] for res in rpn_results_list])
        if all([proposal.shape[0] == 0 for proposal in query_xyzr]):
            raise NotImplementedError(
                "Empty query_xyzr: This should not happen, pls check.",
                "We just kept this part of the code from porting from Sparse R-CNN...")

        all_stage_results = []
        for stage in range(self.num_stages):
            #rois = bbox2roi(proposal_list)
            bbox_results = self._bbox_forward(stage, x, query_xyzr, query_content,
                                              batch_img_metas)
            query_content = bbox_results['query_content']
            cls_score = bbox_results['cls_score']
            proposal_list = bbox_results['detached_proposals']
            query_xyzr = bbox_results['query_xyzr']

            all_stage_results.append(bbox_results)

        return all_stage_results
