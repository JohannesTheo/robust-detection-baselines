# Adapted from MMDetection (Apache-2.0): add bbox-only mode and faster mask post-processing in MaskFormerFusionHead.
import torch
import torch.nn.functional as F
from torch import Tensor

from mmengine.structures import InstanceData

from mmdet.registry import MODELS
from mmdet.structures.mask import mask2bbox
from mmdet.models.seg_heads.panoptic_fusion_heads import MaskFormerFusionHead

@MODELS.register_module()
class MaskFormerFusionHead_RDB(MaskFormerFusionHead):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.only_bbox = False

    def instance_postprocess(self, mask_cls: Tensor,
                                mask_pred: Tensor) -> InstanceData:
            """
            This is the same function as the original, we only change one line to be more
            memory efficient when running on very large images (e.g. coco-o) and allow the
            model to return only bbox if the dataset has no instance labels which will save
            a lot of time during evaluation as it avoids uncesessary copies of large masks.
            """
            # NOTE: unfortunately, the fixes below were not enough, so we have to run some evals on the cpu
            #       The threshold is set manually for coco-c and A100 GPUs with 40G of VRAM.
            if mask_pred.shape[-1] * mask_pred.shape[-2] >= 4000 * 6000:  # h*w (image size)
                   mask_cls = mask_cls.cpu()
                   mask_pred = mask_pred.cpu()

            max_per_image = self.test_cfg.get('max_per_image', 100)
            num_queries = mask_cls.shape[0]
            # shape (num_queries, num_class)
            scores = F.softmax(mask_cls, dim=-1)[:, :-1]
            # shape (num_queries * num_class, )
            labels = torch.arange(self.num_classes, device=mask_cls.device).\
                unsqueeze(0).repeat(num_queries, 1).flatten(0, 1)
            scores_per_image, top_indices = scores.flatten(0, 1).topk(
                max_per_image, sorted=False)
            labels_per_image = labels[top_indices]

            query_indices = top_indices // self.num_classes
            mask_pred = mask_pred[query_indices]

            # extract things
            is_thing = labels_per_image < self.num_things_classes
            scores_per_image = scores_per_image[is_thing]
            labels_per_image = labels_per_image[is_thing]
            mask_pred = mask_pred[is_thing]

            mask_pred_binary = (mask_pred > 0).float()

            # Instead of this (OOM error with very large images):
            # mask_scores_per_image = (mask_pred.sigmoid() * ...

            # we do this:
            mask_pred = mask_pred.sigmoid()
            mask_scores_per_image = (mask_pred *
                                    mask_pred_binary).flatten(1).sum(1) / (
                                        mask_pred_binary.flatten(1).sum(1) + 1e-6)
            det_scores = scores_per_image * mask_scores_per_image
            mask_pred_binary = mask_pred_binary.bool()
            bboxes = mask2bbox(mask_pred_binary)

            results = InstanceData()
            results.bboxes = bboxes
            results.labels = labels_per_image
            results.scores = det_scores

            # This is new as well and saves a lot of time:
            if not self.only_bbox:
                results.masks = mask_pred_binary

            return results
