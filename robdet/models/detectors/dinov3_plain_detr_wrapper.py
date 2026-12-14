from typing import Union

import torch
from torch import Tensor

from mmengine.structures import InstanceData
from mmdet.registry import MODELS
from mmdet.structures import SampleList
from mmdet.models.detectors.base import BaseDetector
from mmdet.utils import ConfigType, OptMultiConfig, OptConfigType


@MODELS.register_module()
class Dinov3PlainDETRWrapper(BaseDetector):

    def __init__(self, repo_or_dir:str, model_str: str, weights: str, backbone_weights: str,
                 backbone=None, data_preprocessor: OptConfigType = None, init_cfg: OptMultiConfig = None) -> None:
        super().__init__(data_preprocessor=data_preprocessor, init_cfg=init_cfg)
        self.repo_or_dir = repo_or_dir
        self.model_str = model_str
        self.weights = weights
        self.backbone_weights = backbone_weights

        self.detector = torch.hub.load(
            self.repo_or_dir,
            self.model_str,
            source="local",
            weights=self.weights,
            backbone_weights=self.backbone_weights
        )
        self._is_init = True

    def init_weights(self) -> None:
        assert self.init_cfg is None  # torch hub loads weights
        assert self._is_init          # after __init__ this must be true


    def loss(self, batch_inputs: Tensor,
             batch_data_samples: SampleList) -> Union[dict, tuple]:
        raise NotImplementedError(
            f'`loss` is not implemented in {self.__class__.__name__}')

    def _forward(self, *args, **kwargs):
        raise NotImplementedError(
            f'`_forward` is not implemented in {self.__class__.__name__}')


    def extract_feat(self, *args, **kwargs):
        """Extract features from images.

        `extract_feat` will not be used in obj:``Dinov3PlainDETRWrapper``.
        """
        pass

    def predict(self, batch_inputs: Tensor,
                batch_data_samples: SampleList) -> SampleList:
        """
        """
        #outputs = self.detector(batch_inputs)

        # manual 'forward', so we can control postprocessor
        outputs = self.detector.detector(batch_inputs)
        sizes_tensor = torch.tensor([sample.shape[1:] for sample in batch_inputs], device=batch_inputs[0].device)  # N * [3, H, W]

        orig_target_sizes = torch.tensor([ds.ori_shape for ds in batch_data_samples], device=batch_inputs.device)  # NEW
        outputs = self.detector.postprocessor(outputs, target_sizes=sizes_tensor, original_target_sizes=orig_target_sizes)

        # list with dict:
        # scores torch.Size([1500])
        # labels torch.Size([1500])
        # boxes torch.Size([1500, 4])

        # format:  xyxy - OK
        #   topk:  1500 - As num queries!

        for data_sample, r in zip(batch_data_samples, outputs):
            pred_instances = InstanceData()
            pred_instances.bboxes = r['boxes']
            pred_instances.scores = r['scores']
            pred_instances.labels = r['labels']
            data_sample.pred_instances = pred_instances

        return batch_data_samples
