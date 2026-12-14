from typing import Sequence
import time

from mmengine.registry import EVALUATOR
from mmengine.evaluator.evaluator import Evaluator
from robdet.evaluation import CocoMetric_RDB
from mmengine.structures import BaseDataElement
from mmengine.logging import MMLogger


@EVALUATOR.register_module()
class Evaluator_RDB(Evaluator):

    def __init__(self, *args, derive_bbox_from_mask=False, **kwargs):
        kwargs['type'] = CocoMetric_RDB
        super().__init__(kwargs)
        self.derive_bbox_from_mask = derive_bbox_from_mask
        if self.derive_bbox_from_mask:
            logger = MMLogger.get_current_instance()
            logger.warning("Boxes will be derived from mask predictions (only activate this for mask only models)!")

    def process(self,
                data_samples: Sequence[BaseDataElement],
                #data_batch: Optional[Any] = None,  # unused
                dataset: str,
                sub_dataset:str=None):
        """Convert ``BaseDataSample`` to dict and invoke process method of each
        metric.

        Args:
            data_samples (Sequence[BaseDataElement]): predictions of the model,
                and the ground truth of the validation set.
            data_batch (Any, optional): A batch of data from the dataloader.
        """
        _data_samples = []
        for data_sample in data_samples:
            if isinstance(data_sample, BaseDataElement):
                _data_samples.append(data_sample.to_dict())
            else:
                _data_samples.append(data_sample)

        for metric in self.metrics:
            metric.process(_data_samples, dataset, sub_dataset, self.derive_bbox_from_mask)


    def evaluate(self, dataset, size: int | dict, data_info=None) -> dict:
        """Invoke ``evaluate`` method of each metric and collect the metrics
        dictionary.

        Args:
            size (int): Length of the entire validation dataset. When batch
                size > 1, the dataloader may pad some data samples to make
                sure all ranks have the same length of dataset slice. The
                ``collect_results`` function will drop the padded data based on
                this size.

        Returns:
            dict: Evaluation results of all metrics. The keys are the names
            of the metrics, and the values are corresponding results.
        """
        metric_time = time.time()
        metrics = {}
        for metric in self.metrics:
            _results = metric.evaluate(dataset, size, data_info)

            # Check metric name conflicts
            for name in _results.keys():
                if name in metrics:
                    raise ValueError(
                        'There are multiple evaluation results with the same '
                        f'metric name {name}. Please make sure all metrics '
                        'have different prefixes.')

            metrics.update(_results)
        metric_time = int(time.time() - metric_time)
        return metrics, metric_time
