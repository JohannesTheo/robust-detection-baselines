from typing import List, Optional
from collections import OrderedDict

from mmengine.runner.log_processor import LogProcessor
from mmengine.registry import LOG_PROCESSORS


@LOG_PROCESSORS.register_module()
class LogProcessor_RDB(LogProcessor):
    """
    The default LogProcessor returns all non_scalars after an val_epoch. Since we have a lot of metrics,
    this is to much an we have custom logging anyways. This class allows us to filter non_scalar values.
    """

    def __init__(self,
                 window_size=10,
                 by_epoch=True,
                 custom_cfg: Optional[List[dict]] = None,
                 num_digits: int = 4,
                 log_with_hierarchy: bool = False,
                 mean_pattern=r'.*(loss|time|data_time|grad_norm).*',
                 ignore_non_scalars: Optional[List[str]] = None):
        super().__init__(window_size, by_epoch, custom_cfg, num_digits, log_with_hierarchy, mean_pattern)
        self.ignore_non_scalars = ignore_non_scalars or []


    def _collect_non_scalars(self, runner, mode: str) -> dict:
        """Collect log information to compose a dict according to mode.

        NOTE: ignore any key that was given in 'ignore_non_scalars'.

        Args:
            runner (Runner): The runner of the training/testing/validation
                process.
            mode (str): Current mode of runner.

        Returns:
            dict: non-scalar infos of the specified mode.
        """
        # infos of train/val/test phase.
        infos = runner.message_hub.runtime_info
        # corresponding mode infos
        mode_infos = OrderedDict()
        # extract log info and remove prefix to `mode_infos` according to mode.
        for prefix_key, value in infos.items():
            if prefix_key.startswith(mode):
                if self.log_with_hierarchy:
                    key = prefix_key
                else:
                    key = self._remove_prefix(prefix_key, f'{mode}/')
                if key in self.ignore_non_scalars:
                    continue
                mode_infos[key] = value
        return mode_infos
