import io
import copy
import logging
import json
from pathlib import Path
from itertools import cycle
from contextlib import redirect_stdout
from typing import Callable, Dict, List, Optional, Sequence, Union

from torch.utils.data import DataLoader
from mmengine.runner import Runner
from mmengine.runner.checkpoint import find_latest_checkpoint
from mmengine.registry import RUNNERS
from mmengine.logging import MMLogger
from mmengine.dist import is_main_process, get_world_size
from mmengine.config import Config
from mmengine.logging import print_log

from .checkpoint import _trusted_local_resume_checkpoint
from .utils import set_random_seed, get_params, get_latency, get_flops, get_part_names


@RUNNERS.register_module()
class Runner_RDB(Runner):
    """A simple wrapper for mmengine.runner.Runner that only overwrites 'set_randomness'.
       See 'NOTE's for info and 'Runner' for full doc.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # save global_batch_size for logging (used in LoggerHook_RDB)
        self._add_global_batch_size_to_cfg()

        # save the train and val dataloader dicts so we can lazy build the val_loss_dl when train_loop is initialized
        assert isinstance(self._train_dataloader, dict)
        assert isinstance(self._val_dataloader, dict)
        self._val_loss_dl = (copy.deepcopy(self._train_dataloader), copy.deepcopy(self._val_dataloader))


    def _add_global_batch_size_to_cfg(self):
        if 'global_batch_size' in self.cfg:
            return
        dataloader: Union[DataLoader, Dict] = self._train_dataloader
        local_bs = dataloader.batch_size if isinstance(dataloader, DataLoader) else dataloader['batch_size']
        self.cfg.global_batch_size = self.world_size * local_bs


    def build_train_loop(self, loop):
        #self.val_loss_batch = Runner_RDB.build_val_loss_dl(*self._val_loss_dl, return_fixed_batch=True)
        self.val_loss_dl = Runner_RDB.build_val_loss_dl(*self._val_loss_dl)
        return super().build_train_loop(loop)


    def set_randomness(self,
                       seed,
                       diff_rank_seed: bool = False,
                       deterministic: bool = False,
                       cuda_matmul_allow_tf32: bool = False
                       ) -> None:
        """Set random seed to guarantee reproducible results.

        NOTE: Identical to 'Runner.set_randomness' but calls our custom 'set_random_seed' method.

        Args:
            seed (int): A number to set random modules.
            diff_rank_seed (bool): Whether or not set different seeds according
                to global rank. Defaults to False.
            deterministic (bool): Whether to set the deterministic option for
                CUDNN backend, i.e., set `torch.backends.cudnn.deterministic`
                to True and `torch.backends.cudnn.benchmark` to False.
                Defaults to False.
                See https://pytorch.org/docs/stable/notes/randomness.html for
                more details.
        """
        self._deterministic = deterministic
        seed_dict = set_random_seed(
            seed=seed,
            deterministic=deterministic,
            diff_rank_seed=diff_rank_seed,
            cuda_matmul_allow_tf32=cuda_matmul_allow_tf32
            )
        self._seed = seed_dict['base_seed']
        self._seed_dict = seed_dict


    @staticmethod
    def build_val_loss_dl(train_dataloader, val_dataloader, return_fixed_batch=False):

        assert isinstance(train_dataloader, dict)
        assert isinstance(val_dataloader, dict)

        dl = copy.deepcopy(train_dataloader)
        dl['dataset']['ann_file'] = copy.deepcopy(val_dataloader['dataset']['ann_file'])
        dl['dataset']['data_prefix'] = copy.deepcopy(val_dataloader['dataset']['data_prefix'])
        dl = Runner_RDB.build_dataloader(dl)
        if return_fixed_batch:
            return next(iter(dl))
        return cycle(dl)


    @staticmethod
    def build_dataloader(dataloader: Union[DataLoader, Dict],
                         seed: Optional[int] = None,
                         diff_rank_seed: bool = False) -> DataLoader:

        # print a short info so the user knows whats going on...
        if isinstance(dataloader, dict) and is_main_process():
            logger: MMLogger = MMLogger.get_current_instance()
            split = 'val  ' if dataloader['dataset'].get('test_mode', False) else 'train'
            logger.info(f"Building {split} dataloader: {dataloader['dataset']['data_root']} {dataloader['dataset']['ann_file']} {dataloader['dataset']['data_prefix']['img']}")

        # coco datasets produce a lot of text when build and 'spam' the logs...
        with redirect_stdout(io.StringIO()):
            return Runner.build_dataloader(dataloader=dataloader,
                                           seed=seed,
                                           diff_rank_seed=diff_rank_seed)


    def val_only(self, epochs=None):
        if not self._resume:
            # case 1: We want to val an external, pre-trained checkpoint (will be saved as metrics_0.json)
            #
            # NOTE: runner.val will call load_or_resume but not _init_model_weights as in train.
            #       Since we ask users to provide pre-trained checkpoints with --model-weights
            #       or as init_cfg, we run it manually to ensure the checkpoint is loaded.
            #
            assert self._load_from is None, "Found a 'cfg.load_from' entry. Please remove and use --model-weights to load pre-trained checkpoints when using --val-only!"
            self._init_model_weights()
            metrics = self.val()
        else:
            # case 2: We want to val an existing run, e.g. to add some additional metrics after training
            #
            #  NOTE: here, load_or_resume will load model weights and set epoch from meta since
            #        _load_from was set and _resume will trigger the creation of the runner.train_loop,
            #        this will also trigger the creation of the train dataloader which is unnecessary,
            #        but since we need train_loop for logging the correct epoch, we have to live with it.
            #
            # ensure model was properly initialized once before loading specific checkpoints (see above)
            # e.g. SLAK adds masks in their init_weights, so we need to run it once before loading checkpoints
            self._init_model_weights()
            if epochs is not None:
                # fail early if some checkpoints are missing
                for e in epochs:
                    checkpoint = Path(self.work_dir) / f"epoch_{e}.pth"
                    assert checkpoint.exists() and checkpoint.is_file(), f"No checkpoint '{checkpoint.name}' in: {checkpoint.parent}"

                # case 2.1: run val for a range of existing checkpoints
                for e in epochs:
                    self._has_loaded = False
                    self._load_from = str(Path(self.work_dir) / f"epoch_{e}.pth")
                    metrics = self.val()
            else:
                # case 2.2: only run for the checkpoint defined by --resume in build_cfg (e.g. last_checkpoint)
                metrics = self.val()

    def resume(self, filename: str, *args, **kwargs) -> None:
        """Resume from a trusted local training checkpoint."""
        with _trusted_local_resume_checkpoint(filename):
            return super().resume(filename, *args, **kwargs)

    def load_or_resume(self) -> None:
        """load or resume checkpoint.

        Same as original 'Runner.load_or_resume' but with a more robust find_latest_checkpoint.
        """
        if self._has_loaded:
            return None

        # decide to load from checkpoint or resume from checkpoint
        resume_from = None
        if self._resume and self._load_from is None:
            # auto resume from the latest checkpoint
            resume_from = find_latest_checkpoint(self.work_dir)

            # NEW: check if file exists and if not, check in current run_dir
            if not Path(resume_from).exists():
                self.logger.info(f"Could not find checkpoint: {resume_from}")
                self.logger.info(f"Trying to find it in:      {self.work_dir}")
                resume_from = str(Path(self.work_dir) / Path(resume_from).name)

            self.logger.info(
                f'Auto resumed from the latest checkpoint {resume_from}.')
        elif self._resume and self._load_from is not None:
            # resume from the specified checkpoint
            resume_from = self._load_from

        if resume_from is not None:
            self.resume(resume_from)
            self._has_loaded = True
        elif self._load_from is not None:
            self.load_checkpoint(self._load_from)
            self._has_loaded = True


    def test_model_complexity(self, cfg: Config) -> None:

        print_log("To test model complexity, we only use the 'val_dataloader', the 'train_dataloader' is ignored!",
                   logger='current', level=logging.WARNING)

        # NOTE: We enforce single GPU testing (potentially distributed).
        #       This ignores the sync cost in training latency which we
        #       find to be very small.
        assert get_world_size() == 1, "We only support 1 GPU for now!"

        # NOTE: We test everything on the same dataloader at batch_size = 1
        assert self._val_dataloader['batch_size'] == 1
        data_loader = self.build_dataloader(self._val_dataloader)
        optim_wrapper = self.build_optim_wrapper(self.optim_wrapper)

        # NOTE: this is not strictly necessary for most models but 
        #       slack and adamixer will not work without it!
        self._init_model_weights()

        # Collect statistics
        params = get_params(self.model)  # this first, slack will change non-zero weights after train...
        val_runtimes = get_latency(self.model, data_loader)
        train_runtimes = get_latency(self.model, data_loader, optim_wrapper)
        flops = get_flops(self.model, data_loader, cfg=cfg)  # this might re-build the model, do it last!

        result = {
            'names': get_part_names(cfg),
            'params': params,
            'complexity': flops,
            'runtimes': { 'train': train_runtimes, 'val': val_runtimes }
        }

        # save the results
        out_file = Path(self.work_dir) / f"{cfg.test_pipeline_name}.json"
        with open(out_file, 'w', encoding="utf-8") as f:
            json.dump(result, f, indent=2)

        print_log(f"Saved model stats to: {out_file}",
                  logger='current', level=logging.INFO)
