import json
import copy
import sys
import time
import datetime
from typing import Optional, Union, Dict
from pathlib import Path
from contextlib import nullcontext

import torch
from torch.nn.modules.batchnorm import _BatchNorm
try:
    import wandb
except ImportError:
    wandb = None
from mmengine.runner.amp import autocast
from mmengine.hooks import Hook
from mmengine.registry import HOOKS
from mmengine.dist import get_rank, is_main_process, barrier, all_reduce_dict
from mmengine.model import is_model_wrapper
from mmengine.logging import print_log

from robdet.evaluation import print_summaries

DATA_BATCH = Optional[Union[dict, tuple, list]]

@HOOKS.register_module()
class LoggerHook_RDB(Hook):
    """
    For logging and saving metrics, mmengine has a complicated call chain of hooks, message_hub, log_processor, 
    visualizer and visbackend(s)...

    We choose to make life simple(r) and handle all of our stuff in this hook :)

    After train epoch:
        - optimizer and losses are logged to wandb if activated
    After val epoch:
        - metrics are logged to runner.work_dir / metrics / metrics_{epoch}.json
        - metrics are logged to wandb if activated
    """
    priority = 'BELOW_NORMAL'
    def __init__(self,
                 test_pipeline_name: str,  # added dynamically to cfg in train.py
                 interval: int = 100,
                 val_loss_every_n_log: int = 1,
                 log_metric_by_epoch: bool = True,
                 wandb_cfg: dict = None):
        assert test_pipeline_name is not None, "test_pipeline_name must be provided to LoggerHook_RDB!"
        self.test_pipeline_name = test_pipeline_name
        self.log_metric_by_epoch = log_metric_by_epoch
        self.wandb_cfg = wandb_cfg
        self.wandb_include = ['model',
                              'load_from',
                              'resume',
                              'randomness',
                              'seed',
                              'sampler_seed',
                              'data_seed',
                              'param_scheduler',
                              'optim_wrapper',
                              'train_cfg',
                              'val_cfg',
                              'train_pipeline',
                              'test_pipeline',
                              'train_dataloader',
                              'val_dataloader',
                              'test_dataloader',
                              'val_evaluator',
                              'test_evaluator',
                              'auto_scale_lr',
                              'dataset_name',
                              'global_batch_size',
                              'model_framework_name',
                              'model_backbone_name',
                              'model_neck_name',
                              'model_backbone_weights',
                              'train_pipeline_name',
                              'optimizer_name',
                              'schedule_name']
        assert isinstance(interval, int) and interval >= 0
        assert isinstance(val_loss_every_n_log, int) and val_loss_every_n_log >= 0
        self.interval = interval
        self.val_interval = val_loss_every_n_log * interval
        self.val_loss = None
        self.train_logs = None  # used to store logs for later saving when wandb is not available!

        self.total_time_train_epoch = None
        self.total_time_val_epoch = None


    def before_run(self, runner) -> None:
        """All subclasses should override this method, if they need any
        operations before the training validation or testing process.

        Args:
            runner (Runner): The runner of the training, validation or testing
                process.
        """
        if is_main_process():
            self.work_dir = Path(runner.work_dir).expanduser().resolve()
            self.metrics_dir = self.work_dir / 'metrics'
            self.metrics_dir.mkdir(parents=True, exist_ok=True)

            if self.wandb_cfg is not None and self.wandb_cfg['mode'] in ['online', 'offline']:
                if wandb is None:
                    raise ImportError("wandb is not installed. Install it (e.g. `uv pip install wandb`) to enable wandb logging.")
                if wandb.run is None:

                    wandb_info_file = self.work_dir / 'wandb_info.json'
                    if wandb_info_file.exists():
                        # e.g. when resume from a checkpoint
                        runner.logger.warning("This run has been logged to wandb already. Skipping wandb init.")
                    else:

                        name = runner.cfg.run_name
                        tags = []
                        for t in ['dataset_name',
                                  'model_name',
                                  'model_framework_name',
                                  'model_backbone_name',
                                  'model_backbone_name_full',
                                  'model_backbone_implementation',
                                  'model_backbone_weights',
                                  'model_backbone_weights_name',
                                  'model_neck_name',
                                  'train_pipeline_name',
                                  'optimizer_name',
                                  'schedule_name']:
                            if t in runner.cfg:
                                tag = runner.cfg[t]
                                if len(tag) < 1 or len(tag) > 64:
                                    print_log(f"WARNING: Skipping wandb tag '{t}': '{tag}' because it has length {len(tag)} which is not allowed in wandb!")
                                    continue
                                tags.append(tag)
                        if name.endswith('_amp'):
                            tags.append('amp')

                        cfg = copy.deepcopy(runner.cfg._cfg_dict)
                        cfg = wandb.helper.parse_config(cfg, include=self.wandb_include)
                        wandb.init(**self.wandb_cfg, name=name, config=cfg, dir=self.work_dir, tags=tags)
                        with open(wandb_info_file, 'w') as f:
                            json.dump({
                                'entity': wandb.run.entity,
                                'project': wandb.run.project,
                                'group': wandb.run.group,
                                'name': wandb.run.name,
                                'id': wandb.run.id,
                                'path': wandb.run.path,                 # entity/project/id (used to query runs from API)
                                'dir': Path(wandb.run.dir).parent.stem  # required for wandb sync
                                }, f)
        barrier()


    def before_train_iter(self,
                          runner,
                          batch_idx: int,
                          data_batch: DATA_BATCH = None) -> None:
        """All subclasses should override this method, if they need any
        operations before each training iteration.

        Args:
            runner (Runner): The runner of the training process.
            batch_idx (int): The index of the current batch in the train loop.
            data_batch (dict or tuple or list, optional): Data from dataloader.
        """
        # NOTE: loss on val data has to be calculate before train step so that train and val loss are calculated
        #       with the same weights and not after train step where weights have been updated already!

        # we use start=1 to also log losses at iteration 0, see internals of every_n_train_iters
        if self.every_n_train_iters(runner=runner, n=self.val_interval, start=1) or \
           (self.is_last_train_epoch(runner) and self.end_of_epoch(runner.train_dataloader, batch_idx)):

            outputs = self._get_loss_on_val_batch(runner)  # losses on val data
            all_reduce_dict(outputs, op='mean')
            val_loss = {}
            for k, v in outputs.items():
               val_loss[k] = v.item()  # cuda to cpu
            self.val_loss = val_loss
            #self.val_loss = None
        else:
            self.val_loss = None


    def after_train_iter(self,
                         runner,
                         batch_idx: int,
                         data_batch: DATA_BATCH = None,
                         outputs: Optional[dict] = None) -> None:
        """All subclasses should override this method, if they need any
        operations after each training iteration.

        Args:
            runner (Runner): The runner of the training process.
            batch_idx (int): The index of the current batch in the train loop.
            data_batch (dict tuple or list, optional): Data from dataloader.
            outputs (dict, optional): Outputs from model.
        """
        # we use start=1 to also log losses at iteration 0, see internals of every_n_train_iters
        if self.every_n_train_iters(runner=runner, n=self.interval, start=1) or \
           (self.is_last_train_epoch(runner) and self.end_of_epoch(runner.train_dataloader, batch_idx)):

            all_reduce_dict(outputs, op='mean')  # losses on train data

            if is_main_process():

                lr_dict = runner.optim_wrapper.get_lr()
                mo_dict = runner.optim_wrapper.get_momentum()
                for n, d in [('runner.optim_wrapper.get_lr()', lr_dict),
                            ('runner.optim_wrapper.get_momentum()', mo_dict)]:
                    assert isinstance(d, dict), (
                    f'`{n}` should return a dict '
                    f'of learning rate when training with OptimWrapper(single '
                    f'optimizer) or OptimWrapperDict(multiple optimizer), '
                    f'but got {type(d)} please check your optimizer '
                    f'constructor return an `OptimWrapper` or `OptimWrapperDict` '
                    f'instance')
                    # entries in the lr and momentum dicts might be lists,
                    # so we flatten the dicts to single key: int | float, ...
                    self._flatten_dict(d)


                train_loss = {}
                for k, v in outputs.items():
                    train_loss[k] = v.item()  # cuda to cpu

                log_dict = {'epoch': runner.epoch + 1,
                            'iter': runner.iter + 1,  # iter will be incremented after this hook
                            'seen_images': (runner.iter + 1) * runner.cfg.global_batch_size,
                            'optimizer': {**lr_dict, **mo_dict},
                            'train': train_loss }

                if self.val_loss is not None:
                    log_dict['val'] = self.val_loss

                if wandb is not None and wandb.run is not None:
                    wandb.log(log_dict)
                else:
                    if self.train_logs is None:
                        self.train_logs = []
                    self.train_logs.append(log_dict)

            barrier()

    def before_train_epoch(self, runner) -> None:
        """All subclasses should override this method, if they need any
        operations after each training epoch.

        Args:
            runner (Runner): The runner of the training process.
        """
        self.total_time_train_epoch = time.time()


    def after_train_epoch(self, runner) -> None:
        """All subclasses should override this method, if they need any
        operations after each training epoch.

        Args:
            runner (Runner): The runner of the training process.
        """
        barrier()
        total_epoch_time = datetime.timedelta(seconds=time.time() - self.total_time_train_epoch)

        steps_per_epoch = len(runner.train_loop.dataloader)
        batch_time = runner.message_hub.get_scalar('train/time')._log_history[-steps_per_epoch:]
        data_time = runner.message_hub.get_scalar('train/data_time')._log_history[-steps_per_epoch:]
        model_time = batch_time - data_time

        mean_batch_time = runner.message_hub.get_scalar('train/time').mean(window_size=steps_per_epoch)
        mean_data_time = runner.message_hub.get_scalar('train/data_time').mean(window_size=steps_per_epoch)
        mean_model_time = model_time.mean()

        if is_main_process():
            runner.logger.info(f"Runtimes: Epoch: {str(total_epoch_time).split('.')[0]} (h:m:s)")
            runner.logger.info((f"Runtimes: Rank 0 (in seconds): "
                                f"Model: {model_time.sum():.1f} | "
                                f"Data: {data_time.sum():.1f} | "
                                f"Batch mean: {mean_batch_time:.3f} | "
                                f"Model mean: {mean_model_time:.3f} | "
                                f"Data mean: {mean_data_time:.3f}"))

        if is_main_process():
            runtimes = {
                "epoch": total_epoch_time.total_seconds(),
                f"r{get_rank()}": {  # we could also sync this across ranks but it's not that important
                    "model": model_time.sum(),
                    "data": data_time.sum(),
                    "batch_mean": mean_batch_time,
                    "model_mean": mean_model_time,
                    "data_mean": mean_data_time
                }
            }
            log_dict = {
                'epoch': runner.epoch + 1,  #  EpochBasedTrainLoop will increment epoch after this hook
                'train': {
                    'runtimes': runtimes
                }
            }
            if wandb is not None and wandb.run is not None:
                wandb.log(log_dict)
            else:
                # If we don't have wandb, log stuff locally so we can sync it later manually
                train_log = {
                    'after_train_epoch': log_dict
                }
                if self.train_logs is not None:
                    train_log['after_train_iter'] = self.train_logs  # list of log_dicts

                file = self.metrics_dir / f"train_log_{runner.epoch + 1}.json"
                with open(file, 'w') as f:
                    json.dump(train_log, f)
                runner.logger.info(f"Saved train_log to: {file}\n")

                self.train_logs = None  # reset
        self.total_time_train_epoch = None  # reset
        barrier()


    def before_val_epoch(self, runner) -> None:
        """All subclasses should override this method, if they need any
        operations before each validation epoch.

        Args:
            runner (Runner): The runner of the validation process.
        """
        self.total_time_val_epoch = time.time()


    def after_val_epoch(self,
                        runner,
                        metrics: Optional[Dict[str, float]] = None) -> None:
        """All subclasses should override this method, if they need any
        operations after each validation epoch.

        Args:
            runner (Runner): The runner of the validation process.
            metrics (Dict[str, float], optional): Evaluation results of all
                metrics on validation dataset. The keys are the names of the
                metrics, and the values are corresponding results.
        """
        if self.log_metric_by_epoch:
            # Accessing the epoch attribute of the runner will trigger
            # the construction of the train_loop. Therefore, to avoid
            # triggering the construction of the train_loop during
            # validation, check before accessing the epoch.
            if (isinstance(runner._train_loop, dict)
                    or runner._train_loop is None):
                epoch = 0
                current_iter = 0
            else:
                epoch = runner.epoch
                current_iter = runner.iter

            barrier()
            # add runtimes for the validation epoch
            total_epoch_time = datetime.timedelta(seconds=time.time() - self.total_time_val_epoch)
            runtimes = metrics[self.test_pipeline_name].setdefault('runtimes', {})
            epoch_times = runtimes.setdefault('epoch', {})
            epoch_times['results'] = sum([t['results'] for d, t in runtimes.items() if d != 'epoch'])
            epoch_times['metrics'] = sum([t['metrics'] for d, t in runtimes.items() if d != 'epoch'])
            epoch_total_time = epoch_times.setdefault('total', 0)
            epoch_total_time += total_epoch_time.total_seconds()
            epoch_times['total'] = epoch_total_time

            if is_main_process():

                # 1. log metrics and runtimes (only for currently used pipeline)
                _metrics = metrics[self.test_pipeline_name]
                log_str = f"\n\nTest pipeline: {self.test_pipeline_name}"

                # NOTE: DiffusionDet must be evaluated multiple times, in this case, we
                # print the split that is currently run BUT: wandb will always log
                # the averaged 'train', 'val', 'runtimes'
                if runner._val_loop.with_fixed_random_seed is not None:
                    seed = f'_{runner._val_loop.with_fixed_random_seed}'
                else:
                    seed = ''

                if 'train'+seed in _metrics.keys():
                    log_str += print_summaries(_metrics, 'train'+seed, return_str=True)
                log_str += print_summaries(_metrics, 'val'+seed, return_str=True)
                log_str += print_summaries(_metrics, 'runtimes'+seed, return_str=True)
                runner.logger.info(log_str)
                runner.logger.info(f"Runtimes: Epoch: {str(total_epoch_time).split('.')[0]} (h:m:s)")

                # 2. save metrics locally (all pipelines)
                file = self.metrics_dir / f"metrics_{epoch}.json"
                with open(file, 'w') as f:
                    json.dump(metrics, f)
                runner.logger.info(f"Saved metrics to: {file}\n")

                # 3. log metrics to wandb (only for currently used pipeline)
                if wandb is not None and wandb.run is not None:
                    log_metrics = get_wandb_log_metrics(metrics[self.test_pipeline_name])
                    log_dict = {
                        'epoch': epoch,
                        'iter': current_iter,
                        'seen_images': current_iter * runner.cfg.global_batch_size,
                        'val': { self.test_pipeline_name: log_metrics }
                        }
                    wandb.log(log_dict)
            self.total_time_val_epoch = None  # reset
            barrier()


    def _flatten_dict(self, d):
        for k,v in list(d.items()):
            if isinstance(v, list):
                for i, val in enumerate(v):
                    assert isinstance(val, int) or isinstance(val, float), \
                    f"Entries in lr or momentum dict should be list of int or float but found {type(val)} in entry: {k} {v}"
                    d[f"{k}.{i}"] = val
                d.pop(k)


    def _get_loss_on_val_batch(self, runner):
        model = runner.model
        if is_model_wrapper(model):  # unwrap DDP
            model = model.module
        #data = runner.val_loss_batch  # fixed batch
        data = next(runner.val_loss_dl)
        amp = hasattr(runner.optim_wrapper, 'cast_dtype')
        cast_dtype =  getattr(runner.optim_wrapper, 'cast_dtype', None)
        # https://github.com/open-mmlab/mmengine/blob/main/mmengine/model/base_model/base_model.py#L84
        # we basically run model.train_step but with:
        # - model.eval() so we don't update batch_norm stats (NOTE: VERY IMPORTANT, we leak gt info otherwise)
        # - torch.no_grad() so we don't produce gradients
        # - manual amp context instead of optim_wrapper.optim_context() so we don't change anything inside
        #   the optim_wrapper but still get correct amp loss. Not sure if this is actually necessary but
        #   let's not fiddle with optim_wrapper. Maybe we could simply use the context just without calling
        #   optim_wrapper.update_params() but I'm not sure so we just avoid it.
        from mmdet.models.detectors import RepPointsDetector, DeformableDETR
        is_d2_wrapper = False
        if 'detectron2' in sys.modules:
            from mmdet.models.detectors.d2_wrapper import Detectron2Wrapper
            from robdet.models.detectors.d2_wrapper import Detectron2Wrapper_RDB
            is_d2_wrapper = isinstance(model, (Detectron2Wrapper, Detectron2Wrapper_RDB))
        if (is_d2_wrapper or
            isinstance(model, RepPointsDetector) or
            isinstance(model, DeformableDETR)
            ):
            # Detectron 2 models require the detector model to be set to train in order to return a loss.
            # Therefore, we simply traverse the modules and only set BN layers to eval.
            # (same trick as mmdet in backbones with semi-frozen BN)
            #
            # Also: RepPoints Head and DeformableDetDeformableDETRHead 
            #       will produces errors with the .eval() solution
            # https://github.com/open-mmlab/mmdetection/blob/cfd5d3a985b0249de009b67d04f37263e11cdf3d/mmdet/models/dense_heads/reppoints_head.py#L321
            #
            # NOTE: We use model.modules() to recursively check every module in the model.
            #       DO NOT use .children() here!!!
            for m in model.modules():
                if isinstance(m, _BatchNorm):
                    m.eval()
        else:
            model.eval()

        with torch.no_grad():
            with autocast(dtype=cast_dtype) if amp else nullcontext():
                data = model.data_preprocessor(data, True)
                losses = model._run_forward(data, mode='loss')  # type: ignore
                parsed_losses, log_vars = model.parse_losses(losses)  # type: ignore
        model.train()
        return log_vars


def _flatten_dict_keys(d, return_values=False):
    # debug function to check the number of unique metrics (used in developing reduce_metrics below...)
    keys = []
    kv = {}
    for k, v in d.items():
        if isinstance(v, dict):
            if len(v) == 0:  # the dict is empty, this can happen after pruning
                keys.append(k)
            else:
                if return_values:
                    _keys, _kv = _flatten_dict_keys(v, return_values)
                else:
                    _keys = _flatten_dict_keys(v)

                for _k in _keys:
                    keys.append(f"{k}.{_k}")

                if return_values:
                    for _k, v in _kv.items():
                        __k = f'{k}.{_k}'
                        if __k in kv: print(f"Key '{__k}' appears twice: {kv[__k]} {v}")
                        kv[__k] = v
        else:
            keys.append(k)

            if return_values:
                if k in kv: print(f"Key '{k}' appears twice: {kv[k]} {v}")
                kv[k] = v

    if return_values:
        return keys, kv
    else:
        return keys


def get_wandb_log_metrics(_metrics: dict):
    # _metrics for a specific test_pipline
    assert 'val' in _metrics.keys(), "Metrics must contain 'val' key!"
    #assert all([k in ['val', 'train', 'runtimes'] for k in _metrics.keys()]), "Allowed keys per test_pipeline: ['val', 'train', 'runtimes']"  # this will not work for val_0 etc.
    _metrics = copy.deepcopy(_metrics)
    log_metrics = {}
    log_metrics['val'] = _reduce_metrics_for_wandb(_metrics['val'])
    if 'runtimes' in _metrics.keys():
        log_metrics['runtimes'] = _reduce_metrics_for_wandb(_metrics['runtimes'], runtime_dict=True)
    if 'train' in _metrics.keys():
        log_metrics['train'] = _reduce_metrics_for_wandb(_metrics['train'])
    return log_metrics


def _reduce_metrics_for_wandb(metrics: dict, runtime_dict=False):
    # wandb webUI becomes slow when logging too many distinct metrics and recommends
    # to keep them < 10000 per project, we have way too many so we reduce...

    # reduction:
    # total:          201839 -> 8339 distinct metrics (assuming all datasets, tide + boundary-iou)
    # total:          201362 -> 8267 without runtimes
    # ---------------------------------
    # (train:           1935 ->  720)
    #  train.ms-coco:    645 ->  240
    #  train.sama-coco:  645 ->  240
    #  train.coco-rem:   645 ->  240
    # (val:           199426 -> 7546)
    #  val.ms-coco:      645 ->  240
    #  val.sama-coco:    645 ->  240
    #  val.coco-rem:     645 ->  240
    #  val.nao:          215 ->   80
    #  val.nao-wo:       215 ->   80
    #  val.coco-o:      1356 ->  546
    #  val.coco-c:    154935 -> 3870
    #  val.ocs-coco:   40770 -> 2250  (feature + pixel space)
    # (runtimes:         477 ->   72) (tested without runtimes for 'train', so it's slightly more reality)
    m = copy.deepcopy(metrics)

    if runtime_dict:
        # only remove timings of individual severity subsets in coco-c, keep everything else
        # this will remove 75*3 -> 225 entries
        if 'coco-c' in m.keys():
            for c in m['coco-c'].keys():         # corruption type
                if c in ['results', 'metrics', 'total']: continue
                for s in list(m['coco-c'][c].keys()):  # severity
                    if s in ['results', 'metrics', 'total']: continue
                    m['coco-c'][c].pop(s)

        # only keep runtimes per dataset version, not per alpha values.
        # this will remove 3*3*11 -> 111 for feature_space
        # this will remove 3*3*9  ->  81 for pixel_space
        if 'ocs-coco' in m.keys():
            for v in m['ocs-coco'].keys():  # versions
                if v in ['results', 'metrics', 'total']: continue
                for b in list(m['ocs-coco'][v].keys()):  # blend_spaces
                    if b in ['results', 'metrics', 'total']: continue
                    m['ocs-coco'][v].pop(b)

        return m

    # We only keep TIDE 0.5 and mean
    # 645 -> 240, 215 -> 80
    for d in ['ms-coco', 'sama-coco', 'coco-rem', 'nao', 'nao-wo']:
        if d in m.keys():
            for i in m[d].keys():                        # iou-type
                if 'tide' in m[d][i]:
                    for tm_ in list(m[d][i]['tide'].keys()): # tide metrics
                        if tm_ not in ['0_5', 'mean']:
                            m[d][i]['tide'].pop(tm_)

    # We only keep TIDE 0.5 and mean
    # 1356 -> 546
    if 'coco-o' in m.keys():
        for v in m['coco-o'].keys():  # coco-o versions (e.g. tattoo, weather etc.)
            if v == 'ER': continue
            if 'tide' in m['coco-o'][v]['bbox']:
                for tm_ in list(m['coco-o'][v]['bbox']['tide'].keys()): # tide metrics
                    if tm_ not in ['0_5', 'mean']:
                        m['coco-o'][v]['bbox']['tide'].pop(tm_)

    # For every corruption type and severity we only keep AP and remove tide (except for 'avg').
    # Note that 'avg' only contains tide 'mean' per corruption type.
    # 154935 -> 3870
    KEEP = ['AP']
    if 'coco-c' in m.keys():
        for c in m['coco-c'].keys():                                     # corruption type
            if c in ['mPC', 'rPC']: continue
            for s in m['coco-c'][c].keys():                              # severity
                for d in m['coco-c'][c][s].keys():                       # annotations version
                    for i in m['coco-c'][c][s][d].keys():                # iou-type
                        for m_ in list(m['coco-c'][c][s][d][i].keys()):  # metrics
                            if m_ in KEEP or (s == 'avg' and m_ == 'tide'):
                                continue
                            else:
                                m['coco-c'][c][s][d][i].pop(m_)

    # For every version type, blend_space and alpha level we only keep AP and remove tide (expect for mPC).
    # 40770 -> 2250
    KEEP = ['AP']
    if 'ocs-coco' in m.keys():
        for v in m['ocs-coco'].keys():                                            # dataset version
            for b in list(m['ocs-coco'][v].keys()):                               # blend space
                for a in list(m['ocs-coco'][v][b].keys()):                        # alpha values
                    if a in ['mPC', 'rPC']: continue
                    for d in m['ocs-coco'][v][b][a].keys():                       # annotations version
                        for i in m['ocs-coco'][v][b][a][d].keys():                # iou-type
                            for m_ in list(m['ocs-coco'][v][b][a][d][i].keys()):  # metrics
                                if m_ in KEEP:
                                    continue
                                else:
                                    m['ocs-coco'][v][b][a][d][i].pop(m_)

    return m
