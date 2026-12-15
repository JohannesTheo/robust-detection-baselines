# NOTE: some libs spam the logs with deprecation warnings during import,
#       we ignore but document them here so you know what's going on.
import warnings
from contextlib import contextmanager
import_warnings = [
    # https://github.com/pytorch/pytorch/blob/489c66fdb345cfd10ec668f43f3f002a78de2ae6/torch/distributed/optim/__init__.py#L29
    (DeprecationWarning, '`TorchScript` support for functional optimizers is deprecated and will be removed in a future PyTorch release. Consider using the `torch.compile` optimizer instead.')
]
@contextmanager
def disabled_warnings(ignore_list=None):
    ignore_list = ignore_list or []
    show = warnings.showwarning
    def discard(message, category, *args, **kwargs):
        for cat, msg in ignore_list:
            if issubclass(category, cat) and str(message) == msg:
                return
        show(message, category, *args, **kwargs)
    warnings.showwarning = discard
    try:
        yield
    finally:
        warnings.showwarning = show

import argparse
import multiprocessing.pool
import os
import multiprocessing as mp
import json
import copy
import inspect
from enum import Enum
from pathlib import Path

import torch
from torch.distributed.elastic.multiprocessing.errors import record
try:
    import wandb
except ImportError:
    wandb = None

with disabled_warnings(import_warnings):
    from mmengine.runner import Runner
from mmengine.registry import RUNNERS
from mmengine.config import Config, DictAction
from mmengine.logging import MMLogger
from mmengine.dist import init_dist, is_main_process, broadcast_object_list, is_distributed, barrier
from mmengine.utils.dl_utils import set_multi_processing
from mmcv.transforms.loading import LoadImageFromFile
from mmdet.datasets.transforms.loading import LoadAnnotations
from mmdet.utils import setup_cache_size_limit_of_dynamo

from robdet.engine import Runner_RDB
from robdet.evaluation.metrics.utils import UPDATE
from robdet.engine import LoggerHook_RDB
from configs.weights_registry import BACKBONE_WEIGHTS

# NOTE: we need some lazy imports in case we want to dynamically update the cfg, e.g. for model/backbone weights, amp
from mmengine.config.lazy import LazyObject
# lazy: from mmengine.model.weight_init import PretrainedInit
PretrainedInit = LazyObject('mmengine.model.weight_init', 'PretrainedInit')
# lazy: from robdet.engine.optimizer import AmpOptimWrapper_RDB
AmpOptimWrapper_RDB = LazyObject('robdet.engine.optimizer', 'AmpOptimWrapper_RDB')
# lazy: from robdet.engine.hooks import SplitTrainingHook_RDB
SplitTrainingHook_RDB = LazyObject('robdet.engine.hooks', 'SplitTrainingHook_RDB')


def _is_main_process():
    # In cases where the dist env has not been initialized yet, we use this fallback
    return int(os.environ.get('RANK', os.environ.get('SLURM_PROCID', 0))) == 0


def _cfg_to_json(cfg: Config) -> None:
    # a little helper function to print partial Configs with json formatting
    # it converts everything to str which is not JSON serializable otherwise
    # we use this in our merge function to print dict updates to cfg.
    cfg = copy.deepcopy(cfg)
    def convert_dict_recursive(d):
        for k, v in d.items():
            if isinstance(v, dict):
                convert_dict_recursive(v)
            if isinstance(v, list):
                for v_ in v:
                    if isinstance(v_, dict):
                        convert_dict_recursive(v_)
            if callable(v):
                if inspect.isfunction(v) or inspect.isclass(v):
                    d[k] = f"{v.__module__}.{v.__name__}"
                else:
                    d[k] = f"{v.__class__} ({hex(id(v))})"  # instance of a class
            if isinstance(v, Enum):  # e.g. torchvision WEIGHTS classes
                    d[k] = str(v)
    convert_dict_recursive(cfg)
    cfg = json.dumps(cfg, indent=2)
    return cfg


def _print_update_info(arg_name, arg_value):
    if _is_main_process():
        logger: MMLogger = MMLogger.get_current_instance()
        logger.info(f"Add cfg: {UPDATE} from: --{arg_name} {arg_value}")


def _assert_partial_configs(args):
    for arg_name, arg in [
        ('runtime',        args.runtime),
        ('evaluator',      args.evaluator),
        ('dataset',        args.dataset),
        ('model',          args.model),
        ('schedule',       args.schedule),
        ('train-pipeline', args.train_pipeline),
        ('test-pipeline',  args.test_pipeline)]:
        assert arg is not None, f"Please provide --{arg_name} when using partial configs!"


@contextmanager
def _allow_duplicated_logs(logger: MMLogger):
    # Repeated messages like 'Overwriting 'model' which is already in cfg!' will be filtered
    # since MMLogger sets a FilterDuplicateWarning for the StreamHandler. We do a little hack
    # to work around this...
    dup_warn_filter = logger.handlers[0].filters
    logger.handlers[0].filters = []
    yield
    logger.handlers[0].filters = dup_warn_filter


def merge(cfg: Config, merge_file: Path):

    if isinstance(merge_file, Path):
        cfg_m = Config.fromfile(merge_file)._to_lazy_dict()
    elif isinstance(merge_file, dict):
        cfg_m = Config(merge_file)._to_lazy_dict()
    else:
        raise TypeError(f"merge_file should be a Path or dict but is {type(merge_file)}")

    # print info what is going to happen
    if _is_main_process():
        logger: MMLogger = MMLogger.get_current_instance()
        info = f"merge dict:\n{_cfg_to_json(Config(merge_file).to_dict())}" if isinstance(merge_file, dict) else f"'{merge_file}'"
        logger.info(f"Add cfg: {info}")
        with _allow_duplicated_logs(logger):
            for k in cfg_m.keys():
                if k in cfg:
                    logger.warning(f"Overwriting '{k}' which is already in cfg!")

    # merge
    cfg.merge_from_dict(cfg_m, allow_list_keys=False)


def update_data_root(cfg, data_root):
    # prepare some dicts to update the cfg
    data_root = str(Path(data_root).expanduser().resolve())
    dr_dict = dict(data_root=data_root)
    dl_dict = dict(dataset=dr_dict)
    cf_dict = dict(data_root=data_root, train_val_dataloader=dl_dict)
    # update all the configs and their sub-dicts accordingly
    merge(cfg, dict(data_root=data_root,
                    train_dataset=dr_dict, val_dataset=dr_dict, train_val_dataset=dr_dict,
                    train_dataloader=dl_dict, val_dataloader=dl_dict,
                    test_dataloader=dl_dict, train_val_dataloader=dl_dict,
                    val_cfg=cf_dict, test_cfg=cf_dict,
                    val_evaluator=dr_dict, test_evaluator=dr_dict))


def build_run_name(cfg, amp_enabled: bool = False):

    model = f"{cfg.model_name}_{cfg.model_backbone_weights_name}"
    dataset = cfg.dataset_name
    seeds = f"{cfg.seed}_{cfg.sampler_seed}_{cfg.data_seed}"
    train_pipe = cfg.train_pipeline_name
    schedule = cfg.schedule_name
    amp = '_amp' if amp_enabled else ''

    # Naming convention: 'model_dataset_seeds_train_pipeline_schedule(_amp)'
    run_name = f"{model}_{dataset}_{seeds}_{train_pipe}_{schedule}{amp}".replace('-','_')
    return run_name


def get_unused_incremental_run_name(work_dir:str, run_name: str):
    # NOTE: This should be run AFTER init_dist was called! (unless you really have an non distributed env)
    #       Otherwise, ranks might increment to different values because read timings are not synchronized
    #       and a slow rank will see the already created dir of a fast rank...
    def _get_unused_incremental_run_name(work_dir:str, run_name: str):
        i = 1
        while (Path(work_dir) / f"{run_name}_{i}").exists():
            i += 1
        return f"{run_name}_{i}"

    if not is_distributed():
        assert 'LOCAL_RANK' not in os.environ, "Only use this function in initialized dist envs (we found env var LOCAL_RANK)"
        return _get_unused_incremental_run_name(work_dir, run_name)
    else:
        if is_main_process():
            _run_name = [_get_unused_incremental_run_name(work_dir, run_name)]
        else:
            _run_name = [None]
        broadcast_object_list(_run_name, src=0)
        return _run_name[0]


def _empty(dir: Path):
    return len(list(dir.iterdir())) == 0


def get_available_run_name(work_dir, run_name):

    if (Path(work_dir) / run_name).exists() and not _empty(Path(work_dir) / run_name):
        noa_run_name = run_name
        new_run_name = get_unused_incremental_run_name(work_dir, run_name)  # e.g. run_name_1, etc. ...
        if is_main_process():
            logger: MMLogger = MMLogger.get_current_instance()
            logger.warning(f"Searching in base work_dir: {work_dir}")
            logger.warning(f"Requested 'run_name' already exists  : {noa_run_name}")
            logger.warning(f"Switch to 'run_name' (next free inc.): {new_run_name}")
        run_name = new_run_name
    barrier()
    return run_name


def init_env_like_runner(cfg):
    # This function executes the 'set_multi_processing' and 'init_dist' functions like
    # the runner instance will do but before the runner is built. We do this so that we
    # can use the dist functionality in main before the runner is actually built.
    #
    # NOTE: it's safe to call set_multi_processing and init_dist twice as they are idempotent
    #
    # https://github.com/open-mmlab/mmengine/blob/main/mmengine/runner/runner.py#L363
    # https://github.com/open-mmlab/mmengine/blob/main/mmengine/runner/runner.py#L648
    cfg = copy.deepcopy(cfg)
    distributed = True if cfg.launcher != 'none' else False
    env_cfg: dict = cfg.get('env_cfg', {})
    mp_cfg: dict = env_cfg.get('mp_cfg', {})
    set_multi_processing(**mp_cfg, distributed=distributed)

    if distributed and not is_distributed():
        dist_cfg: dict = env_cfg.get('dist_cfg', {})
        init_dist(cfg.launcher, **dist_cfg)


def init_eval_workers(args):
    # We have to init eval_workers in __main__ in order to gracefully kill them in finally!
    # A reference will be passed to CocoMetric_RDB like:
    # main -> runner.eval_workers -> ValLoop_RDB.__init__ -> CocoMetric_RDB
    if args.num_eval_workers is not None and args.num_eval_workers > 0 and is_main_process():
        num_worker = min(args.num_eval_workers, os.cpu_count())
        logger: MMLogger = MMLogger.get_current_instance()
        logger.info(f"Starting {num_worker} eval workers for parallel evaluation ({mp.get_start_method()})")
        eval_workers = mp.Pool(processes=num_worker)
    else:
        eval_workers = None
    return eval_workers


def set_torch_home(torch_home: str):

    # overwrite torch_home if provided
    # if not provided, we use the default model_hub in the same dir as this script
    if torch_home is not None:
        torch_home = Path(torch_home).expanduser().resolve()
        os.environ['TORCH_HOME'] = str(torch_home)
    elif 'TORCH_HOME' not in os.environ:
        torch_home = Path(__file__).parent.resolve() / 'model_hub'
        os.environ['TORCH_HOME'] = str(torch_home)
    elif 'TORCH_HOME' in os.environ:
        torch_home = Path(os.environ['TORCH_HOME']).expanduser().resolve()

    # force huggingface_hub to use the same cache dir as torch_home
    # TODO: make this configurable?
    try:
        import timm
        if timm.models._hub.has_hf_hub():
            import huggingface_hub
            os.environ['HF_HUB_CACHE'] = str(torch_home / 'hub')
            huggingface_hub.constants.HF_HUB_CACHE = str(torch_home / 'hub')
            huggingface_hub.constants.HF_HUB_DISABLE_TELEMETRY = True
    except ImportError:
        pass

    if _is_main_process():
        if not torch_home.exists():
            torch_home.mkdir(parents=True, exist_ok=True)
        logger: MMLogger = MMLogger.get_current_instance()
        logger.info(f"TORCH_HOME: {os.environ['TORCH_HOME']}")
        if os.environ.get('HF_HUB_CACHE', None) is not None:
            logger.info(f"HF_HUB_CACHE: {os.environ['HF_HUB_CACHE']}")


def _auto_unfreeze_stages(cfg, logger):
    if cfg.model.backbone.frozen_stages != -1:
        cfg.model.backbone['frozen_stages'] = -1
        if _is_main_process():
            logger.info("Automatically set model.backbone.frozen_stages=-1 when using random init for backbone weights!")


def _resolve_weights(registry: dict, filter: str, weights: str):

    filter = f"{filter}." if not filter.endswith(".") else filter
    available_weights = [w for w in registry if w.startswith(filter)]
    assert weights in available_weights, f"Model '{filter[:-1]}' has no weights: '{weights}'. Please use one of: {available_weights}!"

    return registry[weights]


def _set_backbone_weights_to_random(cfg, logger):
        _auto_unfreeze_stages(cfg, logger)
        model_cfg = dict(backbone=dict(init_cfg=None))
        merge(cfg, dict(model_backbone_weights=f'{cfg.compatible_backbone_weights}.random', model=model_cfg))


def resolve_backbone_init_cfg(cfg, logger):

    filter = cfg.compatible_backbone_weights  # e.g. mmdet.resnet50 or timm.resnet50
    implementation = filter.split(".")[0]
    assert implementation in ['mmdet', 'mmpre', 'timm', 'd2'], f"Unsupported implementation: {implementation}!"

    # handle random init
    if cfg.model.backbone.init_cfg is None:
        _set_backbone_weights_to_random(cfg, logger)
        return

    assert isinstance(cfg.model.backbone.init_cfg, dict), "cfg.model.backbone.init_cfg should be a dict or None!"
    if not 'resolve' in list(cfg.model.backbone.init_cfg.keys()):
        return  # do nothing if it's not a resolve dict, we assume its a custom init_cfg

    # resolve weights
    weights = cfg.model.backbone.init_cfg.pop('resolve')
    prefix = cfg.model.backbone.init_cfg.pop('prefix', None)
    if _is_main_process():
        logger.info(f"Resolve backbone weights: {weights}")

    if weights in ['random', 'Random', 'RANDOM', 'none', 'None', None]:
        _set_backbone_weights_to_random(cfg, logger)
        return
    else:
        if implementation in ['mmdet', 'mmpre', 'd2']:
            init_cfg = dict(type=PretrainedInit, checkpoint=_resolve_weights(BACKBONE_WEIGHTS, filter, weights), prefix=prefix)
        elif implementation == 'timm':
            init_cfg = _resolve_weights(BACKBONE_WEIGHTS, filter, weights)
        else:
            raise NotImplementedError(f"Unsupported implementation: {implementation}!")
    model_cfg = dict(backbone=dict(init_cfg=init_cfg))
    merge(cfg, dict(model_backbone_weights=weights, model=model_cfg))


def build_cfg(args):
    """
    Dynamically build a config from args
    """
    if _is_main_process():
        logger: MMLogger = MMLogger.get_current_instance()
    else:
        logger = None

    # Build the config
    if args.config is not None:
        # either load a single config file (thats what mm does)...
        if _is_main_process():
            logger.info(f"Loading single config file: '{args.config}'")
            logger.warning(f"Note that we ignore partial config args in this case!")
        cfg = Config.fromfile(args.config)
        cfg.run_name = str(Path(args.config).name)  # in this case simply use the file name
    else:
        # or load and merge partial configs :)
        _assert_partial_configs(args)
        cfg = Config()
        cfg.run_name = None  # will be populated after everything is configured
        if args.cfg_root is None:
            cfg_root = Path(__file__).parent / 'configs'
        else:
            cfg_root = Path(args.cfg_root).expanduser().resolve()
        # load and merge
        merge(cfg, cfg_root / 'runtimes'   / args.runtime)
        merge(cfg, cfg_root / 'evaluators' / args.evaluator)
        merge(cfg, cfg_root / 'schedules'  / args.schedule)
        merge(cfg, cfg_root / 'models'     / args.model)  # this must be merged after schedules to allow optim overrides!
        merge(cfg, cfg_root / 'datasets'   / args.dataset)
        merge(cfg, cfg_root / 'datasets'   / args.dataloader)
        merge(cfg, cfg_root / 'pipelines'  / args.train_pipeline)
        merge(cfg, cfg_root / 'pipelines'  / args.test_pipeline)
        # REQUIRED dynamic updates
        # NOTE: we do update instead of merge here so we don't produce log messages
        #       these updates are no actual cfg modifications but simply required to
        #       fix the partial configs as there can't be inheritance in this case.
        # NOTE: cfg.backend_args is defined in default_runtime.py
        # pipeline
        assert cfg.train_pipeline[0]['type'] == LoadImageFromFile, "First transform in train pipeline should be 'LoadImageFromFile'"
        assert cfg.test_pipeline[0]['type'] == LoadImageFromFile, "First transform in test pipeline should be 'LoadImageFromFile'"
        cfg.train_pipeline[0].update(backend_args=cfg.backend_args)
        cfg.test_pipeline[0].update(backend_args=cfg.backend_args)
        assert cfg.train_pipeline[1]['type'] == LoadAnnotations, "Second transform in train pipeline should be 'LoadAnnotations'"
        assert cfg.test_pipeline[2]['type'] == LoadAnnotations, "Third  transform in test  pipeline should be 'LoadAnnotations'"
        # Now we have to set annotations types for LoadAnnotations from model specific cfg!
        # See also below, we have to adapt val_evaluator and test_evaluator as well!
        cfg.train_pipeline[1].update(cfg.train_pipeline_LA)
        cfg.test_pipeline[2].update(cfg.test_pipeline_LA)
        # dataset
        cfg.train_dataset.update(pipeline=cfg.train_pipeline, backend_args=cfg.backend_args)
        cfg.val_dataset.update(pipeline=cfg.test_pipeline, backend_args=cfg.backend_args)
        cfg.train_val_dataset.update(pipeline=cfg.test_pipeline, backend_args=cfg.backend_args)
        # dataloader
        cfg.train_dataloader.update(dataset=cfg.train_dataset)
        cfg.val_dataloader.update(dataset=cfg.val_dataset)
        cfg.test_dataloader.update(dataset=cfg.val_dataset)
        cfg.train_val_dataloader.update(dataset=cfg.train_val_dataset)
        # val_cfg and val_evaluator (and test)
        cfg.val_cfg.update(main_val_dataset=cfg.dataset_name, train_val_dataloader=cfg.train_val_dataloader)
        cfg.test_cfg.update(main_val_dataset=cfg.dataset_name, train_val_dataloader=cfg.train_val_dataloader)
        cfg.val_evaluator.update(backend_args=cfg.backend_args)
        cfg.test_evaluator.update(backend_args=cfg.backend_args)
        if 'derive_bbox_from_mask' in cfg:
            cfg.val_evaluator['derive_bbox_from_mask'] = cfg.derive_bbox_from_mask
            cfg.test_evaluator['derive_bbox_from_mask'] = cfg.derive_bbox_from_mask

        # If the model will not predict masks, set metrics to bbox only
        if 'with_mask' not in cfg.test_pipeline_LA or cfg.test_pipeline_LA['with_mask'] == False:
            cfg.val_evaluator['metrics'] = dict([(k, ['bbox']) for k in cfg.val_evaluator['metrics'].keys()])
            cfg.test_evaluator['metrics'] = dict([(k, ['bbox']) for k in cfg.test_evaluator['metrics'].keys()])
        # model and optimizer name for logging and run_name  TODO: move this to config?
        cfg.model_name = f"{cfg.model_framework_name}_{cfg.model_backbone_name}_{cfg.model_neck_name}"

        # Add model specific custom_hooks, e.g. EMA hook
        if '_custom_hooks' in cfg:
            cfg.custom_hooks.extend(cfg._custom_hooks)

    # OPTIONAL dynamic updates
    # Shortcut overwrites (see below for manual overwrites via --cfg-options)
    # explicit run_name if not set in config
    # NOTE: in case of resume, run_name will be set to the resumed run later
    # NOTE: if not set here, a run_name will be generated at the end of this function
    if args.run_name is not None and cfg.run_name != args.run_name and args.resume is None:
        _print_update_info('run-name', args.run_name)
        cfg.run_name = args.run_name

    # root_dir
    if args.data_root is not None:
        _print_update_info('data-root', args.data_root)
        update_data_root(cfg, args.data_root)

    # wandb
    if args.wandb_entity is not None:
        if wandb is None:
            raise ImportError("wandb is not installed. Install it (e.g. `uv pip install wandb`) to use --wandb-entity.")
        # We don't print update info for wandb as it will print enough stuff anyways.
        assert args.wandb_project is not None, "Please provide both, --wandb-entity and --wandb-project"
        if args.wandb_mode is None:
            if _is_main_process():
                logger.info(f"Automatically set wandb_mode to 'online'. For offline mode use: --wandb-mode offline")
            args.wandb_mode = 'online'
        # TODO: change the assert below to something more robust
        assert cfg.custom_hooks[0]['type'] == LoggerHook_RDB, "First custom hook should be 'LoggerHook_RDB' when using wandb!"
        wandb_cfg=dict(entity=args.wandb_entity, project=args.wandb_project, mode=args.wandb_mode, group=args.wandb_group)
        cfg.custom_hooks[0].update(wandb_cfg=wandb_cfg)

    # enforce every model cfg defines frozen_stages!
    assert 'frozen_stages' in cfg.model.backbone.keys(), "Please provide 'frozen_stages' in your backbone config!"
    # TODO: assert model implements _freeze_stages or something similar

    # backbone weights
    if args.model_backbone_weights is not None:
        # assert not strictly necessary but will keep cli args clean and non confusing
        assert args.model_weights is None, "Please only use one of --model-weights or --model-backbone-weights as the former would override the latter."
        _print_update_info('model-backbone-weights', args.model_backbone_weights)
        prefix = cfg.model.backbone.init_cfg.get('prefix', None)
        cfg.model.backbone.init_cfg = dict(resolve=args.model_backbone_weights, prefix=prefix)

    resolve_backbone_init_cfg(cfg, logger)
    i, m, w = cfg.model_backbone_weights.split('.')
    cfg.model_backbone_implementation = i
    cfg.model_backbone_name_full = m
    cfg.model_backbone_weights_name = w

    # TODO: implement resolve for model weights
    # model weights
    if args.model_weights is not None:
        _print_update_info('model-weights', args.model_weights)
        # Clear backbone init_cfg so building/initializing the model does not
        # needlessly download or load ImageNet backbone weights that will be
        # immediately overwritten by the full detector checkpoint.
        model_cfg = dict(init_cfg=dict(type=PretrainedInit, checkpoint=args.model_weights))
        if 'backbone' in cfg.model and isinstance(cfg.model.backbone, dict):
            model_cfg['backbone'] = dict(init_cfg=None)
        merge(cfg, dict(model=model_cfg))


    # random seeds and determinism
    if args.seed is not None:
        _print_update_info('seed', args.seed)
        merge(cfg, dict(randomness=dict(seed=args.seed)))

    if args.sampler_seed is not None:
        _print_update_info('sampler-seed', args.sampler_seed)
        merge(cfg, dict(train_dataloader=dict(sampler=dict(sampler_seed=args.sampler_seed))))

    if args.data_seed is not None:
        _print_update_info('data-seed', args.data_seed)
        merge(cfg, dict(train_dataloader=dict(worker_init_fn=dict(data_seed=args.data_seed))))

    # duplicate these for easy access in wandb and build_run_name
    cfg.seed = cfg.randomness.seed
    cfg.sampler_seed = cfg.train_dataloader.sampler.sampler_seed
    cfg.data_seed = cfg.train_dataloader.worker_init_fn.data_seed

    # TODO: decide on a default
    #if args.deterministic is not None:
    #    _print_update_info('deterministic', args.deterministic)
    #    merge(cfg, dict(randomness=dict(deterministic=args.deterministic)))

    if args.extra_datasets is None:
        cfg.val_cfg.extra_val_datasets = None
        cfg.test_cfg.extra_val_datasets = None
    else:
        _print_update_info('extra-datasets', args.extra_datasets)
        merge(cfg, dict(val_cfg=dict(extra_val_datasets=args.extra_datasets),
                        test_cfg=dict(extra_val_datasets=args.extra_datasets)))

    # TODO: what else do want as quick option?

    # manual overwrites
    if args.cfg_options is not None:
        _print_update_info('cfg-options', args.cfg_options)
        cfg.merge_from_dict(args.cfg_options)

    # launcher
    cfg.launcher = args.launcher

    # base work_dir (will be expanded in main() depending on run_name and resume options)
    if args.work_dir is not None:
        cfg.work_dir = str(Path(args.work_dir).expanduser().resolve())
    else:
        cfg.work_dir = str(Path('./runs').expanduser().resolve())

    # enable automatic-mixed-precision training
    if args.amp:
        cfg.optim_wrapper.type = AmpOptimWrapper_RDB  # lazy import
        cfg.optim_wrapper.loss_scale = 'dynamic'
        cfg.amp = True
    else:
        cfg.amp = False

    # enable automatically scaling LR
    if args.auto_scale_lr:
        if 'auto_scale_lr' in cfg and \
                'enable' in cfg.auto_scale_lr and \
                'base_batch_size' in cfg.auto_scale_lr:
            cfg.auto_scale_lr.enable = True
        else:
            raise RuntimeError('Can not find "auto_scale_lr" or '
                               '"auto_scale_lr.enable" or '
                               '"auto_scale_lr.base_batch_size" in your'
                               ' configuration file.')

    if args.resume is not None and args.resume != '':
        # the resume arg can be either:
        # --resume run_name
        # --resume /path/run_name
        # --resume /path/run_name/checkpoint.pth
        # --resume /path/runs/run_name/some_file
        r = Path(args.resume).expanduser().resolve()

        # by default, auto-resume from last checkpoint in run
        checkpoint = None
        # if  a specific checkpoint was given, resume from that
        if r.suffix == '.pth':
            checkpoint = str(r)

        cfg.resume = True
        cfg.load_from = checkpoint
        cfg.run_name = str(r.parent.stem) if r.is_file() else str(r.stem)

        # in any case, check if a run with the given name exists in the work_dir
        assert (Path(cfg.work_dir) / cfg.run_name).exists(), f"Can't find run '{cfg.run_name}' in: {cfg.work_dir}"


    if args.val_only:
        cfg.val_only = True
    else:
        cfg.val_only = False

    if args.val_only_epochs is not None:
        # some checks to fail early
        assert args.resume is not None, "Please provide --resume run when using --val-only-epochs."
        assert cfg.load_from is None, "Please don't provide explicit checkpoint in --resume when using --val-only-epochs (only a run dir)."
        cfg.val_only = True
        cfg.val_only_epochs = args.val_only_epochs
    else:
        cfg.val_only_epochs = None

    # ensure sync_bn is set correctly (protect against overrides, currently not the case though)
    if 'assert_sync_bn' in cfg:
        assert cfg.assert_sync_bn == cfg.sync_bn, (
            f"The model requires sync_bn={cfg.assert_sync_bn} but we got: {cfg.sync_bn}, please check overrides!"
            )

    # set test_pipeline_name which for metrics logging and evaluation
    assert 'test_pipeline_name' in cfg, "Please provide 'test_pipeline_name' in your cfg!"
    # TODO: change the assert below to something more robust
    assert cfg.custom_hooks[0]['type'] == LoggerHook_RDB, "First custom hook should be 'LoggerHook_RDB'"
    cfg.custom_hooks[0]['test_pipeline_name'] = cfg.test_pipeline_name
    cfg.val_cfg.test_pipeline_name = cfg.test_pipeline_name
    cfg.test_cfg.test_pipeline_name = cfg.test_pipeline_name

    # if the run_name is not set yet, we generate one
    if cfg.run_name is None:
        cfg.run_name = build_run_name(cfg, args.amp)

    # Re-evaluate main validation dataset and compare against existing metrics
    if args.re_evaluate:
        cfg.val_cfg.update(re_evaluate_main=True)
        cfg.test_cfg.update(re_evaluate_main=True)

    if args.fixed_val_seed is not None:
        assert args.val_only, "Fixed random seed should only be used with '--val-only' runs, not training!"
        cfg.val_cfg.update(with_fixed_random_seed=args.fixed_val_seed)
        cfg.test_cfg.update(with_fixed_random_seed=args.fixed_val_seed)

    if args.test_model_complexity:
        # TODO: relax this constraint
        assert args.test_pipeline in ['test_model_complexity_1280x800.py',
                                      'test_model_complexity_1024x1024.py',
                                      'test_model_complexity_896x896.py']

        # activate model stats
        cfg['test_model_complexity'] = True

        # set deterministic False:
        cfg.randomness['deterministic'] = False
        if _is_main_process():
            logger.warning("To collect model stats, we set deterministic=False!")

        # Fix shape issues here:
        # 1. batch_augments can cause problems in train latency (only mask2former as of now)
        if 'batch_augments' in cfg.model['data_preprocessor']:
            cfg.model['data_preprocessor'].pop('batch_augments')
            if _is_main_process():
                logger.warning("To collect model stats, we remove 'batch_augments' which might cause problems!")
    else:
        cfg['test_model_complexity'] = False

    #assert args.dry_run is not None, "Please provide --dry-run as a flag!"
    if args.dry_run:

        if not cfg.run_name.startswith('dry_run_'):
            cfg.run_name = f"dry_run_{cfg.run_name}"
        cfg.train_cfg['max_epochs'] = 1

        # reduce the number of iterations for train and val
        # assuming a batch size of 2/1 and 8 GPUs, lets do 10 batches for train and val per dataset
        num_train, num_val = 160, 80
        # datasets
        cfg.train_dataset.update(indices=num_train)
        cfg.val_dataset.update(indices=num_val)
        cfg.train_val_dataset.update(indices=num_val)
        # dataloader
        cfg.train_dataloader.update(dataset=dict(indices=num_train))
        cfg.val_dataloader.update(dataset=dict(indices=num_val))
        cfg.test_dataloader.update(dataset=dict(indices=num_val))
        cfg.train_val_dataloader.update(dataset=dict(indices=num_val))
        # val_cfg and val_evaluator (and test)
        cfg.val_cfg.update(dry_run=True,  train_val_dataloader=dict(dataset=dict(indices=num_val)))
        cfg.test_cfg.update(dry_run=True, train_val_dataloader=dict(dataset=dict(indices=num_val)))

        if cfg.val_only_epochs is not None:
            cfg.val_only_epochs = [1]

    if args.stop_after_epoch is not None:
        assert isinstance(args.stop_after_epoch, int), "Please provide an integer for --stop-after-epoch"
        cfg.custom_hooks.append(dict(type=SplitTrainingHook_RDB, stop_after_epoch=args.stop_after_epoch))

    if args.debug_autograd:
        torch.autograd.set_detect_anomaly(True)

    if args.format_only:
        cfg.val_evaluator['format_only'] = True
        cfg.test_evaluator['format_only'] = True

    return cfg


def parse_args():
    parser = argparse.ArgumentParser(description='Train a detector')
    # system setup
    parser.add_argument('--torch-home', help='the dir to download pre-trained model weights')
    parser.add_argument('--work-dir',   help='the dir to save logs and models')
    parser.add_argument('--run-name',   help='overwrite run_name in cfg')
    parser.add_argument('--cfg-root',   help='the dir to search for partial configs')
    parser.add_argument('--data-root',  help='overwrite data_root in cfg')
    # wandb
    parser.add_argument('--wandb-entity',  type=str, nargs='?', const=None, default=None, help="wandb.init(entity=...)")
    parser.add_argument('--wandb-project', type=str, nargs='?', const=None, default=None, help="wandb.init(project=...)")
    parser.add_argument('--wandb-group',   type=str, nargs='?', const=None, default=None, help="wandb.init(group=...)")
    parser.add_argument('--wandb-mode',    type=str, nargs='?', const=None, default=None, help="wandb.init(mode=...) defaults to 'online' if entity and project are provided")
    # single config file
    parser.add_argument('config', nargs='?', default=None, help='A single train config file that defines everything. Partial config options will be ignored in this case!')
    # partial config files (relative path inside cfg-root)
    parser.add_argument('--runtime',        default='default_runtime.py')
    parser.add_argument('--evaluator',      default='robdet_eval.py')
    parser.add_argument('--dataset',        default='ms_coco.py')
    parser.add_argument('--dataloader',     default='dataloader.py')
    parser.add_argument('--model',          default='mask_rcnn/mask_rcnn_r50_fpn.py')
    parser.add_argument('--schedule',       default='swin_mm_3x.py')
    parser.add_argument('--train-pipeline', default='train_lsj.py')
    parser.add_argument('--test-pipeline',  default='test_se_800.py')
    # overwrite shortcuts for frequently used settings (use --cfg-options for more specific manual changes to the cfg)
    parser.add_argument('--model-weights', help='overwrite model weights init_cfg (checkpoint)')
    parser.add_argument('--model-backbone-weights', help='overwrite backbone weights. Use "random" to train backbone from scratch')
    parser.add_argument('--seed', type=int, help="overwrite seed to init model weights")
    parser.add_argument('--sampler-seed', type=int, help="overwrite seed of dataloader sampler")
    parser.add_argument('--data-seed', type=int, help="overwrite seed of dataloader workers")
    # TODO: add overwrites for deterministic settings (torch, cuda, ...)
    #parser.add_argument('--deterministic', help="overwrite deterministic algorithms")
    parser.add_argument('--extra-datasets', type=str, choices=['nao', 'coco-o', 'coco-c', 'ocs-coco'], nargs='+', help='Additional datasets to be used in evaluation')
    # manual overwrite
    parser.add_argument(
        '--cfg-options',
        nargs='+',
        action=DictAction,
        help='override some settings in the used config, the key-value pair '
        'in xxx=yyy format will be merged into config file. If the value to '
        'be overwritten is a list, it should be like key="[a,b]" or key=a,b '
        'It also allows nested list/tuple values, e.g. key="[(a,b),(c,d)]" '
        'Note that the quotation marks are necessary and that no white space '
        'is allowed.')

    # more settings we need :)
    parser.add_argument('--num-eval-workers', type=int, default=99, help="number of workers for parallel eval (default: 99)")
    parser.add_argument('--amp', action='store_true', default=False, help='enable automatic-mixed-precision training')
    parser.add_argument('--auto-scale-lr', action='store_true', help='enable automatically scaling LR.')
    parser.add_argument('--resume', type=str, help='resume a run or a specific checkpoint in a run dir (default is last_checkpoint in run)')
    parser.add_argument('--val-only', action='store_true', default=False, help='only run evaluation (for a single checkpoint)')
    parser.add_argument('--val-only-epochs', type=int, nargs='+', help='only run evaluation (for the epoch checkpoints of --resume run)')
    parser.add_argument('--dry-run', action='store_true', default=False, help='Run a very short training and validation loop for debugging')
    parser.add_argument('--re-evaluate', action='store_true', default=False, help='Re-evaluate the main val datasets and compare against existing metrics')
    parser.add_argument('--fixed-val-seed', type=int, default=None, help='Run evaluation with fixed random seed (e.g. DiffusionDet)')
    parser.add_argument('--stop-after-epoch', type=int, help='Stop training after this many epochs have been completed, e.g. to avoid runtime limits on a cluster')
    parser.add_argument('--debug-autograd', action='store_true', default=False, help='Enable autograd anomaly detection for debugging')
    parser.add_argument('--test-model-complexity', action='store_true', default=False, help='Enable Param, FLOP, Activation counting.')
    parser.add_argument('--format-only', action='store_true', default=False, help='Only save predictions but do not run evaluation.')

    parser.add_argument('--launcher', choices=['none', 'pytorch', 'slurm', 'mpi'], default='none', help='job launcher')
    # When using PyTorch version >= 2.0.0, the `torch.distributed.launch`
    # will pass the `--local-rank` parameter to `tools/train.py` instead
    # of `--local_rank`.
    parser.add_argument('--local_rank', '--local-rank', type=int, default=0)
    args = parser.parse_args()
    if 'LOCAL_RANK' not in os.environ:
        os.environ['LOCAL_RANK'] = str(args.local_rank)

    return args


@record
def main(cfg: Config, eval_workers: multiprocessing.pool.Pool):

    # Reduce the number of repeated compilations and improve training speed.
    setup_cache_size_limit_of_dynamo()

    # update base work_dir to run specific path
    if cfg.resume:
        # run_name derived from --resume in build_cfg
        cfg.work_dir = str(Path(cfg.work_dir) / cfg.run_name)
    else:
        # start a new run
        cfg.run_name = get_available_run_name(cfg.work_dir, cfg.run_name)
        cfg.work_dir = str(Path(cfg.work_dir) / cfg.run_name)

    # if format_only, save them to work_dir/run_name
    if cfg.val_evaluator['format_only']:
        cfg.val_evaluator['outfile_prefix'] = cfg.work_dir
        cfg.test_evaluator['outfile_prefix'] = cfg.work_dir

    # build the runner from config
    if _is_main_process():
        print("------------------------------------------------------------")
        logger: MMLogger = MMLogger.get_current_instance()
        logger.info(f"Start Runner...")

    if 'runner_type' not in cfg:
        runner = Runner.from_cfg(cfg)  # build the default runner
    else:
        runner = RUNNERS.build(cfg)    # build a custom runner

    # We have to keep a reference to eval_workers for CocoMetric_RDB (forwarded in ValLoop_RDB.__init__)
    runner.eval_workers = eval_workers

    # start val_only if requested
    if cfg.test_model_complexity and isinstance(runner, Runner_RDB):
        runner.test_model_complexity(cfg)
    elif cfg.val_only and isinstance(runner, Runner_RDB):
        runner.val_only(cfg.val_only_epochs)
    else:
        # otherwise, start training (includes normal val)
        runner.train()

    # tar results if requested and move everything back to the actual work dir if required
    if is_main_process():
        if wandb is not None and wandb.run is not None:
            wandb.finish()


if __name__ == '__main__':

    args = parse_args()
    set_torch_home(args.torch_home)
    cfg = build_cfg(args)
    init_env_like_runner(cfg)  # early init so we can use dist functions
    eval_workers = init_eval_workers(args)  # without reference, we can't do the finally below, which is not good

    try:
        main(cfg, eval_workers)
    except KeyboardInterrupt:
        pass
    except Exception as e:
        raise e
    finally:
        if wandb is not None and wandb.run is not None:
            wandb.finish()
        if eval_workers is not None:
            eval_workers.close()
            eval_workers.join()
        if is_distributed():
            torch.distributed.destroy_process_group()  # this has to be called on every rank
