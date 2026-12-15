import os
import sys
import logging
import random
import time
import copy
from typing import Optional
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch.utils.data._utils.worker import _generate_state

from mmdet.registry import MODELS
from mmengine.model import is_model_wrapper
from mmengine.device import is_musa_available
from mmengine.dist import get_rank, sync_random_seed
from mmengine.logging import print_log
from mmengine.utils import digit_version
from mmengine.utils.dl_utils import TORCH_VERSION
from mmengine.dist import get_rank


def set_random_seed(seed: Optional[int] = None,
                    deterministic: bool = False,
                    diff_rank_seed: bool = False,
                    cuda_matmul_allow_tf32: bool = False,
                    ) -> int:
    """Better set random seed.

    # NOTE: In order to minimize RNG collisions, we do a re-seed, similar to what torch DataLoader does
    #       with num_workers > 0 (multiprocessing). This allows us to set seeds with seed += rank
    #       in case diff_rank_seed=True without risking collisions down the line.
    # NOTE: We further use _generate_state to avoid RNG collisions between python and numpy random!
    #       Since collisions between ranks are already handled, we can just use worker_id=0 here.
    # TODO: Add reference to python-numpy-RNG seed sequence discussion here. Update when 'fixed'?.

    Args:
        seed (int, optional): Seed to be used.
        deterministic (bool): Whether to set the deterministic option for
            CUDNN backend, i.e., set `torch.backends.cudnn.deterministic`
            to True and `torch.backends.cudnn.benchmark` to False.
            Defaults to False.
        diff_rank_seed (bool): Whether to add rank number to the random seed to
            have different random seed in different threads. Defaults to False.
    """
    if seed is None:
        seed = sync_random_seed()

    if diff_rank_seed:
        rank_seed = seed + get_rank()
    else:
        rank_seed = seed

    # re-seed to minimize RNG collisions
    g = torch.Generator()
    g.manual_seed(rank_seed)
    re_seed = torch.empty((), dtype=torch.int64).random_(generator=g).item()
    np_seed = _generate_state(base_seed=re_seed, worker_id=0)

    random.seed(re_seed)
    torch.manual_seed(re_seed)
    np.random.seed(np_seed)

    if is_musa_available():
        torch.musa.manual_seed_all(re_seed)

    if cuda_matmul_allow_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True

    if deterministic:
        if torch.backends.cudnn.benchmark:
            print_log(
                'torch.backends.cudnn.benchmark is going to be set as '
                '`False` to cause cuDNN to deterministically select an '
                'algorithm',
                logger='current',
                level=logging.WARNING)
        torch.backends.cudnn.deterministic = True  # deterministic cudnn
        torch.backends.cudnn.benchmark = False     # deterministic cudnn algorithm selection

        # https://docs.nvidia.com/cuda/cublas/index.html#results-reproducibility
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ":4096:8"  # deterministic cublas

        if digit_version(TORCH_VERSION) >= digit_version('2.1.0'):
            print_log(
                    "'torch.use_deterministic_algorithms(True)' will run OOM with torch > 2.1.0 so we "
                    "simply don't set it right now. See: https://github.com/pytorch/vision/issues/8168",
                    logger='current',
                    level=logging.WARNING)
            # TODO: is this actually the case in mmdet?
            # TODO: enable when fixed
            #torch.use_deterministic_algorithms(True)    # deterministic cudnn + torch
        elif digit_version(TORCH_VERSION) >= digit_version('1.10.0'):
            print_log(
                    "Note that despite setting 'torch.use_deterministic_algorithms(True)', not all methods have a "
                    "deterministic implementation, e.g. 'roi_align'! Differences are very small though.",
                    logger='current',
                    level=logging.WARNING)
            torch.use_deterministic_algorithms(True)  # deterministic cudnn + torch

    seed_dict = {'base_seed': seed, 'rank_seed': rank_seed, 're_seed': re_seed, 'np_seed': np_seed }
    return seed_dict


# Used for --re-evaluate
def get_diffs(d1: dict, d2: dict, path=""):
    diffs = {}

    for key in d1:
        p = f"{path}.{key}" if path else key
        v1, v2 = d1[key], d2[key]
        if isinstance(v1, dict) and isinstance(v2, dict):
            nested = get_diffs(v1, v2, p)
            diffs.update(nested)
        else:
            if v1 != v2:
                # The coco metrics are in range 0 - 1, tide is in 0 - 100
                # We want to check thresholds always against 0 - 100 range!
                if not 'tide' in p:
                    v1, v2 = v1 * 100, v2 * 100
                diffs[p] = (np.abs(v1 - v2), v1, v2)
    return diffs


# Used for --re-evaluate
def _check_and_log_diff(key_path, diff, logger, decimal, metrics,
                        t_info, t_warn, t_error, only_warning=False, raise_on_error=False):

    if any(key_path.endswith(m) for m in metrics):
        d, v1, v2 = [np.round(v, decimal) for v in diff]

        log_str = f"{key_path.ljust(31)} diff: {str(d).ljust(decimal+2)}, old: {str(v1).ljust(decimal+2)}, new: {str(v2).ljust(decimal+2)})"

        if d > t_error:
            logger.warning(log_str + " CRITICAL")
            if raise_on_error:
                raise ValueError(f"New and old metrics do not match: '{key_path}' diff {d} > allowed threshold of {t_error} (old: {v1} new: {v2})")
        elif d > t_warn:
            logger.warning(log_str)
        else:
            if not only_warning:
                logger.info("   " + log_str)


# Used for --re-evaluate
def check_diffs(diff_dict: dict, logger, decimal = 3, check_secondary=False, check_others=False):

    if len(list(diff_dict.keys())) == 0:
        logger.info("No differences detected!")
        logger.info("")
        return

    # check main metrics
    PRIMARY_METRICS = ['bbox.AP', 'segm.AP', 'boundary.AP', 'tide.mean.AP']
    INFO, WARNING, ERROR = [0.0, 0.05, 0.1]
    logger.info(f"Primary metrics thresholds: {INFO} {WARNING} {ERROR} - raise on ERROR")
    for key_path, diff in diff_dict.items():
        _check_and_log_diff(key_path, diff, logger, decimal, PRIMARY_METRICS,
                            t_info=INFO, t_warn=WARNING, t_error=ERROR, raise_on_error=True)

    SECONDARY_METRICS = ['bbox.APs', 'bbox.APm', 'bbox.APl',
                         'segm.APs', 'segm.APm', 'segm.APl',
                         'boundary.APs', 'boundary.APm', 'boundary.APl',
                         'tide.mean.APs', 'tide.mean.APm', 'tide.mean.APl']

    if check_secondary:
        # check secondary metrics
        INFO, WARNING, ERROR = [0.0, 0.1, 0.2]
        logger.info(f"Secondary metrics thresholds: {INFO} {WARNING} {ERROR} - (only WARNING)")
        for key_path, diff in diff_dict.items():
            _check_and_log_diff(key_path, diff, logger, decimal, SECONDARY_METRICS,
                                t_info=INFO, t_warn=WARNING, t_error=ERROR, only_warning=True)

    if check_others:
        OTHER_METRICS = [k for k in diff_dict.keys() if (
                            (not any([k.endswith(m) for m in PRIMARY_METRICS])) and
                            (not any([k.endswith(m) for m in SECONDARY_METRICS]))
                        )]
        INFO, WARNING, ERROR = [0.0, 0.2, 0.5]
        logger.info(f"Other     metrics thresholds: {INFO} {WARNING} {ERROR} - (only WARNING)")
        for key_path, diff in diff_dict.items():
            _check_and_log_diff(key_path, diff, logger, decimal, OTHER_METRICS,
                                t_info=INFO, t_warn=WARNING, t_error=ERROR, only_warning=True)

    logger.info("")


def _get_cpu_name():

    # simple way the get processor name on linux
    if sys.platform == 'linux':
        cpuinfo = Path('/proc/cpuinfo').read_text()
        model_name = [l for l in cpuinfo.split('\n') if l.startswith('model name')][0]
        model_name = model_name.split(':')[-1].strip()
    else:
        model_name = ''

    return model_name


def get_latency(model, data_loader, optim_wrapper=None, iterations=250, warm_up=250):
    """
    Get the FWD or FWD+BWD latency of a model for the given data_loader.

    optim_wrapper=None -> Eval
    optim_wrapper=...  -> Train
    """

    if optim_wrapper:
        model.train()
    else:
        model.eval()

    if torch.cuda.is_available():
        model.cuda()

    runtime = []
    for idx, data_batch in enumerate(data_loader):

        if idx == warm_up + iterations:
            break

        if idx < warm_up:
            if optim_wrapper:
                model.train_step(data_batch, optim_wrapper)
            else:
                with torch.no_grad():
                    model.val_step(data_batch)
        else:
            torch.cuda.synchronize()
            start = time.time()
            if optim_wrapper:
                model.train_step(data_batch, optim_wrapper)
            else:
                with torch.no_grad():
                    model.val_step(data_batch)
            torch.cuda.synchronize()
            runtime.append(time.time() - start)

    # TODO: Maybe add mmdet env info as printed by runner?
    #       Or maybe move to runner and add system info in general?
    return {
        'cpu': _get_cpu_name(),
        'gpu': torch.cuda.get_device_name(),
        'mean': np.mean(runtime),
        'min': np.min(runtime),
        'max': np.max(runtime),
        'std': np.std(runtime) 
        }


def _get_relevant_modules(model):

    # root modules (model) - should be renamed after collection...
    relevant_modules = ['']

    # first level 
    for module_name, module in model.named_children():
        relevant_modules.append(module_name)

        # for roi_heads, also get second level
        if module_name == 'roi_head':
            for head_name, head_module in module.named_children():
                relevant_modules.append(f"roi_head.{head_name}")

        # DETA is wrapped as model.model so we get nested modules and nested transformer modules
        if module_name == 'model' and 'DETA' in model.__class__.__name__ :
            for deta_module_name, deta_module in module.named_children():
                relevant_modules.append(f"model.{deta_module_name}")
                if deta_module_name == 'transformer':
                    for transformer_module_name, transformer_module in deta_module.named_children():
                        relevant_modules.append(f"model.transformer.{transformer_module_name}")

    return relevant_modules


def get_params(model):
    from mmengine.analysis.complexity_analysis import parameter_count

    if is_model_wrapper(model):
        model = model.module
    else:
        model = model

    _params = parameter_count(model)
    params = dict([(m, _params[m]) for m in _get_relevant_modules(model)])
    params['model'] = params.pop('')

    # https://github.com/VITA-Group/SLaK/blob/44b4aab0611dff0023873ed6af8e0eefcea6f056/FLOPs_counter.py#L25
    if 'SLaK' in _backbone_name(model):
        non_zero_backbone_weights = sum(
            [(param!=0).sum() if len(param.size()) == 4 or len(param.size()) == 2 else 0
             for name, param in model.backbone.named_parameters()]).item()
        overcounted_backbone_weights = params['backbone'] - non_zero_backbone_weights
        params['model'] = params['model'] - overcounted_backbone_weights
        params['backbone'] = non_zero_backbone_weights

    return params


def check_unsupported_ops(flops_dict, strickt_check=True):
    """
    1. Ensures we know every unsupported op
    2. Returns unsupported ops that are not in the default ignores
    """
    from ._flops_config import (
        HAS_NO_FLOP_OPS,
        HAS_NO_ACT_OPS,
        EXTRA_SUPPORTED_FLOP_OPS,
        EXTRA_SUPPORTED_ACT_OPS,
        HAS_PYTORCH_IMPLEMENTATION,
        HAS_SPECIAL_FLOP_COUNTER,
        HAS_SPECIAL_ACT_COUNTER)
    unsupported_macs, unknown_macs = [], []
    for op in flops_dict['unsupported_ops']['macs'].keys():
        if op in HAS_NO_FLOP_OPS:
            continue
        else:
            if not (op in EXTRA_SUPPORTED_FLOP_OPS or
                    op in HAS_PYTORCH_IMPLEMENTATION or
                    op in HAS_SPECIAL_FLOP_COUNTER):
                unknown_macs.append(op)
            unsupported_macs.append(op) if op not in HAS_SPECIAL_FLOP_COUNTER else None

    unsupported_acts, unknown_acts = [], []
    for op in flops_dict['unsupported_ops']['activations'].keys():
        if op in HAS_NO_ACT_OPS:
            continue
        else:
            if not (op in EXTRA_SUPPORTED_ACT_OPS or
                    op in HAS_PYTORCH_IMPLEMENTATION or
                    op in HAS_SPECIAL_ACT_COUNTER):
                unknown_acts.append(op)
            unsupported_acts.append(op) if op not in HAS_SPECIAL_ACT_COUNTER else None

    if unknown_macs or unknown_acts:
        if strickt_check:
            raise NotImplementedError(f"Found unknown ops - macs: {unknown_macs} - activations: {unknown_acts}")
        else:
            print_log(f"Found unknown ops - macs: {unknown_macs} - activations: {unknown_acts}",
                      logger='current', level=logging.WARNING)

    return unsupported_macs, unsupported_acts


def _jit_patch_VisionMambaDet(model, cfg):

    cfg = copy.deepcopy(cfg)
    cfg.model.backbone['rms_norm'] = False
    cfg.model.backbone['fused_add_norm'] = False

    print_log(msg=f"Patching VisionMambaDet for jit: rms_norm=False, fused_add_norm=False",
              logger='current', level=logging.WARNING)

    model = MODELS.build(cfg.model)
    if torch.cuda.is_available():
        model.cuda()

    return model, cfg


def _backbone_name(model):

    if 'DETA' in model.__class__.__name__:
        # The backbone in our deta wrapper is at model.model.backbone and
        # implemented as a sequential model (Joiner), the actual backbone
        # is at idx 0:
        backbone = model.model.backbone[0]
        backbone_name = backbone.__class__.__name__

        # And an extra step for our mm backbone wrapper
        if backbone_name == 'MM_backbone_wrapper_DETA':
            backbone_name = backbone.body.__class__.__name__
    else:
        backbone_name = model.backbone.__class__.__name__

    return backbone_name


def get_flops(model, data_loader, iterations=1, cfg=None):
    """
    Counting FLOPs (MACs actually, despite the name)

    Why activations might be better than flops/macs: https://arxiv.org/pdf/2003.13678
    """
    if is_model_wrapper(model):
        model = model.module
    else:
        model = model

    # 0. Patch some models which give jit errors otherwise
    if _backbone_name(model) == 'VisionMambaDet':
        model, cfg = _jit_patch_VisionMambaDet(model, cfg)

    # 1. Naive run without extra ops - sufficient for most models
    flops_dict = _get_flops(model, data_loader, iterations=iterations)
    un_macs, un_acts = check_unsupported_ops(flops_dict, strickt_check=True)
    if not un_macs and not un_acts:
        return flops_dict

    # 2. Re-run with extra ops, this should resolve everything...
    #    Some models require cfg updates, some only cpu execution
    from ._flops_config import HAS_PYTORCH_IMPLEMENTATION
    print_log(f"Re-run to resolved ops in macs: {un_macs} activations: {un_acts}", logger='current', level=logging.INFO)
    if any([op in HAS_PYTORCH_IMPLEMENTATION for op in un_macs]):
        _cfg = None
        _check_sdpa = False

        if _backbone_name(model) == 'InternImage':
            _cfg = copy.deepcopy(cfg)
            _cfg.model['backbone']['core_op'] = 'DCNv3_pytorch'

        if _backbone_name(model) == 'TransNeXt':
            from robdet.models.backbones.transnext.maskrcnn.transnext_native import TransNeXt
            _cfg = copy.deepcopy(cfg)
            _cfg.model['backbone']['type'] = TransNeXt

        if "aten::scaled_dot_product_attention" in un_macs:
            _cfg = copy.deepcopy(cfg) if _cfg is None else _cfg

            if 'DETA' in model.__class__.__name__:
                assert 'use_fused_sdpa' in _cfg.model['backbone']['backbone']
                _cfg.model['backbone']['backbone']['use_fused_sdpa'] = False
            else:
                assert 'use_fused_sdpa' in _cfg.model['backbone']
                _cfg.model['backbone']['use_fused_sdpa'] = False
            _check_sdpa = True

        if _cfg is not None:
            del model
            torch.cuda.empty_cache()
            model = MODELS.build(copy.deepcopy(_cfg.model))
            if torch.cuda.is_available():
                model.cuda()

        # Deformable DETRs, Vit-Adapter, VRKWV-Adapter, Vit-Comer
        # NOTE: pytorch implementation is used when running on cpu
        if ("prim::PythonOp.MSDeformAttnFunction" in un_macs or
            "prim::PythonOp.MultiScaleDeformableAttnFunction" in un_macs):

            # Unfortunately, VRWKV only has a cuda implementation so we enforce
            # the pytorch path in MSDeformAttn with an env var. Hacky but well...
            if 'VRWKV' in _backbone_name(model):
                import os, importlib
                os.environ['VRWKV_FLOP_COUNTING'] = 'True'
                from robdet.models.backbones.vision_rwkv.ops.modules import ms_deform_attn
                importlib.reload(ms_deform_attn)
            else:
                model.cpu()

    flops_dict_extops = _get_flops(model, data_loader, iterations=iterations, with_extra_ops=True)
    un_macs_extops, un_acts_extops = check_unsupported_ops(flops_dict_extops, strickt_check=True)

    if not un_macs_extops and not un_acts_extops:
        assert flops_dict_extops['macs']['model'] > flops_dict['macs']['model']
        assert flops_dict_extops['activations']['model'] >= flops_dict['activations']['model']

        if "aten::scaled_dot_product_attention" in un_macs and _check_sdpa:
            # NOTE: the sdpa check is not strictly necessary. We use the native pytorch implementation
            #       in the end because it gives better estimates of the activation count, but we did
            #       implement a jit counter and want to test it :)
            print_log("Check against sdpa jit counter", logger='current', level=logging.INFO)
            if 'DETA' in model.__class__.__name__:
                _cfg.model['backbone']['backbone']['use_fused_sdpa'] = True
            else:
                _cfg.model['backbone']['use_fused_sdpa'] = True

            del model
            torch.cuda.empty_cache()
            model = MODELS.build(_cfg.model)
            if torch.cuda.is_available():
                model.cuda()
            if ("prim::PythonOp.MSDeformAttnFunction" in un_macs or
                "prim::PythonOp.MultiScaleDeformableAttnFunction" in un_macs):
                assert 'VRWKV' not in _backbone_name(model)
                model.cpu()
            _sdpa_check = _get_flops(model, data_loader, iterations=iterations, with_extra_ops=True)
            _sdpa_un_macs, _sdpa_un_acts = check_unsupported_ops(_sdpa_check, strickt_check=True)
            assert not _sdpa_un_macs and not _sdpa_un_acts
            assert _sdpa_check['macs']['model'] == flops_dict_extops['macs']['model']
            assert _sdpa_check['activations']['model'] > flops_dict['activations']['model']
            assert _sdpa_check['activations']['model'] < flops_dict_extops['activations']['model']

        return flops_dict_extops

    raise NotImplementedError(f"The following ops are known but couldn't be resolved - "
                              f"macs: {un_macs_extops} - activations: {un_acts_extops}")



def _get_flops(model, data_loader, iterations=1, with_extra_ops=False):
    """
    NOTE: mmengine FlopAnalyzer (similar to fvcore) actually counts MACs, despite the name!
    """
    from mmengine.analysis.complexity_analysis import ActivationAnalyzer, FlopAnalyzer
    from ._flops_config import EXTRA_SUPPORTED_FLOP_OPS, EXTRA_SUPPORTED_ACT_OPS
    if iterations > 1:
        # TODO: average, makes only sense for different input shapes...
        raise NotImplementedError()

    shapes = []
    macs = []
    activations = []
    uncalled_modules = []
    unsupported_ops = []

    model.eval()
    _forward = model.forward
    try:
        for idx, data_batch in enumerate(data_loader):

            if idx == iterations:
                break

            # Exclude preprocessing from counting and capture image shapes
            data = model.data_preprocessor(data_batch)
            shape_info = {}
            shape_info['ori_shape'] = data['data_samples'][0].ori_shape
            shape_info['pad_shape'] = data['data_samples'][0].pad_shape
            if hasattr(data['data_samples'][0], 'batch_input_shape'):
                shape_info['pad_shape'] = data['data_samples'][0].batch_input_shape
            shapes.append(shape_info)

            # Count MACs and Activations, partial so FlopAnalyzer can just call model(x) - jit requires tensor inputs
            model.forward = partial(_forward, data_samples=data['data_samples'])

            flop_handler = FlopAnalyzer(model, data['inputs'])
            activation_handler = ActivationAnalyzer(model, data['inputs'])

            # add extra counters if provided
            if with_extra_ops:
                flop_handler.set_op_handle(**EXTRA_SUPPORTED_FLOP_OPS)
                activation_handler.set_op_handle(**EXTRA_SUPPORTED_ACT_OPS)

            # silence handler, we capture these below
            for h in [flop_handler, activation_handler]:
                h.uncalled_modules_warnings(False)
                h.unsupported_ops_warnings(False)

            # get macs
            _f = flop_handler.by_module()
            macs.append(dict([(m, _f[m]) for m in _get_relevant_modules(model)]))
            if 'model' in macs[-1]: assert macs[-1][''] == macs[-1]['model']  # check for nested DETA wrapper
            macs[-1]['model'] = macs[-1].pop('')

            # get activations
            _a = activation_handler.by_module()
            activations.append(dict([(m, _a[m]) for m in _get_relevant_modules(model)]))
            if 'model' in activations[-1]: assert activations[-1][''] == activations[-1]['model']  # check for nested DETA wrapper
            activations[-1]['model'] = activations[-1].pop('')

            # keep track of uncalled modules and ops
            uncalled_modules.append({
                'macs': list(flop_handler.uncalled_modules()),
                'activations': list(activation_handler.uncalled_modules())
            })
            unsupported_ops.append({
                'macs': flop_handler.unsupported_ops(),
                'activations': activation_handler.unsupported_ops()
            })

            #  Special FLOP counter for VRWKV
            if 'VRWKV' in _backbone_name(model):
                from ._flops_helper import get_addi_flops_vrwkv
                addi_flops = get_addi_flops_vrwkv(model, input_shape=data['inputs'].shape[1:])
                macs[-1]['backbone'] += addi_flops
                macs[-1]['model'] += addi_flops
    finally:
        model.forward = _forward

    # TODO: implement average
    #       makes only sense if shape inputs vary...
    return {
        'shapes': shapes[0],
        'macs': macs[0],
        'activations': activations[0],
        #'uncalled_modules': uncalled_modules[0],  # https://github.com/open-mmlab/mmengine/blob/main/mmengine/analysis/jit_analysis.py#L342
        'unsupported_ops': unsupported_ops[0]  # way more important than uncalled_modules!
    }


def get_part_names(cfg):

    part_names = {}
    for part in ['backbone', 'neck', 'framework']:
        if f"model_{part}_name" in cfg:
            part_names[part] = cfg[f"model_{part}_name"]
    return part_names
