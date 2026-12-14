import os
import os.path as osp
import logging
from contextlib import contextmanager
from pathlib import Path

import torch
from mmengine.runner.checkpoint import CheckpointLoader  # this will trigger the registration of default methods
from mmengine.dist import get_dist_info
from mmengine.logging import print_log
from mmengine.runner.checkpoint import get_torchvision_models
#from mmengine.utils.dl_utils import load_url  # will import the below in case torch > 1.7.0 so we do it directly
from torch.utils.model_zoo import load_url

# NOTE: The functions below will overwrite the default checkpoint loading of mmengine to make it more safe.
#
#       In case of a local file, the checkpoint will also contain a serialized 'message_hub' and potentially
#       'optimizer' and 'param_schedulers' (see mmengine.runner.runner.py Runner.save_checkpoint). In this
#       case the 'message_hub' will contain some entries that can't be loaded with weights_only=True. We
#       used the _find_not_allowed_globals function below to find any of such entries in a trusted checkpoint.
#       These are:
#
#       - numpy.float64 (message_hub.runtime_info.eta)
#       - numpy.ndarray (_log_history (float64) and _count_history (int64) in HistoryBuffer)
#       - mmengine.logging.history_buffer.HistoryBuffer (various message_hub.log_scalars.train*)
#
#       Solution 1: Add HistoryBuffer to safe_globals and rewrite message_hub serialization (either directly or with
#                   Hooks before_save_checkpoint/after_load_checkpoint) so that numpy values are converted to torch
#                   Tensors and back.
#
#       Solution 2: Add HistoryBuffer and the functions required for numpy to safe_globals.
#
#       Solution 3: Deactivate weights_only=True when calling runner.resume()
#
# Solution 1 would be numpy version independent but requires to hard code conversions or a recursive scan.
# We therefore go with Solution 2 for now.
# see: https://pytorch.org/docs/stable/notes/serialization.html#torch.serialization.add_safe_globals
#
# NOTE: numpy requirements have been found iteratively with:
# TODO: numpy stuff might 'fixed' in future versions of torch see:
#       https://github.com/pytorch/pytorch/blob/main/torch/_weights_only_unpickler.py#L153
#
#      import torch
#      import numpy as np
#      checkpoint = { 'test': np.float64(0) }
#      checkpoint = { 'test': np.zeros((1,), dtype=np.int64) }
#      checkpoint = { 'test': np.zeros((1,), dtype=np.float64) }
#      torch.save(checkpoint, './test.pth')
#
#      checkpoint = torch.load('./test.pth', weights_only=True)
#      # error message shows what is missing
#      # import and add_safe_globals, re-run torch.load
#
# for HistoryBuffer: [HistoryBuffer]
# for numpy.float64: [scalar, dtype, Float64DType, encode]
# for numpy.ndarray (int64, float64): [_reconstruct, ndarray, encode, dtype, Int64DType, Float64DType]
# NOTE: Do NOT add builtins.getattr to global safe_globals — whitelisting getattr
#       breaks weights_only=True isolation globally. Local training checkpoints
#       containing HistoryBuffer/numpy arrays are handled strictly during
#       Runner_RDB.resume() via _trusted_local_resume_checkpoint().
from mmengine.logging.history_buffer import HistoryBuffer
from numpy.core.multiarray import scalar, _reconstruct
from numpy import ndarray, dtype
from numpy.dtypes import Int64DType, Float64DType
from _codecs import encode
# The following is required by SMT model checkpoints which are not cleaned for publication...
from yacs.config import CfgNode
from builtins import set
# The following is required by BiFormer model checkpoints which are not cleaned for publication...
from argparse import Namespace
from pathlib import PosixPath
# Set the safe globals
torch.serialization.add_safe_globals(
    [HistoryBuffer, scalar, dtype, encode, _reconstruct, ndarray, Int64DType, Float64DType,
     CfgNode, set,
     Namespace, PosixPath]
    )

_TRUSTED_LOCAL_RESUME_PATH = None


@contextmanager
def _trusted_local_resume_checkpoint(filename):
    """Temporarily allow loading a trusted local MMEngine resume checkpoint.

    On PyTorch 2.4, unpickling MMEngine's serialized ``message_hub``
    (``HistoryBuffer`` containing ``numpy.ndarray``) under ``weights_only=True``
    requires ``builtins.getattr``, which must not be added to global safe globals.
    This context manager scopes ``weights_only=False`` strictly to the exact
    local file path being resumed by ``Runner_RDB.resume()``.
    """
    global _TRUSTED_LOCAL_RESUME_PATH
    prev = _TRUSTED_LOCAL_RESUME_PATH
    path_str = str(filename)
    if '://' not in path_str:
        _TRUSTED_LOCAL_RESUME_PATH = osp.realpath(osp.expanduser(path_str))
    try:
        yield
    finally:
        _TRUSTED_LOCAL_RESUME_PATH = prev


def _normalize_safetensors_device(map_location):
    """Convert a torch-style map_location into a safetensors device string."""
    if map_location is None or callable(map_location):
        return 'cpu'
    if isinstance(map_location, torch.device):
        return str(map_location)
    if isinstance(map_location, (str, int)):
        return map_location
    return 'cpu'


def _load_safetensors_checkpoint(filename, map_location=None):
    """Load a .safetensors checkpoint into MMEngine's {'state_dict': ...} format."""
    try:
        from safetensors import safe_open
        from safetensors.torch import load_file
    except ImportError as exc:
        raise ImportError(
            "safetensors is required to load .safetensors checkpoints. "
            "Install it with: uv pip install safetensors"
        ) from exc

    filename = osp.expanduser(str(filename))
    if not osp.isfile(filename):
        raise FileNotFoundError(f'{filename} can not be found.')

    device = _normalize_safetensors_device(map_location)
    state_dict = load_file(filename, device=device)

    meta = None
    with safe_open(filename, framework='pt', device='cpu') as f:
        raw_meta = f.metadata()
        if raw_meta:
            meta = dict(raw_meta)

    checkpoint = dict(state_dict=state_dict)
    if meta is not None:
        checkpoint['meta'] = meta
    return checkpoint


@CheckpointLoader.register_scheme(prefixes='', force=True)
def load_from_safer_local(filename, map_location):
    """load checkpoint by local file path.
       NOTE: similar to default method but uses weights_only=True (and supports .safetensors)

    Args:
        filename (str): local checkpoint file path
        map_location (str, optional): Same as :func:`torch.load`.

    Returns:
        dict or OrderedDict: The loaded checkpoint.
    """
    filename = osp.expanduser(str(filename))
    if not osp.isfile(filename):
        raise FileNotFoundError(f'{filename} can not be found.')

    if filename.endswith('.safetensors'):
        return _load_safetensors_checkpoint(filename, map_location=map_location)

    resolved_filename = osp.realpath(filename)
    if _TRUSTED_LOCAL_RESUME_PATH is not None and resolved_filename == _TRUSTED_LOCAL_RESUME_PATH:
        checkpoint = torch.load(filename, map_location=map_location, weights_only=False)
    else:
        try:
            checkpoint = torch.load(filename, map_location=map_location, weights_only=True)
        except Exception as exc:
            if 'builtins.getattr' in str(exc):
                raise RuntimeError(
                    f"Failed to load '{filename}' under weights_only=True because it requires "
                    f"'builtins.getattr' (typical of full MMEngine training checkpoints containing "
                    f"message_hub/HistoryBuffer). For inference/evaluation, export the checkpoint's "
                    f"'state_dict' to a .safetensors file; for resuming a local training run, use `--resume`."
                ) from exc
            raise

    # convert legacy format { 'model': ...} to { 'state_dict': ...}
    if 'model' in checkpoint.keys():
        print_log("Converting legacy checkpoint format to new format ('model' -> 'state_dict')", logger='current', level=logging.INFO)
        checkpoint = dict(state_dict=checkpoint['model'])

    # convert d2 format { 'model_state': ...} to { 'state_dict': ...}
    if 'model_state' in checkpoint.keys():
        print_log("Converting d2 checkpoint format to new format ('model_state' -> 'state_dict')", logger='current', level=logging.INFO)
        checkpoint = dict(state_dict=checkpoint['model_state'])

    return checkpoint


@CheckpointLoader.register_scheme(prefixes=('http://', 'https://'), force=True)
def load_from_safer_http(filename,
                         map_location=None,
                         model_dir=None,
                         progress=os.isatty(0)):
    """load checkpoint through HTTP or HTTPS scheme path. In distributed
    setting, this function only download checkpoint at local rank 0.
    NOTE: similar to default method but uses check_hash=True and weights_only=True

    Args:
        filename (str): checkpoint file path with modelzoo or
            torchvision prefix
        map_location (str, optional): Same as :func:`torch.load`.
        model_dir (string, optional): directory in which to save the object,
            Defaults to None

    Returns:
        dict or OrderedDict: The loaded checkpoint.
    """
    # allow re-naming of a downloaded file:
    # if url contains, :: and download_url::new_name was set, use new_name as file_name, else use
    # default from url, named filename here...
    file_name = None  # default, file will be named based on url (filename)
    if '::' in filename and filename.split('::')[-1] != '':
        filename, file_name = filename.split('::')

    # Support direct HTTP(S) .safetensors URLs (without going through torch.load)
    url_path = filename.split('?', 1)[0]
    if url_path.endswith('.safetensors') or (file_name is not None and file_name.endswith('.safetensors')):
        if model_dir is None:
            hub_dir = torch.hub.get_dir()
            model_dir = osp.join(hub_dir, 'checkpoints')
        os.makedirs(model_dir, exist_ok=True)
        cached_name = file_name or osp.basename(url_path)
        cached_file = osp.join(model_dir, cached_name)
        rank, world_size = get_dist_info()
        if rank == 0 and not osp.exists(cached_file):
            print_log(f'Downloading safetensors checkpoint: "{filename}" to {cached_file}',
                      logger='current', level=logging.INFO)
            torch.hub.download_url_to_file(filename, cached_file, progress=progress)
        if world_size > 1:
            torch.distributed.barrier()
        return _load_safetensors_checkpoint(cached_file, map_location=map_location)

    rank, world_size = get_dist_info()
    if rank == 0:
        checkpoint = load_url(
            filename,
            model_dir=model_dir,
            map_location=map_location,
            progress=progress,
            check_hash=True,
            file_name=file_name,
            weights_only=True)
    if world_size > 1:
        torch.distributed.barrier()
        if rank > 0:
            checkpoint = load_url(
                filename,
                model_dir=model_dir,
                map_location=map_location,
                progress=progress,
                check_hash=True,
                file_name=file_name,
                weights_only=True)

    # convert legacy format { 'model': ...} to { 'state_dict': ...}
    if 'model' in checkpoint.keys():
        print_log("Converting legacy checkpoint format to new format ('model' -> 'state_dict')", logger='current', level=logging.INFO)
        checkpoint = dict(state_dict=checkpoint['model'])

    # convert d2 format { 'model_state': ...} to { 'state_dict': ...}
    if 'model_state' in checkpoint.keys():
        print_log("Converting d2 checkpoint format to new format ('model_state' -> 'state_dict')", logger='current', level=logging.INFO)
        checkpoint = dict(state_dict=checkpoint['model_state'])

    return checkpoint


@CheckpointLoader.register_scheme(prefixes='gdrive://', force=True)
def load_from_safer_google_drive(filename,
                                 map_location=None,
                                 model_dir=None,
                                 only_download=False):
    """
    We use gdown to first download the file from Google Drive, then load the checkpoint with load_from_safer_local.

    The filename has to be in the format gdrive://<gdrive_id>/<checkpoint_name>/<new_name>

    The gdrive_id has to be manually extracted from the shareable link, e.g.:
        https://drive.google.com/file/d/10IN5ULcjz0Ld_lDokkTGOSmRFXLzUkEs/view?usp=sharing
        -> gdrive_id = 10IN5ULcjz0Ld_lDokkTGOSmRFXLzUkEs

    The checkpoint_name has to be the name of the file in the gdrive folder.
    The checkpoint will be renamed to new_name if its not ''.
    """
    gdrive_id, checkpoint_name, new_name = filename.replace('gdrive://', '').split('/')

    if model_dir is None:
        model_dir = os.environ.get('TORCH_HOME', None)
    assert model_dir is not None, "model_dir is not defined and no TORCH_HOME environment variable found."
    model_dir = Path(model_dir).expanduser().resolve() / 'hub' / 'checkpoints'
    if new_name != '':
        checkpoint_file = model_dir / new_name
    else:
        checkpoint_file = model_dir / checkpoint_name

    rank, world_size = get_dist_info()
    if rank == 0 and not checkpoint_file.exists():
        try:
            import gdown
        except ImportError:
            raise ImportError("gdown is not installed. Please install it with 'pip install gdown'.")
        model_dir.mkdir(parents=True, exist_ok=True)
        try:
            gdown.download(id=gdrive_id, output=f"{str(model_dir)}/")  # gdown requires a trailing slash
        except Exception as e:
            raise RuntimeError(f"Download failed with error: {e}")

        if new_name != '':
            print_log(f"Renaming checkpoint from '{checkpoint_name}' to '{new_name}'", logger='current', level=logging.INFO)
            download_file = model_dir / checkpoint_name
            download_file.rename(checkpoint_file)
    if world_size > 1:
        torch.distributed.barrier()

    assert checkpoint_file.exists(), f"Checkpoint file {checkpoint_file} not found."
    assert checkpoint_file.is_file(), f"Checkpoint file {checkpoint_file} is not a file."

    if only_download:
        return str(checkpoint_file)

    return load_from_safer_local(checkpoint_file, map_location)


@CheckpointLoader.register_scheme(prefixes='manual://', force=True)
def load_from_safer_manual_download(filename,
                                    map_location=None,
                                    model_dir=None):
    """
    Some projects require manual download of the checkpoint file, we use this loader to print a message
    to the user so that no one has to search a README file for the specific info...

    format: manual://<download_url>::<checkpoint_info> where <checkpoint_info> can be
    something like: /path/to/checkpoint.pth so the user knows which file to download.
    """
    download_url, checkpoint_info = filename.replace('manual://', '').split('::')
    checkpoint_name = checkpoint_info.split('/')[-1]

    if model_dir is None:
        hub_dir = torch.hub.get_dir()
        model_dir = os.path.join(hub_dir, 'checkpoints')

    checkpoint_file = Path(model_dir).expanduser().resolve() / checkpoint_name
    assert checkpoint_file.exists() and checkpoint_file.is_file(), (
        f"\nPlease download the checkpoint file manually from:" \
        f"\n{download_url} ({checkpoint_info})" \
        f"\nand save it to: {model_dir}!"
    )

    return load_from_safer_local(checkpoint_file, map_location)


@CheckpointLoader.register_scheme(prefixes=('modelzoo://', 'torchvision://'), force=True)
def load_from_torchvision(filename, map_location=None):
    """load checkpoint through the file path prefixed with modelzoo or
    torchvision.

    NOTE: similar to default method but uses load_from_safer_http (check_hash=True and weights_only=True)

    Args:
        filename (str): checkpoint file path with modelzoo or
            torchvision prefix
        map_location (str, optional): Same as :func:`torch.load`.

    Returns:
        dict or OrderedDict: The loaded checkpoint.
    """
    model_urls = get_torchvision_models()
    if filename.startswith('modelzoo://'):
        print_log(
            'The URL scheme of "modelzoo://" is deprecated, please '
            'use "torchvision://" instead',
            logger='current',
            level=logging.WARNING)
        model_name = filename[11:]
    else:
        model_name = filename[14:]
    return load_from_safer_http(model_urls[model_name], map_location=map_location)


def _find_not_allowed_globals(checkpoint):
    """
    Find not allowed globals in a trusted checkpoint.

    NOTE: the checkpoint file has to be trusted, e.g. a file you produced yourself! 
          DO NOT load random stuff from internet!
    Usage:
        checkpoint = torch.load(filename, map_location='cpu', weights_only=False)
        _find_not_allowed_globals(checkpoint)
    """
    import numpy as np
    from torch._weights_only_unpickler import _get_allowed_globals
    def is_builtin(obj):
        return type(obj).__module__ == "builtins"

    def in_allowed_globals(obj):
        ag = _get_allowed_globals()
        return (f"{type(obj).__module__}.{type(obj).__name__}" in ag)

    def add_not_allowed_global(k, obj):
        not_allowed_module = f"{type(obj).__module__}.{type(obj).__name__}"
        print(f"'{k}':", not_allowed_module, f"{obj.dtype}" if (isinstance(obj, np.number) or isinstance(obj, np.ndarray)) else '')
        not_allowed_globals.append(not_allowed_module)

    def search_list(k, l):
        if isinstance(l, torch.Tensor):
            return  # don't traverse (large) Tensors
        for l_ in l:
            if isinstance(l_, dict):
                search_for_not_allowed_globals(l_, prev_k=k)

            if isinstance(l_, list) or isinstance(l_, tuple):
                search_list(k, l_)

            if not is_builtin(l_) and not in_allowed_globals(l_):
                add_not_allowed_global(k, l_)

    def search_for_not_allowed_globals(d, prev_k=''):
        for k,v in d.items():
            k = f"{prev_k}.{k}" if prev_k else k
            if isinstance(v, dict):
                search_for_not_allowed_globals(v, prev_k=k)

            if isinstance(v, list) or isinstance(v, tuple):
                search_list(k, v)

            if not is_builtin(v) and not in_allowed_globals(v):
                if hasattr(v, '__dict__'):
                    # instance variables that might be not_allowed as well, e.g. numpy arrays inside a custom object
                    search_for_not_allowed_globals(v.__dict__, prev_k=k)

                add_not_allowed_global(k, v)

    print(f"\nSearching for not allowed globals:\n")
    not_allowed_globals = []
    search_for_not_allowed_globals(checkpoint)
    print(f"\nFound not allowed globals:", set(not_allowed_globals))
