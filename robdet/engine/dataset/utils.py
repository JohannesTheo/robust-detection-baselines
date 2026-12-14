import random
import warnings

import numpy as np
import torch
import torch.utils
from torch.utils.data._utils.worker import _generate_state

from mmengine.registry import FUNCTIONS
from mmengine.dist import get_rank


FUNCTIONS.register_module()
def worker_init_fn_RDB(worker_id: int,
                      data_seed: int,
                      diff_rank_seed: bool = True,
                      disable_subprocess_warning: bool = False) -> None:
    """This function will be called on each worker subprocess after seeding and
    before data loading.

    NOTE: This function replicates what torch Dataloader will do during seeding when a generator object is given to it.
          We only need this so we don't have to rewrite the mmengine Runner build_dataloader function. See comments below.

    Args:
        worker_id (int): Worker id in [0, num_workers - 1].
        data_seed (int): Will be used to produce the base_seed.
        diff_rank_seed (bool): Update data_seed with data_seed + get_rank() (default: True).
    """
    assert data_seed is not None and isinstance(data_seed, int), (
        f"An explicit 'data_seed' (int) has to be provided "
        f"to worker_init_fn_RDB but got: {data_seed} ({type(data_seed)})")

    # This part is could be done in the Runner (which we don't want to rewrite).
    if diff_rank_seed:
        rank_seed = data_seed + get_rank()
    else:
        rank_seed = data_seed

    # torch Dataloader takes a generator object to control seeding
    # https://github.com/pytorch/pytorch/blob/7647c398ff87daf70260854cf0a7f7993b3abc76/torch/utils/data/dataloader.py#L175
    g = torch.Generator()
    g.manual_seed(rank_seed)

    # The following then happens inside the Dataloader during seeding.
    # https://github.com/pytorch/pytorch/blob/7647c398ff87daf70260854cf0a7f7993b3abc76/torch/utils/data/dataloader.py#L666
    # https://github.com/pytorch/pytorch/blob/7647c398ff87daf70260854cf0a7f7993b3abc76/torch/utils/data/dataloader.py#L1112
    base_seed = torch.empty((), dtype=torch.int64).random_(generator=g).item()

    # https://github.com/pytorch/pytorch/blob/7647c398ff87daf70260854cf0a7f7993b3abc76/torch/utils/data/_utils/worker.py#L230
    np_seed = _generate_state(base_seed=base_seed, worker_id=worker_id)
    random.seed(base_seed + worker_id)
    torch.manual_seed(base_seed + worker_id)
    np.random.seed(np_seed)

    #print(f"WORKER ({get_rank()}.{worker_id}): {torch.utils.data.get_worker_info()} - {base_seed+worker_id} {np_seed}")
    #print(f"WORKER ({get_rank()}.{worker_id}): {[random.randint(0, 10) for i in range(5)]}, {np.random.randint(10, size=5)}, {torch.randint(0, 10, (5,))}")

    # from mmengine worker_init_fn, kept to be compatible
    if disable_subprocess_warning and worker_id != 0:
        warnings.simplefilter('ignore')
