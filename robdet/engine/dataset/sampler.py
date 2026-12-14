from mmengine.dataset.sampler import DefaultSampler
from mmengine.registry import DATA_SAMPLERS


@DATA_SAMPLERS.register_module()
class DefaultSampler_RDB(DefaultSampler):
    """
    A simple wrapper for mmengine.dataset.sampler DefaultSampler that allows us to set a configurable sampler seed
    instead of the seed = sync_random_seed() in DDP setups. See 'DefaultSampler' for full doc.
    """
    def __init__(self, *args, sampler_seed: int, **kwargs):
        assert sampler_seed is not None and isinstance(sampler_seed, int), (
            f"An explicit 'sampler_seed' (int) has to be provided "
            f"to DefaultSampler_RDB but got: {sampler_seed} ({type(sampler_seed)})")

        super().__init__(*args, **kwargs)
        self.seed = sampler_seed
