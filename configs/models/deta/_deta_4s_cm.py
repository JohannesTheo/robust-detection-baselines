# Source: https://github.com/jozhang97/DETA/blob/master/configs/deta.sh
# Changes from upstream: 4-scale variant (num_feature_levels=4; upstream default: 5).

from mmengine.config import read_base

with read_base():
    from ._deta_cm import *

# used for wandb logging and run_name
model_framework_name = 'deta_4s'

# update model
model.update(num_feature_levels = 4)
