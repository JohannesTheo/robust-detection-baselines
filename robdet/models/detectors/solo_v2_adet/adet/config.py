# Source: https://github.com/aim-uofa/AdelaiDet/blob/master/adet/config/config.py
# Original License: Academic 2-Clause BSD / Non-Commercial (see licenses/ADELAIDET_LICENSE)
from detectron2.config import CfgNode

def get_cfg() -> CfgNode:
    """
    Get a copy of the default config.

    Returns:
        a detectron2 CfgNode instance.
    """
    from .defaults import _C

    return _C.clone()
