# Adapted from MMDetection (Apache-2.0): subclass PyramidVisionTransformer / V2 to support frozen_stages.

from mmdet.registry import MODELS
from mmdet.models import PyramidVisionTransformer as PvT
from mmdet.models import PyramidVisionTransformerV2 as PvT2


@MODELS.register_module(force=True)
class PyramidVisionTransformer(PvT):

    def __init__(self, *args, frozen_stages=-1, **kwargs):
        super().__init__(*args, **kwargs)
        self.frozen_stages = frozen_stages


    def train(self, mode=True):
        """Convert the model into training mode while keep layers freezed."""
        super(PyramidVisionTransformer, self).train(mode)
        self._freeze_stages()


    def _freeze_stages(self):
        if self.frozen_stages >= 0:
            raise NotImplementedError("Freezing the stages is not implemented yet.")
        # TODO: implement this if needed


@MODELS.register_module(force=True)
class PyramidVisionTransformerV2(PvT2):
    def __init__(self, *args, frozen_stages=-1, **kwargs):
        super().__init__(*args, **kwargs)
        self.frozen_stages = frozen_stages
        self._freeze_stages()


    def train(self, mode=True):
        """Convert the model into training mode while keep layers freezed."""
        super(PyramidVisionTransformerV2, self).train(mode)
        self._freeze_stages()


    def _freeze_stages(self):
        if self.frozen_stages >= 0:
            raise NotImplementedError("Freezing the stages is not implemented yet.")
        # TODO: implement this if needed
