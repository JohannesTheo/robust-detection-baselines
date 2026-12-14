# Adapted from Detectron2 (Apache-2.0): MMDet 3.x BaseModule wrapper around Detectron2 MViT with norm_layer dict resolution and PretrainedInit.
from functools import partial
from mmengine.model import BaseModule
from detectron2.modeling.backbone import MViT as MViT_d2

from mmengine.model.weight_init import PretrainedInit
from mmengine.logging import print_log
from mmengine.runner.checkpoint import (_load_checkpoint, _load_checkpoint_with_prefix, _load_checkpoint_to_model)

class MViT(BaseModule):
    def __init__(self, *args, frozen_stages=-1, **kwargs):

        # We can't use partial in mm configs, so we resolve this here
        if kwargs.get('norm_layer', None) is not None:
            norm_class = kwargs['norm_layer'].pop('type')
            kwargs['norm_layer'] = partial(norm_class, **kwargs['norm_layer'])

        init_cfg = kwargs.pop('init_cfg', None)
        BaseModule.__init__(self, init_cfg=init_cfg)
        self.d2_model = MViT_d2(*args, **kwargs)
        self.frozen_stages = frozen_stages


    def forward(self, x):
        # translate d2 dict to tuple in order of out_features (e.g. scale2, scale3, scale4, scale5)
        outputs = self.d2_model.forward(x)
        outputs = tuple(outputs[f] for f in self.d2_model._out_features)
        return outputs


    def init_weights(self):
        if self.init_cfg is None:
                super().init_weights()
        else:
            #    from detectron2.checkpoint import DetectionCheckpointer
            #    checkpointer = DetectionCheckpointer(model=self.d2_model)
            #    checkpointer.load(self.init_cfg['checkpoint'], checkpointables=[])
            init_fn = self.init_cfg.get('type', None)
            if init_fn is PretrainedInit:
                # from here, we replicate what PretrainedInit does but,
                # we modify the state_dict before loading it to the model!
                checkpoint = self.init_cfg.pop('checkpoint', None)
                prefix = self.init_cfg.pop('prefix', None)
                map_location = self.init_cfg.pop('map_location', 'cpu')
                if prefix is None:
                    print_log(f'load model from: {checkpoint}', logger='current')
                    checkpoint = _load_checkpoint(checkpoint, map_location=map_location)
                else:
                    print_log(f'load {prefix} in model from: {checkpoint}', logger='current')
                    checkpoint = _load_checkpoint_with_prefix(prefix, checkpoint, map_location=map_location)
                _load_checkpoint_to_model(self.d2_model, checkpoint, strict=False, logger='current')
                self._is_init = True
            else:
                super().init_weights()


    def train(self, mode=True):
        """Convert the model into training mode while keep layers freezed."""
        super(MViT, self).train(mode)
        self.d2_model.train(mode)
        self._freeze_stages()


    def _freeze_stages(self):
        if self.frozen_stages >= 0:
            raise NotImplementedError("Freezing the stages is not implemented yet.")
            # TODO: implement this if needed
