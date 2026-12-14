# Source: https://github.com/open-mmlab/mmdetection/blob/main/projects/ViTDet/vitdet/layer_decay_optimizer_constructor.py
# Original License: Apache-2.0 (https://github.com/open-mmlab/mmdetection/blob/main/LICENSE)
# Modified for robdet (ported by Johannes Theodoridis): Adapted ViTDet layer-decay optimizer constructor for HieraDet.
# Copyright (c) OpenMMLab. All rights reserved.
import json
from typing import List

import torch.nn as nn
from mmengine.dist import get_dist_info
from mmengine.logging import MMLogger
from mmengine.optim import DefaultOptimWrapperConstructor

from mmdet.registry import OPTIM_WRAPPER_CONSTRUCTORS

# Adaptation of https://github.com/facebookresearch/sam2/blob/main/sam2/modeling/backbones/hieradet.py#L301
def get_layer_id_for_hieradet(layer_name, num_layers):

        #num_layers = self.get_num_layers()  # passed from LearningRateDecayOptimizerConstructor_HieraDet

        if layer_name.find("rel_pos") != -1:
            return num_layers + 1
        elif layer_name.find("pos_embed") != -1:
            return 0
        elif layer_name.find("patch_embed") != -1:
            return 0
        elif layer_name.find("blocks") != -1:
            return int(layer_name.split("blocks")[1].split(".")[1]) + 1
        else:
            return num_layers + 1


@OPTIM_WRAPPER_CONSTRUCTORS.register_module()
class LearningRateDecayOptimizerConstructor_HieraDet(DefaultOptimWrapperConstructor):
    # Different learning rates are set for different layers of backbone.
    # Note: Currently, this optimizer constructor is built for HieraDet.

    def add_params(self, params: List[dict], module: nn.Module,
                   **kwargs) -> None:
        """Add all parameters of module to the params list.

        The parameters of the given module will be added to the list of param
        groups, with specific rules defined by paramwise_cfg.

        Args:
            params (list[dict]): A list of param groups, it will be modified
                in place.
            module (nn.Module): The module to be added.
        """
        logger = MMLogger.get_current_instance()

        parameter_groups = {}
        logger.info(f'self.paramwise_cfg is {self.paramwise_cfg}')
        #num_layers = self.paramwise_cfg.get('num_layers') + 2
        num_layers = len(module.backbone.timm_model.model.blocks)
        decay_rate = self.paramwise_cfg.get('decay_rate')
        decay_type = self.paramwise_cfg.get('decay_type', 'layer_wise')
        no_wd_list = self.paramwise_cfg.get('no_wd_list', [])
        logger.info('Build LearningRateDecayOptimizerConstructor  '
                    f'{decay_type} {decay_rate} - {num_layers}')
        weight_decay = self.base_wd
        for name, param in module.named_parameters():
            if not param.requires_grad:
                continue  # frozen weights
            # NOTE: len(param.shape) == 1 should catch any 'norm' already but we can double down by adding 'norm'
            #       explicitly in the cfg via no_wd_list (the latter relies on naming though)!
            if len(param.shape) == 1 or name.endswith('.bias') or any([n in name for n in no_wd_list]):
                group_name = 'no_decay'
                this_weight_decay = 0.
            else:
                group_name = 'decay'
                this_weight_decay = weight_decay
            if 'layer_wise' in decay_type:
                if 'HieraDet' in module.backbone.timm_model.model.__class__.__name__:
                    layer_id = get_layer_id_for_hieradet(name, num_layers)
                    logger.info(f'set param {name} as id {layer_id}')
                else:
                    raise NotImplementedError()
            elif decay_type == 'stage_wise':
                    raise NotImplementedError()
            group_name = f'layer_{layer_id}_{group_name}'

            if group_name not in parameter_groups:
                # if HieraDet backbone has 12 layers, layer_id will be 13 for every layer after the backbone
                # -> decay_rate**0 = 1
                scale = decay_rate**(num_layers + 1 - layer_id)

                parameter_groups[group_name] = {
                    'weight_decay': this_weight_decay,
                    'params': [],
                    'param_names': [],
                    'lr_scale': scale,
                    'group_name': group_name,
                    'lr': scale * self.base_lr,
                }

            parameter_groups[group_name]['params'].append(param)
            parameter_groups[group_name]['param_names'].append(name)
        rank, _ = get_dist_info()
        if rank == 0:
            to_display = {}
            for key in parameter_groups:
                to_display[key] = {
                    'param_names': parameter_groups[key]['param_names'],
                    'lr_scale': parameter_groups[key]['lr_scale'],
                    'lr': parameter_groups[key]['lr'],
                    'weight_decay': parameter_groups[key]['weight_decay'],
                }
            logger.info(f'Param groups = {json.dumps(to_display, indent=2)}')
        params.extend(parameter_groups.values())
