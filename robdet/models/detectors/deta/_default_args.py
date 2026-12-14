# Source: https://github.com/jozhang97/DETA/blob/f47e50efeb194357fb93a119f196a2e485fffdb5/main.py#L29-L130
# Original License: Apache-2.0 (https://github.com/jozhang97/DETA/blob/master/LICENSE)
# Modified for robdet (ported by Johannes Theodoridis): Extracted DETA CLI default arguments into an MMEngine ConfigDict helper.
import numpy as np
from mmengine.config import ConfigDict


def get_default_args():
    """
    This function replicates:

    https://github.com/jozhang97/DETA/blob/f47e50efeb194357fb93a119f196a2e485fffdb5/main.py#L29-L130

    but returns a ConfigDict instead.
    """
    args = ConfigDict()

    #parser.add_argument('--lr', default=2e-4, type=float)
    #parser.add_argument('--lr_backbone_names', default=["backbone.0"], type=str, nargs='+')
    #parser.add_argument('--lr_backbone', default=2e-5, type=float)
    #parser.add_argument('--lr_linear_proj_names', default=['reference_points', 'sampling_offsets'], type=str, nargs='+')
    #parser.add_argument('--lr_linear_proj_mult', default=0.1, type=float)
    #parser.add_argument('--batch_size', default=2, type=int)
    #parser.add_argument('--weight_decay', default=1e-4, type=float)
    #parser.add_argument('--epochs', default=50, type=int)
    #parser.add_argument('--lr_drop', default=40, type=int)
    #parser.add_argument('--lr_drop_epochs', default=None, type=int, nargs='+')
    #parser.add_argument('--clip_max_norm', default=0.1, type=float,
    #                    help='gradient clipping max norm')


    #parser.add_argument('--sgd', action='store_true')

    # Variants of Deformable DETR
    # parser.add_argument('--with_box_refine', default=False, action='store_true')
    # parser.add_argument('--two_stage', default=False, action='store_true')
    args.with_box_refine = False
    args.two_stage = False

    # Model parameters
    # parser.add_argument('--frozen_weights', type=str, default=None,
    #                     help="Path to the pretrained model. If set, only the mask head will be trained")
    args.frozen_weights = None

    # * Backbone
    # parser.add_argument('--backbone', default='resnet50', type=str,
    #                     help="Name of the convolutional backbone to use")
    # parser.add_argument('--dilation', action='store_true',
    #                     help="If true, we replace stride with dilation in the last convolutional block (DC5)")
    # parser.add_argument('--position_embedding', default='sine', type=str, choices=('sine', 'learned'),
    #                     help="Type of positional embedding to use on top of the image features")
    # parser.add_argument('--position_embedding_scale', default=2 * np.pi, type=float,
    #                     help="position / size * scale")
    # parser.add_argument('--num_feature_levels', default=4, type=int, help='number of feature levels')
    args.backbone = 'resnet50'
    args.dilation = False
    args.position_embedding = 'sine'
    args.position_embedding_scale = 2 * np.pi
    args.num_feature_levels = 4

    # * Transformer
    # parser.add_argument('--enc_layers', default=6, type=int,
    #                     help="Number of encoding layers in the transformer")
    # parser.add_argument('--dec_layers', default=6, type=int,
    #                     help="Number of decoding layers in the transformer")
    # parser.add_argument('--dim_feedforward', default=1024, type=int,
    #                     help="Intermediate size of the feedforward layers in the transformer blocks")
    # parser.add_argument('--hidden_dim', default=256, type=int,
    #                     help="Size of the embeddings (dimension of the transformer)")
    # parser.add_argument('--dropout', default=0.1, type=float,
    #                     help="Dropout applied in the transformer")
    # parser.add_argument('--nheads', default=8, type=int,
    #                     help="Number of attention heads inside the transformer's attentions")
    # parser.add_argument('--num_queries', default=300, type=int,
    #                     help="Number of query slots")
    # parser.add_argument('--dec_n_points', default=4, type=int)
    # parser.add_argument('--enc_n_points', default=4, type=int)
    args.enc_layers = 6
    args.dec_layers = 6
    args.dim_feedforward = 1024
    args.hidden_dim = 256
    args.dropout = 0.1
    args.nheads = 8
    args.num_queries = 300
    args.dec_n_points = 4
    args.enc_n_points = 4

    # * Segmentation
    # parser.add_argument('--masks', action='store_true',
    #                     help="Train segmentation head if the flag is provided")
    args.masks = False

    # Loss
    # parser.add_argument('--no_aux_loss', dest='aux_loss', action='store_false',
    #                     help="Disables auxiliary decoding losses (loss at each layer)")
    args.aux_loss = True


    # * Matcher
    # parser.add_argument('--assign_first_stage', action='store_true')
    # parser.add_argument('--assign_second_stage', action='store_true')
    # parser.add_argument('--set_cost_class', default=2, type=float,
    #                     help="Class coefficient in the matching cost")
    # parser.add_argument('--set_cost_bbox', default=5, type=float,
    #                     help="L1 box coefficient in the matching cost")
    # parser.add_argument('--set_cost_giou', default=2, type=float,
    #                     help="giou box coefficient in the matching cost")
    args.assign_first_stage = False
    args.assign_second_stage = False
    args.set_cost_class = 2.0
    args.set_cost_bbox = 5.0
    args.set_cost_giou = 2.0

    # * Loss coefficients
    # parser.add_argument('--mask_loss_coef', default=1, type=float)
    # parser.add_argument('--dice_loss_coef', default=1, type=float)
    # parser.add_argument('--cls_loss_coef', default=2, type=float)
    # parser.add_argument('--bbox_loss_coef', default=5, type=float)
    # parser.add_argument('--giou_loss_coef', default=2, type=float)
    # parser.add_argument('--focal_alpha', default=0.25, type=float)
    args.mask_loss_coef = 1.0
    args.dice_loss_coef = 1.0
    args.cls_loss_coef = 2.0
    args.bbox_loss_coef = 5.0
    args.giou_loss_coef = 2.0
    args.focal_alpha = 0.25

    # dataset parameters
    #parser.add_argument('--dataset_file', default='coco')
    #parser.add_argument('--coco_path', default='./data/coco', type=str)
    #parser.add_argument('--coco_panoptic_path', type=str)
    #parser.add_argument('--remove_difficult', action='store_true')
    #parser.add_argument('--bigger', action='store_true')

    #parser.add_argument('--output_dir', default='',
    #                    help='path where to save, empty for no saving')
    #parser.add_argument('--device', default='cuda',
    #                    help='device to use for training / testing')
    #parser.add_argument('--seed', default=42, type=int)
    #parser.add_argument('--resume', default='', help='resume from checkpoint')
    #parser.add_argument('--finetune', default='', help='finetune from checkpoint')
    #parser.add_argument('--start_epoch', default=0, type=int, metavar='N',
    #                    help='start epoch')
    #parser.add_argument('--eval', action='store_true')
    #parser.add_argument('--num_workers', default=2, type=int)
    #parser.add_argument('--cache_mode', default=False, action='store_true', help='whether to cache images on memory')

    return args
