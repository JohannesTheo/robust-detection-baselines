# _IGNORED_OPS: https://github.com/open-mmlab/mmengine/blob/main/mmengine/analysis/jit_analysis.py#L29

# We collect not ignored ops that have no counter here so that we can check and don't miss
# any op that we are not aware of. They are NOT ignored and will be listed as unsupported ops!
HAS_NO_FLOP_OPS = [
    "prim::PythonOp.NMSop", "prim::PythonOp.RoIAlignFunction", "torchvision::roi_align",
    "aten::add", "aten::rsqrt", "aten::mul", "aten::sub", "aten::max_pool2d", "aten::add_",
    "aten::repeat", "aten::sigmoid", "aten::sort", "aten::exp", "aten::sqrt", "aten::div", 
    "aten::log2",  "aten::sum", "aten::mean", "aten::pow", "aten::upsample_bicubic2d", "aten::div_",
    "aten::prod", "aten::cumsum", "aten::linspace", "aten::meshgrid", "aten::gelu", "aten::topk",
    "aten::softmax", "aten::rsub", "aten::pad", "aten::im2col", "aten::col2im", "aten::mul_",
    "aten::adaptive_avg_pool1d", "aten::meshgrid", "aten::unique_dim", "aten::sign", "aten::dropout_",
    "aten::abs", "aten::avg_pool2d", "aten::log", "aten::linalg_vector_norm", "aten::clamp_min",
    "aten::expand_as", "aten::softplus", "aten::gelu", "aten::softmax", "aten::upsample_linear1d", 
    "aten::sub_", "aten::square", "aten::silu", "aten::tril", "aten::log_sigmoid", "aten::where",
    "aten::neg", "aten::maximum", "aten::flip", "aten::fft_rfft2", "aten::view_as_complex",
    "aten::fft_irfft2", "aten::_convolution_mode", 'aten::clone', 'aten::min', 'aten::sin', 'aten::cos',
    'aten::unflatten', 'aten::numel', 'aten::new_ones', 'aten::randn', 'aten::repeat_interleave',
    'aten::randn_like','aten::_shape_as_tensor', 'aten::ones_like', 'aten::lt', 'aten::_unique2',
    'aten::masked_fill_', 'aten::fill_', 'aten::all', 'aten::le', 'aten::any', 'aten::ne', 'aten::ceil',
    'aten::silu_', 'aten::tile', 'aten::hardswish', 'aten::var_mean','aten::affine_grid_generator', 'aten::tanh',
    'aten::prelu', 'aten::std', 'aten::argmax', 

    # NOTE: prim::PythonOp and 'prim::CallFunction' can't be ignored by setting their handle to None like aten::
    #       see: https://github.com/open-mmlab/mmengine/blob/main/mmengine/analysis/jit_analysis.py#L679
    #       We therefore just list them here as 'known'
    'prim::PythonOp.CrossScanTritonF',  # vssm - no counter impl.
    'prim::PythonOp.CrossMergeTritonF', # vssm - no counter impl.
    'prim::CallFunction',               # DETA - 
    ]

HAS_NO_ACT_OPS = [
    *HAS_NO_FLOP_OPS,
    'aten::mm', 'aten::batch_norm', 'aten::group_norm', 'aten::layer_norm', 'aten::instance_norm',
    'aten::upsample_nearest2d', 'aten::upsample_bilinear2d', 'aten::adaptive_avg_pool2d', 'aten::grid_sampler'
]

from ._flops_helper import (sdpa_flop_jit, dcn_flop_jit, dcn_v2_flop_jit, MambaInnerFnNoOutProj_jit,
                            baddbmm_flop_jit, selective_scan_flop_jit)
try:
    from ._flops_natten import _fvcore_na_qk_mac_count, _fvcore_na_av_mac_count
except ImportError:
    _fvcore_na_qk_mac_count = None
    _fvcore_na_av_mac_count = None

EXTRA_SUPPORTED_FLOP_OPS = {
    "aten::baddbmm": baddbmm_flop_jit,
    "aten::scaled_dot_product_attention": sdpa_flop_jit,                                  # many vit models
    "prim::PythonOp.DeformConv2dFunction":  dcn_flop_jit,                                 # DCN
    "prim::PythonOp.ModulatedDeformConv2dFunction": dcn_v2_flop_jit,                      # DCNv2
    "prim::PythonOp.MambaInnerFnNoOutProj": MambaInnerFnNoOutProj_jit,                    # Vim (Vision Mamba)
    "prim::PythonOp.SelectiveScanCuda": selective_scan_flop_jit,                          # vssm (Visual State Space Models)
    "prim::PythonOp.SelectiveScanOflex": selective_scan_flop_jit,                         # ms_vssm
}
if _fvcore_na_qk_mac_count is not None:
    EXTRA_SUPPORTED_FLOP_OPS.update({
        "prim::PythonOp.NeighborhoodAttention2DQKAutogradFunction": _fvcore_na_qk_mac_count,  # NAT, DiNAT, DAT++
        "prim::PythonOp.NeighborhoodAttention2DAVAutogradFunction": _fvcore_na_av_mac_count,  # NAT, DiNAT, DAT++
    })
HAS_PYTORCH_IMPLEMENTATION = [
    "aten::scaled_dot_product_attention",                                                 # Same FLOPs as sdpa_flop_jit but with better ACT count
    "prim::PythonOp.sw_qkrpb_cuda", "prim::PythonOp.sw_av_cuda",                          # TransNext
    "prim::PythonOp.DCNv3Function",                                                       # DCNv3 (InternImage)
    "prim::PythonOp.MultiScaleDeformableAttnFunction",                                    # Deformable DETRs, op from mmcv
    "prim::PythonOp.MSDeformAttnFunction",                                                # ViT-/VRWKV adapter, VitComer, DETA - same as in mmcv
]
HAS_SPECIAL_FLOP_COUNTER = [
    "prim::PythonOp.WKV" # VRWKV
]

# NOTE: These are probably incorrect and undercounting, but still better than ignoring them
from mmengine.analysis.jit_handles import generic_activation_jit
EXTRA_SUPPORTED_ACT_OPS = {
    "aten::baddbmm": generic_activation_jit(),
    "aten::scaled_dot_product_attention": generic_activation_jit(),
    "prim::PythonOp.NeighborhoodAttention2DQKAutogradFunction": generic_activation_jit(),
    "prim::PythonOp.NeighborhoodAttention2DAVAutogradFunction": generic_activation_jit(),
    "prim::PythonOp.DeformConv2dFunction":  generic_activation_jit(),
    "prim::PythonOp.ModulatedDeformConv2dFunction": generic_activation_jit(),
    "prim::PythonOp.MambaInnerFnNoOutProj": generic_activation_jit(),
    "prim::PythonOp.SelectiveScanCuda": generic_activation_jit(),
    "prim::PythonOp.SelectiveScanOflex": generic_activation_jit(),
    "prim::PythonOp.WKV": generic_activation_jit(),
}
HAS_SPECIAL_ACT_COUNTER = []

_NON_IGNORE_FLOP = set(EXTRA_SUPPORTED_FLOP_OPS.keys()) | set(HAS_PYTORCH_IMPLEMENTATION) | set(HAS_SPECIAL_FLOP_COUNTER)
assert len(set(HAS_NO_FLOP_OPS) & _NON_IGNORE_FLOP) == 0

_NON_IGNORE_ACT = set(EXTRA_SUPPORTED_ACT_OPS.keys()) | set(HAS_PYTORCH_IMPLEMENTATION) | set(HAS_SPECIAL_ACT_COUNTER)
assert len(set(HAS_NO_ACT_OPS) & _NON_IGNORE_ACT) == 0
