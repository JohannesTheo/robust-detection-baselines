import typing
from collections import Counter
from typing import Any, List, Union

from mmengine.analysis.jit_handles import get_shape, conv_flop_count


def _get_sampling_points(
    x_shape: List[int],
    o_or_m_shape: List[int],  # offset or mask tensor
    w_shape: List[int],
    out_shape: List[int],
    points_mult: int
) -> Union[int, Any]:
    assert points_mult in [2,1], f"points_mult should 2 for offset or 1 for mask, but got: {points_mult}"

    # shapes
    B, C_in, _, _ = x_shape
    _, C_out_om, H_out_om, W_out_om = o_or_m_shape
    _, _, K_h, K_w = w_shape
    _, C_out, H_out, W_out = out_shape

    # NOTE: we had these checks as asserts but dyhead has a weird off by 1 case,
    #       because of how it produced offsets/padding etc. so we just print!
    if not (H_out_om / H_out).is_integer(): print(f"Stride WARNING H: {H_out_om}/{H_out} = {H_out_om / H_out}")
    if not (W_out_om / W_out).is_integer(): print(f"Stride WARNING W: {W_out_om}/{W_out} = {W_out_om / W_out}")

    # number of sampling points:
    # Case 1: deform_groups = 1
    #         - B * C_in * K * K * H_out * W_out
    #
    # Case 2: deform_groups = n
    #         - B * (C_in / n) * n * K * K * H_out * W_out
    # 
    # NOTE: We don't know n here, so we derive if from offset C_out_om!
    #
    # In DCN, the offset convolution out_channels are configured as:
    #
    #   out_channels = deform_groups * kernel_size * kernel_size * 2 (2 because x,y offsets)
    # 
    # In DCNv2, masks are added for modulation and it becomes:
    #
    #   out_channels = deform_groups * kernel_size * kernel_size * 3 (3 because x,y offsets + mask)
    #
    # HOWEVER: The mask tensor is split in the forward into offsets so that:
    #
    #   C_out_om = deform_groups * kernel_size * kernel_size * 2 (offsets, same as DCNv1)
    #   C_out_om = deform_groups * kernel_size * kernel_size     (masks, new in DCNv2)
    #
    # Both have the same number of sampling points. We use points_mult to resolve this issue:
    #
    # - points_mult = 2 for offsets
    # - points_mult = 1 for masks
    #
    n = C_out_om / (K_h * K_w * points_mult)

    # the following should be guaranteed by ext_module.deform_conv_forward etc. already
    # but let's double down, same error message
    assert C_in >= n, "JIT: input channels must divide deformable group size"
    assert C_in % n == 0, "JIT: input channels must divide deformable group size"

    # general calculation of sampling points:
    sampling_points = B * (C_in / n) * n * K_h * K_w * H_out * W_out

    return sampling_points



def sampling_flop_count(
    x_shape: List[int],
    o_shape: List[int],
    w_shape: List[int],
    out_shape: List[int]
) -> Union[int, Any]:

    sampling_points_offset = _get_sampling_points(x_shape, o_shape, w_shape, out_shape, points_mult=2)

    # NOTE: We approximate bilinear interpolation as 4 MACs, similar to fvcore and mmengine!
    #       This is most likely not correct but consistent with their settings for:
    #
    #       - 'aten::upsample_bilinear2d': elementwise_flop_counter(0, 4)
    #       - 'aten::grid_sampler': elementwise_flop_counter(0, 4),  # assume bilinear
    #
    return sampling_points_offset * 4


def modulation_flop_count(
    x_shape: List[int],
    o_shape: List[int],
    m_shape: List[int],
    w_shape: List[int],
    out_shape: List[int]
) -> Union[int, Any]:

    sampling_points_offset = _get_sampling_points(x_shape, o_shape, w_shape, out_shape, points_mult=2)
    sampling_points_masks = _get_sampling_points(x_shape, m_shape, w_shape, out_shape, points_mult=1)
    assert sampling_points_offset == sampling_points_masks

    # NOTE: Modulation is an elementwise multiplication
    #       which we count as 1 'MAC' per sampling point
    return sampling_points_masks * 1


# MMCV - DCN - DeformConv2dFunction
def dcn_flop_jit(inputs: List[Any],
                 outputs: List[Any]) -> typing.Counter[str]:

    assert len(inputs) == 3, len(inputs)
    x, o, w = inputs
    x_shape, o_shape, w_shape, out_shape = (get_shape(x),           # input   (B, C_in, H_in, W_in)
                                            get_shape(o),           # offset  (B, n*K*K*2, H_out, W_out) - n is deform_groups
                                            get_shape(w),           # weights (C_out, C_in, K, K)
                                            get_shape(outputs[0]))  # output  (B, C_out, H_out, W_out)

    samp_flops = sampling_flop_count(x_shape, o_shape, w_shape, out_shape)
    conv_flops = conv_flop_count(x_shape, w_shape, out_shape)

    # print('input',   x_shape,
    #       'offset',  o_shape,
    #       'weights', w_shape,
    #       'out',     out_shape)
    # print(f"DCNv1: conv: {conv_flops}, sampling: {samp_flops} - NOTE: offset conv is not part of this op!")

    return Counter({
        'DeformConv2dFunction': samp_flops + conv_flops
    })


# MMCV - DCNv2 - ModulatedDeformConv2dFunction
def dcn_v2_flop_jit(inputs: List[Any],
                    outputs: List[Any]) -> typing.Counter[str]:

    assert len(inputs) == 4 or len(inputs) == 5, len(inputs)
    if len(inputs) == 4:
        x, o, m, w    = inputs  # bias=False
    else:
        x, o, m, w, b = inputs  # bias=True

    x_shape, o_shape, m_shape, w_shape, out_shape = (
        get_shape(x),         # input   (B, C_in, H_in, W_in)
        get_shape(o),         # offset  (B, n*K*K*2, H_out, W_out) - n is deform_groups
        get_shape(m),         # masks   (B, n*k*K  , H_out, W_out) - n is deform_groups
        get_shape(w),         # weights (C_out, C_in, K, K)
        #get_shape(b),         # bias    (C_out)                    - ignored, not always present anyways
        get_shape(outputs[0]) # output  (B, C_out, H_out, W_out)
        )

    samp_flops = sampling_flop_count(x_shape, o_shape, w_shape, out_shape)
    modu_flops = modulation_flop_count(x_shape, o_shape, m_shape, w_shape, out_shape)
    conv_flops = conv_flop_count(x_shape, w_shape, out_shape)

    # print('input',   x_shape,
    #       'offset',  o_shape,
    #       'masks',   m_shape,
    #       'weights', w_shape,
    #       #'bias',    b_shape,
    #       'out',     out_shape)
    # print(f"DCNv2: conv: {conv_flops}, sampling: {samp_flops}, modulation: {modu_flops} - NOTE: offset + mask conv is not part of this op!")

    return Counter({
        'ModulatedDeformConv2dFunction': samp_flops + modu_flops + conv_flops
    })


def _bmm_flop(a_shape, b_shape, out_shape=None, count_as_MAC=False, **kwargs) -> int:
    """
    Copy of: https://github.com/pytorch/pytorch/blob/0e227bfc4f0d7b8054f63fb9d16ce3485182a771/torch/utils/flop_counter.py#L87    

    NOTE: Similar to jit function in mmengine BUT, it normally does *2 for FLOPs count.
          Mmengine counts MACs following fvcore, so we add that option.
          https://github.com/open-mmlab/mmengine/blob/main/mmengine/analysis/jit_handles.py#L110

    Count flops for the bmm operation.
    """
    # Inputs should be a list of length 2.
    # Inputs contains the shapes of two tensor.
    b, m, k = a_shape
    b2, k2, n = b_shape
    if b != b2:
        raise AssertionError(f"bmm: batch dimensions must match (b == b2), got {b} and {b2}")
    if k != k2:
        raise AssertionError(f"bmm: inner dimensions must match (k == k2), got {k} and {k2}")
    # NB(chilli): Should be 2 * k - 1 technically for FLOPs.
    flop = b * m * n * 2 * k

    # NEW
    if count_as_MAC:
        flop = int(flop / 2)

    return flop


def sdpa_flop_jit(inputs: List[Any],
                  outputs: List[Any]):
    """
    Adapted from:
    https://github.com/pytorch/pytorch/blob/0e227bfc4f0d7b8054f63fb9d16ce3485182a771/torch/utils/flop_counter.py#L278

        - works with jit input
        - supports window attention (additional batch dim)
        - returns MACs instead of FLOPs (don't mind the name, fvcore started this mess...? :D)

    Equivalent count to native implementation (use_fused_sdpa=False)
    """
    q,k,v = inputs[:3]
    query_shape, key_shape, value_shape = (get_shape(q), get_shape(k), get_shape(v))

    # window attention has an additional window batch size dim
    if len(query_shape) == 5:
        b, bw, h, s_q, d_q = query_shape
        _b2, _b2w, _h2, s_k, _d2 = key_shape
        _b3, _b3w, _h3, _s3, d_v = value_shape
        b, _b2, _b3 = b*bw, _b2*_b2w, _b3*_b3w
    else:
        b, h, s_q, d_q = query_shape
        _b2, _h2, s_k, _d2 = key_shape
        _b3, _h3, _s3, d_v = value_shape
    if not b == _b2 == _b3 or not h == _h2 == _h3 or not d_q == _d2 or not s_k == _s3 or not d_q == _d2:
        raise AssertionError("sdpa_flop_count: query/key/value shapes are incompatible")
    total_flops = 0
    # q: [b, h, s_q, d_q] @ k: [b, h, d_q, s_k] -> scores: [b, h, s_q, s_k]
    total_flops += _bmm_flop((b * h, s_q, d_q), (b * h, d_q, s_k), count_as_MAC=True)
    # scores: [b, h, s_q, s_k] @ v: [b, h, s_k, d_v] -> out: [b, h, s_q, d_v]
    total_flops += _bmm_flop((b * h, s_q, s_k), (b * h, s_k, d_v), count_as_MAC=True)

    """
    NOTE: DeepSpeed's flops_profiler has a much simpler implementation which is equivalent
    see: https://github.com/deepspeedai/DeepSpeed/blob/master/deepspeed/profiling/flops_profiler/profiler.py#L861

        macs = _prod(q.shape) * k.shape[-2]
        macs += _prod(q.shape[:-1]) * k.shape[-2] * v.shape[-1]

    """
    return total_flops


def baddbmm_flop_jit(inputs: List[Any], outputs: List[Any]):
    """
    Adapted from https://github.com/pytorch/pytorch/blob/0e227bfc4f0d7b8054f63fb9d16ce3485182a771/torch/utils/flop_counter.py#L102
    """
    assert len(inputs) == 5, len(inputs)
    a, b = inputs[1:3]
    a_shape, b_shape = get_shape(a), get_shape(b)

    return _bmm_flop(a_shape, b_shape, count_as_MAC=True)


# VIM
# Source: https://github.com/MzeroMiko/VMamba/blob/2ed52ead062a51a64521ed3871d52914bf532876/analyze/analyze_for_vim.py#L375
def MambaInnerFnNoOutProj_jit(inputs, outputs):
    """
    conv1d_weight = rearrange(conv1d_weight, "d 1 w -> d w")
    x, z = xz.chunk(2, dim=1)
    conv1d_out = causal_conv1d_cuda.causal_conv1d_fwd(x, conv1d_weight, conv1d_bias,None, True)
    x_dbl = F.linear(rearrange(conv1d_out, 'b d l -> (b l) d'), x_proj_weight)  # (bl d)
    delta = rearrange(delta_proj_weight @ x_dbl[:, :delta_rank].t(), "d (b l) -> b d l", l = L)
    B = x_dbl[:, delta_rank:delta_rank + d_state]
    B = rearrange(B, "(b l) dstate -> b 1 dstate l", l=L).contiguous()
    C = x_dbl[:, -d_state:]
    C = rearrange(C, "(b l) dstate -> b 1 dstate l", l=L).contiguous()
    out, scan_intermediates, out_z = selective_scan_cuda.fwd(
        conv1d_out, delta, A, B, C, D, z, delta_bias, delta_softplus
    )
    """
    xz, conv1d_weight, conv1d_bias, x_proj_weight, delta_proj_weight, A = inputs[0:6]
    Batch, _, L = xz.type().sizes()
    CWidth = conv1d_weight.type().sizes()[-1]
    H = A.type().sizes()[-1] # 16
    Dim, R = delta_proj_weight.type().sizes()
    assert tuple(xz.type().sizes()) == (Batch, 2 * Dim, L)
    assert tuple(conv1d_weight.type().sizes()) == (Dim, 1, CWidth)
    assert tuple(x_proj_weight.type().sizes()) == (R + H + H, Dim)
    assert tuple(A.type().sizes()) == (Dim, H)

    with_Z = True
    with_D = False
    if "D" in inputs[6].debugName():
        assert tuple(inputs[6].type().sizes()) == (Dim,)
        with_D = True

    flops = 0
    flops += Batch * (Dim * L) * CWidth # causal_conv1d_cuda.causal_conv1d_fwd
    flops += Batch * (Dim * L) * (R + H + H) # x_dbl = F.linear(...
    flops += Batch * (Dim * R) * (L) # delta_proj_weight @ x_dbl[:, :delta_rank]

    # https://github.com/state-spaces/mamba/issues/110
    flops = 9 * Batch * L * Dim * H
    if with_D:
        flops += Batch * Dim * L
    if with_Z:
        flops += Batch * Dim * L  

    return flops


# https://github.com/OpenGVLab/Vision-RWKV/blob/0e0e38a6fd4475ae3817e14420ab85fab08d9097/classification/get_flops_backbone.py#L38
def vrwkv_flops(n, dim):
        return n * dim * 29


# https://github.com/OpenGVLab/Vision-RWKV/blob/0e0e38a6fd4475ae3817e14420ab85fab08d9097/classification/get_flops_backbone.py#L82
# NOTE: we remove the cfg argument and added it as '_patch_size' to the backbone so we don't need cfg here
def get_addi_flops_vrwkv(model, input_shape):
    _, H, W = input_shape
    try:
        patch_size = model.backbone._patch_size  # cfg.model.backbone.patch_size
    except:
        patch_size = None
    h, w = H / patch_size, W / patch_size

    model_name = type(model.backbone).__name__
    embed_dims = model.backbone.embed_dims
    num_layers = len(model.backbone.layers)
    addi_flops = 0
    addi_flops += (num_layers * vrwkv_flops(h*w, embed_dims))
    print(f"Additional Flops in VRWKV(Attn)*{num_layers} layers: {addi_flops}")
    return int(addi_flops)


# NOTE: we copy the below functions for vmamba and ms_vmamba
#       so we don't have to import the models which trigger other imports..
def print_jit_input_names(inputs):
    print("input params: ", end=" ", flush=True)
    try: 
        for i in range(10):
            print(inputs[i].debugName(), end=" ", flush=True)
    except Exception as e:
        pass
    print("", flush=True)


def flops_selective_scan_fn(B=1, L=256, D=768, N=16, with_D=True, with_Z=False, with_complex=False):
    """
    u: r(B D L)
    delta: r(B D L)
    A: r(D N)
    B: r(B N L)
    C: r(B N L)
    D: r(D)
    z: r(B D L)
    delta_bias: r(D), fp32
    
    ignores:
        [.float(), +, .softplus, .shape, new_zeros, repeat, stack, to(dtype), silu] 
    """
    assert not with_complex 
    # https://github.com/state-spaces/mamba/issues/110
    flops = 9 * B * L * D * N
    if with_D:
        flops += B * D * L
    if with_Z:
        flops += B * D * L    
    return flops


# this is only for selective_scan_ref...
def flops_selective_scan_ref(B=1, L=256, D=768, N=16, with_D=True, with_Z=False, with_Group=True, with_complex=False):
    """
    u: r(B D L)
    delta: r(B D L)
    A: r(D N)
    B: r(B N L)
    C: r(B N L)
    D: r(D)
    z: r(B D L)
    delta_bias: r(D), fp32
    
    ignores:
        [.float(), +, .softplus, .shape, new_zeros, repeat, stack, to(dtype), silu] 
    """
    import numpy as np
    
    # fvcore.nn.jit_handles
    def get_flops_einsum(input_shapes, equation):
        np_arrs = [np.zeros(s) for s in input_shapes]
        optim = np.einsum_path(equation, *np_arrs, optimize="optimal")[1]
        for line in optim.split("\n"):
            if "optimized flop" in line.lower():
                # divided by 2 because we count MAC (multiply-add counted as one flop)
                flop = float(np.floor(float(line.split(":")[-1]) / 2))
                return flop
    

    assert not with_complex

    flops = 0 # below code flops = 0

    flops += get_flops_einsum([[B, D, L], [D, N]], "bdl,dn->bdln")
    if with_Group:
        flops += get_flops_einsum([[B, D, L], [B, N, L], [B, D, L]], "bdl,bnl,bdl->bdln")
    else:
        flops += get_flops_einsum([[B, D, L], [B, D, N, L], [B, D, L]], "bdl,bdnl,bdl->bdln")
  
    in_for_flops = B * D * N   
    if with_Group:
        in_for_flops += get_flops_einsum([[B, D, N], [B, D, N]], "bdn,bdn->bd")
    else:
        in_for_flops += get_flops_einsum([[B, D, N], [B, N]], "bdn,bn->bd")
    flops += L * in_for_flops 
    if with_D:
        flops += B * D * L
    if with_Z:
        flops += B * D * L  
    return flops

# NOTE: vmamba and ms_vmamba implement the same counter
def selective_scan_flop_jit(inputs, outputs, backend="prefixsum", verbose=True):
    if verbose:
        print_jit_input_names(inputs)
    flops_fn = flops_selective_scan_ref if backend == "naive" else flops_selective_scan_fn
    B, D, L = inputs[0].type().sizes()
    N = inputs[2].type().sizes()[1]
    flops = flops_fn(B=B, L=L, D=D, N=N, with_D=True, with_Z=False)
    return flops
