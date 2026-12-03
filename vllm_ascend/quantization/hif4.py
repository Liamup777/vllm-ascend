# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
"""HiF4 activation QDQ and scale repacking from Liamup777/vllm-ascend 5da8ff0b6."""

import torch
from vllm.triton_utils import HAS_TRITON

_HIF4_BLOCK_SIZE = 64
_HIF4_SCALE_MIN_EXP = -48
_HIF4_E6M2_MAX_SCALE = 49152.0
# DSV4.1 routed checkpoint scales store Ea in the low byte.
HIF4_SCALE_LAYOUT = "device"


def _reverse_bits_u8(x: torch.Tensor) -> torch.Tensor:
    """Reverse the eight bits of each uint8 element."""
    x = ((x & 0x55) << 1) | ((x >> 1) & 0x55)
    x = ((x & 0x33) << 2) | ((x >> 2) & 0x33)
    return ((x & 0x0F) << 4) | ((x >> 4) & 0x0F)


@torch.no_grad()
def convert_hif4_scale_layout(scale: torch.Tensor) -> torch.Tensor:
    """Repack ``device``-layout HiF4 scale words into the ``legacy`` order.

    The two layouts carry the same four bytes and the same E1 bitmaps, so the
    conversion is a byte permutation plus a bit reversal of the three E1
    bytes.  It runs once per tensor at weight-load time; the decode kernels
    then only ever see the legacy word order.
    """
    if HIF4_SCALE_LAYOUT != "device" or scale.numel() == 0:
        return scale
    if scale.dtype != torch.float32:
        raise ValueError(f"HiF4 scale words must be float32, got {scale.dtype}")
    words = scale.contiguous().view(torch.int32)
    lv1 = (words & 0xFF).to(torch.uint8)
    lv2 = _reverse_bits_u8(((words >> 8) & 0xFF).to(torch.uint8))
    lv3_lo = _reverse_bits_u8(((words >> 16) & 0xFF).to(torch.uint8))
    lv3_hi = _reverse_bits_u8(((words >> 24) & 0xFF).to(torch.uint8))
    # Little-endian words: [byte0, byte1, byte2, byte3] -> [Lv3 lo, Lv3 hi, Lv2, Lv1].
    legacy_bytes = torch.stack((lv3_lo, lv3_hi, lv2, lv1), dim=-1)
    return legacy_bytes.contiguous().view(torch.float32).reshape(scale.shape)


def quant_dequant_hif4(x, quant_type="hifx4", axe=-1, *, modelslim_precision=False):
    """Simulate a HiF4 quantize-dequantize round trip along ``axe``."""
    del quant_type
    if x.ndim == 0:
        raise ValueError("HiF4 pseudo quantization requires a tensor with at least one dimension")
    if not -x.ndim <= axe < x.ndim:
        raise IndexError(f"HiF4 quantization axis {axe} is out of range for a {x.ndim}D tensor")
    if not x.is_floating_point():
        raise TypeError(f"HiF4 pseudo quantization requires a floating-point tensor, got {x.dtype}")
    if x.numel() == 0:
        return x

    axis = axe % x.ndim
    original_size = x.shape[axis]
    # Serving fast path: one fused kernel instead of the ~20-op reference chain.
    if (
        HAS_TRITON
        and x.device.type == "npu"
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and axis == x.ndim - 1
        and original_size % _HIF4_BLOCK_SIZE == 0
        # The fused kernel wins on decode-sized batches; the torch chain
        # vectorizes better once the batch is large (prefill).
        and x.numel() <= 4_000_000
    ):
        from vllm_ascend.ops.triton.hif4_dequant import quant_dequant_hif4_triton

        return quant_dequant_hif4_triton(x, modelslim_precision=modelslim_precision)
    x_last = x.movedim(axis, -1) if axis != x.ndim - 1 else x
    padding = (-original_size) % _HIF4_BLOCK_SIZE
    if padding:
        pad_shape = (*x_last.shape[:-1], padding)
        x_last = torch.cat((x_last, x_last.new_zeros(pad_shape)), dim=-1)

    qdq_out = _quantize_hif4_kernel(x_last, -1, modelslim_precision=modelslim_precision)[..., :original_size]
    if axis != x.ndim - 1:
        qdq_out = qdq_out.movedim(-1, axis)
    return qdq_out.to(x.dtype)


def _quantize_hif4_kernel(x, qdim, *, modelslim_precision=False):
    if x.shape[qdim] % _HIF4_BLOCK_SIZE != 0:
        raise ValueError(f"HiF4 quantization dimension must be divisible by {_HIF4_BLOCK_SIZE}, got {x.shape[qdim]}")
    if modelslim_precision:
        x = x.float()
    x = x.unflatten(qdim, (-1, 8, 2, 4))
    man_bits = 3
    x_unsigned = torch.abs(x)
    sign = torch.sign(x)

    max_lv3 = torch.max(x_unsigned, dim=qdim, keepdim=True)[0]
    max_lv2 = torch.max(max_lv3, dim=qdim - 1, keepdim=True)[0]
    max_lv1 = torch.max(max_lv2, dim=qdim - 2, keepdim=True)[0]

    div7 = torch.ones_like(max_lv1) / 7.0
    div7 = div7.to(torch.bfloat16).to(x.dtype)
    scale_factor = (max_lv1 * div7).float()
    if modelslim_precision:
        scale_factor = scale_factor.to(torch.bfloat16).float().clamp_max(_HIF4_E6M2_MAX_SCALE)
    min_scale = max(2.0**_HIF4_SCALE_MIN_EXP, torch.finfo(x.dtype).tiny)
    scale_factor = scale_factor.clamp_min(min_scale)

    e_sf = torch.floor(torch.log2(scale_factor))
    mant_sf = scale_factor / 2**e_sf * 2**7
    scale_factor = torch.round(mant_sf) / 2**7 * 2**e_sf

    e_sf = torch.floor(torch.log2(scale_factor))
    scale_factor = torch.round(scale_factor * torch.exp2(2 - e_sf)) * torch.exp2(e_sf - 2)

    rec_sf = (1.0 / scale_factor).to(torch.bfloat16).to(x.dtype)
    scale_lv2 = max_lv2 * rec_sf
    scale_lv2 = torch.exp2((scale_lv2.clip(0, 4) / 4).floor())
    scale_lv3 = torch.exp2(((max_lv3 * rec_sf / scale_lv2).clip(0, 2) / 2).floor())

    mant = x_unsigned / scale_lv2 / scale_lv3 * rec_sf
    mant = torch.floor(mant * 2 ** (man_bits - 1) + 0.5) / 2 ** (man_bits - 1)
    upper_bound = 2 - 2 ** (-man_bits + 1)
    mant = torch.clamp_max(mant, max=upper_bound)

    out = sign * mant * scale_lv2 * scale_lv3 * scale_factor
    out = out.flatten(qdim - 3, qdim)
    return out
