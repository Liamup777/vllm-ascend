# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
import triton
import triton.language as tl

_VALUES_PER_BLOCK = 64
_PACKED_BYTES_PER_BLOCK = _VALUES_PER_BLOCK // 2
_TILE_BLOCKS = 64


@triton.jit
def _dequantize_vector(
    packed_ptr,
    scale_ptr,
    group_list_ptr,
    output_ptr,
    EXPERT_SCALE_COUNT: tl.constexpr,
    IS_COUNT_LIST: tl.constexpr,
    TILE_BLOCKS: tl.constexpr,
    VALUES_PER_BLOCK: tl.constexpr,
    PACKED_BYTES_PER_BLOCK: tl.constexpr,
):
    expert = tl.program_id(1)
    group_value = tl.load(group_list_ptr + expert)
    if not IS_COUNT_LIST:
        group_value -= tl.load(group_list_ptr + expert - 1, expert > 0, 0)
    if group_value > 0:
        local_scale_index = tl.program_id(0) * TILE_BLOCKS + tl.arange(0, TILE_BLOCKS)
        valid = local_scale_index < EXPERT_SCALE_COUNT
        scale_idx = expert * EXPERT_SCALE_COUNT + local_scale_index
        byte_in_scale = tl.arange(0, PACKED_BYTES_PER_BLOCK)
        packed = tl.load(
            packed_ptr + scale_idx[:, None] * PACKED_BYTES_PER_BLOCK + byte_in_scale[None, :],
            valid[:, None],
            0,
        ).to(tl.int32)
        scale = tl.load(scale_ptr + scale_idx, valid, 0)
        ea = scale & 255
        eb = (scale[:, None] >> (8 + byte_in_scale[None, :] // 4)) & 1
        ec = (scale[:, None] >> (16 + byte_in_scale[None, :] // 2)) & 1
        exponent = ((ea >> 2) + (127 - 48))[:, None] + eb + ec  # HiF4 bias 48 -> FP32 bias 127.
        factor = ((exponent << 23) | (((ea & 3) << 21)[:, None])).to(tl.float32, bitcast=True) * 0.25
        low = packed & 15
        high = packed >> 4
        low_mag = (low & 7).to(tl.float32)
        high_mag = (high & 7).to(tl.float32)
        even = tl.where(low >= 8, -low_mag, low_mag) * factor
        odd = tl.where(high >= 8, -high_mag, high_mag) * factor
        values = tl.reshape(tl.join(even, odd), (TILE_BLOCKS, VALUES_PER_BLOCK))
        cols = tl.arange(0, VALUES_PER_BLOCK)
        tl.store(output_ptr + scale_idx[:, None] * VALUES_PER_BLOCK + cols[None, :], values, valid[:, None])


def dequantize_active_hif4(
    packed: torch.Tensor,
    scales: torch.Tensor,
    group_list: torch.Tensor,
    group_list_type: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Decode contiguous AscendV1 HiF4 weights, using device routing counts.

    Input is [experts, out_features, in_features/2] packed bytes and the
    corresponding 32-bit scale words. Empty expert slices are left uninitialized
    because grouped matmul processes zero rows for them.
    """
    n_experts, out_features, packed_cols = packed.shape
    in_features = 2 * packed_cols
    assert in_features % _VALUES_PER_BLOCK == 0
    assert group_list_type in (0, 1)
    assert packed.is_contiguous() and scales.is_contiguous() and group_list.is_contiguous()
    assert group_list.numel() == n_experts
    output = torch.empty((n_experts, out_features, in_features), dtype=dtype, device=packed.device)
    scale_count = out_features * (in_features // _VALUES_PER_BLOCK)
    _dequantize_vector[(triton.cdiv(scale_count, _TILE_BLOCKS), n_experts)](
        packed,
        scales.view(torch.int32),
        group_list,
        output,
        scale_count,
        group_list_type == 1,
        _TILE_BLOCKS,
        _VALUES_PER_BLOCK,
        _PACKED_BYTES_PER_BLOCK,
    )
    return output
