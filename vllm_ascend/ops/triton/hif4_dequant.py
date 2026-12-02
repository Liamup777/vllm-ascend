# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

"""HiF4 checkpoint decoding, optionally gathering routed experts on device."""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num

_DEQUANT_BLOCK_SIZE = 4096
_DEQUANT_GROUPS_PER_BLOCK = 64


@triton.jit
def _hif4_dequant_grouped_kernel(
    weight,
    scales,
    expert_ids,
    output,
    GROUPS_PER_EXPERT: tl.constexpr,
    BLOCKS_PER_EXPERT: tl.constexpr,
    NUM_BLOCKS: tl.constexpr,
    SELECT_EXPERTS: tl.constexpr,
    GROUPS_PER_BLOCK: tl.constexpr,
):
    # One row is one quantization group: load 32 packed bytes and one
    # scale, then interleave the two decoded nibbles into 64 BF16 values.
    byte = tl.arange(0, 32)[None, :]
    for block in range(tl.program_id(0), NUM_BLOCKS, tl.num_programs(0)):
        slot = block // BLOCKS_PER_EXPERT
        group = (block % BLOCKS_PER_EXPERT) * GROUPS_PER_BLOCK + tl.arange(0, GROUPS_PER_BLOCK)
        valid = group < GROUPS_PER_EXPERT
        expert = slot
        if SELECT_EXPERTS:
            # Scalar expert lookup per tile, not per output element.
            expert = tl.load(expert_ids + slot).to(tl.int64)
        source_group = expert * GROUPS_PER_EXPERT + group
        bits = tl.load(scales + source_group, mask=valid, other=0).to(tl.uint32)
        factor_bits = (bits >> 24) & 255
        fp32_bits = ((((factor_bits >> 2) & 63) + 79) << 23) | ((factor_bits & 3) << 21)
        factor = fp32_bits.to(tl.float32, bitcast=True)[:, None]
        lv2 = 1.0 + ((bits[:, None] >> (23 - byte // 4)) & 1).to(tl.float32)
        lv3_shift = tl.where(byte < 16, 7 - byte // 2, 23 - byte // 2)
        lv3 = 1.0 + ((bits[:, None] >> lv3_shift) & 1).to(tl.float32)
        packed = tl.load(weight + source_group[:, None] * 32 + byte, mask=valid[:, None], other=0).to(tl.int32)
        lo = packed & 15
        hi = (packed >> 4) & 15
        low_value = (lo & 7).to(tl.float32) * 0.25 * (1.0 - 2.0 * ((lo >> 3) & 1).to(tl.float32))
        high_value = (hi & 7).to(tl.float32) * 0.25 * (1.0 - 2.0 * ((hi >> 3) & 1).to(tl.float32))
        low_value = ((low_value * factor) * lv2) * lv3
        high_value = ((high_value * factor) * lv2) * lv3
        result = tl.join(low_value, high_value).reshape(GROUPS_PER_BLOCK, 64)
        target_group = slot * GROUPS_PER_EXPERT + group
        tl.store(
            output + target_group[:, None] * 64 + tl.arange(0, 64)[None, :],
            result.to(tl.bfloat16),
            mask=valid[:, None],
        )


@triton.jit
def _hif4_dequant_kernel(
    weight,
    scales,
    expert_ids,
    output,
    num_elements,
    num_blocks,
    EXPERT_ELEMENTS: tl.constexpr,
    SELECT_EXPERTS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    for block in range(tl.program_id(0), num_blocks, tl.num_programs(0)):
        offsets = block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < num_elements
        source = offsets
        if SELECT_EXPERTS:
            slot = offsets // EXPERT_ELEMENTS
            expert = tl.load(expert_ids + slot, mask=mask, other=0).to(tl.int64)
            source = expert * EXPERT_ELEMENTS + offsets % EXPERT_ELEMENTS

        packed = tl.load(weight + source // 2, mask=mask, other=0).to(tl.int32)
        nibble = (packed >> ((source % 2) * 4)) & 15
        magnitude = (nibble & 7).to(tl.float32) * 0.25
        value = magnitude * (1.0 - 2.0 * ((nibble >> 3) & 1).to(tl.float32))

        # scales is an int32 view of the checkpoint's float32 bit container.
        bits = tl.load(scales + source // 64, mask=mask, other=0).to(tl.uint32)
        factor_bits = (bits >> 24) & 255
        # E6M2 bias 48 -> FP32 bias 127, with two mantissa bits. Construct
        # the exact FP32 factor without exp2 or an intermediate scale tensor.
        factor_fp32_bits = ((((factor_bits >> 2) & 63) + 79) << 23) | ((factor_bits & 3) << 21)
        factor = factor_fp32_bits.to(tl.float32, bitcast=True)
        within_group = source % 64
        lv2 = 1.0 + ((bits >> (23 - within_group // 8)) & 1).to(tl.float32)
        # The reference unpacks the LOW L3 byte first, MSB first within
        # each byte: values 0..31 use bits 7..0; 32..63 use bits 15..8.
        lv3_shift = tl.where(within_group < 32, 7 - within_group // 4, 23 - within_group // 4)
        lv3 = 1.0 + ((bits >> lv3_shift) & 1).to(tl.float32)
        result = ((value * factor) * lv2) * lv3
        tl.store(output + offsets, result.to(tl.bfloat16), mask=mask)


def dequantize_hif4_triton(
    packed_weight: torch.Tensor,
    packed_scale: torch.Tensor,
    expert_ids: torch.Tensor | None = None,
    *,
    use_grouped: bool = True,
    groups_per_block: int = _DEQUANT_GROUPS_PER_BLOCK,
) -> torch.Tensor:
    """Decode validated contiguous tensors; expert IDs must be valid indices."""
    shape = (*packed_weight.shape[:-1], packed_weight.shape[-1] * 2)
    expert_elements = 1
    if expert_ids is not None:
        shape = (expert_ids.numel(), *shape[1:])
        expert_elements = packed_weight.shape[1] * packed_weight.shape[2] * 2
        expert_ids = expert_ids.contiguous()
    output = torch.empty(shape, dtype=torch.bfloat16, device=packed_weight.device)
    if output.numel() == 0:
        return output
    if use_grouped:
        if groups_per_block not in (32, 64, 128, 256):
            raise ValueError("HiF4 groups_per_block must be 32, 64, 128 or 256")
        groups_per_expert = expert_elements // 64 if expert_ids is not None else packed_scale.numel()
        slots = expert_ids.numel() if expert_ids is not None else 1
        blocks_per_expert = triton.cdiv(groups_per_expert, groups_per_block)
        blocks = slots * blocks_per_expert
        _hif4_dequant_grouped_kernel[(min(blocks, get_vectorcore_num()),)](
            packed_weight,
            packed_scale.view(torch.int32),
            expert_ids if expert_ids is not None else packed_weight,
            output,
            GROUPS_PER_EXPERT=groups_per_expert,
            BLOCKS_PER_EXPERT=blocks_per_expert,
            NUM_BLOCKS=blocks,
            SELECT_EXPERTS=expert_ids is not None,
            GROUPS_PER_BLOCK=groups_per_block,
            enable_fp_fusion=False,
        )
        return output
    num_blocks = triton.cdiv(output.numel(), _DEQUANT_BLOCK_SIZE)
    _hif4_dequant_kernel[(min(num_blocks, get_vectorcore_num()),)](
        packed_weight,
        packed_scale.view(torch.int32),
        expert_ids if expert_ids is not None else packed_weight,
        output,
        output.numel(),
        num_blocks,
        EXPERT_ELEMENTS=expert_elements,
        SELECT_EXPERTS=expert_ids is not None,
        BLOCK_SIZE=_DEQUANT_BLOCK_SIZE,
        enable_fp_fusion=False,
    )
    return output


@triton.jit
def _hif4_dequant_active_kernel(
    weight,
    scales,
    group_list,
    output,
    GROUPS_PER_EXPERT: tl.constexpr,
    BLOCKS_PER_EXPERT: tl.constexpr,
    NUM_BLOCKS: tl.constexpr,
    GROUPS_PER_BLOCK: tl.constexpr,
    CUMULATIVE: tl.constexpr,
):
    """Decode every expert slot, skipping slots that own no routed row.

    ``group_list`` is the dispatch's per-expert row count (or its cumulative
    form). The slot-to-expert mapping is the identity, so both the output
    shape and the launch grid stay constant across ACL graph replays; only
    the amount of decoding work follows the routing.
    """
    byte = tl.arange(0, 32)[None, :]
    for block in range(tl.program_id(0), NUM_BLOCKS, tl.num_programs(0)):
        slot = block // BLOCKS_PER_EXPERT
        current = tl.load(group_list + slot).to(tl.int64)
        if CUMULATIVE:
            previous = tl.load(group_list + slot - 1, mask=slot > 0, other=0).to(tl.int64)
            count = current - previous
        else:
            count = current
        if count != 0:
            group = (block % BLOCKS_PER_EXPERT) * GROUPS_PER_BLOCK + tl.arange(0, GROUPS_PER_BLOCK)
            valid = group < GROUPS_PER_EXPERT
            source_group = slot * GROUPS_PER_EXPERT + group
            bits = tl.load(scales + source_group, mask=valid, other=0).to(tl.uint32)
            factor_bits = (bits >> 24) & 255
            fp32_bits = ((((factor_bits >> 2) & 63) + 79) << 23) | ((factor_bits & 3) << 21)
            factor = fp32_bits.to(tl.float32, bitcast=True)[:, None]
            lv2 = 1.0 + ((bits[:, None] >> (23 - byte // 4)) & 1).to(tl.float32)
            lv3_shift = tl.where(byte < 16, 7 - byte // 2, 23 - byte // 2)
            lv3 = 1.0 + ((bits[:, None] >> lv3_shift) & 1).to(tl.float32)
            packed = tl.load(weight + source_group[:, None] * 32 + byte, mask=valid[:, None], other=0).to(tl.int32)
            lo = packed & 15
            hi = (packed >> 4) & 15
            low_value = (lo & 7).to(tl.float32) * 0.25 * (1.0 - 2.0 * ((lo >> 3) & 1).to(tl.float32))
            high_value = (hi & 7).to(tl.float32) * 0.25 * (1.0 - 2.0 * ((hi >> 3) & 1).to(tl.float32))
            low_value = ((low_value * factor) * lv2) * lv3
            high_value = ((high_value * factor) * lv2) * lv3
            result = tl.join(low_value, high_value).reshape(GROUPS_PER_BLOCK, 64)
            tl.store(
                output + source_group[:, None] * 64 + tl.arange(0, 64)[None, :],
                result.to(tl.bfloat16),
                mask=valid[:, None],
            )


def dequantize_hif4_active(
    packed_weight: torch.Tensor,
    packed_scale: torch.Tensor,
    group_list: torch.Tensor,
    group_list_type: int = 0,
    *,
    groups_per_block: int = _DEQUANT_GROUPS_PER_BLOCK,
) -> torch.Tensor:
    """Decode all local experts, skipping the ones without routed rows."""
    if group_list is None or not torch.is_tensor(group_list) or group_list.numel() == 0:
        return dequantize_hif4_triton(packed_weight, packed_scale)
    num_experts = packed_weight.shape[0]
    if group_list.numel() != num_experts:
        raise ValueError(
            f"HiF4 activity gate expects one group per expert, got {group_list.numel()} for {num_experts} experts"
        )
    if groups_per_block not in (32, 64, 128, 256):
        raise ValueError("HiF4 groups_per_block must be 32, 64, 128 or 256")
    shape = (*packed_weight.shape[:-1], packed_weight.shape[-1] * 2)
    output = torch.empty(shape, dtype=torch.bfloat16, device=packed_weight.device)
    if output.numel() == 0:
        return output
    groups_per_expert = (packed_weight.shape[1] * packed_weight.shape[2] * 2) // 64
    blocks_per_expert = triton.cdiv(groups_per_expert, groups_per_block)
    blocks = num_experts * blocks_per_expert
    _hif4_dequant_active_kernel[(min(blocks, get_vectorcore_num()),)](
        packed_weight,
        packed_scale.view(torch.int32),
        group_list,
        output,
        GROUPS_PER_EXPERT=groups_per_expert,
        BLOCKS_PER_EXPERT=blocks_per_expert,
        NUM_BLOCKS=blocks,
        GROUPS_PER_BLOCK=groups_per_block,
        CUMULATIVE=int(group_list_type) == 0,
        enable_fp_fusion=False,
    )
    return output


@triton.jit
def _hif4_active_index_kernel(
    group_list,
    active_ids,
    counter,
    NUM_EXPERTS: tl.constexpr,
    BLOCK: tl.constexpr,
    CUMULATIVE: tl.constexpr,
):
    """Collect the ids of experts that own at least one routed row.

    Runs as a single program; the result is a compact id list plus its
    length, which the dequantization kernel uses as a device-side loop bound.
    """
    idx = tl.arange(0, BLOCK)
    valid = idx < NUM_EXPERTS
    current = tl.load(group_list + idx, mask=valid, other=0).to(tl.int64)
    if CUMULATIVE:
        previous = tl.load(group_list + idx - 1, mask=valid & (idx > 0), other=0).to(tl.int64)
        counts = current - previous
    else:
        counts = current
    active = valid & (counts > 0)
    rank = tl.cumsum(active.to(tl.int64), 0) - 1
    tl.store(active_ids + rank, idx, mask=active)
    tl.store(counter, tl.sum(active.to(tl.int32), 0))


@triton.jit
def _hif4_dequant_active_kernel(
    weight,
    scales,
    active_ids,
    counter,
    output,
    GROUPS_PER_EXPERT: tl.constexpr,
    BLOCKS_PER_EXPERT: tl.constexpr,
    GROUPS_PER_BLOCK: tl.constexpr,
):
    """Decode only the experts listed in ``active_ids``.

    ``counter`` holds how many ids are live, so the outer loop bound is read
    from device memory on every replay while the grid stays static.
    """
    byte = tl.arange(0, 32)[None, :]
    total = tl.load(counter).to(tl.int64) * BLOCKS_PER_EXPERT
    for block in range(tl.program_id(0), total, tl.num_programs(0)):
        slot = block // BLOCKS_PER_EXPERT
        expert = tl.load(active_ids + slot).to(tl.int64)
        group = (block % BLOCKS_PER_EXPERT) * GROUPS_PER_BLOCK + tl.arange(0, GROUPS_PER_BLOCK)
        valid = group < GROUPS_PER_EXPERT
        source_group = expert * GROUPS_PER_EXPERT + group
        bits = tl.load(scales + source_group, mask=valid, other=0).to(tl.uint32)
        factor_bits = (bits >> 24) & 255
        fp32_bits = ((((factor_bits >> 2) & 63) + 79) << 23) | ((factor_bits & 3) << 21)
        factor = fp32_bits.to(tl.float32, bitcast=True)[:, None]
        lv2 = 1.0 + ((bits[:, None] >> (23 - byte // 4)) & 1).to(tl.float32)
        lv3_shift = tl.where(byte < 16, 7 - byte // 2, 23 - byte // 2)
        lv3 = 1.0 + ((bits[:, None] >> lv3_shift) & 1).to(tl.float32)
        packed = tl.load(weight + source_group[:, None] * 32 + byte, mask=valid[:, None], other=0).to(tl.int32)
        lo = packed & 15
        hi = (packed >> 4) & 15
        low_value = (lo & 7).to(tl.float32) * 0.25 * (1.0 - 2.0 * ((lo >> 3) & 1).to(tl.float32))
        high_value = (hi & 7).to(tl.float32) * 0.25 * (1.0 - 2.0 * ((hi >> 3) & 1).to(tl.float32))
        low_value = ((low_value * factor) * lv2) * lv3
        high_value = ((high_value * factor) * lv2) * lv3
        result = tl.join(low_value, high_value).reshape(GROUPS_PER_BLOCK, 64)
        tl.store(
            output + source_group[:, None] * 64 + tl.arange(0, 64)[None, :],
            result.to(tl.bfloat16),
            mask=valid[:, None],
        )


def dequantize_hif4_active(
    packed_weight: torch.Tensor,
    packed_scale: torch.Tensor,
    group_list: torch.Tensor,
    group_list_type: int = 0,
    *,
    groups_per_block: int = _DEQUANT_GROUPS_PER_BLOCK,
) -> torch.Tensor:
    """Decode the local experts that own routed rows.

    Shapes are fixed by the layer, so the same call inside a captured graph
    keeps its grid on every replay; the compacted work list is produced on
    device from ``group_list``.
    """
    if group_list is None or not torch.is_tensor(group_list) or group_list.numel() == 0:
        return dequantize_hif4_triton(packed_weight, packed_scale)
    num_experts = packed_weight.shape[0]
    if group_list.numel() != num_experts:
        raise ValueError(
            f"HiF4 active gate expects one group per expert, got {group_list.numel()} for {num_experts} experts"
        )
    if groups_per_block not in (32, 64, 128, 256):
        raise ValueError("HiF4 groups_per_block must be 32, 64, 128 or 256")
    shape = (*packed_weight.shape[:-1], packed_weight.shape[-1] * 2)
    output = torch.empty(shape, dtype=torch.bfloat16, device=packed_weight.device)
    if output.numel() == 0:
        return output
    active_ids = torch.empty(num_experts, dtype=torch.int32, device=packed_weight.device)
    counter = torch.empty(1, dtype=torch.int32, device=packed_weight.device)
    _hif4_active_index_kernel[(1,)](
        group_list,
        active_ids,
        counter,
        NUM_EXPERTS=num_experts,
        BLOCK=triton.next_power_of_2(num_experts),
        CUMULATIVE=int(group_list_type) == 0,
        enable_fp_fusion=False,
    )
    groups_per_expert = (packed_weight.shape[1] * packed_weight.shape[2] * 2) // 64
    blocks_per_expert = triton.cdiv(groups_per_expert, groups_per_block)
    _hif4_dequant_active_kernel[(get_vectorcore_num(),)](
        packed_weight,
        packed_scale.view(torch.int32),
        active_ids,
        counter,
        output,
        GROUPS_PER_EXPERT=groups_per_expert,
        BLOCKS_PER_EXPERT=blocks_per_expert,
        GROUPS_PER_BLOCK=groups_per_block,
        enable_fp_fusion=False,
    )
    return output


@triton.jit
def _hif4_dequant_bt_kernel(
    packed,
    scales,
    active_ids,
    counter,
    output,
    IN: tl.constexpr,
    OUT: tl.constexpr,
    BLOCK_O: tl.constexpr,
    G_TILE: tl.constexpr,
):
    """Decode byte-major packed weights straight into ``[E, IN, OUT]``.

    ``packed[e, b, o]`` holds the nibbles of input ``2b`` (low) and ``2b + 1``
    (high) for output ``o``; ``scales[e, g, o]`` is the group scale word for
    the 64 inputs of group ``g``.  The per-position ``lv2 * lv3`` products are
    powers of two, so they are built directly as an fp32 exponent instead of
    three separate multiplies.
    """
    HALF_IN: tl.constexpr = IN // 2
    GROUPS: tl.constexpr = IN // 64
    O_TILES: tl.constexpr = (OUT + BLOCK_O - 1) // BLOCK_O
    G_BLOCKS: tl.constexpr = (GROUPS + G_TILE - 1) // G_TILE
    WORK_PER_EXPERT: tl.constexpr = G_BLOCKS * O_TILES

    j = tl.arange(0, 32)
    o_off = tl.arange(0, BLOCK_O)
    wg_lo = 2 * j
    wg_hi = 2 * j + 1
    lv2_shift = 23 - wg_lo // 8
    lv3_lo_shift = tl.where(wg_lo < 32, 7 - wg_lo // 4, 23 - wg_lo // 4)
    lv3_hi_shift = tl.where(wg_hi < 32, 7 - wg_hi // 4, 23 - wg_hi // 4)

    total = tl.load(counter).to(tl.int64) * WORK_PER_EXPERT
    for idx in range(tl.program_id(0), total, tl.num_programs(0)):
        slot = idx // WORK_PER_EXPERT
        rem = idx % WORK_PER_EXPERT
        gb = rem // O_TILES
        o = (rem % O_TILES) * BLOCK_O + o_off
        omask = o < OUT
        expert = tl.load(active_ids + slot).to(tl.int64)
        for t in tl.static_range(G_TILE):
            group = gb * G_TILE + t
            if group < GROUPS:
                mask = omask
                raw = tl.load(
                    packed + expert * (HALF_IN * OUT) + (group * 32 + j)[:, None] * OUT + o[None, :],
                    mask=mask[None, :],
                    other=0,
                ).to(tl.int32)
                bits = tl.load(
                    scales + expert * (GROUPS * OUT) + group * OUT + o, mask=mask, other=0
                ).to(tl.uint32)

                factor_bits = (bits >> 24) & 255
                fp32_bits = ((((factor_bits >> 2) & 63) + 79) << 23) | ((factor_bits & 3) << 21)
                factor = fp32_bits.to(tl.float32, bitcast=True)[None, :]
                k2 = ((bits[None, :] >> lv2_shift[:, None]) & 1).to(tl.int32)
                k3lo = ((bits[None, :] >> lv3_lo_shift[:, None]) & 1).to(tl.int32)
                k3hi = ((bits[None, :] >> lv3_hi_shift[:, None]) & 1).to(tl.int32)
                # 2^(k2 + k3) written straight as an fp32 exponent, with 0.25
                # folded in so the nibble magnitude can be used as-is.
                scale_lo = factor * ((127 + k2 + k3lo) << 23).to(tl.float32, bitcast=True) * 0.25
                scale_hi = factor * ((127 + k2 + k3hi) << 23).to(tl.float32, bitcast=True) * 0.25

                lo = raw & 15
                hi = (raw >> 4) & 15
                v_lo = (lo & 7).to(tl.float32) * scale_lo
                v_hi = (hi & 7).to(tl.float32) * scale_hi
                v_lo = tl.where(((lo >> 3) & 1) == 1, -v_lo, v_lo)
                v_hi = tl.where(((hi >> 3) & 1) == 1, -v_hi, v_hi)

                out_base = expert * (IN * OUT)
                row = 2 * (group * 32 + j)
                tl.store(
                    output + out_base + row[:, None] * OUT + o[None, :],
                    v_lo.to(tl.bfloat16),
                    mask=mask[None, :],
                )
                tl.store(
                    output + out_base + (row + 1)[:, None] * OUT + o[None, :],
                    v_hi.to(tl.bfloat16),
                    mask=mask[None, :],
                )

def dequantize_hif4_bt(
    packed_weight: torch.Tensor,
    packed_scale: torch.Tensor,
    group_list: torch.Tensor | None = None,
    group_list_type: int = 0,
    *,
    block_o: int = 512,
    g_tile: int = 1,
) -> torch.Tensor:
    """Decode byte-major packed experts into ``[E, IN, OUT]`` BF16.

    ``packed_weight`` must already be ``[E, IN/2, OUT]`` and
    ``packed_scale`` ``[E, IN/64, OUT]`` (see
    ``AscendW4A4HiFPDynamicFusedMoEMethod.process_weights_after_loading``).
    When ``group_list`` is given, only experts that own rows are decoded.
    """
    if packed_weight.dim() != 3 or packed_scale.dim() != 3:
        raise ValueError("HiF4 byte-major decode expects 3D packed weight and scale")
    num_experts, half_in, out = packed_weight.shape
    in_dim = half_in * 2
    if packed_scale.shape != (num_experts, in_dim // 64, out):
        raise ValueError(
            f"HiF4 byte-major scale must be {(num_experts, in_dim // 64, out)}, got {tuple(packed_scale.shape)}"
        )
    output = torch.empty((num_experts, in_dim, out), dtype=torch.bfloat16, device=packed_weight.device)
    if output.numel() == 0:
        return output

    device = packed_weight.device
    if group_list is None or not torch.is_tensor(group_list) or group_list.numel() == 0:
        active_ids = torch.arange(num_experts, dtype=torch.int32, device=device)
        counter = torch.full((1,), num_experts, dtype=torch.int32, device=device)
    else:
        if group_list.numel() != num_experts:
            raise ValueError(
                f"HiF4 activity gate expects one group per expert, got {group_list.numel()} for {num_experts}"
            )
        active_ids = torch.empty(num_experts, dtype=torch.int32, device=device)
        counter = torch.empty(1, dtype=torch.int32, device=device)
        _hif4_active_index_kernel[(1,)](
            group_list,
            active_ids,
            counter,
            NUM_EXPERTS=num_experts,
            BLOCK=triton.next_power_of_2(num_experts),
            CUMULATIVE=int(group_list_type) == 0,
            enable_fp_fusion=False,
        )

    _hif4_dequant_bt_kernel[(get_vectorcore_num(),)](
        packed_weight,
        packed_scale.view(torch.int32),
        active_ids,
        counter,
        output,
        IN=in_dim,
        OUT=out,
        BLOCK_O=block_o,
        G_TILE=g_tile,
        enable_fp_fusion=False,
    )
    return output


_HIF4_QDQ_DIV7 = 0.14285714285714285  # 1/7, then bf16-rounded inside the kernel
_HIF4_QDQ_MIN_SCALE = 2.0**-48


@triton.jit
def _bf16(x):
    """Round an fp32 value the way a bf16 elementwise op would."""
    return x.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _round_half_even(x):
    """torch.round(): round half to even."""
    floor = tl.floor(x)
    frac = x - floor
    bump = (frac > 0.5) | ((frac == 0.5) & ((floor % 2.0) != 0.0))
    return tl.where(bump, floor + 1.0, floor)


_HIF4_QDQ_DIV7 = tl.constexpr(0.14285714285714285)  # 1/7, bf16-rounded in kernel
_HIF4_QDQ_MIN_SCALE = tl.constexpr(2.0**-48)


@triton.jit
def _bf16(x):
    """Round an fp32 value the way a bf16 elementwise op would."""
    return x.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _round_half_even(x):
    """torch.round(): round half to even."""
    floor = tl.floor(x)
    frac = x - floor
    bump = (frac > 0.5) | ((frac == 0.5) & ((floor % 2.0) != 0.0))
    return tl.where(bump, floor + 1.0, floor)





@triton.jit
def _bf16(x):
    """Round an fp32 value the way a bf16 elementwise op would."""
    return x.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _round_half_even(x):
    """torch.round(): round half to even."""
    floor = tl.floor(x)
    frac = x - floor
    bump = (frac > 0.5) | ((frac == 0.5) & ((floor % 2.0) != 0.0))
    return tl.where(bump, floor + 1.0, floor)





@triton.jit
def _bf16(x):
    """Round an fp32 value the way a bf16 elementwise op would."""
    return x.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _round_half_even(x):
    """torch.round(): round half to even."""
    floor = tl.floor(x)
    frac = x - floor
    bump = (frac > 0.5) | ((frac == 0.5) & ((floor % 2.0) != 0.0))
    return tl.where(bump, floor + 1.0, floor)





@triton.jit
def _bf16(x):
    """Round an fp32 value the way a bf16 elementwise op would."""
    return x.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _round_half_even(x):
    """torch.round(): round half to even."""
    floor = tl.floor(x)
    frac = x - floor
    bump = (frac > 0.5) | ((frac == 0.5) & ((floor % 2.0) != 0.0))
    return tl.where(bump, floor + 1.0, floor)





@triton.jit
def _bf16(x):
    """Round an fp32 value the way a bf16 elementwise op would."""
    return x.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _round_half_even(x):
    """torch.round(): round half to even."""
    floor = tl.floor(x)
    frac = x - floor
    bump = (frac > 0.5) | ((frac == 0.5) & ((floor % 2.0) != 0.0))
    return tl.where(bump, floor + 1.0, floor)





@triton.jit
def _bf16(x):
    """Round an fp32 value the way a bf16 elementwise op would."""
    return x.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _round_half_even(x):
    """torch.round(): round half to even."""
    floor = tl.floor(x)
    frac = x - floor
    bump = (frac > 0.5) | ((frac == 0.5) & ((floor % 2.0) != 0.0))
    return tl.where(bump, floor + 1.0, floor)





@triton.jit
def _bf16(x):
    """Round an fp32 value the way a bf16 elementwise op would."""
    return x.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _round_half_even(x):
    """torch.round(): round half to even."""
    floor = tl.floor(x)
    frac = x - floor
    bump = (frac > 0.5) | ((frac == 0.5) & ((floor % 2.0) != 0.0))
    return tl.where(bump, floor + 1.0, floor)


@triton.jit
def _hif4_qdq_kernel(
    x_ptr,
    out_ptr,
    n_groups,
    BLOCK_G: tl.constexpr,
):
    """One program handles ``BLOCK_G`` independent 64-value groups.

    Mirrors ``_quantize_hif4_kernel``: per-64 max, E6M2 scale rounding, the
    two power-of-two levels, the 4-bit mantissa rounding, and the final
    sign/scale product.  Every place the reference rounds to bf16 is rounded
    here too, so results stay bit-identical.
    """
    gid = tl.program_id(0) * BLOCK_G + tl.arange(0, BLOCK_G)
    gmask = gid < n_groups
    cols = tl.arange(0, 64)
    ptr = x_ptr + gid[:, None] * 64 + cols[None, :]
    x = tl.load(ptr, mask=gmask[:, None], other=0.0).to(tl.float32)

    x_abs = tl.abs(x)
    sign = tl.where(x < 0.0, -1.0, tl.where(x > 0.0, 1.0, 0.0))

    xa = tl.reshape(x_abs, [BLOCK_G, 8, 2, 4])
    sg = tl.reshape(sign, [BLOCK_G, 8, 2, 4])
    m3 = tl.max(xa, axis=3)              # [G, 8, 2] per 4 values
    m2 = tl.max(m3, axis=2)             # [G, 8]    per 8 values
    m1 = tl.max(m2, axis=1)             # [G]       per 64 values

    # bf16(1/7); constant-folded casts keep the fp32 literal, so inline
    # the already-rounded value.
    div7 = tl.full((1,), 0.142578125, tl.float32)
    sf = _bf16(m1 * div7)               # bf16 product, as in the reference
    sf = tl.maximum(sf, 3.552713678800501e-15)  # 2**-48

    e_sf = tl.floor(tl.log2(sf))
    mant_sf = sf / tl.exp2(e_sf) * 128.0
    sf = _round_half_even(mant_sf) / 128.0 * tl.exp2(e_sf)
    # Second stage: the E6M2 factor keeps only a 2-bit mantissa.
    e_sf2 = tl.floor(tl.log2(sf))
    sf = _round_half_even(sf * tl.exp2(2.0 - e_sf2)) * tl.exp2(e_sf2 - 2.0)

    rec_sf = _bf16(1.0 / sf)

    lv2 = _bf16(m2 * rec_sf[:, None])
    lv2 = tl.where(tl.minimum(tl.maximum(lv2, 0.0), 4.0) >= 4.0, 2.0, 1.0)
    lv3 = _bf16(_bf16(m3 * rec_sf[:, None, None]) / lv2[:, :, None])
    lv3 = tl.where(tl.minimum(tl.maximum(lv3, 0.0), 2.0) >= 2.0, 2.0, 1.0)

    lv2_b = lv2[:, :, None, None]
    lv3_b = lv3[:, :, :, None]
    val = _bf16(xa / lv2_b)
    val = _bf16(val / lv3_b)
    val = _bf16(val * rec_sf[:, None, None, None])
    val = _bf16(val * 4.0 + 0.5)
    val = tl.floor(val) * 0.25
    val = _bf16(val)
    val = tl.minimum(val, 1.75)  # 2 - 2**(1 - man_bits), man_bits=3

    y = _bf16(sg * val)
    y = _bf16(y * lv2_b)
    y = _bf16(y * lv3_b)
    y = y * sf[:, None, None, None]     # bf16 * fp32 -> fp32
    flat = tl.reshape(y, [BLOCK_G, 64])
    tl.store(out_ptr + gid[:, None] * 64 + cols[None, :], flat.to(tl.bfloat16), mask=gmask[:, None])


def quant_dequant_hif4_triton(x: torch.Tensor, block_g: int = 16) -> torch.Tensor:
    """Serving-time replacement for ``quant_dequant_hif4`` on contiguous NPU input."""
    shape = x.shape
    last = shape[-1]
    if last % 64:
        raise ValueError(f"HiF4 pseudo quantization needs a multiple of 64, got {last}")
    flat = x.reshape(-1, last)
    out = torch.empty_like(flat)
    n_groups = flat.numel() // 64
    _hif4_qdq_kernel[(triton.cdiv(n_groups, block_g),)](
        flat,
        out,
        n_groups,
        BLOCK_G=block_g,
        enable_fp_fusion=False,
    )
    return out.view(shape)
