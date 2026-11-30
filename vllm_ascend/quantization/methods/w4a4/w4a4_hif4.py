# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright (c) 2025 Huawei Technologies Co., Ltd.

import torch
import torch_npu
from vllm.logger import init_logger

from vllm_ascend.ascend_forward_context import _EXTRA_CTX
from vllm_ascend.ops.fused_moe.dataclass.fused_experts import build_fused_experts_input
from vllm_ascend.ops.fused_moe.dataclass.moe_mlp import MoEMlpComputeInput
from vllm_ascend.ops.triton.dequantize_hif4_weight import dequantize_active_hif4

from ..base import AscendMoEScheme, QuantType

logger = init_logger(__name__)

_HIF4_BLOCK_SIZE = 64
_HIF4_SCALE_MIN_EXP = -48


# From Ascend-Quant/vllm-ascend Qwen235B, commit 671678d970ad21f9e7dad9b624c64a3f19d65522.
def quant_dequant_hif4(x: torch.Tensor, quant_type: str = "hifx4", axe: int = -1) -> torch.Tensor:
    """Simulate a HiF4 quantize-dequantize round trip along ``axe``.

    HiF4 uses one three-level scale hierarchy per 64 values. The selected
    dimension is padded to a complete group for quantization and cropped back
    afterwards. Padding is deliberately handled here rather than in the core
    kernel, which keeps the kernel layout simple and supports non-multiple
    attention head sizes.
    """
    del quant_type  # Kept for compatibility with existing callers.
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
    x_last = x.movedim(axis, -1) if axis != x.ndim - 1 else x
    padding = (-original_size) % _HIF4_BLOCK_SIZE
    if padding:
        pad_shape = (*x_last.shape[:-1], padding)
        x_last = torch.cat((x_last, x_last.new_zeros(pad_shape)), dim=-1)

    qdq_out = _quantize_hif4_kernel(x_last, -1)[..., :original_size]
    if axis != x.ndim - 1:
        qdq_out = qdq_out.movedim(-1, axis)
    return qdq_out.to(x.dtype)

def _quantize_hif4_kernel(x: torch.Tensor, qdim: int):
    if x.shape[qdim] % _HIF4_BLOCK_SIZE != 0:
        raise ValueError(f"HiF4 quantization dimension must be divisible by {_HIF4_BLOCK_SIZE}, got {x.shape[qdim]}")
    x = x.unflatten(qdim, (-1, 8, 2, 4))  # head_size -> [16, 8, 2, 4] for 1024
    man_bits = 3
    x_unsigned = torch.abs(x)
    sign = torch.sign(x)

    # Three-level max: innermost 4 / middle 8 / outer 64 channels
    max_lv3 = torch.max(x_unsigned, dim=qdim, keepdim=True)[0]
    max_lv2 = torch.max(max_lv3, dim=qdim - 1, keepdim=True)[0]
    max_lv1 = torch.max(max_lv2, dim=qdim - 2, keepdim=True)[0]

    # div7 = 1/7: allows L2/L3 to each shrink by up to 2x so the largest
    # value lands in [0, 2) after all scaling, ready for mantissa quant.
    div7 = torch.ones_like(max_lv1) / 7.0
    div7 = div7.to(torch.bfloat16).to(x.dtype)
    # Keep scale arithmetic in FP32. In float16, the E6M2 rounding expression
    # can otherwise overflow at exp2(16), even when the final scale is valid.
    scale_factor = (max_lv1 * div7).float()  # base scale
    # A zero block otherwise produces log2(0), followed by inf * 0 and NaN.
    # E6M2 uses exponent bias 48 in the HiF4 checkpoint format. Float16 cannot
    # represent 2**-48, so use its smallest normal value as a safe fallback.
    min_scale = max(2.0**_HIF4_SCALE_MIN_EXP, torch.finfo(x.dtype).tiny)
    scale_factor = scale_factor.clamp_min(min_scale)

    # round scale_factor to bf16 mantissa (simulate HW behavior)
    e_sf = torch.floor(torch.log2(scale_factor))
    mant_sf = scale_factor / 2**e_sf * 2**7
    scale_factor = torch.round(mant_sf) / 2**7 * 2**e_sf

    # round scale_factor to e6m2 (8-bit: 1 sign, 6 exp, 2 mant)
    e_sf = torch.floor(torch.log2(scale_factor))
    scale_factor = torch.round(scale_factor * torch.exp2(2 - e_sf)) * torch.exp2(e_sf - 2)

    # per-sub-block dynamic shift
    rec_sf = (1.0 / scale_factor).to(torch.bfloat16).to(x.dtype)
    # L2 sub-block: scale_lv2 = 2 if max_lv2 >= 4*scale_factor else 1
    scale_lv2 = max_lv2 * rec_sf
    scale_lv2 = torch.exp2((scale_lv2.clip(0, 4) / 4).floor())
    # L3 sub-block: scale_lv3 = 2 if max_lv3 >= 2*scale_factor else 1
    scale_lv3 = torch.exp2(((max_lv3 * rec_sf / scale_lv2).clip(0, 2) / 2).floor())

    # mantissa quant (3-bit)
    mant = x_unsigned / scale_lv2 / scale_lv3 * rec_sf
    mant = torch.floor(mant * 2 ** (man_bits - 1) + 0.5) / 2 ** (man_bits - 1)
    upper_bound = 2 - 2 ** (-man_bits + 1)
    mant = torch.clamp_max(mant, max=upper_bound)

    # dequant: sign * mant * three-level scale (S1E2M1 carries sign)
    out = sign * mant * scale_lv2 * scale_lv3 * scale_factor
    out = out.flatten(qdim - 3, qdim)

    return out


def _expert_linear(
    mlp_input: MoEMlpComputeInput, x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    """Decode active HiF4 experts and dispatch one BF16 grouped matmul."""
    if x.shape[0] == 0:
        return x.new_empty((0, weight.shape[1]))

    groups = mlp_input.group_list
    decoded = dequantize_active_hif4(weight, scale, groups, mlp_input.group_list_type, x.dtype)
    output = torch_npu.npu_grouped_matmul(
        x=[x],
        weight=[decoded.transpose(1, 2)],
        split_item=2,
        group_type=0,
        group_list_type=mlp_input.group_list_type,
        group_list=groups,
    )[0]
    # Routing may retain padded rows outside the final expert's segment.
    # GroupedMatmul leaves these rows unwritten. Match the zero-filled
    # reference output using a device-side mask.
    valid_rows = groups.sum() if mlp_input.group_list_type == 1 else groups[-1]
    padding = torch.arange(x.shape[0], device=x.device) >= valid_rows
    return output.masked_fill_(padding.unsqueeze(1), 0)


class AscendHiF4RoutedExpertMethod(AscendMoEScheme):
    """Packed HiF4 weights with reference HiF4 rounding on an A5 device."""

    group_size = _HIF4_BLOCK_SIZE

    def get_weight(self, num_experts, intermediate_size_per_partition, hidden_sizes, params_dtype):
        logger.info_once("HiF4 simulation uses packed routed-expert weights and HiF4-rounded activations")
        intermediate = intermediate_size_per_partition
        return {
            "w13_weight": torch.empty(num_experts, 2 * intermediate, hidden_sizes // 2, dtype=torch.uint8),
            "w2_weight": torch.empty(num_experts, hidden_sizes, intermediate // 2, dtype=torch.uint8),
        }

    def get_dynamic_quant_param(self, num_experts, intermediate_size_per_partition, hidden_sizes, params_dtype):
        intermediate = intermediate_size_per_partition
        return {
            "w13_weight_scale": torch.empty(
                num_experts, 2 * intermediate, hidden_sizes // _HIF4_BLOCK_SIZE, dtype=torch.float32
            ),
            "w2_weight_scale": torch.empty(
                num_experts, hidden_sizes, intermediate // _HIF4_BLOCK_SIZE, dtype=torch.float32
            ),
        }

    def apply(self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input):
        return _EXTRA_CTX.moe_comm_method.fused_experts(
            fused_experts_input=build_fused_experts_input(
                hidden_states=x,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                layer=layer,
                quant_type=QuantType.NONE,
                dynamic_eplb=False,
                expert_map=layer.ascend_expert_map,
                global_redundant_expert_num=layer.global_redundant_expert_num,
                mc2_mask=layer.ascend_mc2_mask,
                apply_router_weight_on_input=layer.apply_router_weight_on_input,
                activation=layer.activation,
            ),
            quant_method=self,
        )

    def apply_gmm1(self, mlp_compute_input):
        layer = mlp_compute_input.layer
        hidden_states = quant_dequant_hif4(mlp_compute_input.hidden_states)
        return _expert_linear(mlp_compute_input, hidden_states, layer.w13_weight, layer.w13_weight_scale)

    def apply_act_quant(self, mlp_compute_input, hidden_states):
        return quant_dequant_hif4(hidden_states), None

    def apply_gmm2(self, mlp_compute_input, hidden_states, act_out_scale):
        layer = mlp_compute_input.layer
        return _expert_linear(mlp_compute_input, hidden_states, layer.w2_weight, layer.w2_weight_scale)
