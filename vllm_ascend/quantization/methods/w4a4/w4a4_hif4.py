# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
import torch.nn.functional as F
import torch_npu
from vllm.logger import init_logger

from vllm_ascend.ascend_forward_context import _EXTRA_CTX, MoECommType
from vllm_ascend.ops.fused_moe.dataclass.fused_experts import build_fused_experts_input
from vllm_ascend.ops.fused_moe.dataclass.moe_mlp import MoEMlpComputeInput
from vllm_ascend.ops.triton.dequantize_hif4_weight import dequantize_active_hif4

from ..base import AscendLinearScheme, AscendMoEScheme, QuantType
from ..registry import register_scheme

logger = init_logger(__name__)

HIF4_BLOCK_SIZE = 64
MXFP8_BLOCK_SIZE = 32


def dequantize_hif4_weight(
    packed_weight: torch.Tensor, packed_scale: torch.Tensor, dtype: torch.dtype = torch.bfloat16
) -> torch.Tensor:
    """Decode the AscendV1 HiF4 checkpoint format along the input dimension."""
    codes = torch.stack((packed_weight & 15, packed_weight >> 4), dim=-1).flatten(-2)
    magnitudes = (codes & 7).float() * 0.25
    values = torch.where(codes & 8 != 0, -magnitudes, magnitudes).unflatten(-1, (-1, 8, 2, 4))

    # AscendV1 stores the bytes in the order Ea, Eb, Ec-low, Ec-high.
    scale_words = packed_scale.view(torch.int32)
    ea = scale_words & 255
    factor = (1 + (ea & 3).float() * 0.25) * torch.exp2((ea >> 2).float() - 48)
    scale_words = scale_words.unsqueeze(-1)
    eb_masks = 1 << (torch.arange(8, device=packed_scale.device, dtype=torch.int32) + 8)
    ec_masks = 1 << (torch.arange(16, device=packed_scale.device, dtype=torch.int32) + 16)
    eb = (1 + scale_words.bitwise_and(eb_masks).ne(0).int())[..., None, None]
    ec = (1 + scale_words.bitwise_and(ec_masks).ne(0).int()).unflatten(-1, (8, 2)).unsqueeze(-1)
    return (values * ec * eb * factor[..., None, None, None]).flatten(-4).to(dtype)


def fake_quantize_hif4(x: torch.Tensor) -> torch.Tensor:
    """Apply the ModelSlim MinMax HiF4 round trip with FP32 intermediates."""
    padding = (-x.shape[-1]) % HIF4_BLOCK_SIZE
    values = F.pad(x.float(), (0, padding)).unflatten(-1, (-1, 8, 2, 4))
    magnitude = values.abs()
    max_ec = magnitude.amax(dim=-1, keepdim=True)
    max_eb = max_ec.amax(dim=-2, keepdim=True)
    max_ea = max_eb.amax(dim=-3, keepdim=True)

    reciprocal_range = torch.full_like(max_ea, 1 / 7, dtype=torch.bfloat16).float()
    ea = (max_ea * reciprocal_range).to(torch.bfloat16).float().clamp(2.0**-48, 49152)
    exponent = ea.log2().floor()
    ea = (ea * torch.exp2(7 - exponent)).round() * torch.exp2(exponent - 7)
    exponent = ea.log2().floor()
    ea = (ea * torch.exp2(2 - exponent)).round() * torch.exp2(exponent - 2)

    reciprocal_ea = ea.reciprocal().to(torch.bfloat16).float()
    eb = torch.exp2((max_eb.mul(reciprocal_ea).clamp(0, 4) * 0.25).floor())
    ec = torch.exp2(((max_ec * reciprocal_ea / eb).clamp(0, 2) * 0.5).floor())
    mantissa = ((magnitude / eb / ec * reciprocal_ea * 4 + 0.5).floor() * 0.25).clamp_max(1.75)
    reconstructed = values.sign() * mantissa * ec * eb * ea
    return reconstructed.flatten(-4)[..., : x.shape[-1]].to(x.dtype)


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


@register_scheme("W4A4_HIFP4", "moe")
class AscendHiF4SimulatedMoEMethod(AscendMoEScheme):
    """Packed HiF4 weights with reference HiF4 rounding on an A5 device."""

    group_size = HIF4_BLOCK_SIZE
    simulate_dispatch = staticmethod(fake_quantize_hif4)
    simulate_combine = staticmethod(fake_quantize_hif4)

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
                num_experts, 2 * intermediate, hidden_sizes // HIF4_BLOCK_SIZE, dtype=torch.float32
            ),
            "w2_weight_scale": torch.empty(
                num_experts, hidden_sizes, intermediate // HIF4_BLOCK_SIZE, dtype=torch.float32
            ),
        }

    def apply(self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input):
        # The all-gather path rounds its inputs before the collective.
        if _EXTRA_CTX.moe_comm_type != MoECommType.ALLGATHER:
            x = self.simulate_dispatch(x)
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
        return _expert_linear(
            mlp_compute_input, mlp_compute_input.hidden_states, layer.w13_weight, layer.w13_weight_scale
        )

    def apply_act_quant(self, mlp_compute_input, hidden_states):
        return fake_quantize_hif4(hidden_states), None

    def apply_gmm2(self, mlp_compute_input, hidden_states, act_out_scale):
        layer = mlp_compute_input.layer
        return _expert_linear(mlp_compute_input, hidden_states, layer.w2_weight, layer.w2_weight_scale)


@register_scheme("W4A8_HIFP4_MXFP8", "linear")
class AscendHiF4MXFP8SimulatedLinearMethod(AscendLinearScheme):
    """HiF4 shared-expert linear with MXFP8 activation rounding."""

    def get_weight(self, input_size, output_size, params_dtype):
        logger.info_once("HiF4 simulation uses packed shared-expert weights and MXFP8-rounded activations")
        return {
            "weight": torch.empty(output_size, input_size // 2, dtype=torch.uint8),
            "_packed_dim": 1,
            "_packed_factor": 2,
        }

    def get_pergroup_param(self, input_size, output_size, params_dtype, layer_type=None):
        return {
            "weight_scale": torch.empty(output_size, input_size // HIF4_BLOCK_SIZE, dtype=torch.float32),
            "_input_dim": 1,
            "_packed_dim": 1,
            "_packed_factor": HIF4_BLOCK_SIZE,
        }

    def apply(self, layer, x, bias=None, tp_rank=0):
        if x.numel() == 0:
            return x.new_empty((*x.shape[:-1], layer.weight.shape[0]))
        flattened = x.reshape(-1, x.shape[-1])
        quantized, scale = torch_npu.npu_dynamic_mx_quant(flattened, dst_type=torch.float8_e4m3fn)
        groups = flattened.shape[-1] // MXFP8_BLOCK_SIZE
        exponents = scale.view(torch.uint8).reshape(flattened.shape[0], -1)[:, :groups].float() - 127
        reconstructed = quantized.float().unflatten(-1, (-1, MXFP8_BLOCK_SIZE)) * torch.exp2(exponents).unsqueeze(-1)
        activation = reconstructed.reshape(x.shape).to(x.dtype)
        weight = dequantize_hif4_weight(layer.weight, layer.weight_scale, x.dtype)
        return F.linear(activation, weight, bias)
