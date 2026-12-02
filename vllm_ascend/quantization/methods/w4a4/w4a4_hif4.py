# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright (c) 2025 Huawei Technologies Co., Ltd.

import torch
import torch_npu
from vllm.logger import init_logger

from vllm_ascend.ascend_forward_context import _EXTRA_CTX
from vllm_ascend.ops.fused_moe.dataclass.fused_experts import build_fused_experts_input
from vllm_ascend.ops.fused_moe.dataclass.moe_mlp import MoEMlpComputeInput
from vllm_ascend.ops.triton.hif4_dequant import dequantize_hif4_active
from vllm_ascend.quantization.hif4 import _HIF4_BLOCK_SIZE, convert_hif4_scale_layout, quant_dequant_hif4

from ..base import AscendMoEScheme, QuantType

logger = init_logger(__name__)


def _expert_linear(
    mlp_input: MoEMlpComputeInput, x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    """Decode active HiF4 experts and dispatch one BF16 grouped matmul."""
    if x.shape[0] == 0:
        return x.new_empty((0, weight.shape[1]))

    groups = mlp_input.group_list
    decoded = dequantize_hif4_active(weight, scale, groups, mlp_input.group_list_type).to(x.dtype)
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

    @staticmethod
    def wrap_scale_weight_loader(weight_loader):
        # Repack each incoming shard exactly once, including on partial reload.
        # Delegate EP ownership, TP slicing and the success flag to vLLM.
        def load_scale(param, loaded_weight, *args, **kwargs):
            return weight_loader(param, convert_hif4_scale_layout(loaded_weight), *args, **kwargs)

        return load_scale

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
