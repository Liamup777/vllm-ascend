#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
"""HiF4 (W4A4_HIFP4) pseudo-quantization schemes.

Packed FP4 weights stay resident in their checkpoint format; each forward
dequantizes the routed experts to BF16 and the activation goes through a
HiF4 quantize-dequantize round trip.

The checkpoint stores experts as ``[E, out, in/2]`` while the grouped matmul
consumes ``[E, in, out]``.  Rewriting the packed bytes once at load time to
``[E, in/2, out]`` lets the decode kernel emit rows contiguously, so no
per-step transpose (or its 4.5 GB copy) is needed.  The expert axis stays at
the local expert count and the "does this expert own rows" test happens inside
the kernel, which keeps every ACL graph replay shape-identical.
"""

import os
from typing import Any

import torch
import torch_npu

from vllm_ascend.ops.triton.hif4_dequant import dequantize_hif4_bt, dequantize_hif4_triton
from vllm_ascend.quantization.utils import convert_hif4_scale_layout, quant_dequant_hif4

from ..base import AscendLinearScheme, AscendMoEScheme, QuantType
from ..registry import register_scheme

_HIF4_GROUP_SIZE = 64
# ``active`` decodes only experts that own rows; ``full`` decodes every expert.
_HIF4_MODE = os.environ.get("HIF4_MODE", "active")
# Dense checkpoints (Qwen3-32B and friends) dequantize every weight on every
# forward, which dominates step time.  ``HIF4_LINEAR_CACHE=1`` pays that cost
# once at load time and keeps the BF16 result resident instead.
_HIF4_LINEAR_CACHE = os.environ.get("HIF4_LINEAR_CACHE", "0") == "1"


@register_scheme("W4A4_HIFP4", "linear")
class AscendW4A4HiFPDynamicLinearMethod(AscendLinearScheme):
    """Linear method for W4A4_HIFP4 packed checkpoints."""

    model_dtype = None

    def __init__(self):
        self.group_size = _HIF4_GROUP_SIZE

    def get_weight(self, input_size: int, output_size: int, params_dtype: torch.dtype) -> dict[str, Any]:
        return {"weight": torch.empty(output_size, input_size // 2, dtype=torch.uint8)}

    def get_pergroup_param(
        self, input_size: int, output_size: int, params_dtype: torch.dtype, layer_type: str | None = None
    ) -> dict[str, Any]:
        return {"weight_scale": torch.empty(output_size, input_size // self.group_size, dtype=torch.float32)}

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
        tp_rank: int | None = 0,
    ) -> torch.Tensor:
        original_shape = x.shape
        output_dtype = x.dtype
        if x.dim() > 2:
            x = x.reshape(-1, x.shape[-1])
        x_q = quant_dequant_hif4(x)
        if getattr(layer, "_hif4_dense_cached", False):
            # Cached at load time in [out, in] BF16 (see process_weights_after_loading).
            output = torch.nn.functional.linear(x_q, layer.weight)
        else:
            weight = dequantize_hif4_triton(layer.weight, layer.weight_scale).transpose(0, 1)
            output = torch.mm(x_q, weight)
        if bias is not None:
            output = output + bias.to(output.dtype)
        if len(original_shape) > 2:
            output = output.view(*original_shape[:-1], -1)
        return output.to(output_dtype)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        # Packed weights and scales stay in checkpoint layout; decoding
        # happens per forward call so memory stays at the packed footprint.
        # The only rewrite is the one-off scale-word repack for checkpoints
        # written by MindStudio-ModelSlim_HIF4 (HIF4_SCALE_LAYOUT=device).
        layer.weight_scale.data = convert_hif4_scale_layout(layer.weight_scale.data)
        if not _HIF4_LINEAR_CACHE or getattr(layer, "_hif4_dense_cached", False):
            return
        # Dense models would otherwise dequantize the whole weight on every
        # forward (Qwen3-32B: ~0.4 s per decode step).  Materialise it once.
        # The parameter keeps the [out, in] layout the kernel writes, so no
        # transpose copy is needed; apply() consumes it via F.linear.
        dense = dequantize_hif4_triton(layer.weight.data, layer.weight_scale.data)
        layer.weight = torch.nn.Parameter(dense, requires_grad=False)
        layer.weight_scale = None
        layer._hif4_dense_cached = True


@register_scheme("W4A4_HIFP4", "moe")
class AscendW4A4HiFPDynamicFusedMoEMethod(AscendMoEScheme):
    """FusedMoE method for W4A4_HIFP4 packed experts."""

    model_dtype = None
    quant_type: QuantType = QuantType.NONE

    def __init__(self):
        self.group_size = _HIF4_GROUP_SIZE
        self.dynamic_eplb = False
        self._lora_routing = None

    @staticmethod
    def get_weight(
        num_experts: int, intermediate_size_per_partition: int, hidden_sizes: int, params_dtype: torch.dtype
    ) -> dict[str, Any]:
        return {
            "w13_weight": torch.empty(
                num_experts, 2 * intermediate_size_per_partition, hidden_sizes // 2, dtype=torch.uint8
            ),
            "w2_weight": torch.empty(
                num_experts, hidden_sizes, intermediate_size_per_partition // 2, dtype=torch.uint8
            ),
        }

    def get_dynamic_quant_param(
        self, num_experts: int, intermediate_size_per_partition: int, hidden_sizes: int, params_dtype: torch.dtype
    ) -> dict[str, Any]:
        return {
            "w13_weight_scale": torch.empty(
                num_experts,
                2 * intermediate_size_per_partition,
                hidden_sizes // self.group_size,
                dtype=torch.float32,
            ),
            "w2_weight_scale": torch.empty(
                num_experts,
                hidden_sizes,
                intermediate_size_per_partition // self.group_size,
                dtype=torch.float32,
            ),
        }

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        """Rewrite packed experts from ``[E, out, in/2]`` to ``[E, in/2, out]``.

        One-off cost at load: a straight permute of the packed bytes and the
        scale words (no dequantization, no extra resident memory).  Afterwards
        every decoded row is contiguous, so the per-step kernel writes the
        grouped-matmul layout directly.
        """
        if getattr(layer, "_hif4_byte_major", False):
            return
        layer.w13_weight.data = layer.w13_weight.data.permute(0, 2, 1).contiguous()
        layer.w2_weight.data = layer.w2_weight.data.permute(0, 2, 1).contiguous()
        # Normalise the checkerboard side first: checkpoints from
        # MindStudio-ModelSlim_HIF4 >= 10056b09 store the scale word in the
        # device byte order, while the decode kernels read the legacy order.
        layer.w13_weight_scale.data = convert_hif4_scale_layout(
            layer.w13_weight_scale.data.permute(0, 2, 1).contiguous()
        )
        layer.w2_weight_scale.data = convert_hif4_scale_layout(
            layer.w2_weight_scale.data.permute(0, 2, 1).contiguous()
        )
        layer._hif4_byte_major = True

    def get_eplb_weight_views(self, layer: torch.nn.Module) -> list[torch.Tensor]:
        return []

    def supports_fused_activation(self, activation) -> bool:
        return False

    def _dequant(self, mlp_compute_input, packed, scale):
        """Return BF16 ``[E, in, out]`` weights for one expert projection."""
        if _HIF4_MODE == "full":
            return dequantize_hif4_bt(packed, scale)
        return dequantize_hif4_bt(
            packed, scale, mlp_compute_input.group_list, mlp_compute_input.group_list_type
        )

    def _w13(self, mlp_compute_input) -> torch.Tensor:
        layer = mlp_compute_input.layer
        weight = self._dequant(mlp_compute_input, layer.w13_weight, layer.w13_weight_scale)
        if mlp_compute_input.need_trans:
            weight = weight.transpose(1, 2).contiguous()
        return weight

    def _w2(self, mlp_compute_input) -> torch.Tensor:
        layer = mlp_compute_input.layer
        weight = self._dequant(mlp_compute_input, layer.w2_weight, layer.w2_weight_scale)
        if mlp_compute_input.need_trans:
            weight = weight.transpose(1, 2).contiguous()
        return weight

    @staticmethod
    def _grouped_matmul(x, weight, group_list, group_list_type, out_features) -> torch.Tensor:
        if group_list is not None and group_list.numel() == 0:
            return x.new_zeros((0, out_features))
        return torch_npu.npu_grouped_matmul(
            x=[x],
            weight=[weight],
            split_item=2,
            group_list_type=group_list_type,
            group_type=0,
            group_list=group_list,
        )[0]

    def apply_gmm1(self, mlp_compute_input) -> torch.Tensor:
        layer = mlp_compute_input.layer
        assert layer is not None
        w1 = self._w13(mlp_compute_input)
        hidden_states = quant_dequant_hif4(mlp_compute_input.hidden_states)
        self._lora_routing = None
        return self._grouped_matmul(
            hidden_states,
            w1,
            mlp_compute_input.group_list,
            mlp_compute_input.group_list_type,
            layer.w13_weight.shape[2],
        )

    def apply_act_quant(self, mlp_compute_input, hidden_states: torch.Tensor):
        if mlp_compute_input.topk_scales is not None:
            hidden_states = hidden_states * mlp_compute_input.topk_scales
        return hidden_states, None

    def apply_gmm2(self, mlp_compute_input, hidden_states, act_out_scale):
        layer = mlp_compute_input.layer
        assert layer is not None
        w2 = self._w2(mlp_compute_input)
        return self._grouped_matmul(
            hidden_states,
            w2,
            mlp_compute_input.group_list,
            mlp_compute_input.group_list_type,
            layer.w2_weight.shape[2],
        )

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: Any | None,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor:
        from vllm_ascend.ascend_forward_context import _EXTRA_CTX
        from vllm_ascend.ops.fused_moe.dataclass.fused_experts import build_fused_experts_input

        topk_ids = topk_ids.to(torch.int32)
        activation = getattr(layer, "activation", "silu")
        moe_comm_method = _EXTRA_CTX.moe_comm_method
        return moe_comm_method.fused_experts(
            fused_experts_input=build_fused_experts_input(
                hidden_states=x,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                layer=layer,
                quant_type=QuantType.NONE,
                dynamic_eplb=self.dynamic_eplb,
                expert_map=layer.ascend_expert_map,
                global_redundant_expert_num=layer.global_redundant_expert_num,
                mc2_mask=layer.ascend_mc2_mask,
                apply_router_weight_on_input=layer.apply_router_weight_on_input,
                pertoken_scale=layer.ascend_pertoken_scale,
                activation=activation,
            ),
            quant_method=self,
        )
