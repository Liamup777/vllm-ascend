# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
from torch import nn
from vllm.model_executor.layers.linear import ReplicatedLinear


def get_modelslim_description(quant_config, prefix: str, leaf: str) -> str | None:
    descriptions = getattr(quant_config, "quant_description", None)
    if descriptions is None:
        return None
    checkpoint_prefix = quant_config.quant_prefix_mapper("deepseek_v41", prefix)
    return descriptions.get(f"{checkpoint_prefix}.{leaf}")


def make_projection(input_size, output_size, *, dtype, quant_config, prefix) -> nn.Module:
    if get_modelslim_description(quant_config, prefix, "weight") == "W8A8_MXFP8":
        return ReplicatedLinear(
            input_size,
            output_size,
            bias=False,
            quant_config=quant_config,
            prefix=prefix,
            return_bias=False,
        )
    return nn.Linear(input_size, output_size, bias=False, dtype=dtype)


def apply_projection(projection: nn.Module, x: torch.Tensor) -> torch.Tensor:
    if isinstance(projection, ReplicatedLinear):
        return projection(x.to(torch.bfloat16)).to(x.dtype)
    return projection(x)
