# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.ops.triton.hif4_dequant import dequantize_hif4_active
from vllm_ascend.quantization.hif4 import convert_hif4_scale_layout, quant_dequant_hif4
from vllm_ascend.utils import AscendDeviceType, get_ascend_device_type

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Requires Ascend A5")


@pytest.mark.parametrize("group_type,groups", [(0, [2, 2, 3]), (1, [2, 0, 1])])
def test_device_scale_and_active_experts(group_type, groups):
    # Ea=1, one Eb bit (first 8 values), one Ec bit (second group of 4).
    words = torch.full((3, 3, 2), 0x000201C0, dtype=torch.int32)
    scales = convert_hif4_scale_layout(words.view(torch.float32)).npu()
    packed = torch.full((3, 3, 64), 0xC4, dtype=torch.uint8, device="npu")
    result = dequantize_hif4_active(packed, scales, torch.tensor(groups, device="npu"), group_type)
    expected = torch.tensor([1, -1] * 32, dtype=torch.bfloat16)
    expected[:8] *= 2
    expected[4:8] *= 2
    for expert in (0, 2):
        torch.testing.assert_close(result[expert].cpu(), expected.repeat(2).expand(3, -1), rtol=0, atol=0)


@pytest.mark.parametrize("shape", [(13, 128), (1, 32, 128), (977, 32, 128)])
def test_qdq_dispatch_matches_reference(shape):
    x = torch.randn(shape, generator=torch.Generator().manual_seed(42), dtype=torch.bfloat16)
    x[..., :64] = 0
    y = x.npu()
    # A strided view selects the torch path on the same NPU.
    eager = torch.stack((y, y), dim=-1)[..., 0]
    torch.testing.assert_close(quant_dequant_hif4(y), quant_dequant_hif4(eager), rtol=0, atol=0)
