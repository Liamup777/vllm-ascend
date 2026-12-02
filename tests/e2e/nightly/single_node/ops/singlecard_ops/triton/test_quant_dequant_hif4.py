# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.quantization.hif4 import quant_dequant_hif4
from vllm_ascend.utils import AscendDeviceType, get_ascend_device_type

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Requires Ascend A5")


@pytest.mark.parametrize("shape", [(1, 32, 128), (17, 128), (976, 32, 128), (977, 32, 128), (0, 128)])
def test_indexer_qdq_matches_eager(shape):
    x = torch.randn(shape, generator=torch.Generator().manual_seed(42), dtype=torch.bfloat16)
    x[..., :64] = 0
    x = x.npu()
    for value in (x, x[..., ::2]):
        torch.testing.assert_close(quant_dequant_hif4(value).cpu(), quant_dequant_hif4(value.cpu()), rtol=0, atol=0)
