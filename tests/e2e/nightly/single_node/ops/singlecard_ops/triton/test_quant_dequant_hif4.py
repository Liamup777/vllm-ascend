# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.quantization.hif4 import quant_dequant_hif4
from vllm_ascend.utils import AscendDeviceType, get_ascend_device_type

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Requires Ascend A5")


@pytest.mark.parametrize("shape", [(1, 32, 128), (17, 128), (976, 32, 128), (977, 32, 128), (0, 128)])
@pytest.mark.parametrize("modelslim_precision", [False, True])
def test_indexer_qdq_matches_eager(shape, modelslim_precision):
    x = torch.randn(shape, generator=torch.Generator().manual_seed(42), dtype=torch.bfloat16)
    x[..., :64] = 0
    x = x.npu()
    for value in (x, x[..., ::2]):
        actual = quant_dequant_hif4(value, modelslim_precision=modelslim_precision)
        expected = quant_dequant_hif4(value.cpu(), modelslim_precision=modelslim_precision)
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


def test_modelslim_subblock_threshold():
    x = torch.zeros(128, dtype=torch.bfloat16, device="npu")
    x[0], x[48], x[49], x[52] = 6.0, 3.5, 1.1171875, 3.90625
    # The level-3 decision compares 1.99609375 to 2 in FP32.
    assert quant_dequant_hif4(x, modelslim_precision=True)[49].item() == 1.3125
    assert quant_dequant_hif4(x)[49].item() == 0.875
