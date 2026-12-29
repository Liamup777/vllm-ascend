# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Single-card NPU precision tests for Ascend EPLB ``copy_rows``."""

from unittest.mock import patch

import pytest
import torch
import torch_npu

from vllm_ascend.device.hardware_profile import WeightFormat, get_current_hardware_profile
from vllm_ascend.distributed.eplb import copy_rows
from vllm_ascend.distributed.eplb.copy_rows import build_row_copy_plan, npu_copy_rows
from vllm_ascend.ops.fused_moe.routed_experts import EplbExpertTensorList
from vllm_ascend.quantization.nz import fp4_packed_nz
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_ND, ACL_FORMAT_FRACTAL_NZ


def _stacked_nd(num_views: int, num_rows: int, shape: tuple[int, ...], dtype: torch.dtype):
    dst = [torch.zeros((num_rows, *shape), dtype=dtype, device="npu") for _ in range(num_views)]
    src = [
        torch.arange(num_rows * shape[0] * shape[1], dtype=torch.int64, device="npu")
        .remainder(127)
        .add(1)
        .to(dtype)
        .reshape(num_rows, *shape)
        for _ in range(num_views)
    ]
    return dst, src


@pytest.fixture
def internal_format_enabled():
    previous = getattr(torch.npu.config, "allow_internal_format", False)
    torch.npu.config.allow_internal_format = True
    yield
    torch.npu.config.allow_internal_format = previous


def _nz_tensor(shape: tuple[int, ...], values: torch.Tensor) -> torch.Tensor:
    return torch_npu.npu_format_cast(values.reshape(shape).contiguous().to("npu"), ACL_FORMAT_FRACTAL_NZ)


@pytest.mark.parametrize("backend", ["triton", "sdma"])
def test_stacked_nd_multi_view_and_duplicate_source_rows(backend):
    dst, src = _stacked_nd(3, 5, (256, 128), torch.bfloat16)
    ref = [d.clone() for d in dst]
    dst_rows = [0, 2, 4]
    src_rows = [3, 1, 3]  # duplicate source row 3 mimics redundant expert copy

    for expected, source in zip(ref, src):
        expected[dst_rows] = source[src_rows]
    npu_copy_rows(dst, dst_rows, src, src_rows, backend=backend)
    torch.npu.synchronize()

    for got, want in zip(dst, ref):
        torch.testing.assert_close(got, want, rtol=0, atol=0)


@pytest.mark.parametrize("backend", ["triton", "sdma"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.uint8])
def test_stacked_aligned_nz_preserves_retained_slots_including_slot_zero(internal_format_enabled, backend, dtype):
    num_rows = 4
    shape = (num_rows, 256, 128)
    dst_nd = torch.zeros(shape, dtype=dtype)
    for row in range(num_rows):
        dst_nd[row].fill_(row + 1)
    src_nd = torch.zeros(shape, dtype=dtype)
    for row in range(num_rows):
        src_nd[row].fill_(row + 20)

    dst = _nz_tensor(shape, dst_nd)
    src = _nz_tensor(shape, src_nd)
    assert int(torch_npu.get_npu_format(dst)) == ACL_FORMAT_FRACTAL_NZ

    plan = build_row_copy_plan([dst], [0, 2], [src], [0, 3])
    assert plan.aligned_src_ptrs
    assert not plan.fallback_views

    npu_copy_rows([dst], [0, 2], [src], [0, 3], backend=backend)
    torch.npu.synchronize()

    expected = dst_nd.clone()
    expected[0].copy_(src_nd[0])
    expected[2].copy_(src_nd[3])
    got_nd = torch_npu.npu_format_cast(dst, ACL_FORMAT_FRACTAL_ND).cpu()
    torch.testing.assert_close(got_nd, expected, rtol=0, atol=0)


@pytest.mark.parametrize("backend", ["triton", "sdma"])
def test_expert_tensor_list_nz_bitwise_matches_serial(internal_format_enabled, backend):
    num_rows = 4
    shape = (256, 128)
    dst = EplbExpertTensorList([_nz_tensor(shape, torch.full(shape, i, dtype=torch.uint8)) for i in range(num_rows)])
    src = EplbExpertTensorList(
        [_nz_tensor(shape, torch.full(shape, i + 10, dtype=torch.uint8)) for i in range(num_rows)]
    )
    npu_copy_rows([dst], [0, 3], [src], [2, 1], backend=backend)
    for tensor, value in zip(dst, [12, 1, 2, 11]):
        got = torch_npu.npu_format_cast(tensor, ACL_FORMAT_FRACTAL_ND).cpu()
        assert torch.equal(got, torch.full_like(got, value))


@pytest.mark.skipif(
    not copy_rows.can_launch_triton_copy_rows()
    or not get_current_hardware_profile().supports_weight_format(WeightFormat.MXFP4),
    reason="Requires Triton and MXFP4",
)
def test_registered_fp4_and_scales_share_one_launch(internal_format_enabled):
    spec = fp4_packed_nz()
    weights = EplbExpertTensorList(
        (spec.cast(torch.randint(256, (1024, 256), dtype=torch.uint8).npu()) for _ in range(3)), spec
    )
    scales = EplbExpertTensorList(torch.randint(256, (128, 64), dtype=torch.uint8).npu() for _ in range(3))
    src = [weights, scales]
    dst = [torch.empty_like(view) for view in src]
    buffer = copy_rows.RegisteredExpertBuffer.bind(src, dst)
    assert isinstance(buffer, copy_rows.RegisteredExpertBuffer)
    with patch.object(copy_rows, "launch_packed_copy_rows", wraps=copy_rows.launch_packed_copy_rows) as launch:
        npu_copy_rows(dst, [2, 0, 1], buffer, [1, 2, 1])
        launch.assert_called_once()
    for target, source in zip(dst, src):
        for got, row in zip(target, [2, 1, 1]):
            actual = torch_npu.npu_format_cast(got, ACL_FORMAT_FRACTAL_ND).cpu()
            expected = torch_npu.npu_format_cast(source[row], ACL_FORMAT_FRACTAL_ND).cpu()
            assert torch.equal(actual, expected)


def test_padded_nz_and_transposed_views_fall_back_safely(internal_format_enabled):
    # 176 is not a multiple of the int8 NZ tile width (32), so physical storage has padding.
    padded_shape = (2, 256, 176)
    padded_dst = _nz_tensor(padded_shape, torch.zeros(padded_shape, dtype=torch.uint8))
    padded_src = _nz_tensor(padded_shape, torch.full(padded_shape, 7, dtype=torch.uint8))
    assert int(torch_npu.get_storage_size(padded_dst)) > padded_dst.numel()

    transposed_dst = torch.zeros(2, 32, 16, dtype=torch.bfloat16, device="npu").transpose(1, 2)
    transposed_src = torch.ones(2, 32, 16, dtype=torch.bfloat16, device="npu").transpose(1, 2)

    plan = build_row_copy_plan([padded_dst, transposed_dst], [0, 1], [padded_src, transposed_src], [0, 1])
    assert not plan.aligned_src_ptrs
    assert len(plan.fallback_views) == 2

    npu_copy_rows([padded_dst, transposed_dst], [0, 1], [padded_src, transposed_src], [0, 1])
    torch.npu.synchronize()

    assert torch.equal(
        torch_npu.npu_format_cast(padded_dst, ACL_FORMAT_FRACTAL_ND).cpu(),
        torch_npu.npu_format_cast(padded_src, ACL_FORMAT_FRACTAL_ND).cpu(),
    )
    torch.testing.assert_close(transposed_dst.cpu(), transposed_src.cpu(), rtol=0, atol=0)


def test_self_copy_warmup_preserves_weights():
    dst, _ = _stacked_nd(2, 3, (128, 64), torch.bfloat16)
    before = [d.clone() for d in dst]

    npu_copy_rows(dst, [0], dst, [0], backend="auto")
    torch.npu.synchronize()

    for got, want in zip(dst, before):
        torch.testing.assert_close(got, want, rtol=0, atol=0)
