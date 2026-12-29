# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Verify the NPU batch D2D copy used by the EPLB workspace commit."""

import pytest
import torch
import torch_npu  # noqa: F401
import vllm_ascend.vllm_ascend_C  # type: ignore[import-untyped]  # noqa: F401  (registers swap_blocks_batch)

from vllm_ascend.device.hardware_profile import WeightFormat, get_current_hardware_profile
from vllm_ascend.distributed.eplb.workspace_copy import RegisteredWorkspaceCopy, copy_rows_swap_blocks
from vllm_ascend.ops.fused_moe.routed_experts import EplbExpertTensorList
from vllm_ascend.quantization.nz import fp4_packed_nz

_ROW = 512  # elements per expert row; correctness only, so keep it small


def _serial(dst, dst_rows, src, src_rows):
    for d, s in zip(dst, src):
        for i, j in zip(dst_rows, src_rows):
            d[i].copy_(s[j], non_blocking=True)


def _stacked(num_views, num_rows):
    dst = [torch.zeros(num_rows, _ROW, dtype=torch.bfloat16, device="npu") for _ in range(num_views)]
    src = [
        torch.arange(num_rows * _ROW, dtype=torch.float32).reshape(num_rows, _ROW).to(torch.bfloat16).npu()
        for _ in range(num_views)
    ]
    return dst, src


@pytest.mark.parametrize(("num_views", "num_rows"), [(2, 2), (2, 4), (4, 8)])
def test_stacked_views_match_serial(num_views, num_rows):
    """Every (view, row) keeps the exact bytes the serial loop writes."""
    dst, src = _stacked(num_views, num_rows)
    ref = [d.clone() for d in dst]
    dst_rows = list(range(num_rows))
    src_rows = list(reversed(dst_rows))  # cross-mapped: catches a wrong pairing

    assert copy_rows_swap_blocks(dst, dst_rows, src, src_rows) is True
    _serial(ref, dst_rows, src, src_rows)
    torch.npu.synchronize()

    for got, want in zip(dst, ref):
        torch.testing.assert_close(got, want, rtol=0, atol=0)


@pytest.mark.parametrize("num_rows", [2, 8])
def test_expert_tensor_list_matches_serial(num_rows):
    """The per-expert list layout (one allocation per expert) copies correctly."""
    dst = [EplbExpertTensorList([torch.zeros(_ROW, dtype=torch.bfloat16, device="npu") for _ in range(num_rows)])]
    src = [
        EplbExpertTensorList(
            [torch.full((_ROW,), float(i), dtype=torch.bfloat16, device="npu") for i in range(num_rows)]
        )
    ]
    ref = [EplbExpertTensorList([t.clone() for t in view]) for view in dst]
    dst_rows = list(range(num_rows))
    src_rows = list(reversed(dst_rows))

    assert copy_rows_swap_blocks(dst, dst_rows, src, src_rows) is True
    _serial(ref, dst_rows, src, src_rows)
    torch.npu.synchronize()

    for got, want in zip(dst[0], ref[0]):
        torch.testing.assert_close(got, want, rtol=0, atol=0)


def test_transposed_view_falls_back():
    """A transposed weight view must not be raw-copied."""
    base = torch.zeros(4, 32, 16, dtype=torch.bfloat16, device="npu").transpose(1, 2)
    src = torch.ones(4, 32, 16, dtype=torch.bfloat16, device="npu").transpose(1, 2)
    assert base[0].is_contiguous() is False

    assert copy_rows_swap_blocks([base], [0], [src], [0]) is False


@pytest.fixture
def internal_format_enabled():
    """Allow constructing real FRACTAL_NZ storage, as the worker does."""
    previous = getattr(torch.npu.config, "allow_internal_format", False)
    torch.npu.config.allow_internal_format = True
    yield
    torch.npu.config.allow_internal_format = previous


def _nz(shape, fill, seed=0):
    base = torch.full(shape, fill, dtype=torch.uint8, device="npu")
    return torch_npu.npu_format_cast(base, 29)


def test_registered_workspace_handles_changing_mappings():
    """Reuse CPU descriptors before stream completion, including a replicated expert."""
    count = 4
    dst, src = _stacked(1, count)
    ref = [dst[0].clone()]
    for views, fill in ((dst, 0), (src, 1), (ref, 0)):
        views.append(EplbExpertTensorList(_nz((2048, 768), fill * (i + 1)) for i in range(count)))
    plan = RegisteredWorkspaceCopy.try_create(dst, src)
    assert plan is not None
    for targets, sources in (([0, 2], [1, 1]), ([3], [2]), ([1, 2], [3, 0])):
        assert plan.try_copy(dst, targets, src, sources)
        _serial(ref, targets, src, sources)
    torch.npu.synchronize()
    torch.testing.assert_close(dst[0], ref[0], rtol=0, atol=0)
    for actual, expected in zip(dst[1], ref[1]):
        torch.testing.assert_close(
            torch_npu.npu_format_cast(actual, 2).cpu(), torch_npu.npu_format_cast(expected, 2).cpu(), rtol=0, atol=0
        )


@pytest.mark.parametrize("num_rows", [2, 4])
def test_nz_storage_uses_batch_copy(internal_format_enabled, num_rows):
    """FRACTAL_NZ rows are still contiguous blocks, so they batch-copy.

    The fractal reorders elements inside a row, not across the outermost
    dimension: adjacent rows sit exactly ``nbytes`` apart.
    """
    shape = (num_rows, 2048, 768)
    dst = _nz(shape, 0)
    src = _nz(shape, 7, seed=1)
    assert int(torch_npu.get_npu_format(dst[0])) == 29
    assert dst[1].data_ptr() - dst[0].data_ptr() == dst[0].nbytes

    # A5 cannot clone internal tensors or issue copy_ on stacked NZ slices.
    # Build the reference from the logical rows in ND.
    ref = torch_npu.npu_format_cast(dst, 2)
    _serial([ref], list(range(num_rows)), [torch_npu.npu_format_cast(src, 2)], list(range(num_rows)))

    assert copy_rows_swap_blocks([dst], list(range(num_rows)), [src], list(range(num_rows))) is True
    torch.npu.synchronize()

    torch.testing.assert_close(torch_npu.npu_format_cast(dst, 2).cpu(), ref.cpu(), rtol=0, atol=0)


@pytest.mark.skipif(
    not get_current_hardware_profile().supports_weight_format(WeightFormat.MXFP4), reason="Requires packed FP4"
)
@pytest.mark.parametrize("shape", [(2048, 2048), (4096, 512)])
def test_registered_packed_fp4_matches_serial(shape):
    """Check raw D2D against the reference loop on both packed W4A8 projections."""
    spec = fp4_packed_nz()
    slots = 4
    weights = EplbExpertTensorList(
        (spec.cast(torch.randint(0, 256, shape, dtype=torch.uint8).npu()) for _ in range(slots)), spec
    )
    dst = [weights]
    src = [torch.empty_like(weights)]
    ref = [torch.empty_like(weights)]
    rows = list(range(slots))
    _serial(src, rows, dst, rows)
    _serial(ref, rows, dst, rows)
    plan = RegisteredWorkspaceCopy.try_create(dst, src)
    assert plan is not None
    for targets, sources in (([0, 2], [1, 1]), ([3], [2]), ([1, 2], [3, 0])):
        assert plan.try_copy(dst, targets, src, sources)
        _serial(ref, targets, src, sources)
    torch.npu.synchronize()
    for actual, expected in zip(dst[0], ref[0]):
        assert torch.equal(torch_npu.npu_format_cast(actual, 2).cpu(), torch_npu.npu_format_cast(expected, 2).cpu())


def test_nz_expert_list_uses_batch_copy(internal_format_enabled):
    """Per-expert NZ allocations batch-copy as well."""
    num_rows = 4
    dst = EplbExpertTensorList([_nz((2048, 768), 0) for _ in range(num_rows)])
    src = EplbExpertTensorList([_nz((2048, 768), 7) for _ in range(num_rows)])
    ref = EplbExpertTensorList([_nz((2048, 768), 0) for _ in range(num_rows)])
    _serial([ref], list(range(num_rows)), [src], list(range(num_rows)))

    assert copy_rows_swap_blocks([dst], list(range(num_rows)), [src], list(range(num_rows))) is True
    torch.npu.synchronize()

    for got, want in zip(dst, ref):
        torch.testing.assert_close(
            torch_npu.npu_format_cast(got, 2).cpu(), torch_npu.npu_format_cast(want, 2).cpu(), rtol=0, atol=0
        )


def test_padded_nz_falls_back_to_copy(internal_format_enabled):
    """FRACTAL_NZ storage whose dims are not tile-aligned carries padding.

    ``get_storage_size`` then exceeds ``numel`` while ``data_ptr``/``nbytes``
    still follow the logical shape, so such weights must take the serial
    ``copy_`` path instead of a raw ``nbytes`` memcpy.
    """
    shape = (2, 2048, 176)  # 176 is not a multiple of the int8 N1 tile (32)
    dst = _nz(shape, 0)
    src = _nz(shape, 7, seed=1)
    assert int(torch_npu.get_storage_size(dst)) > dst.numel()
    assert dst[1].data_ptr() - dst[0].data_ptr() == dst[0].nbytes  # the gap probe alone misses it

    assert copy_rows_swap_blocks([dst], list(range(shape[0])), [src], list(range(shape[0]))) is False

    assert not torch_npu.npu_format_cast(dst, 2).cpu().any()
    # Use independent allocations for the serial fallback. Stacked NZ slices
    # are unsupported copy_ destinations on A5.
    targets = EplbExpertTensorList([_nz(shape[1:], 0) for _ in range(shape[0])])
    sources = EplbExpertTensorList([_nz(shape[1:], 7) for _ in range(shape[0])])
    rows = list(range(shape[0]))
    assert not copy_rows_swap_blocks([targets], rows, [sources], rows)
    _serial([targets], rows, [sources], rows)
    torch.npu.synchronize()
    for got, want in zip(targets, sources):
        assert torch.equal(torch_npu.npu_format_cast(got, 2).cpu(), torch_npu.npu_format_cast(want, 2).cpu())


def test_self_copy_is_a_no_op():
    dst, _ = _stacked(1, 4)
    before = [d.clone() for d in dst]

    assert copy_rows_swap_blocks(dst, [0, 2], dst, [0, 2]) is True
    torch.npu.synchronize()
    for got, want in zip(dst, before):
        torch.testing.assert_close(got, want, rtol=0, atol=0)


def test_empty_selection_is_a_no_op():
    dst, src = _stacked(1, 2)
    before = [d.clone() for d in dst]

    assert copy_rows_swap_blocks(dst, [], src, []) is True
    torch.npu.synchronize()
    for got, want in zip(dst, before):
        torch.testing.assert_close(got, want, rtol=0, atol=0)
