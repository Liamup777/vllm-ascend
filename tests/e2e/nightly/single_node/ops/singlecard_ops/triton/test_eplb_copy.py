# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Exercise the A5 EPLB workspace commit with packed W4A8 experts."""

from unittest.mock import patch

import pytest
import torch
import torch_npu
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.distributed.eplb import workspace_copy
from vllm_ascend.distributed.eplb.workspace_copy import RegisteredWorkspaceCopy
from vllm_ascend.ops.fused_moe.routed_experts import EplbExpertTensorList
from vllm_ascend.ops.triton import eplb_copy
from vllm_ascend.quantization.nz import fp4_packed_nz

pytestmark = [
    pytest.mark.skipif(not HAS_TRITON, reason="Triton is not available"),
    pytest.mark.skipif(
        not get_current_hardware_profile().supports(HardwareCapability.EPLB_TILED_COPY),
        reason="Requires A5 tiled EPLB copies",
    ),
]

_SLOTS = 65


def _expert_weights():
    generator = torch.Generator().manual_seed(42)
    views = []
    for shape in ((2048, 2048), (4096, 512), (2048, 64, 2), (4096, 16, 2)):
        # Both projections use packed FP4 NZ. The two scale views stay in ND.
        spec = fp4_packed_nz() if len(shape) == 2 else None
        view = EplbExpertTensorList(nz_cast_spec=spec)
        for _ in range(_SLOTS):
            row = torch.randint(0, 256, shape, dtype=torch.uint8, device="cpu", generator=generator).npu()
            view.append(spec.cast(row) if spec else row)
        views.append(view)
    return views


def _serial(dst, dst_rows, src, src_rows):
    for weights, buffer in zip(dst, src, strict=True):
        for target, source in zip(dst_rows, src_rows, strict=True):
            weights[target].copy_(buffer[source], non_blocking=True)


def test_tiled_workspace_copy_selection():
    """Reject partial tiles, ordered overwrites and small batches before any launch."""
    slots = 32
    rows = list(range(slots))
    dst = [torch.zeros((slots, 128 * 1024), dtype=torch.uint8, device="npu")]
    src = [torch.ones_like(dst[0])]
    plan = RegisteredWorkspaceCopy.try_create(dst, src)
    assert plan is not None and plan._tiled is not None
    partial = RegisteredWorkspaceCopy.try_create(
        [*dst, torch.empty((slots, 64), device="npu")], [*src, torch.empty((slots, 64), device="npu")]
    )
    assert partial is not None and partial._tiled is None
    with (
        patch.object(workspace_copy, "_batch_memcpy_op") as dma,
        patch.object(eplb_copy, "_COPY", wraps=eplb_copy._COPY) as launch,
    ):
        assert plan.try_copy(dst, rows[:-1], src, rows[:-1])
        assert plan.try_copy(dst, [0, *rows[:-1]], src, rows)
        with patch.object(torch.npu, "is_current_stream_capturing", return_value=True):
            assert plan.try_copy(dst, rows, src, rows)
        assert dma.return_value.call_count == 3
        launch.assert_not_called()
        with patch.object(torch.npu, "current_device", return_value=dst[0].device.index + 1):
            assert not plan.try_copy(dst, rows, src, rows)
        assert plan.try_copy(dst, rows, src, rows)
        launch.assert_called_once()
        assert dma.return_value.call_count == 3
    assert torch.equal(dst[0].cpu(), src[0].cpu())


def test_tiled_workspace_copy_reuses_buffer_after_consumption():
    """Compare successive submissions on a side stream against per-row copies."""
    dst = _expert_weights()
    # The list's empty_like preserves both the physical format and the NZ recipe.
    src = [torch.empty_like(view) for view in dst]
    expected = [torch.empty_like(view) for view in dst]
    plan = RegisteredWorkspaceCopy.try_create(dst, src)
    assert plan is not None and plan._tiled is not None

    rows = list(range(_SLOTS))
    # A typical commit moves 57 of 65 experts. Vary the descriptor count, then
    # reuse the original count with replicated sources. Slots 63 and 64 stay put.
    mappings = [
        (rows[:57], rows[:57]),
        (rows[4:57], rows[12:]),
        (rows[6:63], [64, 64, *rows[:55]]),
    ]
    producer = torch.npu.Stream()
    consumer = torch.npu.Stream()
    producer.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(producer):
        _serial(src, rows, dst, rows[1:] + [0])
        _serial(expected, rows, dst, rows)
        for targets, sources in mappings:
            _serial(expected, targets, src, sources)
        ready = producer.record_event()

    # A declined tiled submission would also pass the byte comparison via DMA.
    with patch.object(eplb_copy, "_COPY", wraps=eplb_copy._COPY) as launch:
        with torch.npu.stream(consumer):
            consumer.wait_event(ready)
            for targets, sources in mappings:
                assert plan.try_copy(dst, targets, src, sources)
            consumed = consumer.record_event()
        assert launch.call_count == len(mappings)

    with torch.npu.stream(producer):
        # The next layer may overwrite the entire receive buffer after this event.
        producer.wait_event(consumed)
        _serial(src, rows, expected, rows[::-1])
    producer.synchronize()

    for view_idx, (actual, reference) in enumerate(zip(dst, expected, strict=True)):
        for slot, (got, want) in enumerate(zip(actual, reference, strict=True)):
            if actual.nz_cast_spec is not None:
                got = torch_npu.npu_format_cast(got, 2)
                want = torch_npu.npu_format_cast(want, 2)
            assert torch.equal(got.cpu(), want.cpu()), f"view {view_idx}, slot {slot}"
