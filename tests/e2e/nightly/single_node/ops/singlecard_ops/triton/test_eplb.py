# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from unittest.mock import patch

import pytest
import torch
import torch_npu
from vllm.distributed.eplb import rebalance_execute

from vllm_ascend.device.hardware_profile import WeightFormat, get_current_hardware_profile
from vllm_ascend.distributed.eplb.eplb_communicator import _group_receive_buffers
from vllm_ascend.distributed.eplb.tensor_ops import EXPERT_REPLICA_ROUTING_TABLE_NUM_ROWS
from vllm_ascend.ops.fused_moe.eplb import map_to_physical_for_ascend, record_expert_tokens
from vllm_ascend.ops.fused_moe.routed_experts import EplbExpertTensorList
from vllm_ascend.ops.triton import eplb
from vllm_ascend.patch.platform import patch_eplb
from vllm_ascend.quantization.nz import fp4_packed_nz


@pytest.mark.parametrize(
    "tokens,experts,topk,dtype",
    [
        (1, 128, 8, torch.int32),
        # Exercise each tile size, including a partial tile and routing-table wrap.
        (257, 128, 8, torch.int64),
        (1025, 128, 8, torch.int32),
        (65536, 896, 16, torch.int64),
    ],
)
def test_map_to_physical(tokens, experts, topk, dtype):
    rows = EXPERT_REPLICA_ROUTING_TABLE_NUM_ROWS
    table = torch.arange(rows * experts, dtype=torch.int32).reshape(rows, experts) * 3 + 5
    ids = (torch.arange(tokens * topk).reshape(tokens, topk) % experts).to(dtype)
    ids[0, 0] = -1
    ids[-1, -1] = experts if dtype == torch.int32 else 2**32
    valid = (ids >= 0) & (ids < experts)
    expected = table[torch.arange(tokens)[:, None] % rows, ids.clamp(0, experts - 1).long()].to(dtype)
    expected[~valid] = -1

    mapped = map_to_physical_for_ascend(ids.npu(), table.npu())
    torch.testing.assert_close(mapped.cpu(), expected, rtol=0, atol=0)


def test_map_and_record_mutable_state_graph_replay():
    ids = torch.tensor([[1, 0], [0, 1], [1, 0]], dtype=torch.int64, device="npu")
    table = torch.tensor([[2, 1], [0, 3]], dtype=torch.int32, device="npu")
    counts = torch.tensor([2, 3, 5, 7], dtype=torch.int64)
    encoded = counts.npu()
    load = torch.arange(8, dtype=torch.int32, device="npu")
    enabled = torch.tensor(True, device="npu")
    # Compile both kernels before capture.
    map_to_physical_for_ascend(ids, table)
    record_expert_tokens(encoded, load, enabled, 1, 2)
    torch.npu.synchronize()
    initial = load.cpu()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        mapped = map_to_physical_for_ascend(ids, table)
        record_expert_tokens(encoded, load, enabled, 1, 2)
    load.copy_(initial)
    table.add_(11)
    graph.replay()
    expected = initial.clone()
    expected[2:6] += counts.to(expected.dtype)
    torch.testing.assert_close(load.cpu(), expected, rtol=0, atol=0)
    torch.testing.assert_close(
        mapped.cpu(), torch.tensor([[12, 13], [11, 14], [12, 13]], dtype=torch.int64), rtol=0, atol=0
    )

    enabled.fill_(False)
    graph.replay()
    torch.testing.assert_close(load.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "count,group_list_type,count_dtype,load_dtype",
    [
        (64, 1, torch.int32, torch.int32),
        (256, 0, torch.int64, torch.int64),
        (257, 0, torch.int64, torch.int32),
        (896, 1, torch.int32, torch.int64),
    ],
)
def test_record_expert_blocks(count, group_list_type, count_dtype, load_dtype):
    counts = torch.arange(count, dtype=torch.int64) * 7 + 3 + 2**28
    encoded = (counts.cumsum(0) if group_list_type == 0 else counts).to(count_dtype)
    decoded = encoded if group_list_type == 1 else torch.diff(encoded, prepend=encoded.new_zeros(1))
    start = 3
    initial = torch.arange(count + 2 * start, dtype=load_dtype) + 2**30
    expected = initial.clone()
    expected[start : start + count] += decoded.to(load_dtype)
    load = initial.npu()
    tokens = encoded.npu()
    enabled = torch.tensor(True, device="npu")

    record_expert_tokens(tokens, load, enabled, group_list_type, start)
    torch.testing.assert_close(load.cpu(), expected, rtol=0, atol=0)
    enabled.fill_(False)
    record_expert_tokens(tokens, load, enabled, group_list_type, start)
    torch.testing.assert_close(load.cpu(), expected, rtol=0, atol=0)


@pytest.mark.skipif(
    not get_current_hardware_profile().supports_weight_format(WeightFormat.MXFP4), reason="Requires MXFP4"
)
def test_packed_expert_copy_rows():
    spec = fp4_packed_nz()
    src = []
    for shape, cast in [((512, 512), spec), ((1024, 64, 2), None)]:
        view = EplbExpertTensorList(nz_cast_spec=cast)
        for _ in range(17):
            tensor = torch.randint(256, shape, dtype=torch.uint8).npu()
            view.append(cast.cast(tensor) if cast else tensor)
        src.append(view)
    dst = [torch.empty_like(view) for view in src]
    buffers, _ = _group_receive_buffers(src, [dst])
    patch_eplb._patch_copy_rows()
    rows = list(range(16))
    # One repeated source, one untouched destination and one ordered overwrite.
    sources = [16, 16, *rows[:14]]
    for d, s in zip(dst, src):
        d[16].copy_(s[15])
    with patch.object(eplb, "_EPLB_COPY_KERNEL", wraps=eplb._EPLB_COPY_KERNEL) as launch:
        rebalance_execute.copy_rows(dst, rows, buffers[0], sources)
        launch.assert_called_once()
        for d, s in zip(dst, src):
            for tensor, index in zip(d, [*sources, 15]):
                assert torch.equal(
                    torch_npu.npu_format_cast(tensor, 2).cpu(), torch_npu.npu_format_cast(s[index], 2).cpu()
                )
        rebalance_execute.copy_rows(dst, [0, *rows[:-1]], buffers[0], rows)
        launch.assert_called_once()
        assert torch.equal(dst[1][0].cpu(), src[1][1].cpu())
