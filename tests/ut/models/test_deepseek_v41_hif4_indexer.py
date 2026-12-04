# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from vllm_ascend.models.deepseek_v41 import indexer
from vllm_ascend.models.deepseek_v41.hif4_indexer import run_hif4_indexer
from vllm_ascend.quantization.hif4 import quant_dequant_hif4


def test_hif4_key_writer_widens_both_slot_coordinates(monkeypatch):
    # Real A5 cache planes can span more than 2**31 BF16 elements. A small
    # tensor suffices to check the coordinate ABI at the operator boundary.
    scatter = Mock()
    monkeypatch.setattr(indexer, "scatter_cache_sk", scatter)
    monkeypatch.setattr(indexer.DeviceOperator, "apply_partial_rotary_inplace", Mock())
    cache = torch.empty(2, 4, 1, 128, dtype=torch.bfloat16)
    layer = SimpleNamespace(
        simulate_hif4=True,
        owns_k=True,
        wk=torch.nn.Identity(),
        k_norm=torch.nn.Identity(),
        width=128,
        rope_width=64,
        k_cache=SimpleNamespace(kv_cache=(cache, None)),
    )
    slots = torch.tensor([[1, 0], [-1, -1], [1, 3]], dtype=torch.int32)
    keys = torch.arange(3 * 128, dtype=torch.bfloat16).reshape(3, 128)
    indexer.DeepseekV41Indexer.update_keys(layer, keys, slots, None, None)
    scatter.assert_called_once()
    target, coordinates, updates = scatter.call_args.args
    assert target is cache
    torch.testing.assert_close(coordinates, slots.long())
    torch.testing.assert_close(updates, quant_dequant_hif4(keys, modelslim_precision=True))


def test_paged_hif4_indexer_source_and_consumer():
    # The two requests have different physical page orders. Token zero has
    # no complete C2 key yet, while the final row belongs to batch padding.
    meta = SimpleNamespace(
        max_cache_seq_len=4,
        num_actual_reqs=2,
        block_table=torch.tensor([[2, 0], [1, 0]]),
        query_start_loc_cpu=torch.tensor([0, 3, 4, 5]),
        cache_seq_lens=torch.tensor([4, 2]),
    )
    keys = torch.zeros((3, 2, 1, 128), dtype=torch.bfloat16)
    keys[:, :, 0, 0] = torch.tensor([[8, 6], [3, 5], [20, 12]])
    keys = quant_dequant_hif4(keys)
    q = torch.zeros((5, 2, 128), dtype=torch.bfloat16)
    q[:, 0, 0] = 1
    q[:, 1, 0] = -2
    weights = torch.tensor([[1.0, 4.0]]).expand(5, -1)
    positions = torch.tensor([0, 3, 7, 3, -1])
    candidates = torch.full((5, 1, 2), -1, dtype=torch.int32)
    candidate_lengths = torch.zeros(5, 1, dtype=torch.int32)
    lengths = torch.zeros_like(candidate_lengths)
    output = torch.empty(5, 2, dtype=torch.int32)
    args = dict(
        topk=2,
        compress_ratio=2,
        candidate_topk_blocks=1,
        candidate_block_size=2,
        candidates=candidates,
        candidate_lengths=candidate_lengths,
        topk_lengths=lengths,
        indices_output=output,
    )
    query = quant_dequant_hif4(q)
    run_hif4_indexer(
        query, weights, positions, keys, meta, is_candidate_source=True, uses_candidate_filter=False, **args
    )
    assert output.tolist() == [[-1, -1], [0, 1], [0, 1], [0, 1], [-1, -1]]
    assert candidates[:, 0, 0].tolist() == [-1, 0, 1, 0, -1]
    assert candidate_lengths.flatten().tolist() == [0, 1, 1, 1, 0]
    # A stale block ID after candidate_length must be ignored.
    candidates[2, 0, 1] = 0
    run_hif4_indexer(
        query, weights, positions, keys, meta, is_candidate_source=False, uses_candidate_filter=True, **args
    )
    assert output.tolist() == [[-1, -1], [0, 1], [2, 3], [0, 1], [-1, -1]]
    assert lengths.flatten().tolist() == [0, 2, 2, 2, 0]


def test_indexer_rounds_each_head_and_keeps_earlier_tied_positions():
    # Position 2 gains half a BF16 ULP in each of the final two heads.
    # With native writeback both additions round back to 1, tying position 0.
    query = torch.eye(3, dtype=torch.bfloat16).unsqueeze(0)
    keys = torch.tensor([[1, 0, 0], [2, 0, 0], [1, 1, 1], [8, 0, 0]], dtype=torch.bfloat16)
    weights = torch.tensor([[1.0, 1 / 256, 1 / 256]])
    metadata = SimpleNamespace(
        max_cache_seq_len=4,
        num_actual_reqs=1,
        block_table=torch.tensor([[0]]),
        query_start_loc_cpu=torch.tensor([0, 1]),
        cache_seq_lens=torch.tensor([4]),
    )
    output, _ = run_hif4_indexer(
        query,
        weights,
        torch.tensor([2]),
        keys.view(1, 4, 1, 3),
        metadata,
        topk=2,
        compress_ratio=1,
        is_candidate_source=False,
        uses_candidate_filter=False,
        candidate_topk_blocks=0,
        candidate_block_size=1,
        candidates=None,
        candidate_lengths=None,
        topk_lengths=None,
        indices_output=None,
    )
    assert output.tolist() == [[0, 1]]


def test_decode_graph_uses_live_lengths_and_masks_unused_pages():
    meta = SimpleNamespace(
        block_table=torch.tensor([[1, 0], [0, 99]]),
        cache_seq_lens=torch.tensor([2, 0]),
        max_cache_seq_len=1,  # The capture-time host maximum can be stale.
    )
    cache = torch.arange(8, dtype=torch.bfloat16).view(2, 2, 1, 2)
    query = torch.ones(2, 1, 2, dtype=torch.bfloat16)
    weights = torch.ones(2, 1)
    for lengths, pages in [([2, 0], [[1, 99], [99, 99]]), ([4, 1], [[0, 1], [1, 99]])]:
        meta.cache_seq_lens.copy_(torch.tensor(lengths))
        meta.block_table.copy_(torch.tensor(pages))
        positions = meta.cache_seq_lens * 2 - 1
        selected, _ = run_hif4_indexer(
            query,
            weights,
            positions,
            cache,
            meta,
            topk=2,
            compress_ratio=2,
            is_candidate_source=False,
            uses_candidate_filter=False,
            candidate_topk_blocks=1,
            candidate_block_size=2,
            candidates=None,
            candidate_lengths=None,
            topk_lengths=None,
            indices_output=None,
            decode_graph=True,
        )
        expected = [[0, 1], [-1, -1]] if lengths[1] == 0 else [[2, 3], [0, -1]]
        assert selected.tolist() == expected


def test_select_projected_during_v2_full_capture(monkeypatch):
    # V2 uses the same runtime mode for eager and full-graph recording.
    monkeypatch.setattr(indexer, "is_forward_context_available", lambda: True)
    context = SimpleNamespace(cudagraph_runtime_mode=indexer.CUDAGraphMode.NONE)
    monkeypatch.setattr(indexer, "get_forward_context", lambda: context)
    layer = SimpleNamespace(simulate_hif4=True, index_topk=4, compress_ratio=2)
    query = torch.ones(1, 1, 2, dtype=torch.bfloat16)
    cache = torch.ones(1, 4, 1, 2, dtype=torch.bfloat16)
    meta = SimpleNamespace(
        block_table=torch.tensor([[0]]),
        cache_seq_lens=torch.tensor([4]),
        max_cache_seq_len=1,
        num_actual_reqs=1,
        query_start_loc_cpu=torch.tensor([0, 1]),
    )
    for capturing, expected in [(False, [0, -1, -1, -1]), (True, [0, 1, 2, 3])]:
        monkeypatch.setattr(torch.npu, "is_current_stream_capturing", Mock(return_value=capturing))
        indices, _ = indexer.DeepseekV41Indexer.select_projected(
            layer,
            query,
            torch.ones(1, 1),
            torch.tensor([7]),
            (cache, None),
            meta,
            is_candidate_source=False,
            uses_candidate_filter=False,
            candidate_topk_blocks=1,
            candidate_block_size=2,
            candidates=None,
            quantized_query=query,
        )
        assert indices.tolist() == [expected]
