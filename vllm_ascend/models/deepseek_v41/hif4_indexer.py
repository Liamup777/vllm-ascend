# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
import torch.nn.functional as F

# Keep the score temporary bounded for long prefill.
MAX_QUERY_CHUNK = 16
MAX_SCORE_ELEMENTS = 8 * 1024 * 1024


def _indexer_scores(query, keys, weights):
    # Native QLI hands FP32 dot products to the vector unit in BF16.
    dots = (query.float() @ keys).to(torch.bfloat16).relu()
    weights = weights.to(torch.bfloat16).float()
    scores = dots.new_zeros((dots.shape[0], dots.shape[-1]), dtype=torch.float32)
    for head in range(dots.shape[1]):
        # One fused multiply-add per head, with a BF16 accumulator writeback.
        scores = torch.addcmul(scores, dots[:, head].float(), weights[:, head, None]).to(torch.bfloat16).float()
    return scores


def _select_positions(scores, positions, count):
    """Return selected IDs in position order, preferring smaller IDs on a tie."""
    width = scores.shape[-1]
    valid = scores > -torch.inf
    if 0 < count < width:
        cutoff = scores.topk(count, sorted=False).values.amin(dim=-1, keepdim=True)
        above = scores > cutoff
        tied = scores == cutoff
        slots = count - above.sum(dim=-1, keepdim=True)
        valid &= above | (tied & (tied.cumsum(dim=-1, dtype=torch.int32) <= slots))
    ids = torch.where(valid, positions, width).topk(count, largest=False).values
    return ids.masked_fill(ids == width, -1)


def run_hif4_indexer(
    query,
    weights,
    positions,
    key_cache,
    metadata,
    *,
    topk,
    compress_ratio,
    is_candidate_source,
    uses_candidate_filter,
    candidate_topk_blocks,
    candidate_block_size,
    candidates,
    candidate_lengths,
    topk_lengths,
    indices_output,
    decode_graph=False,
):
    """Score HiF4-rounded Q against paged HiF4-rounded K in a BF16 cache."""
    block_rows = key_cache.shape[1]
    if decode_graph:
        # FULL_DECODE_ONLY without speculation has one query per request. Capture
        # the table capacity: visible lengths and physical pages change on replay.
        if query.shape[0] != metadata.block_table.shape[0]:
            raise ValueError("HiF4 decode graph expects one query row per page-table row")
        width = metadata.block_table.shape[1] * block_rows
        starts = range(query.shape[0] + 1)
    else:
        width = metadata.max_cache_seq_len
        starts = metadata.query_start_loc_cpu
        if starts is None:
            starts = metadata.query_start_loc.cpu()
        starts = starts[: metadata.num_actual_reqs + 1].tolist()
    key_indices = torch.arange(width, device=query.device)
    page_indices = key_indices // block_rows
    page_rows = key_indices % block_rows
    chunk = min(MAX_QUERY_CHUNK, max(1, MAX_SCORE_ELEMENTS // (query.shape[1] * width)))
    output = (
        torch.full((query.shape[0], topk), -1, dtype=torch.int32, device=query.device)
        if indices_output is None
        else indices_output.fill_(-1)
    )
    if topk_lengths is not None:
        topk_lengths.zero_()
    if is_candidate_source:
        if candidates is None:
            candidates = torch.empty((query.shape[0], 1, candidate_topk_blocks), dtype=torch.int32, device=query.device)
        candidates.fill_(-1)
        if candidate_lengths is not None:
            candidate_lengths.zero_()

    for req, (start, end) in enumerate(zip(starts, starts[1:])):
        if end <= start:
            continue
        pages = metadata.block_table[req, page_indices].clamp_min(0)
        if decode_graph:
            # Unused page table entries can be stale, even for a live request.
            pages = torch.where(key_indices < metadata.cache_seq_lens[req], pages, 0)
        keys = key_cache[pages, page_rows, 0].float().T.contiguous()
        for first in range(start, end, chunk):
            last = min(first + chunk, end)
            rows = slice(first, last)
            scores = _indexer_scores(query[rows], keys, weights[rows])
            visible = ((positions[rows] + 1) // compress_ratio).clamp_max(metadata.cache_seq_lens[req])
            scores.masked_fill_(key_indices >= visible.unsqueeze(-1), -torch.inf)
            if is_candidate_source:
                blocks = F.pad(scores, (0, (-width) % candidate_block_size), value=-torch.inf)
                block_scores = blocks.unflatten(-1, (-1, candidate_block_size)).amax(dim=-1)
                block_ids = torch.arange(block_scores.shape[-1], device=query.device)
                newest = (visible.unsqueeze(-1) - 1) // candidate_block_size
                block_scores.masked_fill_(block_ids == newest, torch.inf)
                count = min(candidate_topk_blocks, block_scores.shape[-1])
                indices = _select_positions(block_scores, block_ids, count)
                candidates[rows, 0, :count] = indices.to(candidates.dtype)
                if candidate_lengths is not None:
                    candidate_lengths[rows] = (
                        (indices >= 0).sum(-1).to(candidate_lengths.dtype).reshape_as(candidate_lengths[rows])
                    )
            elif uses_candidate_filter:
                count = (width + candidate_block_size - 1) // candidate_block_size
                selection = candidates[rows, 0].long()
                invalid = (selection < 0) | (selection >= count)
                if candidate_lengths is not None:
                    slots = torch.arange(selection.shape[1], device=query.device)
                    invalid |= slots >= candidate_lengths[rows].reshape(-1, 1)
                selection = selection.masked_fill(invalid, count)
                kept = torch.zeros((last - first, count + 1), dtype=torch.bool, device=query.device)
                kept.scatter_(1, selection, True)
                scores.masked_fill_(~kept[:, key_indices // candidate_block_size], -torch.inf)

            count = min(topk, width)
            indices = _select_positions(scores, key_indices, count)
            output[rows, :count] = indices.to(output.dtype)
            if topk_lengths is not None:
                topk_lengths[rows] = (indices >= 0).sum(-1).to(topk_lengths.dtype).reshape_as(topk_lengths[rows])
    return output, candidates
