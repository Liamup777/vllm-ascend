# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
import torch.nn.functional as F

from vllm_ascend.quantization.methods.w4a4.w4a4_hif4 import fake_quantize_hif4

# Keep the score temporary bounded for long prefill.
QUERY_CHUNK = 16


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
):
    """Reference indexer for an A5 HiF4 cache storing dequantized values."""
    q = fake_quantize_hif4(query)
    width = metadata.max_cache_seq_len
    block_rows = key_cache.shape[1]
    key_indices = torch.arange(width, device=q.device)
    page_indices = key_indices // block_rows
    page_rows = key_indices % block_rows
    starts = metadata.query_start_loc_cpu
    if starts is None:
        starts = metadata.query_start_loc.cpu()
    starts = starts[: metadata.num_reqs + 1].tolist()
    output = (
        torch.full((q.shape[0], topk), -1, dtype=torch.int32, device=q.device)
        if indices_output is None
        else indices_output.fill_(-1)
    )
    if topk_lengths is not None:
        topk_lengths.zero_()
    if is_candidate_source:
        candidates.fill_(-1)
        if candidate_lengths is not None:
            candidate_lengths.zero_()

    for req, (start, end) in enumerate(zip(starts, starts[1:])):
        if end <= start:
            continue
        pages = metadata.block_table[req, page_indices].clamp_min(0)
        keys = key_cache[pages, page_rows, 0].T.contiguous()
        for first in range(start, end, QUERY_CHUNK):
            last = min(first + QUERY_CHUNK, end)
            rows = slice(first, last)
            scores = ((q[rows] @ keys).relu().float() * weights[rows].unsqueeze(-1)).sum(dim=1)
            visible = ((positions[rows] + 1) // compress_ratio).clamp_max(metadata.cache_seq_lens[req])
            scores.masked_fill_(key_indices >= visible.unsqueeze(-1), -torch.inf)
            if is_candidate_source:
                blocks = F.pad(scores, (0, (-width) % candidate_block_size), value=-torch.inf)
                block_scores = blocks.unflatten(-1, (-1, candidate_block_size)).amax(dim=-1)
                block_ids = torch.arange(block_scores.shape[-1], device=q.device)
                newest = (visible.unsqueeze(-1) - 1) // candidate_block_size
                block_scores.masked_fill_(block_ids == newest, torch.inf)
                count = min(candidate_topk_blocks, block_scores.shape[-1])
                values, indices = block_scores.topk(count, dim=-1)
                valid = values > -torch.inf
                candidates[rows, 0, :count] = torch.where(valid, indices, -1).to(candidates.dtype)
                if candidate_lengths is not None:
                    candidate_lengths[rows] = (
                        valid.sum(-1).to(candidate_lengths.dtype).reshape_as(candidate_lengths[rows])
                    )
            elif uses_candidate_filter:
                count = (width + candidate_block_size - 1) // candidate_block_size
                selection = candidates[rows, 0].long()
                invalid = (selection < 0) | (selection >= count)
                selection = selection.masked_fill(invalid, count)
                kept = torch.zeros((last - first, count + 1), dtype=torch.bool, device=q.device)
                kept.scatter_(1, selection, True)
                scores.masked_fill_(~kept[:, key_indices // candidate_block_size], -torch.inf)

            count = min(topk, width)
            values, indices = scores.topk(count, dim=-1, sorted=False)
            valid = values > -torch.inf
            ordered = torch.where(valid, indices, width).sort(dim=-1).values
            output[rows, :count] = ordered.masked_fill(ordered == width, -1).to(output.dtype)
            if topk_lengths is not None:
                topk_lengths[rows] = valid.sum(-1).to(topk_lengths.dtype).reshape_as(topk_lengths[rows])
    return output, candidates
