# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Parallel byte copies for validated, disjoint EPLB workspace allocations."""

from collections.abc import Sequence
from functools import cache
from typing import Any

import numpy as np
import torch
from vllm.config import get_current_vllm_config_or_none
from vllm.model_executor.warmup.jit_warmup import kernel_launcher
from vllm.model_executor.warmup.jit_warmup_triton_helper import LaunchSpec, TritonWarmupTensor
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.ascend_jit_warmup import AscendTritonJitKernel

_TILE_BYTES = 128 * 1024
# On A5 the upload and launch cost outweighed the savings for 16 descriptors.
_MIN_COPIES = 32


@triton.jit
def _eplb_copy_kernel(ptrs, TILE_BYTES: tl.constexpr):
    pid = tl.program_id(0)
    src = tl.load(ptrs + pid).to(tl.pointer_type(tl.uint8))
    dst = tl.load(ptrs + pid + tl.num_programs(0)).to(tl.pointer_type(tl.uint8))
    offsets = tl.arange(0, TILE_BYTES)
    data = tl.load(src + offsets, cache_modifier=".cg")
    tl.store(dst + offsets, data, cache_modifier=".cg")


class _EplbCopyKernel(AscendTritonJitKernel[int]):
    kernel = _eplb_copy_kernel

    def get_warmup_keys(self) -> list[int]:
        return [_TILE_BYTES]

    def warmup_inputs(self, compile_key: int) -> dict[str, Any]:
        return dict(ptrs=TritonWarmupTensor(torch.int64), tiles=1, TILE_BYTES=compile_key)

    @kernel_launcher
    def __call__(self, ptrs: torch.Tensor, tiles: int, TILE_BYTES: int) -> LaunchSpec:
        return (tiles,), {}


_COPY = _EplbCopyKernel()


def register_eplb_copy_warmup() -> None:
    _COPY.register_warmup()


def _launch(host: torch.Tensor, device: torch.device) -> None:
    ptrs = host.to(device, non_blocking=True)
    _COPY(ptrs, host.numel() // 2, _TILE_BYTES)


@cache
def _prepare_eager_copy(device: torch.device) -> None:
    # Eager workers skip the runner's registry. A compile-only warmup leaves
    # the first runtime launch on the critical path of the first rearrangement.
    # Both scratch tiles are owned and used on the same stream.
    with torch.npu.device(device):
        scratch = torch.zeros((2, _TILE_BYTES), dtype=torch.uint8, device=device)
        host = torch.empty((2, 1, 1), dtype=torch.int64, device="cpu", pin_memory=True)
        host.numpy()[:, 0, 0] = (scratch[0].data_ptr(), scratch[1].data_ptr())
        _launch(host, device)


class TiledWorkspaceCopy:
    """Use equal work per program even when weight and scale sizes differ."""

    def __init__(self, dst: np.ndarray, src: np.ndarray, sizes: np.ndarray, device: torch.device):
        self._device = device
        # Expand once per registration. Each tile remains inside its original
        # allocation, including when adjacent experts have unrelated addresses.
        counts = sizes.ravel() // _TILE_BYTES
        views = np.repeat(np.arange(len(counts)), counts)
        offsets = np.concatenate([np.arange(n) for n in counts]) * _TILE_BYTES
        self._src = np.ascontiguousarray(src.T[:, views] + offsets)
        self._dst = np.ascontiguousarray(dst.T[:, views] + offsets)
        self._views = len(counts)

    @classmethod
    def try_create(
        cls, dst: np.ndarray, src: np.ndarray, sizes: np.ndarray, device: torch.device
    ) -> "TiledWorkspaceCopy | None":
        # The kernel has no tail mask. Retain ordered DMA for partial tiles.
        if dst.size < _MIN_COPIES or np.any(sizes % _TILE_BYTES):
            return None
        config = get_current_vllm_config_or_none()
        if config is None or config.model_config.enforce_eager:
            _prepare_eager_copy(device)
        return cls(dst, src, sizes, device)

    def submit(self, dst_rows: Sequence[int], src_rows: Sequence[int]) -> bool:
        """Submit on the current stream. Decline before any work is enqueued."""
        count = len(dst_rows)
        if count * self._views < _MIN_COPIES:
            return False
        # Repeated destinations depend on descriptor order. Repeated reads are safe.
        if count != len(set(dst_rows)) or torch.npu.is_current_stream_capturing():
            return False
        # Each nonblocking upload needs its own snapshot. PyTorch's pinned
        # allocator tracks the transfer even after the host tensor goes away.
        host = torch.empty((2, count, self._src.shape[1]), dtype=torch.int64, device="cpu", pin_memory=True)
        src, dst = host.numpy()
        self._src.take(src_rows, axis=0, out=src)
        self._dst.take(dst_rows, axis=0, out=dst)
        _launch(host, self._device)
        return True
