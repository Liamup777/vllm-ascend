# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""D2D expert-row copies for the EPLB workspace commit.

``copy_rows`` copies the expert rows the background worker staged into the
receive buffer back into the live weights. Registered buffers use reusable
address tables for parallel full-tile copies or ordered DMA submissions.
"""

import functools
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch_npu
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.quantization.nz import NzCastSpec, fp4_packed_nz

# ``swap_blocks_batch`` direction code for device-to-device.
_D2D = 2


@functools.cache
def _batch_memcpy_op() -> Any:
    """Return the D2D batch memcpy op, or None when the extension is absent.

    Resolved on first use rather than at import: ``vllm_ascend_C`` is loaded
    lazily by ``enable_custom_op()``, so an import-time lookup would cache
    ``None`` and silently disable the batch path.
    """
    try:
        return torch.ops._C_ascend.swap_blocks_batch
    except AttributeError:
        return None


def _rows_are_physically_packed(view: torch.Tensor) -> bool:
    """Whether consecutive rows sit exactly ``nbytes`` apart in memory.

    True for a plain ND tensor and for one held in FRACTAL_NZ storage: the NZ
    fractal reorders elements inside a row, not across the outermost dimension,
    so a row still starts ``nbytes`` after its predecessor. False for a strided
    view such as a transposed weight, where the rows overlap.
    """
    if view.ndim == 0 or view.shape[0] <= 1:
        return True
    return view[1].data_ptr() - view[0].data_ptr() == view[0].nbytes


def _storage_matches_logical(tensor: torch.Tensor) -> bool:
    """Whether an NPU tensor's storage is exactly its logical elements.

    A FRACTAL_NZ tensor whose dimensions do not align to the fractal tile
    carries padding in its storage: ``torch_npu.get_storage_size`` then reports
    more elements than ``numel``. ``data_ptr``/``nbytes`` still follow the
    logical view, so a raw ``nbytes`` copy truncates the trailing fractal tile
    and misplaces stacked rows; such a tensor must fall back to ``copy_``.
    Non-NPU tensors have no padded storage and always pass.
    """
    if tensor.device.type != "npu":
        return True
    return int(torch_npu.get_storage_size(tensor)) == tensor.numel()


def _npu_format(tensor: torch.Tensor) -> int | None:
    """Return the NPU storage format of a tensor, or ``None`` outside the NPU."""
    if tensor.device.type != "npu":
        return None
    return int(torch_npu.get_npu_format(tensor))


def _view_npu_format(view: Any) -> int | None:
    """NPU storage format of one weight view, sampled from its first tensor."""
    if isinstance(view, torch.Tensor):
        return _npu_format(view)
    return _npu_format(view[0]) if len(view) else None


def _view_supports_raw_copy(view: Any) -> bool:
    """Whether one weight view exposes self-contained rows.

    A stacked tensor is probed once: its rows share one allocation, so a gap
    between them would corrupt a raw block copy. An ``EplbExpertTensorList``
    allocates every expert separately, so only the first element is sampled —
    walking all experts here would cost thousands of ``data_ptr`` calls per
    commit.
    """
    if isinstance(view, torch.Tensor):
        return _storage_matches_logical(view) and _rows_are_physically_packed(view)
    if len(view) == 0:
        return True
    first = view[0]
    return _storage_matches_logical(first) and _rows_are_physically_packed(first)


def _is_raw_copy_row_pair(dst_row: torch.Tensor, src_row: torch.Tensor) -> bool:
    """Whether one row pair can be moved as raw bytes."""
    if dst_row.shape != src_row.shape or dst_row.dtype != src_row.dtype:
        return False
    return dst_row.is_contiguous() and src_row.is_contiguous()


def _has_parameterized_cast(views: Sequence[Any]) -> bool:
    """Whether a view needs a parameterized NZ cast to be rebuilt."""
    return any(getattr(view, "nz_cast_spec", None) is not None for view in views)


@dataclass(frozen=True)
class _RegisteredView:
    view: Any
    tensors: tuple[torch.Tensor, ...]
    addresses: tuple[int, ...]
    row_bytes: int
    shape: torch.Size
    dtype: torch.dtype
    cast_spec: NzCastSpec | None

    def _matches_tensor(self, tensor: torch.Tensor, index: int) -> bool:
        # resize_, transpose_ and dtype reinterpretation can preserve the base
        # address while invalidating either the byte count or the slot layout.
        return (
            tensor.data_ptr() == self.addresses[index]
            and tensor.shape == self.shape
            and tensor.dtype == self.dtype
            and tensor.is_contiguous()
        )

    def matches(self, view: Any, rows: Sequence[int]) -> bool:
        # A view can outlive a storage rebind (e.g. Tensor.set_). Check just
        # the selected addresses, and keep the original list members alive
        # so replacing a slot cannot silently reuse a registered allocation.
        if view is not self.view or getattr(view, "nz_cast_spec", None) is not self.cast_spec:
            return False
        if isinstance(view, torch.Tensor):
            return self._matches_tensor(view, 0)
        if len(view) != len(self.addresses):
            return False
        for i in rows:
            tensor = view[i]
            if tensor is not self.tensors[i] or not self._matches_tensor(tensor, i):
                return False
        return True


def _register_view(view: Any) -> _RegisteredView | None:
    """Validate all slots once, including the formats of independent allocations."""
    stacked = isinstance(view, torch.Tensor)
    tensors: tuple[torch.Tensor, ...]
    if stacked:
        if view.ndim == 0 or not view.shape[0]:
            return None
        tensors = (view,)
    elif isinstance(view, (list, tuple)) and view:
        tensors = tuple(view)
    else:
        return None
    first = tensors[0]
    if not isinstance(first, torch.Tensor) or first.device.type != "npu":
        return None
    if not first.nbytes:
        return None
    # Only accept packed FP4 expert lists. Both sides are already cast and
    # each allocation's format and physical byte count are checked below.
    spec = getattr(view, "nz_cast_spec", None)
    if spec is not None and (
        stacked or first.dtype != torch.uint8 or not isinstance(spec, NzCastSpec) or spec != fp4_packed_nz()
    ):
        return None
    fmt = _npu_format(first)
    for tensor in tensors:
        if not isinstance(tensor, torch.Tensor) or tensor.device != first.device:
            return None
        # Raw copies bypass both dtype conversion and format-aware unpacking.
        if not _is_raw_copy_row_pair(first, tensor) or tensor.storage_offset() != 0:
            return None
        if not _storage_matches_logical(tensor) or _npu_format(tensor) != fmt:
            return None
    if stacked:
        if not _rows_are_physically_packed(view):
            return None
        base = first.data_ptr()
        size = first.nbytes // len(view)
        addresses = tuple(base + slot * size for slot in range(len(view)))
    else:
        size = first.nbytes
        addresses = tuple(t.data_ptr() for t in tensors)
    return _RegisteredView(view, tensors, addresses, size, first.shape, first.dtype, spec)


class RegisteredWorkspaceCopy:
    """One layer's D2D tables for the lifetime of its weights and receive buffer.

    The owner must retire the registration before changing tensor layouts or
    replacing storage. Pointer guards also reject stale bindings between calls.
    """

    def __init__(self, dst: list[_RegisteredView], src: list[_RegisteredView]):
        self._dst = dst
        self._src = src
        self._dst_addresses = np.asarray([v.addresses for v in dst], dtype=np.int64)
        self._src_addresses = np.asarray([v.addresses for v in src], dtype=np.int64)
        self._sizes = np.asarray([v.row_bytes for v in dst], dtype=np.int64)[:, None]
        self._tiled = None
        if HAS_TRITON and get_current_hardware_profile().supports(HardwareCapability.EPLB_TILED_COPY):
            # Loading ops while importing the EPLB communicator creates a cycle.
            from vllm_ascend.ops.triton.eplb_copy import TiledWorkspaceCopy

            self._tiled = TiledWorkspaceCopy.try_create(
                self._dst_addresses, self._src_addresses, self._sizes, dst[0].tensors[0].device
            )
        # All selection lengths share the same backing arrays. Caching separate
        # full tables for each length would use quadratic space in expert count.
        self._scratch = np.empty((3, self._dst_addresses.size), dtype=np.int64)
        self._tables: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, tuple[torch.Tensor, ...]]] = {}
        self._lock = threading.Lock()

    @classmethod
    def try_create(cls, dst: Sequence[Any], src: Sequence[Any]) -> "RegisteredWorkspaceCopy | None":
        """Return no registration when the views need the format-aware path."""
        if not dst or len(dst) != len(src):
            return None
        targets: list[_RegisteredView] = []
        sources: list[_RegisteredView] = []
        intervals: list[tuple[int, int]] = []
        for weights, buffers in zip(dst, src):
            target = _register_view(weights)
            source = _register_view(buffers)
            if target is None or source is None or target.cast_spec != source.cast_spec:
                return None
            if len(target.addresses) != len(source.addresses):
                return None
            if targets and len(target.addresses) != len(targets[0].addresses):
                return None
            if not _is_raw_copy_row_pair(weights[0], buffers[0]):
                return None
            if _view_npu_format(weights) != _view_npu_format(buffers):
                return None
            targets.append(target)
            sources.append(source)
            for registered in (target, source):
                if registered.tensors[0].device != targets[0].tensors[0].device:
                    return None
                intervals.extend((p, p + registered.row_bytes) for p in registered.addresses)
        # Even distinct Tensor objects can alias. Require independent slots
        # before using raw D2D copies for arbitrary future permutations.
        intervals.sort()
        if any(left[1] > right[0] for left, right in zip(intervals, intervals[1:])):
            return None
        return cls(targets, sources)

    def _submit(self, op: Any, dst_rows: Sequence[int], src_rows: Sequence[int]) -> None:
        count = len(dst_rows)
        tables = self._tables.get(count)
        if tables is None:
            shape = (len(self._dst), count)
            src, dst, sizes = self._scratch[:, : len(self._dst) * count]
            args = (torch.from_numpy(src), torch.from_numpy(dst), torch.from_numpy(sizes))
            tables = (src.reshape(shape), dst.reshape(shape), sizes.reshape(shape), args)
            self._tables[count] = tables
        src_out, dst_out, sizes_out, descriptors = tables
        self._src_addresses.take(src_rows, axis=1, out=src_out)
        self._dst_addresses.take(dst_rows, axis=1, out=dst_out)
        sizes_out[:] = self._sizes
        op(*descriptors, _D2D)

    def try_copy(
        self, dst: Sequence[Any], dst_rows: Sequence[int], src: Sequence[Any], src_rows: Sequence[int]
    ) -> bool:
        """Select the current mapping, preserving repeated sources and ordered overwrites."""
        count = len(dst_rows)
        if count != len(src_rows) or len(dst) != len(self._dst) or len(src) != len(self._src):
            return False
        if not count:
            return True
        slots = self._dst_addresses.shape[1]
        if count > slots:
            return False
        if min(dst_rows) < 0 or max(dst_rows) >= slots or min(src_rows) < 0 or max(src_rows) >= slots:
            return False
        for registered, view in zip(self._dst, dst):
            if not registered.matches(view, dst_rows):
                return False
        for registered, view in zip(self._src, src):
            if not registered.matches(view, src_rows):
                return False
        if self._tiled is not None:
            # Both raw-pointer paths launch on the current device. Let copy_
            # handle a different device instead of submitting to the wrong stream.
            if torch.npu.current_device() != self._dst[0].tensors[0].device.index:
                return False
            if self._tiled.submit(dst_rows, src_rows):
                return True
        op = _batch_memcpy_op()
        if op is None:
            return False
        # NumPy and dispatch can release the GIL. D2D consumes the CPU tables
        # before returning, even though the device copies finish asynchronously.
        with self._lock:
            self._submit(op, dst_rows, src_rows)
        return True


def copy_rows_swap_blocks(
    dst: Sequence[Any],
    dst_rows: Sequence[int],
    src: Sequence[Any],
    src_rows: Sequence[int],
) -> bool:
    """Copy every ``dst[i] <- src[j]`` pair with one D2D batch memcpy.

    Returns ``False`` when the pair set needs the format-aware ``copy_`` path
    (strided rows, mismatched schema, a parameterized NZ cast, padded NZ
    storage, or a source/destination NPU format mismatch); the caller must
    then run that path instead. Row pairs that alias are skipped, and an
    empty selection succeeds without touching the device.
    """
    if not dst_rows:
        return True
    if len(dst) != len(src):
        return False
    if _has_parameterized_cast(dst) or _has_parameterized_cast(src):
        return False
    for weights, buffers in zip(dst, src):
        if not _view_supports_raw_copy(weights) or not _view_supports_raw_copy(buffers):
            return False
        # A raw copy moves the bytes without going through the format-aware
        # ``copy_``; a source and destination in different NPU formats (e.g.
        # ND vs FRACTAL_NZ) must take the format-aware path instead.
        if _view_npu_format(weights) != _view_npu_format(buffers):
            return False

    src_ptrs: list[int] = []
    dst_ptrs: list[int] = []
    sizes: list[int] = []
    for weights, buffers in zip(dst, src):
        for dst_row_idx, src_row_idx in zip(dst_rows, src_rows):
            dst_row = weights[dst_row_idx]
            src_row = buffers[src_row_idx]
            if not _is_raw_copy_row_pair(dst_row, src_row):
                return False
            dst_ptr = dst_row.data_ptr()
            src_ptr = src_row.data_ptr()
            if dst_ptr == src_ptr:
                continue
            dst_ptrs.append(dst_ptr)
            src_ptrs.append(src_ptr)
            sizes.append(dst_row.nbytes)

    if not dst_ptrs:
        return True
    swap_blocks_batch = _batch_memcpy_op()
    if swap_blocks_batch is None:
        return False
    # Pointer and size tables must live on the host: the C++ batch memcpy
    # reads them from the CPU, so never let an ambient default device move
    # them onto the accelerator.
    swap_blocks_batch(
        torch.tensor(src_ptrs, dtype=torch.int64, device="cpu"),
        torch.tensor(dst_ptrs, dtype=torch.int64, device="cpu"),
        torch.tensor(sizes, dtype=torch.int64, device="cpu"),
        _D2D,
    )
    return True
