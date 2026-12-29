# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import unittest
from unittest.mock import Mock, patch

import torch

from vllm_ascend.distributed.eplb import copy_rows
from vllm_ascend.ops.fused_moe.routed_experts import EplbExpertTensorList
from vllm_ascend.ops.triton.copy_rows import (
    _BLOCK_BYTES,
    _MAX_CHUNKS,
    BYTES_PER_UINT64,
    partition_u64_chunks,
)
from vllm_ascend.quantization.nz import NzCastSpec, fp4_packed_nz


class PartitionU64ChunksTest(unittest.TestCase):
    def test_empty_and_zero_byte_inputs(self):
        self.assertEqual(partition_u64_chunks([], [], [], 48), ([], [], []))
        self.assertEqual(partition_u64_chunks([64], [128], [0], 48), ([], [], []))

    def test_small_or_already_parallel_tasks_stay_whole(self):
        for sizes in ([64, 128], [_BLOCK_BYTES * 2] * (_MAX_CHUNKS + 4)):
            with self.subTest(tasks=len(sizes)):
                stride = max(sizes)
                src = [i * stride for i in range(len(sizes))]
                dst = [s + len(sizes) * stride for s in src]
                self.assertEqual(partition_u64_chunks(src, dst, sizes, 48), (src, dst, [n // 8 for n in sizes]))

    def test_large_rows_split_without_gaps_or_crossing_allocations(self):
        size = 4 * 1024 * 1024
        src, dst = [0x10000, 0x1000000], [0x2000000, 0x3000000]
        chunks = partition_u64_chunks(src, dst, [size, size], num_vectorcores=16)
        self.assertGreaterEqual(len(chunks[0]), 16)
        self.assertLessEqual(len(chunks[0]), _MAX_CHUNKS)
        covered = 0
        for s, d, elems in zip(*chunks, strict=True):
            row, offset = divmod(covered, size)
            self.assertEqual((s, d), (src[row] + offset, dst[row] + offset))
            length = elems * BYTES_PER_UINT64
            self.assertEqual(length % _BLOCK_BYTES, 0)
            self.assertLessEqual(offset + length, size)
            covered += length
        self.assertEqual(covered, 2 * size)


class NpuCopyRowsTest(unittest.TestCase):
    def setUp(self):
        def mock_op(name):
            patcher = patch.object(copy_rows, name)
            self.addCleanup(patcher.stop)
            return patcher.start()

        self.can_launch = mock_op("can_launch_triton_copy_rows")
        self.can_launch.return_value = True
        self.launch = mock_op("launch_triton_copy_rows")
        self.get_sdma = mock_op("_batch_memcpy_op")
        self.sdma = self.get_sdma.return_value
        self.src = torch.arange(32, dtype=torch.float32).reshape(4, 8)
        self.dst = torch.zeros_like(self.src)

    def test_triton_batches_mixed_views_with_partial_fallback(self):
        dst = [self.dst, EplbExpertTensorList(torch.zeros(4) for _ in range(4))]
        src = [self.src, EplbExpertTensorList(torch.ones(4) for _ in range(4))]
        strided = torch.zeros(4, 8, 4).transpose(1, 2)
        other = torch.ones_like(strided)
        targets, sources = [0, 3, 2], [1, 1, 0]
        fallback = Mock()

        copy_rows.npu_copy_rows([*dst, strided], targets, [*src, other], sources, fallback=fallback)

        self.launch.assert_called_once_with(
            [v[i].data_ptr() for v in src for i in sources],
            [v[i].data_ptr() for v in dst for i in targets],
            [32] * 3 + [16] * 3,
            self.dst.device,
        )
        self.sdma.assert_not_called()
        fallback.assert_called_once_with([strided], targets, [other], sources)

    def test_self_copy_only_warms_up_triton(self):
        views = [EplbExpertTensorList(self.src, fp4_packed_nz()), self.dst]
        ptr = self.dst.data_ptr()
        fallback = Mock()
        copy_rows.npu_copy_rows(views, [0], views, [0], fallback=fallback)
        fallback.assert_not_called()
        copy_rows.npu_copy_rows(views, [0, 1], views, [0, 1], backend="sdma")
        self.launch.assert_called_once_with([ptr], [ptr], [BYTES_PER_UINT64], self.dst.device)
        self.sdma.assert_not_called()

    def test_registered_fp4_gathers_rows_and_rejects_stale_pointers(self):
        def views():
            return [
                EplbExpertTensorList((torch.zeros(16, dtype=torch.uint8) for _ in range(3)), fp4_packed_nz()),
                EplbExpertTensorList(torch.zeros(8, dtype=torch.uint8) for _ in range(3)),
            ]

        src, dst = views(), views()
        with (
            patch.object(copy_rows, "is_npu_view", return_value=True),
            patch.object(copy_rows, "get_current_hardware_profile"),
        ):
            self.assertIs(copy_rows.RegisteredExpertBuffer.bind(src, src), src)
            buffer = copy_rows.RegisteredExpertBuffer.bind(src, dst)

        with (
            patch.object(torch.npu, "current_device", return_value=None),
            patch.object(copy_rows, "PIN_MEMORY", False),
            patch.object(copy_rows, "launch_packed_copy_rows") as launch,
        ):
            copy_rows.npu_copy_rows(dst, [2, 0], buffer, [1, 1])
            table, _ = launch.call_args.args
            self.assertEqual(table[0].tolist(), [[v[1].data_ptr() for v in src]] * 2)
            self.assertEqual(table[1].tolist(), [[v[i].data_ptr() for v in dst] for i in (2, 0)])
            self.assertEqual(table[2].tolist(), [[2, 1]] * 2)

            dst[0][2] = torch.ones_like(dst[0][2])
            copy_rows.npu_copy_rows(dst, [2], buffer, [1])
            self.assertTrue(torch.equal(dst[0][2], src[0][1]))
            launch.assert_called_once()
            self.launch.assert_not_called()

    def test_sdma_keeps_tables_on_cpu_for_forced_and_unaligned_copies(self):
        for backend, width in (("sdma", 8), ("auto", 5)):
            with self.subTest(backend=backend):
                src = torch.ones(3, width, dtype=torch.uint8)
                dst = torch.zeros_like(src)
                self.sdma.reset_mock()
                with torch.device("meta"):
                    copy_rows.npu_copy_rows([dst], [0, 2], [src], [1, 0], backend=backend)
                self.sdma.assert_called_once()
                src_ptrs, dst_ptrs, sizes, direction = self.sdma.call_args.args
                for table in (src_ptrs, dst_ptrs, sizes):
                    self.assertEqual((table.device.type, table.dtype), ("cpu", torch.int64))
                self.assertEqual(sizes.tolist(), [width, width])
                self.assertEqual(direction, copy_rows._DIRECTION_D2D)
        self.launch.assert_not_called()

    def test_missing_sdma_preserves_row_mapping_when_triton_cannot_copy(self):
        self.get_sdma.return_value = None
        for triton, width in ((True, 5), (False, 8)):
            with self.subTest(triton=triton):
                self.can_launch.return_value = triton
                src = torch.arange(3 * width, dtype=torch.uint8).reshape(3, width)
                dst = torch.zeros_like(src)
                copy_rows.npu_copy_rows([dst], [0, 2], [src], [2, 1])
                self.assertTrue(torch.equal(dst[[0, 2]], src[[2, 1]]))
                self.assertEqual(dst[1].count_nonzero(), 0)
        self.launch.assert_not_called()

    def test_unsafe_layouts_use_format_aware_copy(self):
        spec = NzCastSpec(customize_dtype=torch.float8_e4m3fn)
        for case, dst, src in (
            ("row gap", self.dst[:, :4], self.src[:, :4]),
            ("parameterized NZ", EplbExpertTensorList(self.dst, spec), EplbExpertTensorList(self.src, spec)),
            ("dtype mismatch", self.dst, self.src.double()),
        ):
            with self.subTest(case=case):
                self.dst.zero_()
                copy_rows.npu_copy_rows([dst], [0], [src], [1])
                self.assertTrue(torch.equal(dst[0], src[1]))
        self.launch.assert_not_called()
        self.sdma.assert_not_called()

    def test_incompatible_npu_storage_uses_format_aware_copy(self):
        for check, values in (("_view_npu_format", [29, 2]), ("_storage_matches_logical", [False])):
            with self.subTest(check=check), patch.object(copy_rows, check, side_effect=values):
                self.dst.zero_()
                copy_rows.npu_copy_rows([self.dst], [0], [self.src], [1])
                self.assertTrue(torch.equal(self.dst[0], self.src[1]))
        self.launch.assert_not_called()
        self.sdma.assert_not_called()

    def test_address_hazards_preserve_serial_order(self):
        for case, targets, sources, expected in (
            ("write after read", [0, 1], [1, 2], [1, 2]),
            ("read after write", [1, 0], [2, 1], [2, 2]),
            ("write after write", [0, 0], [1, 2], [2, 1]),
        ):
            with self.subTest(case=case):
                weights = self.src.clone()
                copy_rows.npu_copy_rows([weights], targets, [weights], sources)
                self.assertTrue(torch.equal(weights[:2], self.src[expected]))
        self.launch.assert_not_called()
        self.sdma.assert_not_called()

    def test_empty_selection_is_a_noop(self):
        fallback = Mock()
        copy_rows.npu_copy_rows([self.dst], [], [self.src], [], fallback=fallback)
        copy_rows.npu_copy_rows([], [0], [], [0], fallback=fallback)
        self.launch.assert_not_called()
        self.sdma.assert_not_called()
        fallback.assert_not_called()
