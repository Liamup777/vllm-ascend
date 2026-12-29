# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import unittest
from unittest.mock import MagicMock, patch

import torch

from vllm_ascend.distributed.eplb import workspace_copy


def _register(dst, src, *, padded=None, nz=None):
    with (
        patch.object(torch.Tensor, "device", MagicMock(type="npu")),
        patch.object(
            workspace_copy.torch_npu,
            "get_storage_size",
            side_effect=lambda t: t.numel() + int(t is padded),
            create=True,
        ),
        patch.object(
            workspace_copy.torch_npu,
            "get_npu_format",
            side_effect=lambda t: 29 if t is nz else 2,
            create=True,
        ),
    ):
        return workspace_copy.RegisteredWorkspaceCopy.try_create(dst, src)


class RegisteredWorkspaceCopyTest(unittest.TestCase):
    def setUp(self):
        self.op = MagicMock()
        patcher = patch.object(workspace_copy, "_batch_memcpy_op", return_value=self.op)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_dynamic_selections_reuse_cpu_descriptors_across_sizes(self):
        dst = [torch.zeros(3, 8), [torch.zeros(4, dtype=torch.uint8) for _ in range(3)]]
        src = [torch.ones(3, 8), [torch.ones(4, dtype=torch.uint8) for _ in range(3)]]
        plan = _register(dst, src)
        # Switching lengths changes the boundaries between differently sized
        # views. Duplicate experts can read the same receive slot twice.
        tables = []
        for targets, sources in (([0, 2], [1, 1]), ([1], [2]), ([1, 0], [0, 2])):
            with torch.device("meta"):
                self.assertTrue(plan.try_copy(dst, targets, src, sources))
            src_ptrs, dst_ptrs, sizes, direction = self.op.call_args.args
            self.assertEqual(direction, workspace_copy._D2D)
            for table in (src_ptrs, dst_ptrs, sizes):
                self.assertEqual((table.device.type, table.dtype, table.ndim), ("cpu", torch.int64, 1))
            self.assertEqual(src_ptrs.tolist(), [v[i].data_ptr() for v in src for i in sources])
            self.assertEqual(dst_ptrs.tolist(), [v[i].data_ptr() for v in dst for i in targets])
            self.assertEqual(sizes.tolist(), [v[i].nbytes for v in dst for i in targets])
            tables.append((src_ptrs.data_ptr(), dst_ptrs.data_ptr(), sizes.data_ptr()))
        self.assertEqual(len(set(tables)), 1)
        self.assertEqual(self.op.call_count, 3)

    def test_registration_checks_every_expert_and_rejects_overlapping_storage(self):
        dst = [[torch.zeros(8) for _ in range(2)]]
        src = [[torch.ones(8) for _ in range(2)]]
        self.assertIsNone(_register(dst, src, padded=dst[0][1]))
        self.assertIsNone(_register(dst, src, nz=src[0][1]))
        self.assertIsNone(_register(dst, [[src[0][0], torch.ones(4)]]))
        self.assertIsNone(_register(dst, [[src[0][0], dst[0][0].view(8)]]))
        self.assertIsNone(_register([torch.zeros(2, 8)[:, :4]], [torch.ones(2, 4)]))

    def test_packed_fp4_needs_matching_recipes_and_unpadded_storage(self):
        class ExpertList(list):
            nz_cast_spec = None

        dst = [ExpertList([torch.zeros(8, dtype=torch.uint8)])]
        src = [ExpertList([torch.ones(8, dtype=torch.uint8)])]
        spec = workspace_copy.NzCastSpec(customize_dtype=torch.float8_e4m3fn, input_dtype=42)
        with patch.object(workspace_copy, "fp4_packed_nz", return_value=spec):
            dst[0].nz_cast_spec = spec
            self.assertIsNone(_register(dst, src))
            src[0].nz_cast_spec = spec
            self.assertIsNone(_register(dst, src, padded=src[0][0]))
            plan = _register(dst, src)
            self.assertTrue(plan.try_copy(dst, [0], src, [0]))
            src[0].nz_cast_spec = workspace_copy.NzCastSpec()
            self.assertFalse(plan.try_copy(dst, [0], src, [0]))
            self.assertIsNone(_register(dst, src))
        self.op.assert_called_once()

    def test_replaced_members_and_rebound_storage_never_submit_stale_addresses(self):
        dst = [torch.zeros(2, 4)]
        src = [[torch.ones(4), torch.ones(4)]]
        plan = _register(dst, src)
        self.assertFalse(plan.try_copy([torch.zeros_like(dst[0])], [0], src, [1]))
        old_member = src[0][1]
        src[0][1] = torch.ones(4)
        self.assertFalse(plan.try_copy(dst, [0], src, [1]))
        src[0][1] = old_member
        dst[0].set_(torch.empty_like(dst[0]))
        self.assertFalse(plan.try_copy(dst, [0], src, [1]))
        self.op.assert_not_called()

    def test_same_address_layout_changes_invalidate_registration(self):
        for change in ("resize", "transpose", "dtype"):
            with self.subTest(change=change):
                dst = [torch.zeros(2, 4, 4)]
                src = [[torch.ones(4, 4), torch.ones(4, 4)]]
                plan = _register(dst, src)
                tensor = dst[0] if change == "resize" else src[0][1]
                address = tensor.data_ptr()
                if change == "resize":
                    tensor.resize_(2, 2, 2)
                elif change == "transpose":
                    tensor.transpose_(0, 1)
                else:
                    tensor.data = tensor.view(torch.int32)
                self.assertEqual(tensor.data_ptr(), address)
                self.assertFalse(plan.try_copy(dst, [0], src, [1]))
        self.op.assert_not_called()

    def test_declines_invalid_selections_and_does_not_retry_a_failed_submission(self):
        dst, src = [torch.zeros(3, 4)], [torch.ones(3, 4)]
        plan = _register(dst, src)
        self.assertTrue(plan.try_copy(dst, [], src, []))
        for targets, sources in (([1], []), ([0], [-1]), ([3], [1])):
            self.assertFalse(plan.try_copy(dst, targets, src, sources))
        self.op.assert_not_called()
        self.op.side_effect = RuntimeError("partial submission")
        with self.assertRaisesRegex(RuntimeError, "partial submission"):
            plan.try_copy(dst, [0], src, [1])
        self.assertEqual(self.op.call_count, 1)
