# EPLB workspace copy

## Description

`RegisteredWorkspaceCopy.try_copy` commits received expert rows to the model on
950PR and 950DT products with Triton. Each vector program transfers one 128 KiB
tile. Equal tile sizes distribute large projections and smaller scales across
the same grid.

For selected row pair `(d, s)`, weight view `v` and byte offset `b` in that
view, the result is `dst[v][d][b] = src[v][s][b]`. All other rows retain their
previous values. A raw copy preserves the packed representation.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `dst` | Output | Registered live expert rows | Matching source dtype | Packed ND or unpadded NZ |
| `src` | Input | Registered receive buffers | Matching destination dtype | Same layout as destination |
| `dst_rows` | Input | Unique target slots | Sequence of integers | Host |
| `src_rows` | Input | Source slots in target order, including repeats | Sequence of integers | Host |
| `ptrs` | Internal input | One array of source tile addresses followed by destination tile addresses | int64 | Contiguous NPU tensor |
| `TILE_BYTES` | Attribute | Bytes per program | Integer | 131072 |

## Constraints

Registration checks layout, physical sizes and non-overlapping ranges on one
device. The owner retains both sets of allocations through the consumed event.
An allocation can hold multiple tiles. Each tile fits inside a single row.

Both index sequences must have the same length and refer to valid slots. Each
view must contain whole tiles per row. The vector path needs at least 32
selected row and view pairs. Smaller selections, partial tiles, repeated target
indices and graph capture use the existing ordered copy path. The caller falls
back to PyTorch if registration or the address checks fail.

Each invocation gathers tile addresses into a fresh pinned CPU tensor and
uploads it on the current stream. The kernel runs on that stream before the
existing consumer event. No device synchronization is required between layers.
The grid length changes with the mapping. Only the aligned int64 pointer
argument and fixed tile size participate in compilation. Eager registration
launches the kernel once per device using two private scratch tiles.
Graph-enabled workers register the same variant during JIT warmup.

## Origin and Differences

The existing [batch copy utility](../batch_memcpy.py) assigns a variable-size
copy to each program. The EPLB implementation expands registered addresses
into fixed tiles once so all programs can issue an unmasked load and store.
It leaves the original utility and its callers unchanged.

## Test Cases

The A5 test covers two packed FP4 projections of 2048 × 2048 and 4096 × 512
bytes, and two scale tensors of 2048 × 64 × 2 and 4096 × 16 × 2 bytes.
It compares all 65 slots byte for byte with ordered copies across multiple
submissions and exercises buffer reuse on a second stream.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_eplb_copy.py
```
