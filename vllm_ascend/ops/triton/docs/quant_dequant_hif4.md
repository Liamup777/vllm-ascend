# HiF4 activation rounding for the DeepSeek V4.1 Indexer

The eager A5 accuracy simulation rounds post-RoPE query and key tensors along
the head dimension. The shared activation dispatch accepts floating-point Q or K
and returns a new tensor with the input shape and dtype (an empty input can be
returned directly). For contiguous BF16 NPU inputs with a last dimension
divisible by 64 and up to 4,000,000 elements, it calls the Triton activation
kernel; other inputs use the PyTorch implementation. Each independent group of
64 values shares hierarchical scales. The output contains the rounded values
in BF16 for cache writes or floating-point scoring.

The Indexer passes `modelslim_precision=True` to match ModelSlim's per-block
activation quantizer. The block scale and its reciprocal have explicit BF16
rounding. Sub-block threshold comparisons and mantissa rounding use FP32,
including when the original activations are BF16. The default mode retains
the intermediate rounding used by the routed experts.

The kernel and its launcher come from
[Liamup777/vllm-ascend, commit 5da8ff0b6](https://github.com/Liamup777/vllm-ascend/blob/5da8ff0b670249490ae7c97f6be24501775e0aa1/vllm_ascend/ops/triton/hif4_dequant.py#L662-L760).
One program processes 16 groups, masking the final partial tile.
The A5 regression test compares the public dispatch with eager PyTorch on Q and
K shapes, zero groups, strided inputs and either side of the dispatch threshold.

```bash
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_quant_dequant_hif4.py
```
