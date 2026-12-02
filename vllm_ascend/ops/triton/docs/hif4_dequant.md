# HiF4 routed expert decoding and activation rounding

The DSV4.1 A5 simulation uses the active expert decoder and activation
quantize-dequantize routines from
[Liamup777/vllm-ascend at 5da8ff0b6](https://github.com/Liamup777/vllm-ascend/blob/5da8ff0b670249490ae7c97f6be24501775e0aa1/vllm_ascend/ops/triton/hif4_dequant.py).

The loader repacks device-layout FP32 scale words into the reference decoder's
byte and bit order. Packed weights retain their checkpoint axes
(expert, output, input / 2). Each scale word covers 64 input values. The
decoder accepts counts or cumulative counts, returns BF16 weights and leaves
inactive expert slices unwritten. Grouped matmul only consumes active slices.
Input activations to both expert projections go through the reference HiF4
round trip. Contiguous BF16 NPU inputs aligned to 64 channels with up to
4,000,000 elements use the fused activation kernel; other inputs use PyTorch.

Run the device regression cases with
`pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hif4_routed_reference.py`.
