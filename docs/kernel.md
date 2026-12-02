# Fused RMSNorm

For a row x of width H, with learned weight w and epsilon e:

```
y[i] = w[i] * x[i] / sqrt(sum_j(x[j]^2) / H + e)
```

The reference converts activations to float32 for reduction and normalization, then casts to the activation dtype before applying the learned weight. The Triton path mirrors this operation order. It reads the row and weight vector, computes a parallel sum of squares, then writes the result in one kernel. For hidden dimensions that are not powers of two, masked elements contribute zero and the divisor remains H, not the padded block size.

One Triton program per row offers parallelism across batch and sequence dimensions. The reduction is local to that program; no atomic operation or inter-program synchronization is required. The implementation is simple rather than autotuned. For wide hidden layers, register pressure, warp count, memory bandwidth and occupancy can change the optimal strategy. Contiguity conversions may also cost more than the fused operation saves.

The `FusedRMSNorm` adapter preserves the original learned parameter. It replaces only known Hugging Face Qwen2/Qwen3/Llama norm classes and uses a reference fallback on CPU or mismatched dtypes. It is an inference experiment, not a general autograd operator. GPU tests use random activations and weights at several non-power-of-two and power-of-two widths. The microbenchmark validates correctness before recording timings with CUDA events.

Further experiments: vary row count and hidden dimension, compare against the model's original normalization and PyTorch compilation, inspect kernel duration in the whole-model trace, and profile memory throughput with Nsight Compute. A kernel speedup should be reported separately from end-to-end throughput.
