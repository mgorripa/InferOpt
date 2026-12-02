# Measurement protocol

## Controls

Keep model revision, tokenizer, attention implementation, prompt IDs, decode length, batch size, GPU, driver, package versions, and power/thermal conditions fixed. Run one variant per fresh process. The default prompt collection is small and repeated to fill requested token length; this controls shape, but is not a production traffic distribution.

The baseline uses the Hugging Face eager generation API with SDPA and a dynamic KV cache (automatic compilation disabled). Compare static to eager to isolate the cache change, then compiled to static to isolate compilation. The quantization variants keep FP16 compute for non-quantized components; the INT8 path may handle outlier activations in higher precision. NF4 is not the same format as FP4. ModelOpt PTQ is a distinct flow.

## Timing

Synchronize CUDA before and after timing. Warm up all variants and report first-call latency separately. Use at least ten timed repetitions for exploratory comparison; use 50–100 or more for meaningful tail estimates, and repeat runs in shuffled order to check thermal/order effects. P95 with five observations is descriptive, not a reliable service tail estimate.

The decode workload forces the same number of output tokens and disables sampling. This is not equivalent to real requests with variable EOS. The TTFT callback records host delivery, not a GPU-only prefill measurement. It is timed separately because copying tokens to host changes the execution path. Streaming TPOT includes per-step host transfer and finalization overhead; it is a proxy rather than a server inter-token latency distribution. Tokenization, model loading and network transport are outside the primary measurement window.

Peak CUDA allocator values include persistent weights, warmed caches and temporary allocations within the non-streaming window. They exclude other processes, CUDA context and external allocators; a memory budget in `select` constrains this proxy only. Cold compile-time peaks are not included. The separate profiler run is diagnostic and should not supply benchmark wall times.

## Quality and correctness

Evaluate the same held-out sentences with next-token cross entropy. For tokens 1..T-1, NLL = -sum(log p(token[t] | previous tokens)). PPL = exp(total NLL / total evaluated tokens). Compare relative PPL against a measured baseline. The corpus is intentionally tiny and written for smoke validation; increase its representativeness and test downstream tasks before production use.

The kernel tests check the output against the reference on identical inputs. For a stronger model-level equivalence experiment, compare greedy sequences and per-token logits (allow numerical tolerances); quantized models may legitimately diverge. `tests/test_hf.py` checks cache equivalence for a tiny decoder; it does not prove equivalence for every downloaded model.

## Interpreting data

- A faster microbenchmark may not matter at model scale if normalization consumes little wall time.
- Cache recomputation should grow with context, but a static cache can do unnecessary work on unused positions depending on attention backend.
- Compilation can lose for small workloads or when repeated recompilation dominates.
- Packed weights may save memory without improving throughput because of dequantization, launch overhead, and hardware support.
- Tensor parallelism trades local computation and memory for communication; speedup is not guaranteed.

Keep unsuccessful runs. Do not omit a variant because it performs worse, or report hypothetical improvements as measurements.
