# InferOpt

### A measurement-driven approach to LLM inference optimization

**PyTorch · Triton · TorchDynamo · Hugging Face · NVIDIA Model Optimizer · TensorRT-LLM**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6%2B-EE4C2C)](https://pytorch.org/)
[![Platform](https://img.shields.io/badge/GPU-NVIDIA-76B900)](https://developer.nvidia.com/cuda-zone)
[![Status](https://img.shields.io/badge/status-experimental-blue)](#validation-status)

## Motivation

Model inference is an interesting systems problem because the same network can behave very differently depending on how its computation is represented, scheduled and mapped to hardware. Reducing the number of bits in a weight tensor does not necessarily reduce end-to-end latency. A KV cache avoids recomputation but consumes memory; a static cache makes compilation easier but reserves capacity upfront. A fast individual kernel can also disappear into the noise of the complete decode loop.

InferOpt explores these trade-offs through controlled experiments. The central question is not simply *which optimization is fastest?* It is **which configuration is best for a given workload, device and quality budget?**

The project combines model-graph inspection, inference benchmarking, a custom GPU kernel and a constrained configuration selector. It is deliberately a small experimental platform rather than another model-serving framework. The goal is to make each performance result traceable to a concrete change in the execution path.

## Architecture

```mermaid
flowchart TD
    A[Hugging Face causal LM] --> B[Model loader and hardware checks]
    B --> G[Fixed-shape graph export]
    B --> C[Isolated experiment workers]
    C --> D1[Eager / dynamic KV cache]
    C --> D2[Static KV cache / compiled decode]
    C --> D3[INT8 / NF4 packed weights]
    C --> D4[Custom Triton RMSNorm]
    D1 --> E[Timing, memory, quality]
    D2 --> E
    D3 --> E
    D4 --> E
    E --> F[Raw JSON and report]
    F --> H[Constrained configuration selector]
    A -. optional .-> I[ModelOpt PTQ and unified HF export]
    I -. compatible runtime .-> J[TensorRT-LLM benchmark]
```

Each variant runs in a new process. This avoids retaining model weights, allocator state or compilation state from the preceding experiment. A failed variant is recorded with a diagnostic log; the remaining experiments continue. The selector consumes measured data, not a hand-written table of expected speedups.

## Experiment design

| Variant | What changes | Research question |
|---|---|---|
| `fp32` / `fp16` / `bf16` | Floating-point precision | How does precision affect compute and memory? |
| `no-cache` | Disable KV cache | What is the cost of recomputing the prefix? |
| `static` | Static KV cache, compilation disabled | What does fixed cache allocation cost on its own? |
| `compiled` | Static cache and automatic `torch.compile` decode | Does shape stability make decode faster after warmup? |
| `int8` | bitsandbytes 8-bit linear layers | Is memory reduction worth the kernel overhead? |
| `int4` | bitsandbytes NF4 weights, FP16 compute | What happens at more aggressive weight compression? |
| `triton-norm` | Replace supported decoder RMSNorm modules | Does kernel fusion improve the full model, not just the microbenchmark? |

ModelOpt quantization/export and TensorRT-LLM runtime experiments are separate optional workflows. They are not silently substituted for PyTorch runs or ranked with incomparable memory metrics.

## Quick start

### 1. Prepare an environment

Linux with an NVIDIA GPU is recommended for the full experiment. Python 3.11 or 3.12 is a practical starting point. Install a CUDA-enabled PyTorch build compatible with your driver using the [official installation selector](https://pytorch.org/get-started/locally/). On a managed GPU runtime, check its existing PyTorch build first rather than overwriting it unnecessarily.

```bash
python -m venv .venv
source .venv/bin/activate
# Install the appropriate PyTorch build before the next command.
python -m pip install -e '.[llm,quant,plot,dev]'
python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'
nvidia-smi
```

Linux CUDA builds of PyTorch typically include a compatible Triton dependency. Check `python -c 'import triton; print(triton.__version__)'`. Do not upgrade Triton independently of PyTorch unless the compatibility requirements are known.

### 2. Establish a baseline

The default is the public `Qwen/Qwen2.5-0.5B` base model, chosen to make iteration on modest GPUs practical. The first invocation downloads the weights. No API key is required for this public model. For final results, use the same immutable model commit across all runs (`--revision <commit-sha>`).

```bash
inferopt bench --variants fp16 no-cache static \
  --batch 1 --prompt-tokens 128 --new-tokens 32 \
  --warmup 2 --repeats 5 --out results/baseline.json
```

### 3. Compare optimizations

```bash
inferopt bench --variants fp16 static compiled int8 int4 triton-norm \
  --batch 1 --prompt-tokens 128 --new-tokens 32 \
  --warmup 3 --repeats 10 --out results/optimized.json
inferopt report --input results/optimized.json --out results/optimized
```

Compilation can take substantially longer on the initial run. Cold generation latency is retained separately. Inspect the compile counters and worker log to establish whether Dynamo captured graphs; the variant name indicates the requested path, not proof of successful compilation. Try longer sequences and larger batches after confirming the initial experiment.

### 4. Inspect the model graph

```bash
inferopt graph --length 32 --out results/graph
cat results/graph/summary.json
```

This exports a fixed-shape, logits-only prefill using `torch.export` and inventories operators in the resulting graph. It does not claim to export an arbitrary dynamic autoregressive loop. `--save-program` additionally stores the exported program, including model parameters; omit it when storage is limited.

### 5. Validate and profile the custom kernel

```bash
python -m pytest -q -m gpu
inferopt kernel --rows 128 --hidden 896 --out results/rmsnorm.json
inferopt profile --variant triton-norm --out results/triton-trace.json
```

The profile command writes a Chrome trace and an operator table. Open the trace using [Perfetto](https://ui.perfetto.dev/) to inspect CPU launches, CUDA kernels and memory events. See [kernel design](docs/kernel.md) for the arithmetic and correctness checks.

### 6. Select a configuration

```bash
inferopt select --input results/optimized.json --memory-gib 8 \
  --max-ppl-increase 0.05 --max-latency-ms 2000 \
  --objective throughput --out results/selection.json
```

The example constraints are user-specified experiment settings, not measured device capabilities or an SLA claim. The selector rejects unavailable or invalid measurements, refuses mixed workloads and requires a measured FP16 reference. If no configuration satisfies the constraints, it returns no winner instead of picking an infeasible one.

### 7. Expand the workload matrix

```bash
bash scripts/run_matrix.sh
```

This runs a batch-size/prompt-length matrix and writes a separate report for each workload. Change `MODEL` and `DEVICE` through environment variables. Run the baseline on each new device before interpreting results.

## What is measured?

| Metric | Definition |
|---|---|
| Throughput | Generated tokens / median synchronized generation wall time |
| P50/P95 latency | Median and interpolated 95th percentile of repeated calls |
| Cold latency | First generation, including any first-use compilation or kernel setup |
| TTFT | Host-observed time until the first generated token is delivered to a streamer |
| TPOT | Mean time between subsequent tokens in the separate streaming run |
| Peak allocated/reserved | PyTorch CUDA allocator statistics during warmed, non-streaming inference |
| Perplexity | Token-weighted next-token loss on a small, separate original text corpus |
| Kernel time | Median CUDA-event time per call across grouped launches |

The timing path fixes generated length and uses greedy decoding. Prompt tokens are identical across variants (the token-ID hash is recorded). The TTFT experiment is separate from throughput to avoid adding streaming synchronization to the primary benchmark. See [methodology](docs/methodology.md) for the limitations of each measurement.

## Implementation notes

**RMSNorm fusion.** The Triton implementation assigns one program to one activation row, loads the hidden dimension with a mask, reduces squared activations in FP32 and writes the weighted normalized output. The model integration replaces only known Qwen/Llama RMSNorm classes and reuses their weights. Numerical comparison against a PyTorch reference precedes kernel timing.

**Graph representation.** A logits-only wrapper defines a stable export boundary, while the compiled variant uses Transformers' static-cache compilation support. Export and execution are distinct experiments: an ATen graph inventory is not evidence that every operator has been fused.

**Optimization selector.** For each successful configuration, the selector checks memory, quality degradation relative to a baseline and optional P95 latency. It then ranks feasible configurations by the selected objective. With `n` measured configurations, sorting takes O(n log n) time. The selector does not predict performance on hardware it has not measured.

**Deployment.** [NVIDIA runtime notes](docs/nvidia.md) describe the optional ModelOpt FP8/INT4-AWQ calibration and unified Hugging Face export, followed by TensorRT-LLM evaluation. A runtime that understands the quantized format is required to realize hardware-level benefits.

## Repository layout

```text
InferOpt/
├── src/inferopt/
│   ├── benchmark.py      # Isolated inference experiment
│   ├── cli.py            # CLI and worker orchestration
│   ├── config.py         # Workloads and optimization variants
│   ├── graph.py          # torch.export and operator inventory
│   ├── kernels.py        # Reference and model integration
│   ├── triton_impl.py    # Fused GPU RMSNorm
│   ├── kernel_bench.py   # Kernel correctness and event timing
│   ├── metrics.py        # Timing, streaming, perplexity
│   ├── model.py          # Loading and generation configuration
│   ├── profile.py        # CPU/CUDA traces
│   ├── prompts.py        # Fixed, original experimental inputs
│   ├── report.py         # Markdown, CSV and optional plot
│   └── selector.py       # Constrained ranking
├── scripts/             # Matrix runner, ModelOpt, TensorRT-LLM
├── tests/               # CPU, optional HF and GPU tests
├── docs/                # Methodology, setup and design notes
├── benchmarks/          # Validation record, not fabricated results
└── .github/workflows/   # CPU test automation
```

## Validation status

The repository contains runnable implementation code and automated checks. The initial CPU validation record is in [benchmarks/validation.md](benchmarks/validation.md). GPU performance and model-level integration results must be collected on a suitable environment; no speedup or memory-reduction claim is made without measurements.

Run the tests:

```bash
python -m pytest -q
```

The CPU tests cover metric aggregation, quality-loss calculation, selector constraints, deterministic inputs, RMSNorm reference semantics, graph export and report generation. Optional Hugging Face tests create a tiny random decoder locally, without downloading weights. CUDA tests validate the actual Triton implementation over several hidden dimensions.

## Limitations and next experiments

- A small held-out text corpus is a diagnostic, not a general language-model accuracy benchmark. Expand evaluation with a representative corpus before making quality claims.
- CUDA allocator memory is not full process or device memory. Collect NVML data and peak compilation memory for deployment planning.
- The single-GPU PyTorch path does not implement tensor or sequence parallelism. The optional TensorRT-LLM runner exposes tensor-parallel size through the runtime; multi-GPU behavior needs separate validation.
- RMSNorm is forward-only and targets a limited family of decoder implementations. It is not a general training kernel or a replacement for optimized attention.
- Future experiments include fused residual + RMSNorm, tiled attention with explicit KV-cache layout, CUDA graph capture, sensitivity-aware quantization and multi-GPU communication profiling.

## References

- [PyTorch export](https://docs.pytorch.org/docs/stable/export.html) and [torch.compile](https://docs.pytorch.org/docs/stable/generated/torch.compile.html)
- [Hugging Face inference optimization](https://huggingface.co/docs/transformers/main/llm_optims)
- [Triton programming tutorials](https://triton-lang.org/main/getting-started/tutorials/)
- [bitsandbytes quantization](https://huggingface.co/docs/transformers/main/quantization/bitsandbytes)
- [NVIDIA Model Optimizer](https://github.com/NVIDIA/Model-Optimizer)
- [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM)
- [Root Mean Square Layer Normalization (Zhang and Sennrich, 2019)](https://arxiv.org/abs/1910.07467)

---

*An experiment is useful even when an optimization loses. The important part is understanding why.*
