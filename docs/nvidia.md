# NVIDIA GPU deployment experiments

## Separate environments

Use a working Linux CUDA PyTorch environment for the core experiments. ModelOpt and TensorRT-LLM may require different PyTorch, CUDA and Transformers versions. Do not install every optional package into the same environment just to satisfy a dependency list. NVIDIA's published containers and support matrix are the preferred starting point for deployment.

## ModelOpt post-training quantization

Install ModelOpt in a compatible environment with this repository on the Python path (`pip install -e . --no-deps`). Install the ModelOpt release documented for that runtime; the optional `modelopt` extra is a convenience, not a tested lockfile.

```bash
python -m pip install 'nvidia-modelopt[torch]'
python scripts/modelopt_ptq.py --format fp8 --out artifacts/qwen-fp8
```

FP8 is restricted by the script to CUDA compute capability 8.9 or newer; a T4 is not suitable. The `int4-awq` option offers another quantization experiment if supported by the installed version and model. The built-in calibration data is only six short texts, suitable for exercising the API, not accuracy evaluation. For actual quality experiments pass `--calibration-jsonl` containing representative separate text samples, e.g. one JSON object per line with a `text` field. NVIDIA examples commonly use substantially more samples. Do not reuse the evaluation set for calibration.

The script calls `modelopt.torch.quantization.quantize` and `export_hf_checkpoint` to produce a unified Hugging Face checkpoint. The checkpoint must be loaded by a runtime that supports its model family and quantization format. The newer unified exporter is used rather than the legacy engine checkpoint path. A successful export alone is not evidence of inference speedup.

## TensorRT-LLM

Follow the [installation documentation](https://nvidia.github.io/TensorRT-LLM/installation/index.html) for a compatible runtime and hardware. The separate runner uses the high-level `LLM` API, which accepts token-ID prompts and exposes tensor-parallel configuration. Start with the unquantized model before attempting quantized checkpoint deployment.

```bash
python -m pip install -e . --no-deps
python scripts/trtllm_bench.py --model Qwen/Qwen2.5-0.5B --out results/trtllm-fp16.json
python scripts/trtllm_bench.py --model artifacts/qwen-fp8 --out results/trtllm-fp8.json
```

For an architecture supported by the installed release, `--tp-size 2` requests runtime-provided tensor parallelism on two visible GPUs; this requires a compatible model partition and sufficient hardware. This repository does not implement its own distributed collectives.

The runner records synchronous wall time and generated token count. It intentionally does not estimate TTFT or process memory from unavailable instrumentation. Do not merge these records into the PyTorch selector schema. The quantized and unquantized tokenizer IDs should be checked using the recorded prompt hash.

## Compatibility and troubleshooting

- Check `nvidia-smi`, compute capability, PyTorch CUDA build, and package versions.
- If the runtime rejects a model/format pair, consult the [ModelOpt deployment support matrix](https://github.com/NVIDIA/Model-Optimizer/blob/main/docs/source/deployment/3_unified_hf.rst).
- Keep optional runtime errors and logs as part of the experiment record.
- The optional scripts are source implementations, not GPU-validated release artifacts. APIs may vary by installed NVIDIA software version.
