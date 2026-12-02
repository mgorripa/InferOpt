"""One isolated experiment. No hidden fallbacks after an optimization fails."""
import importlib.metadata as md
import os
import platform
import statistics
import time
from dataclasses import asdict
import torch
from .config import VARIANTS, Workload
from .metrics import FirstTokenTimer, perplexity, summarize, synchronize, timed
from .model import load_model, generation_kwargs
from .prompts import QUALITY, exact_ids, workload_hash


def environment(device):
    versions = {}
    for name in ("torch", "transformers", "triton", "bitsandbytes", "accelerate", "nvidia-modelopt"):
        try:
            versions[name] = md.version(name)
        except md.PackageNotFoundError:
            pass
    result = {"python": platform.python_version(), "platform": platform.platform(),
              "device": str(device), "packages": versions, "cuda_runtime": torch.version.cuda,
              "cpu_threads": torch.get_num_threads()}
    if device.type == "cuda":
        p = torch.cuda.get_device_properties(device)
        result.update(gpu=p.name, gpu_total_bytes=p.total_memory,
                      compute_capability=list(torch.cuda.get_device_capability(device)))
    return result


def compile_counts():
    # Private diagnostic API, not required for inference. Missing evidence remains null.
    try:
        from torch._dynamo.utils import counters
        return {str(k): {str(a): int(b) for a, b in v.items()} for k, v in counters.items()}
    except (ImportError, AttributeError, TypeError):
        return None


@torch.inference_mode()
def run(model_id, variant_name, workload, device_name="cuda:0", revision=None):
    device = torch.device(device_name)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available; select a GPU runtime or use --device cpu --variants fp32")
        torch.cuda.set_device(device)
    variant = VARIANTS[variant_name]
    torch.manual_seed(17)
    model, tokenizer, replaced = load_model(model_id, variant, device, revision)
    ids = exact_ids(tokenizer, workload.batch, workload.prompt_tokens).to(device)
    attention = torch.ones_like(ids)
    limit = getattr(model.config, "max_position_embeddings", None)
    if isinstance(limit, int) and workload.prompt_tokens + workload.new_tokens > limit:
        raise ValueError("Requested sequence exceeds the model context length")
    kwargs = generation_kwargs(variant, workload, tokenizer)

    def generate(**extra):
        return model.generate(input_ids=ids, attention_mask=attention, **kwargs, **extra)

    # Count only the new tokens, not the prefill prompt or padding.
    expected = workload.batch * workload.new_tokens
    cold_out, cold_ms = timed(generate, device)
    if cold_out.shape != (workload.batch, workload.prompt_tokens + workload.new_tokens):
        raise RuntimeError("Backend did not honor the fixed-length decode workload")
    del cold_out
    for _ in range(workload.warmup - 1):
        generate()
    synchronize(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        resident = torch.cuda.memory_allocated(device)
    else:
        resident = None
    samples = []
    for _ in range(workload.repeats):
        output, ms = timed(generate, device)
        if output.shape[1] != workload.prompt_tokens + workload.new_tokens:
            raise RuntimeError("Inconsistent output length")
        samples.append(ms)
        del output
    peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    reserved = torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None
    diagnostics = compile_counts() if variant.compile else None
    ttft_samples, tpot_samples = [], []
    for _ in range(workload.repeats):
        streamer = FirstTokenTimer(device)
        synchronize(device)
        streamer.start = time.perf_counter()
        output = generate(streamer=streamer)
        synchronize(device)
        stream_total = (time.perf_counter() - streamer.start) * 1000
        del output
        if streamer.ms is None:
            raise RuntimeError("Backend did not emit a first token")
        ttft_samples.append(streamer.ms)
        if workload.new_tokens > 1:
            tpot_samples.append(max(0, stream_total - streamer.ms) / (workload.new_tokens - 1))
    quality = perplexity(model, tokenizer, QUALITY, device)
    return {"status": "ok", "model": model_id, "revision": revision,
            "resolved_revision": getattr(model.config, "_commit_hash", None),
            "variant": variant_name, "variant_config": asdict(variant), "workload": asdict(workload),
            "prompt_hash": workload_hash(ids), "environment": environment(device),
            "metrics": {**summarize(samples, expected), "cold_ms": cold_ms,
                        "ttft_ms_p50": statistics.median(ttft_samples), "ttft_ms_samples": ttft_samples,
                        "stream_tpot_ms_p50": statistics.median(tpot_samples) if tpot_samples else None,
                        "peak_allocated_bytes": peak, "peak_reserved_bytes": reserved,
                        "resident_allocated_bytes": resident, "perplexity": quality},
            "diagnostics": {"rmsnorm_modules_replaced": replaced, "compile_counters": diagnostics,
                            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}}
