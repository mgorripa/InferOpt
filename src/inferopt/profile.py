"""Separate profiler runs from performance measurements to avoid instrumentation bias."""
from pathlib import Path
import torch
from .config import VARIANTS
from .model import load_model, generation_kwargs
from .prompts import exact_ids
from .metrics import synchronize


@torch.inference_mode()
def profile(model_id, name, workload, device_name, revision, output):
    device = torch.device(device_name)
    variant = VARIANTS[name]
    model, tokenizer, _ = load_model(model_id, variant, device, revision)
    ids = exact_ids(tokenizer, workload.batch, workload.prompt_tokens).to(device)
    mask = torch.ones_like(ids)
    kwargs = generation_kwargs(variant, workload, tokenizer)
    for _ in range(workload.warmup):
        model.generate(input_ids=ids, attention_mask=mask, **kwargs)
    synchronize(device)
    activities = [torch.profiler.ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    output = Path(output); output.parent.mkdir(parents=True, exist_ok=True)
    with torch.profiler.profile(activities=activities, record_shapes=True, profile_memory=True) as p:
        with torch.profiler.record_function("inferopt/generate"):
            model.generate(input_ids=ids, attention_mask=mask, **kwargs)
            synchronize(device)
    p.export_chrome_trace(str(output))
    table = p.key_averages().table(sort_by="self_cuda_time_total" if device.type == "cuda" else "self_cpu_time_total", row_limit=30)
    output.with_suffix(".txt").write_text(table + "\n")
    return {"trace": str(output), "operator_table": str(output.with_suffix('.txt'))}
