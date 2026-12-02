"""Optional TensorRT-LLM high-level API benchmark in a supported NVIDIA runtime.

Separate report schema: backend wall time includes scheduling, and memory / TTFT
are not available from this synchronous API. Do not feed it into the selector.
"""
import argparse
import json
from pathlib import Path
import statistics
import time


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B", help="HF model ID or supported local HF checkpoint")
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--prompt-tokens", type=int, default=128)
    p.add_argument("--new-tokens", type=int, default=32)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--tp-size", type=int, default=1)
    p.add_argument("--out", default="results/trtllm.json")
    a = p.parse_args()
    if min(a.batch, a.prompt_tokens, a.new_tokens, a.warmup, a.repeats, a.tp_size) < 1:
        raise ValueError("All numeric arguments must be positive")
    from tensorrt_llm import LLM, SamplingParams
    from transformers import AutoTokenizer
    from inferopt.prompts import exact_ids, workload_hash
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=False)
    ids = exact_ids(tok, a.batch, a.prompt_tokens)
    # Pass token IDs, avoiding tokenizer differences or repeated text round trips.
    inputs = ids.tolist()
    llm = LLM(model=a.model, tensor_parallel_size=a.tp_size, dtype="float16")
    params = SamplingParams(temperature=0.0, max_tokens=a.new_tokens, min_tokens=a.new_tokens)
    try:
        for _ in range(a.warmup):
            llm.generate(inputs, params)
        times, counts = [], []
        for _ in range(a.repeats):
            start = time.perf_counter()
            outputs = llm.generate(inputs, params)
            times.append((time.perf_counter() - start) * 1000)
            count = sum(len(o.outputs[0].token_ids) for o in outputs)
            if count != a.batch * a.new_tokens:
                raise RuntimeError(f"Expected fixed-length output, got {count} tokens")
            counts.append(count)
        result = {"backend": "TensorRT-LLM high-level synchronous API", "model": a.model,
                  "batch": a.batch, "prompt_tokens": a.prompt_tokens, "new_tokens": a.new_tokens,
                  "prompt_hash": workload_hash(ids), "tp_size": a.tp_size,
                  "latency_ms_samples": times, "tokens_per_s": counts[0] * 1000 / statistics.median(times),
                  "latency_ms_p50": statistics.median(times), "ttft_ms": None, "peak_allocated_bytes": None}
        dest = Path(a.out); dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(result, indent=2) + "\n"); print(json.dumps(result, indent=2))
    finally:
        if hasattr(llm, "shutdown"):
            llm.shutdown()


if __name__ == "__main__":
    main()
