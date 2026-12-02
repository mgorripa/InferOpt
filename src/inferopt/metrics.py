"""Device-aware timing and quality measurement."""
import math
import statistics
import time
import torch


def synchronize(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def timed(fn, device):
    # GPU launches are asynchronous; timing Python calls alone is misleading.
    synchronize(device)
    start = time.perf_counter()
    result = fn()
    synchronize(device)
    return result, (time.perf_counter() - start) * 1000


def percentile(values, q):
    if not values or not 0 <= q <= 1:
        raise ValueError("Nonempty samples and q in [0, 1] required")
    ordered = sorted(values)
    p = q * (len(ordered) - 1)
    lo, hi = math.floor(p), math.ceil(p)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (p - lo)


class FirstTokenTimer:
    """Minimal HF streamer: skip the input prompt, record first emitted token.

    Used in a separate run because synchronizing the first token perturbs latency.
    HF copies stream tokens to CPU; this is host-observed rather than kernel TTFT.
    """
    def __init__(self, device):
        self.device = device
        self.prompt_seen = False
        self.start = None
        self.ms = None

    def put(self, value):
        if not self.prompt_seen:
            self.prompt_seen = True
            return
        if self.ms is None:
            synchronize(self.device)
            self.ms = (time.perf_counter() - self.start) * 1000

    def end(self):
        pass


@torch.inference_mode()
def perplexity(model, tokenizer, texts, device):
    """Token-weighted next-token NLL, not the mean of per-document perplexities."""
    nll, count = 0.0, 0
    for text in texts:
        ids = tokenizer(text, return_tensors="pt", truncation=True, max_length=256).input_ids.to(device)
        if ids.shape[1] < 2:
            continue
        logits = model(input_ids=ids, use_cache=False).logits[:, :-1, :].float()
        labels = ids[:, 1:]
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), labels.reshape(-1), reduction="sum"
        )
        nll += float(loss.item())
        count += labels.numel()
    if count == 0:
        raise ValueError("No quality evaluation tokens")
    value = math.exp(nll / count)
    if not math.isfinite(value):
        raise ValueError("Non-finite perplexity")
    return value


def summarize(samples_ms, tokens):
    if tokens < 1 or not samples_ms or min(samples_ms) <= 0:
        raise ValueError("Positive token count and durations required")
    median = statistics.median(samples_ms)
    return {"latency_ms_p50": median, "latency_ms_p95": percentile(samples_ms, 0.95),
            "tokens_per_s": tokens * 1000 / median, "latency_ms_samples": samples_ms}
