"""Constrained selection over measured data, never extrapolated speedups."""
import math


def group_key(row):
    w = row["workload"]
    env = row.get("environment", {})
    return (row["model"], row.get("resolved_revision") or row.get("revision"), row.get("prompt_hash"),
            w["batch"], w["prompt_tokens"], w["new_tokens"], env.get("gpu"), env.get("device"))


def select(rows, memory_gib, max_ppl_increase=0.05, max_latency_ms=None, baseline="fp16",
           objective="throughput"):
    if memory_gib <= 0 or max_ppl_increase < 0 or (max_latency_ms is not None and max_latency_ms <= 0):
        raise ValueError("Invalid constraints")
    if objective not in {"throughput", "latency"}:
        raise ValueError("Unknown objective")
    ok = [r for r in rows if r.get("status") == "ok"]
    groups = {group_key(r) for r in ok}
    if len(groups) != 1:
        raise ValueError("Select within exactly one model, revision, device and workload")
    refs = [r for r in ok if r["variant"] == baseline]
    if len(refs) != 1:
        raise ValueError("Exactly one measured reference is required")
    ref = refs[0]["metrics"]["perplexity"]
    if not math.isfinite(ref) or ref <= 0:
        raise ValueError("Invalid baseline perplexity")
    feasible, rejected = [], []
    for row in ok:
        m = row["metrics"]
        reasons = []
        # Allocated memory is not total device usage; report this as a proxy constraint.
        mem = m.get("peak_allocated_bytes")
        ppl, latency, speed = m.get("perplexity"), m.get("latency_ms_p95"), m.get("tokens_per_s")
        if mem is None or not math.isfinite(mem) or mem < 0 or mem > memory_gib * 2**30:
            reasons.append("memory unavailable or over budget")
        if ppl is None or not math.isfinite(ppl) or not 0 < ppl <= ref * (1 + max_ppl_increase):
            reasons.append("quality unavailable or over budget")
        if latency is None or not math.isfinite(latency) or latency <= 0 or (max_latency_ms is not None and latency > max_latency_ms):
            reasons.append("latency unavailable or over budget")
        if speed is None or not math.isfinite(speed) or speed <= 0:
            reasons.append("throughput unavailable")
        if reasons:
            rejected.append({"variant": row["variant"], "reasons": reasons})
        else:
            feasible.append(row)
    def rank(r):
        m = r["metrics"]
        return ((-m["tokens_per_s"], m["latency_ms_p95"]) if objective == "throughput" else
                (m["latency_ms_p95"], -m["tokens_per_s"])) + (r["variant"],)
    feasible.sort(key=rank)
    return {"objective": objective, "baseline": baseline,
            "winner": feasible[0]["variant"] if feasible else None,
            "ranking": [r["variant"] for r in feasible], "rejected": rejected}
