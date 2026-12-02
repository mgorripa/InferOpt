"""Produce a portable report; no sample or invented metrics are injected."""
import csv
from pathlib import Path


def report(rows, output):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    fields = ["model", "variant", "status", "gpu", "batch", "prompt_tokens", "new_tokens",
              "tokens_per_s", "latency_ms_p50", "latency_ms_p95", "ttft_ms_p50", "stream_tpot_ms_p50",
              "peak_allocated_gib", "perplexity", "error"]
    records = []
    for row in rows:
        m = row.get("metrics", {})
        rec = {**row.get("workload", {}), **m, "model": row.get("model"), "variant": row["variant"],
               "status": row["status"], "gpu": row.get("environment", {}).get("gpu"), "error": row.get("error")}
        peak = m.get("peak_allocated_bytes")
        rec["peak_allocated_gib"] = peak / 2**30 if peak is not None else None
        records.append({k: rec.get(k) for k in fields})
    with (out / "metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader(); writer.writerows(records)
    def fmt(x):
        return "—" if x is None else f"{x:.3f}" if isinstance(x, float) else str(x).replace("|", "\\|").replace("\n", " ")
    lines = ["# Inference experiment report", "", "Generated from the supplied raw JSON. Missing values are not zero.", "",
             "| Variant | Status | Tokens/s | P50 ms | P95 ms | TTFT ms | Peak GiB | PPL |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    keys = ["variant", "status", "tokens_per_s", "latency_ms_p50", "latency_ms_p95", "ttft_ms_p50", "peak_allocated_gib", "perplexity"]
    lines += ["| " + " | ".join(fmt(r[k]) for k in keys) + " |" for r in records]
    lines += ["", "## Failures", ""] + [f"- {r['variant']}: {fmt(r['error'])}" for r in records if r["status"] != "ok"]
    lines += ["", "See raw JSON for workload, GPU, package versions, timing samples and diagnostics.",
              "Compare rows only within the same model, device and workload. PPL is a small-corpus proxy."]
    (out / "report.md").write_text("\n".join(lines) + "\n")
    # Plot only homogeneous, successful rows; plotting is an optional dependency.
    ok = [r for r in rows if r["status"] == "ok"]
    try:
        from .selector import group_key
        if ok and len({group_key(r) for r in ok}) == 1:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.barh([r["variant"] for r in ok], [r["metrics"]["tokens_per_s"] for r in ok])
            ax.set_xlabel("Generated tokens / second (median run)")
            ax.set_title("Measured inference throughput")
            fig.tight_layout(); fig.savefig(out / "throughput.png", dpi=160); plt.close(fig)
    except ImportError:
        pass
    return {"rows": len(records), "successful": len(ok), "directory": str(out)}
