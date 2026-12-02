"""Command-line interface. Each benchmark variant runs in a fresh process."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from .config import VARIANTS, Workload


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def model_args(p):
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    p.add_argument("--revision", default=None, help="Prefer a commit SHA for reproducibility")
    p.add_argument("--device", default="cuda:0")


def work_args(p):
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--prompt-tokens", type=int, default=128)
    p.add_argument("--new-tokens", type=int, default=32)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--repeats", type=int, default=5)


def build_parser():
    parser = argparse.ArgumentParser(prog="inferopt", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("bench", help="Run independent experiments and retain every failure")
    model_args(p); work_args(p)
    p.add_argument("--variants", nargs="+", choices=VARIANTS, default=["fp16", "no-cache", "static", "compiled", "int8", "triton-norm"])
    p.add_argument("--out", default="results/run.json")
    p.add_argument("--timeout", type=int, default=1800, help="Per-variant seconds")
    p = sub.add_parser("_worker", help=argparse.SUPPRESS)
    model_args(p); work_args(p)
    p.add_argument("--variant", choices=VARIANTS, required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("graph", help="Export fixed-shape prefill and inventory operators")
    model_args(p)
    p.add_argument("--length", type=int, default=32)
    p.add_argument("--save-program", action="store_true")
    p.add_argument("--out", default="results/graph")
    p = sub.add_parser("kernel", help="Validate and time Triton RMSNorm")
    p.add_argument("--rows", type=int, default=128)
    p.add_argument("--hidden", type=int, default=896)
    p.add_argument("--repeats", type=int, default=20)
    p.add_argument("--dtype", choices=["fp16", "fp32", "bf16"], default="fp16")
    p.add_argument("--out", default="results/kernel.json")
    p = sub.add_parser("select", help="Rank measured configurations under constraints")
    p.add_argument("--input", required=True)
    p.add_argument("--memory-gib", type=float, required=True)
    p.add_argument("--max-ppl-increase", type=float, default=0.05)
    p.add_argument("--max-latency-ms", type=float)
    p.add_argument("--baseline", default="fp16")
    p.add_argument("--objective", choices=["throughput", "latency"], default="throughput")
    p.add_argument("--out", default="results/selection.json")
    p = sub.add_parser("report", help="Generate Markdown and CSV from measured runs")
    p.add_argument("--input", required=True)
    p.add_argument("--out", default="results/report")
    p = sub.add_parser("profile", help="Capture a PyTorch CPU/CUDA trace for a single decode")
    model_args(p); work_args(p)
    p.add_argument("--variant", choices=VARIANTS, default="fp16")
    p.add_argument("--out", default="results/trace.json")
    return parser


def workload(a):
    return Workload(a.batch, a.prompt_tokens, a.new_tokens, a.warmup, a.repeats)


def run_suite(a):
    w = workload(a)
    if a.timeout < 1 or len(set(a.variants)) != len(a.variants):
        raise ValueError("Positive timeout and unique variants required")
    out = Path(a.out)
    logs = out.parent / (out.stem + "_runs")
    logs.mkdir(parents=True, exist_ok=True)
    rows = []
    for variant in a.variants:
        dest, log = logs / (variant + ".json"), logs / (variant + ".log")
        dest.unlink(missing_ok=True)  # Never reuse stale data after a failed run.
        cmd = [sys.executable, "-m", "inferopt.cli", "_worker", "--model", a.model,
               "--device", a.device, "--variant", variant, "--out", str(dest)]
        for key, value in vars(w).items():
            cmd += ["--" + key.replace("_", "-"), str(value)]
        if a.revision:
            cmd += ["--revision", a.revision]
        print(f"Running {variant} ...", flush=True)
        try:
            with log.open("w") as f:
                result = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, timeout=a.timeout)
            if result.returncode != 0 or not dest.exists():
                raise RuntimeError(f"Worker exit code {result.returncode}; see {log}")
            row = json.loads(dest.read_text())
        except (subprocess.TimeoutExpired, RuntimeError, OSError, json.JSONDecodeError) as exc:
            row = {"status": "error", "model": a.model, "variant": variant, "error": str(exc), "log": str(log)}
        rows.append(row)
        # Persist after each configuration, including failed configurations.
        write_json(out, rows)
        print(f"  {row['status']}", flush=True)
    return 0 if any(r["status"] == "ok" for r in rows) else 1


def main(argv=None):
    a = build_parser().parse_args(argv)
    if a.command == "bench":
        return run_suite(a)
    if a.command == "_worker":
        from .benchmark import run
        write_json(a.out, run(a.model, a.variant, workload(a), a.device, a.revision))
        return 0
    if a.command == "graph":
        from .graph import inspect_model
        result = inspect_model(a.model, a.out, a.device, a.length, a.revision, a.save_program)
        write_json(Path(a.out) / "summary.json", result)
    elif a.command == "kernel":
        from .kernel_bench import run_kernel
        result = run_kernel(a.rows, a.hidden, a.repeats, a.dtype)
        write_json(a.out, result)
    elif a.command == "select":
        from .selector import select
        result = select(json.loads(Path(a.input).read_text()), a.memory_gib, a.max_ppl_increase,
                        a.max_latency_ms, a.baseline, a.objective)
        write_json(a.out, result)
    elif a.command == "report":
        from .report import report
        result = report(json.loads(Path(a.input).read_text()), a.out)
    else:
        from .profile import profile
        result = profile(a.model, a.variant, workload(a), a.device, a.revision, a.out)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
