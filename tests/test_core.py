import math
import json
from types import SimpleNamespace
import pytest
import torch
from torch import nn
from inferopt.config import Workload
from inferopt.metrics import percentile, summarize, FirstTokenTimer, perplexity
from inferopt.prompts import exact_ids, workload_hash
from inferopt.kernels import rmsnorm_reference, replace_rmsnorm
from inferopt.selector import select
from inferopt.graph import export_graph
from inferopt.report import report
from inferopt.cli import main


def test_workload_validation():
    with pytest.raises(ValueError):
        Workload(batch=0)
    with pytest.raises(ValueError):
        Workload(warmup=0)


def test_metrics():
    assert percentile([10, 20], .95) == pytest.approx(19.5)
    assert summarize([10, 20, 30], 4)["tokens_per_s"] == 200
    with pytest.raises(ValueError):
        summarize([], 1)


def test_timer():
    import time
    timer = FirstTokenTimer("cpu")
    timer.start = time.perf_counter()
    timer.put(torch.zeros(1, 3))
    assert timer.ms is None
    timer.put(torch.ones(1))
    first = timer.ms
    timer.put(torch.ones(1))
    assert first == timer.ms and first >= 0


def test_exact_inputs():
    class Tok:
        def encode(self, text, **kwargs):
            return [1, 2, 3]
    ids = exact_ids(Tok(), 2, 5)
    assert ids.tolist() == [[1, 2, 3, 1, 2]] * 2
    assert workload_hash(ids) == workload_hash(ids.clone())
    assert workload_hash(ids) != workload_hash(ids[:, :-1])


def test_perplexity_uniform_logits():
    class Tok:
        def __call__(self, *args, **kwargs):
            return SimpleNamespace(input_ids=torch.tensor([[1, 2, 3]]))
    class Uniform(nn.Module):
        def forward(self, input_ids, **kwargs):
            return SimpleNamespace(logits=torch.zeros(*input_ids.shape, 4))
    assert perplexity(Uniform(), Tok(), ["a", "b"], "cpu") == pytest.approx(4)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_rmsnorm(dtype):
    x = torch.tensor([[3., 4., 0.]], dtype=dtype)
    weight = torch.ones(3, dtype=dtype)
    expected = (x.float() / math.sqrt(25/3 + 1e-6)).to(dtype)
    torch.testing.assert_close(rmsnorm_reference(x, weight, 1e-6), expected)


def test_replacement_reuses_weight():
    class Qwen2RMSNorm(nn.Module):
        def __init__(self):
            super().__init__(); self.weight = nn.Parameter(torch.ones(8)); self.variance_epsilon = 1e-6
    model = nn.Sequential(nn.Sequential(Qwen2RMSNorm()))
    weight = model[0][0].weight
    assert replace_rmsnorm(model) == 1
    assert model[0][0].weight is weight
    torch.testing.assert_close(model(torch.ones(1, 8)), rmsnorm_reference(torch.ones(1, 8), weight, 1e-6))
    assert replace_rmsnorm(model) == 0


def row(name, speed=10, mem=2, ppl=10, latency=100, batch=1):
    return {"status": "ok", "model": "test", "variant": name, "prompt_hash": "test",
            "environment": {"gpu": "test", "device": "cuda:0"},
            "workload": {"batch": batch, "prompt_tokens": 8, "new_tokens": 4},
            "metrics": {"tokens_per_s": speed, "peak_allocated_bytes": mem*2**30,
                        "perplexity": ppl, "latency_ms_p95": latency, "latency_ms_p50": latency}}


def test_selector_constraints():
    rows = [row("fp16"), row("fast", 20), row("too-large", 100, mem=9), row("bad-quality", 100, ppl=20)]
    result = select(rows, 4)
    assert result["winner"] == "fast"
    assert {r["variant"] for r in result["rejected"]} == {"too-large", "bad-quality"}
    assert select(rows, 1)["winner"] is None
    assert select(rows, 4, max_latency_ms=50)["winner"] is None


def test_selector_mixed_workloads_and_missing_baseline():
    with pytest.raises(ValueError):
        select([row("fp16"), row("fast", batch=2)], 4)
    with pytest.raises(ValueError):
        select([row("fast")], 4)


def test_graph(tmp_path):
    module = nn.Sequential(nn.Linear(4, 3), nn.ReLU())
    stats = export_graph(module, (torch.randn(2, 4),), tmp_path, True)
    assert stats["node_count"] > 0
    assert (tmp_path / "graph.txt").exists()
    assert (tmp_path / "prefill.pt2").exists()


def test_report_and_cli(tmp_path):
    rows = [row("fp16"), {"status": "error", "variant": "compiled", "error": "unsupported"}]
    source = tmp_path / "raw.json"
    source.write_text(json.dumps(rows))
    assert main(["report", "--input", str(source), "--out", str(tmp_path / "report")]) == 0
    assert "unsupported" in (tmp_path / "report/report.md").read_text()
    assert main(["select", "--input", str(source), "--memory-gib", "4", "--out", str(tmp_path / "selection.json")]) == 0
    assert json.loads((tmp_path / "selection.json").read_text())["winner"] == "fp16"
