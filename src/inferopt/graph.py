"""Inspect an exported ATen graph without assuming every decoder is exportable."""
from collections import Counter
from pathlib import Path
import torch
from torch import nn


class LogitsOnly(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, ids, mask):
        return self.model(input_ids=ids, attention_mask=mask, use_cache=False).logits


def export_graph(module, args, output, save_program=False):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    # Export a fixed-shape prefill graph. This is deliberately not a dynamic-cache export.
    with torch.no_grad():
        program = torch.export.export(module.eval(), args, strict=False)
    nodes = list(program.graph_module.graph.nodes)
    ops = Counter(str(n.target) for n in nodes if n.op == "call_function")
    (output / "graph.txt").write_text(str(program.graph_module.graph) + "\n")
    if save_program:
        torch.export.save(program, output / "prefill.pt2")
    return {"node_count": len(nodes), "operator_counts": dict(ops.most_common()),
            "input_shapes": [list(x.shape) for x in args], "scope": "fixed-shape prefill, no KV cache"}


def inspect_model(model_id, output, device_name, length, revision=None, save_program=False):
    from .model import load_model
    from .config import VARIANTS
    from .prompts import exact_ids
    device = torch.device(device_name)
    model, tokenizer, _ = load_model(model_id, VARIANTS["fp16" if device.type == "cuda" else "fp32"], device, revision)
    ids = exact_ids(tokenizer, 1, length).to(device)
    return export_graph(LogitsOnly(model), (ids, torch.ones_like(ids)), output, save_program)
