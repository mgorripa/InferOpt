"""Optional ModelOpt calibration + export. Run inside a compatible NVIDIA environment.

This is separate from bitsandbytes experiments: simulated PTQ does not by itself
imply packed-weight memory savings or faster inference. The tiny calibration set
is for a smoke test only; pass a representative JSONL file for meaningful PTQ.
"""
import argparse
import json
from pathlib import Path
import torch
from inferopt.prompts import CALIBRATION


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    p.add_argument("--revision")
    p.add_argument("--format", choices=["fp8", "int4-awq"], default="fp8")
    p.add_argument("--calibration-jsonl", help="One JSON object with a text field per line")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("ModelOpt experiment requires CUDA")
    if a.format == "fp8" and torch.cuda.get_device_capability() < (8, 9):
        raise RuntimeError("Choose an FP8-capable GPU (Ada or newer) for this experiment")
    import modelopt.torch.quantization as mtq
    from modelopt.torch.export import export_hf_checkpoint
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(a.model, revision=a.revision, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(a.model, revision=a.revision, torch_dtype=torch.float16,
                                                trust_remote_code=False).cuda().eval()
    texts = list(CALIBRATION)
    if a.calibration_jsonl:
        texts = [json.loads(line)["text"] for line in Path(a.calibration_jsonl).read_text().splitlines() if line.strip()]
    if not texts or not all(isinstance(t, str) and t.strip() for t in texts):
        raise ValueError("Calibration requires nonempty text strings")
    config = mtq.FP8_DEFAULT_CFG if a.format == "fp8" else mtq.INT4_AWQ_CFG

    @torch.no_grad()
    def forward_loop(m):
        for text in texts:
            inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512).to("cuda")
            m(**inputs, use_cache=False)

    model = mtq.quantize(model, config, forward_loop)
    mtq.print_quant_summary(model)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    # Unified HF format keeps quantized tensors and scales in a portable checkpoint.
    with torch.inference_mode():
        export_hf_checkpoint(model, out)
    tokenizer.save_pretrained(out)
    (out / "inferopt_calibration.json").write_text(json.dumps({"model": a.model, "revision": a.revision,
        "format": a.format, "samples": len(texts), "smoke_calibration": not bool(a.calibration_jsonl)}, indent=2))
    print(f"Exported checkpoint to {out}; load with a compatible inference runtime to measure actual speedups.")


if __name__ == "__main__":
    main()
