"""Hugging Face integration and explicit hardware compatibility checks."""
import torch
from .kernels import replace_rmsnorm

DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


def check_variant(variant, device):
    if device.type != "cuda" and (variant.dtype != "fp32" or variant.quant != "none" or variant.triton_norm):
        raise ValueError("Use fp32 for the CPU smoke test; this variant requires CUDA")
    if device.type == "cuda" and variant.dtype == "bf16" and not torch.cuda.is_bf16_supported():
        raise ValueError("BF16 unsupported on this GPU")
    if variant.triton_norm:
        import triton  # noqa: F401


def load_model(model_id, variant, device, revision=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    check_variant(variant, device)
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    kwargs = {"revision": revision, "torch_dtype": DTYPES[variant.dtype], "trust_remote_code": False,
              "attn_implementation": "sdpa"}
    if variant.quant != "none":
        # bitsandbytes owns device placement for packed weights; avoid model.to().
        kwargs["device_map"] = {"": str(device)}
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_8bit=variant.quant == "bnb-int8", load_in_4bit=variant.quant == "bnb-nf4",
            bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=DTYPES[variant.dtype],
        )
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    if variant.quant == "none":
        model.to(device)
    model.eval()
    replaced = replace_rmsnorm(model) if variant.triton_norm else 0
    if variant.triton_norm and replaced == 0:
        raise ValueError("No supported RMSNorm modules found; refusing a silent baseline")
    return model, tokenizer, replaced


def generation_kwargs(variant, workload, tokenizer):
    from transformers import CompileConfig
    kwargs = dict(do_sample=False, max_new_tokens=workload.new_tokens,
                  min_new_tokens=workload.new_tokens, pad_token_id=tokenizer.pad_token_id,
                  use_cache=variant.cache != "none", disable_compile=not variant.compile,
                  num_beams=1, return_dict_in_generate=False)
    if variant.cache == "static":
        kwargs["cache_implementation"] = "static"
    if variant.compile:
        # Transformers compiles the compatible static-cache decode path, not arbitrary
        # dynamic Python generation logic. Its graph breaks are captured in the log/counters.
        kwargs["compile_config"] = CompileConfig(fullgraph=False, dynamic=False, mode="default")
    return kwargs
