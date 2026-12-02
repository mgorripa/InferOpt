"""Experiment definitions; keep workload and optimization choices separate."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Variant:
    name: str
    dtype: str = "fp16"
    cache: str = "dynamic"
    compile: bool = False
    quant: str = "none"
    triton_norm: bool = False


VARIANTS = {v.name: v for v in (
    Variant("fp32", dtype="fp32"),
    Variant("fp16"),
    Variant("bf16", dtype="bf16"),
    Variant("no-cache", cache="none"),
    Variant("static", cache="static"),
    Variant("compiled", cache="static", compile=True),
    Variant("int8", quant="bnb-int8"),
    Variant("int4", quant="bnb-nf4"),
    Variant("triton-norm", triton_norm=True),
)}


@dataclass(frozen=True)
class Workload:
    batch: int = 1
    prompt_tokens: int = 128
    new_tokens: int = 32
    warmup: int = 2
    repeats: int = 5

    def __post_init__(self):
        if min(self.batch, self.prompt_tokens, self.new_tokens, self.repeats) < 1:
            raise ValueError("Batch, token counts and repeats must be positive")
        if self.warmup < 1:
            raise ValueError("At least one warmup is required")
