"""Forward-only RMSNorm. One Triton program reduces one hidden-state row.

The PyTorch reference remains useful for correctness tests on a CPU. Triton is
loaded lazily so non-GPU experiments do not need the compiler installed.
"""
import torch
from torch import nn


def rmsnorm_reference(x, weight, eps):
    v = x.float()
    normalized = v * torch.rsqrt(v.square().mean(dim=-1, keepdim=True) + eps)
    return weight * normalized.to(x.dtype)


def rmsnorm_triton(x, weight, eps):
    from .triton_impl import launch
    return launch(x, weight, eps)


class FusedRMSNorm(nn.Module):
    def __init__(self, original):
        super().__init__()
        # Reuse the original parameter rather than clone all norm weights.
        self.weight = original.weight
        self.eps = float(original.variance_epsilon)

    def forward(self, x):
        if self.training or not x.is_cuda or x.dtype != self.weight.dtype:
            return rmsnorm_reference(x, self.weight, self.eps)
        return rmsnorm_triton(x, self.weight, self.eps)


def replace_rmsnorm(model):
    """Limit replacement to architectures whose reference semantics are understood."""
    supported = {"LlamaRMSNorm", "Qwen2RMSNorm", "Qwen3RMSNorm"}
    replaced = 0
    for name, child in list(model.named_children()):
        if type(child).__name__ in supported and hasattr(child, "variance_epsilon"):
            setattr(model, name, FusedRMSNorm(child).eval())
            replaced += 1
        else:
            replaced += replace_rmsnorm(child)
    return replaced
