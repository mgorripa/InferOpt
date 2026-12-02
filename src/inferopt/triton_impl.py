"""GPU-only implementation; imported only when requested."""
import torch
import triton
import triton.language as tl


@triton.jit
def _rmsnorm(X, W, Y, N: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    mask = col < N
    # Accumulate in fp32 even for half-precision activations.
    x = tl.load(X + row * N + col, mask=mask, other=0).to(tl.float32)
    w = tl.load(W + col, mask=mask, other=0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, axis=0) / N + EPS)
    # Preserve the intermediate cast in the HF Qwen/Llama reference.
    normalized = (x * inv).to(Y.dtype.element_ty).to(tl.float32)
    tl.store(Y + row * N + col, normalized * w, mask=mask)


def launch(x, weight, eps):
    if not x.is_cuda or not weight.is_cuda or x.device != weight.device:
        raise ValueError("Inputs must share a CUDA device")
    if x.dtype != weight.dtype or x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("Matching floating-point dtypes required")
    n = x.shape[-1]
    if not 0 < n <= 32768 or weight.shape != (n,):
        raise ValueError("Unsupported hidden dimension")
    x, weight = x.contiguous(), weight.contiguous()
    out = torch.empty_like(x)
    block = triton.next_power_of_2(n)
    with torch.cuda.device(x.device):
        _rmsnorm[(x.numel() // n,)](x, weight, out, n, eps, block,
                                   num_warps=4 if block < 4096 else 8)
    return out
