"""Microbenchmark RMSNorm with GPU events and numerical checks before timing."""
import statistics
import torch
from .kernels import rmsnorm_reference, rmsnorm_triton


@torch.inference_mode()
def run_kernel(rows, hidden, repeats, dtype_name="fp16"):
    if min(rows, hidden, repeats) < 1:
        raise ValueError("Positive dimensions and repeats required")
    if not torch.cuda.is_available():
        raise RuntimeError("The Triton benchmark requires CUDA")
    dtype = {"fp16": torch.float16, "fp32": torch.float32, "bf16": torch.bfloat16}[dtype_name]
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        raise ValueError("BF16 is unsupported on this GPU")
    torch.manual_seed(17)
    x = torch.randn(rows, hidden, device="cuda", dtype=dtype)
    weight = torch.randn(hidden, device="cuda", dtype=dtype)
    ref = rmsnorm_reference(x, weight, 1e-6)
    actual = rmsnorm_triton(x, weight, 1e-6)
    tol = {torch.float32: 1e-5, torch.float16: 3e-3, torch.bfloat16: 3e-2}[dtype]
    torch.testing.assert_close(actual, ref, atol=tol, rtol=tol)
    def measure(fn):
        for _ in range(10):
            fn(x, weight, 1e-6)
        torch.cuda.synchronize()
        times = []
        # Group launches to reduce the cost of event recording for tiny kernels.
        for _ in range(repeats):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(20):
                fn(x, weight, 1e-6)
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end) * 1000 / 20)
        return statistics.median(times)
    eager, fused = measure(rmsnorm_reference), measure(rmsnorm_triton)
    return {"gpu": torch.cuda.get_device_name(), "shape": [rows, hidden], "dtype": dtype_name,
            "reference_us": eager, "triton_us": fused, "speedup": eager / fused,
            "max_abs_error": (ref.float() - actual.float()).abs().max().item(), "correctness": "passed"}
