import pytest
import torch
from inferopt.kernels import rmsnorm_reference, rmsnorm_triton


@pytest.mark.gpu
@pytest.mark.parametrize("hidden", [127, 896, 4096])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_gpu_kernel(hidden, dtype):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    pytest.importorskip("triton")
    x = torch.randn(7, hidden, device="cuda", dtype=dtype)
    w = torch.randn(hidden, device="cuda", dtype=dtype)
    tol = 1e-5 if dtype == torch.float32 else 3e-3
    torch.testing.assert_close(rmsnorm_triton(x, w, 1e-6), rmsnorm_reference(x, w, 1e-6), atol=tol, rtol=tol)
