import pytest
import torch
import torch.nn.functional as F

from mamba_ssm.ops.triton.k_activations import _swiglu_bwd, _swiglu_fwd, swiglu


def _require_gpu_memory_gb(min_gb: float):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    total_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    if total_gb < min_gb:
        pytest.skip(f"Requires >= {min_gb} GiB GPU memory (found {total_gb:.1f} GiB)")


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("ncols", [48, 128, 1536])
def test_swiglu_fwd_bwd_parity(dtype, ncols):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    torch.manual_seed(0)
    xy = torch.randn((32, 2 * ncols), device="cuda", dtype=dtype, requires_grad=True)
    xy_ref = xy.detach().clone().requires_grad_()

    out = swiglu(xy)
    x_ref, y_ref = xy_ref.float().chunk(2, dim=-1)
    out_ref = (F.silu(x_ref) * y_ref).to(dtype)

    atol = 1e-5 if dtype == torch.float32 else 1e-2
    rtol = 1e-5 if dtype == torch.float32 else 1e-2
    torch.testing.assert_close(out, out_ref, atol=atol, rtol=rtol)

    dout = torch.randn_like(out)
    out.backward(dout)
    (F.silu(x_ref) * y_ref).backward(dout.float())
    torch.testing.assert_close(xy.grad, xy_ref.grad.to(dtype), atol=atol, rtol=rtol)


def test_swiglu_fwd_int64_row_offsets():
    """Regression test for int32 row-offset overflow in _swiglu_fwd_kernel (#1105)."""
    _require_gpu_memory_gb(10.0)
    # xy has shape (M, 2*N), so x/y have stride(0) == 2*N == 8192.
    # (M - 1) * stride_x_row = 262144 * 8192 = 2**31 > INT32_MAX (~4 GiB for xy in bf16).
    M, N = 262145, 4096
    xy = torch.zeros((M, 2 * N), device="cuda", dtype=torch.bfloat16)
    xy[0, :N] = 1.5
    xy[0, N:] = 2.0
    xy[-1, :N] = -0.5
    xy[-1, N:] = 3.0

    out = _swiglu_fwd(xy)
    torch.cuda.synchronize()

    expected_first = (F.silu(torch.tensor(1.5)) * 2.0).to(torch.bfloat16)
    expected_last = (F.silu(torch.tensor(-0.5)) * 3.0).to(torch.bfloat16)
    torch.testing.assert_close(out[0], torch.full((N,), expected_first, device="cuda", dtype=torch.bfloat16), atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(out[-1], torch.full((N,), expected_last, device="cuda", dtype=torch.bfloat16), atol=1e-2, rtol=1e-2)

    del xy, out
    torch.cuda.empty_cache()


@pytest.mark.parametrize("recompute_output", [False, True])
def test_swiglu_bwd_int64_row_offsets(recompute_output):
    """Regression test for int32 row-offset overflow in _swiglu_bwd_kernel (#1105)."""
    _require_gpu_memory_gb(14.0)
    # (M - 1) * stride_x_row = 262144 * 8192 = 2**31 > INT32_MAX.
    M, N = 262145, 4096
    xy = torch.zeros((M, 2 * N), device="cuda", dtype=torch.bfloat16)
    dout = torch.zeros((M, N), device="cuda", dtype=torch.bfloat16)
    xy[-1, :N] = 1.25
    xy[-1, N:] = -2.0
    dout[-1, :] = 0.5

    if recompute_output:
        dxy, out = _swiglu_bwd(xy, dout, recompute_output=True)
    else:
        dxy = _swiglu_bwd(xy, dout, recompute_output=False)
        out = None
    torch.cuda.synchronize()

    x_ref = torch.tensor(1.25, requires_grad=True)
    y_ref = torch.tensor(-2.0, requires_grad=True)
    o_ref = F.silu(x_ref) * y_ref
    o_ref.backward(torch.tensor(0.5))

    torch.testing.assert_close(
        dxy[-1, :N],
        torch.full((N,), x_ref.grad.to(torch.bfloat16), device="cuda", dtype=torch.bfloat16),
        atol=2e-2,
        rtol=2e-2,
    )
    torch.testing.assert_close(
        dxy[-1, N:],
        torch.full((N,), y_ref.grad.to(torch.bfloat16), device="cuda", dtype=torch.bfloat16),
        atol=2e-2,
        rtol=2e-2,
    )
    if recompute_output:
        torch.testing.assert_close(
            out[-1],
            torch.full((N,), o_ref.detach().to(torch.bfloat16), device="cuda", dtype=torch.bfloat16),
            atol=2e-2,
            rtol=2e-2,
        )

    del xy, dout, dxy, out
    torch.cuda.empty_cache()
