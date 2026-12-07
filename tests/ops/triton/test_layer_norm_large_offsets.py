import pytest
import torch

from mamba_ssm.ops.triton.layer_norm import _layer_norm_bwd, _layer_norm_fwd
from mamba_ssm.ops.triton.layernorm_gated import (
    _layer_norm_bwd as _layer_norm_gated_bwd,
    _layer_norm_fwd as _layer_norm_gated_fwd,
)


def _require_gpu_memory_gb(min_gb: float):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    total_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    if total_gb < min_gb:
        pytest.skip(f"Requires >= {min_gb} GiB GPU memory (found {total_gb:.1f} GiB)")


@pytest.mark.parametrize("gated", [False, True])
def test_layer_norm_int64_row_offsets_exceeding_int32(gated):
    """Regression test for int32 row-offset overflow when M * stride >= 2**31 (#1095)."""
    _require_gpu_memory_gb(14.0)
    device = "cuda"
    # 524289 * 4096 = 2**31 + 4096 > INT32_MAX (~4 GiB in bf16)
    M, N = 524289, 4096
    eps = 1e-6

    torch.manual_seed(0)
    x = torch.randn(M, N, device=device, dtype=torch.bfloat16)
    w = torch.ones(N, device=device, dtype=torch.bfloat16)

    if not gated:
        y, _, mean, rstd, *_ = _layer_norm_fwd(x, w, None, eps, is_rms_norm=True)
    else:
        y, mean, rstd = _layer_norm_gated_fwd(x, w, None, eps, is_rms_norm=True)
    torch.cuda.synchronize()

    # Verify the last row (row index 524288, element offset == 2**31).
    x_last = x[-1:].detach().float().requires_grad_(True)
    y_last_ref = x_last * torch.rsqrt(x_last.pow(2).mean(dim=-1, keepdim=True) + eps)
    torch.testing.assert_close(y[-1].float(), y_last_ref[0], atol=2e-2, rtol=2e-2)

    # Reuse y as dy to keep peak memory ~12 GiB while exercising backward row offsets >= 2**31.
    dy = y
    if not gated:
        dx, _, _, *_ = _layer_norm_bwd(dy, x, w, None, eps, mean, rstd, is_rms_norm=True)
    else:
        dx, _, _, _ = _layer_norm_gated_bwd(dy, x, w, None, eps, mean, rstd, is_rms_norm=True)
    torch.cuda.synchronize()

    y_last_ref.backward(dy[-1:].float())
    torch.testing.assert_close(dx[-1].float(), x_last.grad[0], atol=2e-2, rtol=2e-2)
