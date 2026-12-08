import pytest
import torch

from mamba_ssm.ops.triton.mamba3.mamba3_mimo_utils import (
    bwd_dtrap_ddt_triton,
    compute_dtrap_ddt_ref,
)


@pytest.mark.parametrize("seqlen", [1, 10, 16, 17, 31, 32, 45])
@pytest.mark.parametrize("chunk_size", [16, 32])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_bwd_dtrap_ddt_triton_partial_chunks(seqlen, chunk_size, dtype):
    """bwd_dtrap_ddt_triton must cover trailing partial chunks when S % chunk_size != 0."""
    torch.manual_seed(0)
    B, H = 2, 4
    trap = torch.randn(B, H, seqlen, device="cuda", dtype=dtype)
    dt = torch.rand(B, H, seqlen, device="cuda", dtype=dtype) + 0.1
    dfactor = torch.randn(B, H, seqlen, device="cuda", dtype=dtype)
    dgamma_diag = torch.randn(B, H, seqlen, device="cuda", dtype=dtype)

    ddt_ref, dtrap_ref = compute_dtrap_ddt_ref(
        dfactor.float(), dgamma_diag.float(), trap.float(), dt.float()
    )
    ddt_tri, dtrap_tri = bwd_dtrap_ddt_triton(trap, dt, dfactor, dgamma_diag, chunk_size)

    atol = 1e-5 if dtype == torch.float32 else 2e-2
    rtol = 1e-5 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(ddt_tri.float(), ddt_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(dtrap_tri.float(), dtrap_ref, atol=atol, rtol=rtol)
