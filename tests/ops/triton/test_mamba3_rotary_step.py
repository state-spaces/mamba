import pytest
import torch

from mamba_ssm.ops.triton.mamba3.mamba3_mimo_rotary_step import (
    apply_rotary_qk_inference_fwd,
    apply_rotary_qk_inference_reference,
)


@pytest.mark.parametrize(
    "headdim,rotary_dim",
    [
        (48, 48),
        (48, 32),
        (64, 64),
        (80, 80),
        (96, 96),
        (96, 64),
    ],
)
@pytest.mark.parametrize("mimo_dim", [1, 2, 3, 5])
@pytest.mark.parametrize("rotate_pairwise", [False, True])
@pytest.mark.parametrize("with_bias", [False, True])
def test_apply_rotary_qk_inference_non_pow2_dims(
    headdim, rotary_dim, mimo_dim, rotate_pairwise, with_bias
):
    """apply_rotary_qk_inference_fwd must match reference for non-power-of-2 headdim and mimo_dim."""
    torch.manual_seed(0)
    B, N = 2, 4
    q = torch.randn(B, mimo_dim, N, headdim, device="cuda", dtype=torch.float32)
    k = torch.randn(B, mimo_dim, N, headdim, device="cuda", dtype=torch.float32)
    angle_state = torch.randn(B, N, rotary_dim // 2, device="cuda", dtype=torch.float32)
    angle_proj = torch.randn(B, N, rotary_dim // 2, device="cuda", dtype=torch.float32)
    dt = torch.rand(B, N, device="cuda", dtype=torch.float32) + 0.1
    bias_q = torch.randn(mimo_dim, N, headdim, device="cuda", dtype=torch.float32) if with_bias else None
    bias_k = torch.randn(mimo_dim, N, headdim, device="cuda", dtype=torch.float32) if with_bias else None

    q_ref, k_ref, a_ref = apply_rotary_qk_inference_reference(
        q, k, angle_state, angle_proj, dt, bias_q=bias_q, bias_k=bias_k, rotate_pairwise=rotate_pairwise
    )
    q_out, k_out, a_out = apply_rotary_qk_inference_fwd(
        q, k, angle_state, angle_proj, dt, bias_q=bias_q, bias_k=bias_k, rotate_pairwise=rotate_pairwise
    )

    torch.testing.assert_close(q_out, q_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(k_out, k_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(a_out, a_ref, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("rotate_pairwise", [False, True])
@pytest.mark.parametrize("conjugate", [False, True])
@pytest.mark.parametrize("inplace", [False, True])
def test_apply_rotary_qk_inference_inplace_conjugate_bf16(rotate_pairwise, conjugate, inplace):
    """Verify inplace, conjugate, and bf16 with non-power-of-2 headdim=96 and mimo_dim=3."""
    torch.manual_seed(42)
    B, R, N, D, RD = 2, 3, 4, 96, 64
    q = torch.randn(B, R, N, D, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(B, R, N, D, device="cuda", dtype=torch.bfloat16)
    angle_state = torch.randn(B, N, RD // 2, device="cuda", dtype=torch.float32)
    angle_proj = torch.randn(B, N, RD // 2, device="cuda", dtype=torch.float32)
    dt = torch.rand(B, N, device="cuda", dtype=torch.float32) + 0.1
    bias_q = torch.randn(R, N, D, device="cuda", dtype=torch.bfloat16)
    bias_k = torch.randn(R, N, D, device="cuda", dtype=torch.bfloat16)

    q_ref, k_ref, a_ref = apply_rotary_qk_inference_reference(
        q.float(), k.float(), angle_state, angle_proj, dt,
        bias_q=bias_q.float(), bias_k=bias_k.float(),
        conjugate=conjugate, rotate_pairwise=rotate_pairwise,
    )
    q_in = q.clone()
    k_in = k.clone()
    a_in = angle_state.clone()
    q_out, k_out, a_out = apply_rotary_qk_inference_fwd(
        q_in, k_in, a_in, angle_proj, dt,
        bias_q=bias_q, bias_k=bias_k,
        inplace=inplace, conjugate=conjugate, rotate_pairwise=rotate_pairwise,
    )
    if inplace:
        assert q_out.data_ptr() == q_in.data_ptr()
        assert k_out.data_ptr() == k_in.data_ptr()
        assert a_out.data_ptr() == a_in.data_ptr()

    torch.testing.assert_close(q_out.float(), q_ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(k_out.float(), k_ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(a_out, a_ref, atol=1e-5, rtol=1e-5)
