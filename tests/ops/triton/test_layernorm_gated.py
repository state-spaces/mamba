import math

import torch
import torch.nn.functional as F

import pytest

from einops import rearrange, repeat

from mamba_ssm.ops.triton.layernorm_gated import (
    _layer_norm_bwd,
    _layer_norm_bwd_kernel,
    _layer_norm_fwd,
    _layer_norm_fwd_1pass_kernel,
    layernorm_fn,
    rms_norm_ref,
)


@pytest.mark.parametrize("norm_before_gate", [True, False])
# @pytest.mark.parametrize("norm_before_gate", [False])
@pytest.mark.parametrize("has_group", [False, True])
# @pytest.mark.parametrize("has_group", [False])
@pytest.mark.parametrize("is_rms_norm", [False, True])
# @pytest.mark.parametrize("is_rms_norm", [True])
@pytest.mark.parametrize("has_z", [False, True])
# @pytest.mark.parametrize("has_z", [True])
@pytest.mark.parametrize("has_bias", [False, True])
# @pytest.mark.parametrize("has_bias", [False])
# @pytest.mark.parametrize('dtype', [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize('dtype', [torch.float16])
# @pytest.mark.parametrize("wtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("wtype", [torch.float32])
@pytest.mark.parametrize('d', [2048, 4096])
# @pytest.mark.parametrize('d', [4096])
def test_layer_norm_gated(d, dtype, wtype, has_bias, has_z, is_rms_norm, has_group, norm_before_gate):
    if not has_z and not norm_before_gate:
        pytest.skip()
    if not norm_before_gate and not is_rms_norm:  # Reference LN isn't implemented for this case yet
        pytest.skip()
    device = 'cuda'
    rtol, atol = (1e-5, 1e-5) if dtype == torch.float32 else (1e-2, 8e-3)
    group_size = None if not has_group else 64
    # set seed
    torch.random.manual_seed(0)
    batch = 16
    seqlen = 1024
    x = torch.randn(batch, seqlen, d, dtype=dtype, device=device, requires_grad=True)
    if has_z:
        z = torch.randn(batch, seqlen, d, dtype=dtype, device=device, requires_grad=True)
    else:
        z = None
    weight = torch.randn(d, dtype=wtype, device=device, requires_grad=True)
    if has_bias:
        bias = torch.randn(d, dtype=wtype, device=device, requires_grad=True)
    else:
        bias = None
    x_ref = x.detach().clone().requires_grad_()
    x_pt = x.detach().clone().requires_grad_()
    z_ref = z.detach().clone().requires_grad_() if z is not None else None
    z_pt = z.detach().clone().requires_grad_() if z is not None else None
    weight_ref = weight.detach().clone().requires_grad_()
    weight_pt = weight.detach().clone().requires_grad_()
    bias_ref = bias.detach().clone().requires_grad_() if bias is not None else None
    bias_pt = bias.detach().clone().requires_grad_() if bias is not None else None
    out = layernorm_fn(x, weight, bias, z=z, eps=1e-5, group_size=group_size, norm_before_gate=norm_before_gate,
                       is_rms_norm=is_rms_norm)
    if not is_rms_norm:
        if not has_group:
            out_ref = F.layer_norm(x_ref.float(), (d,), weight=weight_ref.float(), bias=bias_ref.float() if bias_ref is not None else None, eps=1e-5)
            out_pt = F.layer_norm(x_pt.to(wtype), (d,), weight=weight_pt, bias=bias_pt, eps=1e-5)
        else:
            out_ref = rearrange(F.layer_norm(rearrange(x_ref, "... (g d) -> ... g d", d=group_size).float(), (group_size,), eps=1e-5), "... g d -> ... (g d)") * weight_ref.float()
            if has_bias:
                out_ref = out_ref + bias_ref.float()
            out_pt = rearrange(F.layer_norm(rearrange(x_pt, "... (g d) -> ... g d", d=group_size), (group_size,), eps=1e-5), "... g d -> ... (g d)") * weight_pt
            if has_bias:
                out_pt = out_pt + bias_pt
        if has_z and norm_before_gate:
            out_ref = out_ref * F.silu(z_ref.float())
            out_pt = out_pt * F.silu(z_pt)
    else:
        out_ref = rms_norm_ref(x_ref, weight_ref, bias_ref, z=z_ref, eps=1e-5, group_size=group_size,
                               norm_before_gate=norm_before_gate)
        out_pt = rms_norm_ref(x_pt, weight_pt, bias_pt, z=z_pt, eps=1e-5, group_size=group_size,
                              norm_before_gate=norm_before_gate, upcast=False)
    print(f"Max diff = {(out - out_ref).abs().max().item()}")
    print(f"Max diff Pytorch = {(out_pt - out_ref).abs().max().item()}")
    assert (out - out_ref).abs().max().item() <= 2 * (out_pt - out_ref).abs().max().item() + atol

    g = torch.randn_like(out)
    out.backward(g)
    out_ref.backward(g)
    out_pt.backward(g)
    print(f"Max dx diff = {(x.grad - x_ref.grad).abs().max().item()}")
    print(f"Max dx diff Pytorch = {(x_pt.grad - x_ref.grad).abs().max().item()}")
    if has_z:
        print(f"Max dz diff = {(z.grad - z_ref.grad).abs().max().item()}")
        print(f"Max dz diff Pytorch = {(z_pt.grad - z_ref.grad).abs().max().item()}")
    print(f"Max dw diff = {(weight.grad - weight_ref.grad).abs().max().item()}")
    print(f"Max dw diff Pytorch = {(weight_pt.grad - weight_ref.grad).abs().max().item()}")
    if has_bias:
        print(f"Max db diff = {(bias.grad - bias_ref.grad).abs().max().item()}")
        print(f"Max db diff Pytorch = {(bias_pt.grad - bias_ref.grad).abs().max().item()}")
    assert (x.grad - x_ref.grad).abs().max().item() <= 2 * (x_pt.grad - x_ref.grad).abs().max().item() + atol
    if has_z:
        assert (z.grad - z_ref.grad).abs().max().item() <= 2 * (z_pt.grad - z_ref.grad).abs().max().item() + atol
    assert (weight.grad - weight_ref.grad).abs().max().item() <= 2 * (weight_pt.grad - weight_ref.grad).abs().max().item() + atol
    if has_bias:
        assert (bias.grad - bias_ref.grad).abs().max().item() <= 2 * (bias_pt.grad - bias_ref.grad).abs().max().item() + atol


@pytest.mark.parametrize("norm_before_gate", [False, True])
@pytest.mark.parametrize("is_rms_norm", [False, True])
@pytest.mark.parametrize("has_bias", [False, True])
@pytest.mark.parametrize("d,group_size", [(768, None), (1536, 192)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_layer_norm_gated_non_pow2_masked_loads(
    d, group_size, dtype, has_bias, is_rms_norm, norm_before_gate
):
    """Regression test for #1111: non-power-of-2 group sizes (BLOCK_N > N) must
    zero-fill masked tl.load lanes for z and w so padded lanes cannot poison
    cross-lane mean/variance/c1/c2 reductions."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    device = "cuda"
    eps = 1e-5
    atol = 2e-2 if dtype == torch.float16 else 6e-2

    torch.manual_seed(42)
    m = 16
    x = torch.randn(m, d, dtype=dtype, device=device, requires_grad=True)
    z = torch.randn(m, d, dtype=dtype, device=device, requires_grad=True)
    weight = torch.randn(d, dtype=torch.float32, device=device, requires_grad=True)
    bias = (
        torch.randn(d, dtype=torch.float32, device=device, requires_grad=True)
        if has_bias
        else None
    )

    out, mean, rstd = _layer_norm_fwd(
        x.detach(),
        weight.detach(),
        bias.detach() if bias is not None else None,
        eps,
        z=z.detach(),
        group_size=group_size,
        norm_before_gate=norm_before_gate,
        is_rms_norm=is_rms_norm,
    )
    assert torch.isfinite(out).all()
    assert torch.isfinite(rstd).all()
    if mean is not None:
        assert torch.isfinite(mean).all()

    dy = torch.randn_like(out)
    dx, dw, db, dz, out_recomp = _layer_norm_bwd(
        dy,
        x.detach(),
        weight.detach(),
        bias.detach() if bias is not None else None,
        eps,
        mean,
        rstd,
        z=z.detach(),
        group_size=group_size,
        norm_before_gate=norm_before_gate,
        is_rms_norm=is_rms_norm,
        recompute_output=True,
    )
    for tensor in (dx, dw, dz, out_recomp):
        assert torch.isfinite(tensor).all()
    if db is not None:
        assert torch.isfinite(db).all()
    torch.testing.assert_close(out_recomp, out, atol=atol, rtol=atol)

    # Compare autograd forward + backward against full FP32 PyTorch reference.
    y = layernorm_fn(
        x,
        weight,
        bias,
        z=z,
        eps=eps,
        group_size=group_size,
        norm_before_gate=norm_before_gate,
        is_rms_norm=is_rms_norm,
    )
    y.backward(dy)

    x_ref = x.detach().float().requires_grad_(True)
    z_ref = z.detach().float().requires_grad_(True)
    w_ref = weight.detach().float().requires_grad_(True)
    b_ref = bias.detach().float().requires_grad_(True) if bias is not None else None

    gs = d if group_size is None else group_size
    x_in = x_ref * F.silu(z_ref) if not norm_before_gate else x_ref
    x_grp = rearrange(x_in, "... (g s) -> ... g s", s=gs)
    if is_rms_norm:
        x_norm = x_grp * torch.rsqrt(x_grp.square().mean(dim=-1, keepdim=True) + eps)
    else:
        x_norm = F.layer_norm(x_grp, (gs,), eps=eps)
    y_ref = rearrange(x_norm, "... g s -> ... (g s)") * w_ref
    if b_ref is not None:
        y_ref = y_ref + b_ref
    if norm_before_gate:
        y_ref = y_ref * F.silu(z_ref)
    y_ref.to(dtype).backward(dy)

    torch.testing.assert_close(y.float(), y_ref, atol=atol, rtol=atol)
    torch.testing.assert_close(x.grad.float(), x_ref.grad, atol=atol, rtol=atol)
    torch.testing.assert_close(z.grad.float(), z_ref.grad, atol=atol, rtol=atol)
    torch.testing.assert_close(weight.grad.float(), w_ref.grad, atol=5e-2, rtol=5e-2)
    if bias is not None:
        torch.testing.assert_close(bias.grad.float(), b_ref.grad, atol=5e-2, rtol=5e-2)

    # Verify compiled TTIR carries an explicit `other` value on every masked load.
    for wrapped in (_layer_norm_fwd_1pass_kernel, _layer_norm_bwd_kernel):
        jit_fn = wrapped
        while not hasattr(jit_fn, "cache") and hasattr(jit_fn, "fn"):
            jit_fn = jit_fn.fn
        if not hasattr(jit_fn, "cache"):
            continue
        for entries in jit_fn.cache.values():
            kernels = entries.values() if isinstance(entries, dict) else [entries]
            for kern in kernels:
                ttir = kern.asm.get("ttir", "")
                for line in ttir.splitlines():
                    if "tt.load" in line and "," in line and "tensor<" in line:
                        # Any masked vector load `tt.load %ptr, %mask, %other` has 3 operands before `:`
                        operands = line.split("tt.load", 1)[1].split(":", 1)[0]
                        if operands.count("%") >= 2:
                            assert operands.count("%") >= 3, f"Unpadded masked tt.load: {line}"
