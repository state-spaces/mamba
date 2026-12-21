# Regression tests for 32-bit pointer offsets in the SSD Triton kernels,
# see https://github.com/state-spaces/mamba/issues/1015.
#
# The kernels compute a chunk's base offset as pid_c * chunk_size * stride_seqlen
# (and, in the state-passing backward, (nchunks - 1) * stride_chunk). If the
# product is formed in int32 it wraps once it reaches 2**31, and the kernel
# silently reads the wrong memory. Real models hit this with x / B / C / dt / z
# passed as column slices of one fused projection, whose time stride is the
# full projection width.
#
# To keep the tests fast, they use a very large time stride and only a few
# chunks instead of a realistic width and hundreds of thousands of tokens: the
# offsets are the same, the compute is tiny. Memory is unavoidable (an offset
# past 2**31 elements needs an allocation that large), so each test needs
# about 10 GiB of free GPU memory and is skipped otherwise.
#
# A guard region of just over 2**31 elements sits in front of the inputs, inside the same
# allocation, so that a wrapped (negative) offset reads the guard instead of
# faulting. A broken kernel therefore fails the comparison rather than
# crashing the test process.

import pytest
import torch

from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined
from mamba_ssm.ops.triton.ssd_state_passing import _state_passing_bwd, _state_passing_fwd
from mamba_ssm.utils.determinism import set_deterministic_mode

INT32_MAX = 2**31 - 1
GUARD = 2**31 + 2**20  # wrapped offsets land at about -2**31, plus some margin


def require_free_gpu_memory(gib):
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    free, _ = torch.cuda.mem_get_info()
    if free < gib * 2**30:
        pytest.skip(f"needs {gib} GiB of free GPU memory, {free / 2**30:.1f} GiB free")


def guarded_rows(nrows, row_stride, ncols, guard=GUARD, dtype=torch.bfloat16):
    """(nrows, ncols) view with row stride `row_stride`, placed after a `guard`-element guard."""
    buf = torch.empty(guard + (nrows - 1) * row_stride + ncols, dtype=dtype, device="cuda")
    buf[:guard].fill_(7.0)
    rows = buf[guard:].as_strided((nrows, ncols), (row_stride, 1))
    rows.normal_()
    return rows


def split_columns(rows, shapes):
    """Consecutive column slices of `rows`, each viewed as (1, nrows, *shape)."""
    out, start = [], 0
    for shape in shapes:
        width = 1
        for s in shape:
            width *= s
        out.append(rows[:, start:start + width].view(1, rows.shape[0], *shape))
        start += width
    return out


def ssd_inputs(seqlen, row_stride, nheads, headdim, ngroups, dstate):
    shapes = [(nheads, headdim), (nheads, headdim), (ngroups, dstate), (ngroups, dstate), (nheads,)]
    ncols = sum(s[0] * (s[1] if len(s) > 1 else 1) for s in shapes)
    rows = guarded_rows(seqlen, row_stride, ncols)
    z, x, B, C, dt = split_columns(rows, shapes)
    A = -torch.exp(torch.rand(nheads, device="cuda"))
    D = torch.randn(nheads, device="cuda")
    dt_bias = torch.randn(nheads, device="cuda") - 2.0
    return z, x, B, C, dt, A, D, dt_bias


# chunk 1 starts at 128 * 2**24 = 2**31 elements, the last row of a chunk at
# 127 * 2**24 + ncols < 2**31: only the chunk base offset needs 64 bits.
SEQLEN, CHUNK_SIZE, ROW_STRIDE = 160, 128, 2**24
NHEADS, HEADDIM, NGROUPS, DSTATE = 4, 64, 1, 64


def check_offsets_reach_int32_limit(seqlen, chunk_size, row_stride, ncols):
    nchunks = (seqlen + chunk_size - 1) // chunk_size
    assert (nchunks - 1) * chunk_size * row_stride > INT32_MAX
    assert (chunk_size - 1) * row_stride + ncols <= INT32_MAX


@pytest.mark.parametrize("has_z", [False, True])
def test_chunk_scan_combined_fwd_large_time_stride(has_z):
    require_free_gpu_memory(12)
    torch.manual_seed(0)
    z, x, B, C, dt, A, D, dt_bias = ssd_inputs(SEQLEN, ROW_STRIDE, NHEADS, HEADDIM, NGROUPS, DSTATE)
    check_offsets_reach_int32_limit(SEQLEN, CHUNK_SIZE, ROW_STRIDE, 2 * NHEADS * HEADDIM + 2 * NGROUPS * DSTATE + NHEADS)
    z = z if has_z else None
    kwargs = dict(D=D, dt_bias=dt_bias, dt_softplus=True, return_final_states=True)
    out, final_states = mamba_chunk_scan_combined(x, dt, A, B, C, CHUNK_SIZE, z=z, **kwargs)
    contiguous = [t.contiguous() if t is not None else None for t in (x, dt, B, C, z)]
    x_c, dt_c, B_c, C_c, z_c = contiguous
    out_ref, final_states_ref = mamba_chunk_scan_combined(x_c, dt_c, A, B_c, C_c, CHUNK_SIZE, z=z_c, **kwargs)
    # Same kernels and configs on the same values: only the addressing differs.
    assert torch.equal(out, out_ref)
    assert torch.equal(final_states, final_states_ref)


def test_chunk_scan_combined_bwd_large_time_stride():
    require_free_gpu_memory(12)
    torch.manual_seed(0)
    z, x, B, C, dt, A, D, dt_bias = ssd_inputs(SEQLEN, ROW_STRIDE, NHEADS, HEADDIM, NGROUPS, DSTATE)
    check_offsets_reach_int32_limit(SEQLEN, CHUNK_SIZE, ROW_STRIDE, 2 * NHEADS * HEADDIM + 2 * NGROUPS * DSTATE + NHEADS)
    dout = torch.randn(1, SEQLEN, NHEADS, HEADDIM, device="cuda", dtype=x.dtype)

    def grads(tensors):
        leaves = [t.detach().requires_grad_() for t in tensors]
        z_, x_, B_, C_, dt_, A_, D_, dt_bias_ = leaves
        out = mamba_chunk_scan_combined(x_, dt_, A_, B_, C_, CHUNK_SIZE, D=D_, z=z_, dt_bias=dt_bias_,
                                        dt_softplus=True)
        out.backward(dout)
        return [out.detach()] + [t.grad for t in leaves]

    set_deterministic_mode(True)
    try:
        strided = grads((z, x, B, C, dt, A, D, dt_bias))
        reference = grads((z.contiguous(), x.contiguous(), B.contiguous(), C.contiguous(), dt.contiguous(),
                           A, D, dt_bias))
    finally:
        set_deterministic_mode(None)
    names = ["out", "dz", "dx", "dB", "dC", "ddt", "dA", "dD", "ddt_bias"]
    differ = [name for name, a, b in zip(names, strided, reference) if not torch.equal(a, b)]
    assert not differ, f"differ from the contiguous run: {differ}"


def test_state_passing_large_chunk_stride():
    # _state_passing_bwd_kernel starts at the last chunk: (nchunks - 1) * stride_chunk.
    # With contiguous states that stride is nheads * headdim * dstate, so a model with
    # 64 heads of 64 x 128 reaches 2**31 at 4,097 chunks (524,289 tokens at chunk size 128).
    require_free_gpu_memory(12)
    torch.manual_seed(0)
    nchunks, nheads, dim, chunk_stride = 3, 2, 64, 2**30
    assert (nchunks - 1) * chunk_stride > INT32_MAX
    # The backward kernel walks back one chunk at a time from the (wrapped) last-chunk
    # offset -2**31, so the guard has to cover nchunks - 2 more chunks below that.
    rows = guarded_rows(nchunks, chunk_stride, 2 * nheads * dim, guard=GUARD + (nchunks - 2) * chunk_stride)
    states, dout = split_columns(rows, [(nheads, dim), (nheads, dim)])
    dA_chunk_cumsum = -torch.rand(1, nheads, nchunks, device="cuda")
    dfinal_states = torch.randn(1, nheads, dim, device="cuda")

    out, final_states = _state_passing_fwd(states, dA_chunk_cumsum)
    out_ref, final_states_ref = _state_passing_fwd(states.contiguous(), dA_chunk_cumsum)
    assert torch.equal(out, out_ref)
    assert torch.equal(final_states, final_states_ref)

    dstates, ddA, _ = _state_passing_bwd(states, dA_chunk_cumsum, dout, dfinal_states=dfinal_states)
    dstates_ref, ddA_ref, _ = _state_passing_bwd(states.contiguous(), dA_chunk_cumsum, dout.contiguous(),
                                                 dfinal_states=dfinal_states)
    assert torch.equal(dstates, dstates_ref)
    assert torch.equal(ddA, ddA_ref)
