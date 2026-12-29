import pytest
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _load_sla_module():
    pytest.importorskip("triton")
    from lightx2v.common.ops.attn.kernels import sla_kernel

    return sla_kernel


def _make_inputs(batch, heads, seq_len, dim, dtype=torch.bfloat16, seed=0):
    torch.manual_seed(seed)
    q = torch.randn((batch, heads, seq_len, dim), device="cuda", dtype=dtype, requires_grad=True)
    k = torch.randn((batch, heads, seq_len, dim), device="cuda", dtype=dtype, requires_grad=True)
    v = torch.randn((batch, heads, seq_len, dim), device="cuda", dtype=dtype, requires_grad=True)
    return q, k, v


def _sdpa_block_ref(q, k, v, valid_k_blocks, block_n, qk_scale):
    _, _, seq_len, _ = q.shape
    mask = torch.full((seq_len, seq_len), float("-inf"), device=q.device, dtype=torch.float32)
    for blk in valid_k_blocks:
        start = blk * block_n
        end = min(start + block_n, seq_len)
        if 0 <= start < seq_len:
            mask[:, start:end] = 0.0
    q_r = q.detach().clone().requires_grad_(True)
    k_r = k.detach().clone().requires_grad_(True)
    v_r = v.detach().clone().requires_grad_(True)
    out = F.scaled_dot_product_attention(q_r.float(), k_r.float(), v_r.float(), attn_mask=mask, scale=qk_scale)
    return out.to(q.dtype), q_r, k_r, v_r


def test_sla_topk_zero_produces_zeros_and_no_nan():
    sla_kernel = _load_sla_module()
    b, h, seq_len, dim = 1, 2, 128, 64
    block_m, block_n = 64, 64
    m_blocks = (seq_len + block_m - 1) // block_m
    n_blocks = (seq_len + block_n - 1) // block_n
    qk_scale = dim**-0.5

    q, k, v = _make_inputs(b, h, seq_len, dim, seed=1)
    lut = torch.empty((b, h, m_blocks, 0), device="cuda", dtype=torch.int32)
    k_block_id = torch.zeros((b, h, m_blocks, n_blocks), device="cuda", dtype=torch.int32)

    out = sla_kernel._attention.apply(q, k, v, k_block_id, lut, 0, block_m, block_n, qk_scale)
    assert torch.isfinite(out).all()
    assert torch.equal(out, torch.zeros_like(out))

    dout = torch.randn_like(out)
    out.backward(dout)
    for grad in (q.grad, k.grad, v.grad):
        assert torch.isfinite(grad).all()
        assert torch.equal(grad, torch.zeros_like(grad))

    lse = torch.empty((b, h, seq_len), device="cuda", dtype=torch.float32)
    o_s = torch.empty_like(v)
    sla_kernel._attn_fwd[(m_blocks, b * h)](
        q,
        k,
        v,
        qk_scale,
        0,
        lut,
        lse,
        o_s,
        seq_len,
        m_blocks,
        dim,
        block_m,
        block_n,
        num_warps=4,
        num_stages=3,
    )
    assert torch.equal(o_s, torch.zeros_like(o_s))
    assert (lse == float("-inf")).all()


@pytest.mark.parametrize("lut_entries", [[999, 999], [-1, -1]])
def test_sla_all_invalid_blocks_produce_zeros_and_no_nan(lut_entries):
    sla_kernel = _load_sla_module()
    b, h, seq_len, dim = 1, 2, 128, 64
    block_m, block_n = 64, 64
    m_blocks = (seq_len + block_m - 1) // block_m
    n_blocks = (seq_len + block_n - 1) // block_n
    qk_scale = dim**-0.5

    q, k, v = _make_inputs(b, h, seq_len, dim, seed=2)
    lut = torch.tensor(lut_entries, device="cuda", dtype=torch.int32).view(1, 1, 1, 2).repeat(b, h, m_blocks, 1).contiguous()
    k_block_id = torch.zeros((b, h, m_blocks, n_blocks), device="cuda", dtype=torch.int32)

    out = sla_kernel._attention.apply(q, k, v, k_block_id, lut, len(lut_entries), block_m, block_n, qk_scale)
    assert torch.isfinite(out).all()
    assert torch.equal(out, torch.zeros_like(out))

    dout = torch.randn_like(out)
    out.backward(dout)
    for grad in (q.grad, k.grad, v.grad):
        assert torch.isfinite(grad).all()
        assert torch.equal(grad, torch.zeros_like(grad))


@pytest.mark.parametrize("lut_entries", [[999, 0], [-1, 0]])
def test_sla_invalid_first_block_matches_sdpa(lut_entries):
    sla_kernel = _load_sla_module()
    b, h, seq_len, dim = 1, 2, 128, 64
    block_m, block_n = 64, 64
    m_blocks = (seq_len + block_m - 1) // block_m
    n_blocks = (seq_len + block_n - 1) // block_n
    qk_scale = dim**-0.5

    q, k, v = _make_inputs(b, h, seq_len, dim, seed=3)
    lut = torch.tensor(lut_entries, device="cuda", dtype=torch.int32).view(1, 1, 1, 2).repeat(b, h, m_blocks, 1).contiguous()
    k_block_id = torch.zeros((b, h, m_blocks, n_blocks), device="cuda", dtype=torch.int32)
    k_block_id[..., 0] = 1

    out = sla_kernel._attention.apply(q, k, v, k_block_id, lut, len(lut_entries), block_m, block_n, qk_scale)
    dout = torch.randn_like(out)
    out.backward(dout)

    ref_out, q_r, k_r, v_r = _sdpa_block_ref(q, k, v, [0], block_n, qk_scale)
    ref_out.backward(dout)

    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, ref_out, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(q.grad, q_r.grad, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(k.grad, k_r.grad, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(v.grad, v_r.grad, atol=2e-2, rtol=2e-2)


def test_sla_bwd_guards_neg_inf_lse():
    sla_kernel = _load_sla_module()
    b, h, seq_len, dim = 1, 2, 128, 64
    block_m, block_n = 64, 64
    m_blocks = (seq_len + block_m - 1) // block_m
    n_blocks = (seq_len + block_n - 1) // block_n
    qk_scale = dim**-0.5

    q, k, v = _make_inputs(b, h, seq_len, dim, seed=4)
    do_s = torch.randn_like(v)
    delta_s = torch.zeros((b, h, seq_len), device="cuda", dtype=torch.float32)
    lse = torch.full((b, h, seq_len), float("-inf"), device="cuda", dtype=torch.float32)
    lut = torch.zeros((b, h, m_blocks, 1), device="cuda", dtype=torch.int32)
    k_block_id = torch.ones((b, h, m_blocks, n_blocks), device="cuda", dtype=torch.int32)

    dq = torch.empty_like(q)
    sla_kernel._attn_bwd_dq[(m_blocks, b * h)](
        q,
        k,
        v,
        lse,
        delta_s,
        do_s,
        dq,
        lut,
        qk_scale,
        1,
        seq_len,
        m_blocks,
        dim,
        block_m,
        block_n,
        num_warps=4,
        num_stages=4,
    )
    assert torch.isfinite(dq).all()
    assert torch.equal(dq, torch.zeros_like(dq))

    dk = torch.empty_like(k)
    dv = torch.empty_like(v)
    sla_kernel._attn_bwd_dkdv[(n_blocks, b * h)](
        q,
        k,
        v,
        do_s,
        dk,
        dv,
        qk_scale,
        k_block_id,
        lse,
        delta_s,
        seq_len,
        m_blocks,
        n_blocks,
        dim,
        block_m,
        block_n,
        BLOCK_SLICE_FACTOR=block_m // 64,
        num_warps=4,
        num_stages=4,
    )
    assert torch.isfinite(dk).all() and torch.isfinite(dv).all()
    assert torch.equal(dk, torch.zeros_like(dk))
    assert torch.equal(dv, torch.zeros_like(dv))


@pytest.mark.parametrize("block_m,block_n", [(64, 64), (128, 128)])
def test_sla_tail_seqlen_matches_sdpa(block_m, block_n):
    sla_kernel = _load_sla_module()
    b, h, seq_len, dim = 1, 2, 96, 64
    m_blocks = (seq_len + block_m - 1) // block_m
    n_blocks = (seq_len + block_n - 1) // block_n
    qk_scale = dim**-0.5

    q, k, v = _make_inputs(b, h, seq_len, dim, seed=5)
    valid_blocks = list(range(n_blocks))
    lut = torch.tensor(valid_blocks, device="cuda", dtype=torch.int32).view(1, 1, 1, n_blocks).repeat(b, h, m_blocks, 1).contiguous()
    k_block_id = torch.ones((b, h, m_blocks, n_blocks), device="cuda", dtype=torch.int32)

    out = sla_kernel._attention.apply(q, k, v, k_block_id, lut, n_blocks, block_m, block_n, qk_scale)
    dout = torch.randn_like(out)
    out.backward(dout)

    ref_out, q_r, k_r, v_r = _sdpa_block_ref(q, k, v, valid_blocks, block_n, qk_scale)
    ref_out.backward(dout)

    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, ref_out, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(q.grad, q_r.grad, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(k.grad, k_r.grad, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(v.grad, v_r.grad, atol=2e-2, rtol=2e-2)
