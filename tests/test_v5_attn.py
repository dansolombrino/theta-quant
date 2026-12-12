"""Tests for theta_kernels.v5_attn (SageAttention v5 Forward & Quantized FA2 Backward)."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from theta_kernels.v4_ops import _get_cc, fused_c_attn_sage_prep
from theta_kernels.v5_attn import (
    fused_sage_attention_v5_bwd,
    fused_sage_attention_v5_fwd,
    fused_sage_prep_from_qkv_bf16,
)

CUDA_AVAILABLE = torch.cuda.is_available()
HAS_SM80 = CUDA_AVAILABLE and _get_cc(0) >= (8, 0)
HAS_SM89 = CUDA_AVAILABLE and _get_cc(0) >= (8, 9)


def _cos_and_rel_l2(actual: torch.Tensor, expected: torch.Tensor) -> tuple[float, float]:
    a = actual.float().reshape(-1)
    b = expected.float().reshape(-1)
    cos = F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item()
    rel = (a - b).norm().item() / (b.norm().item() + 1e-12)
    return cos, rel


def _make_theta_qkv(
    B: int,
    H: int,
    T: int,
    D: int,
    *,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    seed: int = 42,
    qk_scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate realistic QK-RMSNorm'd Theta Q, K, V tensors with structured attention."""
    gen = torch.Generator(device=device).manual_seed(seed)
    q = torch.randn((B, H, T, D), generator=gen, device=device, dtype=torch.float32)
    k = torch.randn((B, H, T, D), generator=gen, device=device, dtype=torch.float32)
    # Add low-rank shared structure so attention weights are realistically non-uniform
    r = min(16, D)
    proj = torch.randn((B, H, T, r), generator=gen, device=device, dtype=torch.float32)
    q[..., :r] += proj
    k[..., :r] += proj
    qw = 1.0 + 0.1 * torch.randn((D,), generator=gen, device=device, dtype=torch.float32)
    kw = 1.0 + 0.1 * torch.randn((D,), generator=gen, device=device, dtype=torch.float32)
    q = q * torch.rsqrt(q.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * (qw * qk_scale)
    k = k * torch.rsqrt(k.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * (kw * qk_scale)
    v = torch.randn((B, H, T, D), generator=gen, device=device, dtype=torch.float32)
    return q.to(dtype).contiguous(), k.to(dtype).contiguous(), v.to(dtype).contiguous()


# =============================================================================
# 1. Forward Tests (fused_sage_prep_from_qkv_bf16 & fused_sage_attention_v5_fwd)
# =============================================================================


@pytest.mark.parametrize("out_quant", [None, "int8", "fp8"])
@pytest.mark.parametrize("save_lse", [False, True])
@pytest.mark.parametrize("T", [126, 256])
def test_v5_fwd_cpu_reference(out_quant: str | None, save_lse: bool, T: int):
    B, H, D = 1, 4, 128
    q, k, v = _make_theta_qkv(B, H, T, D, device="cpu", dtype=torch.float32, seed=7)
    q_i8, q_s, k_i8, k_s, v_q, v_s = fused_sage_prep_from_qkv_bf16(q, k, v, v_fp8=True, force_reference=True)
    ref_out = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).contiguous().view(B, T, H * D)
    ref_lse = torch.logsumexp(torch.matmul(q, k.transpose(-2, -1)) * (D ** -0.5), dim=-1)

    res = fused_sage_attention_v5_fwd(
        q_i8,
        q_s,
        k_i8,
        k_s,
        v_q,
        v_s,
        out_dtype=torch.float32,
        save_lse=save_lse,
        out_quant=out_quant,
        force_reference=True,
    )
    if out_quant is None:
        if save_lse:
            out, lse = res
            assert lse.shape == (B, H, T) and lse.dtype == torch.float32
            assert (lse - ref_lse).abs().max().item() < 5e-2
        else:
            out = res
        cos, _ = _cos_and_rel_l2(out, ref_out)
        assert cos > 0.999
    else:
        if save_lse:
            q_out, s_out, lse = res
            assert lse.shape == (B, H, T) and lse.dtype == torch.float32
            assert (lse - ref_lse).abs().max().item() < 5e-2
        else:
            q_out, s_out = res
        assert q_out.shape == (B, T, H * D)
        assert q_out.dtype == (torch.int8 if out_quant == "int8" else torch.float8_e4m3fn)
        assert s_out.shape == (B * T, H) and s_out.dtype == torch.float32
        deq = (q_out.float().view(B * T, H, D) * s_out.unsqueeze(-1)).view(B, T, H * D)
        cos, _ = _cos_and_rel_l2(deq, ref_out)
        assert cos > 0.999


@pytest.mark.skipif(not HAS_SM80, reason="Requires CUDA SM80+")
@pytest.mark.parametrize("shape", [(2, 12, 2048, 128), (1, 24, 126, 128), (1, 8, 300, 128), (1, 8, 256, 64)])
@pytest.mark.parametrize("out_quant", [None, "int8", "fp8"])
@pytest.mark.parametrize("v_fp8", [True, False])
def test_v5_fwd_cuda_correctness(shape: tuple[int, int, int, int], out_quant: str | None, v_fp8: bool):
    if v_fp8 and not HAS_SM89:
        pytest.skip("v_fp8 requires SM89+")
    if out_quant == "fp8" and not HAS_SM89:
        pytest.skip("fp8 out_quant requires SM89+")
    B, H, T, D = shape
    q, k, v = _make_theta_qkv(B, H, T, D, device="cuda", dtype=torch.bfloat16, seed=13)
    q_i8, q_s, k_i8, k_s, v_q, v_s = fused_sage_prep_from_qkv_bf16(q, k, v, v_fp8=v_fp8)

    # Reference via exact FlashAttention-2 (or FP32 SDPA for exact LSE)
    fa_out, fa_lse, *_ = torch.ops.aten._scaled_dot_product_flash_attention(q, k, v, 0.0, False, False)
    ref_btd = fa_out.transpose(1, 2).contiguous().view(B, T, H * D)

    res = fused_sage_attention_v5_fwd(
        q_i8,
        q_s,
        k_i8,
        k_s,
        v_q,
        v_s,
        out_dtype=torch.bfloat16,
        save_lse=True,
        out_quant=out_quant,
    )
    if out_quant is None:
        out, lse = res
        assert out.shape == (B, T, H * D) and out.dtype == torch.bfloat16
        cos, rel = _cos_and_rel_l2(out, ref_btd)
    else:
        q_out, s_out, lse = res
        assert q_out.shape == (B, T, H * D)
        assert q_out.dtype == (torch.int8 if out_quant == "int8" else torch.float8_e4m3fn)
        assert s_out.shape == (B * T, H) and s_out.dtype == torch.float32
        deq = (q_out.float().view(B * T, H, D) * s_out.unsqueeze(-1)).view(B, T, H * D)
        cos, rel = _cos_and_rel_l2(deq, ref_btd)

    assert lse.shape == (B, H, T) and lse.dtype == torch.float32
    assert torch.isfinite(lse).all()
    assert (lse - fa_lse).abs().max().item() < 5e-2
    if out_quant == "fp8" and v_fp8:
        # Cascading FP8 V + FP8 out_quant has theoretical ceiling ~0.9989 vs BF16 FA2;
        # verify both high FA2 cos (>0.9988) AND >0.9992 vs unquantized v5_fwd output!
        out_unq = fused_sage_attention_v5_fwd(q_i8, q_s, k_i8, k_s, v_q, v_s, out_dtype=torch.bfloat16)
        cos_unq, _ = _cos_and_rel_l2(deq, out_unq)
        assert cos_unq > 0.9992, f"out_quant=fp8 vs unquantized v5_fwd: cos={cos_unq:.6f}"
        assert cos > 0.9988, f"shape={shape} out_quant={out_quant} v_fp8={v_fp8}: cos={cos:.6f}, rel={rel:.4f}"
    else:
        assert cos > 0.999, f"shape={shape} out_quant={out_quant} v_fp8={v_fp8}: cos={cos:.6f}, rel={rel:.4f}"


@pytest.mark.skipif(not HAS_SM80, reason="Requires CUDA SM80+")
def test_v5_fwd_compat_with_v4_c_attn_sage_prep():
    """Verify 100% compatibility with v4_ops.fused_c_attn_sage_prep & [B*H, n_blks] scales."""
    B, T, H, D = 2, 256, 8, 128
    C = H * D
    M = B * T
    torch.manual_seed(17)
    a_i8 = torch.randint(-127, 128, (M, C), device="cuda", dtype=torch.int8)
    b_i8 = torch.randint(-127, 128, (3 * C, C), device="cuda", dtype=torch.int8)
    a_s = torch.full((M,), 0.01, device="cuda", dtype=torch.float32)
    b_s = torch.full((3 * C,), 0.01, device="cuda", dtype=torch.float32)
    qw = torch.ones((D,), device="cuda", dtype=torch.bfloat16)
    kw = torch.ones((D,), device="cuda", dtype=torch.bfloat16)

    q_i8, q_s, k_i8, k_s, v_q, v_s = fused_c_attn_sage_prep(
        a_i8, b_i8, a_s, b_s, qw, kw, B, T, H, v_fp8=HAS_SM89
    )
    n_blks = q_s.shape[-1]
    # Test both [B, H, n_blks] and flattened [B*H, n_blks] scale inputs + scale_layout="hm"
    out_3d, lse_3d = fused_sage_attention_v5_fwd(q_i8, q_s, k_i8, k_s, v_q, v_s, save_lse=True)
    q_out_hm, s_out_hm, lse_2d = fused_sage_attention_v5_fwd(
        q_i8,
        q_s.reshape(B * H, n_blks),
        k_i8,
        k_s.reshape(B * H, n_blks),
        v_q,
        v_s.reshape(B * H, n_blks) if v_s is not None else None,
        save_lse=True,
        out_quant="int8",
        scale_layout="hm",
    )
    assert s_out_hm.shape == (H, B * T)
    assert torch.allclose(lse_3d, lse_2d, atol=1e-5)
    deq = (q_out_hm.float().view(B * T, H, D) * s_out_hm.t().unsqueeze(-1)).view(B, T, H * D)
    cos, _ = _cos_and_rel_l2(deq, out_3d)
    assert cos > 0.9998


# =============================================================================
# 2. Backward Tests (fused_sage_attention_v5_bwd)
# =============================================================================


@pytest.mark.skipif(not HAS_SM80, reason="Requires CUDA SM80+")
@pytest.mark.parametrize(
    "shape",
    [
        (2, 24, 2048, 128),  # theta-3B
        (2, 12, 2048, 128),  # theta-1B
        (1, 24, 126, 128),   # theta-lopt
        (1, 8, 300, 128),    # arbitrary non-multiple-of-64 T
        (1, 8, 256, 64),     # head_dim=64
    ],
)
@pytest.mark.parametrize("use_fp8", [True, False])
def test_v5_bwd_mode_a_bf16_correctness(shape: tuple[int, int, int, int], use_fp8: bool):
    B, H, T, D = shape
    q, k, v = _make_theta_qkv(B, H, T, D, device="cuda", dtype=torch.bfloat16, seed=42)
    out, lse, cum_q, cum_k, max_q, max_k, seed, off, _ = torch.ops.aten._scaled_dot_product_flash_attention(
        q, k, v, 0.0, False, False
    )
    gen = torch.Generator(device="cuda").manual_seed(99)
    dO = torch.randn((B, H, T, D), generator=gen, device="cuda", dtype=torch.bfloat16)

    dq_ref, dk_ref, dv_ref = torch.ops.aten._scaled_dot_product_flash_attention_backward(
        dO, q, k, v, out, lse, cum_q, cum_k, max_q, max_k, 0.0, False, seed, off
    )
    dq, dk, dv = fused_sage_attention_v5_bwd(dO, q, k, v, out, lse, use_fp8=use_fp8)

    for name, act, ref in [("dQ", dq, dq_ref), ("dK", dk, dk_ref), ("dV", dv, dv_ref)]:
        assert act.shape == ref.shape and act.dtype == dO.dtype
        assert torch.isfinite(act).all(), f"{name} has NaN/Inf on shape={shape}"
        cos, rel = _cos_and_rel_l2(act, ref)
        assert cos >= 0.999, f"{name} shape={shape} use_fp8={use_fp8}: cos={cos:.6f} < 0.999 (rel={rel:.4f})"
        assert rel < 0.05, f"{name} shape={shape} use_fp8={use_fp8}: rel={rel:.4f} >= 0.05 (cos={cos:.6f})"


@pytest.mark.skipif(not HAS_SM80, reason="Requires CUDA SM80+")
@pytest.mark.parametrize("grad_scale", [1e-5, 1e2])
@pytest.mark.parametrize("use_fp8", [True, False])
def test_v5_bwd_extreme_gradient_scales(grad_scale: float, use_fp8: bool):
    """Verify zero NaN/Inf and high precision on tiny (1e-5) and huge (1e2) gradients."""
    B, H, T, D = 1, 8, 256, 128
    q, k, v = _make_theta_qkv(B, H, T, D, device="cuda", dtype=torch.bfloat16, seed=101)
    out, lse, cum_q, cum_k, max_q, max_k, seed, off, _ = torch.ops.aten._scaled_dot_product_flash_attention(
        q, k, v, 0.0, False, False
    )
    gen = torch.Generator(device="cuda").manual_seed(202)
    dO = (torch.randn((B, H, T, D), generator=gen, device="cuda", dtype=torch.float32) * grad_scale).to(torch.bfloat16)

    dq_ref, dk_ref, dv_ref = torch.ops.aten._scaled_dot_product_flash_attention_backward(
        dO, q, k, v, out, lse, cum_q, cum_k, max_q, max_k, 0.0, False, seed, off
    )
    dq, dk, dv = fused_sage_attention_v5_bwd(dO, q, k, v, out, lse, use_fp8=use_fp8)

    for name, act, ref in [("dQ", dq, dq_ref), ("dK", dk, dk_ref), ("dV", dv, dv_ref)]:
        assert torch.isfinite(act).all(), f"{name} has NaN/Inf at grad_scale={grad_scale}"
        cos, rel = _cos_and_rel_l2(act, ref)
        assert cos >= 0.999, f"{name} grad_scale={grad_scale} use_fp8={use_fp8}: cos={cos:.6f}"
        assert rel < 0.05, f"{name} grad_scale={grad_scale} use_fp8={use_fp8}: rel={rel:.4f}"


@pytest.mark.skipif(not HAS_SM80, reason="Requires CUDA SM80+")
def test_v5_bwd_zero_gradient_no_nan():
    B, H, T, D = 1, 4, 128, 128
    q, k, v = _make_theta_qkv(B, H, T, D, device="cuda", dtype=torch.bfloat16, seed=55)
    out, lse, *_ = torch.ops.aten._scaled_dot_product_flash_attention(q, k, v, 0.0, False, False)
    dO = torch.zeros_like(out)
    dq, dk, dv = fused_sage_attention_v5_bwd(dO, q, k, v, out, lse, use_fp8=True)
    for t in (dq, dk, dv):
        assert torch.isfinite(t).all()
        assert t.abs().max().item() == 0.0


@pytest.mark.skipif(not HAS_SM80, reason="Requires CUDA SM80+")
@pytest.mark.parametrize("T", [126, 512])
@pytest.mark.parametrize("v_fp8", [True, False])
def test_v5_bwd_mode_b_prequantized(T: int, v_fp8: bool):
    """Verify Mode B (pre-quantized q_i8, k_i8, v_fp8/v_f16 with q=k=v=None and 3D out from v5_fwd)."""
    if v_fp8 and not HAS_SM89:
        pytest.skip("v_fp8 requires SM89+")
    B, H, D = 1, 8, 128
    q, k, v = _make_theta_qkv(B, H, T, D, device="cuda", dtype=torch.bfloat16, seed=77)
    q_i8, q_s, k_i8, k_s, v_q, v_s = fused_sage_prep_from_qkv_bf16(q, k, v, v_fp8=v_fp8)
    out_btd, lse_v5 = fused_sage_attention_v5_fwd(q_i8, q_s, k_i8, k_s, v_q, v_s, save_lse=True)

    fa_out, fa_lse, cum_q, cum_k, max_q, max_k, seed, off, _ = torch.ops.aten._scaled_dot_product_flash_attention(
        q, k, v, 0.0, False, False
    )
    gen = torch.Generator(device="cuda").manual_seed(88)
    dO = torch.randn((B, H, T, D), generator=gen, device="cuda", dtype=torch.bfloat16)
    dq_ref, dk_ref, dv_ref = torch.ops.aten._scaled_dot_product_flash_attention_backward(
        dO, q, k, v, fa_out, fa_lse, cum_q, cum_k, max_q, max_k, 0.0, False, seed, off
    )

    n_blks = q_s.shape[-1]
    dq, dk, dv = fused_sage_attention_v5_bwd(
        dO,
        None,
        None,
        None,
        out_btd,
        lse_v5,
        q_i8=q_i8,
        k_i8=k_i8,
        v_fp8=v_q,
        q_s=q_s.reshape(B * H, n_blks),
        k_s=k_s.reshape(B * H, n_blks),
        v_s=v_s.reshape(B * H, n_blks) if v_s is not None else None,
        use_fp8=HAS_SM89,
    )
    # Note: when v_fp8=True (FP8 V + FP8 dO in dP + FP8 dS/K/Q), 2x FP8 in dP+dQ has ~0.9985-0.9992 cos;
    # when v_fp8=False (INT8 dP), cos >= 0.999. Check exact reference match AND high cos vs FA2!
    dq_pq_ref, dk_pq_ref, dv_pq_ref = fused_sage_attention_v5_bwd(
        dO,
        None,
        None,
        None,
        out_btd,
        lse_v5,
        q_i8=q_i8,
        k_i8=k_i8,
        v_fp8=v_q,
        q_s=q_s,
        k_s=k_s,
        v_s=v_s,
        force_reference=True,
    )
    min_fa2_cos = 0.998 if v_fp8 else 0.999
    for name, act, pq_ref, fa_ref in [
        ("dQ", dq, dq_pq_ref, dq_ref),
        ("dK", dk, dk_pq_ref, dk_ref),
        ("dV", dv, dv_pq_ref, dv_ref),
    ]:
        assert torch.isfinite(act).all()
        cos_pq, rel_pq = _cos_and_rel_l2(act, pq_ref)
        cos_fa, rel_fa = _cos_and_rel_l2(act, fa_ref)
        assert cos_pq >= 0.9988, f"Mode B {name} vs prequant ref: cos={cos_pq:.6f}, rel={rel_pq:.4f}"
        assert cos_fa >= min_fa2_cos, f"Mode B {name} vs FA2 ref (v_fp8={v_fp8}): cos={cos_fa:.6f}, rel={rel_fa:.4f}"


# =============================================================================
# 3. CUDA Graph Capture & Replay Tests (Zero Host Syncs, Exact Eager Parity)
# =============================================================================


@pytest.mark.skipif(not HAS_SM80, reason="Requires CUDA SM80+")
def test_v5_fwd_and_bwd_cuda_graph_exact_match():
    """Capture v5 fwd (with out_quant + save_lse) and v5 bwd (Mode A & Mode B) in CUDAGraph."""
    B, H, T, D = 1, 8, 256, 128
    q1, k1, v1 = _make_theta_qkv(B, H, T, D, device="cuda", dtype=torch.bfloat16, seed=1)
    q2, k2, v2 = _make_theta_qkv(B, H, T, D, device="cuda", dtype=torch.bfloat16, seed=2)
    do1 = torch.randn((B, H, T, D), device="cuda", dtype=torch.bfloat16)
    do2 = torch.randn((B, H, T, D), device="cuda", dtype=torch.bfloat16)

    # Static buffers for graph capture
    sq = q1.clone()
    sk = k1.clone()
    sv = v1.clone()
    sdo = do1.clone()

    def run_pipeline(q_in: torch.Tensor, k_in: torch.Tensor, v_in: torch.Tensor, do_in: torch.Tensor):
        q_i8, q_s, k_i8, k_s, v_q, v_s = fused_sage_prep_from_qkv_bf16(q_in, k_in, v_in, v_fp8=HAS_SM89)
        out_bf16, lse = fused_sage_attention_v5_fwd(q_i8, q_s, k_i8, k_s, v_q, v_s, save_lse=True)
        q_out, s_out = fused_sage_attention_v5_fwd(
            q_i8, q_s, k_i8, k_s, v_q, v_s, out_quant="fp8" if HAS_SM89 else "int8"
        )
        dq_a, dk_a, dv_a = fused_sage_attention_v5_bwd(do_in, q_in, k_in, v_in, out_bf16, lse, use_fp8=HAS_SM89)
        dq_b, dk_b, dv_b = fused_sage_attention_v5_bwd(
            do_in, None, None, None, out_bf16, lse, q_i8=q_i8, k_i8=k_i8, v_fp8=v_q, q_s=q_s, k_s=k_s, v_s=v_s
        )
        return out_bf16, lse, q_out, s_out, dq_a, dk_a, dv_a, dq_b, dk_b, dv_b

    # Warmup (triggers Triton autotune outside capture!)
    for _ in range(3):
        run_pipeline(sq, sk, sv, sdo)
    torch.cuda.synchronize()

    # Capture graph
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        g_outs = run_pipeline(sq, sk, sv, sdo)
    torch.cuda.synchronize()

    # Replay with completely different input data and verify exact match with eager!
    sq.copy_(q2)
    sk.copy_(k2)
    sv.copy_(v2)
    sdo.copy_(do2)
    g.replay()
    torch.cuda.synchronize()

    eager_outs = run_pipeline(q2, k2, v2, do2)
    torch.cuda.synchronize()

    for idx, (go, eo) in enumerate(zip(g_outs, eager_outs)):
        assert go.shape == eo.shape and go.dtype == eo.dtype
        assert torch.equal(go.float(), eo.float()), f"Graph output #{idx} differed from eager!"
