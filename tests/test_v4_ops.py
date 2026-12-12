"""Comprehensive tests for v4 Theta fused kernels, multi-arch SMEM pruning, W4/NVFP4 unpackers,
non-atomic L2 Split-K GEMMs, GraphedThetaRefiner, and GraphedLatentOptStep.

Covers:
1. CPU reference parity tests (``force_reference=True`` / CPU tensors, always run without GPU)
   for every v4 op and ``prune_configs_for_sm`` mocked across SM 7.5, SM 8.6, and SM 8.9.
2. Offline Triton PTX compilation of key v4 kernels for ``sm_89``, ``sm_86``, and ``sm_75``
   (runs even with ``CUDA_VISIBLE_DEVICES=""``).
3. Live CUDA parity tests (skipped automatically on CPU-only runs) for every v4 Triton kernel
   on both ``T=256`` (``M=512``) and ``T=126`` (``M=126``), single-buffer W4/NVFP4 scratch
   ``data_ptr()`` reuse, mini-``ThetaModel`` end-to-end tests (``int8``, ``fp8``, ``fp8+low_memory``,
   ``w4a8``, native ``nvfp4``) including ``GraphedThetaEncoder``, ``GraphedThetaDecoder``,
   ``GraphedThetaRefiner`` (with ``valid_bs=1`` padded remainder parity), and 5-step
   ``GraphedLatentOptStep`` CUDA Graph parity vs eager loop.
"""

from __future__ import annotations

import copy
from typing import Any, Optional

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from theta import ThetaConfig, ThetaModel
from theta_kernels import (
    FastW4A8Linear,
    GraphedThetaDecoder,
    GraphedThetaEncoder,
    GraphedThetaRefiner,
    SM89_F16ACC_WEIGHT_MAX,
    accelerate_theta,
    compute_nvfp4_col_scale,
    compute_w4_signed_col_scale,
    fused_adaln_ln_bwd_add_mul_gate_quant,
    fused_adam_step_bf16_cast,
    fused_adjoint_fp8_splitk_l2_matmul,
    fused_adjoint_int8_splitk_l2_matmul,
    fused_c_attn_qk_rmsnorm,
    fused_c_attn_sage_prep,
    fused_cfc_gelu_g128_fp8,
    fused_cproj_bwd_gelu_bwd_g128_fp8,
    fused_fp8_splitk_l2_matmul,
    fused_fp8_to_int8_row_quant,
    fused_g128_fp8_adjoint_matmul,
    fused_g128_fp8_matmul,
    fused_gelu_bwd_quant_from_int8_fixed,
    fused_gelu_quant_from_fp8,
    fused_gelu_quant_save_int8_fixed,
    fused_int8_matmul_fp8_out,
    fused_int8_splitk_l2_matmul,
    fused_ln_adaln_out,
    fused_ln_adaln_out_bwd,
    fused_mul_gate_quant_v3,
    fused_row_quant_fp8,
    fused_row_quant_int8,
    fused_sage_attention_v4,
    fused_w4a8_coalesced_splitk_l2_matmul,
    make_graphed_decoder,
    make_graphed_encoder,
    make_graphed_refiner,
    pack_int4_signed_for_w4a8,
    prune_configs_for_sm,
    unpack_int4_signed_for_w4a8,
    unpack_nvfp4_to_int8,
    unpack_nvfp4_to_int8_transposed,
    unpack_w4_signed_to_int8,
    unpack_w4_signed_to_int8_transposed,
)
from theta_kernels.triton_ops import _TRITON_AVAILABLE
import theta_kernels.v4_ops as v4


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().float().reshape(-1)
    bf = b.detach().float().reshape(-1)
    return float(F.cosine_similarity(af, bf, dim=0).item())


@pytest.fixture(scope="module", autouse=True)
def _fast_triton_autotune():
    """Keep Triton autotuning fast (warmup=1ms, rep=2ms) during unit tests while still
    running ``prune_configs_for_sm`` and benchmarking every pruned config on GPU."""
    if not (_TRITON_AVAILABLE and torch.cuda.is_available()):
        yield
        return
    import triton.testing
    from triton.runtime import driver

    orig_do_bench = triton.testing.do_bench
    orig_get_bm = driver.active.get_benchmarker

    def _quick_bench(fn, *args, **kwargs):
        kwargs.setdefault("warmup", 1)
        kwargs.setdefault("rep", 2)
        return orig_do_bench(fn, *args, **kwargs)

    triton.testing.do_bench = _quick_bench
    driver.active.get_benchmarker = lambda: _quick_bench
    try:
        yield
    finally:
        triton.testing.do_bench = orig_do_bench
        driver.active.get_benchmarker = orig_get_bm


def _quant_w_int8(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    amax = w.float().abs().amax(dim=1).clamp(min=1e-8)
    s = amax / 127.0
    q = torch.round(w.float() / s.unsqueeze(1)).clamp(-127, 127).to(torch.int8)
    return q.contiguous(), s.contiguous()


def _quant_w_fp8(w: torch.Tensor, qmax: float = SM89_F16ACC_WEIGHT_MAX) -> tuple[torch.Tensor, torch.Tensor]:
    amax = w.float().abs().amax(dim=1).clamp(min=1e-12)
    s = amax / qmax
    q = (w.float() / s.unsqueeze(1)).clamp(-qmax, qmax).to(torch.float8_e4m3fn)
    return q.contiguous(), s.contiguous()


def _pack_synthetic_nvfp4(
    w: torch.Tensor, global_scale: Optional[float] = 2.0
) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Quantize and pack a float weight matrix ``[N, K]`` (``K % 16 == 0``) into compressed-tensors NVFP4."""
    N, K = w.shape
    assert K % 16 == 0
    dev = w.device
    lut = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=dev, dtype=torch.float32)
    w_blk = w.detach().float().view(N, K // 16, 16)
    amax = w_blk.abs().amax(dim=-1).clamp(min=1e-6)
    if global_scale is not None:
        gs_val = float(global_scale)
        ws_f = (amax / 6.0) * gs_val
        gs_t: Optional[torch.Tensor] = torch.tensor([gs_val], device=dev, dtype=torch.float32)
    else:
        ws_f = amax / 6.0
        gs_t = None
    ws_fp8 = ws_f.clamp(min=1e-4, max=448.0).to(torch.float8_e4m3fn)
    eff_sc = (ws_fp8.float() / float(global_scale)) if global_scale is not None else ws_fp8.float()
    scaled = (w_blk / eff_sc.unsqueeze(-1)).clamp(-6.0, 6.0)
    idx = (scaled.abs().unsqueeze(-1) - lut).abs().argmin(dim=-1).to(torch.uint8)
    sign = (scaled < 0).to(torch.uint8) << 3
    nibs = (sign | idx).reshape(N, K // 2, 2)
    packed = (nibs[..., 0] | (nibs[..., 1] << 4)).contiguous()
    return packed, ws_fp8.contiguous(), gs_t


def _dequant_g128(q_g: torch.Tensor, s_g: torch.Tensor) -> torch.Tensor:
    M, N = q_g.shape
    num_g = (N + 127) // 128
    pad_n = num_g * 128 - N
    qf = q_g.float()
    if pad_n > 0:
        qf = F.pad(qf, (0, pad_n))
    return (qf.view(M, num_g, 128) * s_g.t().float().unsqueeze(-1)).view(M, num_g * 128)[:, :N]


def _convert_model_core_to_nvfp4(model: nn.Module, *, backward_mode: str = "w4a8") -> None:
    """Replace core block linears inside a ThetaModel with native ``FastW4A8Linear.from_nvfp4``."""
    ae = model.autoencoder
    for side in (ae.encoder, ae.decoder):
        gpt = getattr(side, "transformer", None) or getattr(side, "backbone")
        for blk in gpt.transformer:
            for parent, attr in (
                (blk.attn, "c_attn"),
                (blk.attn, "c_proj"),
                (blk.mlp, "c_fc"),
                (blk.mlp, "c_proj"),
            ):
                lin = getattr(parent, attr)
                packed, ws_fp8, gs_t = _pack_synthetic_nvfp4(lin.weight.detach(), global_scale=2.0)
                nv_lin = FastW4A8Linear.from_nvfp4(
                    packed, ws_fp8, gs_t, bias=lin.bias, backward_mode=backward_mode
                )
                setattr(parent, attr, nv_lin)


# =============================================================================
# 1. CPU Reference Parity Tests (force_reference=True / CPU tensors)
# =============================================================================


@pytest.mark.parametrize("quant", ["int8", "fp8"])
@pytest.mark.parametrize("save_rstd", [True, False])
def test_fused_c_attn_qk_rmsnorm_cpu(quant: str, save_rstd: bool):
    torch.manual_seed(401)
    B, T, H, D = 2, 16, 2, 64
    C = H * D
    x = torch.randn(B, T, C)
    w = torch.randn(3 * C, C)
    qw = torch.rand(D) + 0.5
    kw = torch.rand(D) + 0.5

    if quant == "int8":
        xq, xs = fused_row_quant_int8(x)
        wq, ws = _quant_w_int8(w)
    else:
        xq, xs = fused_row_quant_fp8(x)
        wq, ws = _quant_w_fp8(w)

    q, k, v, q_rstd, k_rstd = fused_c_attn_qk_rmsnorm(
        xq, wq, xs, ws, qw, kw, B, T, H, eps=1e-6, quant=quant, out_dtype=torch.float32,
        save_rstd=save_rstd, force_reference=True,
    )
    assert q.shape == (B, H, T, D)
    assert k.shape == (B, H, T, D)
    assert v.shape == (B, H, T, D)

    y_ref = ((xq.reshape(B * T, C).float() @ wq.t().float()) * (xs.reshape(B * T, 1) * ws.view(1, 3 * C))).view(B, T, 3, H, D)
    qf, kf, vf = [y_ref[:, :, i].transpose(1, 2).contiguous() for i in range(3)]
    qr_ref = torch.rsqrt((qf * qf).mean(-1) + 1e-6)
    kr_ref = torch.rsqrt((kf * kf).mean(-1) + 1e-6)
    assert torch.allclose(q, qf * qr_ref.unsqueeze(-1) * qw, atol=1e-5, rtol=1e-5)
    assert torch.allclose(k, kf * kr_ref.unsqueeze(-1) * kw, atol=1e-5, rtol=1e-5)
    assert torch.allclose(v, vf, atol=1e-5, rtol=1e-5)
    if save_rstd:
        assert q_rstd is not None and k_rstd is not None
        assert torch.allclose(q_rstd, qr_ref, atol=1e-5, rtol=1e-5)
        assert torch.allclose(k_rstd, kr_ref, atol=1e-5, rtol=1e-5)
    else:
        assert q_rstd is None and k_rstd is None


@pytest.mark.parametrize("quant", ["int8", "fp8"])
@pytest.mark.parametrize("v_fp8", [False, True])
@pytest.mark.parametrize("save_lse", [False, True])
@pytest.mark.parametrize("T", [128, 126])
def test_fused_c_attn_sage_prep_and_attention_v4_cpu(quant: str, v_fp8: bool, save_lse: bool, T: int):
    torch.manual_seed(402)
    B, H, D = 1, 2, 64
    C = H * D
    x = torch.randn(B, T, C) * 0.5
    w = torch.randn(3 * C, C) * 0.2
    qw = torch.rand(D) + 0.5
    kw = torch.rand(D) + 0.5

    if quant == "int8":
        xq, xs = fused_row_quant_int8(x)
        wq, ws = _quant_w_int8(w)
    else:
        xq, xs = fused_row_quant_fp8(x)
        wq, ws = _quant_w_fp8(w)

    q_i8, q_s, k_i8, k_s, v_t, v_s = fused_c_attn_sage_prep(
        xq, wq, xs, ws, qw, kw, B, T, H, eps=1e-6, quant=quant, v_fp8=v_fp8, force_reference=True
    )
    n_blks = (T + 63) // 64
    assert q_i8.dtype == torch.int8 and q_i8.shape == (B, H, T, D)
    assert q_s.shape == (B, H, n_blks) and k_s.shape == (B, H, n_blks)
    if v_fp8:
        assert v_t.dtype == torch.float8_e4m3fn and v_s is not None and v_s.shape == (B, H, n_blks)
    else:
        assert v_t.dtype == torch.float16 and v_s is None

    res = fused_sage_attention_v4(
        q_i8, q_s, k_i8, k_s, v_t, v_s, out_dtype=torch.float32, save_lse=save_lse, force_reference=True
    )
    if save_lse:
        out, lse = res
        assert lse.shape == (B, H, T)
    else:
        out, lse = res, None

    # Compare against exact FP32 QK-RMSNorm + SDPA
    q_ref, k_ref, v_ref, _, _ = fused_c_attn_qk_rmsnorm(
        xq, wq, xs, ws, qw, kw, B, T, H, eps=1e-6, quant=quant, out_dtype=torch.float32,
        save_rstd=False, force_reference=True,
    )
    out_ref = F.scaled_dot_product_attention(q_ref, k_ref, v_ref).transpose(1, 2).reshape(B, T, C)
    assert _cos(out, out_ref) > (0.996 if v_fp8 else 0.999)
    if lse is not None:
        logits_ref = torch.matmul(q_ref, k_ref.transpose(-2, -1)) * (D ** -0.5)
        lse_ref = torch.logsumexp(logits_ref, dim=-1)
        assert torch.allclose(lse, lse_ref, atol=5e-2, rtol=5e-2)


@pytest.mark.parametrize("save_fp8", [False, True])
def test_g128_fp8_mlp_fwd_bwd_adjoint_cpu(save_fp8: bool):
    torch.manual_seed(403)
    B, T, K, H_mlp = 2, 16, 128, 256
    M = B * T
    x = torch.randn(M, K)
    w_fc = torch.randn(H_mlp, K) * 0.2
    w_proj = torch.randn(K, H_mlp) * 0.2
    bias = torch.randn(K)
    res = torch.randn(B, T, K)
    gate = torch.randn(B, 1, K)

    xq, xs = fused_row_quant_fp8(x)
    wfc_q, wfc_s = _quant_w_fp8(w_fc)
    wproj_q, wproj_s = _quant_w_fp8(w_proj)

    # 1. fused_cfc_gelu_g128_fp8
    q_g, s_g, fc_fp8 = fused_cfc_gelu_g128_fp8(xq, wfc_q, xs, wfc_s, save_fp8=save_fp8, force_reference=True)
    assert q_g.dtype == torch.float8_e4m3fn and q_g.shape == (M, H_mlp)
    assert s_g.shape == (H_mlp // 128, M)
    h_ref = (xq.float() @ wfc_q.t().float()) * (xs.view(M, 1) * wfc_s.view(1, H_mlp))
    g_ref = F.gelu(h_ref)
    assert _cos(_dequant_g128(q_g, s_g), g_ref) > 0.999
    if save_fp8:
        assert fc_fp8 is not None and fc_fp8.dtype == torch.float8_e4m3fn
        assert _cos(fc_fp8.float(), h_ref) > 0.999
    else:
        assert fc_fp8 is None

    # 2. fused_g128_fp8_matmul (with bias + res + gate)
    out = fused_g128_fp8_matmul(
        q_g, wproj_q, s_g, wproj_s, out_dtype=torch.float32,
        bias=bias, res=res, gate=gate, seq_len=T, force_reference=True,
    )
    out_ref = (
        res.reshape(M, K)
        + ((_dequant_g128(q_g, s_g) @ wproj_q.t().float()) * wproj_s.view(1, K) + bias.view(1, K))
        * gate.expand(B, T, K).reshape(M, K)
    )
    assert torch.allclose(out, out_ref, atol=1e-4, rtol=1e-4)

    # 3. fused_cproj_bwd_gelu_bwd_g128_fp8 (standard & adjoint) + fused_g128_fp8_adjoint_matmul
    dy = torch.randn(M, K)
    fc_saved = h_ref.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    w_proj_t_q, w_proj_t_s = _quant_w_fp8(wproj_q.float().t() * wproj_s.view(1, K))
    dy_q, dy_s = fused_row_quant_fp8(dy)

    q_dfc_std, s_dfc_std = fused_cproj_bwd_gelu_bwd_g128_fp8(
        dy_q, w_proj_t_q, dy_s, w_proj_t_s, fc_saved,
        w_scale_next=wfc_s, adjoint=False, force_reference=True,
    )
    # Adjoint: dy multiplied by wproj_s during row-quant, multiplied by wproj_q [K, H_mlp] directly
    dy_adj_q, dy_adj_s = fused_mul_gate_quant_v3(dy, None, quant="fp8", w_scale=wproj_s)
    q_dfc_adj, s_dfc_adj = fused_cproj_bwd_gelu_bwd_g128_fp8(
        dy_adj_q, wproj_q, dy_adj_s, None, fc_saved,
        w_scale_next=wfc_s, adjoint=True, force_reference=True,
    )

    h_var = fc_saved.float().detach().requires_grad_(True)
    d_gelu_ref = (dy_q.float() * dy_s.view(M, 1)) @ (wproj_q.float() * wproj_s.view(K, 1))
    (F.gelu(h_var) * d_gelu_ref).sum().backward()
    dfc_ref = h_var.grad * wfc_s.view(1, H_mlp)

    assert _cos(_dequant_g128(q_dfc_std, s_dfc_std), dfc_ref) > 0.998
    assert _cos(_dequant_g128(q_dfc_adj, s_dfc_adj), dfc_ref) > 0.998

    # 4. fused_g128_fp8_adjoint_matmul
    dx = fused_g128_fp8_adjoint_matmul(q_dfc_adj, wfc_q, s_dfc_adj, out_dtype=torch.float32, force_reference=True)
    dx_ref = _dequant_g128(q_dfc_adj, s_dfc_adj) @ wfc_q.float()
    assert torch.allclose(dx, dx_ref, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("apply_gelu", [False, True])
@pytest.mark.parametrize("with_bias", [False, True])
def test_int8_fp8_out_and_fixed_int8_gelu_helpers_cpu(apply_gelu: bool, with_bias: bool):
    torch.manual_seed(404)
    M, K, N = 32, 128, 256
    x = torch.randn(M, K)
    w = torch.randn(N, K) * 0.2
    bias = torch.randn(N) if with_bias else None

    xq, xs = fused_row_quant_int8(x)
    wq, ws = _quant_w_int8(w)
    out_fp8 = fused_int8_matmul_fp8_out(
        xq, wq, xs, ws, apply_gelu=apply_gelu, bias=bias, force_reference=True
    )
    assert out_fp8.dtype == torch.float8_e4m3fn and out_fp8.shape == (M, N)

    ref = (xq.float() @ wq.t().float()) * (xs.view(M, 1) * ws.view(1, N))
    if bias is not None:
        ref = ref + bias.view(1, N)
    if apply_gelu:
        ref = F.gelu(ref)
    assert _cos(out_fp8.float(), ref) > 0.998

    # fused_gelu_quant_from_fp8 (int8 & fp8)
    for quant in ("int8", "fp8"):
        q, s = fused_gelu_quant_from_fp8(out_fp8, quant=quant, force_reference=True)
        g_ref = F.gelu(out_fp8.float())
        assert _cos(q.float() * s.unsqueeze(-1), g_ref) > 0.998

    # fused_fp8_to_int8_row_quant
    q_i8, s_i8 = fused_fp8_to_int8_row_quant(out_fp8, force_reference=True)
    assert q_i8.dtype == torch.int8
    assert _cos(q_i8.float() * s_i8.unsqueeze(-1), out_fp8.float()) > 0.999

    # fused_gelu_quant_save_int8_fixed & fused_gelu_bwd_quant_from_int8_fixed
    fc_in = torch.randn(2, 16, 256) * 2.0
    fc_in[0, 0, 0] = 12.0  # verify clamping to +/- 7.9375
    dy = torch.randn_like(fc_in)
    w_scale = torch.rand(256) + 0.2
    for quant in ("int8", "fp8"):
        qf, sf, xi8 = fused_gelu_quant_save_int8_fixed(fc_in, quant=quant, force_reference=True)
        assert xi8.dtype == torch.int8 and int(xi8[0, 0, 0].item()) == 127
        assert _cos(qf.float() * sf.unsqueeze(-1), F.gelu(fc_in)) > 0.998

        dq_no_ws, ds_no_ws = fused_gelu_bwd_quant_from_int8_fixed(dy, xi8, quant=quant, force_reference=True)
        dq_ws, ds_ws = fused_gelu_bwd_quant_from_int8_fixed(
            dy, xi8, quant=quant, w_scale=w_scale, force_reference=True
        )
        xv = (xi8.float() * 0.0625).detach().requires_grad_(True)
        (F.gelu(xv) * dy).sum().backward()
        assert _cos(dq_no_ws.float() * ds_no_ws.unsqueeze(-1), xv.grad) > 0.998
        assert _cos(dq_ws.float() * ds_ws.unsqueeze(-1), xv.grad * w_scale) > 0.998


@pytest.mark.parametrize("group_size", [128, 64])
def test_unpack_w4_signed_and_transposed_cpu(group_size: int):
    torch.manual_seed(405)
    N, K = 128, 256
    w = torch.randn(N, K)
    packed, scales = pack_int4_signed_for_w4a8(w, group_size=group_size)
    w_ref = unpack_int4_signed_for_w4a8(packed, scales, group_size=group_size, out_dtype=torch.float32)

    # Without cached row_scale
    w_i8, w_sc = unpack_w4_signed_to_int8(packed, scales, group_size=group_size, force_reference=True)
    w_i8 = w_i8.clone()
    w_sc = w_sc.clone()
    assert w_i8.shape == (N, K) and w_i8.dtype == torch.int8
    assert _cos(w_i8.float() * w_sc.unsqueeze(1), w_ref) > 0.999

    # With cached row_scale & coalesced [num_g, N] scales
    cached_rs = (scales.abs().amax(dim=1) * (8.0 / 127.0)).clamp(min=1e-8)
    w_i8_c, w_sc_c = unpack_w4_signed_to_int8(
        packed, scales.t().contiguous(), group_size=group_size, row_scale=cached_rs, force_reference=True
    )
    assert torch.equal(w_i8_c, w_i8)
    assert torch.allclose(w_sc_c, w_sc, atol=1e-6, rtol=1e-6)

    # Transposed without & with cached col_scale
    wt_i8, wt_sc = unpack_w4_signed_to_int8_transposed(packed, scales, group_size=group_size, force_reference=True)
    wt_i8 = wt_i8.clone()
    wt_sc = wt_sc.clone()
    assert wt_i8.shape == (K, N) and wt_i8.dtype == torch.int8
    assert _cos(wt_i8.float() * wt_sc.unsqueeze(1), w_ref.t()) > 0.999

    col_sc = compute_w4_signed_col_scale(packed, scales, group_size=group_size, force_reference=True)
    assert torch.allclose(col_sc, wt_sc, atol=1e-6, rtol=1e-6)
    wt_i8_c, wt_sc_c = unpack_w4_signed_to_int8_transposed(
        packed, scales, group_size=group_size, col_scale=col_sc, force_reference=True
    )
    assert torch.equal(wt_i8_c, wt_i8)
    assert torch.allclose(wt_sc_c, wt_sc, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("global_scale", [None, 2.5])
def test_unpack_nvfp4_and_transposed_cpu(global_scale: Optional[float]):
    torch.manual_seed(406)
    N, K = 128, 256
    w = torch.randn(N, K)
    packed, ws_fp8, gs_t = _pack_synthetic_nvfp4(w, global_scale=global_scale)
    w_ref = v4._ref_dequant_nvfp4(packed, ws_fp8, gs_t)
    assert _cos(w_ref, w) > 0.993

    # Forward without & with cached row_scale
    w_i8, w_sc = unpack_nvfp4_to_int8(packed, ws_fp8, gs_t, force_reference=True)
    w_i8, w_sc = w_i8.clone(), w_sc.clone()
    assert _cos(w_i8.float() * w_sc.unsqueeze(1), w_ref) > 0.999

    ws_max = ws_fp8.float().abs().amax(dim=1)
    if gs_t is not None:
        ws_max = ws_max / gs_t.float()
    row_sc = (ws_max * (6.0 / 127.0)).clamp(min=1e-8)
    w_i8_c, w_sc_c = unpack_nvfp4_to_int8(packed, ws_fp8, gs_t, row_scale=row_sc, force_reference=True)
    assert torch.equal(w_i8_c, w_i8)
    assert torch.allclose(w_sc_c, w_sc, atol=1e-6, rtol=1e-6)

    # Transposed without & with cached col_scale
    wt_i8, wt_sc = unpack_nvfp4_to_int8_transposed(packed, ws_fp8, gs_t, force_reference=True)
    wt_i8, wt_sc = wt_i8.clone(), wt_sc.clone()
    assert wt_i8.shape == (K, N)
    assert _cos(wt_i8.float() * wt_sc.unsqueeze(1), w_ref.t()) > 0.999

    col_sc = compute_nvfp4_col_scale(packed, ws_fp8, gs_t, force_reference=True)
    assert torch.allclose(col_sc, wt_sc, atol=1e-6, rtol=1e-6)
    wt_i8_c, wt_sc_c = unpack_nvfp4_to_int8_transposed(
        packed, ws_fp8, gs_t, col_scale=col_sc, force_reference=True
    )
    assert torch.equal(wt_i8_c, wt_i8)
    assert torch.allclose(wt_sc_c, wt_sc, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("use_bhtd", [False, True])
def test_all_five_splitk_l2_matmuls_cpu(use_bhtd: bool):
    torch.manual_seed(407)
    B, H, T, D = 2, 2, 16, 64
    M, K, N = B * T, 256, H * D
    bhtd = (B, H, T, D) if use_bhtd else None

    x = torch.randn(M, K)
    w = torch.randn(N, K) * 0.2
    w_adj = torch.randn(K, N) * 0.2
    bias = torch.randn(N)
    res = torch.randn(B, T, N)
    gate = torch.randn(B, 1, N)

    def _epilogue(y: torch.Tensor) -> torch.Tensor:
        y = y + bias.view(1, N)
        y = res.reshape(M, N) + y * gate.expand(B, T, N).reshape(M, N)
        if use_bhtd:
            return y.view(B, T, H, D).transpose(1, 2).contiguous()
        return y

    # 1. INT8
    xq_i8, xs_i8 = fused_row_quant_int8(x)
    wq_i8, ws_i8 = _quant_w_int8(w)
    y_i8 = fused_int8_splitk_l2_matmul(
        xq_i8, wq_i8, xs_i8, ws_i8, out_dtype=torch.float32,
        bias=bias, res=res, gate=gate, seq_len=T, out_bhtd=bhtd, force_reference=True,
    )
    ref_i8 = _epilogue((xq_i8.float() @ wq_i8.t().float()) * (xs_i8.view(M, 1) * ws_i8.view(1, N)))
    assert torch.allclose(y_i8, ref_i8, atol=1e-4, rtol=1e-4)

    # 2. FP8
    xq_f8, xs_f8 = fused_row_quant_fp8(x)
    wq_f8, ws_f8 = _quant_w_fp8(w)
    y_f8 = fused_fp8_splitk_l2_matmul(
        xq_f8, wq_f8, xs_f8, ws_f8, out_dtype=torch.float32,
        bias=bias, res=res, gate=gate, seq_len=T, out_bhtd=bhtd, force_reference=True,
    )
    ref_f8 = _epilogue((xq_f8.float() @ wq_f8.t().float()) * (xs_f8.view(M, 1) * ws_f8.view(1, N)))
    assert torch.allclose(y_f8, ref_f8, atol=1e-4, rtol=1e-4)

    # 3. Adjoint INT8
    wadj_i8, wadj_si8 = _quant_w_int8(w_adj)
    xa_i8, xas_i8 = fused_mul_gate_quant_v3(x, None, quant="int8", w_scale=wadj_si8)
    y_ai8 = fused_adjoint_int8_splitk_l2_matmul(
        xa_i8, wadj_i8, xas_i8, out_dtype=torch.float32,
        bias=bias, res=res, gate=gate, seq_len=T, out_bhtd=bhtd, force_reference=True,
    )
    ref_ai8 = _epilogue((xa_i8.float() @ wadj_i8.float()) * xas_i8.view(M, 1))
    assert torch.allclose(y_ai8, ref_ai8, atol=1e-4, rtol=1e-4)

    # 4. Adjoint FP8
    wadj_f8, wadj_sf8 = _quant_w_fp8(w_adj)
    xa_f8, xas_f8 = fused_mul_gate_quant_v3(x, None, quant="fp8", w_scale=wadj_sf8)
    y_af8 = fused_adjoint_fp8_splitk_l2_matmul(
        xa_f8, wadj_f8, xas_f8, out_dtype=torch.float32,
        bias=bias, res=res, gate=gate, seq_len=T, out_bhtd=bhtd, force_reference=True,
    )
    ref_af8 = _epilogue((xa_f8.float() @ wadj_f8.float()) * xas_f8.view(M, 1))
    assert torch.allclose(y_af8, ref_af8, atol=1e-4, rtol=1e-4)

    # 5. W4A8 coalesced (g128 & g64)
    for gs in (128, 64):
        wp, wsc = pack_int4_signed_for_w4a8(w, group_size=gs)
        w_dq = unpack_int4_signed_for_w4a8(wp, wsc, group_size=gs, out_dtype=torch.float32)
        y_w4 = fused_w4a8_coalesced_splitk_l2_matmul(
            xq_i8, wp, xs_i8, wsc.t().contiguous(), group_size=gs, out_dtype=torch.float32,
            bias=bias, res=res, gate=gate, seq_len=T, out_bhtd=bhtd, force_reference=True,
        )
        ref_w4 = _epilogue((xq_i8.float() * xs_i8.view(M, 1)) @ w_dq.t())
        assert torch.allclose(y_w4, ref_w4, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("quant", ["int8", "fp8"])
@pytest.mark.parametrize("with_next_gate", [False, True])
@pytest.mark.parametrize("with_next_ws", [False, True])
def test_fused_adaln_ln_bwd_add_mul_gate_quant_cpu(quant: str, with_next_gate: bool, with_next_ws: bool):
    torch.manual_seed(408)
    B, T, C = 2, 16, 128
    x = torch.randn(B, T, C, requires_grad=True)
    w = torch.randn(C)
    b = torch.randn(C)
    shift = torch.randn(B, 1, C)
    scale = torch.randn(B, 1, C)
    dy = torch.randn(B, T, C)
    dx_res = torch.randn(B, T, C)
    next_gate = torch.randn(B, 1, C) if with_next_gate else None
    next_ws = (torch.rand(C) + 0.1) if with_next_ws else None

    y_ref = F.layer_norm(x, (C,), w, b, eps=1e-5) * (1.0 + scale) + shift
    (y_ref * dy).sum().backward()
    dx_ref = x.grad + dx_res

    mean = x.detach().mean(dim=-1)
    rstd = torch.rsqrt(((x.detach() - mean.unsqueeze(-1)) ** 2).mean(dim=-1) + 1e-5)
    dx_out, q_next, s_next = fused_adaln_ln_bwd_add_mul_gate_quant(
        dy, x.detach(), mean, rstd, weight=w, scale=scale, dx_res=dx_res,
        next_gate=next_gate, next_w_scale=next_ws, quant=quant, force_reference=True,
    )
    assert torch.allclose(dx_out, dx_ref, atol=1e-5, rtol=1e-5)

    y_q_ref = dx_ref
    if next_gate is not None:
        y_q_ref = y_q_ref * next_gate
    if next_ws is not None:
        y_q_ref = y_q_ref * next_ws
    assert _cos(q_next.float() * s_next.unsqueeze(-1), y_q_ref) > 0.999


@pytest.mark.parametrize("save_stats", [False, True])
def test_fused_ln_adaln_out_and_bwd_cpu(save_stats: bool):
    torch.manual_seed(409)
    B, T, C = 2, 16, 128
    x = torch.randn(B, T, C, requires_grad=True)
    w = torch.randn(C)
    b = torch.randn(C)
    shift = torch.randn(B, 1, C)
    scale = torch.randn(B, 1, C)
    dy = torch.randn(B, T, C)

    y_ref = F.layer_norm(x, (C,), w, b, eps=1e-5) * (1.0 + scale) + shift
    (y_ref * dy).sum().backward()

    res = fused_ln_adaln_out(
        x.detach(), weight=w, bias=b, shift=shift, scale=scale, eps=1e-5,
        save_stats=save_stats, force_reference=True,
    )
    if save_stats:
        out, mean, rstd = res
        assert torch.allclose(out, y_ref.detach(), atol=1e-5, rtol=1e-5)
        dx = fused_ln_adaln_out_bwd(
            dy, x.detach(), mean, rstd, weight=w, scale=scale, force_reference=True
        )
        assert torch.allclose(dx, x.grad, atol=1e-5, rtol=1e-5)
    else:
        assert torch.allclose(res, y_ref.detach(), atol=1e-5, rtol=1e-5)


def test_fused_adam_step_bf16_cast_multistep_cpu():
    torch.manual_seed(410)
    z0 = torch.randn(2, 32, 128, dtype=torch.float32)
    z_ref = nn.Parameter(z0.clone())
    opt = torch.optim.Adam([z_ref], lr=0.05, betas=(0.9, 0.999), eps=1e-8)

    z_f32 = z0.clone()
    m_f32 = torch.zeros_like(z0)
    v_f32 = torch.zeros_like(z0)
    z_bf16 = torch.empty_like(z0, dtype=torch.bfloat16)
    step_buf = torch.zeros((1,), dtype=torch.int32)

    for step in range(1, 6):
        g_bf16 = torch.randn_like(z0, dtype=torch.bfloat16)
        z_ref.grad = g_bf16.float()
        opt.step()

        fused_adam_step_bf16_cast(
            z_f32, m_f32, v_f32, g_bf16, z_bf16, step_buf,
            lr=0.05, beta1=0.9, beta2=0.999, eps=1e-8, force_reference=True,
        )
        assert int(step_buf.item()) == step
        assert torch.allclose(z_f32, z_ref.detach(), atol=1e-5, rtol=1e-4)
        assert torch.equal(z_bf16, z_f32.to(torch.bfloat16))


@pytest.mark.skipif(not _TRITON_AVAILABLE, reason="Triton required for triton.Config")
def test_prune_configs_for_sm_mocked(monkeypatch: pytest.MonkeyPatch):
    import triton

    c_128x128x128_s3 = triton.Config({"BM": 128, "BN": 128, "BK": 128, "GROUP_M": 8}, num_warps=8, num_stages=3)
    c_128x128x64_s3 = triton.Config({"BM": 128, "BN": 128, "BK": 64, "GROUP_M": 8}, num_warps=4, num_stages=3)
    c_64x64x64_s2 = triton.Config({"BM": 64, "BN": 64, "BK": 64, "GROUP_M": 4}, num_warps=4, num_stages=2)
    c_huge_s4 = triton.Config({"BM": 256, "BN": 256, "BK": 128, "GROUP_M": 8}, num_warps=8, num_stages=4)
    c_sk8 = triton.Config({"BM": 64, "BN": 64, "BK": 64, "SPLIT_K": 8}, num_warps=4, num_stages=3)
    configs = [c_128x128x128_s3, c_128x128x64_s3, c_64x64x64_s2, c_huge_s4, c_sk8]

    a_dummy = torch.empty((128, 256), dtype=torch.int8)
    b_dummy = torch.empty((128, 256), dtype=torch.int8)
    named_args = {"A_ptr": a_dummy, "B_ptr": b_dummy, "K": 256}

    # 1. SM 7.5 (Turing, 64 KB SMEM): only num_stages <= 2 survives!
    monkeypatch.setattr(v4, "_get_cc", lambda dev=None: (7, 5))
    monkeypatch.setattr(v4, "_max_smem", lambda dev=None: 65536)
    res_75 = prune_configs_for_sm(configs, named_args, IS_FP8=False, USE_F16_ACC=False, EVEN_K=True)
    assert res_75 == [c_64x64x64_s2]

    # 2. SM 8.6 (Ampere, 101 KB SMEM): num_stages >= 3 within 101 KB survive; c_huge_s4 & c_sk8 (num_kt=4 < 8) pruned
    monkeypatch.setattr(v4, "_get_cc", lambda dev=None: (8, 6))
    monkeypatch.setattr(v4, "_max_smem", lambda dev=None: 101376)
    res_86 = prune_configs_for_sm(configs, named_args, IS_FP8=False, USE_F16_ACC=False, EVEN_K=True)
    assert c_128x128x128_s3 in res_86
    assert c_128x128x64_s3 in res_86
    assert c_huge_s4 not in res_86
    assert c_sk8 not in res_86  # K=256, BK=64 -> num_kt=4 < SPLIT_K=8

    # 3. SM 8.9 (Ada, 101 KB SMEM): 128x128x128 s=3 passes for INT8 / FP32-acc,
    #    AND BK > 64 is filtered out when FP8 USE_F16_ACC=True!
    monkeypatch.setattr(v4, "_get_cc", lambda dev=None: (8, 9))
    monkeypatch.setattr(v4, "_max_smem", lambda dev=None: 101376)
    res_89_int8 = prune_configs_for_sm(configs, named_args, IS_FP8=False, USE_F16_ACC=False, EVEN_K=True)
    assert c_128x128x128_s3 in res_89_int8
    assert c_huge_s4 not in res_89_int8

    res_89_fp8_f16 = prune_configs_for_sm(configs, named_args, IS_FP8=True, USE_F16_ACC=True, EVEN_K=True)
    assert c_128x128x64_s3 in res_89_fp8_f16
    assert all(int(c.kwargs.get("BK", 64)) <= 64 for c in res_89_fp8_f16)
    assert c_128x128x128_s3 not in res_89_fp8_f16


# =============================================================================
# 2. Offline Triton PTX Compilation Tests (SM 8.9, SM 8.6, SM 7.5)
# =============================================================================


@pytest.mark.skipif(not _TRITON_AVAILABLE, reason="Triton not installed")
@pytest.mark.parametrize("arch", [89, 86, 75])
def test_v4_triton_kernels_compile_offline_ptx(arch: int):
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    target = GPUTarget("cuda", arch, 32)
    i8p, u8p, i32p, f32p, f16p, f8p = "*i8", "*u8", "*i32", "*fp32", "*fp16", "*fp8e4nv"
    # Turing SM 7.5 uses FP16 compute dtype; Ampere+ SM 8.6/8.9 uses BF16
    actp = "*bf16" if arch >= 80 else "*fp16"

    # Universal non-INT8-dot kernels (compile on SM 7.5 Turing, SM 8.6 Ampere, SM 8.9 Ada)
    cases = [
        # 6. Universal fixed-scale INT8 GELU save & backward
        (
            v4._fused_gelu_quant_save_int8_fixed_kernel,
            {
                "x_ptr": actp, "q_ptr": i8p, "s_ptr": f32p, "x_i8_ptr": i8p,
                "stride_x": "i32", "stride_q": "i32", "stride_xi8": "i32", "C": "i32",
            },
            {"IS_FP8": False, "BLOCK_C": 1024},
        ),
        (
            v4._fused_gelu_bwd_quant_from_int8_fixed_kernel,
            {
                "dy_ptr": actp, "x_i8_ptr": i8p, "w_scale_ptr": f32p, "q_ptr": i8p, "s_ptr": f32p,
                "stride_dy": "i32", "stride_xi8": "i32", "stride_q": "i32", "C": "i32",
            },
            {"IS_FP8": False, "HAS_W_SCALE": True, "BLOCK_C": 1024},
        ),
        # 7. W4 signed 1-pass, 2-pass, col_amax & transposed unpackers
        (
            v4._unpack_w4_signed_to_int8_1pass_kernel,
            {
                "qw_ptr": i8p, "ws_ptr": f32p, "row_sc_ptr": f32p, "out_i8_ptr": i8p,
                "N": "i32", "sqw_n": "i32", "sws_n": "i32", "sws_g": "i32", "sout_n": "i32",
            },
            {"GROUP_SIZE": 128, "BLOCK_N": 16},
        ),
        (
            v4._unpack_w4_signed_to_int8_kernel,
            {
                "qw_ptr": i8p, "ws_ptr": f32p, "out_i8_ptr": i8p, "out_sc_ptr": f32p,
                "N": "i32", "K": "i32", "sqw_n": "i32", "sws_n": "i32", "sws_g": "i32", "sout_n": "i32",
            },
            {"GROUP_SIZE": 128, "BLOCK_N": 8},
        ),
        (
            v4._w4_signed_col_amax_kernel,
            {
                "qw_ptr": i8p, "ws_ptr": f32p, "amax_i32_ptr": i32p,
                "N": "i32", "sqw_n": "i32", "sqw_k": "i32", "sws_n": "i32", "sws_g": "i32",
            },
            {"GROUP_SIZE": 128, "BLOCK_N": 64},
        ),
        (
            v4._unpack_w4_signed_to_int8_transposed_kernel,
            {
                "qw_ptr": i8p, "ws_ptr": f32p, "amax_i32_ptr": i32p, "col_sc_ptr": f32p,
                "out_t_i8_ptr": i8p, "out_t_sc_ptr": f32p,
                "N": "i32", "sqw_n": "i32", "sws_n": "i32", "sws_g": "i32", "sout_k": "i32",
            },
            {"GROUP_SIZE": 64, "HAS_COL_SCALE": True, "WRITE_SC": False, "BLOCK_N": 64},
        ),
        # 8. Split-K reduce epilogue
        (
            v4._splitk_reduce_ep_kernel,
            {
                "Partials_ptr": f32p, "SA_ptr": f32p, "SB_ptr": f32p,
                "Bias_ptr": actp, "Res_ptr": actp, "Gate_ptr": actp, "C_ptr": actp,
                "M": "i32", "N": "i32", "T": "i32", "H_out": "i32",
                "sp_s": "i32", "sp_m": "i32", "sp_n": "i32",
                "sr_m": "i32", "sr_n": "i32", "sg_b": "i32", "sg_t": "i32",
                "sc_m": "i32", "sc_n": "i32", "sc_b": "i32", "sc_h": "i32", "sc_t": "i32",
            },
            {"D_out": 128, "SPLIT_K": 4, "HAS_SB": True, "HAS_BIAS": True, "HAS_RES": True, "HAS_GATE": True, "OUT_BHTD": False, "BM": 16, "BN": 128},
        ),
        # 9. Fused adaln_ln_bwd_add + mul_gate_quant
        (
            v4._fused_adaln_ln_bwd_add_mul_gate_quant_kernel,
            {
                "dy_ptr": actp, "x_ptr": actp, "mean_ptr": f32p, "rstd_ptr": f32p,
                "w_ptr": actp, "scale_ptr": actp, "dx_res_ptr": actp,
                "next_gate_ptr": actp, "next_ws_ptr": f32p,
                "dx_out_ptr": actp, "q_next_ptr": i8p, "s_next_ptr": f32p,
                "stride_dy": "i32", "stride_x": "i32", "stride_res": "i32", "stride_dx": "i32", "stride_q": "i32",
                "stride_sc_b": "i32", "stride_sc_t": "i32", "stride_ng_b": "i32", "stride_ng_t": "i32",
                "T": "i32", "C": "i32",
            },
            {"HAS_WEIGHT": True, "HAS_ADALN": True, "HAS_DX_RES": True, "HAS_NEXT_GATE": True, "HAS_NEXT_W_SCALE": True, "IS_FP8": False, "BLOCK_SIZE": 256},
        ),
        # 10. Fused final LN + AdaLN fwd & bwd
        (
            v4._fused_ln_adaln_out_kernel,
            {
                "x_ptr": actp, "w_ptr": actp, "b_ptr": actp, "shift_ptr": actp, "scale_ptr": actp,
                "out_ptr": actp, "mean_ptr": f32p, "rstd_ptr": f32p,
                "stride_x": "i32", "stride_out": "i32",
                "stride_sh_b": "i32", "stride_sh_t": "i32", "stride_sc_b": "i32", "stride_sc_t": "i32",
                "T": "i32", "C": "i32", "eps": "fp32",
            },
            {"HAS_WEIGHT": True, "HAS_BIAS": True, "HAS_SHIFT": True, "HAS_SCALE": True, "SAVE_STATS": True, "BLOCK_SIZE": 256},
        ),
        (
            v4._fused_ln_adaln_out_bwd_kernel,
            {
                "dy_ptr": actp, "x_ptr": actp, "mean_ptr": f32p, "rstd_ptr": f32p,
                "w_ptr": actp, "scale_ptr": actp, "dx_ptr": actp,
                "stride_dy": "i32", "stride_x": "i32", "stride_dx": "i32",
                "stride_sc_b": "i32", "stride_sc_t": "i32", "T": "i32", "C": "i32",
            },
            {"HAS_WEIGHT": True, "HAS_SCALE": True, "BLOCK_SIZE": 256},
        ),
        # 11. Fused Adam step + BF16/FP16 cast
        (v4._inc_step_i32_kernel, {"step_ptr": i32p}, {}),
        (
            v4._fused_adam_step_bf16_cast_kernel,
            {
                "z_f32_ptr": f32p, "m_f32_ptr": f32p, "v_f32_ptr": f32p,
                "grad_ptr": actp, "z_out_ptr": actp, "step_ptr": i32p,
                "N": "i32", "lr": "fp32", "beta1": "fp32", "beta2": "fp32", "eps": "fp32",
            },
            {"HAS_Z_OUT": True, "BLOCK_SIZE": 1024},
        ),
    ]

    # SM 8.0+ Ampere/Ada INT8 Tensor-Core MMA kernels (Triton lowers tl.dot(i8, i8)->i32 on SM 8.0+)
    if arch >= 80:
        cases.extend(
            [
                (
                    v4._fused_c_attn_qk_rmsnorm_kernel.fn,
                    {
                        "A_ptr": i8p, "B_ptr": i8p, "SA_ptr": f32p, "SB_ptr": f32p,
                        "QW_ptr": actp, "KW_ptr": actp, "Q_ptr": actp, "K_ptr": actp, "V_ptr": actp,
                        "Q_rstd_ptr": f32p, "K_rstd_ptr": f32p,
                        "M": "i32", "K": "i32", "M_BUCKET": "i32", "T": "i32", "H": "i32", "eps": "fp32",
                        "sa_m": "i32", "sb_n": "i32", "sq_b": "i32", "sq_h": "i32", "sq_t": "i32",
                    },
                    {"D": 128, "IS_FP8": False, "USE_F16_ACC": False, "SAVE_RSTD": True, "EVEN_K": True, "BM": 64, "BK": 64, "GROUP_M": 4},
                ),
                (
                    v4._fused_c_attn_sage_prep_kernel.fn,
                    {
                        "A_ptr": i8p, "B_ptr": i8p, "SA_ptr": f32p, "SB_ptr": f32p,
                        "QW_ptr": actp, "KW_ptr": actp,
                        "Q_i8_ptr": i8p, "Q_s_ptr": f32p, "K_i8_ptr": i8p, "K_s_ptr": f32p,
                        "V_out_ptr": f16p, "V_s_ptr": f32p,
                        "B": "i32", "T": "i32", "H": "i32", "K": "i32", "M_BUCKET": "i32",
                        "eps": "fp32", "sm_scale_log2": "fp32",
                        "sa_m": "i32", "sb_n": "i32", "sq_b": "i32", "sq_h": "i32", "sq_t": "i32",
                    },
                    {"D": 128, "BM": 64, "IS_FP8": False, "V_FP8": False, "USE_F16_ACC": False, "EVEN_K": True, "BK": 64, "GROUP_M": 4},
                ),
                (
                    v4._sage_attn_v4_fwd_kernel.fn,
                    {
                        "Q_ptr": i8p, "K_ptr": i8p, "V_ptr": f16p,
                        "Qs_ptr": f32p, "Ks_ptr": f32p, "Vs_ptr": f32p, "Out_ptr": actp, "Lse_ptr": f32p,
                        "sq_b": "i32", "sq_h": "i32", "sq_t": "i32",
                        "sv_b": "i32", "sv_h": "i32", "sv_t": "i32",
                        "so_b": "i32", "so_t": "i32", "so_h": "i32",
                        "T": "i32", "T_BUCKET": "i32", "H": "i32",
                    },
                    {"D": 128, "BN": 64, "V_FP8": False, "EVEN_T": True, "EVEN_M": True, "SAVE_LSE": True, "BM": 64},
                ),
                (
                    v4._splitk_l2_gemm_kernel.fn,
                    {
                        "A_ptr": i8p, "B_ptr": i8p, "SA_ptr": f32p, "SB_ptr": f32p,
                        "Bias_ptr": actp, "Res_ptr": actp, "Gate_ptr": actp, "Partials_ptr": f32p, "C_ptr": actp,
                        "M": "i32", "N": "i32", "K": "i32", "M_BUCKET": "i32", "T": "i32",
                        "sa_m": "i32", "sb_n": "i32", "sb_k": "i32",
                        "sr_m": "i32", "sr_n": "i32", "sg_b": "i32", "sg_t": "i32",
                        "sp_s": "i32", "sp_m": "i32", "sp_n": "i32",
                        "sc_m": "i32", "sc_n": "i32", "sc_b": "i32", "sc_h": "i32", "sc_t": "i32",
                    },
                    {"D_out": 1, "IS_FP8": False, "ADJOINT": True, "USE_F16_ACC": False, "HAS_BIAS": False, "HAS_RES": False, "HAS_GATE": False, "OUT_BHTD": False, "EVEN_K": True, "EVEN_N": True, "BM": 64, "BN": 64, "BK": 64, "SPLIT_K": 4},
                ),
                (
                    v4._w4a8_coalesced_splitk_l2_kernel.fn,
                    {
                        "A_ptr": i8p, "B_packed_ptr": i8p, "SA_ptr": f32p, "SB_ptr": f32p,
                        "Bias_ptr": actp, "Res_ptr": actp, "Gate_ptr": actp, "Partials_ptr": f32p, "C_ptr": actp,
                        "M": "i32", "N": "i32", "K": "i32", "M_BUCKET": "i32", "T": "i32",
                        "sa_m": "i32", "sb_n": "i32", "sbs_g": "i32", "sbs_n": "i32",
                        "sr_m": "i32", "sr_n": "i32", "sg_b": "i32", "sg_t": "i32",
                        "sp_s": "i32", "sp_m": "i32", "sp_n": "i32",
                        "sc_m": "i32", "sc_n": "i32", "sc_b": "i32", "sc_h": "i32", "sc_t": "i32",
                    },
                    {"D_out": 1, "GROUP_SIZE": 128, "HAS_BIAS": True, "HAS_RES": True, "HAS_GATE": True, "OUT_BHTD": False, "BM": 64, "BN": 64, "SPLIT_K": 4},
                ),
            ]
        )

    # SM 8.9+ Ada FP8 & NVFP4 kernels
    if arch >= 89:
        cases.extend(
            [
                (
                    v4._fused_c_attn_qk_rmsnorm_kernel.fn,
                    {
                        "A_ptr": f8p, "B_ptr": f8p, "SA_ptr": f32p, "SB_ptr": f32p,
                        "QW_ptr": actp, "KW_ptr": actp, "Q_ptr": actp, "K_ptr": actp, "V_ptr": actp,
                        "Q_rstd_ptr": f32p, "K_rstd_ptr": f32p,
                        "M": "i32", "K": "i32", "M_BUCKET": "i32", "T": "i32", "H": "i32", "eps": "fp32",
                        "sa_m": "i32", "sb_n": "i32", "sq_b": "i32", "sq_h": "i32", "sq_t": "i32",
                    },
                    {"D": 128, "IS_FP8": True, "USE_F16_ACC": True, "SAVE_RSTD": True, "EVEN_K": True, "BM": 64, "BK": 64, "GROUP_M": 8},
                ),
                (
                    v4._fused_c_attn_sage_prep_kernel.fn,
                    {
                        "A_ptr": f8p, "B_ptr": f8p, "SA_ptr": f32p, "SB_ptr": f32p,
                        "QW_ptr": actp, "KW_ptr": actp,
                        "Q_i8_ptr": i8p, "Q_s_ptr": f32p, "K_i8_ptr": i8p, "K_s_ptr": f32p,
                        "V_out_ptr": f8p, "V_s_ptr": f32p,
                        "B": "i32", "T": "i32", "H": "i32", "K": "i32", "M_BUCKET": "i32",
                        "eps": "fp32", "sm_scale_log2": "fp32",
                        "sa_m": "i32", "sb_n": "i32", "sq_b": "i32", "sq_h": "i32", "sq_t": "i32",
                    },
                    {"D": 128, "BM": 128, "IS_FP8": True, "V_FP8": True, "USE_F16_ACC": True, "EVEN_K": True, "BK": 64, "GROUP_M": 8},
                ),
                (
                    v4._sage_attn_v4_fwd_kernel.fn,
                    {
                        "Q_ptr": i8p, "K_ptr": i8p, "V_ptr": f8p,
                        "Qs_ptr": f32p, "Ks_ptr": f32p, "Vs_ptr": f32p, "Out_ptr": actp, "Lse_ptr": f32p,
                        "sq_b": "i32", "sq_h": "i32", "sq_t": "i32",
                        "sv_b": "i32", "sv_h": "i32", "sv_t": "i32",
                        "so_b": "i32", "so_t": "i32", "so_h": "i32",
                        "T": "i32", "T_BUCKET": "i32", "H": "i32",
                    },
                    {"D": 128, "BN": 64, "V_FP8": True, "EVEN_T": False, "EVEN_M": False, "SAVE_LSE": True, "BM": 64},
                ),
                (
                    v4._fused_cfc_gelu_g128_fp8_kernel.fn,
                    {
                        "A_ptr": f8p, "B_ptr": f8p, "SA_ptr": f32p, "SB_ptr": f32p,
                        "Q_out_ptr": f8p, "S_out_ptr": f32p, "Fc_fp8_ptr": f8p,
                        "M": "i32", "N": "i32", "K": "i32", "M_BUCKET": "i32",
                        "sa_m": "i32", "sb_n": "i32", "sq_m": "i32", "sq_n": "i32", "sfc_m": "i32", "sfc_n": "i32",
                    },
                    {"SAVE_FP8": True, "USE_F16_ACC": True, "EVEN_K": True, "BM": 64, "BK": 64, "GROUP_M": 8},
                ),
                (
                    v4._fused_g128_fp8_matmul_kernel.fn,
                    {
                        "A_ptr": f8p, "B_ptr": f8p, "SA_g128_ptr": f32p, "SB_ptr": f32p,
                        "Bias_ptr": actp, "Res_ptr": actp, "Gate_ptr": actp, "C_ptr": actp,
                        "M": "i32", "N": "i32", "K": "i32", "M_BUCKET": "i32", "T": "i32",
                        "sa_m": "i32", "sb_n": "i32", "sb_k": "i32", "ssa_g": "i32",
                        "sr_m": "i32", "sr_n": "i32", "sg_b": "i32", "sg_t": "i32", "sc_m": "i32", "sc_n": "i32",
                    },
                    {"ADJOINT": False, "HAS_BIAS": True, "HAS_RES": True, "HAS_GATE": True, "USE_F16_ACC": True, "EVEN_K": True, "EVEN_N": True, "BM": 64, "BN": 64, "BK": 64, "GROUP_M": 8},
                ),
                (
                    v4._fused_cproj_bwd_gelu_bwd_g128_fp8_kernel.fn,
                    {
                        "A_ptr": f8p, "B_ptr": f8p, "SA_ptr": f32p, "SB_ptr": f32p,
                        "Fc_ptr": f8p, "WS_next_ptr": f32p, "Q_out_ptr": f8p, "S_out_ptr": f32p,
                        "M": "i32", "N": "i32", "K": "i32", "M_BUCKET": "i32",
                        "sa_m": "i32", "sb_n": "i32", "sb_k": "i32",
                        "sfc_m": "i32", "sfc_n": "i32", "sq_m": "i32", "sq_n": "i32",
                    },
                    {"ADJOINT": True, "HAS_W_SCALE_NEXT": True, "USE_F16_ACC": True, "EVEN_K": True, "EVEN_N": True, "BM": 64, "BK": 64, "GROUP_M": 8},
                ),
                (
                    v4._fused_int8_matmul_fp8_out_kernel.fn,
                    {
                        "A_ptr": i8p, "B_ptr": i8p, "SA_ptr": f32p, "SB_ptr": f32p, "Bias_ptr": actp, "C_fp8_ptr": f8p,
                        "M": "i32", "N": "i32", "K": "i32", "M_BUCKET": "i32",
                        "sa_m": "i32", "sb_n": "i32", "sc_m": "i32", "sc_n": "i32",
                    },
                    {"APPLY_GELU": True, "HAS_BIAS": True, "EVEN_K": True, "BM": 64, "BN": 64, "BK": 64, "GROUP_M": 8},
                ),
                (
                    v4._fused_gelu_quant_from_fp8_kernel,
                    {"x_ptr": f8p, "q_ptr": i8p, "s_ptr": f32p, "stride_x": "i32", "stride_q": "i32", "C": "i32"},
                    {"APPLY_GELU": True, "IS_FP8": False, "BLOCK_C": 1024},
                ),
                (
                    v4._unpack_nvfp4_to_int8_1pass_kernel,
                    {
                        "wp_ptr": u8p, "ws_ptr": f8p, "gs_ptr": f32p, "row_sc_ptr": f32p, "out_i8_ptr": i8p,
                        "N": "i32", "K": "i32", "swp_n": "i32", "sws_n": "i32", "sout_n": "i32",
                    },
                    {"HAS_GLOBAL_SCALE": True, "WS_IS_U8": False, "BLOCK_N": 16},
                ),
                (
                    v4._unpack_nvfp4_to_int8_transposed_kernel,
                    {
                        "wp_ptr": u8p, "ws_ptr": f8p, "gs_ptr": f32p, "amax_i32_ptr": i32p,
                        "col_sc_ptr": f32p, "out_t_i8_ptr": i8p, "out_t_sc_ptr": f32p,
                        "N": "i32", "K": "i32", "swp_n": "i32", "sws_n": "i32", "sout_k": "i32",
                    },
                    {"HAS_GLOBAL_SCALE": True, "HAS_COL_SCALE": True, "WRITE_SC": False, "WS_IS_U8": False, "BLOCK_N": 64},
                ),
                (
                    v4._splitk_l2_gemm_kernel.fn,
                    {
                        "A_ptr": f8p, "B_ptr": f8p, "SA_ptr": f32p, "SB_ptr": f32p,
                        "Bias_ptr": actp, "Res_ptr": actp, "Gate_ptr": actp, "Partials_ptr": f32p, "C_ptr": actp,
                        "M": "i32", "N": "i32", "K": "i32", "M_BUCKET": "i32", "T": "i32",
                        "sa_m": "i32", "sb_n": "i32", "sb_k": "i32",
                        "sr_m": "i32", "sr_n": "i32", "sg_b": "i32", "sg_t": "i32",
                        "sp_s": "i32", "sp_m": "i32", "sp_n": "i32",
                        "sc_m": "i32", "sc_n": "i32", "sc_b": "i32", "sc_h": "i32", "sc_t": "i32",
                    },
                    {"D_out": 1, "IS_FP8": True, "ADJOINT": False, "USE_F16_ACC": False, "HAS_BIAS": True, "HAS_RES": True, "HAS_GATE": True, "OUT_BHTD": False, "EVEN_K": True, "EVEN_N": True, "BM": 64, "BN": 64, "BK": 64, "SPLIT_K": 4},
                ),
            ]
        )

    for fn, sig, consts in cases:
        src = ASTSource(fn=fn, signature=sig, constexprs=consts)
        compiled = triton.compile(src, target=target)
        assert len(compiled.asm["ptx"]) > 100


# =============================================================================
# 3. Live CUDA Parity Tests for Every v4 Triton Kernel
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for live GPU kernel tests")
@pytest.mark.parametrize("B,T", [(2, 256), (1, 126)])
def test_gpu_c_attn_and_sage_v4_parity(B: int, T: int):
    dev = torch.device("cuda")
    cc = torch.cuda.get_device_capability(dev)
    H, D = 2, 128
    C = H * D
    torch.manual_seed(501 + T)

    x = torch.randn(B, T, C, device=dev, dtype=torch.bfloat16)
    w = torch.randn(3 * C, C, device=dev, dtype=torch.float32) * 0.15
    qw = torch.rand(D, device=dev, dtype=torch.bfloat16) + 0.5
    kw = torch.rand(D, device=dev, dtype=torch.bfloat16) + 0.5

    quants = ["int8", "fp8"] if cc >= (8, 9) else ["int8"]
    for quant in quants:
        if quant == "int8":
            xq, xs = fused_row_quant_int8(x)
            wq, ws = _quant_w_int8(w)
        else:
            xq, xs = fused_row_quant_fp8(x)
            wq, ws = _quant_w_fp8(w)

        # 1. fused_c_attn_qk_rmsnorm (save_rstd=True)
        q, k, v, qr, kr = fused_c_attn_qk_rmsnorm(
            xq, wq, xs, ws, qw, kw, B, T, H, eps=1e-6, quant=quant,
            out_dtype=torch.bfloat16, save_rstd=True, use_f16_accum=(cc == (8, 9)),
        )
        q_r, k_r, v_r, qr_r, kr_r = fused_c_attn_qk_rmsnorm(
            xq, wq, xs, ws, qw, kw, B, T, H, eps=1e-6, quant=quant,
            out_dtype=torch.bfloat16, save_rstd=True, force_reference=True,
        )
        assert _cos(q, q_r) >= 0.9995
        assert _cos(k, k_r) >= 0.9995
        assert _cos(v, v_r) >= 0.9995
        assert qr is not None and kr is not None
        assert torch.allclose(qr, qr_r, atol=2e-3, rtol=2e-3)
        assert torch.allclose(kr, kr_r, atol=2e-3, rtol=2e-3)

        # 2. fused_c_attn_sage_prep (BM=128 on T=256, BM=64 on T=126) + fused_sage_attention_v4
        v_modes = [False, True] if cc >= (8, 9) else [False]
        for v_fp8 in v_modes:
            qi, qs, ki, ks, vt, vs = fused_c_attn_sage_prep(
                xq, wq, xs, ws, qw, kw, B, T, H, eps=1e-6, quant=quant,
                v_fp8=v_fp8, use_f16_accum=(cc == (8, 9)),
            )
            qi_r, qs_r, ki_r, ks_r, vt_r, vs_r = fused_c_attn_sage_prep(
                xq, wq, xs, ws, qw, kw, B, T, H, eps=1e-6, quant=quant,
                v_fp8=v_fp8, force_reference=True,
            )
            assert torch.allclose(qs, qs_r, atol=5e-3, rtol=5e-3)
            assert torch.allclose(ks, ks_r, atol=5e-3, rtol=5e-3)
            assert _cos(vt.float(), vt_r.float()) >= 0.999
            if v_fp8:
                assert vs is not None and vs_r is not None
                assert torch.allclose(vs, vs_r, atol=5e-3, rtol=5e-3)

            out_s, lse_s = fused_sage_attention_v4(
                qi, qs, ki, ks, vt, vs, out_dtype=torch.bfloat16, save_lse=True
            )
            out_sr, lse_sr = fused_sage_attention_v4(
                qi, qs, ki, ks, vt, vs, out_dtype=torch.bfloat16, save_lse=True, force_reference=True
            )
            assert _cos(out_s, out_sr) >= 0.999
            assert torch.allclose(lse_s, lse_sr, atol=2e-2, rtol=2e-2)

            out_nolse = fused_sage_attention_v4(qi, qs, ki, ks, vt, vs, out_dtype=torch.bfloat16, save_lse=False)
            assert _cos(out_nolse, out_s) >= 0.9999


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for live GPU kernel tests")
@pytest.mark.parametrize("B,T", [(2, 256), (1, 126)])
def test_gpu_g128_fp8_mlp_and_int8_fp8_helpers_parity(B: int, T: int):
    dev = torch.device("cuda")
    cc = torch.cuda.get_device_capability(dev)
    M, C, H_mlp = B * T, 256, 1024
    torch.manual_seed(502 + T)

    # 1. Universal fixed-scale INT8 GELU helpers (SM 7.5 / 8.6 / 8.9)
    fc_bf16 = torch.randn(B, T, H_mlp, device=dev, dtype=torch.bfloat16) * 2.0
    dy_bf16 = torch.randn(B, T, H_mlp, device=dev, dtype=torch.bfloat16)
    ws_next = (torch.rand(H_mlp, device=dev, dtype=torch.float32) + 0.1)

    q_f, s_f, xi8 = fused_gelu_quant_save_int8_fixed(fc_bf16, quant="int8")
    q_fr, s_fr, xi8_r = fused_gelu_quant_save_int8_fixed(fc_bf16, quant="int8", force_reference=True)
    assert torch.equal(xi8, xi8_r)
    assert _cos(q_f.float() * s_f.unsqueeze(-1), q_fr.float() * s_fr.unsqueeze(-1)) >= 0.9999

    dq_i, ds_i = fused_gelu_bwd_quant_from_int8_fixed(dy_bf16, xi8, quant="int8", w_scale=ws_next)
    dq_ir, ds_ir = fused_gelu_bwd_quant_from_int8_fixed(
        dy_bf16, xi8, quant="int8", w_scale=ws_next, force_reference=True
    )
    assert _cos(dq_i.float() * ds_i.unsqueeze(-1), dq_ir.float() * ds_ir.unsqueeze(-1)) >= 0.9999

    if cc < (8, 9):
        return

    # 2. G128 FP8 MLP fwd + bwd + adjoint (SM 8.9+)
    x = torch.randn(M, C, device=dev, dtype=torch.bfloat16)
    w_fc = torch.randn(H_mlp, C, device=dev, dtype=torch.float32) * 0.15
    w_proj = torch.randn(C, H_mlp, device=dev, dtype=torch.float32) * 0.15
    res = torch.randn(B, T, C, device=dev, dtype=torch.bfloat16)
    gate = torch.randn(B, 1, C, device=dev, dtype=torch.bfloat16)

    xq, xs = fused_row_quant_fp8(x)
    wfc_q, wfc_s = _quant_w_fp8(w_fc)
    wproj_q, wproj_s = _quant_w_fp8(w_proj)

    q_g, s_g, fc_fp8 = fused_cfc_gelu_g128_fp8(xq, wfc_q, xs, wfc_s, save_fp8=True, use_f16_accum=(cc == (8, 9)))
    q_gr, s_gr, fc_fp8_r = fused_cfc_gelu_g128_fp8(xq, wfc_q, xs, wfc_s, save_fp8=True, force_reference=True)
    assert _cos(_dequant_g128(q_g, s_g), _dequant_g128(q_gr, s_gr)) >= 0.999
    assert fc_fp8 is not None and fc_fp8_r is not None
    assert _cos(fc_fp8.float(), fc_fp8_r.float()) >= 0.999

    out = fused_g128_fp8_matmul(
        q_g, wproj_q, s_g, wproj_s, out_dtype=torch.bfloat16,
        res=res, gate=gate, seq_len=T, use_f16_accum=(cc == (8, 9)),
    )
    out_r = fused_g128_fp8_matmul(
        q_g, wproj_q, s_g, wproj_s, out_dtype=torch.bfloat16,
        res=res, gate=gate, seq_len=T, force_reference=True,
    )
    assert _cos(out, out_r) >= 0.9995

    # Standard & adjoint c_proj bwd + GELU bwd -> g128 FP8 + adjoint c_fc bwd
    dy = torch.randn(M, C, device=dev, dtype=torch.bfloat16)
    wproj_tq, wproj_ts = _quant_w_fp8(wproj_q.float().t() * wproj_s.view(1, C))
    dy_q, dy_s = fused_row_quant_fp8(dy)
    q_std, s_std = fused_cproj_bwd_gelu_bwd_g128_fp8(
        dy_q, wproj_tq, dy_s, wproj_ts, fc_fp8, w_scale_next=wfc_s, adjoint=False, use_f16_accum=(cc == (8, 9))
    )
    q_stdr, s_stdr = fused_cproj_bwd_gelu_bwd_g128_fp8(
        dy_q, wproj_tq, dy_s, wproj_ts, fc_fp8, w_scale_next=wfc_s, adjoint=False, force_reference=True
    )
    assert _cos(_dequant_g128(q_std, s_std), _dequant_g128(q_stdr, s_stdr)) >= 0.999

    dy_aq, dy_as = fused_mul_gate_quant_v3(dy, None, quant="fp8", w_scale=wproj_s)
    q_adj, s_adj = fused_cproj_bwd_gelu_bwd_g128_fp8(
        dy_aq, wproj_q, dy_as, None, fc_fp8, w_scale_next=wfc_s, adjoint=True, use_f16_accum=(cc == (8, 9))
    )
    q_adjr, s_adjr = fused_cproj_bwd_gelu_bwd_g128_fp8(
        dy_aq, wproj_q, dy_as, None, fc_fp8, w_scale_next=wfc_s, adjoint=True, force_reference=True
    )
    assert _cos(_dequant_g128(q_adj, s_adj), _dequant_g128(q_adjr, s_adjr)) >= 0.999

    dx = fused_g128_fp8_adjoint_matmul(q_adj, wfc_q, s_adj, out_dtype=torch.bfloat16, use_f16_accum=(cc == (8, 9)))
    dx_r = fused_g128_fp8_adjoint_matmul(q_adj, wfc_q, s_adj, out_dtype=torch.bfloat16, force_reference=True)
    assert _cos(dx, dx_r) >= 0.9995

    # 3. Zero-BF16-roundtrip INT8 MLP helpers (SM 8.9+)
    xi8_in, xsi8_in = fused_row_quant_int8(x)
    wi8_fc, wsi8_fc = _quant_w_int8(w_fc)
    for apply_gelu in (False, True):
        c_fp8 = fused_int8_matmul_fp8_out(xi8_in, wi8_fc, xsi8_in, wsi8_fc, apply_gelu=apply_gelu)
        c_fp8_r = fused_int8_matmul_fp8_out(
            xi8_in, wi8_fc, xsi8_in, wsi8_fc, apply_gelu=apply_gelu, force_reference=True
        )
        assert _cos(c_fp8.float(), c_fp8_r.float()) >= 0.9999

    q_gf, s_gf = fused_gelu_quant_from_fp8(c_fp8, quant="int8")
    q_gfr, s_gfr = fused_gelu_quant_from_fp8(c_fp8, quant="int8", force_reference=True)
    assert _cos(q_gf.float() * s_gf.unsqueeze(-1), q_gfr.float() * s_gfr.unsqueeze(-1)) >= 0.9999

    q_r8, s_r8 = fused_fp8_to_int8_row_quant(c_fp8)
    q_r8r, s_r8r = fused_fp8_to_int8_row_quant(c_fp8, force_reference=True)
    assert _cos(q_r8.float() * s_r8.unsqueeze(-1), q_r8r.float() * s_r8r.unsqueeze(-1)) >= 0.9999


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for live GPU kernel tests")
def test_gpu_w4_and_nvfp4_unpack_and_scratch_reuse():
    dev = torch.device("cuda")
    cc = torch.cuda.get_device_capability(dev)
    N, K = 256, 256
    torch.manual_seed(503)

    w1 = torch.randn(N, K, device=dev)
    w2 = torch.randn(N, K, device=dev)

    # Signed W4 (g128 & g64), with & without cached row/col scales, plus single-buffer data_ptr() reuse
    for gs in (128, 64):
        p1, s1 = pack_int4_signed_for_w4a8(w1, group_size=gs)
        p2, s2 = pack_int4_signed_for_w4a8(w2, group_size=gs)
        w1_ref = unpack_int4_signed_for_w4a8(p1, s1, group_size=gs, out_dtype=torch.float32)

        u1, us1 = unpack_w4_signed_to_int8(p1, s1, group_size=gs)
        ptr_first = u1.data_ptr()
        u1_copy, us1_copy = u1.clone(), us1.clone()
        assert _cos(u1_copy.float() * us1_copy.unsqueeze(1), w1_ref) >= 0.9995

        # Cached 1-pass row_scale on layer 2 -> MUST reuse the exact same scratch data_ptr()!
        rs2 = (s2.abs().amax(dim=1) * (8.0 / 127.0)).clamp(min=1e-8)
        u2, us2 = unpack_w4_signed_to_int8(p2, s2, group_size=gs, row_scale=rs2)
        assert u2.data_ptr() == ptr_first
        u2_ref, us2_ref = unpack_w4_signed_to_int8(p2, s2, group_size=gs, row_scale=rs2, force_reference=True)
        assert _cos(u2.float() * us2.unsqueeze(1), u2_ref.float() * us2_ref.unsqueeze(1)) >= 0.9999

        # Transposed without & with cached col_scale
        ut1, uts1 = unpack_w4_signed_to_int8_transposed(p1, s1, group_size=gs)
        assert ut1.data_ptr() == ptr_first
        ut1_copy, uts1_copy = ut1.clone(), uts1.clone()
        assert _cos(ut1_copy.float() * uts1_copy.unsqueeze(1), w1_ref.t()) >= 0.9995

        col_sc = compute_w4_signed_col_scale(p1, s1, group_size=gs)
        col_sc_ref = compute_w4_signed_col_scale(p1, s1, group_size=gs, force_reference=True)
        assert torch.allclose(col_sc, col_sc_ref, atol=1e-6, rtol=1e-6)
        ut1_c, _ = unpack_w4_signed_to_int8_transposed(p1, s1, group_size=gs, col_scale=col_sc)
        assert ut1_c.data_ptr() == ptr_first
        assert torch.equal(ut1_c, ut1_copy)

    # Native NVFP4 unpack + transposed (SM 8.9+ for fp8e4nv loads)
    if cc >= (8, 9):
        nv_p, nv_ws, nv_gs = _pack_synthetic_nvfp4(w1, global_scale=2.0)
        nv_ref = v4._ref_dequant_nvfp4(nv_p, nv_ws, nv_gs)

        u_nv, us_nv = unpack_nvfp4_to_int8(nv_p, nv_ws, nv_gs)
        ptr_nv = u_nv.data_ptr()
        u_nv_copy, us_nv_copy = u_nv.clone(), us_nv.clone()
        assert _cos(u_nv_copy.float() * us_nv_copy.unsqueeze(1), nv_ref) >= 0.9995

        row_sc = ((nv_ws.float().abs().amax(dim=1) / nv_gs.float()) * (6.0 / 127.0)).clamp(min=1e-8)
        u_nv_1p, _ = unpack_nvfp4_to_int8(nv_p, nv_ws, nv_gs, row_scale=row_sc)
        assert u_nv_1p.data_ptr() == ptr_nv
        assert torch.equal(u_nv_1p, u_nv_copy)

        ut_nv, uts_nv = unpack_nvfp4_to_int8_transposed(nv_p, nv_ws, nv_gs)
        assert ut_nv.data_ptr() == ptr_nv
        ut_nv_copy, uts_nv_copy = ut_nv.clone(), uts_nv.clone()
        assert _cos(ut_nv_copy.float() * uts_nv_copy.unsqueeze(1), nv_ref.t()) >= 0.9995

        nv_col = compute_nvfp4_col_scale(nv_p, nv_ws, nv_gs)
        nv_col_ref = compute_nvfp4_col_scale(nv_p, nv_ws, nv_gs, force_reference=True)
        assert torch.allclose(nv_col, nv_col_ref, atol=1e-6, rtol=1e-6)
        ut_nv_c, _ = unpack_nvfp4_to_int8_transposed(nv_p, nv_ws, nv_gs, col_scale=nv_col)
        assert ut_nv_c.data_ptr() == ptr_nv
        assert torch.equal(ut_nv_c, ut_nv_copy)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for live GPU kernel tests")
@pytest.mark.parametrize("B,T", [(1, 126), (2, 256)])
def test_gpu_splitk_l2_matmuls_parity(B: int, T: int):
    dev = torch.device("cuda")
    cc = torch.cuda.get_device_capability(dev)
    H, D = 2, 128
    M, K, N = B * T, 256, H * D
    bhtd = (B, H, T, D)
    torch.manual_seed(504 + T)

    x = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
    w = torch.randn(N, K, device=dev, dtype=torch.float32) * 0.15
    w_adj = torch.randn(K, N, device=dev, dtype=torch.float32) * 0.15
    bias = torch.randn(N, device=dev, dtype=torch.bfloat16)
    res = torch.randn(B, T, N, device=dev, dtype=torch.bfloat16)
    gate = torch.randn(B, 1, N, device=dev, dtype=torch.bfloat16)

    # 1. INT8 Split-K (bias+res+gate AND out_bhtd)
    xq_i8, xs_i8 = fused_row_quant_int8(x)
    wq_i8, ws_i8 = _quant_w_int8(w)
    y = fused_int8_splitk_l2_matmul(xq_i8, wq_i8, xs_i8, ws_i8, bias=bias, res=res, gate=gate, seq_len=T)
    yr = fused_int8_splitk_l2_matmul(
        xq_i8, wq_i8, xs_i8, ws_i8, bias=bias, res=res, gate=gate, seq_len=T, force_reference=True
    )
    assert _cos(y, yr) >= 0.9999

    y_b = fused_int8_splitk_l2_matmul(xq_i8, wq_i8, xs_i8, ws_i8, out_bhtd=bhtd)
    yr_b = fused_int8_splitk_l2_matmul(xq_i8, wq_i8, xs_i8, ws_i8, out_bhtd=bhtd, force_reference=True)
    assert y_b.shape == bhtd and _cos(y_b, yr_b) >= 0.9999

    # 2. Adjoint INT8 Split-K
    wadj_i8, wadj_si8 = _quant_w_int8(w_adj)
    xa_i8, xas_i8 = fused_mul_gate_quant_v3(x, None, quant="int8", w_scale=wadj_si8)
    ya = fused_adjoint_int8_splitk_l2_matmul(xa_i8, wadj_i8, xas_i8, out_bhtd=bhtd)
    yar = fused_adjoint_int8_splitk_l2_matmul(xa_i8, wadj_i8, xas_i8, out_bhtd=bhtd, force_reference=True)
    assert ya.shape == bhtd and _cos(ya, yar) >= 0.9999

    # 3. W4A8 coalesced Split-K (g128 & g64)
    for gs in (128, 64):
        wp, wsc = pack_int4_signed_for_w4a8(w, group_size=gs)
        wsc_gn = wsc.t().contiguous()
        yw = fused_w4a8_coalesced_splitk_l2_matmul(
            xq_i8, wp, xs_i8, wsc_gn, group_size=gs, bias=bias, res=res, gate=gate, seq_len=T
        )
        ywr = fused_w4a8_coalesced_splitk_l2_matmul(
            xq_i8, wp, xs_i8, wsc_gn, group_size=gs, bias=bias, res=res, gate=gate, seq_len=T, force_reference=True
        )
        assert _cos(yw, ywr) >= 0.9995

    if cc >= (8, 9):
        # 4. FP8 Split-K
        xq_f8, xs_f8 = fused_row_quant_fp8(x)
        wq_f8, ws_f8 = _quant_w_fp8(w)
        yf = fused_fp8_splitk_l2_matmul(xq_f8, wq_f8, xs_f8, ws_f8, bias=bias, res=res, gate=gate, seq_len=T)
        yfr = fused_fp8_splitk_l2_matmul(
            xq_f8, wq_f8, xs_f8, ws_f8, bias=bias, res=res, gate=gate, seq_len=T, force_reference=True
        )
        assert _cos(yf, yfr) >= 0.9995

        # 5. Adjoint FP8 Split-K
        wadj_f8, wadj_sf8 = _quant_w_fp8(w_adj)
        xa_f8, xas_f8 = fused_mul_gate_quant_v3(x, None, quant="fp8", w_scale=wadj_sf8)
        yaf = fused_adjoint_fp8_splitk_l2_matmul(xa_f8, wadj_f8, xas_f8, out_bhtd=bhtd)
        yafr = fused_adjoint_fp8_splitk_l2_matmul(xa_f8, wadj_f8, xas_f8, out_bhtd=bhtd, force_reference=True)
        assert yaf.shape == bhtd and _cos(yaf, yafr) >= 0.9995


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for live GPU kernel tests")
@pytest.mark.parametrize("B,T", [(2, 256), (1, 126)])
def test_gpu_adaln_ln_and_adam_parity(B: int, T: int):
    dev = torch.device("cuda")
    cc = torch.cuda.get_device_capability(dev)
    C = 256
    torch.manual_seed(505 + T)

    x = torch.randn(B, T, C, device=dev, dtype=torch.bfloat16)
    w = torch.randn(C, device=dev, dtype=torch.bfloat16)
    b = torch.randn(C, device=dev, dtype=torch.bfloat16)
    shift = torch.randn(B, 1, C, device=dev, dtype=torch.bfloat16)
    scale = torch.randn(B, 1, C, device=dev, dtype=torch.bfloat16)
    dy = torch.randn(B, T, C, device=dev, dtype=torch.bfloat16)
    dx_res = torch.randn(B, T, C, device=dev, dtype=torch.bfloat16)
    next_gate = torch.randn(B, 1, C, device=dev, dtype=torch.bfloat16)
    next_ws = torch.rand(C, device=dev, dtype=torch.float32) + 0.1

    # 1. fused_ln_adaln_out & fused_ln_adaln_out_bwd
    out, mean, rstd = fused_ln_adaln_out(x, weight=w, bias=b, shift=shift, scale=scale, eps=1e-5, save_stats=True)
    out_r, mean_r, rstd_r = fused_ln_adaln_out(
        x, weight=w, bias=b, shift=shift, scale=scale, eps=1e-5, save_stats=True, force_reference=True
    )
    assert _cos(out, out_r) >= 0.9999
    assert torch.allclose(mean, mean_r, atol=1e-4, rtol=1e-4)
    assert torch.allclose(rstd, rstd_r, atol=1e-4, rtol=1e-4)

    dx_ln = fused_ln_adaln_out_bwd(dy, x, mean, rstd, weight=w, scale=scale)
    dx_ln_r = fused_ln_adaln_out_bwd(dy, x, mean, rstd, weight=w, scale=scale, force_reference=True)
    assert _cos(dx_ln, dx_ln_r) >= 0.9999

    # 2. fused_adaln_ln_bwd_add_mul_gate_quant (INT8 & FP8)
    quants = ["int8", "fp8"] if cc >= (8, 9) else ["int8"]
    for quant in quants:
        dx_o, qn, sn = fused_adaln_ln_bwd_add_mul_gate_quant(
            dy, x, mean, rstd, weight=w, scale=scale, dx_res=dx_res,
            next_gate=next_gate, next_w_scale=next_ws, quant=quant,
        )
        dx_or, qnr, snr = fused_adaln_ln_bwd_add_mul_gate_quant(
            dy, x, mean, rstd, weight=w, scale=scale, dx_res=dx_res,
            next_gate=next_gate, next_w_scale=next_ws, quant=quant, force_reference=True,
        )
        assert _cos(dx_o, dx_or) >= 0.9999
        assert _cos(qn.float() * sn.unsqueeze(-1), qnr.float() * snr.unsqueeze(-1)) >= 0.9999

    # 3. fused_adam_step_bf16_cast (5 steps vs torch.optim.Adam)
    z0 = torch.randn(B, T, 128, device=dev, dtype=torch.float32)
    z_ref = nn.Parameter(z0.clone())
    opt = torch.optim.Adam([z_ref], lr=0.05, betas=(0.9, 0.999), eps=1e-8)

    z_f32 = z0.clone()
    m_f32 = torch.zeros_like(z0)
    v_f32 = torch.zeros_like(z0)
    z_bf16 = torch.empty_like(z0, dtype=torch.bfloat16)
    step_buf = torch.zeros((1,), device=dev, dtype=torch.int32)

    for step in range(1, 6):
        g = torch.randn_like(z0, dtype=torch.bfloat16)
        z_ref.grad = g.float()
        opt.step()
        fused_adam_step_bf16_cast(z_f32, m_f32, v_f32, g, z_bf16, step_buf, lr=0.05)
        assert int(step_buf.item()) == step
        assert torch.allclose(z_f32, z_ref.detach(), atol=1e-5, rtol=1e-5)
        assert torch.equal(z_bf16, z_f32.to(torch.bfloat16))


# =============================================================================
# 4. End-to-End Mini-ThetaModel (d_model=256, num_layers=2, num_heads=2) &
#    GraphedThetaRefiner + GraphedLatentOptStep CUDA Tests
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for end-to-end GPU tests")
@pytest.mark.parametrize(
    "variant",
    ["int8", "fp8", "fp8_lowmem", "w4a8", "nvfp4"],
)
def test_gpu_mini_theta_end_to_end_and_graphed_refiner(variant: str):
    dev = torch.device("cuda")
    cc = torch.cuda.get_device_capability(dev)
    if variant in ("fp8", "fp8_lowmem", "nvfp4") and cc < (8, 9):
        pytest.skip("FP8 / native NVFP4 requires SM89+")

    torch.manual_seed(601)
    base = ThetaModel(ThetaConfig(d_model=256, num_layers=2, num_heads=2)).eval().to(device=dev, dtype=torch.bfloat16)
    base.requires_grad_(False)
    assert base.autoencoder.decoder.transformer.transformer[0].attn.n_head == 2

    acc_model = copy.deepcopy(base)
    if variant == "nvfp4":
        _convert_model_core_to_nvfp4(acc_model, backward_mode="w4a8")
        accelerate_theta(
            acc_model,
            mode="auto",
            backward_mode="w4a8",
            attention_mode="sage",
            low_memory=True,
        )
    else:
        mode = "fp8" if variant.startswith("fp8") else variant
        accelerate_theta(
            acc_model,
            mode=mode,
            backward_mode=mode,
            fp8_repack_per_channel=True,
            fp8_sm89_f16_accum=(cc == (8, 9)),
            attention_mode="sage",
            low_memory=(variant == "fp8_lowmem"),
            w4_group_size=128,
            w4_signed_packing=True,
        )

    B, T = 2, 256
    tok = torch.randn(B, T, 256, device=dev, dtype=torch.bfloat16)
    z = torch.randn(B, T, 128, device=dev, dtype=torch.bfloat16)
    pos = torch.randint(0, 32, (B, T, 3), device=dev)
    esig = {"lape": torch.randn(B, T, 512, device=dev, dtype=torch.bfloat16)}
    dsig = {
        "lape": esig["lape"],
        "description": torch.randn(B, 512, device=dev, dtype=torch.bfloat16),
    }

    # 1. Encode parity vs BF16 base + GraphedThetaEncoder
    with torch.no_grad():
        ep_b = base.autoencoder._prepare_signals(esig, "encoder", B)
        ec_b = base.autoencoder._conditions("encoder", ep_b)
        enc_ref = base.autoencoder.sampler(base.autoencoder.encoder(tok, pos, ec_b))

        ep_a = acc_model.autoencoder._prepare_signals(esig, "encoder", B)
        ec_a = {k: [t.detach() for t in v] for k, v in acc_model.autoencoder._conditions("encoder", ep_a).items()}
        enc_acc = acc_model.autoencoder.sampler(acc_model.autoencoder.encoder(tok, pos, ec_a))

    min_cos = 0.975 if variant in ("w4a8", "nvfp4") else 0.995
    assert _cos(enc_acc, enc_ref) > min_cos

    genc = make_graphed_encoder(acc_model.autoencoder, tok, pos, esig)
    assert isinstance(genc, GraphedThetaEncoder)
    assert _cos(genc(tok), enc_acc) > 0.9995

    # 2. Decode fwd + bwd parity vs BF16 base + GraphedThetaDecoder
    z_ref = z.clone().requires_grad_(True)
    dp_b = base.autoencoder._prepare_signals(dsig, "decoder", B)
    dc_b = base.autoencoder._conditions("decoder", dp_b)
    dec_ref = base.autoencoder.decoder(z_ref, pos, dc_b)
    dout = torch.randn_like(dec_ref)
    (dec_ref * dout).sum().backward()

    z_acc = z.clone().requires_grad_(True)
    dp_a = acc_model.autoencoder._prepare_signals(dsig, "decoder", B)
    dc_a = {k: [t.detach() for t in v] for k, v in acc_model.autoencoder._conditions("decoder", dp_a).items()}
    dec_acc = acc_model.autoencoder.decoder(z_acc, pos, dc_a)
    (dec_acc * dout).sum().backward()

    assert _cos(dec_acc, dec_ref) > min_cos
    assert _cos(z_acc.grad, z_ref.grad) > (0.965 if variant in ("w4a8", "nvfp4") else 0.99)

    gdec = make_graphed_decoder(acc_model.autoencoder, z, pos, dsig, capture_inf=True)
    assert isinstance(gdec, GraphedThetaDecoder)
    assert _cos(gdec.replay_fwd_static(z), dec_acc) > 0.9995
    assert _cos(gdec.replay_bwd_static(dout), z_acc.grad) > 0.9995

    # 3. GraphedThetaRefiner: convergence + valid_bs=1 padded remainder matches unpadded B=1!
    refiner = make_graphed_refiner(acc_model.autoencoder, z, pos, dsig, lr=0.05)
    assert isinstance(refiner, GraphedThetaRefiner)

    z_init = z.float()
    target_tok = dec_acc.detach().float() + 0.3 * torch.randn(B, T, 256, device=dev, dtype=torch.float32)
    mask = (torch.rand(B, T, 256, device=dev) > 0.1).float()
    denom = ((target_tok ** 2) * mask).sum((1, 2)).clamp_min(1e-12)

    z_ref_full, first_err, last_err = refiner.refine(z_init, target_tok, mask, denom, steps=5)
    assert z_ref_full.shape == (B, T, 128) and torch.isfinite(z_ref_full).all()
    assert last_err < first_err, f"Refiner did not converge for {variant}: {first_err:.6f} -> {last_err:.6f}"

    # Padded remainder batch (cur_bs=1, valid_bs=1) inside the B=2 refiner graph
    z_ref_pad1, first_p1, last_p1 = refiner.refine(
        z_init[:1], target_tok[:1], mask[:1], denom[:1], steps=5, valid_bs=1
    )
    assert z_ref_pad1.shape == (1, T, 128) and torch.isfinite(z_ref_pad1).all()
    assert last_p1 < first_p1

    # Compare against unpadded B=1 eager Adam refinement on the exact same batch item 0!
    z_eager = nn.Parameter(z_init[:1].clone())
    opt_e = torch.optim.Adam([z_eager], lr=0.05)
    pos_1 = pos[:1]
    dsig_1 = {k: v[:1] for k, v in dsig.items()}
    dp_1 = acc_model.autoencoder._prepare_signals(dsig_1, "decoder", 1)
    dc_1 = {k: [t.detach() for t in v] for k, v in acc_model.autoencoder._conditions("decoder", dp_1).items()}
    for _ in range(5):
        opt_e.zero_grad(set_to_none=True)
        z_in_bf16 = z_eager.to(torch.bfloat16)
        dec_1 = acc_model.autoencoder.decoder(z_in_bf16, pos_1, dc_1).float()
        loss_1 = (((dec_1 - target_tok[:1]) ** 2) * mask[:1]).sum((1, 2)) / denom[:1]
        loss_1.sum().backward()
        opt_e.step()

    assert _cos(z_ref_pad1, z_eager.detach()) > 0.999
    assert _cos(z_ref_pad1, z_ref_full[:1]) > 0.9999


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for GraphedLatentOptStep GPU test")
def test_gpu_graphed_latent_opt_step_5step_parity():
    from torch.func import functional_call
    from eval.latent_opt import GraphedLatentOptStep, SmallCNN

    dev = torch.device("cuda")
    torch.manual_seed(602)

    # Mini ThetaModel (d_model=256, num_layers=2, num_heads=2) at lopt126 shape (B=1, T=126)
    model = ThetaModel(ThetaConfig(d_model=256, num_layers=2, num_heads=2)).eval().to(device=dev, dtype=torch.bfloat16)
    model.requires_grad_(False)
    accelerate_theta(model, mode="int8", backward_mode="int8", attention_mode="sdpa")

    B, T = 1, 126
    z_init = torch.randn(T, 128, device=dev, dtype=torch.float32)
    radius = float(128 ** 0.5)
    z_init = radius * F.normalize(z_init, dim=-1)
    pos = torch.randint(0, 32, (B, T, 3), device=dev)
    dsig = {
        "lape": torch.randn(B, T, 512, device=dev, dtype=torch.bfloat16),
        "description": torch.randn(B, 512, device=dev, dtype=torch.bfloat16),
    }

    with torch.no_grad():
        prep = model.autoencoder._prepare_signals(dsig, "decoder", B)
        conds = {k: [t.detach() for t in v] for k, v in model.autoencoder._conditions("decoder", prep).items()}

    gdec = GraphedThetaDecoder(model.autoencoder.decoder, z_init[None].to(torch.bfloat16), pos, conds)

    # Build synthetic SmallCNN gather indices (14,666 params inside 126 * 256 = 32,256 decoded values)
    net = SmallCNN().to(dev)
    gpu_gather_idx: dict[str, torch.Tensor] = {}
    gpu_shapes: dict[str, tuple[int, ...]] = {}
    base_offset: dict[str, torch.Tensor] = {}
    cursor = 0
    for name, p in net.named_parameters():
        n = p.numel()
        gpu_gather_idx[name] = torch.arange(cursor, cursor + n, dtype=torch.long, device=dev)
        gpu_shapes[name] = tuple(p.shape)
        base_offset[name] = p.detach().float().clone()
        cursor += n
    assert cursor <= T * 256

    x_train = torch.randn(64, 3, 32, 32, device=dev, dtype=torch.float32)
    y_train = torch.randint(0, 10, (64,), device=dev, dtype=torch.long)
    batch_size = 16
    lr = 0.03
    step_indices = [torch.arange(i * 8, i * 8 + batch_size, dtype=torch.long, device=dev) % 64 for i in range(5)]
    shell_flags = [True, True, True, False, False]

    # 1. GraphedLatentOptStep (5 steps: 3 shell + 2 plain)
    runner = GraphedLatentOptStep(
        gdec,
        SmallCNN().to(dev),
        x_train,
        y_train,
        gpu_gather_idx,
        gpu_shapes,
        batch_size=batch_size,
        lr=lr,
        radius=radius,
        z_init=z_init,
        base_offset=base_offset,
    )
    assert runner.matches(
        n_tokens=T, z_dim=128, batch_size=batch_size, lr=lr, radius=radius,
        gpu_gather_idx=gpu_gather_idx, gpu_shapes=gpu_shapes,
    )
    for idx, keep_shell in zip(step_indices, shell_flags):
        runner.step(idx, keep_on_shell=keep_shell)
    torch.cuda.synchronize(dev)
    z_graphed = runner.z_param.detach().clone()
    logits_graphed = runner.eval_forward_builder()(x_train[:8]).detach()

    # 2. Exact eager 5-step reference loop using the same accelerated decoder
    z_eager = nn.Parameter(z_init.clone())
    opt_e = torch.optim.Adam([z_eager], lr=lr, fused=True)
    net_e = SmallCNN().to(dev)
    for idx, keep_shell in zip(step_indices, shell_flags):
        opt_e.zero_grad(set_to_none=True)
        z_s = radius * F.normalize(z_eager, dim=-1)
        dec_tok = model.autoencoder.decoder(z_s[None].to(torch.bfloat16), pos, conds)[0].float()
        flat = dec_tok.reshape(-1)
        weights = {
            name: base_offset[name] + flat.index_select(0, gpu_gather_idx[name]).view(gpu_shapes[name])
            for name in gpu_gather_idx
        }
        loss = F.cross_entropy(functional_call(net_e, weights, (x_train[idx],)), y_train[idx])
        loss.backward()
        opt_e.step()
        if keep_shell:
            with torch.no_grad():
                z_eager.copy_(radius * F.normalize(z_eager, dim=-1))

    with torch.no_grad():
        z_se = radius * F.normalize(z_eager, dim=-1)
        dec_e = model.autoencoder.decoder(z_se[None].to(torch.bfloat16), pos, conds)[0].float().reshape(-1)
        w_e = {
            name: base_offset[name] + dec_e.index_select(0, gpu_gather_idx[name]).view(gpu_shapes[name])
            for name in gpu_gather_idx
        }
        logits_eager = functional_call(net_e, w_e, (x_train[:8],))

    assert _cos(z_graphed, z_eager.detach()) > 0.9999
    assert (z_graphed - z_eager.detach()).abs().mean().item() < 2e-3
    assert _cos(logits_graphed, logits_eager) > 0.9999

    # 3. Verify reset_seed reproduces identical trajectory without graph recapture!
    runner.reset_seed(z_init, base_offset, pos, conds)
    for idx, keep_shell in zip(step_indices, shell_flags):
        runner.step(idx, keep_on_shell=keep_shell)
    torch.cuda.synchronize(dev)
    assert torch.allclose(runner.z_param.detach(), z_graphed, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gpu_inference_mode_then_grad_and_seq_len_none_and_nvfp4_u8_decode():
    """Regressions: (1) W4/NVFP4 scratch & lazy caches created inside inference_mode() must work
    in subsequent autograd backward outside inference_mode(); (2) fused_int32_dequant_res_gate_epilogue
    accepts seq_len=None; (3) bit-exact FP8 E4M3FN uint8 software decode for SM < 8.9 NVFP4."""
    from theta_kernels.v3_ops import fused_int32_dequant_res_gate_epilogue
    from theta_kernels import v4_ops as v4

    dev = torch.device("cuda")
    torch.manual_seed(777)

    # 1. Fresh scratch pools + FastW4A8Linear (both signed w4a8 & native nvfp4) triggered inside inference_mode()
    v4._W4_SCRATCH.clear()
    v4._SPLITK_SCRATCH.clear()
    N, K = 128, 128
    lin_fp = nn.Linear(K, N, bias=False, device=dev, dtype=torch.bfloat16)
    w4_signed = FastW4A8Linear.from_module(lin_fp, group_size=128, backward_mode="w4a8")

    # Native NVFP4 linear using all finite positive E4M3FN byte codes as scales
    wp = torch.randint(0, 256, (N, K // 2), device=dev, dtype=torch.uint8)
    # Build finite non-NaN E4M3FN scale bytes (exclude 0x7F and 0xFF)
    valid_bytes = torch.tensor([b for b in range(256) if (b & 0x7F) != 0x7F], device=dev, dtype=torch.uint8)
    ws_u8 = valid_bytes[torch.arange(N * (K // 16), device=dev) % valid_bytes.numel()].view(N, K // 16)
    ws_fp8 = ws_u8.view(torch.float8_e4m3fn)
    gs = torch.tensor(2.0, device=dev, dtype=torch.float32)
    w4_nvfp4 = FastW4A8Linear.from_nvfp4(wp, ws_fp8, gs, bias=None, backward_mode="w4a8")

    for mod in (w4_signed, w4_nvfp4):
        for M in (64, 512):
            x_inf = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
            with torch.inference_mode():
                _ = mod(x_inf)
            x_grad = torch.randn(M, K, device=dev, dtype=torch.bfloat16, requires_grad=True)
            y = mod(x_grad)
            y.float().sum().backward()
            assert x_grad.grad is not None and torch.isfinite(x_grad.grad).all()

    # 2. fused_int32_dequant_res_gate_epilogue(seq_len=None) must not crash (SM 7.5 fallback)
    acc = torch.randint(-100, 100, (32, 64), device=dev, dtype=torch.int32)
    sa = torch.rand(32, device=dev, dtype=torch.float32) + 0.1
    sb = torch.rand(64, device=dev, dtype=torch.float32) + 0.1
    out_none = fused_int32_dequant_res_gate_epilogue(acc, sa, sb, seq_len=None)  # type: ignore[arg-type]
    out_zero = fused_int32_dequant_res_gate_epilogue(acc, sa, sb, seq_len=0)
    assert torch.equal(out_none, out_zero)

    # 3. Force SM < 8.9 uint8 E4M3FN decode path on all 254 finite E4M3FN byte values!
    orig_prep = v4._prep_nvfp4_scale
    try:
        v4._prep_nvfp4_scale = lambda ws: (ws.contiguous().view(torch.uint8), True)
        # Unpack forward (2-pass & 1-pass), col_scale, transposed unpack, and Split-K L2 fwd+adj
        wi8_u8, wsc_u8 = unpack_nvfp4_to_int8(wp, ws_fp8, gs)
        wi8_ref, wsc_ref = unpack_nvfp4_to_int8(wp, ws_fp8, gs, force_reference=True)
        assert torch.allclose(wsc_u8, wsc_ref, atol=1e-5, rtol=1e-5)
        assert _cos(wi8_u8.float() * wsc_u8[:, None], wi8_ref.float() * wsc_ref[:, None]) > 0.9999

        wi8_1p, _ = unpack_nvfp4_to_int8(wp, ws_fp8, gs, row_scale=wsc_ref)
        assert torch.equal(wi8_1p, wi8_u8)

        csc_u8 = compute_nvfp4_col_scale(wp, ws_fp8, gs)
        csc_ref = compute_nvfp4_col_scale(wp, ws_fp8, gs, force_reference=True)
        assert torch.allclose(csc_u8, csc_ref, atol=1e-5, rtol=1e-5)

        wt_u8, wts_u8 = unpack_nvfp4_to_int8_transposed(wp, ws_fp8, gs, col_scale=csc_ref)
        wt_ref, wts_ref = unpack_nvfp4_to_int8_transposed(wp, ws_fp8, gs, col_scale=csc_ref, force_reference=True)
        assert _cos(wt_u8.float() * wts_u8[:, None], wt_ref.float() * wts_ref[:, None]) > 0.9999

        x_i8, x_sc = fused_row_quant_int8(torch.randn(64, K, device=dev, dtype=torch.bfloat16))
        y_fwd = v4.fused_nvfp4_fp8_splitk_l2_matmul(x_i8, wp, x_sc, ws_fp8, gs, adjoint=False)
        y_fwd_ref = v4.fused_nvfp4_fp8_splitk_l2_matmul(x_i8, wp, x_sc, ws_fp8, gs, adjoint=False, force_reference=True)
        assert _cos(y_fwd, y_fwd_ref) > 0.9999

        y_adj = v4.fused_nvfp4_fp8_splitk_l2_matmul(x_i8, wp, x_sc, ws_fp8, gs, adjoint=True)
        y_adj_ref = v4.fused_nvfp4_fp8_splitk_l2_matmul(x_i8, wp, x_sc, ws_fp8, gs, adjoint=True, force_reference=True)
        assert _cos(y_adj, y_adj_ref) > 0.9999
    finally:
        v4._prep_nvfp4_scale = orig_prep
