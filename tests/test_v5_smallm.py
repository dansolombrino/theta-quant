"""Tests and CUDA-Graphed microbenchmarks for ``theta_kernels.v5_smallm``."""

from __future__ import annotations

import math
import time
from typing import Callable

import pytest
import torch
import torch.nn.functional as F

from theta_kernels.fast_ops import (
    SM89_F16ACC_WEIGHT_MAX,
    fused_adaln_ln_bwd_add,
    fused_gelu_bwd_quant,
    fused_gelu_quant,
    fused_ln_adaln_quant,
    fused_mul_gate_quant,
    fused_qkv_qk_rmsnorm,
    fused_transpose_row_quant,
)
from theta_kernels.triton_ops import (
    FP8_E4M3_MAX,
    FP8_MIN_SCALE,
    INT8_MIN_SCALE,
    INT8_QMAX,
    fused_row_quant_fp8,
    fused_row_quant_int8,
)
from theta_kernels.v3_ops import (
    fused_gelu_bwd_quant_v3,
    fused_gelu_quant_save_fp8,
    fused_mul_gate_quant_v3,
    fused_qk_rmsnorm_bwd_dqkv_quant_from_qk,
    pack_int4_signed_for_w4a8,
)
from theta_kernels.v4_ops import (
    _get_cc,
    _ref_dequant_nvfp4,
    fused_adaln_ln_bwd_add_mul_gate_quant,
    fused_adjoint_fp8_splitk_l2_matmul,
    fused_adjoint_int8_splitk_l2_matmul,
    fused_fp8_splitk_l2_matmul,
    fused_int8_splitk_l2_matmul,
    fused_nvfp4_fp8_splitk_l2_matmul,
    fused_w4a8_coalesced_splitk_l2_matmul,
)
from theta_kernels.v5_smallm import (
    fused_fp8_splitk_v5,
    fused_int8_splitk_v5,
    fused_nvfp4_f16_splitk_v5,
    fused_shell_bwd_and_adam_step,
    fused_shell_project_fwd,
    fused_smallcnn_gather_weights,
    fused_smallcnn_scatter_grad,
    fused_w4a8_splitk_v5,
    fused_w4a16_f16_splitk_v5,
)


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    return float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())


def _make_nvfp4_weights(N: int, K: int, device: torch.device, seed: int = 0):
    """Create realistic NVFP4 packed weights (E2M1 nibbles + block-16 FP8 scales + global scale)."""
    gen = torch.Generator(device=device).manual_seed(seed)
    w = torch.randn((N, K), device=device, dtype=torch.float32, generator=gen) * 0.05
    amax = w.abs().amax().clamp_min(1e-6)
    gs = (6.0 * 448.0 / amax).reshape(1).contiguous()
    w_blk = w.view(N, K // 16, 16)
    blk_amax = w_blk.abs().amax(dim=-1)
    ws_f32 = (blk_amax / 6.0 * gs).clamp(0.0, 448.0)
    ws_fp8 = ws_f32.to(torch.float8_e4m3fn)
    eff_sc = (ws_fp8.float() / gs).clamp_min(1e-12)
    lut = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=device, dtype=torch.float32)
    scaled = w_blk / eff_sc.unsqueeze(-1)
    sign = (scaled < 0).to(torch.uint8) << 3
    mag = scaled.abs()
    idx = (mag.unsqueeze(-1) - lut).abs().argmin(dim=-1).to(torch.uint8)
    nibs = (sign | idx).view(N, K // 2, 2)
    wp = (nibs[:, :, 0] | (nibs[:, :, 1] << 4)).contiguous()
    ws_gn = ws_fp8.t().contiguous()
    return wp, ws_fp8, ws_gn, gs


def _make_w4_signed_weights(N: int, K: int, group_size: int, device: torch.device, seed: int = 0):
    gen = torch.Generator(device=device).manual_seed(seed)
    w = torch.randn((N, K), device=device, dtype=torch.float32, generator=gen) * 0.05
    wp, ws = pack_int4_signed_for_w4a8(w, group_size=group_size)
    return wp.contiguous(), ws.t().contiguous()


def _make_int8_weights(N: int, K: int, device: torch.device, seed: int = 0):
    gen = torch.Generator(device=device).manual_seed(seed)
    w = torch.randn((N, K), device=device, dtype=torch.float32, generator=gen) * 0.05
    amax = w.abs().amax(dim=1)
    ws = (amax / INT8_QMAX).clamp(min=INT8_MIN_SCALE).contiguous()
    wq = torch.round(w / ws.unsqueeze(1)).clamp(-INT8_QMAX, INT8_QMAX).to(torch.int8).contiguous()
    return wq, ws


def _make_fp8_weights(
    N: int, K: int, device: torch.device, seed: int = 0, qmax: float = FP8_E4M3_MAX
):
    gen = torch.Generator(device=device).manual_seed(seed)
    w = torch.randn((N, K), device=device, dtype=torch.float32, generator=gen) * 0.05
    amax = w.abs().amax(dim=1)
    ws = (amax / qmax).clamp(min=FP8_MIN_SCALE).contiguous()
    wq = (w / ws.unsqueeze(1)).clamp(-qmax, qmax).to(torch.float8_e4m3fn).contiguous()
    return wq, ws


CUDA_ONLY = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
SM89_ONLY = pytest.mark.skipif(
    (not torch.cuda.is_available()) or _get_cc() < (8, 9), reason="SM 8.9+ required for FP8"
)


# =============================================================================
# 1. Precision: BF16 Partials vs FP32 Partials & Exact Reference
# =============================================================================


@CUDA_ONLY
@pytest.mark.parametrize("shape", [(126, 3072, 3072), (126, 9216, 3072), (126, 3072, 12288)])
@pytest.mark.parametrize("scale_mag", [1.0, 1e-6])
def test_int8_splitk_v5_bf16_partials_vs_v4_fp32(shape, scale_mag):
    M, N, K = shape
    dev = torch.device("cuda")
    torch.manual_seed(42)
    x = torch.randn((M, K), device=dev, dtype=torch.bfloat16) * scale_mag
    a_q, a_s = fused_row_quant_int8(x)
    w_q, w_s = _make_int8_weights(N, K, dev, seed=1)
    bias = torch.randn((N,), device=dev, dtype=torch.bfloat16) * scale_mag
    res = torch.randn((M, N), device=dev, dtype=torch.bfloat16) * scale_mag
    gate = torch.randn((1, 1, N), device=dev, dtype=torch.bfloat16)

    y_v4 = fused_int8_splitk_l2_matmul(a_q, w_q, a_s, w_s, bias=bias, res=res, gate=gate, seq_len=M)
    y_v5 = fused_int8_splitk_v5(a_q, w_q, a_s, w_s, bias=bias, res=res, gate=gate, seq_len=M)
    y_ref = fused_int8_splitk_v5(a_q, w_q, a_s, w_s, bias=bias, res=res, gate=gate, seq_len=M, force_reference=True)

    assert _cos(y_v5, y_v4) >= 0.9999
    assert _cos(y_v5, y_ref) >= 0.9999


@CUDA_ONLY
@pytest.mark.parametrize("scale_mag", [1.0, 1e-6])
def test_int8_splitk_v5_adjoint_and_bhtd(scale_mag):
    B, H, T, D = 1, 24, 126, 128
    M, K, N = B * T, 3072, H * D
    dev = torch.device("cuda")
    torch.manual_seed(7)
    dy = torch.randn((M, K), device=dev, dtype=torch.bfloat16) * scale_mag
    w_q, w_s = _make_int8_weights(K, N, dev, seed=2)
    dy_q, dy_s = fused_mul_gate_quant_v3(dy, None, quant="int8", w_scale=w_s)

    dx_v4 = fused_adjoint_int8_splitk_l2_matmul(dy_q, w_q, dy_s, out_bhtd=(B, H, T, D))
    dx_v5 = fused_int8_splitk_v5(dy_q, w_q, dy_s, adjoint=True, out_bhtd=(B, H, T, D))
    assert dx_v5.shape == (B, H, T, D)
    assert _cos(dx_v5, dx_v4) >= 0.9999


@SM89_ONLY
@pytest.mark.parametrize("use_f16_acc", [False, True])
@pytest.mark.parametrize("adjoint", [False, True])
def test_fp8_splitk_v5_vs_v4(use_f16_acc, adjoint):
    M, N, K = 126, 3072, 3072
    dev = torch.device("cuda")
    torch.manual_seed(11)
    x = torch.randn((M, K), device=dev, dtype=torch.bfloat16)
    a_q, a_s = fused_row_quant_fp8(x)
    qmax = SM89_F16ACC_WEIGHT_MAX if use_f16_acc else FP8_E4M3_MAX
    w_q, w_s = _make_fp8_weights(K if adjoint else N, N if adjoint else K, dev, seed=3, qmax=qmax)

    if adjoint:
        y_v4 = fused_adjoint_fp8_splitk_l2_matmul(a_q, w_q, a_s, use_f16_accum=use_f16_acc)
        y_v5 = fused_fp8_splitk_v5(a_q, w_q, a_s, adjoint=True, use_f16_accum=use_f16_acc)
    else:
        y_v4 = fused_fp8_splitk_l2_matmul(a_q, w_q, a_s, w_s, use_f16_accum=use_f16_acc)
        y_v5 = fused_fp8_splitk_v5(a_q, w_q, a_s, w_s, use_f16_accum=use_f16_acc)

    assert _cos(y_v5, y_v4) >= 0.9999


@CUDA_ONLY
@pytest.mark.parametrize("group_size", [128, 64])
def test_w4a8_and_w4a16_splitk_v5(group_size):
    M, N, K = 126, 3072, 12288
    dev = torch.device("cuda")
    torch.manual_seed(19)
    x = torch.randn((M, K), device=dev, dtype=torch.bfloat16)
    a_q, a_s = fused_row_quant_int8(x)
    wp, ws_gn = _make_w4_signed_weights(N, K, group_size, dev, seed=4)

    y_v4 = fused_w4a8_coalesced_splitk_l2_matmul(a_q, wp, a_s, ws_gn, group_size=group_size)
    y_v5 = fused_w4a8_splitk_v5(a_q, wp, a_s, ws_gn, group_size=group_size)
    assert _cos(y_v5, y_v4) >= 0.9999

    y_w4a16 = fused_w4a16_f16_splitk_v5(x, wp, ws_gn, group_size=group_size)
    y_w4a16_ref = fused_w4a16_f16_splitk_v5(x, wp, ws_gn, group_size=group_size, force_reference=True)
    assert _cos(y_w4a16, y_w4a16_ref) >= 0.9999


@CUDA_ONLY
@pytest.mark.parametrize("adjoint", [False, True])
@pytest.mark.parametrize("in_dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("scale_mag", [1.0, 1e-6])
def test_nvfp4_f16_splitk_v5_direct_and_prequant(adjoint, in_dtype, scale_mag):
    if in_dtype == torch.float16 and scale_mag < 1e-4:
        pytest.skip("float16 input itself underflows at 1e-6")
    M = 126
    N, K = (3072, 12288) if adjoint else (9216, 3072)
    dev = torch.device("cuda")
    torch.manual_seed(23)
    x = torch.randn((M, K), device=dev, dtype=in_dtype) * scale_mag
    wp, ws_ng, ws_gn, gs = _make_nvfp4_weights(K if adjoint else N, N if adjoint else K, dev, seed=5)
    ws = ws_ng if adjoint else ws_gn

    y_v5 = fused_nvfp4_f16_splitk_v5(x, wp, ws, gs, adjoint=adjoint, out_dtype=torch.bfloat16)
    y_ref = fused_nvfp4_f16_splitk_v5(x, wp, ws, gs, adjoint=adjoint, out_dtype=torch.bfloat16, force_reference=True)
    assert _cos(y_v5, y_ref) >= 0.9999

    # Also test pre-quantized INT8 input path and native [N, num_g] scale layout on forward
    if not adjoint:
        y_ng = fused_nvfp4_f16_splitk_v5(x, wp, ws_ng, gs, adjoint=False, out_dtype=torch.bfloat16)
        assert _cos(y_ng, y_ref) >= 0.9999
    a_q, a_s = fused_row_quant_int8(x.bfloat16())
    y_pq_v5 = fused_nvfp4_f16_splitk_v5(a_q, wp, ws, gs, a_scale=a_s, adjoint=adjoint, out_dtype=torch.bfloat16)
    y_pq_v4 = fused_nvfp4_fp8_splitk_l2_matmul(a_q, wp, a_s, ws, gs, adjoint=adjoint, out_dtype=torch.bfloat16)
    assert _cos(y_pq_v5, y_pq_v4) >= 0.9999


# =============================================================================
# 2. All Fused Epilogues + Group-128 Input Chaining
# =============================================================================


@CUDA_ONLY
@pytest.mark.parametrize("kind", ["int8", "fp8", "w4a8", "nvfp4"])
def test_c_attn_qk_rmsnorm_epilogue_v5(kind):
    if kind == "fp8" and _get_cc() < (8, 9):
        pytest.skip("FP8 requires SM 8.9+")
    B, T, H, D = 1, 126, 24, 128
    M, K, N = B * T, H * D, 3 * H * D
    dev = torch.device("cuda")
    torch.manual_seed(31)
    x = torch.randn((M, K), device=dev, dtype=torch.bfloat16)
    qw = torch.randn((D,), device=dev, dtype=torch.bfloat16)
    kw = torch.randn((D,), device=dev, dtype=torch.bfloat16)

    if kind == "int8":
        a_q, a_s = fused_row_quant_int8(x)
        w_q, w_s = _make_int8_weights(N, K, dev, seed=10)
        q, k, v, qr, kr = fused_int8_splitk_v5(
            a_q, w_q, a_s, w_s, epilogue="c_attn_qk", q_norm_w=qw, k_norm_w=kw, B=B, H=H, save_rstd=True
        )
        q_r, k_r, v_r, qr_r, kr_r = fused_int8_splitk_v5(
            a_q, w_q, a_s, w_s, epilogue="c_attn_qk", q_norm_w=qw, k_norm_w=kw, B=B, H=H, save_rstd=True, force_reference=True
        )
    elif kind == "fp8":
        a_q, a_s = fused_row_quant_fp8(x)
        w_q, w_s = _make_fp8_weights(N, K, dev, seed=10)
        q, k, v, qr, kr = fused_fp8_splitk_v5(
            a_q, w_q, a_s, w_s, epilogue="c_attn_qk", q_norm_w=qw, k_norm_w=kw, B=B, H=H, save_rstd=True
        )
        q_r, k_r, v_r, qr_r, kr_r = fused_fp8_splitk_v5(
            a_q, w_q, a_s, w_s, epilogue="c_attn_qk", q_norm_w=qw, k_norm_w=kw, B=B, H=H, save_rstd=True, force_reference=True
        )
    elif kind == "w4a8":
        a_q, a_s = fused_row_quant_int8(x)
        wp, ws_gn = _make_w4_signed_weights(N, K, 128, dev, seed=10)
        q, k, v, qr, kr = fused_w4a8_splitk_v5(
            a_q, wp, a_s, ws_gn, epilogue="c_attn_qk", q_norm_w=qw, k_norm_w=kw, B=B, H=H, save_rstd=True
        )
        q_r, k_r, v_r, qr_r, kr_r = fused_w4a8_splitk_v5(
            a_q, wp, a_s, ws_gn, epilogue="c_attn_qk", q_norm_w=qw, k_norm_w=kw, B=B, H=H, save_rstd=True, force_reference=True
        )
    else:
        wp, _, ws_gn, gs = _make_nvfp4_weights(N, K, dev, seed=10)
        q, k, v, qr, kr = fused_nvfp4_f16_splitk_v5(
            x, wp, ws_gn, gs, epilogue="c_attn_qk", q_norm_w=qw, k_norm_w=kw, B=B, H=H, save_rstd=True
        )
        q_r, k_r, v_r, qr_r, kr_r = fused_nvfp4_f16_splitk_v5(
            x, wp, ws_gn, gs, epilogue="c_attn_qk", q_norm_w=qw, k_norm_w=kw, B=B, H=H, save_rstd=True, force_reference=True
        )

    assert q.shape == (B, H, T, D) and k.shape == (B, H, T, D) and v.shape == (B, H, T, D)
    assert qr.shape == (B, H, T) and kr.shape == (B, H, T)
    assert _cos(q, q_r) >= 0.9998
    assert _cos(k, k_r) >= 0.9998
    assert _cos(v, v_r) >= 0.9998
    assert _cos(qr, qr_r) >= 0.9999
    assert _cos(kr, kr_r) >= 0.9999


@CUDA_ONLY
@pytest.mark.parametrize("kind", ["int8", "fp8", "w4a8", "nvfp4"])
@pytest.mark.parametrize("save_fc", ["fp8", "int8_fixed"])
def test_mlp_cfc_gelu_and_cproj_bwd_epilogue_chain_v5(kind, save_fc):
    if (kind == "fp8" or save_fc == "fp8") and _get_cc() < (8, 9):
        pytest.skip("FP8 requires SM 8.9+")
    M, C, H_mlp = 126, 3072, 12288
    dev = torch.device("cuda")
    torch.manual_seed(41)
    x = torch.randn((M, C), device=dev, dtype=torch.bfloat16)
    res = torch.randn((M, C), device=dev, dtype=torch.bfloat16)
    gate = torch.randn((1, 1, C), device=dev, dtype=torch.bfloat16)
    dy = torch.randn((M, C), device=dev, dtype=torch.bfloat16)

    if kind == "int8":
        w_fc_q, w_fc_s = _make_int8_weights(H_mlp, C, dev, seed=20)
        w_pr_q, w_pr_s = _make_int8_weights(C, H_mlp, dev, seed=21)
        a_q, a_s = fused_row_quant_int8(x)
        q_g, s_g, fc_sv = fused_int8_splitk_v5(
            a_q, w_fc_q, a_s, w_fc_s, epilogue="cfc_gelu_g128", save_fc=save_fc, out_quant="int8"
        )
        y_v5 = fused_int8_splitk_v5(q_g, w_pr_q, s_g, w_pr_s, g128_in=True, res=res, gate=gate, seq_len=M)

        q_g_r, s_g_r, fc_sv_r = fused_int8_splitk_v5(
            a_q, w_fc_q, a_s, w_fc_s, epilogue="cfc_gelu_g128", save_fc=save_fc, out_quant="int8", force_reference=True
        )
        y_ref = fused_int8_splitk_v5(
            q_g_r, w_pr_q, s_g_r, w_pr_s, g128_in=True, res=res, gate=gate, seq_len=M, force_reference=True
        )
        assert _cos(y_v5, y_ref) >= 0.9998

        # Backward chain: c_proj_bwd (adjoint) -> GELU' + w_fc_s + g128 INT8 -> c_fc_bwd (adjoint, g128_in)
        dy_q, dy_s = fused_mul_gate_quant_v3(dy, gate, quant="int8", w_scale=w_pr_s)
        q_dfc, s_dfc = fused_int8_splitk_v5(
            dy_q,
            w_pr_q,
            dy_s,
            adjoint=True,
            epilogue="cproj_bwd_gelu_g128",
            fc_saved=fc_sv,
            fc_is_int8_fixed=(save_fc == "int8_fixed"),
            w_scale_next=w_fc_s,
            out_quant="int8",
        )
        dx_v5 = fused_int8_splitk_v5(q_dfc, w_fc_q, s_dfc, adjoint=True, g128_in=True)

        q_dfc_r, s_dfc_r = fused_int8_splitk_v5(
            dy_q,
            w_pr_q,
            dy_s,
            adjoint=True,
            epilogue="cproj_bwd_gelu_g128",
            fc_saved=fc_sv_r,
            fc_is_int8_fixed=(save_fc == "int8_fixed"),
            w_scale_next=w_fc_s,
            out_quant="int8",
            force_reference=True,
        )
        dx_ref = fused_int8_splitk_v5(q_dfc_r, w_fc_q, s_dfc_r, adjoint=True, g128_in=True, force_reference=True)
        assert _cos(dx_v5, dx_ref) >= 0.9995

    elif kind == "fp8":
        w_fc_q, w_fc_s = _make_fp8_weights(H_mlp, C, dev, seed=20)
        w_pr_q, w_pr_s = _make_fp8_weights(C, H_mlp, dev, seed=21)
        a_q, a_s = fused_row_quant_fp8(x)
        q_g, s_g, fc_sv = fused_fp8_splitk_v5(
            a_q, w_fc_q, a_s, w_fc_s, epilogue="cfc_gelu_g128", save_fc=save_fc, out_quant="fp8"
        )
        y_v5 = fused_fp8_splitk_v5(q_g, w_pr_q, s_g, w_pr_s, g128_in=True, res=res, gate=gate, seq_len=M)

        q_g_r, s_g_r, fc_sv_r = fused_fp8_splitk_v5(
            a_q, w_fc_q, a_s, w_fc_s, epilogue="cfc_gelu_g128", save_fc=save_fc, out_quant="fp8", force_reference=True
        )
        y_ref = fused_fp8_splitk_v5(
            q_g_r, w_pr_q, s_g_r, w_pr_s, g128_in=True, res=res, gate=gate, seq_len=M, force_reference=True
        )
        assert _cos(y_v5, y_ref) >= 0.9998

        dy_q, dy_s = fused_mul_gate_quant_v3(dy, gate, quant="fp8", w_scale=w_pr_s)
        q_dfc, s_dfc = fused_fp8_splitk_v5(
            dy_q,
            w_pr_q,
            dy_s,
            adjoint=True,
            epilogue="cproj_bwd_gelu_g128",
            fc_saved=fc_sv,
            fc_is_int8_fixed=(save_fc == "int8_fixed"),
            w_scale_next=w_fc_s,
            out_quant="fp8",
        )
        dx_v5 = fused_fp8_splitk_v5(q_dfc, w_fc_q, s_dfc, adjoint=True, g128_in=True)
        q_dfc_r, s_dfc_r = fused_fp8_splitk_v5(
            dy_q,
            w_pr_q,
            dy_s,
            adjoint=True,
            epilogue="cproj_bwd_gelu_g128",
            fc_saved=fc_sv_r,
            fc_is_int8_fixed=(save_fc == "int8_fixed"),
            w_scale_next=w_fc_s,
            out_quant="fp8",
            force_reference=True,
        )
        dx_ref = fused_fp8_splitk_v5(q_dfc_r, w_fc_q, s_dfc_r, adjoint=True, g128_in=True, force_reference=True)
        assert _cos(dx_v5, dx_ref) >= 0.9995

    elif kind == "w4a8":
        wp_fc, ws_fc = _make_w4_signed_weights(H_mlp, C, 128, dev, seed=20)
        wp_pr, ws_pr = _make_w4_signed_weights(C, H_mlp, 128, dev, seed=21)
        a_q, a_s = fused_row_quant_int8(x)
        q_g, s_g, fc_sv = fused_w4a8_splitk_v5(
            a_q, wp_fc, a_s, ws_fc, epilogue="cfc_gelu_g128", save_fc=save_fc, out_quant="int8"
        )
        y_v5 = fused_w4a8_splitk_v5(q_g, wp_pr, s_g, ws_pr, g128_in=True, res=res, gate=gate, seq_len=M)

        q_g_r, s_g_r, _ = fused_w4a8_splitk_v5(
            a_q, wp_fc, a_s, ws_fc, epilogue="cfc_gelu_g128", save_fc=save_fc, out_quant="int8", force_reference=True
        )
        y_ref = fused_w4a8_splitk_v5(
            q_g_r, wp_pr, s_g_r, ws_pr, g128_in=True, res=res, gate=gate, seq_len=M, force_reference=True
        )
        assert _cos(y_v5, y_ref) >= 0.9998

    else:
        wp_fc, ws_fc_ng, ws_fc_gn, gs_fc = _make_nvfp4_weights(H_mlp, C, dev, seed=20)
        wp_pr, ws_pr_ng, ws_pr_gn, gs_pr = _make_nvfp4_weights(C, H_mlp, dev, seed=21)
        # Direct FP16 GELU output for zero-quant NVFP4 chain!
        g_fp, _, fc_sv = fused_nvfp4_f16_splitk_v5(
            x, wp_fc, ws_fc_gn, gs_fc, epilogue="cfc_gelu_g128", save_fc=save_fc, out_quant="bf16"
        )
        y_v5 = fused_nvfp4_f16_splitk_v5(g_fp, wp_pr, ws_pr_gn, gs_pr, res=res, gate=gate, seq_len=M)
        g_fp_r, _, fc_sv_r = fused_nvfp4_f16_splitk_v5(
            x, wp_fc, ws_fc_gn, gs_fc, epilogue="cfc_gelu_g128", save_fc=save_fc, out_quant="bf16", force_reference=True
        )
        y_ref = fused_nvfp4_f16_splitk_v5(
            g_fp_r, wp_pr, ws_pr_gn, gs_pr, res=res, gate=gate, seq_len=M, force_reference=True
        )
        assert _cos(y_v5, y_ref) >= 0.9998

        # Backward chain: c_proj_bwd (adjoint) -> GELU' -> direct BF16 -> c_fc_bwd (adjoint)!
        dfc, _ = fused_nvfp4_f16_splitk_v5(
            (dy * gate.squeeze(0)).bfloat16(),
            wp_pr,
            ws_pr_ng,
            gs_pr,
            adjoint=True,
            epilogue="cproj_bwd_gelu_g128",
            fc_saved=fc_sv,
            fc_is_int8_fixed=(save_fc == "int8_fixed"),
            out_quant="bf16",
        )
        dx_v5 = fused_nvfp4_f16_splitk_v5(dfc, wp_fc, ws_fc_ng, gs_fc, adjoint=True)

        dfc_r, _ = fused_nvfp4_f16_splitk_v5(
            (dy * gate.squeeze(0)).bfloat16(),
            wp_pr,
            ws_pr_ng,
            gs_pr,
            adjoint=True,
            epilogue="cproj_bwd_gelu_g128",
            fc_saved=fc_sv_r,
            fc_is_int8_fixed=(save_fc == "int8_fixed"),
            out_quant="bf16",
            force_reference=True,
        )
        dx_ref = fused_nvfp4_f16_splitk_v5(dfc_r, wp_fc, ws_fc_ng, gs_fc, adjoint=True, force_reference=True)
        assert _cos(dx_v5, dx_ref) >= 0.9995


# =============================================================================
# 3. Fused GraphedLatentOptStep Helpers (Shell + Adam, SmallCNN Gather/Scatter)
# =============================================================================


@CUDA_ONLY
@pytest.mark.parametrize("shape", [(1, 126, 128), (126, 128), (2, 200, 128)])
@pytest.mark.parametrize("project_after", [True, False])
@pytest.mark.parametrize("step_dtype", [torch.int32, torch.int64, torch.float32])
def test_shell_project_and_bwd_adam_exact_parity(shape, project_after, step_dtype):
    dev = torch.device("cuda")
    torch.manual_seed(55)
    D = shape[-1]
    radius = math.sqrt(D)
    lr, beta1, beta2, eps = 0.02, 0.9, 0.999, 1e-8

    z_init = torch.randn(shape, device=dev, dtype=torch.float32)
    # Include an edge-case near-zero row
    z_init.reshape(-1, D)[0].zero_()

    # Triton state
    z_t = z_init.clone()
    m_t = torch.zeros_like(z_t)
    v_t = torch.zeros_like(z_t)
    step_t = torch.zeros((1,), device=dev, dtype=step_dtype)

    # PyTorch autograd + Adam reference
    z_ref = torch.nn.Parameter(z_init.clone())
    opt = torch.optim.Adam([z_ref], lr=lr, betas=(beta1, beta2), eps=eps)

    for s in range(5):
        g = torch.randn(shape, device=dev, dtype=torch.bfloat16)

        # Reference fwd + bwd + Adam + optional re-project
        opt.zero_grad(set_to_none=True)
        norm = z_ref.norm(p=2, dim=-1, keepdim=True)
        denom = norm.clamp_min(1e-12)
        z_proj_ref_f32 = radius * (z_ref / denom)
        z_proj_ref = z_proj_ref_f32.to(torch.bfloat16)
        (z_proj_ref_f32 * g.float()).sum().backward()
        opt.step()
        if project_after:
            with torch.no_grad():
                z_ref.data.copy_(radius * F.normalize(z_ref.data, dim=-1))

        # Triton fused fwd (verify FP32 < 1e-5 and BF16 within 1 BF16 ULP) + fused bwd/Adam
        z_proj_f32_t, _ = fused_shell_project_fwd(z_t, radius, out_dtype=torch.float32)
        assert (z_proj_f32_t - z_proj_ref_f32.detach()).abs().max().item() < 1e-5

        z_proj_t, inv_n_t = fused_shell_project_fwd(z_t, radius, out_dtype=torch.bfloat16)
        assert _cos(z_proj_t, z_proj_ref.detach()) >= 0.99999
        assert (z_proj_t.float() - z_proj_ref.detach().float()).abs().max().item() <= 0.032

        z_next_bf16 = fused_shell_bwd_and_adam_step(
            g,
            z_t,
            inv_n_t,
            m_t,
            v_t,
            step_t,
            lr=lr,
            beta1=beta1,
            beta2=beta2,
            eps=eps,
            radius=radius,
            project_after=project_after,
        )
        assert int(step_t.item()) == s + 1
        assert (z_t - z_ref.detach()).abs().max().item() < 1e-4
        assert _cos(z_next_bf16, z_ref.detach().to(torch.bfloat16)) >= 0.99999


@CUDA_ONLY
@pytest.mark.parametrize("with_affine", [True, False])
def test_smallcnn_gather_and_scatter_exact_parity(with_affine):
    dev = torch.device("cuda")
    torch.manual_seed(77)
    n_tokens, token_dim = 126, 256
    num_elements = n_tokens * token_dim
    n_params = 14666

    pred = torch.randn((n_tokens, token_dim), device=dev, dtype=torch.bfloat16)
    # Include both unique and a few duplicate indices to verify exact atomic_add scatter
    idx = torch.randint(0, num_elements, (n_params,), device=dev, dtype=torch.long)
    std_vec = torch.randn((n_params,), device=dev, dtype=torch.float32) * 0.2 + 1.0 if with_affine else None
    mean_vec = torch.randn((n_params,), device=dev, dtype=torch.float32) * 0.1 if with_affine else None

    # PyTorch autograd reference
    pred_ref = pred.float().detach().requires_grad_(True)
    w_ref = pred_ref.reshape(-1).index_select(0, idx)
    if std_vec is not None:
        w_ref = w_ref * std_vec
    if mean_vec is not None:
        w_ref = w_ref + mean_vec

    w_t = fused_smallcnn_gather_weights(pred, idx, std_vec, mean_vec)
    assert (w_t - w_ref.detach()).abs().max().item() < 1e-5

    grad_w = torch.randn((n_params,), device=dev, dtype=torch.float32)
    (g_pred_ref,) = torch.autograd.grad(w_ref, pred_ref, grad_w)
    g_pred_t = fused_smallcnn_scatter_grad(grad_w, idx, std_vec, num_elements)
    assert (g_pred_t - g_pred_ref.reshape(-1)).abs().max().item() < 1e-4


# =============================================================================
# 4. CUDA Graph Capture & Multi-Replay Tests
# =============================================================================


@CUDA_ONLY
def test_cuda_graph_capture_and_replay_all_v5_kernels():
    dev = torch.device("cuda")
    torch.manual_seed(99)
    B, T, H, D = 1, 126, 24, 128
    M, C = B * T, H * D
    H_mlp = 4 * C

    x_static = torch.randn((M, C), device=dev, dtype=torch.bfloat16)
    qw = torch.randn((D,), device=dev, dtype=torch.bfloat16)
    kw = torch.randn((D,), device=dev, dtype=torch.bfloat16)

    # Weights
    w_ca_i8, s_ca_i8 = _make_int8_weights(3 * C, C, dev, seed=101)
    w_fc_w4, s_fc_w4 = _make_w4_signed_weights(H_mlp, C, 128, dev, seed=102)
    w_pr_w4, s_pr_w4 = _make_w4_signed_weights(C, H_mlp, 128, dev, seed=103)
    wp_nv, ws_nv_ng, ws_nv_gn, gs_nv = _make_nvfp4_weights(C, C, dev, seed=104)

    # Shell + Adam + Gather/Scatter static state
    z_f32 = torch.randn((1, 126, 128), device=dev, dtype=torch.float32)
    m_f32 = torch.zeros_like(z_f32)
    v_f32 = torch.zeros_like(z_f32)
    step_i32 = torch.zeros((1,), device=dev, dtype=torch.int32)
    dz_in = torch.randn_like(z_f32, dtype=torch.bfloat16)
    idx = torch.randint(0, 126 * 256, (14666,), device=dev, dtype=torch.long)
    std_v = torch.ones((14666,), device=dev, dtype=torch.float32)
    mean_v = torch.zeros((14666,), device=dev, dtype=torch.float32)
    pred_tok = torch.randn((126, 256), device=dev, dtype=torch.bfloat16)
    grad_w = torch.randn((14666,), device=dev, dtype=torch.float32)

    def _body():
        aq, as_ = fused_row_quant_int8(x_static)
        q, k, v, qr, kr = fused_int8_splitk_v5(
            aq, w_ca_i8, as_, s_ca_i8, epilogue="c_attn_qk", q_norm_w=qw, k_norm_w=kw, B=B, H=H, save_rstd=True
        )
        qg, sg, fc_sv = fused_w4a8_splitk_v5(
            aq, w_fc_w4, as_, s_fc_w4, epilogue="cfc_gelu_g128", save_fc="int8_fixed", out_quant="int8"
        )
        y_mlp = fused_w4a8_splitk_v5(qg, w_pr_w4, sg, s_pr_w4, g128_in=True, res=x_static, seq_len=T)
        y_nv = fused_nvfp4_f16_splitk_v5(y_mlp, wp_nv, ws_nv_gn, gs_nv, adjoint=False)
        dx_nv = fused_nvfp4_f16_splitk_v5(y_nv, wp_nv, ws_nv_ng, gs_nv, adjoint=True)

        zp, invn = fused_shell_project_fwd(z_f32, math.sqrt(128.0))
        z_next = fused_shell_bwd_and_adam_step(
            dz_in, z_f32, invn, m_f32, v_f32, step_i32, lr=0.02, radius=math.sqrt(128.0), project_after=True
        )
        w_flat = fused_smallcnn_gather_weights(pred_tok, idx, std_v, mean_v)
        g_tok = fused_smallcnn_scatter_grad(grad_w, idx, std_v, 126 * 256)
        return q, dx_nv, zp, z_next, w_flat, g_tok

    # Warmup autotuners outside capture
    _ = _body()
    torch.cuda.synchronize()

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        _ = _body()
    torch.cuda.current_stream().wait_stream(s)

    # Reset Adam state before capture
    z_saved = z_f32.clone()
    m_f32.zero_()
    v_f32.zero_()
    step_i32.zero_()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        outs = _body()
    torch.cuda.synchronize()

    # Reset state and replay 3 times
    z_f32.copy_(z_saved)
    m_f32.zero_()
    v_f32.zero_()
    step_i32.zero_()
    for step_idx in range(1, 4):
        x_static.normal_()
        g.replay()
        torch.cuda.synchronize()
        assert int(step_i32.item()) == step_idx
        for t in outs:
            assert torch.isfinite(t).all()


# =============================================================================
# 5. CUDA-Graphed Microbenchmark (M=126 theta-3B shapes & 1-block fwd+bwd)
# =============================================================================


def _bench_graphed_us(fn: Callable[[], object], warmup: int = 10, iters: int = 200) -> float:
    """Capture ``fn`` inside a CUDA Graph and measure median GPU microseconds per replay."""
    for _ in range(3):
        fn()
    torch.cuda.synchronize()

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            fn()
    torch.cuda.current_stream().wait_stream(s)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        _ = fn()
    torch.cuda.synchronize()

    for _ in range(warmup):
        g.replay()
    torch.cuda.synchronize()

    # Take minimum across 5 chunks to reject transient GPU contention from sibling jobs
    chunks = 5
    per_chunk = max(iters // chunks, 10)
    best_us = float("inf")
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(chunks):
        start.record()
        for _ in range(per_chunk):
            g.replay()
        end.record()
        torch.cuda.synchronize()
        best_us = min(best_us, (start.elapsed_time(end) * 1000.0) / per_chunk)
    return best_us


def run_microbenchmarks() -> None:
    assert torch.cuda.is_available(), "CUDA required for microbenchmarks"
    dev = torch.device("cuda")
    name = torch.cuda.get_device_name(0)
    cc = _get_cc(dev)
    print(f"=== theta-kernels v5 Small-M CUDA-Graphed Microbenchmark ({name}, SM {cc[0]}.{cc[1]}) ===", flush=True)
    # Warm up GPU boost clocks before measuring
    _wu = torch.randn((4096, 4096), device=dev, dtype=torch.bfloat16)
    for _ in range(30):
        _ = _wu @ _wu
    del _wu
    torch.cuda.synchronize()

    M = 126
    shapes = [
        ("c_attn   3072->9216", 9216, 3072),
        ("c_proj   3072->3072", 3072, 3072),
        ("c_fc     3072->12288", 12288, 3072),
        ("mlp_proj 12288->3072", 3072, 12288),
    ]

    print("\n--- Per-Linear CUDA-Graphed Latency (us) & Effective Weight Bandwidth (GB/s) at M=126 ---", flush=True)
    header = (
        f"{'Shape':<22} | {'INT8 v4->v5':<17} | {'FP8 v4->v5':<17} | "
        f"{'W4A8 v4->v5':<17} | {'W4A16 v5':<12} | {'NVFP4 v4->v5(bf16/f16)':<26}"
    )
    print(header, flush=True)
    print("-" * len(header), flush=True)

    tot = {k: 0.0 for k in ("i8_v4", "i8_v5", "f8_v4", "f8_v5", "w4_v4", "w4_v5", "w416_v5", "nv_v4", "nv_v5_bf", "nv_v5_f16")}
    for idx_s, (label, N, K) in enumerate(shapes, 1):
        x_bf = torch.randn((M, K), device=dev, dtype=torch.bfloat16)
        x_f16 = x_bf.half()
        ai8, sai8 = fused_row_quant_int8(x_bf)
        af8, saf8 = fused_row_quant_fp8(x_bf)
        wi8, wsi8 = _make_int8_weights(N, K, dev, seed=idx_s)
        wf8, wsf8 = _make_fp8_weights(N, K, dev, seed=idx_s, qmax=SM89_F16ACC_WEIGHT_MAX)
        wp4, ws4 = _make_w4_signed_weights(N, K, 128, dev, seed=idx_s)
        wpn, wsn_ng, wsn_gn, gsn = _make_nvfp4_weights(N, K, dev, seed=idx_s)

        t_i8_v4 = _bench_graphed_us(lambda: fused_int8_splitk_l2_matmul(ai8, wi8, sai8, wsi8))
        t_i8_v5 = _bench_graphed_us(lambda: fused_int8_splitk_v5(ai8, wi8, sai8, wsi8))
        t_f8_v4 = _bench_graphed_us(lambda: fused_fp8_splitk_l2_matmul(af8, wf8, saf8, wsf8, use_f16_accum=False))
        t_f8_v5 = _bench_graphed_us(lambda: fused_fp8_splitk_v5(af8, wf8, saf8, wsf8, use_f16_accum=False))
        t_w4_v4 = _bench_graphed_us(lambda: fused_w4a8_coalesced_splitk_l2_matmul(ai8, wp4, sai8, ws4, group_size=128))
        t_w4_v5 = _bench_graphed_us(lambda: fused_w4a8_splitk_v5(ai8, wp4, sai8, ws4, group_size=128))
        t_w416_v5 = _bench_graphed_us(lambda: fused_w4a16_f16_splitk_v5(x_f16, wp4, ws4, group_size=128))
        t_nv_v4 = _bench_graphed_us(lambda: fused_nvfp4_fp8_splitk_l2_matmul(ai8, wpn, sai8, wsn_gn, gsn, adjoint=False))
        t_nv_v5_bf = _bench_graphed_us(lambda: fused_nvfp4_f16_splitk_v5(x_bf, wpn, wsn_ng, gsn, adjoint=False))
        t_nv_v5_f16 = _bench_graphed_us(lambda: fused_nvfp4_f16_splitk_v5(x_f16, wpn, wsn_ng, gsn, adjoint=False))

        bytes_8 = N * K * 1.0
        bytes_4 = N * K * 0.53125
        bytes_nv = N * K * 0.5625
        print(
            f"{label:<22} | {t_i8_v4:5.1f}->{t_i8_v5:5.1f} ({bytes_8/t_i8_v5/1e3:3.0f})"
            f" | {t_f8_v4:5.1f}->{t_f8_v5:5.1f} ({bytes_8/t_f8_v5/1e3:3.0f})"
            f" | {t_w4_v4:5.1f}->{t_w4_v5:5.1f} ({bytes_4/t_w4_v5/1e3:3.0f})"
            f" | {t_w416_v5:5.1f} ({bytes_4/t_w416_v5/1e3:3.0f})"
            f" | {t_nv_v4:5.1f}->{t_nv_v5_bf:5.1f}/{t_nv_v5_f16:5.1f} ({bytes_nv/t_nv_v5_f16/1e3:3.0f})",
            flush=True,
        )
        tot["i8_v4"] += t_i8_v4
        tot["i8_v5"] += t_i8_v5
        tot["f8_v4"] += t_f8_v4
        tot["f8_v5"] += t_f8_v5
        tot["w4_v4"] += t_w4_v4
        tot["w4_v5"] += t_w4_v5
        tot["w416_v5"] += t_w416_v5
        tot["nv_v4"] += t_nv_v4
        tot["nv_v5_bf"] += t_nv_v5_bf
        tot["nv_v5_f16"] += t_nv_v5_f16
        print(f"progress {idx_s}/{len(shapes)} linear_fwd_bench {label}", flush=True)

    print(
        f"SUM 4 fwd linears (us): INT8 {tot['i8_v4']:.1f}->{tot['i8_v5']:.1f} | "
        f"FP8 {tot['f8_v4']:.1f}->{tot['f8_v5']:.1f} | "
        f"W4A8 {tot['w4_v4']:.1f}->{tot['w4_v5']:.1f} | W4A16 {tot['w416_v5']:.1f} | "
        f"NVFP4 {tot['nv_v4']:.1f}->{tot['nv_v5_bf']:.1f}(bf16)/{tot['nv_v5_f16']:.1f}(fp16)",
        flush=True,
    )

    # Adjoint NVFP4 & INT8/FP8 backward shapes
    print("\n--- Adjoint (Zero-W^T) Backward Linears at M=126 (us, GB/s) ---", flush=True)
    adj_shapes = [
        ("c_attn_bwd 9216->3072", 3072, 9216),
        ("c_proj_bwd 3072->3072", 3072, 3072),
        ("c_fc_bwd  12288->3072", 3072, 12288),
        ("mproj_bwd 3072->12288", 12288, 3072),
    ]
    for idx_a, (label, N, K) in enumerate(adj_shapes, 1):
        dy_bf = torch.randn((M, K), device=dev, dtype=torch.bfloat16)
        dy_f16 = dy_bf.half()
        ai8, sai8 = fused_row_quant_int8(dy_bf)
        af8, saf8 = fused_row_quant_fp8(dy_bf)
        wi8, _ = _make_int8_weights(K, N, dev, seed=10 + idx_a)
        wf8, _ = _make_fp8_weights(K, N, dev, seed=10 + idx_a, qmax=SM89_F16ACC_WEIGHT_MAX)
        wpn, wsn_ng, _, gsn = _make_nvfp4_weights(K, N, dev, seed=10 + idx_a)

        t_i8_v4 = _bench_graphed_us(lambda: fused_adjoint_int8_splitk_l2_matmul(ai8, wi8, sai8))
        t_i8_v5 = _bench_graphed_us(lambda: fused_int8_splitk_v5(ai8, wi8, sai8, adjoint=True))
        t_f8_v4 = _bench_graphed_us(lambda: fused_adjoint_fp8_splitk_l2_matmul(af8, wf8, saf8, use_f16_accum=False))
        t_f8_v5 = _bench_graphed_us(lambda: fused_fp8_splitk_v5(af8, wf8, saf8, adjoint=True, use_f16_accum=False))
        t_nv_v4 = _bench_graphed_us(lambda: fused_nvfp4_fp8_splitk_l2_matmul(ai8, wpn, sai8, wsn_ng, gsn, adjoint=True))
        t_nv_v5_bf = _bench_graphed_us(lambda: fused_nvfp4_f16_splitk_v5(dy_bf, wpn, wsn_ng, gsn, adjoint=True))
        t_nv_v5_f16 = _bench_graphed_us(lambda: fused_nvfp4_f16_splitk_v5(dy_f16, wpn, wsn_ng, gsn, adjoint=True))
        bytes_nv = N * K * 0.5625
        print(
            f"{label:<22} | INT8 {t_i8_v4:5.1f}->{t_i8_v5:5.1f} | FP8 {t_f8_v4:5.1f}->{t_f8_v5:5.1f} | "
            f"NVFP4 {t_nv_v4:5.1f}->{t_nv_v5_bf:5.1f}/{t_nv_v5_f16:5.1f} ({bytes_nv/t_nv_v5_f16/1e3:3.0f} GB/s)",
            flush=True,
        )

    # Full 1-block fused M=126 fwd+bwd timing (comparing v4 vs v5)
    print("\n--- 1-Block Fused M=126 Fwd+Bwd (theta-3B: B=1, T=126, C=3072, H=24, D=128) ---", flush=True)
    B, T, C, H, D = 1, 126, 3072, 24, 128
    H_mlp = 4 * C
    x = torch.randn((B, T, C), device=dev, dtype=torch.bfloat16)
    dy_out = torch.randn((B, T, C), device=dev, dtype=torch.bfloat16)
    qw = torch.randn((D,), device=dev, dtype=torch.bfloat16)
    kw = torch.randn((D,), device=dev, dtype=torch.bfloat16)
    ln1_w = torch.randn((C,), device=dev, dtype=torch.bfloat16)
    ln2_w = torch.randn((C,), device=dev, dtype=torch.bfloat16)
    sh1 = torch.randn((1, 1, C), device=dev, dtype=torch.bfloat16)
    sc1 = torch.randn((1, 1, C), device=dev, dtype=torch.bfloat16)
    g1 = torch.randn((1, 1, C), device=dev, dtype=torch.bfloat16)
    sh2 = torch.randn((1, 1, C), device=dev, dtype=torch.bfloat16)
    sc2 = torch.randn((1, 1, C), device=dev, dtype=torch.bfloat16)
    g2 = torch.randn((1, 1, C), device=dev, dtype=torch.bfloat16)

    for mode in ("int8", "fp8", "w4a8", "nvfp4"):
        if mode == "int8":
            w_ca, s_ca = _make_int8_weights(3 * C, C, dev, seed=30)
            w_ap, s_ap = _make_int8_weights(C, C, dev, seed=31)
            w_fc, s_fc = _make_int8_weights(H_mlp, C, dev, seed=32)
            w_mp, s_mp = _make_int8_weights(C, H_mlp, dev, seed=33)

            def _blk_v4():
                q1, s1, m1, r1 = fused_ln_adaln_quant(x, weight=ln1_w, shift=sh1, scale=sc1, quant="int8", save_stats=True)
                qkv = fused_int8_splitk_l2_matmul(q1.view(M, C), w_ca, s1.view(M), s_ca).view(B, T, 3 * C)
                q, k, v, qr, kr = fused_qkv_qk_rmsnorm(qkv, qw, kw, H, save_rstd=True)
                ao, lse, cq, ck, mq, mk, rs, ro, _ = torch.ops.aten._scaled_dot_product_flash_attention(q, k, v, 0.0, False, False)
                qa, sa = fused_transpose_row_quant(ao, quant="int8")
                xm = fused_int8_splitk_l2_matmul(qa.view(M, C), w_ap, sa.view(M), s_ap, res=x, gate=g1, seq_len=T).view(B, T, C)
                q2, s2, m2, r2 = fused_ln_adaln_quant(xm, weight=ln2_w, shift=sh2, scale=sc2, quant="int8", save_stats=True)
                fc = fused_int8_splitk_l2_matmul(q2.view(M, C), w_fc, s2.view(M), s_fc).view(B, T, H_mlp)
                qg, sg, fcs = fused_gelu_quant_save_fp8(fc, quant="int8")
                xo = fused_int8_splitk_l2_matmul(qg.view(M, H_mlp), w_mp, sg.view(M), s_mp, res=xm, gate=g2, seq_len=T).view(B, T, C)
                # bwd
                qdm, sdm = fused_mul_gate_quant_v3(dy_out, g2, quant="int8", w_scale=s_mp)
                dg = fused_adjoint_int8_splitk_l2_matmul(qdm.view(M, C), w_mp, sdm.view(M)).view(B, T, H_mlp)
                qdfc, sdfc = fused_gelu_bwd_quant_v3(dg, fcs, quant="int8", w_scale=s_fc)
                dh2 = fused_adjoint_int8_splitk_l2_matmul(qdfc.view(M, H_mlp), w_fc, sdfc.view(M)).view(B, T, C)
                dxm, qda, sda = fused_adaln_ln_bwd_add_mul_gate_quant(
                    dh2, xm, m2, r2, weight=ln2_w, scale=sc2, dx_res=dy_out, next_gate=g1, next_w_scale=s_ap, quant="int8"
                )
                da_bhtd = fused_adjoint_int8_splitk_l2_matmul(qda.view(M, C), w_ap, sda.view(M), out_bhtd=(B, H, T, D))
                dq, dk, dv = torch.ops.aten._scaled_dot_product_flash_attention_backward(
                    da_bhtd, q, k, v, ao, lse, cq, ck, mq, mk, 0.0, False, rs, ro
                )
                qdqkv, sdqkv = fused_qk_rmsnorm_bwd_dqkv_quant_from_qk(dq, dk, dv, q, k, qw, kw, qr, kr, quant="int8", w_scale=s_ca)
                dh1 = fused_adjoint_int8_splitk_l2_matmul(qdqkv.view(M, 3 * C), w_ca, sdqkv.view(M)).view(B, T, C)
                dx = fused_adaln_ln_bwd_add(dh1, x, m1, r1, weight=ln1_w, scale=sc1, dx_res=dxm)
                return xo, dx

            def _blk_v5():
                q1, s1, m1, r1 = fused_ln_adaln_quant(x, weight=ln1_w, shift=sh1, scale=sc1, quant="int8", save_stats=True)
                q, k, v, qr, kr = fused_int8_splitk_v5(
                    q1.view(M, C), w_ca, s1.view(M), s_ca, epilogue="c_attn_qk", q_norm_w=qw, k_norm_w=kw, B=B, H=H, save_rstd=True
                )
                ao, lse, cq, ck, mq, mk, rs, ro, _ = torch.ops.aten._scaled_dot_product_flash_attention(q, k, v, 0.0, False, False)
                qa, sa = fused_transpose_row_quant(ao, quant="int8")
                xm = fused_int8_splitk_v5(qa.view(M, C), w_ap, sa.view(M), s_ap, res=x, gate=g1, seq_len=T).view(B, T, C)
                q2, s2, m2, r2 = fused_ln_adaln_quant(xm, weight=ln2_w, shift=sh2, scale=sc2, quant="int8", save_stats=True)
                qg, sg, fcs = fused_int8_splitk_v5(
                    q2.view(M, C), w_fc, s2.view(M), s_fc, epilogue="cfc_gelu_g128", save_fc="fp8", out_quant="int8"
                )
                xo = fused_int8_splitk_v5(qg, w_mp, sg, s_mp, g128_in=True, res=xm, gate=g2, seq_len=T).view(B, T, C)
                # bwd
                qdm, sdm = fused_mul_gate_quant_v3(dy_out, g2, quant="int8", w_scale=s_mp)
                qdfc, sdfc = fused_int8_splitk_v5(
                    qdm.view(M, C), w_mp, sdm.view(M), adjoint=True, epilogue="cproj_bwd_gelu_g128",
                    fc_saved=fcs, w_scale_next=s_fc, out_quant="int8"
                )
                dh2 = fused_int8_splitk_v5(qdfc, w_fc, sdfc, adjoint=True, g128_in=True).view(B, T, C)
                dxm, qda, sda = fused_adaln_ln_bwd_add_mul_gate_quant(
                    dh2, xm, m2, r2, weight=ln2_w, scale=sc2, dx_res=dy_out, next_gate=g1, next_w_scale=s_ap, quant="int8"
                )
                da_bhtd = fused_int8_splitk_v5(qda.view(M, C), w_ap, sda.view(M), adjoint=True, out_bhtd=(B, H, T, D))
                dq, dk, dv = torch.ops.aten._scaled_dot_product_flash_attention_backward(
                    da_bhtd, q, k, v, ao, lse, cq, ck, mq, mk, 0.0, False, rs, ro
                )
                qdqkv, sdqkv = fused_qk_rmsnorm_bwd_dqkv_quant_from_qk(dq, dk, dv, q, k, qw, kw, qr, kr, quant="int8", w_scale=s_ca)
                dh1 = fused_int8_splitk_v5(qdqkv.view(M, 3 * C), w_ca, sdqkv.view(M), adjoint=True).view(B, T, C)
                dx = fused_adaln_ln_bwd_add(dh1, x, m1, r1, weight=ln1_w, scale=sc1, dx_res=dxm)
                return xo, dx

        elif mode == "fp8":
            w_ca, s_ca = _make_fp8_weights(3 * C, C, dev, seed=30, qmax=SM89_F16ACC_WEIGHT_MAX)
            w_ap, s_ap = _make_fp8_weights(C, C, dev, seed=31, qmax=SM89_F16ACC_WEIGHT_MAX)
            w_fc, s_fc = _make_fp8_weights(H_mlp, C, dev, seed=32, qmax=SM89_F16ACC_WEIGHT_MAX)
            w_mp, s_mp = _make_fp8_weights(C, H_mlp, dev, seed=33, qmax=SM89_F16ACC_WEIGHT_MAX)

            def _blk_v4():
                q1, s1, m1, r1 = fused_ln_adaln_quant(x, weight=ln1_w, shift=sh1, scale=sc1, quant="fp8", save_stats=True)
                qkv = fused_fp8_splitk_l2_matmul(q1.view(M, C), w_ca, s1.view(M), s_ca).view(B, T, 3 * C)
                q, k, v, qr, kr = fused_qkv_qk_rmsnorm(qkv, qw, kw, H, save_rstd=True)
                ao, lse, cq, ck, mq, mk, rs, ro, _ = torch.ops.aten._scaled_dot_product_flash_attention(q, k, v, 0.0, False, False)
                qa, sa = fused_transpose_row_quant(ao, quant="fp8")
                xm = fused_fp8_splitk_l2_matmul(qa.view(M, C), w_ap, sa.view(M), s_ap, res=x, gate=g1, seq_len=T).view(B, T, C)
                q2, s2, m2, r2 = fused_ln_adaln_quant(xm, weight=ln2_w, shift=sh2, scale=sc2, quant="fp8", save_stats=True)
                fc = fused_fp8_splitk_l2_matmul(q2.view(M, C), w_fc, s2.view(M), s_fc).view(B, T, H_mlp)
                qg, sg, fcs = fused_gelu_quant_save_fp8(fc, quant="fp8")
                xo = fused_fp8_splitk_l2_matmul(qg.view(M, H_mlp), w_mp, sg.view(M), s_mp, res=xm, gate=g2, seq_len=T).view(B, T, C)
                qdm, sdm = fused_mul_gate_quant_v3(dy_out, g2, quant="fp8", w_scale=s_mp)
                dg = fused_adjoint_fp8_splitk_l2_matmul(qdm.view(M, C), w_mp, sdm.view(M)).view(B, T, H_mlp)
                qdfc, sdfc = fused_gelu_bwd_quant_v3(dg, fcs, quant="fp8", w_scale=s_fc)
                dh2 = fused_adjoint_fp8_splitk_l2_matmul(qdfc.view(M, H_mlp), w_fc, sdfc.view(M)).view(B, T, C)
                dxm, qda, sda = fused_adaln_ln_bwd_add_mul_gate_quant(
                    dh2, xm, m2, r2, weight=ln2_w, scale=sc2, dx_res=dy_out, next_gate=g1, next_w_scale=s_ap, quant="fp8"
                )
                da_bhtd = fused_adjoint_fp8_splitk_l2_matmul(qda.view(M, C), w_ap, sda.view(M), out_bhtd=(B, H, T, D))
                dq, dk, dv = torch.ops.aten._scaled_dot_product_flash_attention_backward(
                    da_bhtd, q, k, v, ao, lse, cq, ck, mq, mk, 0.0, False, rs, ro
                )
                qdqkv, sdqkv = fused_qk_rmsnorm_bwd_dqkv_quant_from_qk(dq, dk, dv, q, k, qw, kw, qr, kr, quant="fp8", w_scale=s_ca)
                dh1 = fused_adjoint_fp8_splitk_l2_matmul(qdqkv.view(M, 3 * C), w_ca, sdqkv.view(M)).view(B, T, C)
                dx = fused_adaln_ln_bwd_add(dh1, x, m1, r1, weight=ln1_w, scale=sc1, dx_res=dxm)
                return xo, dx

            def _blk_v5():
                q1, s1, m1, r1 = fused_ln_adaln_quant(x, weight=ln1_w, shift=sh1, scale=sc1, quant="fp8", save_stats=True)
                q, k, v, qr, kr = fused_fp8_splitk_v5(
                    q1.view(M, C), w_ca, s1.view(M), s_ca, use_f16_accum=False, epilogue="c_attn_qk",
                    q_norm_w=qw, k_norm_w=kw, B=B, H=H, save_rstd=True
                )
                ao, lse, cq, ck, mq, mk, rs, ro, _ = torch.ops.aten._scaled_dot_product_flash_attention(q, k, v, 0.0, False, False)
                qa, sa = fused_transpose_row_quant(ao, quant="fp8")
                xm = fused_fp8_splitk_v5(qa.view(M, C), w_ap, sa.view(M), s_ap, use_f16_accum=False, res=x, gate=g1, seq_len=T).view(B, T, C)
                q2, s2, m2, r2 = fused_ln_adaln_quant(xm, weight=ln2_w, shift=sh2, scale=sc2, quant="fp8", save_stats=True)
                qg, sg, fcs = fused_fp8_splitk_v5(
                    q2.view(M, C), w_fc, s2.view(M), s_fc, use_f16_accum=False, epilogue="cfc_gelu_g128", save_fc="fp8", out_quant="fp8"
                )
                xo = fused_fp8_splitk_v5(qg, w_mp, sg, s_mp, g128_in=True, use_f16_accum=False, res=xm, gate=g2, seq_len=T).view(B, T, C)
                qdm, sdm = fused_mul_gate_quant_v3(dy_out, g2, quant="fp8", w_scale=s_mp)
                qdfc, sdfc = fused_fp8_splitk_v5(
                    qdm.view(M, C), w_mp, sdm.view(M), adjoint=True, use_f16_accum=False,
                    epilogue="cproj_bwd_gelu_g128", fc_saved=fcs, w_scale_next=s_fc, out_quant="fp8"
                )
                dh2 = fused_fp8_splitk_v5(qdfc, w_fc, sdfc, adjoint=True, g128_in=True, use_f16_accum=False).view(B, T, C)
                dxm, qda, sda = fused_adaln_ln_bwd_add_mul_gate_quant(
                    dh2, xm, m2, r2, weight=ln2_w, scale=sc2, dx_res=dy_out, next_gate=g1, next_w_scale=s_ap, quant="fp8"
                )
                da_bhtd = fused_fp8_splitk_v5(qda.view(M, C), w_ap, sda.view(M), adjoint=True, use_f16_accum=False, out_bhtd=(B, H, T, D))
                dq, dk, dv = torch.ops.aten._scaled_dot_product_flash_attention_backward(
                    da_bhtd, q, k, v, ao, lse, cq, ck, mq, mk, 0.0, False, rs, ro
                )
                qdqkv, sdqkv = fused_qk_rmsnorm_bwd_dqkv_quant_from_qk(dq, dk, dv, q, k, qw, kw, qr, kr, quant="fp8", w_scale=s_ca)
                dh1 = fused_fp8_splitk_v5(qdqkv.view(M, 3 * C), w_ca, sdqkv.view(M), adjoint=True, use_f16_accum=False).view(B, T, C)
                dx = fused_adaln_ln_bwd_add(dh1, x, m1, r1, weight=ln1_w, scale=sc1, dx_res=dxm)
                return xo, dx

        elif mode == "w4a8":
            wp_ca, ws_ca = _make_w4_signed_weights(3 * C, C, 128, dev, seed=30)
            wp_ap, ws_ap = _make_w4_signed_weights(C, C, 128, dev, seed=31)
            wp_fc, ws_fc = _make_w4_signed_weights(H_mlp, C, 128, dev, seed=32)
            wp_mp, ws_mp = _make_w4_signed_weights(C, H_mlp, 128, dev, seed=33)
            wt_ca, st_ca = _make_w4_signed_weights(C, 3 * C, 128, dev, seed=40)
            wt_ap, st_ap = _make_w4_signed_weights(C, C, 128, dev, seed=41)
            wt_fc, st_fc = _make_w4_signed_weights(C, H_mlp, 128, dev, seed=42)
            wt_mp, st_mp = _make_w4_signed_weights(H_mlp, C, 128, dev, seed=43)

            def _blk_v4():
                q1, s1, m1, r1 = fused_ln_adaln_quant(x, weight=ln1_w, shift=sh1, scale=sc1, quant="int8", save_stats=True)
                qkv = fused_w4a8_coalesced_splitk_l2_matmul(q1.view(M, C), wp_ca, s1.view(M), ws_ca).view(B, T, 3 * C)
                q, k, v, qr, kr = fused_qkv_qk_rmsnorm(qkv, qw, kw, H, save_rstd=True)
                ao, lse, cq, ck, mq, mk, rs, ro, _ = torch.ops.aten._scaled_dot_product_flash_attention(q, k, v, 0.0, False, False)
                qa, sa = fused_transpose_row_quant(ao, quant="int8")
                xm = fused_w4a8_coalesced_splitk_l2_matmul(qa.view(M, C), wp_ap, sa.view(M), ws_ap, res=x, gate=g1, seq_len=T).view(B, T, C)
                q2, s2, m2, r2 = fused_ln_adaln_quant(xm, weight=ln2_w, shift=sh2, scale=sc2, quant="int8", save_stats=True)
                fc = fused_w4a8_coalesced_splitk_l2_matmul(q2.view(M, C), wp_fc, s2.view(M), ws_fc).view(B, T, H_mlp)
                qg, sg, fcs = fused_gelu_quant_save_fp8(fc, quant="int8")
                xo = fused_w4a8_coalesced_splitk_l2_matmul(qg.view(M, H_mlp), wp_mp, sg.view(M), ws_mp, res=xm, gate=g2, seq_len=T).view(B, T, C)
                qdm, sdm = fused_mul_gate_quant(dy_out, g2, quant="int8")
                dg = fused_w4a8_coalesced_splitk_l2_matmul(qdm.view(M, C), wt_mp, sdm.view(M), st_mp).view(B, T, H_mlp)
                qdfc, sdfc = fused_gelu_bwd_quant_v3(dg, fcs, quant="int8")
                dh2 = fused_w4a8_coalesced_splitk_l2_matmul(qdfc.view(M, H_mlp), wt_fc, sdfc.view(M), st_fc).view(B, T, C)
                dxm, qda, sda = fused_adaln_ln_bwd_add_mul_gate_quant(
                    dh2, xm, m2, r2, weight=ln2_w, scale=sc2, dx_res=dy_out, next_gate=g1, quant="int8"
                )
                da_bhtd = fused_w4a8_coalesced_splitk_l2_matmul(qda.view(M, C), wt_ap, sda.view(M), st_ap, out_bhtd=(B, H, T, D))
                dq, dk, dv = torch.ops.aten._scaled_dot_product_flash_attention_backward(
                    da_bhtd, q, k, v, ao, lse, cq, ck, mq, mk, 0.0, False, rs, ro
                )
                qdqkv, sdqkv = fused_qk_rmsnorm_bwd_dqkv_quant_from_qk(dq, dk, dv, q, k, qw, kw, qr, kr, quant="int8")
                dh1 = fused_w4a8_coalesced_splitk_l2_matmul(qdqkv.view(M, 3 * C), wt_ca, sdqkv.view(M), st_ca).view(B, T, C)
                dx = fused_adaln_ln_bwd_add(dh1, x, m1, r1, weight=ln1_w, scale=sc1, dx_res=dxm)
                return xo, dx

            def _blk_v5():
                q1, s1, m1, r1 = fused_ln_adaln_quant(x, weight=ln1_w, shift=sh1, scale=sc1, quant="int8", save_stats=True)
                q, k, v, qr, kr = fused_w4a8_splitk_v5(
                    q1.view(M, C), wp_ca, s1.view(M), ws_ca, epilogue="c_attn_qk",
                    q_norm_w=qw, k_norm_w=kw, B=B, H=H, save_rstd=True
                )
                ao, lse, cq, ck, mq, mk, rs, ro, _ = torch.ops.aten._scaled_dot_product_flash_attention(q, k, v, 0.0, False, False)
                qa, sa = fused_transpose_row_quant(ao, quant="int8")
                xm = fused_w4a8_splitk_v5(qa.view(M, C), wp_ap, sa.view(M), ws_ap, res=x, gate=g1, seq_len=T).view(B, T, C)
                q2, s2, m2, r2 = fused_ln_adaln_quant(xm, weight=ln2_w, shift=sh2, scale=sc2, quant="int8", save_stats=True)
                qg, sg, fcs = fused_w4a8_splitk_v5(
                    q2.view(M, C), wp_fc, s2.view(M), ws_fc, epilogue="cfc_gelu_g128", save_fc="fp8", out_quant="int8"
                )
                xo = fused_w4a8_splitk_v5(qg, wp_mp, sg, ws_mp, g128_in=True, res=xm, gate=g2, seq_len=T).view(B, T, C)
                qdm, sdm = fused_mul_gate_quant(dy_out, g2, quant="int8")
                qdfc, sdfc = fused_w4a8_splitk_v5(
                    qdm.view(M, C), wt_mp, sdm.view(M), st_mp, epilogue="cproj_bwd_gelu_g128",
                    fc_saved=fcs, out_quant="int8"
                )
                dh2 = fused_w4a8_splitk_v5(qdfc, wt_fc, sdfc, st_fc, g128_in=True).view(B, T, C)
                dxm, qda, sda = fused_adaln_ln_bwd_add_mul_gate_quant(
                    dh2, xm, m2, r2, weight=ln2_w, scale=sc2, dx_res=dy_out, next_gate=g1, quant="int8"
                )
                da_bhtd = fused_w4a8_splitk_v5(qda.view(M, C), wt_ap, sda.view(M), st_ap, out_bhtd=(B, H, T, D))
                dq, dk, dv = torch.ops.aten._scaled_dot_product_flash_attention_backward(
                    da_bhtd, q, k, v, ao, lse, cq, ck, mq, mk, 0.0, False, rs, ro
                )
                qdqkv, sdqkv = fused_qk_rmsnorm_bwd_dqkv_quant_from_qk(dq, dk, dv, q, k, qw, kw, qr, kr, quant="int8")
                dh1 = fused_w4a8_splitk_v5(qdqkv.view(M, 3 * C), wt_ca, sdqkv.view(M), st_ca).view(B, T, C)
                dx = fused_adaln_ln_bwd_add(dh1, x, m1, r1, weight=ln1_w, scale=sc1, dx_res=dxm)
                return xo, dx

        else:
            wp_ca, ws_ca_ng, ws_ca_gn, gs_ca = _make_nvfp4_weights(3 * C, C, dev, seed=30)
            wp_ap, ws_ap_ng, ws_ap_gn, gs_ap = _make_nvfp4_weights(C, C, dev, seed=31)
            wp_fc, ws_fc_ng, ws_fc_gn, gs_fc = _make_nvfp4_weights(H_mlp, C, dev, seed=32)
            wp_mp, ws_mp_ng, ws_mp_gn, gs_mp = _make_nvfp4_weights(C, H_mlp, dev, seed=33)

            def _blk_v4():
                q1, s1, m1, r1 = fused_ln_adaln_quant(x, weight=ln1_w, shift=sh1, scale=sc1, quant="int8", save_stats=True)
                qkv = fused_nvfp4_fp8_splitk_l2_matmul(q1.view(M, C), wp_ca, s1.view(M), ws_ca_gn, gs_ca).view(B, T, 3 * C)
                q, k, v, qr, kr = fused_qkv_qk_rmsnorm(qkv, qw, kw, H, save_rstd=True)
                ao, lse, cq, ck, mq, mk, rs, ro, _ = torch.ops.aten._scaled_dot_product_flash_attention(q, k, v, 0.0, False, False)
                qa, sa = fused_transpose_row_quant(ao, quant="int8")
                xm = fused_nvfp4_fp8_splitk_l2_matmul(qa.view(M, C), wp_ap, sa.view(M), ws_ap_gn, gs_ap, res=x, gate=g1, seq_len=T).view(B, T, C)
                q2, s2, m2, r2 = fused_ln_adaln_quant(xm, weight=ln2_w, shift=sh2, scale=sc2, quant="int8", save_stats=True)
                fc = fused_nvfp4_fp8_splitk_l2_matmul(q2.view(M, C), wp_fc, s2.view(M), ws_fc_gn, gs_fc).view(B, T, H_mlp)
                qg, sg, fcs = fused_gelu_quant_save_fp8(fc, quant="int8")
                xo = fused_nvfp4_fp8_splitk_l2_matmul(qg.view(M, H_mlp), wp_mp, sg.view(M), ws_mp_gn, gs_mp, res=xm, gate=g2, seq_len=T).view(B, T, C)
                qdm, sdm = fused_mul_gate_quant(dy_out, g2, quant="int8")
                dg = fused_nvfp4_fp8_splitk_l2_matmul(qdm.view(M, C), wp_mp, sdm.view(M), ws_mp_ng, gs_mp, adjoint=True).view(B, T, H_mlp)
                qdfc, sdfc = fused_gelu_bwd_quant_v3(dg, fcs, quant="int8")
                dh2 = fused_nvfp4_fp8_splitk_l2_matmul(qdfc.view(M, H_mlp), wp_fc, sdfc.view(M), ws_fc_ng, gs_fc, adjoint=True).view(B, T, C)
                dxm, qda, sda = fused_adaln_ln_bwd_add_mul_gate_quant(
                    dh2, xm, m2, r2, weight=ln2_w, scale=sc2, dx_res=dy_out, next_gate=g1, quant="int8"
                )
                da_bhtd = fused_nvfp4_fp8_splitk_l2_matmul(qda.view(M, C), wp_ap, sda.view(M), ws_ap_ng, gs_ap, adjoint=True, out_bhtd=(B, H, T, D))
                dq, dk, dv = torch.ops.aten._scaled_dot_product_flash_attention_backward(
                    da_bhtd, q, k, v, ao, lse, cq, ck, mq, mk, 0.0, False, rs, ro
                )
                qdqkv, sdqkv = fused_qk_rmsnorm_bwd_dqkv_quant_from_qk(dq, dk, dv, q, k, qw, kw, qr, kr, quant="int8")
                dh1 = fused_nvfp4_fp8_splitk_l2_matmul(qdqkv.view(M, 3 * C), wp_ca, sdqkv.view(M), ws_ca_ng, gs_ca, adjoint=True).view(B, T, C)
                dx = fused_adaln_ln_bwd_add(dh1, x, m1, r1, weight=ln1_w, scale=sc1, dx_res=dxm)
                return xo, dx

            def _blk_v5():
                # Zero-transpose C^T=B@A^T + continuous F16_INNER NVFP4 with ALL 4 fused epilogues!
                q1, s1, m1, r1 = fused_ln_adaln_quant(x, weight=ln1_w, shift=sh1, scale=sc1, quant="int8", save_stats=True)
                q, k, v, qr, kr = fused_nvfp4_f16_splitk_v5(
                    q1.view(M, C), wp_ca, ws_ca_ng, gs_ca, a_scale=s1.view(M),
                    epilogue="c_attn_qk", q_norm_w=qw, k_norm_w=kw, B=B, H=H, save_rstd=True
                )
                ao, lse, cq, ck, mq, mk, rs, ro, _ = torch.ops.aten._scaled_dot_product_flash_attention(q, k, v, 0.0, False, False)
                qa, sa = fused_transpose_row_quant(ao, quant="int8")
                xm = fused_nvfp4_f16_splitk_v5(
                    qa.view(M, C), wp_ap, ws_ap_ng, gs_ap, a_scale=sa.view(M), res=x, gate=g1, seq_len=T
                ).view(B, T, C)
                q2, s2, m2, r2 = fused_ln_adaln_quant(xm, weight=ln2_w, shift=sh2, scale=sc2, quant="int8", save_stats=True)
                g_f16, _, fcs = fused_nvfp4_f16_splitk_v5(
                    q2.view(M, C), wp_fc, ws_fc_ng, gs_fc, a_scale=s2.view(M),
                    epilogue="cfc_gelu_g128", save_fc="fp8", out_quant="fp16"
                )
                xo = fused_nvfp4_f16_splitk_v5(g_f16, wp_mp, ws_mp_ng, gs_mp, res=xm, gate=g2, seq_len=T).view(B, T, C)
                qdm, sdm = fused_mul_gate_quant(dy_out, g2, quant="int8")
                dfc, _ = fused_nvfp4_f16_splitk_v5(
                    qdm.view(M, C), wp_mp, ws_mp_ng, gs_mp, a_scale=sdm.view(M), adjoint=True,
                    epilogue="cproj_bwd_gelu_g128", fc_saved=fcs, out_quant="bf16"
                )
                dh2 = fused_nvfp4_f16_splitk_v5(dfc, wp_fc, ws_fc_ng, gs_fc, adjoint=True).view(B, T, C)
                dxm, qda, sda = fused_adaln_ln_bwd_add_mul_gate_quant(
                    dh2, xm, m2, r2, weight=ln2_w, scale=sc2, dx_res=dy_out, next_gate=g1, quant="int8"
                )
                da_bhtd = fused_nvfp4_f16_splitk_v5(
                    qda.view(M, C), wp_ap, ws_ap_ng, gs_ap, a_scale=sda.view(M), adjoint=True, out_bhtd=(B, H, T, D)
                )
                dq, dk, dv = torch.ops.aten._scaled_dot_product_flash_attention_backward(
                    da_bhtd, q, k, v, ao, lse, cq, ck, mq, mk, 0.0, False, rs, ro
                )
                qdqkv, sdqkv = fused_qk_rmsnorm_bwd_dqkv_quant_from_qk(dq, dk, dv, q, k, qw, kw, qr, kr, quant="int8")
                dh1 = fused_nvfp4_f16_splitk_v5(
                    qdqkv.view(M, 3 * C), wp_ca, ws_ca_ng, gs_ca, a_scale=sdqkv.view(M), adjoint=True
                ).view(B, T, C)
                dx = fused_adaln_ln_bwd_add(dh1, x, m1, r1, weight=ln1_w, scale=sc1, dx_res=dxm)
                return xo, dx

        t4 = _bench_graphed_us(_blk_v4, warmup=5, iters=100)
        t5 = _bench_graphed_us(_blk_v5, warmup=5, iters=100)
        print(
            f"1-block {mode:<5}: v4 = {t4:6.1f} us (14-blk ~ {t4*14/1000:.2f} ms) -> "
            f"v5 = {t5:6.1f} us (14-blk ~ {t5*14/1000:.2f} ms)  [{t4/t5:.2f}x]",
            flush=True,
        )

    # GraphedLatentOptStep helpers benchmark
    print("\n--- GraphedLatentOptStep Helpers (CUDA-Graphed us) ---", flush=True)
    z_f32 = torch.randn((1, 126, 128), device=dev, dtype=torch.float32)
    m_f32 = torch.zeros_like(z_f32)
    v_f32 = torch.zeros_like(z_f32)
    step_i32 = torch.zeros((1,), device=dev, dtype=torch.int32)
    dz = torch.randn((1, 126, 128), device=dev, dtype=torch.bfloat16)
    zp_buf = torch.empty((1, 126, 128), device=dev, dtype=torch.bfloat16)
    inv_buf = torch.empty((1, 126), device=dev, dtype=torch.float32)
    radius = math.sqrt(128.0)

    pred_tok = torch.randn((126, 256), device=dev, dtype=torch.bfloat16)
    idx = torch.randint(0, 126 * 256, (14666,), device=dev, dtype=torch.long)
    std_v = torch.ones((14666,), device=dev, dtype=torch.float32)
    mean_v = torch.zeros((14666,), device=dev, dtype=torch.float32)
    grad_w = torch.randn((14666,), device=dev, dtype=torch.float32)
    w_out_buf = torch.empty((14666,), device=dev, dtype=torch.float32)
    g_out_buf = torch.zeros((126 * 256,), device=dev, dtype=torch.float32)

    t_shell_fwd = _bench_graphed_us(lambda: fused_shell_project_fwd(z_f32, radius, z_proj_out=zp_buf, inv_norm_out=inv_buf))
    t_shell_bwd = _bench_graphed_us(
        lambda: fused_shell_bwd_and_adam_step(
            dz, z_f32, inv_buf, m_f32, v_f32, step_i32, lr=0.02, radius=radius, project_after=True, z_out=zp_buf
        )
    )
    t_gather = _bench_graphed_us(lambda: fused_smallcnn_gather_weights(pred_tok, idx, std_v, mean_v, out=w_out_buf))
    t_scatter = _bench_graphed_us(lambda: fused_smallcnn_scatter_grad(grad_w, idx, std_v, 126 * 256, out=g_out_buf))

    # PyTorch baseline for Shell + Adam + 8x index_select gather
    z_p = torch.nn.Parameter(z_f32.clone())
    z_p.grad = torch.zeros_like(z_p)
    opt = torch.optim.Adam([z_p], lr=0.02, fused=True, capturable=True)
    opt.step()  # init state
    splits = [432, 16, 4608, 32, 9216, 32, 320, 10]
    idxs = torch.split(idx, splits)
    means = torch.split(mean_v, splits)

    def _pt_helpers():
        norm = z_p.data.norm(p=2, dim=-1, keepdim=True)
        denom = norm.clamp_min(1e-12)
        u = z_p.data / denom
        zp = (radius * u).to(torch.bfloat16)
        flat = pred_tok.float().reshape(-1)
        ws = [m_ + flat.index_select(0, i_) for m_, i_ in zip(means, idxs)]
        g = dz.float()
        dot = (g * u).sum(dim=-1, keepdim=True)
        proj = torch.where(norm > 1e-12, dot * u, 0.0)
        z_p.grad.copy_((radius / denom) * (g - proj))
        opt.step()
        z_p.data.copy_(radius * F.normalize(z_p.data, dim=-1))
        return zp, ws

    t_pt = _bench_graphed_us(_pt_helpers)
    t_v5_h = t_shell_fwd + t_shell_bwd + t_gather + t_scatter
    print(
        f"Shell fwd: {t_shell_fwd:.1f} us | Shell bwd+Adam: {t_shell_bwd:.1f} us | "
        f"Gather: {t_gather:.1f} us | Scatter: {t_scatter:.1f} us | "
        f"Total v5: {t_v5_h:.1f} us vs PyTorch (no scatter): {t_pt:.1f} us ({t_pt/t_v5_h:.2f}x)",
        flush=True,
    )


if __name__ == "__main__":
    run_microbenchmarks()
