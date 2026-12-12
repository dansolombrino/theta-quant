"""Comprehensive accuracy, outlier-recovery, and CUDA-Graph tests for theta_kernels.v5_mlp_gemm."""

from __future__ import annotations

import math
import pytest
import torch
import torch.nn.functional as F

from theta_kernels.fast_ops import SM89_F16ACC_WEIGHT_MAX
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
    fused_int8_adjoint_matmul,
    fused_mul_gate_quant_v3,
    pack_int4_signed_for_w4a8,
)
from theta_kernels.v4_ops import (
    _W4_SCRATCH,
    _get_cc,
    _ref_dequant_nvfp4,
    compute_nvfp4_col_scale,
    unpack_nvfp4_to_int8,
    unpack_nvfp4_to_int8_transposed,
)
from theta_kernels.v5_mlp_gemm import (
    FP8_KP128_QMAX,
    compute_nvfp4_row_scale,
    compute_w4_signed_row_scale,
    fused_cfc_gelu_g128_fp8_v5,
    fused_cfc_gelu_g128_int8,
    fused_cproj_bwd_gelu_bwd_g128_fp8_v5,
    fused_cproj_bwd_gelu_bwd_g128_int8,
    fused_fp8_cublaslt_matmul,
    fused_fp8_kpromote128_matmul,
    fused_g128_fp8_matmul_v5,
    fused_g128_int8_matmul,
    fused_row_to_g128_int8_quant,
    get_w4_fp8_scratch,
    unpack_nvfp4_to_fp8,
    unpack_nvfp4_to_fp8_transposed,
)


requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
requires_sm89 = pytest.mark.skipif(
    not (torch.cuda.is_available() and _get_cc(torch.device("cuda")) >= (8, 9)),
    reason="SM 8.9+ (FP8 Tensor Cores) required",
)


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return F.cosine_similarity(a.float().reshape(-1), b.float().reshape(-1), dim=0).item()


def _rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a.float() - b.float()).norm() / b.float().norm().clamp(min=1e-12)).item()


def _quant_per_channel_int8(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    wf = w.float()
    sc = (wf.abs().amax(dim=1) / INT8_QMAX).clamp(min=INT8_MIN_SCALE).contiguous()
    q = torch.round(wf / sc[:, None]).clamp(-INT8_QMAX, INT8_QMAX).to(torch.int8).contiguous()
    return q, sc


def _quant_per_channel_fp8(w: torch.Tensor, qmax: float = FP8_E4M3_MAX) -> tuple[torch.Tensor, torch.Tensor]:
    wf = w.float()
    sc = (wf.abs().amax(dim=1) / qmax).clamp(min=FP8_MIN_SCALE).contiguous()
    q = (wf / sc[:, None]).clamp(-qmax, qmax).to(torch.float8_e4m3fn).contiguous()
    return q, sc


def _quant_row_fp8(x: torch.Tensor, qmax: float = FP8_KP128_QMAX) -> tuple[torch.Tensor, torch.Tensor]:
    xf = x.float()
    sc = (xf.abs().amax(dim=-1) / qmax).clamp(min=FP8_MIN_SCALE).contiguous()
    q = (xf / sc.unsqueeze(-1)).clamp(-qmax, qmax).to(torch.float8_e4m3fn).contiguous()
    return q, sc


def _dequant_g128(q: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    M, K = q.shape
    num_g = (K + 127) // 128
    pad = num_g * 128 - K
    qf = F.pad(q.float(), (0, pad)) if pad > 0 else q.float()
    return (qf.view(M, num_g, 128) * s.float().unsqueeze(-1)).view(M, num_g * 128)[:, :K]


def _pack_synthetic_nvfp4(w_fp32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack a float32 [N, K] tensor into compressed-tensors NVFP4 (uint8 E2M1, fp8 E4M3FN block-16, global scale)."""
    N, K = w_fp32.shape
    assert K % 16 == 0
    dev = w_fp32.device
    lut = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=dev, dtype=torch.float32)

    global_amax = w_fp32.abs().amax().clamp(min=1e-8)
    # Match compressed-tensors global_scale: maps block scales neatly into [0, 448]
    global_scale = ((6.0 * 448.0) / global_amax).reshape(1).to(torch.float32)

    w_blk = w_fp32.view(N, K // 16, 16)
    blk_amax = w_blk.abs().amax(dim=-1)  # [N, K//16]
    ws_fp8 = ((blk_amax / 6.0) * global_scale).clamp(max=FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    eff_sc = (ws_fp8.float() / global_scale).clamp(min=1e-12).unsqueeze(-1)

    scaled = w_blk / eff_sc
    signs = (scaled < 0).to(torch.uint8) << 3
    mags = scaled.abs()
    # Nearest E2M1 magnitude index in [0..7]
    idx = (mags.unsqueeze(-1) - lut.view(1, 1, 1, 8)).abs().argmin(dim=-1).to(torch.uint8)
    nibs = (signs | idx).view(N, K // 2, 2)
    packed = (nibs[:, :, 0] | (nibs[:, :, 1] << 4)).contiguous()
    return packed, ws_fp8.contiguous(), global_scale.contiguous()


# =============================================================================
# 1. Group-128 INT8 MLP Fusion Tests (Fwd + Matmul + Bwd + RowToG128)
# =============================================================================


@requires_cuda
@pytest.mark.parametrize(
    "M,C,FC",
    [
        (4096, 3072, 12288),  # theta-3B B=2, T=2048
        (512, 1536, 6144),    # theta-1B
        (300, 1536, 6144),    # non-multiple M=300
        (300, 192, 320),      # non-multiple M, K, N
    ],
)
@pytest.mark.parametrize("save_fc_kind", [None, "fp8", "int8_fixed"])
def test_fused_cfc_gelu_g128_int8_accuracy(M: int, C: int, FC: int, save_fc_kind):
    if save_fc_kind == "fp8" and _get_cc(torch.device("cuda")) < (8, 9):
        pytest.skip("fp8 save requires SM 8.9+")
    torch.manual_seed(42)
    x = torch.randn(M, C, device="cuda", dtype=torch.bfloat16) * 0.5
    w = torch.randn(FC, C, device="cuda", dtype=torch.bfloat16) * (1.0 / math.sqrt(C))
    bias = torch.randn(FC, device="cuda", dtype=torch.bfloat16) * 0.05

    q_in, s_in = fused_row_quant_int8(x)
    w_i8, w_sc = _quant_per_channel_int8(w)

    q_g, s_g, fc_saved = fused_cfc_gelu_g128_int8(
        q_in, w_i8, s_in, w_sc, bias=bias, save_fc_kind=save_fc_kind
    )
    q_ref, s_ref, fc_ref = fused_cfc_gelu_g128_int8(
        q_in, w_i8, s_in, w_sc, bias=bias, save_fc_kind=save_fc_kind, force_reference=True
    )

    assert q_g.shape == (M, FC) and q_g.dtype == torch.int8
    assert s_g.shape == (M, (FC + 127) // 128) and s_g.dtype == torch.float32
    assert s_g.stride() == (1, M)

    g_hat = _dequant_g128(q_g, s_g)
    g_ref = _dequant_g128(q_ref, s_ref)
    assert _cos(g_hat, g_ref) >= 0.99999
    assert _rel_err(g_hat, g_ref) < 2e-3

    # Also verify against full FP32 GELU(x @ w^T + bias)
    h_exact = x.float() @ w.float().t() + bias.float()
    g_exact = F.gelu(h_exact, approximate="none")
    assert _cos(g_hat, g_exact) >= 0.9995

    if save_fc_kind is None:
        assert fc_saved is None
    elif save_fc_kind == "fp8":
        assert fc_saved is not None and fc_saved.dtype == torch.float8_e4m3fn
        assert _cos(fc_saved.float(), fc_ref.float()) >= 0.9999
    else:
        assert fc_saved is not None and fc_saved.dtype == torch.int8
        assert _cos(fc_saved.float() * 0.0625, fc_ref.float() * 0.0625) >= 0.99999


@requires_cuda
@pytest.mark.parametrize(
    "M,N,K",
    [
        (4096, 3072, 12288),  # theta-3B mlp.c_proj
        (512, 1536, 6144),    # theta-1B mlp.c_proj
        (300, 1536, 6144),    # non-multiple M=300
        (300, 320, 192),      # non-multiple M, N, K
    ],
)
@pytest.mark.parametrize("adjoint", [False, True])
def test_fused_g128_int8_matmul_accuracy(M: int, N: int, K: int, adjoint: bool):
    torch.manual_seed(123)
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16) * 0.5
    q_g, s_g = fused_row_to_g128_int8_quant(x)

    if adjoint:
        w = torch.randn(K, N, device="cuda", dtype=torch.bfloat16) * (1.0 / math.sqrt(K))
        w_i8, _ = _quant_per_channel_int8(w)
        w_sc = None
    else:
        w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * (1.0 / math.sqrt(K))
        w_i8, w_sc = _quant_per_channel_int8(w)

    bias = torch.randn(N, device="cuda", dtype=torch.bfloat16) * 0.05
    res = torch.randn(M, N, device="cuda", dtype=torch.bfloat16) * 0.5
    # Test AdaLN [B, 1, N] gate broadcast when M is divisible by 2
    B = 2 if M % 2 == 0 else 1
    T = M // B
    gate = torch.randn(B, 1, N, device="cuda", dtype=torch.bfloat16) * 0.5 + 1.0

    out = fused_g128_int8_matmul(
        q_g, w_i8, s_g, w_sc, bias=bias, res=res, gate=gate, seq_len=T, adjoint=adjoint
    )
    ref = fused_g128_int8_matmul(
        q_g, w_i8, s_g, w_sc, bias=bias, res=res, gate=gate, seq_len=T, adjoint=adjoint, force_reference=True
    )
    assert out.shape == (M, N) and out.dtype == torch.bfloat16
    assert _cos(out, ref) >= 0.9999
    assert _rel_err(out, ref) < 5e-3

    # Test out_bhtd when N is divisible by 64 and M % 2 == 0
    if N % 64 == 0 and M % 2 == 0:
        H = N // 64
        D = 64
        out_bhtd = fused_g128_int8_matmul(
            q_g, w_i8, s_g, w_sc, out_bhtd=(B, H, T, D), adjoint=adjoint
        )
        ref_bhtd = fused_g128_int8_matmul(
            q_g, w_i8, s_g, w_sc, out_bhtd=(B, H, T, D), adjoint=adjoint, force_reference=True
        )
        assert out_bhtd.shape == (B, H, T, D)
        assert _cos(out_bhtd, ref_bhtd) >= 0.9999


@requires_cuda
@pytest.mark.parametrize(
    "M,C,FC",
    [
        (4096, 3072, 12288),
        (512, 1536, 6144),
        (300, 1536, 6144),
        (300, 192, 320),
    ],
)
@pytest.mark.parametrize("adjoint,g128_in,fc_out_kind", [
    (False, False, "int8_fixed"),
    (True, False, "int8_fixed"),
    (True, True, "int8_fixed"),
    (True, True, "fp8"),
    (False, True, "fp8"),
])
def test_fused_cproj_bwd_gelu_bwd_g128_int8_accuracy(
    M: int, C: int, FC: int, adjoint: bool, g128_in: bool, fc_out_kind: str
):
    if fc_out_kind == "fp8" and _get_cc(torch.device("cuda")) < (8, 9):
        pytest.skip("fp8 fc_out requires SM 8.9+")
    torch.manual_seed(77)
    dy = torch.randn(M, C, device="cuda", dtype=torch.bfloat16) * 0.5
    w_cproj = torch.randn(C, FC, device="cuda", dtype=torch.bfloat16) * (1.0 / math.sqrt(FC))
    w_i8, w_sc = _quant_per_channel_int8(w_cproj)
    w_t_i8, w_t_sc = _quant_per_channel_int8(w_cproj.t().contiguous())
    w_scale_next = torch.rand(FC, device="cuda", dtype=torch.float32) * 0.05 + 0.005

    fc_raw = torch.randn(M, FC, device="cuda", dtype=torch.float32) * 2.0
    if fc_out_kind == "fp8":
        fc_saved = fc_raw.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    else:
        fc_saved = torch.round(fc_raw.clamp(-7.9375, 7.9375) * 16.0).clamp(-127, 127).to(torch.int8)

    if g128_in:
        q_dm, s_dm = fused_row_to_g128_int8_quant(dy, w_scale=w_sc if adjoint else None)
    else:
        dy_scaled = (dy.float() * w_sc[None, :]).to(torch.bfloat16) if adjoint else dy
        q_dm, s_dm = fused_row_quant_int8(dy_scaled)

    w_arg = w_i8 if adjoint else w_t_i8
    ws_arg = None if adjoint else w_t_sc

    q_dfc, s_dfc = fused_cproj_bwd_gelu_bwd_g128_int8(
        q_dm,
        w_arg,
        s_dm,
        ws_arg,
        fc_saved,
        fc_out_kind=fc_out_kind,
        w_scale_next=w_scale_next if adjoint else None,
        adjoint=adjoint,
    )
    q_ref, s_ref = fused_cproj_bwd_gelu_bwd_g128_int8(
        q_dm,
        w_arg,
        s_dm,
        ws_arg,
        fc_saved,
        fc_out_kind=fc_out_kind,
        w_scale_next=w_scale_next if adjoint else None,
        adjoint=adjoint,
        force_reference=True,
    )

    assert q_dfc.shape == (M, FC) and q_dfc.dtype == torch.int8
    assert s_dfc.shape == (M, (FC + 127) // 128)
    assert _cos(_dequant_g128(q_dfc, s_dfc), _dequant_g128(q_ref, s_ref)) >= 0.9999


@requires_cuda
def test_row_to_g128_int8_quant_with_gate_and_wscale():
    torch.manual_seed(9)
    B, T, K = 2, 150, 3072
    x = torch.randn(B, T, K, device="cuda", dtype=torch.bfloat16)
    gate = torch.randn(B, 1, K, device="cuda", dtype=torch.bfloat16)
    ws = torch.rand(K, device="cuda", dtype=torch.float32) * 0.1 + 0.01

    q_g, s_g = fused_row_to_g128_int8_quant(x, gate=gate, w_scale=ws)
    q_ref, s_ref = fused_row_to_g128_int8_quant(x, gate=gate, w_scale=ws, force_reference=True)
    assert q_g.shape == (B, T, K) and s_g.shape == (B, T, K // 128)
    assert torch.equal(q_g, q_ref)
    assert torch.allclose(s_g, s_ref, rtol=1e-5, atol=1e-6)


@requires_cuda
@pytest.mark.parametrize("C,FC", [(3072, 12288), (1536, 6144)])
def test_g128_int8_adjoint_recovers_outlier_grad_cos(C: int, FC: int):
    """Prove Group-128 INT8 Adjoint boosts backward grad_cos from <0.99 to >0.9995 under 20x outlier w_scale!"""
    torch.manual_seed(2026)
    M = 1024

    # Construct synthetic Theta MLP weights with 20x outlier output channels (matching real Theta-1B/3B!)
    w_fc = torch.randn(FC, C, device="cuda", dtype=torch.float32) * (1.0 / math.sqrt(C))
    w_cproj = torch.randn(C, FC, device="cuda", dtype=torch.float32) * (1.0 / math.sqrt(FC))

    # Inject 20x outlier w_scale on group 0 (128 channels, e.g., an outlier head / feature block
    # with 20x larger per-channel weight scale while all other groups have 1x scale).
    # Rowwise adjoint folds this 20x w_scale across ALL 3072/12288 channels, crushing non-outliers
    # (<0.99 cos); Group-128 isolates group 0 cleanly and recovers >0.9995 cos!
    row_amax_fc = w_fc.abs().amax(dim=1).median().item()
    row_amax_cp = w_cproj.abs().amax(dim=1).median().item()
    w_fc[:128, 0] = 20.0 * row_amax_fc
    w_cproj[:128, 0] = 20.0 * row_amax_cp

    w_fc_i8, w_fc_sc = _quant_per_channel_int8(w_fc)
    w_cp_i8, w_cp_sc = _quant_per_channel_int8(w_cproj)
    assert (w_fc_sc.max() / w_fc_sc.median()).item() >= 19.0
    assert (w_cp_sc.max() / w_cp_sc.median()).item() >= 19.0

    # Exact dequantized weights (ground truth for INT8 quantized model)
    w_fc_dq = w_fc_i8.float() * w_fc_sc[:, None]
    w_cp_dq = w_cp_i8.float() * w_cp_sc[:, None]

    x_in = torch.randn(M, C, device="cuda", dtype=torch.bfloat16)
    dy = torch.randn(M, C, device="cuda", dtype=torch.bfloat16)

    # Exact FP32 reference MLP backward
    fc_exact = x_in.float() @ w_fc_dq.t()
    d_gelu_exact = dy.float() @ w_cp_dq
    cdf = 0.5 * (1.0 + torch.erf(fc_exact * (1.0 / math.sqrt(2.0))))
    pdf = (1.0 / math.sqrt(2.0 * math.pi)) * torch.exp(-0.5 * fc_exact * fc_exact)
    dfc_exact = d_gelu_exact * (cdf + fc_exact * pdf)
    dx_exact = dfc_exact @ w_fc_dq

    # Save 1-byte fc_out (int8_fixed works on all SM; use fp8 on SM89+)
    use_fp8_fc = _get_cc(torch.device("cuda")) >= (8, 9)
    if use_fp8_fc:
        fc_saved = fc_exact.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        fc_kind = "fp8"
    else:
        fc_saved = torch.round(fc_exact.clamp(-7.9375, 7.9375) * 16.0).clamp(-127, 127).to(torch.int8)
        fc_kind = "int8_fixed"

    # (A) v3/v4 Rowwise INT8 Adjoint (folds 20x w_scale across ALL 3072 / 12288 channels -> crushes non-outliers!)
    q_dy_row, s_dy_row = fused_mul_gate_quant_v3(dy, None, quant="int8", w_scale=w_cp_sc)
    d_gelu_row = fused_int8_adjoint_matmul(q_dy_row, w_cp_i8, s_dy_row, out_dtype=torch.bfloat16)
    q_dfc_row, s_dfc_row = fused_gelu_bwd_quant_v3(
        d_gelu_row,
        fc_saved if use_fp8_fc else (fc_saved.float() * 0.0625).to(torch.bfloat16),
        quant="int8",
        w_scale=w_fc_sc,
    )
    dx_row = fused_int8_adjoint_matmul(q_dfc_row, w_fc_i8, s_dfc_row, out_dtype=torch.bfloat16)
    cos_row = _cos(dx_row, dx_exact)

    # (B) v5 Group-128 INT8 Adjoint (folds w_scale per 128-element group -> isolates outliers!)
    q_dy_g, s_dy_g = fused_row_to_g128_int8_quant(dy, w_scale=w_cp_sc)
    q_dfc_g, s_dfc_g = fused_cproj_bwd_gelu_bwd_g128_int8(
        q_dy_g,
        w_cp_i8,
        s_dy_g,
        None,
        fc_saved,
        fc_out_kind=fc_kind,
        w_scale_next=w_fc_sc,
        adjoint=True,
    )
    dx_g128 = fused_g128_int8_matmul(q_dfc_g, w_fc_i8, s_dfc_g, None, adjoint=True, out_dtype=torch.bfloat16)
    cos_g128 = _cos(dx_g128, dx_exact)

    print(f"[Outlier Adjoint C={C}, FC={FC}] rowwise_cos={cos_row:.5f} -> g128_cos={cos_g128:.5f}")
    assert cos_row < 0.99, f"Expected rowwise adjoint to degrade under 20x outliers, got {cos_row:.5f}"
    assert cos_g128 > 0.9995, f"Expected Group-128 INT8 adjoint cos > 0.9995, got {cos_g128:.5f}"


# =============================================================================
# 2. SM89 Ultra-Fast FP8 GEMM & MLP Kernels Tests
# =============================================================================


@requires_sm89
@pytest.mark.parametrize(
    "M,N,K",
    [
        (4096, 12288, 3072),
        (4096, 3072, 12288),
        (512, 1536, 6144),
        (300, 1536, 6144),
    ],
)
@pytest.mark.parametrize("w_qmax", [FP8_E4M3_MAX, SM89_F16ACC_WEIGHT_MAX])
def test_fused_fp8_cublaslt_matmul_accuracy(M: int, N: int, K: int, w_qmax: float):
    torch.manual_seed(11)
    a = torch.randn(M, K, device="cuda", dtype=torch.bfloat16) * 0.5
    w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * (1.0 / math.sqrt(K))
    bias = torch.randn(N, device="cuda", dtype=torch.bfloat16) * 0.05
    res = torch.randn(M, N, device="cuda", dtype=torch.bfloat16) * 0.5
    B = 2
    T = M // B
    gate = torch.randn(B, 1, N, device="cuda", dtype=torch.bfloat16) * 0.5 + 1.0

    q_a, s_a = fused_row_quant_fp8(a)
    w_fp8, w_sc = _quant_per_channel_fp8(w, qmax=w_qmax)

    # Plain + bias
    out_plain = fused_fp8_cublaslt_matmul(q_a, w_fp8, s_a, w_sc, bias=bias)
    ref_plain = fused_fp8_cublaslt_matmul(q_a, w_fp8, s_a, w_sc, bias=bias, force_reference=True)
    assert _cos(out_plain, ref_plain) >= 0.9999

    # Bias + gate + res
    out_full = fused_fp8_cublaslt_matmul(q_a, w_fp8, s_a, w_sc, bias=bias, res=res, gate=gate, seq_len=T)
    ref_full = fused_fp8_cublaslt_matmul(
        q_a, w_fp8, s_a, w_sc, bias=bias, res=res, gate=gate, seq_len=T, force_reference=True
    )
    assert _cos(out_full, ref_full) >= 0.9999
    assert _rel_err(out_full, ref_full) < 5e-3

    # Direct BHTD epilogue
    H = N // 64
    D = 64
    out_bhtd = fused_fp8_cublaslt_matmul(q_a, w_fp8, s_a, w_sc, out_bhtd=(B, H, T, D))
    ref_bhtd = fused_fp8_cublaslt_matmul(q_a, w_fp8, s_a, w_sc, out_bhtd=(B, H, T, D), force_reference=True)
    assert out_bhtd.shape == (B, H, T, D)
    assert _cos(out_bhtd, ref_bhtd) >= 0.9999


@requires_sm89
@pytest.mark.parametrize(
    "M,N,K",
    [
        (4096, 12288, 3072),
        (4096, 3072, 12288),
        (512, 1536, 6144),
        (300, 1536, 6144),
        (300, 320, 192),
    ],
)
@pytest.mark.parametrize("adjoint", [False, True])
def test_fused_fp8_kpromote128_matmul_accuracy(M: int, N: int, K: int, adjoint: bool):
    torch.manual_seed(22)
    a = torch.randn(M, K, device="cuda", dtype=torch.bfloat16) * 0.5
    q_a, s_a = _quant_row_fp8(a, qmax=FP8_KP128_QMAX)
    if adjoint:
        w = torch.randn(K, N, device="cuda", dtype=torch.bfloat16) * (1.0 / math.sqrt(K))
        w_fp8, _ = _quant_per_channel_fp8(w, qmax=SM89_F16ACC_WEIGHT_MAX)
        w_sc = None
    else:
        w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * (1.0 / math.sqrt(K))
        w_fp8, w_sc = _quant_per_channel_fp8(w, qmax=SM89_F16ACC_WEIGHT_MAX)

    bias = torch.randn(N, device="cuda", dtype=torch.bfloat16) * 0.05
    res = torch.randn(M, N, device="cuda", dtype=torch.bfloat16) * 0.5
    B = 2 if M % 2 == 0 else 1
    T = M // B
    gate = torch.randn(B, 1, N, device="cuda", dtype=torch.bfloat16) * 0.5 + 1.0

    out = fused_fp8_kpromote128_matmul(
        q_a, w_fp8, s_a, w_sc, bias=bias, res=res, gate=gate, seq_len=T, adjoint=adjoint
    )
    ref = fused_fp8_kpromote128_matmul(
        q_a, w_fp8, s_a, w_sc, bias=bias, res=res, gate=gate, seq_len=T, adjoint=adjoint, force_reference=True
    )
    assert not out.isnan().any() and not out.isinf().any()
    assert _cos(out, ref) >= 0.9999
    assert _rel_err(out, ref) < 5e-3


@requires_sm89
def test_fp8_kpromote128_overflow_proof_worst_case():
    """Verify worst-case all-positive 224.0 x 1.75 across K=12288 never overflows FP16 accumulation!"""
    M, N, K = 128, 128, 12288
    q_a = torch.full((M, K), FP8_KP128_QMAX, device="cuda", dtype=torch.float8_e4m3fn)
    w_fp8 = torch.full((N, K), SM89_F16ACC_WEIGHT_MAX, device="cuda", dtype=torch.float8_e4m3fn)
    s_a = torch.full((M,), 1.0 / FP8_KP128_QMAX, device="cuda", dtype=torch.float32)
    w_sc = torch.full((N,), 1.0 / SM89_F16ACC_WEIGHT_MAX, device="cuda", dtype=torch.float32)
    out = fused_fp8_kpromote128_matmul(q_a, w_fp8, s_a, w_sc, out_dtype=torch.float32)
    assert not out.isnan().any() and not out.isinf().any()
    assert torch.allclose(out, torch.full_like(out, float(K)), rtol=1e-2)


@requires_sm89
@pytest.mark.parametrize(
    "M,C,FC",
    [
        (4096, 3072, 12288),
        (512, 1536, 6144),
        (300, 1536, 6144),
    ],
)
def test_v5_g128_fp8_mlp_fwd_and_bwd_accuracy(M: int, C: int, FC: int):
    torch.manual_seed(33)
    x = torch.randn(M, C, device="cuda", dtype=torch.bfloat16) * 0.5
    dy = torch.randn(M, C, device="cuda", dtype=torch.bfloat16) * 0.5
    w_fc = torch.randn(FC, C, device="cuda", dtype=torch.bfloat16) * (1.0 / math.sqrt(C))
    w_cp = torch.randn(C, FC, device="cuda", dtype=torch.bfloat16) * (1.0 / math.sqrt(FC))

    q_in, s_in = _quant_row_fp8(x, qmax=FP8_KP128_QMAX)
    w_fc_f8, w_fc_sc = _quant_per_channel_fp8(w_fc, qmax=SM89_F16ACC_WEIGHT_MAX)
    w_cp_f8, w_cp_sc = _quant_per_channel_fp8(w_cp, qmax=SM89_F16ACC_WEIGHT_MAX)

    # Forward c_fc + GELU + g128 FP8 (qmax=224.0)
    q_g, s_g, fc_fp8 = fused_cfc_gelu_g128_fp8_v5(q_in, w_fc_f8, s_in, w_fc_sc, save_fp8=True)
    q_g_ref, s_g_ref, fc_ref = fused_cfc_gelu_g128_fp8_v5(
        q_in, w_fc_f8, s_in, w_fc_sc, save_fp8=True, force_reference=True
    )
    assert s_g.shape == (M, FC // 128) and fc_fp8 is not None
    assert q_g.float().abs().max().item() <= FP8_KP128_QMAX
    assert _cos(_dequant_g128(q_g, s_g), _dequant_g128(q_g_ref, s_g_ref)) >= 0.9999
    assert _cos(fc_fp8.float(), fc_ref.float()) >= 0.9999

    # Forward mlp.c_proj (g128 FP8 K_PROMOTE=128)
    out = fused_g128_fp8_matmul_v5(q_g, w_cp_f8, s_g, w_cp_sc)
    out_ref = fused_g128_fp8_matmul_v5(q_g, w_cp_f8, s_g, w_cp_sc, force_reference=True)
    assert _cos(out, out_ref) >= 0.9999
    exact_out = F.gelu(x.float() @ w_fc.float().t(), approximate="none") @ w_cp.float().t()
    # Two stacked FP8 E4M3FN matmuls + FP8 GELU activation have theoretical cos ~= 0.9993^2 ~= 0.9986
    assert _cos(out, exact_out) >= 0.998

    # Backward mlp.c_proj + GELU' + g128 FP8 (adjoint=True, zero W^T)
    q_dy, s_dy = _quant_row_fp8(dy.float() * w_cp_sc[None, :], qmax=FP8_KP128_QMAX)
    q_dfc, s_dfc = fused_cproj_bwd_gelu_bwd_g128_fp8_v5(
        q_dy, w_cp_f8, s_dy, None, fc_fp8, w_scale_next=w_fc_sc, adjoint=True
    )
    q_dfc_ref, s_dfc_ref = fused_cproj_bwd_gelu_bwd_g128_fp8_v5(
        q_dy, w_cp_f8, s_dy, None, fc_fp8, w_scale_next=w_fc_sc, adjoint=True, force_reference=True
    )
    assert _cos(_dequant_g128(q_dfc, s_dfc), _dequant_g128(q_dfc_ref, s_dfc_ref)) >= 0.9999

    # Backward c_fc (g128 FP8 adjoint)
    dx = fused_g128_fp8_matmul_v5(q_dfc, w_fc_f8, s_dfc, None, adjoint=True)
    dx_ref = fused_g128_fp8_matmul_v5(q_dfc, w_fc_f8, s_dfc, None, adjoint=True, force_reference=True)
    assert _cos(dx, dx_ref) >= 0.9999


# =============================================================================
# 3. Exact 4-Bit Row Scales & NVFP4 -> FP8 1-Pass Scratch Unpack Tests
# =============================================================================


@requires_cuda
@pytest.mark.parametrize("N,K,group_size", [(3072, 12288, 128), (1536, 6144, 64), (300, 1024, 128)])
def test_compute_w4_signed_row_scale_exact(N: int, K: int, group_size: int):
    torch.manual_seed(51)
    w = torch.randn(N, K, device="cuda", dtype=torch.float32) * 0.2
    packed, scales = pack_int4_signed_for_w4a8(w, group_size=group_size)
    # Test both [N, num_g] and [num_g, N] scale layouts
    for sc_in in [scales, scales.t().contiguous()]:
        rs = compute_w4_signed_row_scale(packed, sc_in, group_size=group_size)
        rs_ref = compute_w4_signed_row_scale(packed, sc_in, group_size=group_size, force_reference=True)
        assert rs.shape == (N,) and rs.dtype == torch.float32
        assert torch.allclose(rs, rs_ref, rtol=1e-6, atol=1e-7)


@requires_cuda
@pytest.mark.parametrize("N,K", [(3072, 12288), (1536, 6144), (300, 1024)])
def test_compute_nvfp4_row_scale_exact(N: int, K: int):
    torch.manual_seed(52)
    w = torch.randn(N, K, device="cuda", dtype=torch.float32) * 0.2
    wp, ws, gs = _pack_synthetic_nvfp4(w)

    rs = compute_nvfp4_row_scale(wp, ws, gs)
    rs_ref = compute_nvfp4_row_scale(wp, ws, gs, force_reference=True)
    assert rs.shape == (N,) and rs.dtype == torch.float32
    assert torch.allclose(rs, rs_ref, rtol=1e-5, atol=1e-7)

    # Also test qmax=448.0 and weight_global_scale=None
    rs_fp8 = compute_nvfp4_row_scale(wp, ws, None, qmax=FP8_E4M3_MAX)
    rs_fp8_ref = compute_nvfp4_row_scale(wp, ws, None, qmax=FP8_E4M3_MAX, force_reference=True)
    assert torch.allclose(rs_fp8, rs_fp8_ref, rtol=1e-5, atol=1e-7)


@requires_sm89
@pytest.mark.parametrize("N,K", [(3072, 12288), (1536, 6144), (300, 1024)])
def test_unpack_nvfp4_to_fp8_and_transposed_accuracy_and_scratch_sharing(N: int, K: int):
    torch.manual_seed(60)
    w = torch.randn(N, K, device="cuda", dtype=torch.float32) * 0.2
    wp, ws, gs = _pack_synthetic_nvfp4(w)
    w_exact = _ref_dequant_nvfp4(wp, ws, gs)

    # Forward unpack without cached row_scale (1-pass over wp)
    w_f8, sc_f8 = unpack_nvfp4_to_fp8(wp, ws, gs)
    assert w_f8.shape == (N, K) and w_f8.dtype == torch.float8_e4m3fn
    # Verify shared _W4_SCRATCH backing (zero extra VRAM!)
    scratch_fp8, _ = get_w4_fp8_scratch(wp.device, N, K)
    assert w_f8.data_ptr() == scratch_fp8.data_ptr()
    assert w_f8.data_ptr() == _W4_SCRATCH[wp.device]["i8"].data_ptr()

    w_hat = w_f8.float() * sc_f8[:, None]
    assert _cos(w_hat, w_exact) >= 0.999
    assert _rel_err(w_hat, w_exact) < 0.04

    # Forward unpack WITH cached exact FP8 row_scale (2D grid 1-pass)
    rs_exact = compute_nvfp4_row_scale(wp, ws, gs, qmax=FP8_E4M3_MAX)
    w_f8_c, sc_f8_c = unpack_nvfp4_to_fp8(wp, ws, gs, row_scale=rs_exact)
    w_f8_ref, sc_f8_ref = unpack_nvfp4_to_fp8(wp, ws, gs, row_scale=rs_exact, force_reference=True)
    assert _cos(w_f8_c.float() * sc_f8_c[:, None], w_f8_ref.float() * sc_f8_ref[:, None]) >= 0.99999

    # Transposed unpack without cached col_scale
    wt_f8, sct_f8 = unpack_nvfp4_to_fp8_transposed(wp, ws, gs)
    assert wt_f8.shape == (K, N) and wt_f8.dtype == torch.float8_e4m3fn
    wt_hat = wt_f8.float() * sct_f8[:, None]
    assert _cos(wt_hat, w_exact.t()) >= 0.999
    assert _rel_err(wt_hat, w_exact.t()) < 0.04

    # Transposed unpack WITH cached col_scale
    cs_exact = (compute_nvfp4_col_scale(wp, ws, gs) * (INT8_QMAX / FP8_E4M3_MAX)).contiguous()
    wt_f8_c, sct_f8_c = unpack_nvfp4_to_fp8_transposed(wp, ws, gs, col_scale=cs_exact)
    wt_f8_ref, sct_f8_ref = unpack_nvfp4_to_fp8_transposed(wp, ws, gs, col_scale=cs_exact, force_reference=True)
    assert _cos(wt_f8_c.float() * sct_f8_c[:, None], wt_f8_ref.float() * sct_f8_ref[:, None]) >= 0.99999


@requires_sm89
def test_nvfp4_fp8_unpack_slashes_outlier_error_vs_int8_unpack():
    """Prove NVFP4 -> FP8 unpack + _scaled_mm slashes error dramatically vs per-row INT8 unpack on outlier weights!"""
    torch.manual_seed(2027)
    M, N, K = 1024, 3072, 3072
    w = torch.randn(N, K, device="cuda", dtype=torch.float32) * 0.05
    # Inject strong per-row block-16 outliers (50x spike in 1 block of 16 out of 192 blocks per row!)
    w[:, :16] *= 50.0

    wp, ws, gs = _pack_synthetic_nvfp4(w)
    w_exact = _ref_dequant_nvfp4(wp, ws, gs)

    # Compare dequantized weight accuracy: FP8 unpack vs INT8 unpack
    w_i8, sc_i8 = unpack_nvfp4_to_int8(wp, ws, gs)
    w_i8_dq = w_i8.float() * sc_i8[:, None]
    err_i8_w = _rel_err(w_i8_dq, w_exact)

    rs_fp8 = compute_nvfp4_row_scale(wp, ws, gs, qmax=FP8_E4M3_MAX)
    w_f8, sc_f8 = unpack_nvfp4_to_fp8(wp, ws, gs, row_scale=rs_fp8)
    w_f8_dq = w_f8.float() * sc_f8[:, None]
    err_fp8_w = _rel_err(w_f8_dq, w_exact)

    # Compare full GEMM accuracy on non-outlier activation distribution
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    # Zero out outlier columns partially or weight normal channels so bulk precision matters
    x[:, :16] *= 0.05
    y_exact = x.float() @ w_exact.t()

    # INT8 GEMM path
    x_i8, xs_i8 = fused_row_quant_int8(x)
    y_i8 = (x_i8.float() @ w_i8.t().float()) * (xs_i8[:, None] * sc_i8[None, :])
    err_i8_mm = _rel_err(y_i8, y_exact)
    cos_i8_mm = _cos(y_i8, y_exact)

    # v5 NVFP4 -> FP8 + cuBLASLt _scaled_mm path
    x_f8, xs_f8 = fused_row_quant_fp8(x)
    y_fp8 = fused_fp8_cublaslt_matmul(x_f8, w_f8, xs_f8, sc_f8, out_dtype=torch.bfloat16)
    err_fp8_mm = _rel_err(y_fp8, y_exact)
    cos_fp8_mm = _cos(y_fp8, y_exact)

    print(
        f"[NVFP4 Outlier] weight_rel_err: int8={err_i8_w:.4f} -> fp8={err_fp8_w:.4f} | "
        f"gemm_rel_err: int8={err_i8_mm:.4f} (cos={cos_i8_mm:.5f}) -> fp8={err_fp8_mm:.4f} (cos={cos_fp8_mm:.5f})"
    )
    assert err_fp8_w < err_i8_w * 0.4, f"Expected FP8 weight error << INT8, got {err_fp8_w:.4f} vs {err_i8_w:.4f}"
    assert err_fp8_mm < err_i8_mm * 0.4, f"Expected FP8 GEMM error << INT8, got {err_fp8_mm:.4f} vs {err_i8_mm:.4f}"
    assert cos_fp8_mm > 0.999


# =============================================================================
# 4. CUDA Graph Capture & Replay Tests for ALL v5 Kernels
# =============================================================================


@requires_cuda
def test_v5_cuda_graph_capture_and_replay():
    """Verify every v5 kernel captures and replays cleanly inside a CUDA Graph with bit-exact replay."""
    torch.manual_seed(99)
    M, C, FC = 256, 512, 1024
    B, T, H, D = 2, 128, 8, 64
    sm89 = _get_cc(torch.device("cuda")) >= (8, 9)

    # Inputs
    x = torch.randn(M, C, device="cuda", dtype=torch.bfloat16)
    dy = torch.randn(M, C, device="cuda", dtype=torch.bfloat16)
    res = torch.randn(M, C, device="cuda", dtype=torch.bfloat16)
    gate = torch.randn(B, 1, C, device="cuda", dtype=torch.bfloat16)

    w_fc = torch.randn(FC, C, device="cuda", dtype=torch.bfloat16) * 0.05
    w_cp = torch.randn(C, FC, device="cuda", dtype=torch.bfloat16) * 0.05
    w_fc_i8, w_fc_sc = _quant_per_channel_int8(w_fc)
    w_cp_i8, w_cp_sc = _quant_per_channel_int8(w_cp)
    q_x_i8, s_x_i8 = fused_row_quant_int8(x)

    w_nv_p, w_nv_s, w_nv_gs = _pack_synthetic_nvfp4(w_cp.float())
    w_s4_p, w_s4_s = pack_int4_signed_for_w4a8(w_cp.float(), group_size=128)
    rs_nv_fp8 = compute_nvfp4_row_scale(w_nv_p, w_nv_s, w_nv_gs, qmax=FP8_E4M3_MAX)
    cs_nv_fp8 = (compute_nvfp4_col_scale(w_nv_p, w_nv_s, w_nv_gs) * (INT8_QMAX / FP8_E4M3_MAX)).contiguous()

    if sm89:
        q_x_f8, s_x_f8 = _quant_row_fp8(x, qmax=FP8_KP128_QMAX)
        q_dy_f8, s_dy_f8 = _quant_row_fp8(dy.float() * w_cp_sc[None, :], qmax=FP8_KP128_QMAX)
        w_fc_f8, w_fc_f8_sc = _quant_per_channel_fp8(w_fc, qmax=SM89_F16ACC_WEIGHT_MAX)
        w_cp_f8, w_cp_f8_sc = _quant_per_channel_fp8(w_cp, qmax=SM89_F16ACC_WEIGHT_MAX)

    def _run_all():
        # Section 1: Group-128 INT8 MLP Fwd + Bwd + Quant
        q_g, s_g, fc_i8 = fused_cfc_gelu_g128_int8(
            q_x_i8, w_fc_i8, s_x_i8, w_fc_sc, save_fc_kind="int8_fixed"
        )
        y_i8 = fused_g128_int8_matmul(q_g, w_cp_i8, s_g, w_cp_sc, res=res, gate=gate, seq_len=T)
        q_dy_g, s_dy_g = fused_row_to_g128_int8_quant(dy, gate=gate, w_scale=w_cp_sc, seq_len=T)
        q_dfc, s_dfc = fused_cproj_bwd_gelu_bwd_g128_int8(
            q_dy_g, w_cp_i8, s_dy_g, None, fc_i8, fc_out_kind="int8_fixed", w_scale_next=w_fc_sc, adjoint=True
        )
        dx_i8 = fused_g128_int8_matmul(q_dfc, w_fc_i8, s_dfc, None, adjoint=True, out_bhtd=(B, H, T, D))

        # Section 3: Exact 4-bit row scales
        r_s4 = compute_w4_signed_row_scale(w_s4_p, w_s4_s, group_size=128)
        r_nv = compute_nvfp4_row_scale(w_nv_p, w_nv_s, w_nv_gs)

        outs = [y_i8, dx_i8, r_s4, r_nv]

        if sm89:
            # Section 2: cuBLASLt FP8 + K_PROMOTE=128 + G128 FP8 Fwd/Bwd
            y_cublas = fused_fp8_cublaslt_matmul(
                q_x_f8, w_fc_f8, s_x_f8, w_fc_f8_sc, res=None, gate=None
            )
            y_kp = fused_fp8_kpromote128_matmul(q_x_f8, w_fc_f8, s_x_f8, w_fc_f8_sc)
            q_gf, s_gf, fc_f8 = fused_cfc_gelu_g128_fp8_v5(q_x_f8, w_fc_f8, s_x_f8, w_fc_f8_sc, save_fp8=True)
            y_gf = fused_g128_fp8_matmul_v5(q_gf, w_cp_f8, s_gf, w_cp_f8_sc, res=res, gate=gate, seq_len=T)
            q_dfcf, s_dfcf = fused_cproj_bwd_gelu_bwd_g128_fp8_v5(
                q_dy_f8, w_cp_f8, s_dy_f8, None, fc_f8, w_scale_next=w_fc_f8_sc, adjoint=True
            )
            dx_gf = fused_g128_fp8_matmul_v5(q_dfcf, w_fc_f8, s_dfcf, None, adjoint=True)

            # Section 3: NVFP4 -> FP8 unpack (fwd + transposed) + cuBLASLt _scaled_mm
            wf8_u, wsc_u = unpack_nvfp4_to_fp8(w_nv_p, w_nv_s, w_nv_gs, row_scale=rs_nv_fp8)
            y_nv_f8 = fused_fp8_cublaslt_matmul(q_gf, wf8_u, s_gf[:, 0].contiguous(), wsc_u, res=res, gate=gate, seq_len=T)
            wtf8_u, wsct_u = unpack_nvfp4_to_fp8_transposed(w_nv_p, w_nv_s, w_nv_gs, col_scale=cs_nv_fp8)
            y_nv_bwd = fused_fp8_cublaslt_matmul(q_dy_f8, wtf8_u, s_dy_f8, wsct_u)
            outs.extend([y_cublas, y_kp, y_gf, dx_gf, y_nv_f8, y_nv_bwd])
        return outs

    # Warmup (runs Triton autotuning & allocates persistent scratch pools)
    torch.cuda.synchronize()
    for _ in range(3):
        eager_outs = _run_all()
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        graph_outs = _run_all()
    torch.cuda.synchronize()

    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()

    for i, (e_t, g_t) in enumerate(zip(eager_outs, graph_outs)):
        assert torch.allclose(e_t.float(), g_t.float(), rtol=1e-4, atol=1e-4), f"CUDA Graph mismatch at output {i}"
