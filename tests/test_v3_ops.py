"""Comprehensive tests for v3 Theta fused kernels, memory engine, signed W4A8, and reusable CUDA graphs.

Covers:
1. Exact CPU reference parity for all v3 ops (``v3_ops.py``).
2. ``FastInt8W8A8Linear`` / ``FastFp8W8A8Linear`` zero-``W^T`` adjoint backward & ``out_bhtd`` layout.
3. ``FastW4A8Linear`` signed 2's-complement ``[-8, 7]`` packing (``g128`` and ``g64``).
4. ``accelerate_theta`` v3 presets (``low_memory``, ``zero_weight_transpose``, ``activation_checkpointing``, ``w4_group_size=64``).
5. Offline Triton PTX compilation of every v3 kernel for SM 8.9 and SM 8.6 (even when ``CUDA_VISIBLE_DEVICES=""``).
6. Live CUDA parity tests (skipped automatically on CPU-only runs) for all v3 Triton kernels,
   ``GraphedThetaDecoder.update_conditions``, ``GraphedThetaEncoder.update_conditions``,
   and ``activation_checkpointing`` gradient parity.
"""

from __future__ import annotations

import os
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from theta import ThetaConfig, ThetaModel
from theta_kernels import (
    AcceleratedBlock,
    FastFp8W8A8Linear,
    FastInt8W8A8Linear,
    FastW4A8Linear,
    GraphedThetaDecoder,
    GraphedThetaEncoder,
    KernelConfig,
    accelerate_theta,
    fused_fp8_adjoint_matmul,
    fused_gate_res_epilogue,
    fused_gelu_bwd_quant,
    fused_gelu_bwd_quant_v3,
    fused_gelu_quant,
    fused_gelu_quant_save_fp8,
    fused_int32_dequant_res_gate_epilogue,
    fused_int8_adjoint_matmul,
    fused_matmul_bhtd,
    fused_mul_gate_quant,
    fused_mul_gate_quant_v3,
    fused_qk_rmsnorm_bwd_dqkv_quant,
    fused_qk_rmsnorm_bwd_dqkv_quant_from_qk,
    fused_qkv_qk_rmsnorm,
    fused_rel_mse_loss_grad,
    fused_row_quant_fp8,
    fused_row_quant_int8,
    fused_sage_attention_v3,
    fused_w4a8_signed_matmul,
    make_graphed_decoder,
    make_graphed_encoder,
    pack_int4_g128_for_w4a8,
    pack_int4_signed_for_w4a8,
    unpack_int4_g128_for_w4a8,
    unpack_int4_signed_for_w4a8,
)
from theta_kernels.triton_ops import _TRITON_AVAILABLE


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().float().reshape(-1)
    bf = b.detach().float().reshape(-1)
    return float(F.cosine_similarity(af, bf, dim=0).item())


# =============================================================================
# 1. CPU Reference Parity Tests for v3_ops
# =============================================================================


@pytest.mark.parametrize("with_bias", [False, True])
@pytest.mark.parametrize("with_res", [False, True])
@pytest.mark.parametrize("with_gate", [False, True])
def test_fused_int32_dequant_res_gate_epilogue_cpu(with_bias: bool, with_res: bool, with_gate: bool):
    torch.manual_seed(101)
    B, T, N = 2, 16, 64
    M = B * T
    acc = torch.randint(-5000, 5000, (M, N), dtype=torch.int32)
    sa = torch.rand(M) * 0.1 + 1e-3
    sb = torch.rand(N) * 0.1 + 1e-3
    bias = torch.randn(N) if with_bias else None
    res = torch.randn(B, T, N) if with_res else None
    gate = torch.randn(B, 1, N) if with_gate else None

    out = fused_int32_dequant_res_gate_epilogue(
        acc, sa, sb, bias=bias, out_dtype=torch.float32, res=res, gate=gate, seq_len=T
    )
    ref = acc.float() * (sa.view(M, 1) * sb.view(1, N))
    if bias is not None:
        ref = ref + bias.view(1, N)
    if gate is not None:
        ref = ref * gate.expand(B, T, N).reshape(M, N)
    if res is not None:
        ref = res.reshape(M, N) + ref
    assert torch.allclose(out, ref, atol=1e-5, rtol=1e-5)


def test_fused_gate_res_epilogue_cpu():
    torch.manual_seed(102)
    B, T, N = 2, 12, 64
    x = torch.randn(B * T, N)
    res = torch.randn(B, T, N)
    gate = torch.randn(B, 1, N)
    out = fused_gate_res_epilogue(x, res=res, gate=gate, seq_len=T, out_dtype=torch.float32)
    ref = res.reshape(B * T, N) + x * gate.expand(B, T, N).reshape(B * T, N)
    assert torch.allclose(out, ref, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("quant", ["int8", "fp8"])
@pytest.mark.parametrize("use_bhtd", [False, True])
def test_adjoint_and_bhtd_matmuls_cpu(quant: str, use_bhtd: bool):
    torch.manual_seed(103)
    B, H, T, D = 2, 4, 8, 32
    M = B * T
    K, N = 128, H * D
    w = torch.randn(K, N)
    dy = torch.randn(M, K)
    bhtd = (B, H, T, D) if use_bhtd else None

    if quant == "int8":
        amax = w.abs().amax(dim=1).clamp(min=1e-8)
        ws = amax / 127.0
        wq = torch.round(w / ws.unsqueeze(1)).clamp(-127, 127).to(torch.int8)
        dy_q, dy_s = fused_mul_gate_quant_v3(dy, None, quant="int8", w_scale=ws)
        dx = fused_int8_adjoint_matmul(dy_q, wq, dy_s, out_dtype=torch.float32, out_bhtd=bhtd)
    else:
        amax = w.abs().amax(dim=1).clamp(min=1e-12)
        ws = amax / 448.0
        wq = (w / ws.unsqueeze(1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        dy_q, dy_s = fused_mul_gate_quant_v3(dy, None, quant="fp8", w_scale=ws)
        dx = fused_fp8_adjoint_matmul(dy_q, wq, dy_s, out_dtype=torch.float32, out_bhtd=bhtd)

    ref = dy @ (wq.float() * ws.unsqueeze(1))
    if use_bhtd:
        ref = ref.view(B, T, H, D).transpose(1, 2).contiguous()
        assert dx.shape == (B, H, T, D)
    else:
        assert dx.shape == (M, N)
    assert _cos(dx, ref) > 0.999


@pytest.mark.parametrize("group_size", [128, 64])
def test_signed_w4a8_pack_unpack_and_matmul_cpu(group_size: int):
    torch.manual_seed(104)
    M, K, N = 32, 256, 192
    # Include asymmetric [-8, 7] values to verify exact signed 2's-complement recovery
    w = torch.randn(N, K)
    packed, scales = pack_int4_signed_for_w4a8(w, group_size=group_size)
    assert packed.dtype == torch.int8 and packed.shape == (N, K // 2)
    assert scales.dtype == torch.float32 and scales.shape == (N, K // group_size)

    w_dq = unpack_int4_signed_for_w4a8(packed, scales, group_size=group_size, out_dtype=torch.float32)
    assert _cos(w_dq, w) > (0.994 if group_size == 64 else 0.992)

    # Re-packing an already-dequantized signed [-8, 7] matrix must be exact!
    packed2, scales2 = pack_int4_signed_for_w4a8(w_dq, group_size=group_size)
    w_dq2 = unpack_int4_signed_for_w4a8(packed2, scales2, group_size=group_size, out_dtype=torch.float32)
    assert torch.allclose(w_dq2, w_dq, atol=1e-5, rtol=1e-5)

    # Signed g64 beats symmetric g128 fidelity
    p_sym, s_sym = pack_int4_g128_for_w4a8(w)
    w_sym = unpack_int4_g128_for_w4a8(p_sym, s_sym, out_dtype=torch.float32)
    err_signed = (w_dq - w).norm().item()
    err_sym = (w_sym - w).norm().item()
    assert err_signed < err_sym

    x = torch.randn(M, K)
    qx, sx = fused_row_quant_int8(x)
    bias = torch.randn(N)
    y = fused_w4a8_signed_matmul(qx, packed, sx, scales, bias=bias, out_dtype=torch.float32, group_size=group_size)
    y_ref = (qx.float() * sx.unsqueeze(1)) @ w_dq.t() + bias
    assert torch.allclose(y, y_ref, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("quant", ["int8", "fp8"])
def test_qkv_free_qk_rmsnorm_backward_exact_cpu(quant: str):
    torch.manual_seed(105)
    B, T, H, D = 2, 16, 4, 64
    C = H * D
    qkv = torch.randn(B, T, 3 * C)
    qw = torch.rand(D) + 0.5  # strictly non-zero, as in trained Theta models
    kw = torch.rand(D) + 0.5
    q, k, v, q_rstd, k_rstd = fused_qkv_qk_rmsnorm(qkv, qw, kw, H, eps=1e-6, save_rstd=True)
    dq, dk, dv = torch.randn_like(q), torch.randn_like(k), torch.randn_like(v)

    q_ref, s_ref = fused_qk_rmsnorm_bwd_dqkv_quant(dq, dk, dv, qkv, qw, kw, q_rstd, k_rstd, quant=quant)
    q_new, s_new = fused_qk_rmsnorm_bwd_dqkv_quant_from_qk(dq, dk, dv, q, k, qw, kw, q_rstd, k_rstd, quant=quant)
    assert torch.allclose(s_new, s_ref, atol=1e-5, rtol=1e-5)
    assert _cos(q_new.float() * s_new.unsqueeze(-1), q_ref.float() * s_ref.unsqueeze(-1)) > 0.99999

    # Also test fused w_scale multiplication
    ws = torch.rand(3 * C) + 0.1
    q_ws, s_ws = fused_qk_rmsnorm_bwd_dqkv_quant_from_qk(
        dq, dk, dv, q, k, qw, kw, q_rstd, k_rstd, quant=quant, w_scale=ws
    )
    ref_dqkv = (q_ref.float() * s_ref.unsqueeze(-1)) * ws.view(1, 1, 3 * C)
    assert _cos(q_ws.float() * s_ws.unsqueeze(-1), ref_dqkv) > 0.999


@pytest.mark.parametrize("quant", ["int8", "fp8"])
def test_gelu_quant_save_fp8_and_bwd_v3_cpu(quant: str):
    torch.manual_seed(106)
    x = torch.randn(4, 16, 256) * 1.5
    dy = torch.randn_like(x)
    q_ref, s_ref = fused_gelu_quant(x, quant=quant)
    q_new, s_new, x_fp8 = fused_gelu_quant_save_fp8(x, quant=quant)
    assert x_fp8.dtype == torch.float8_e4m3fn and x_fp8.shape == x.shape
    assert torch.equal(q_new, q_ref) and torch.equal(s_new, s_ref)

    dq_ref, ds_ref = fused_gelu_bwd_quant(dy, x, quant=quant)
    dq_fp8, ds_fp8 = fused_gelu_bwd_quant_v3(dy, x_fp8, quant=quant)
    assert _cos(dq_fp8.float() * ds_fp8.unsqueeze(-1), dq_ref.float() * ds_ref.unsqueeze(-1)) > 0.999

    ws = torch.rand(256) + 0.2
    dq_ws, ds_ws = fused_gelu_bwd_quant_v3(dy, x, quant=quant, w_scale=ws)
    ref_ws = (dq_ref.float() * ds_ref.unsqueeze(-1)) * ws.view(1, 1, 256)
    assert _cos(dq_ws.float() * ds_ws.unsqueeze(-1), ref_ws) > 0.999


def test_fused_rel_mse_loss_grad_cpu():
    torch.manual_seed(107)
    B, T, D = 3, 32, 256
    dec = torch.randn(B, T, D, requires_grad=True)
    tok = torch.randn(B, T, D)
    mask = (torch.rand(B, T, D) > 0.2).float()
    denom = ((tok ** 2) * mask).sum((1, 2)).clamp_min(1e-12)

    errors_ref = ((dec - tok) ** 2 * mask).sum((1, 2)) / denom
    errors_ref.sum().backward()

    grad_buf = torch.empty_like(dec.detach())
    g_out, err_out = fused_rel_mse_loss_grad(
        dec.detach(), tok, mask, denom, grad_out=grad_buf, record_err=True
    )
    assert g_out is grad_buf
    assert err_out is not None
    assert torch.allclose(g_out, dec.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(err_out, errors_ref.detach(), atol=1e-5, rtol=1e-5)


def test_fused_sage_attention_v3_cpu():
    torch.manual_seed(108)
    B, T, H, D = 2, 32, 2, 64
    C = H * D
    qkv = torch.randn(B, T, 3 * C)
    qw = torch.ones(D)
    kw = torch.ones(D)
    out = fused_sage_attention_v3(qkv, qw, kw, H, eps=1e-6)
    q, k, v = fused_qkv_qk_rmsnorm(qkv, qw, kw, H, eps=1e-6)
    ref = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, T, C)
    assert torch.allclose(out, ref, atol=1e-5, rtol=1e-4)


# =============================================================================
# 2. Linear Modules (Zero-W^T Adjoint & Signed g64 W4A8) + accelerate_theta
# =============================================================================


@pytest.mark.parametrize("cls,bwd_mode", [(FastInt8W8A8Linear, "int8"), (FastFp8W8A8Linear, "fp8")])
def test_zero_weight_transpose_never_allocates_wt(cls: Any, bwd_mode: str):
    torch.manual_seed(109)
    ref = nn.Linear(128, 256, bias=True)
    mod = cls.from_module(ref, backward_mode=bwd_mode, zero_weight_transpose=True)
    x_ref = torch.randn(2, 16, 128, requires_grad=True)
    x_mod = x_ref.detach().clone().requires_grad_(True)
    dy = torch.randn(2, 16, 256)

    (ref(x_ref) * dy).sum().backward()
    (mod(x_mod) * dy).sum().backward()
    assert _cos(x_mod.grad, x_ref.grad) > 0.998
    # Verify W^T cache was NEVER populated!
    if cls is FastInt8W8A8Linear:
        assert mod._cached_weight_int8_t is None
    else:
        assert mod._cached_weight_fp8_t is None


@pytest.mark.parametrize("group_size", [64, 128])
def test_fast_w4a8_signed_linear_cpu(group_size: int):
    torch.manual_seed(110)
    ref = nn.Linear(256, 384, bias=True)
    mod = FastW4A8Linear.from_module(ref, backward_mode="w4a8", group_size=group_size, signed_packing=True)
    assert mod.weight_packed.dtype == torch.int8
    assert mod.weight_scale.shape == (384, 256 // group_size)
    x = torch.randn(2, 16, 256, requires_grad=True)
    y = mod(x)
    y.sum().backward()
    assert x.grad is not None and x.grad.shape == x.shape
    y_ref = ref(x.detach())
    assert _cos(y, y_ref) > 0.99


@pytest.mark.parametrize("mode,bwd", [("int8", "int8"), ("fp8", "fp8"), ("w4a8", "w4a8")])
def test_accelerate_theta_v3_presets_cpu(mode: str, bwd: str):
    torch.manual_seed(111)
    model = ThetaModel(ThetaConfig(d_model=256, num_layers=1)).eval()
    model.requires_grad_(False)
    accelerate_theta(
        model,
        mode=mode,
        backward_mode=bwd,
        low_memory=True,
        activation_checkpointing=True,
        w4_group_size=64,
        fp8_repack_per_channel=True,
    )
    cfg: KernelConfig = model._theta_kernel_config
    assert cfg.zero_weight_transpose is True
    assert cfg.activation_checkpointing is True
    assert cfg.w4_group_size == 64

    dec_blk = model.autoencoder.decoder.transformer.transformer[0]
    assert isinstance(dec_blk, AcceleratedBlock)
    assert dec_blk.zero_weight_transpose is True
    assert dec_blk.activation_checkpointing is True

    z = torch.randn(1, 16, 128, requires_grad=True)
    pos = torch.zeros(1, 16, 3, dtype=torch.long)
    sig = {"lape": torch.randn(1, 16, 512), "description": torch.randn(1, 512)}
    prep = model.autoencoder._prepare_signals(sig, "decoder", 1)
    conds = model.autoencoder._conditions("decoder", prep)
    out = model.autoencoder.decoder(z, pos, conds)
    out.sum().backward()
    assert z.grad is not None and torch.isfinite(z.grad).all()


# =============================================================================
# 3. Offline Triton PTX Compilation Check (SM 8.9 and SM 8.6)
# =============================================================================


@pytest.mark.skipif(not _TRITON_AVAILABLE, reason="Triton not installed")
@pytest.mark.parametrize("arch", [89, 86])
def test_v3_triton_kernels_compile_offline_ptx(arch: int):
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    import theta_kernels.v3_ops as v3

    target = GPUTarget("cuda", arch, 32)
    i8p, i32p, f32p, bf16p, f16p, f8p = "*i8", "*i32", "*fp32", "*bf16", "*fp16", "*fp8e4nv"

    cases = [
        (
            v3._fused_int32_dequant_res_gate_kernel,
            {
                "acc_ptr": i32p, "sa_ptr": f32p, "sb_ptr": f32p, "bias_ptr": bf16p,
                "res_ptr": bf16p, "gate_ptr": bf16p, "out_ptr": bf16p,
                "M": "i32", "N": "i32", "T": "i32",
                "sacc_m": "i32", "sacc_n": "i32", "sr_m": "i32", "sr_n": "i32",
                "sg_b": "i32", "sg_t": "i32", "sout_m": "i32", "sout_n": "i32",
            },
            {"HAS_BIAS": True, "HAS_RES": True, "HAS_GATE": True, "BM": 32, "BN": 128},
        ),
        (
            v3._fused_gemm_bhtd_kernel.fn,
            {
                "A_ptr": i8p, "B_ptr": i8p, "SA_ptr": f32p, "SB_ptr": f32p, "C_ptr": bf16p,
                "M": "i32", "N": "i32", "K": "i32", "M_BUCKET": "i32", "T": "i32", "H": "i32",
                "sa_m": "i32", "sa_k": "i32", "sb_n": "i32", "sb_k": "i32",
                "sc_b": "i32", "sc_h": "i32", "sc_t": "i32",
            },
            {"D": 128, "IS_FP8": False, "ADJOINT": True, "USE_F16_ACC": False, "EVEN_K": True, "BM": 64, "BN": 64, "BK": 64, "GROUP_M": 8},
        ),
        (
            v3._adjoint_int8_nn_kernel.fn,
            {
                "A_ptr": i8p, "W_ptr": i8p, "SA_ptr": f32p, "C_ptr": bf16p,
                "M": "i32", "N": "i32", "K": "i32", "M_BUCKET": "i32",
                "sa_m": "i32", "sa_k": "i32", "sw_k": "i32", "sw_n": "i32", "sc_m": "i32", "sc_n": "i32",
            },
            {"EVEN_K": True, "BM": 64, "BN": 64, "BK": 64, "GROUP_M": 8},
        ),
        (
            v3._w4a8_signed_gemm_kernel.fn,
            {
                "A_ptr": i8p, "B_packed_ptr": i8p, "SA_ptr": f32p, "SB_ptr": f32p,
                "Bias_ptr": bf16p, "Res_ptr": bf16p, "Gate_ptr": bf16p, "C_ptr": bf16p,
                "M": "i32", "N": "i32", "K": "i32", "M_BUCKET": "i32", "T": "i32",
                "sa_m": "i32", "sa_k": "i32", "sb_n": "i32", "sb_k": "i32",
                "sbs_n": "i32", "sbs_g": "i32", "sr_m": "i32", "sr_n": "i32",
                "sg_b": "i32", "sg_t": "i32", "sc_m": "i32", "sc_n": "i32",
            },
            {"HAS_BIAS": True, "HAS_RES": True, "HAS_GATE": True, "GROUP_SIZE": 64, "BM": 64, "BN": 64, "GROUP_M": 8},
        ),
        (
            v3._w4a8_signed_splitk_kernel.fn,
            {
                "A_ptr": i8p, "B_packed_ptr": i8p, "SA_ptr": f32p, "SB_ptr": f32p, "C_f32_ptr": f32p,
                "M": "i32", "N": "i32", "K": "i32", "M_BUCKET": "i32",
                "sa_m": "i32", "sa_k": "i32", "sb_n": "i32", "sb_k": "i32",
                "sbs_n": "i32", "sbs_g": "i32", "sc_m": "i32", "sc_n": "i32",
            },
            {"GROUP_SIZE": 64, "BM": 64, "BN": 64, "SPLIT_K": 4},
        ),
        (
            v3._fused_qk_rmsnorm_bwd_from_qk_kernel,
            {
                "dq_ptr": bf16p, "dk_ptr": bf16p, "dv_ptr": bf16p, "q_ptr": bf16p, "k_ptr": bf16p,
                "qw_ptr": bf16p, "kw_ptr": bf16p, "q_rstd_ptr": f32p, "k_rstd_ptr": f32p,
                "w_scale_ptr": f32p, "out_q_ptr": i8p, "out_s_ptr": f32p,
                "sdq_b": "i32", "sdq_h": "i32", "sdq_t": "i32",
                "sdk_b": "i32", "sdk_h": "i32", "sdk_t": "i32",
                "sdv_b": "i32", "sdv_h": "i32", "sdv_t": "i32",
                "sq_b": "i32", "sq_h": "i32", "sq_t": "i32",
                "sk_b": "i32", "sk_h": "i32", "sk_t": "i32",
                "stride_out": "i32", "H": "i32", "T": "i32",
            },
            {"D": 128, "IS_FP8": False, "HAS_W_SCALE": True, "BLOCK_C": 1024},
        ),
        (
            v3._fused_mul_gate_quant_v3_kernel,
            {
                "dy_ptr": bf16p, "gate_ptr": bf16p, "w_scale_ptr": f32p,
                "out_q_ptr": i8p, "out_s_ptr": f32p,
                "stride_dy": "i32", "stride_q": "i32", "stride_g_b": "i32", "stride_g_t": "i32",
                "T": "i32", "C": "i32",
            },
            {"HAS_GATE": True, "HAS_W_SCALE": True, "IS_FP8": False, "BLOCK_SIZE": 1024},
        ),
        (
            v3._sage_prep_qkv_singlepass_kernel,
            {
                "qkv_ptr": bf16p, "qw_ptr": bf16p, "kw_ptr": bf16p,
                "q_i8_ptr": i8p, "q_s_ptr": f32p, "k_i8_ptr": i8p, "k_s_ptr": f32p, "v_f16_ptr": f16p,
                "sqkv_b": "i32", "sqkv_t": "i32", "sq_b": "i32", "sq_h": "i32", "sq_t": "i32",
                "H": "i32", "T": "i32", "C": "i32", "eps": "fp32", "sm_scale_log2": "fp32",
            },
            {"D": 128, "BLK": 64},
        ),
        (
            v3._sage_attn_v3_fwd_kernel.fn,
            {
                "Q_ptr": i8p, "K_ptr": i8p, "V_ptr": f16p, "Qs_ptr": f32p, "Ks_ptr": f32p, "Out_ptr": bf16p,
                "sq_b": "i32", "sq_h": "i32", "sq_t": "i32",
                "so_b": "i32", "so_t": "i32", "so_h": "i32", "T": "i32", "H": "i32",
            },
            {"D": 128, "BM": 128, "BN": 64},
        ),
        (
            v3._fused_rel_mse_loss_grad_kernel,
            {
                "dec_ptr": bf16p, "tok_ptr": f32p, "mask_ptr": f32p, "denom_ptr": f32p,
                "grad_ptr": bf16p, "err_out_ptr": f32p,
                "B": "i32", "T": "i32", "D": "i32",
                "sdec_b": "i32", "sdec_t": "i32", "stok_b": "i32", "stok_t": "i32",
                "smask_b": "i32", "smask_t": "i32", "sgrad_b": "i32", "sgrad_t": "i32",
            },
            {"BLOCK_D": 256, "RECORD_ERR": True},
        ),
    ]

    if arch >= 89:
        cases.extend(
            [
                (
                    v3._adjoint_fp8_nn_kernel.fn,
                    {
                        "A_ptr": f8p, "W_ptr": f8p, "SA_ptr": f32p, "C_ptr": bf16p,
                        "M": "i32", "N": "i32", "K": "i32", "M_BUCKET": "i32",
                        "sa_m": "i32", "sa_k": "i32", "sw_k": "i32", "sw_n": "i32", "sc_m": "i32", "sc_n": "i32",
                    },
                    {"USE_F16_ACC": True, "EVEN_K": True, "BM": 64, "BN": 64, "BK": 64, "GROUP_M": 8},
                ),
                (
                    v3._fused_gelu_quant_save_fp8_kernel,
                    {
                        "x_ptr": bf16p, "q_ptr": i8p, "s_ptr": f32p, "x_fp8_ptr": f8p,
                        "stride_x": "i32", "stride_q": "i32", "stride_xf": "i32", "C": "i32",
                    },
                    {"IS_FP8": False, "BLOCK_C": 1024},
                ),
                (
                    v3._fused_gelu_bwd_quant_v3_kernel,
                    {
                        "dy_ptr": bf16p, "x_ptr": f8p, "w_scale_ptr": f32p, "q_ptr": f8p, "s_ptr": f32p,
                        "stride_dy": "i32", "stride_x": "i32", "stride_q": "i32", "C": "i32",
                    },
                    {"IS_FP8": True, "HAS_W_SCALE": True, "BLOCK_C": 1024},
                ),
            ]
        )

    for fn, sig, consts in cases:
        src = ASTSource(fn=fn, signature=sig, constexprs=consts)
        compiled = triton.compile(src, target=target)
        assert len(compiled.asm["ptx"]) > 100


# =============================================================================
# 4. Live CUDA Parity Tests (automatically skipped when CUDA_VISIBLE_DEVICES="")
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for live GPU kernel tests")
@pytest.mark.parametrize("mode,bwd,low_mem,ckpt", [
    ("int8", "int8", False, False),
    ("int8", "int8", True, False),
    ("int8", "int8", True, True),
    ("fp8", "fp8", False, False),
    ("fp8", "fp8", True, False),
    ("w4a8", "w4a8", False, False),
])
def test_gpu_end_to_end_block_and_reusable_graphs(mode: str, bwd: str, low_mem: bool, ckpt: bool):
    dev = torch.device("cuda")
    cc = torch.cuda.get_device_capability(dev)
    if mode == "fp8" and cc < (8, 9):
        pytest.skip("FP8 requires SM89+")

    torch.manual_seed(202)
    base = ThetaModel(ThetaConfig(d_model=512, num_layers=2, n_head=8)).eval().to(device=dev, dtype=torch.bfloat16)
    base.requires_grad_(False)
    import copy

    acc_model = copy.deepcopy(base)
    accelerate_theta(
        acc_model,
        mode=mode,
        backward_mode=bwd,
        fp8_repack_per_channel=True,
        fp8_sm89_f16_accum=(cc == (8, 9)),
        attention_mode="sage",
        low_memory=low_mem,
        activation_checkpointing=ckpt,
        w4_group_size=64,
    )

    B, T = 2, 256
    z1 = torch.randn(B, T, 128, device=dev, dtype=torch.bfloat16)
    pos1 = torch.randint(0, 32, (B, T, 3), device=dev)
    sig1 = {
        "lape": torch.randn(B, T, 512, device=dev, dtype=torch.bfloat16),
        "description": torch.randn(B, 512, device=dev, dtype=torch.bfloat16),
    }

    # 1. Reference BF16 fwd + bwd
    z_ref = z1.clone().requires_grad_(True)
    prep_r = base.autoencoder._prepare_signals(sig1, "decoder", B)
    conds_r = base.autoencoder._conditions("decoder", prep_r)
    out_ref = base.autoencoder.decoder(z_ref, pos1, conds_r)
    dout = torch.randn_like(out_ref)
    (out_ref * dout).sum().backward()

    # 2. Accelerated eager fwd + bwd
    z_acc = z1.clone().requires_grad_(True)
    prep_a = acc_model.autoencoder._prepare_signals(sig1, "decoder", B)
    conds_a = {k: [t.detach() for t in v] for k, v in acc_model.autoencoder._conditions("decoder", prep_a).items()}
    out_acc = acc_model.autoencoder.decoder(z_acc, pos1, conds_a)
    (out_acc * dout).sum().backward()

    min_cos = 0.985 if mode == "w4a8" else 0.997
    assert _cos(out_acc, out_ref) > min_cos
    assert _cos(z_acc.grad, z_ref.grad) > (0.98 if mode == "w4a8" else 0.995)

    # 3. Reusable GraphedThetaDecoder + update_conditions on a SECOND batch!
    gdec = make_graphed_decoder(acc_model.autoencoder, z1, pos1, sig1, capture_inf=True)
    out_g1 = gdec.replay_fwd_static(z1).clone()
    dz_g1 = gdec.replay_bwd_static(dout).clone()
    assert _cos(out_g1, out_acc) > 0.9999
    assert _cos(dz_g1, z_acc.grad) > 0.9999

    # Batch 2 with completely different positions & signals -> in-place update_conditions!
    z2 = torch.randn_like(z1)
    pos2 = torch.randint(0, 32, (B, T, 3), device=dev)
    sig2 = {
        "lape": torch.randn_like(sig1["lape"]),
        "description": torch.randn_like(sig1["description"]),
    }
    prep2 = acc_model.autoencoder._prepare_signals(sig2, "decoder", B)
    conds2 = {k: [t.detach() for t in v] for k, v in acc_model.autoencoder._conditions("decoder", prep2).items()}
    gdec.update_conditions(pos2, conds2)

    z2_eager = z2.clone().requires_grad_(True)
    out_e2 = acc_model.autoencoder.decoder(z2_eager, pos2, conds2)
    (out_e2 * dout).sum().backward()

    out_g2 = gdec.replay_fwd_static(z2).clone()
    dz_g2 = gdec.replay_bwd_static(dout).clone()
    assert _cos(out_g2, out_e2) > 0.9999
    assert _cos(dz_g2, z2_eager.grad) > 0.9999

    # 4. Reusable GraphedThetaEncoder + update_conditions!
    tok1 = torch.randn(B, T, 256, device=dev, dtype=torch.bfloat16)
    esig1 = {"lape": sig1["lape"]}
    genc = make_graphed_encoder(acc_model.autoencoder, tok1, pos1, esig1)
    enc_g1 = genc(tok1)
    with torch.no_grad():
        ep1 = acc_model.autoencoder._prepare_signals(esig1, "encoder", B)
        ec1 = acc_model.autoencoder._conditions("encoder", ep1)
        enc_e1 = acc_model.autoencoder.encoder(tok1, pos1, ec1)
        if acc_model.autoencoder.sampler is not None:
            enc_e1 = acc_model.autoencoder.sampler(enc_e1)
    assert _cos(enc_g1, enc_e1) > 0.9999

    tok2 = torch.randn_like(tok1)
    esig2 = {"lape": sig2["lape"]}
    with torch.no_grad():
        ep2 = acc_model.autoencoder._prepare_signals(esig2, "encoder", B)
        ec2 = {k: [t.detach() for t in v] for k, v in acc_model.autoencoder._conditions("encoder", ep2).items()}
        genc.update_conditions(pos2, ec2)
        enc_g2 = genc(tok2)
        enc_e2 = acc_model.autoencoder.encoder(tok2, pos2, ec2)
        if acc_model.autoencoder.sampler is not None:
            enc_e2 = acc_model.autoencoder.sampler(enc_e2)
    assert _cos(enc_g2, enc_e2) > 0.9999
