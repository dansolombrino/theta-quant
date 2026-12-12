"""CPU-only unit tests for ``theta_kernels.fast_ops``, ``FastW4A8Linear`` and the upgraded ``accelerate_theta``.

Covers offline SM 8.9 PTX compilation of every new Triton kernel, exact parity of the CPU
reference paths against PyTorch math/autograd, and end-to-end W4A8 / SM89-FP8 / Sage
acceleration of a tiny synthetic ``ThetaModel``.

Run with::

    CUDA_VISIBLE_DEVICES="" pytest hf_release/tests/test_fast_ops.py -v
"""

from __future__ import annotations

import copy

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from specs import is_core_transformer_linear
from theta import ThetaConfig, ThetaModel, WeightSpacePipeline
from theta.model.gpt_transformer import AdaLNHead, Block, RMSNorm
from theta.model.position import ProjectedSinusoidalPositionEmbeddings
from theta.pipeline_weight_space import PIPELINE_CONFIG
from theta_kernels import (
    SM89_F16ACC_WEIGHT_MAX,
    AcceleratedBlock,
    FastFp8W8A8Linear,
    FastInt8W8A8Linear,
    FastW4A8Linear,
    KernelConfig,
    accelerate_theta,
    fused_adaln_ln_bwd_add,
    fused_fp8_matmul,
    fused_gelu_bwd_quant,
    fused_gelu_quant,
    fused_int8_matmul,
    fused_ln_adaln_quant,
    fused_mul_gate_quant,
    fused_qk_rmsnorm_bwd_dqkv_quant,
    fused_qkv_qk_rmsnorm,
    fused_row_quant_fp8,
    fused_row_quant_int8,
    fused_sage_attention_from_qkv,
    fused_transpose_row_quant,
    fused_w4a8_int4_g128_matmul,
    pack_int4_g128_for_w4a8,
    unpack_int4_g128_for_w4a8,
)
from theta_kernels import fast_ops
from theta_kernels.accelerate import _dedup_condition_rows, _patch_pos_columns_slice
from theta_kernels.triton_ops import FP8_E4M3_MAX, INT8_MIN_SCALE, INT8_QMAX

FP16_MAX = 65504.0


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.detach().double().reshape(-1), b.detach().double().reshape(-1), dim=0).item())


def _assert_rowwise_int8_matches(q: torch.Tensor, s: torch.Tensor, ref: torch.Tensor) -> None:
    """Assert ``(q, s)`` is the rowwise symmetric INT8 quantization of ``ref`` up to float rounding.

    Scale must equal ``amax(ref) / 127`` and every dequantized element must lie within half a
    quantization step (+ a tiny ULP slack) of ``ref``.
    """
    assert q.dtype == torch.int8
    assert s.dtype == torch.float32
    assert q.shape == ref.shape
    assert s.shape == ref.shape[:-1]
    ref32 = ref.detach().float()
    s_ref = torch.clamp(ref32.abs().amax(dim=-1) / INT8_QMAX, min=INT8_MIN_SCALE)
    assert torch.allclose(s, s_ref, rtol=1e-5, atol=0.0)
    err = (q.float() * s.unsqueeze(-1) - ref32).abs()
    assert (err <= 0.5 * s.unsqueeze(-1) * (1.0 + 1e-3) + 1e-7).all()


# =============================================================================
# 1. Offline SM 8.9 PTX compilation of every new Triton kernel
# =============================================================================

_GEMM_EPI_SIG_TAIL = {
    "M": "i32", "N": "i32", "K": "i32", "M_BUCKET": "i32", "T": "i32",
    "sa_m": "i32", "sa_k": "i32", "sb_n": "i32", "sb_k": "i32",
    "sr_m": "i32", "sr_n": "i32", "sg_b": "i32", "sg_t": "i32",
    "sc_m": "i32", "sc_n": "i32",
}


def _compile_cases() -> list[tuple[str, object, dict[str, str], dict[str, object]]]:
    cases: list[tuple[str, object, dict[str, str], dict[str, object]]] = []
    for has_res, has_gate in ((False, False), (True, True)):
        cases.append((
            f"int8_gemm_res{int(has_res)}_gate{int(has_gate)}",
            fast_ops._fused_int8_gemm_kernel.fn,
            {
                "A_ptr": "*i8", "B_ptr": "*i8", "SA_ptr": "*fp32", "SB_ptr": "*fp32",
                "Bias_ptr": "*bf16", "Res_ptr": "*bf16", "Gate_ptr": "*bf16", "C_ptr": "*bf16",
                **_GEMM_EPI_SIG_TAIL,
            },
            {
                "HAS_BIAS": True, "HAS_RES": has_res, "HAS_GATE": has_gate, "EVEN_K": True,
                "BM": 128, "BN": 128, "BK": 64, "GROUP_M": 8,
            },
        ))
        cases.append((
            f"fp8_f16acc_gemm_res{int(has_res)}_gate{int(has_gate)}",
            fast_ops._fused_fp8_f16acc_gemm_kernel.fn,
            {
                "A_ptr": "*fp8e4nv", "B_ptr": "*fp8e4nv", "SA_ptr": "*fp32", "SB_ptr": "*fp32",
                "Bias_ptr": "*bf16", "Res_ptr": "*bf16", "Gate_ptr": "*bf16", "C_ptr": "*bf16",
                **_GEMM_EPI_SIG_TAIL,
            },
            {
                "HAS_BIAS": False, "HAS_RES": has_res, "HAS_GATE": has_gate, "EVEN_K": False,
                "BM": 128, "BN": 128, "BK": 64, "GROUP_M": 8,
            },
        ))
        cases.append((
            f"w4a8_int4_g128_gemm_res{int(has_res)}_gate{int(has_gate)}",
            fast_ops._fused_w4a8_int4_g128_gemm_kernel.fn,
            {
                "A_ptr": "*i8", "B_packed_ptr": "*u8", "SA_ptr": "*fp32", "SB_ptr": "*fp32",
                "Bias_ptr": "*bf16", "Res_ptr": "*bf16", "Gate_ptr": "*bf16", "C_ptr": "*bf16",
                "M": "i32", "N": "i32", "K": "i32", "M_BUCKET": "i32", "T": "i32",
                "sa_m": "i32", "sa_k": "i32", "sb_n": "i32", "sb_k": "i32",
                "sbs_n": "i32", "sbs_g": "i32",
                "sr_m": "i32", "sr_n": "i32", "sg_b": "i32", "sg_t": "i32",
                "sc_m": "i32", "sc_n": "i32",
            },
            {"HAS_BIAS": True, "HAS_RES": has_res, "HAS_GATE": has_gate, "BM": 64, "BN": 128, "GROUP_M": 8},
        ))

    cases.append((
        "block128_fp8_f16acc_gemm",
        fast_ops._w8a8_block128_fp8_f16acc_kernel.fn,
        {
            "a_ptr": "*fp8e4nv", "b_ptr": "*fp8e4nv", "c_ptr": "*bf16",
            "as_ptr": "*fp32", "bs_ptr": "*fp32", "bias_ptr": "*bf16",
            "M": "i32", "N": "i32", "K": "i32", "M_BUCKET": "i32",
            "sam": "i32", "sak": "i32", "sbn": "i32", "sbk": "i32", "scm": "i32", "scn": "i32",
            "sasm": "i32", "sask": "i32", "sbsn": "i32", "sbsk": "i32",
        },
        {"HAS_BIAS": True, "BM": 128, "BN": 128, "BK": 64, "GROUP_M": 8},
    ))

    for is_fp8 in (False, True):
        qty = "*fp8e4nv" if is_fp8 else "*i8"
        tag = "fp8" if is_fp8 else "int8"
        cases.append((
            f"ln_adaln_quant_unified_{tag}",
            fast_ops._fused_ln_adaln_quant_unified_kernel,
            {
                "x_ptr": "*bf16", "w_ptr": "*bf16", "b_ptr": "*bf16",
                "shift_ptr": "*bf16", "scale_ptr": "*bf16",
                "out_q_ptr": qty, "out_scale_ptr": "*fp32", "mean_ptr": "*fp32", "rstd_ptr": "*fp32",
                "stride_x_row": "i32", "stride_out_row": "i32",
                "stride_shift_b": "i32", "stride_shift_t": "i32",
                "stride_scale_b": "i32", "stride_scale_t": "i32",
                "T": "i32", "C": "i32", "eps": "fp32",
            },
            {
                "HAS_WEIGHT": True, "HAS_BIAS": True, "HAS_ADALN": True,
                "IS_FP8": is_fp8, "SAVE_STATS": True, "BLOCK_SIZE": 2048,
            },
        ))
        cases.append((
            f"mul_gate_quant_{tag}",
            fast_ops._fused_mul_gate_quant_kernel,
            {
                "dy_ptr": "*bf16", "gate_ptr": "*bf16", "out_q_ptr": qty, "out_s_ptr": "*fp32",
                "stride_dy": "i32", "stride_q": "i32", "stride_g_b": "i32", "stride_g_t": "i32",
                "T": "i32", "C": "i32",
            },
            {"HAS_GATE": True, "IS_FP8": is_fp8, "BLOCK_SIZE": 2048},
        ))
        cases.append((
            f"gelu_quant_1pass_{tag}",
            fast_ops._fused_gelu_quant_1pass_kernel,
            {
                "x_ptr": "*bf16", "q_ptr": qty, "s_ptr": "*fp32",
                "stride_x": "i32", "stride_q": "i32", "C": "i32",
            },
            {"IS_FP8": is_fp8, "BLOCK_C": 8192},
        ))
        cases.append((
            f"gelu_bwd_quant_1pass_{tag}",
            fast_ops._fused_gelu_bwd_quant_1pass_kernel,
            {
                "dy_ptr": "*bf16", "x_ptr": "*bf16", "q_ptr": qty, "s_ptr": "*fp32",
                "stride_dy": "i32", "stride_x": "i32", "stride_q": "i32", "C": "i32",
            },
            {"IS_FP8": is_fp8, "BLOCK_C": 8192},
        ))
        cases.append((
            f"transpose_row_quant_{tag}",
            fast_ops._fused_transpose_row_quant_kernel,
            {
                "y_ptr": "*bf16", "q_ptr": qty, "s_ptr": "*fp32",
                "sy_b": "i32", "sy_h": "i32", "sy_t": "i32", "stride_q": "i32",
                "H": "i32", "T": "i32",
            },
            {"D": 128, "IS_FP8": is_fp8, "BLOCK_C": 2048},
        ))
        cases.append((
            f"qk_rmsnorm_bwd_dqkv_quant_{tag}",
            fast_ops._fused_qk_rmsnorm_bwd_dqkv_quant_kernel,
            {
                "dq_ptr": "*bf16", "dk_ptr": "*bf16", "dv_ptr": "*bf16", "qkv_ptr": "*bf16",
                "qw_ptr": "*bf16", "kw_ptr": "*bf16", "q_rstd_ptr": "*fp32", "k_rstd_ptr": "*fp32",
                "out_q_ptr": qty, "out_s_ptr": "*fp32",
                "sdq_b": "i32", "sdq_h": "i32", "sdq_t": "i32",
                "sdk_b": "i32", "sdk_h": "i32", "sdk_t": "i32",
                "sdv_b": "i32", "sdv_h": "i32", "sdv_t": "i32",
                "sqkv_b": "i32", "sqkv_t": "i32", "stride_out": "i32",
                "H": "i32", "T": "i32",
            },
            {"D": 128, "IS_FP8": is_fp8, "BLOCK_C": 2048},
        ))

    cases.append((
        "adaln_ln_bwd_add",
        fast_ops._fused_adaln_ln_bwd_add_kernel,
        {
            "dy_ptr": "*bf16", "x_ptr": "*bf16", "mean_ptr": "*fp32", "rstd_ptr": "*fp32",
            "w_ptr": "*bf16", "scale_ptr": "*bf16", "dx_res_ptr": "*bf16", "dx_out_ptr": "*bf16",
            "stride_dy": "i32", "stride_x": "i32", "stride_res": "i32", "stride_out": "i32",
            "stride_scale_b": "i32", "stride_scale_t": "i32", "T": "i32", "C": "i32",
        },
        {"HAS_WEIGHT": False, "HAS_ADALN": True, "HAS_DX_RES": True, "BLOCK_SIZE": 2048},
    ))
    for save_rstd in (False, True):
        cases.append((
            f"qkv_qk_rmsnorm_save{int(save_rstd)}",
            fast_ops._fused_qkv_qk_rmsnorm_kernel,
            {
                "qkv_ptr": "*bf16", "qw_ptr": "*bf16", "kw_ptr": "*bf16",
                "q_out_ptr": "*bf16", "k_out_ptr": "*bf16", "v_out_ptr": "*bf16",
                "q_rstd_ptr": "*fp32", "k_rstd_ptr": "*fp32",
                "stride_qkv_b": "i32", "stride_qkv_t": "i32",
                "H": "i32", "T": "i32", "C": "i32", "D": "i32", "eps": "fp32",
            },
            {"SAVE_RSTD": save_rstd, "BLOCK_D": 128},
        ))
    cases.append((
        "sage_qkv_rmsnorm_quant_q_v",
        fast_ops._sage_qkv_rmsnorm_quant_q_v_kernel,
        {
            "qkv_ptr": "*bf16", "qw_ptr": "*bf16", "q_i8_ptr": "*i8", "q_s_ptr": "*fp32", "v_f16_ptr": "*fp16",
            "sqkv_b": "i32", "sqkv_t": "i32",
            "sq_b": "i32", "sq_h": "i32", "sq_t": "i32",
            "sv_b": "i32", "sv_h": "i32", "sv_t": "i32",
            "H": "i32", "T": "i32", "C": "i32", "eps": "fp32", "sm_scale_log2": "fp32",
        },
        {"D": 128, "BLK_Q": 128},
    ))
    cases.append((
        "sage_k_rmsnorm_quant",
        fast_ops._sage_k_rmsnorm_quant_kernel,
        {
            "qkv_ptr": "*bf16", "kw_ptr": "*bf16", "k_i8_ptr": "*i8", "k_s_ptr": "*fp32",
            "sqkv_b": "i32", "sqkv_t": "i32",
            "sk_b": "i32", "sk_h": "i32", "sk_t": "i32",
            "H": "i32", "T": "i32", "C": "i32", "eps": "fp32",
        },
        {"D": 128, "BLK_K": 64},
    ))
    for d in (64, 128):
        cases.append((
            f"sage_attn_int8_fp16_fwd_d{d}",
            fast_ops._sage_attn_int8_fp16_fwd_kernel.fn,
            {
                "Q_ptr": "*i8", "K_ptr": "*i8", "V_ptr": "*fp16",
                "Qs_ptr": "*fp32", "Ks_ptr": "*fp32", "Out_ptr": "*bf16",
                "sq_b": "i32", "sq_h": "i32", "sq_t": "i32",
                "sk_b": "i32", "sk_h": "i32", "sk_t": "i32",
                "sv_b": "i32", "sv_h": "i32", "sv_t": "i32",
                "so_b": "i32", "so_t": "i32", "so_h": "i32",
                "T": "i32", "H": "i32",
            },
            {"D": d, "BM": 128, "BN": 64},
        ))
    return cases


_COMPILE_CASES = _compile_cases()


def test_new_triton_kernels_are_jit_functions():
    import triton

    autotuned = (
        "_fused_int8_gemm_kernel",
        "_fused_fp8_f16acc_gemm_kernel",
        "_fused_w4a8_int4_g128_gemm_kernel",
        "_sage_attn_int8_fp16_fwd_kernel",
        "_w8a8_block128_fp8_f16acc_kernel",
    )
    for name in autotuned:
        k = getattr(fast_ops, name)
        assert isinstance(k, triton.runtime.Autotuner), name
        assert isinstance(k.fn, triton.runtime.JITFunction), name
    plain = (
        "_fused_ln_adaln_quant_unified_kernel",
        "_fused_adaln_ln_bwd_add_kernel",
        "_fused_mul_gate_quant_kernel",
        "_fused_gelu_quant_1pass_kernel",
        "_fused_gelu_bwd_quant_1pass_kernel",
        "_fused_qkv_qk_rmsnorm_kernel",
        "_fused_transpose_row_quant_kernel",
        "_fused_qk_rmsnorm_bwd_dqkv_quant_kernel",
        "_sage_qkv_rmsnorm_quant_q_v_kernel",
        "_sage_k_rmsnorm_quant_kernel",
    )
    for name in plain:
        assert isinstance(getattr(fast_ops, name), triton.runtime.JITFunction), name


@pytest.mark.parametrize("name,fn,sig,consts", _COMPILE_CASES, ids=[c[0] for c in _COMPILE_CASES])
def test_fast_ops_kernel_offline_compile_sm89_ptx(name: str, fn, sig: dict[str, str], consts: dict[str, object]):
    """Compile each new fast_ops kernel offline to SM 8.9 (RTX 4090) PTX without a GPU."""
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource, compile as triton_compile

    compiled = triton_compile(ASTSource(fn=fn, signature=sig, constexprs=consts), target=GPUTarget("cuda", 89, 32))
    ptx = compiled.asm["ptx"]
    assert len(ptx) > 0, f"Empty PTX for {name}"
    assert ".target sm_89" in ptx


# =============================================================================
# 2. Fused GEMMs: INT8, SM89 FP8 (FP16-accum), packed INT4 g128 W4A8
# =============================================================================


def _epilogue_ref(acc: torch.Tensor, bias, gate, res, B: int, T: int) -> torch.Tensor:
    y = acc
    if bias is not None:
        y = y + bias.double()
    if gate is not None:
        y = y * gate.double().expand(B, T, y.shape[-1]).reshape(B * T, -1)
    if res is not None:
        y = res.double().reshape(B * T, -1) + y
    return y


_EPILOGUES = [
    pytest.param(False, False, None, id="plain"),
    pytest.param(True, False, None, id="bias"),
    pytest.param(False, True, None, id="res"),
    pytest.param(True, True, "bcast", id="bias_res_gate_B1N"),
    pytest.param(False, True, "full", id="res_gate_BTN"),
    pytest.param(False, False, "bcast", id="gate_only_B1N"),
]


def _make_epilogue_tensors(B: int, T: int, N: int, with_bias: bool, with_res: bool, gate_kind):
    bias = torch.randn(N) if with_bias else None
    res = torch.randn(B, T, N) if with_res else None
    if gate_kind == "bcast":
        gate = torch.randn(B, 1, N)
    elif gate_kind == "full":
        gate = torch.randn(B, T, N)
    else:
        gate = None
    return bias, res, gate


@pytest.mark.parametrize("with_bias,with_res,gate_kind", _EPILOGUES)
def test_fused_int8_matmul_epilogue_parity(with_bias: bool, with_res: bool, gate_kind):
    torch.manual_seed(20)
    B, T, K, N = 2, 8, 256, 128
    M = B * T
    a = torch.randint(-127, 128, (M, K), dtype=torch.int8)
    b = torch.randint(-127, 128, (N, K), dtype=torch.int8)
    sa = torch.rand(M) * 1e-2 + 1e-4
    sb = torch.rand(N) * 1e-2 + 1e-4
    bias, res, gate = _make_epilogue_tensors(B, T, N, with_bias, with_res, gate_kind)

    out = fused_int8_matmul(a, b, sa, sb, bias=bias, out_dtype=torch.float32, res=res, gate=gate, seq_len=T)
    acc = (a.double() @ b.double().t()) * (sa.double()[:, None] * sb.double()[None, :])
    ref = _epilogue_ref(acc, bias, gate, res, B, T)
    assert out.dtype == torch.float32 and out.shape == (M, N)
    assert torch.allclose(out.double(), ref, atol=1e-4, rtol=1e-5)

    out_bf16 = fused_int8_matmul(a, b, sa, sb, bias=bias, res=res, gate=gate, seq_len=T, force_reference=True)
    assert out_bf16.dtype == torch.bfloat16
    assert torch.allclose(out_bf16.double(), ref, atol=5e-2, rtol=1e-2)


def test_sm89_f16acc_weight_max_cannot_overflow_fp16():
    assert SM89_F16ACC_WEIGHT_MAX == 1.75
    # Worst-case |dot| of one BK=64 tile with |a| <= 448 (E4M3 max) and |b| <= 1.75 stays < FP16 max.
    assert 64 * FP8_E4M3_MAX * SM89_F16ACC_WEIGHT_MAX < FP16_MAX
    # Using the full E4M3 range for weights would overflow the FP16 accumulator.
    assert 64 * FP8_E4M3_MAX * FP8_E4M3_MAX > FP16_MAX
    # 1.75 is exactly representable in E4M3 (no rounding past the bound).
    w = torch.tensor([SM89_F16ACC_WEIGHT_MAX, -SM89_F16ACC_WEIGHT_MAX])
    assert torch.equal(w.to(torch.float8_e4m3fn).float(), w)


@pytest.mark.parametrize("with_bias,with_res,gate_kind", _EPILOGUES)
def test_fused_fp8_matmul_sm89_weight_scaling_parity(with_bias: bool, with_res: bool, gate_kind):
    torch.manual_seed(21)
    B, T, K, N = 2, 8, 256, 128
    M = B * T
    x = torch.randn(M, K)
    w = torch.randn(N, K) * 0.05

    a_fp8, sa = fused_row_quant_fp8(x)
    sb = torch.clamp(w.abs().amax(dim=1) / SM89_F16ACC_WEIGHT_MAX, min=1e-12)
    b_fp8 = (w / sb[:, None]).clamp(-SM89_F16ACC_WEIGHT_MAX, SM89_F16ACC_WEIGHT_MAX).to(torch.float8_e4m3fn)
    assert a_fp8.float().abs().max() <= FP8_E4M3_MAX
    assert b_fp8.float().abs().max() <= SM89_F16ACC_WEIGHT_MAX

    # Emulate the SM89 staged accumulation: each BK=64 tile is accumulated in FP16, then promoted.
    a32, b32 = a_fp8.float(), b_fp8.float()
    staged = torch.zeros(M, N)
    for k0 in range(0, K, 64):
        tile = a32[:, k0:k0 + 64] @ b32[:, k0:k0 + 64].t()
        assert tile.abs().max() < FP16_MAX
        tile16 = tile.half()
        assert torch.isfinite(tile16).all()
        staged += tile16.float()

    bias, res, gate = _make_epilogue_tensors(B, T, N, with_bias, with_res, gate_kind)
    for use_f16_accum in (True, False):
        out = fused_fp8_matmul(
            a_fp8, b_fp8, sa, sb, bias=bias, out_dtype=torch.float32,
            res=res, gate=gate, seq_len=T, use_f16_accum=use_f16_accum,
        )
        acc = (a32.double() @ b32.double().t()) * (sa.double()[:, None] * sb.double()[None, :])
        ref = _epilogue_ref(acc, bias, gate, res, B, T)
        assert out.shape == (M, N)
        assert torch.allclose(out.double(), ref, atol=1e-4, rtol=1e-4)

    # The staged FP16 accumulation stays numerically faithful to FP32 accumulation.
    assert _cos_sim(staged * sa[:, None] * sb[None, :], (a32 @ b32.t()) * sa[:, None] * sb[None, :]) > 0.99999
    # And the 1.75-scaled FP8 weights still approximate the FP32 linear.
    plain = fused_fp8_matmul(a_fp8, b_fp8, sa, sb, out_dtype=torch.float32)
    assert _cos_sim(plain, x @ w.t()) > 0.99


def test_pack_unpack_int4_g128_round_trip_and_layout():
    torch.manual_seed(22)
    N, K = 64, 384
    w = torch.randn(N, K)
    packed, scales = pack_int4_g128_for_w4a8(w)
    assert packed.dtype == torch.uint8 and packed.shape == (N, K // 2) and packed.is_contiguous()
    assert scales.dtype == torch.float32 and scales.shape == (N, K // 128)

    # Both nibbles hold q + 8 with q clamped to [-7, 7] -> nibble values in [1, 15]
    lo, hi = packed & 0x0F, packed >> 4
    assert lo.min() >= 1 and lo.max() <= 15
    assert hi.min() >= 1 and hi.max() <= 15

    # Exact expected layout: byte j of group g holds q[g*128 + j] (low) and q[g*128 + 64 + j] (high)
    wg = w.view(N, K // 128, 128)
    exp_scales = torch.clamp(wg.abs().amax(dim=-1) / 7.0, min=1e-8)
    assert torch.equal(scales, exp_scales)
    q = torch.round(wg / exp_scales.unsqueeze(-1)).clamp(-7, 7).to(torch.int16)
    exp_packed = ((q[..., :64] + 8) | ((q[..., 64:] + 8) << 4)).to(torch.uint8).reshape(N, K // 2)
    assert torch.equal(packed, exp_packed)

    w_dq = unpack_int4_g128_for_w4a8(packed, scales, out_dtype=torch.float32)
    assert w_dq.shape == (N, K) and w_dq.dtype == torch.float32
    assert torch.equal(w_dq.view(N, K // 128, 128), q.float() * exp_scales.unsqueeze(-1))
    err = (w_dq - w).view(N, K // 128, 128).abs()
    assert (err <= 0.5 * scales.unsqueeze(-1) * (1.0 + 1e-5)).all()
    # Per-group amax maps exactly onto +-7
    assert torch.allclose(w_dq.view(N, K // 128, 128).abs().amax(-1), wg.abs().amax(-1), rtol=1e-6)

    # Re-packing the dequantized weights is idempotent
    packed2, scales2 = pack_int4_g128_for_w4a8(w_dq)
    assert torch.equal(packed2, packed)
    assert torch.allclose(scales2, scales, rtol=1e-6)

    assert unpack_int4_g128_for_w4a8(packed, scales).dtype == torch.bfloat16
    with pytest.raises(ValueError):
        pack_int4_g128_for_w4a8(torch.randn(4, 100))


@pytest.mark.parametrize("with_bias,with_res,gate_kind", _EPILOGUES)
def test_fused_w4a8_int4_g128_matmul_parity(with_bias: bool, with_res: bool, gate_kind):
    torch.manual_seed(23)
    B, T, K, N = 2, 8, 256, 128
    M = B * T
    x = torch.randn(M, K)
    w = torch.randn(N, K) * 0.05
    a_i8, sa = fused_row_quant_int8(x)
    packed, scales = pack_int4_g128_for_w4a8(w)
    bias, res, gate = _make_epilogue_tensors(B, T, N, with_bias, with_res, gate_kind)

    out = fused_w4a8_int4_g128_matmul(
        a_i8, packed, sa, scales, bias=bias, out_dtype=torch.float32, res=res, gate=gate, seq_len=T
    )
    # Exact group-wise INT32 dot products scaled per group (what the Triton kernel computes)
    a_g = a_i8.double().view(M, K // 128, 128)
    q_w = unpack_int4_g128_for_w4a8(packed, torch.ones_like(scales), out_dtype=torch.float32).double()
    q_w = q_w.view(N, K // 128, 128)
    acc = torch.einsum("mgk,ngk,ng->mn", a_g, q_w, scales.double()) * sa.double()[:, None]
    ref = _epilogue_ref(acc, bias, gate, res, B, T)
    assert out.shape == (M, N)
    assert torch.allclose(out.double(), ref, atol=1e-4, rtol=1e-4)

    plain = fused_w4a8_int4_g128_matmul(a_i8, packed, sa, scales, out_dtype=torch.float32)
    assert _cos_sim(plain, x @ w.t()) > 0.99


# =============================================================================
# 3. Fused LN/AdaLN forward+backward, gate/GELU quant, QKV QK-RMSNorm fwd+bwd
# =============================================================================


@pytest.mark.parametrize("affine", [False, True], ids=["plain_ln", "affine_ln"])
@pytest.mark.parametrize("cond_len", [1, 16], ids=["cond_B1C", "cond_BTC"])
def test_fused_ln_adaln_quant_and_bwd_add_exact_gradient_parity(affine: bool, cond_len: int):
    torch.manual_seed(30)
    B, T, C = 2, 16, 256
    eps = 1e-6
    weight = (torch.randn(C) * 0.2 + 1.0) if affine else None
    bias = (torch.randn(C) * 0.1) if affine else None
    shift = torch.randn(B, cond_len, C) * 0.1
    scale = torch.randn(B, cond_len, C) * 0.1

    x = (torch.randn(B, T, C) * 2.0 + 0.5).requires_grad_(True)
    h_ref = F.layer_norm(x, (C,), weight, bias, eps) * (1.0 + scale) + shift

    q, s, mean, rstd = fused_ln_adaln_quant(
        x.detach(), weight=weight, bias=bias, shift=shift, scale=scale, eps=eps, save_stats=True
    )
    assert mean.shape == (B, T) and rstd.shape == (B, T)
    assert torch.allclose(mean, x.detach().mean(-1), atol=1e-6)
    assert torch.allclose(rstd, torch.rsqrt(x.detach().var(-1, unbiased=False) + eps), rtol=1e-5)
    _assert_rowwise_int8_matches(q, s, h_ref)

    q2, s2 = fused_ln_adaln_quant(x.detach(), weight=weight, bias=bias, shift=shift, scale=scale, eps=eps)
    assert torch.equal(q2, q) and torch.equal(s2, s)

    qf, sf = fused_ln_adaln_quant(x.detach(), weight=weight, bias=bias, shift=shift, scale=scale, eps=eps, quant="fp8")
    assert qf.dtype == torch.float8_e4m3fn
    assert torch.allclose(sf, h_ref.detach().abs().amax(-1) / FP8_E4M3_MAX, rtol=1e-5)
    assert _cos_sim(qf.float() * sf.unsqueeze(-1), h_ref) > 0.999

    # Backward: LayerNorm + AdaLN + residual gradient add vs PyTorch autograd
    dy = torch.randn(B, T, C)
    dx_res = torch.randn(B, T, C)
    ((h_ref * dy).sum() + (x * dx_res).sum()).backward()

    dx = fused_adaln_ln_bwd_add(dy, x.detach(), mean, rstd, weight=weight, scale=scale, dx_res=dx_res)
    assert dx.shape == (B, T, C) and dx.dtype == torch.float32
    assert torch.allclose(dx, x.grad, atol=1e-5, rtol=1e-4)

    # Without residual: pure LN/AdaLN backward
    x2 = x.detach().clone().requires_grad_(True)
    h2 = F.layer_norm(x2, (C,), weight, bias, eps) * (1.0 + scale) + shift
    (h2 * dy).sum().backward()
    dx_nores = fused_adaln_ln_bwd_add(dy, x2.detach(), mean, rstd, weight=weight, scale=scale)
    assert torch.allclose(dx_nores, x2.grad, atol=1e-5, rtol=1e-4)


def test_fused_ln_quant_and_bwd_without_adaln_matches_layernorm():
    torch.manual_seed(31)
    B, T, C = 2, 8, 128
    ln = nn.LayerNorm(C, bias=False)
    nn.init.normal_(ln.weight, mean=1.0, std=0.2)
    x = torch.randn(B, T, C, requires_grad=True)
    y = ln(x)
    q, s, mean, rstd = fused_ln_adaln_quant(x.detach(), weight=ln.weight.detach(), eps=ln.eps, save_stats=True)
    _assert_rowwise_int8_matches(q, s, y)

    dy = torch.randn_like(y)
    (y * dy).sum().backward()
    dx = fused_adaln_ln_bwd_add(dy, x.detach(), mean, rstd, weight=ln.weight.detach())
    assert torch.allclose(dx, x.grad, atol=1e-5, rtol=1e-4)

    # bf16 input: output dtype follows dy
    dx_bf16 = fused_adaln_ln_bwd_add(dy.bfloat16(), x.detach().bfloat16(), mean, rstd, weight=ln.weight.detach())
    assert dx_bf16.dtype == torch.bfloat16
    assert _cos_sim(dx_bf16, x.grad) > 0.999


@pytest.mark.parametrize("gate_kind", [None, "bcast", "full"])
@pytest.mark.parametrize("quant", ["int8", "fp8"])
def test_fused_mul_gate_quant_exact(gate_kind, quant: str):
    torch.manual_seed(32)
    B, T, C = 2, 8, 256
    dy = torch.randn(B, T, C)
    _, _, gate = _make_epilogue_tensors(B, T, C, False, False, gate_kind)
    q, s = fused_mul_gate_quant(dy, gate, quant=quant)
    y = dy * gate if gate is not None else dy
    assert q.shape == (B, T, C) and s.shape == (B, T)
    if quant == "int8":
        s_ref = torch.clamp(y.abs().amax(-1) / INT8_QMAX, min=INT8_MIN_SCALE)
        assert torch.equal(s, s_ref)
        assert torch.equal(q, torch.round(y / s_ref.unsqueeze(-1)).clamp(-127, 127).to(torch.int8))
    else:
        s_ref = y.abs().amax(-1) / FP8_E4M3_MAX
        assert torch.equal(s, s_ref)
        assert q.dtype == torch.float8_e4m3fn
        assert torch.equal(q, (y / s_ref.unsqueeze(-1)).clamp(-448, 448).to(torch.float8_e4m3fn))
        assert _cos_sim(q.float() * s.unsqueeze(-1), y) > 0.999

    # All-zero rows stay finite
    qz, sz = fused_mul_gate_quant(torch.zeros(1, 2, C), None, quant=quant)
    assert torch.isfinite(sz).all() and (qz.float() == 0).all()


@pytest.mark.parametrize("C", [1024, 4096])
def test_fused_gelu_quant_and_bwd_quant_match_pytorch(C: int):
    torch.manual_seed(33)
    B, T = 2, 8
    x = (torch.randn(B, T, C) * 2.0).requires_grad_(True)
    y = F.gelu(x)  # exact erf GELU (Theta MLP default)

    q, s = fused_gelu_quant(x.detach())
    _assert_rowwise_int8_matches(q, s, y)
    qf, sf = fused_gelu_quant(x.detach(), quant="fp8")
    assert qf.dtype == torch.float8_e4m3fn
    assert _cos_sim(qf.float() * sf.unsqueeze(-1), y) > 0.999

    dy = torch.randn(B, T, C)
    y.backward(dy)
    qb, sb = fused_gelu_bwd_quant(dy, x.detach())
    _assert_rowwise_int8_matches(qb, sb, x.grad)
    qbf, sbf = fused_gelu_bwd_quant(dy, x.detach(), quant="fp8")
    assert qbf.dtype == torch.float8_e4m3fn
    assert _cos_sim(qbf.float() * sbf.unsqueeze(-1), x.grad) > 0.999


@pytest.mark.parametrize("D", [64, 128])
def test_fused_qkv_qk_rmsnorm_and_bwd_dqkv_quant_exact_gradient_parity(D: int):
    torch.manual_seed(34)
    B, T, H = 2, 16, 4
    C = H * D
    q_norm, k_norm = RMSNorm(D), RMSNorm(D)
    nn.init.normal_(q_norm.weight, mean=1.0, std=0.2)
    nn.init.normal_(k_norm.weight, mean=1.0, std=0.2)
    qw, kw = q_norm.weight.detach(), k_norm.weight.detach()

    qkv = (torch.randn(B, T, 3 * C) * 1.5).requires_grad_(True)
    q_r, k_r, v_r = qkv.split(C, dim=2)
    q_r = q_norm(q_r.view(B, T, H, D).transpose(1, 2))
    k_r = k_norm(k_r.view(B, T, H, D).transpose(1, 2))
    v_r = v_r.view(B, T, H, D).transpose(1, 2)

    q_f, k_f, v_f, q_rstd, k_rstd = fused_qkv_qk_rmsnorm(qkv.detach(), qw, kw, H, eps=q_norm.eps, save_rstd=True)
    for t in (q_f, k_f, v_f):
        assert t.shape == (B, H, T, D) and t.is_contiguous()
    assert q_rstd.shape == (B, H, T) and k_rstd.shape == (B, H, T)
    assert torch.allclose(q_f, q_r, atol=1e-6, rtol=1e-5)
    assert torch.allclose(k_f, k_r, atol=1e-6, rtol=1e-5)
    assert torch.equal(v_f, v_r.detach())
    q_raw = qkv.detach()[..., :C].view(B, T, H, D).transpose(1, 2)
    assert torch.allclose(q_rstd, torch.rsqrt(q_raw.pow(2).mean(-1) + q_norm.eps), rtol=1e-6)

    no_rstd = fused_qkv_qk_rmsnorm(qkv.detach(), qw, kw, H, eps=q_norm.eps)
    assert len(no_rstd) == 3 and torch.equal(no_rstd[0], q_f)

    # Backward: QK-RMSNorm bwd + dQ/dK/dV concat + rowwise quant vs autograd through split/cat
    gq, gk, gv = torch.randn(B, H, T, D), torch.randn(B, H, T, D), torch.randn(B, H, T, D)
    ((q_r * gq).sum() + (k_r * gk).sum() + (v_r * gv).sum()).backward()
    ref = qkv.grad  # [B, T, 3C] == cat([dq_in, dk_in, dv])

    q, s = fused_qk_rmsnorm_bwd_dqkv_quant(gq, gk, gv, qkv.detach(), qw, kw, q_rstd, k_rstd)
    assert q.shape == (B, T, 3 * C) and s.shape == (B, T)
    _assert_rowwise_int8_matches(q, s, ref)

    qf, sf = fused_qk_rmsnorm_bwd_dqkv_quant(gq, gk, gv, qkv.detach(), qw, kw, q_rstd, k_rstd, quant="fp8")
    assert qf.dtype == torch.float8_e4m3fn
    assert torch.allclose(sf, ref.abs().amax(-1) / FP8_E4M3_MAX, rtol=1e-5)
    assert _cos_sim(qf.float() * sf.unsqueeze(-1), ref) > 0.999


@pytest.mark.parametrize("D", [64, 96, 128])
@pytest.mark.parametrize("quant", ["int8", "fp8"])
def test_fused_transpose_row_quant_matches_transpose_then_row_quant(D: int, quant: str):
    torch.manual_seed(35)
    B, H, T = 2, 4, 16
    y = torch.randn(B, H, T, D)
    q, s = fused_transpose_row_quant(y, quant=quant)
    y_btc = y.transpose(1, 2).reshape(B, T, H * D)
    assert q.shape == (B, T, H * D) and s.shape == (B, T)
    if quant == "int8":
        q_ref, s_ref = fused_row_quant_int8(y_btc)
        assert torch.equal(q, q_ref) and torch.equal(s, s_ref)
        _assert_rowwise_int8_matches(q, s, y_btc)
    else:
        q_ref, s_ref = fused_row_quant_fp8(y_btc)
        assert q.dtype == torch.float8_e4m3fn
        assert torch.allclose(s, s_ref, rtol=1e-6)
        assert _cos_sim(q.float() * s.unsqueeze(-1), y_btc) > 0.999


def test_fused_sage_attention_reference_matches_sdpa():
    torch.manual_seed(36)
    B, T, H, D = 2, 32, 2, 128
    C = H * D
    q_norm, k_norm = RMSNorm(D), RMSNorm(D)
    nn.init.normal_(q_norm.weight, mean=1.0, std=0.2)
    nn.init.normal_(k_norm.weight, mean=1.0, std=0.2)
    qkv = torch.randn(B, T, 3 * C)
    out = fused_sage_attention_from_qkv(qkv, q_norm.weight, k_norm.weight, H, eps=q_norm.eps)
    q, k, v = qkv.split(C, dim=2)
    q = q_norm(q.view(B, T, H, D).transpose(1, 2))
    k = k_norm(k.view(B, T, H, D).transpose(1, 2))
    v = v.view(B, T, H, D).transpose(1, 2)
    ref = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, T, C)
    assert out.shape == (B, T, C)
    assert torch.allclose(out, ref.detach(), atol=1e-5, rtol=1e-4)


# =============================================================================
# 4. FastW4A8Linear
# =============================================================================


@pytest.mark.parametrize("backward_mode", ["bf16", "int8", "w4a8"])
@pytest.mark.parametrize("with_bias", [False, True])
def test_fast_w4a8_linear_forward_and_backward(backward_mode: str, with_bias: bool):
    torch.manual_seed(40)
    B, T, K, N = 2, 16, 256, 384
    ref = nn.Linear(K, N, bias=with_bias)
    fast = FastW4A8Linear.from_module(ref, backward_mode=backward_mode)
    assert isinstance(fast, FastW4A8Linear)
    assert fast.backward_mode == backward_mode
    assert fast.weight_packed.dtype == torch.uint8 and fast.weight_packed.shape == (N, K // 2)
    assert fast.weight_scale.dtype == torch.float32 and fast.weight_scale.shape == (N, K // 128)
    exp_packed, exp_scales = pack_int4_g128_for_w4a8(ref.weight.detach())
    assert torch.equal(fast.weight_packed, exp_packed)
    assert torch.equal(fast.weight_scale, exp_scales)
    w_dq = fast.dequantize_weight(dtype=torch.float32)
    assert _cos_sim(w_dq, ref.weight) > 0.99
    if with_bias:
        assert torch.equal(fast.bias.detach(), ref.bias.detach())

    x_ref = torch.randn(B, T, K, requires_grad=True)
    x_fast = x_ref.detach().clone().requires_grad_(True)
    y_ref = ref(x_ref)
    y_fast = fast(x_fast)
    assert y_fast.shape == (B, T, N) and y_fast.dtype == torch.float32
    assert _cos_sim(y_fast, y_ref) > 0.99
    # Against the dequantized INT4 weight only INT8 activation error remains
    y_dq = F.linear(x_ref.detach(), w_dq, ref.bias.detach() if with_bias else None)
    assert _cos_sim(y_fast, y_dq) > 0.9998

    # no_grad / prequant inference path matches the autograd forward exactly
    with torch.no_grad():
        y_nograd = fast(x_ref)
        qx, sx = fused_row_quant_int8(x_ref)
        y_preq = fast.forward_prequant(qx, sx, out_dtype=torch.float32)
    assert torch.allclose(y_nograd, y_fast.detach(), atol=1e-5, rtol=1e-5)
    assert torch.allclose(y_preq, y_fast.detach(), atol=1e-5, rtol=1e-5)

    dy = torch.randn_like(y_ref)
    (y_ref * dy).sum().backward()
    (y_fast * dy).sum().backward()
    assert x_fast.grad is not None and x_fast.grad.shape == x_ref.shape
    dx_dq = dy.reshape(-1, N) @ w_dq
    if backward_mode == "bf16":
        assert torch.allclose(x_fast.grad.reshape(-1, K), dx_dq, atol=1e-5, rtol=1e-4)
    elif backward_mode == "int8":
        assert _cos_sim(x_fast.grad, dx_dq) > 0.999
    else:
        assert _cos_sim(x_fast.grad, dx_dq) > 0.99
    assert _cos_sim(x_fast.grad, x_ref.grad) > 0.99
    if with_bias:
        assert fast.bias.grad is not None
        assert torch.allclose(fast.bias.grad, ref.bias.grad, atol=1e-5, rtol=1e-5)


def test_fast_w4a8_linear_backward_prequant_paths():
    torch.manual_seed(41)
    K, N, M = 256, 384, 32
    ref = nn.Linear(K, N, bias=False)
    dy = torch.randn(M, N)
    dy_i8, dy_s = fused_row_quant_int8(dy)

    fast_int8 = FastW4A8Linear.from_module(ref, backward_mode="int8")
    w_dq = fast_int8.dequantize_weight(dtype=torch.float32)
    w_t_i8, w_t_s = fused_row_quant_int8(w_dq.t().contiguous())
    dx_int8 = fast_int8.backward_prequant(dy_i8, dy_s, out_dtype=torch.float32)
    exp_int8 = fused_int8_matmul(dy_i8, w_t_i8, dy_s, w_t_s, out_dtype=torch.float32)
    assert dx_int8.shape == (M, K)
    assert torch.allclose(dx_int8, exp_int8, atol=1e-5, rtol=1e-5)

    fast_w4 = FastW4A8Linear.from_module(ref, backward_mode="w4a8")
    dx_w4 = fast_w4.backward_prequant(dy_i8, dy_s, out_dtype=torch.float32)
    p_t, s_t = pack_int4_g128_for_w4a8(w_dq.t().contiguous())
    exp_w4 = fused_w4a8_int4_g128_matmul(dy_i8, p_t, dy_s, s_t, out_dtype=torch.float32)
    assert torch.allclose(dx_w4, exp_w4, atol=1e-5, rtol=1e-5)
    # Transposed packed weights are cached
    assert fast_w4._get_transposed_w4()[0] is fast_w4._get_transposed_w4()[0]

    # out_features % 128 != 0 falls back to the INT8 transposed path even in w4a8 mode
    ref_odd = nn.Linear(K, 200, bias=False)
    fast_odd = FastW4A8Linear.from_module(ref_odd, backward_mode="w4a8")
    dy_odd_i8, dy_odd_s = fused_row_quant_int8(torch.randn(M, 200))
    dx_odd = fast_odd.backward_prequant(dy_odd_i8, dy_odd_s, out_dtype=torch.float32)
    exp_odd = dy_odd_i8.float() * dy_odd_s[:, None] @ fast_odd.dequantize_weight(dtype=torch.float32)
    assert dx_odd.shape == (M, K)
    assert _cos_sim(dx_odd, exp_odd) > 0.999


def test_fast_w4a8_linear_forward_prequant_res_gate_epilogue():
    torch.manual_seed(42)
    B, T, K, N = 2, 8, 256, 256
    ref = nn.Linear(K, N, bias=True)
    fast = FastW4A8Linear.from_module(ref)
    x = torch.randn(B, T, K)
    res = torch.randn(B, T, N)
    gate = torch.randn(B, 1, N)
    qx, sx = fused_row_quant_int8(x)
    out = fast.forward_prequant(qx, sx, out_dtype=torch.float32, res=res, gate=gate, seq_len=T)
    base = fast.forward_prequant(qx, sx, out_dtype=torch.float32)
    assert out.shape == (B, T, N)
    assert torch.allclose(out, res + gate * base, atol=1e-5, rtol=1e-5)


def test_fast_w4a8_linear_apply_preserves_dtypes_and_from_module_idempotent():
    torch.manual_seed(43)
    ref = nn.Linear(256, 128, bias=True)
    fast = FastW4A8Linear.from_module(ref, backward_mode="bf16")

    for cast in (lambda m: m.to(torch.bfloat16), lambda m: m.half(), lambda m: m.to("cpu", torch.float16)):
        moved = cast(copy.deepcopy(fast))
        assert moved.weight_packed.dtype == torch.uint8
        assert moved.weight_scale.dtype == torch.float32
        assert torch.equal(moved.weight_packed, fast.weight_packed)
        assert torch.equal(moved.weight_scale, fast.weight_scale)
        assert moved.bias.dtype in (torch.bfloat16, torch.float16)
        assert isinstance(moved.bias, nn.Parameter) and moved.bias.requires_grad

    bf = copy.deepcopy(fast).to(torch.bfloat16)
    x = torch.randn(2, 4, 256, dtype=torch.bfloat16)
    y = bf(x)
    assert y.dtype == torch.bfloat16 and y.shape == (2, 4, 128)
    assert _cos_sim(y, ref(x.float())) > 0.99

    same = FastW4A8Linear.from_module(fast, backward_mode="w4a8")
    assert same is fast and fast.backward_mode == "w4a8"
    assert "backward_mode='w4a8'" in repr(fast)

    no_bias = FastW4A8Linear.from_module(nn.Linear(128, 64, bias=False))
    assert no_bias.bias is None

    with pytest.raises(ValueError):
        FastW4A8Linear(256, 128, backward_mode="fp8")
    with pytest.raises(ValueError):
        FastW4A8Linear(200, 128)


# =============================================================================
# 5. accelerate_theta: W4A8, SM89 FP8, Sage, condition dedup, pos_columns slice
# =============================================================================


def test_dedup_condition_rows():
    torch.manual_seed(50)
    B, T, D = 2, 16, 64
    base = torch.randn(B, 1, D)
    expanded = base.expand(B, T, D)
    assert expanded.stride(1) == 0
    dd = _dedup_condition_rows(expanded)
    assert dd.shape == (B, 1, D)
    assert dd.data_ptr() == base.data_ptr()
    assert torch.equal(dd, base)

    materialized = expanded.contiguous()
    assert _dedup_condition_rows(materialized) is materialized
    single = torch.randn(B, 1, D)
    assert _dedup_condition_rows(single) is single
    flat = torch.randn(B, D)
    assert _dedup_condition_rows(flat) is flat

    # AdaLN on the deduplicated condition broadcasts to exactly the full-T result
    blk = Block(d_model=256, n_head=2, condition_dim=D)
    nn.init.normal_(blk.adaln.linear.weight, std=0.1)
    nn.init.normal_(blk.adaln.linear.bias, std=0.1)
    with torch.no_grad():
        for full, short in zip(blk.adaln(expanded), blk.adaln(dd), strict=True):
            assert short.shape[1] == 1
            assert torch.allclose(full, short.expand_as(full), atol=1e-6)

    # AcceleratedBlock gives identical output for the stride-0 and materialized condition
    acc = AcceleratedBlock(copy.deepcopy(blk), KernelConfig(mode="int8"), "int8").eval()
    x = torch.randn(B, T, 256)
    with torch.no_grad():
        y_exp = acc(x, expanded)
        y_mat = acc(x, materialized)
        y_ref = blk(x, materialized)
    assert torch.allclose(y_exp, y_mat, atol=1e-5, rtol=1e-5)
    assert _cos_sim(y_exp, y_ref) > 0.999


def test_patch_pos_columns_slice():
    torch.manual_seed(51)
    pe = ProjectedSinusoidalPositionEmbeddings(32, [1, 2])
    side = nn.Module()
    side.position_embedding = pe
    x = torch.randn(2, 5, 32)
    pos = torch.randint(0, 50, (2, 5, 4))
    before = pe(x, pos)
    _patch_pos_columns_slice(side)
    assert pe.pos_columns == slice(1, 3)
    assert torch.equal(pe(x, pos), before)

    # Non-contiguous, single-column, and missing embeddings are untouched
    for cols in ([0, 2], [3], [2, 1]):
        other = nn.Module()
        other.position_embedding = ProjectedSinusoidalPositionEmbeddings(32, cols)
        _patch_pos_columns_slice(other)
        assert other.position_embedding.pos_columns == cols
    bare = nn.Linear(2, 2)
    _patch_pos_columns_slice(bare)
    assert not hasattr(bare, "position_embedding")


class _TinyTargetNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(16, 16)
        self.fc2 = nn.Linear(16, 8)


def _make_tiny_pipeline() -> WeightSpacePipeline:
    torch.manual_seed(99)
    model = ThetaModel(ThetaConfig(d_model=256, num_layers=1)).eval()
    for mod in model.modules():
        if isinstance(mod, AdaLNHead):
            nn.init.normal_(mod.linear.weight, std=0.02)
            nn.init.normal_(mod.linear.bias, std=0.02)
    return WeightSpacePipeline(
        model=model,
        tokenizer_config={},
        window_config={"window_size": 32, "pad_windows": True},
        signal_dims=PIPELINE_CONFIG["signal_dims"],
    )


@pytest.mark.parametrize(
    "kwargs,expected_cls,fwd_cos,grad_cos",
    [
        pytest.param(dict(mode="w4a8", backward_mode="bf16"), FastW4A8Linear, 0.98, 0.97, id="w4a8_bf16bwd"),
        pytest.param(dict(mode="w4a8", backward_mode="int8"), FastW4A8Linear, 0.98, 0.97, id="w4a8_int8bwd"),
        pytest.param(dict(mode="w4a8", backward_mode="w4a8"), FastW4A8Linear, 0.98, 0.95, id="w4a8_w4a8bwd"),
        pytest.param(
            dict(mode="fp8", backward_mode="bf16", fp8_sm89_f16_accum=True), FastFp8W8A8Linear, 0.99, 0.98,
            id="fp8_sm89_bf16bwd",
        ),
        pytest.param(
            dict(mode="fp8", backward_mode="fp8", fp8_sm89_f16_accum=True), FastFp8W8A8Linear, 0.99, 0.98,
            id="fp8_sm89_fp8bwd",
        ),
        pytest.param(
            dict(mode="int8", backward_mode="int8", attention_mode="sage"), FastInt8W8A8Linear, 0.995, 0.99,
            id="int8_sage",
        ),
        pytest.param(
            dict(mode="w4a8", backward_mode="w4a8", attention_mode="sage"), FastW4A8Linear, 0.98, 0.95,
            id="w4a8_sage",
        ),
    ],
)
def test_accelerate_theta_new_modes_decoder_forward_and_backward(kwargs, expected_cls, fwd_cos, grad_cos):
    pipe_ref = _make_tiny_pipeline()
    pipe_acc = copy.deepcopy(pipe_ref)
    target_net = _TinyTargetNet()
    lape = {k: torch.randn(512) for k in target_net.state_dict()}

    for side in (pipe_acc.model.autoencoder.encoder, pipe_acc.model.autoencoder.decoder):
        assert side.position_embedding.pos_columns == [1, 2]

    returned = accelerate_theta(pipe_acc, fuse_ops=True, **kwargs)
    assert returned is pipe_acc
    cfg = pipe_acc._theta_kernel_config
    assert isinstance(cfg, KernelConfig)
    assert cfg.mode == kwargs["mode"] and cfg.backward_mode == kwargs["backward_mode"]
    assert cfg.attention_mode == kwargs.get("attention_mode", "sdpa")
    assert cfg.fp8_sm89_f16_accum == kwargs.get("fp8_sm89_f16_accum", False)

    for side in (pipe_acc.model.autoencoder.encoder, pipe_acc.model.autoencoder.decoder):
        assert side.position_embedding.pos_columns == slice(1, 3)
        blk = side.transformer.transformer[0]
        assert isinstance(blk, AcceleratedBlock)
        assert blk.attn.attention_mode == cfg.attention_mode
        for lin in (blk.attn.c_attn, blk.attn.c_proj, blk.mlp.c_fc, blk.mlp.c_proj):
            assert isinstance(lin, expected_cls)
            assert lin.backward_mode == kwargs["backward_mode"]
            if expected_cls is FastFp8W8A8Linear:
                assert lin.use_sm89_f16_accum is True
                assert lin.block_size is None
                assert lin.weight_fp8.float().abs().max() <= SM89_F16ACC_WEIGHT_MAX
        assert blk._prequant_kind() == ("fp8" if expected_cls is FastFp8W8A8Linear else "int8")

    for name, mod in pipe_acc.model.named_modules():
        if isinstance(mod, (FastInt8W8A8Linear, FastFp8W8A8Linear, FastW4A8Linear)):
            assert is_core_transformer_linear(name), f"Non-core linear was quantized: {name}"

    # Inference: encode + decode through the fused prequant block path
    with torch.no_grad():
        enc_ref = pipe_ref.encode(target_net, lape=lape, batch_size=2)
        enc_acc = pipe_acc.encode(target_net, lape=lape, batch_size=2)
    for zr, za in zip(enc_ref.latents, enc_acc.latents, strict=True):
        assert _cos_sim(za, zr) > fwd_cos

    windows = pipe_ref.prepare_state(enc_ref.state_dict, lape=lape)
    pos = torch.stack([w.pos for w in windows])
    sig = {name: torch.stack([w.signals[name] for w in windows]) for name in windows[0].signals}
    z = torch.stack(enc_ref.latents).detach()

    with torch.no_grad():
        dec_ref = pipe_ref.model.decode(z, pos, signals=sig, batch_size=2)
        dec_acc = pipe_acc.model.decode(z, pos, signals=sig, batch_size=2)
    assert torch.isfinite(dec_acc).all()
    assert _cos_sim(dec_acc, dec_ref) > fwd_cos

    # Training-style backward through the decoder down to the latents
    z_ref = z.clone().requires_grad_(True)
    z_acc = z.clone().requires_grad_(True)
    out_ref = pipe_ref.model.decode(z_ref, pos, signals=sig, batch_size=2)
    out_acc = pipe_acc.model.decode(z_acc, pos, signals=sig, batch_size=2)
    assert _cos_sim(out_acc, out_ref) > fwd_cos
    target = torch.randn_like(out_ref)
    F.mse_loss(out_ref, target).backward()
    F.mse_loss(out_acc, target).backward()
    assert z_acc.grad is not None and torch.isfinite(z_acc.grad).all()
    assert _cos_sim(z_acc.grad, z_ref.grad) > grad_cos
