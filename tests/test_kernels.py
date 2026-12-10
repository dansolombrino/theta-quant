"""CPU-only unit tests for ``theta_kernels`` (Triton ops, W8A8 linears, and ``accelerate_theta``).

Run with::

    CUDA_VISIBLE_DEVICES="" pytest hf_release/tests/test_kernels.py -v
"""

from __future__ import annotations

import copy
import inspect

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from specs import is_core_transformer_linear
from theta import ThetaConfig, ThetaModel, WeightSpacePipeline
from theta.model.gpt_transformer import AdaLNHead, Block, MLP, RMSNorm, SelfAttention
from theta.pipeline_weight_space import PIPELINE_CONFIG
from theta_kernels import (
    AcceleratedBlock,
    FastFp8W8A8Linear,
    FastInt8W8A8Linear,
    KernelConfig,
    accelerate_theta,
    benchmark_kernels,
    fp8_dequantize_block_128,
    fused_adaln_layernorm_quant_int8,
    fused_block128_quant_fp8,
    fused_gelu_quant_int8,
    fused_int32_dequant_epilogue,
    fused_layernorm_quant_int8,
    fused_qk_rmsnorm,
    fused_row_quant_fp8,
    fused_row_quant_int8,
    is_triton_available,
    w8a8_block128_fp8_matmul,
)
from theta_kernels import triton_ops


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.detach().float().reshape(-1), b.detach().float().reshape(-1), dim=0).item())


# =============================================================================
# 1. Triton module & JIT kernel syntax/API verification
# =============================================================================


def test_triton_kernels_import_and_parse_cleanly():
    """Verify Triton 3.6.0 kernels import cleanly as JITFunction objects with valid signatures."""
    assert is_triton_available(), "triton should be installed in hf_release/.venv"
    import triton

    expected_kernels = [
        "_fused_ln_adaln_quant_int8_kernel",
        "_fused_ln_adaln_quant_int8_tiled_kernel",
        "_fused_gelu_quant_int8_single_kernel",
        "_fused_gelu_quant_int8_tiled_kernel",
        "_fused_row_quant_int8_single_kernel",
        "_fused_row_quant_int8_tiled_kernel",
        "_fused_row_quant_fp8_single_kernel",
        "_fused_row_quant_fp8_tiled_kernel",
        "_fused_block128_quant_fp8_kernel",
        "_fp8_dequantize_block_kernel",
        "_w8a8_block128_fp8_matmul_kernel",
        "_fused_int32_dequant_epilogue_kernel",
        "_fused_qk_rmsnorm_fwd_kernel",
        "_fused_qk_rmsnorm_bwd_dx_kernel",
    ]
    for name in expected_kernels:
        fn = getattr(triton_ops, name, None)
        assert fn is not None, f"Missing Triton kernel {name}"
        assert isinstance(fn, triton.runtime.JITFunction), f"{name} is not a triton.runtime.JITFunction"
        # Ensure AST / source is readable and parameter names are well-formed
        assert len(fn.arg_names) > 0, f"{name} has empty arg_names"
        assert inspect.getsource(fn.fn)


def test_triton_kernels_offline_compile_sm89_ptx():
    """Compile every Triton kernel offline to SM 8.9 (RTX 4090) PTX without needing a GPU."""
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource, compile as triton_compile

    target = GPUTarget("cuda", 89, 32)
    compile_cases = [
        (
            "ln_quant_single_enc",
            triton_ops._fused_ln_adaln_quant_int8_kernel,
            {
                "x_ptr": "*bf16", "w_ptr": "*bf16", "b_ptr": "*bf16",
                "shift_ptr": "*bf16", "scale_ptr": "*bf16",
                "out_q_ptr": "*i8", "out_scale_ptr": "*fp32",
                "stride_x_row": "i32", "stride_out_row": "i32",
                "stride_shift_b": "i32", "stride_shift_t": "i32",
                "stride_scale_b": "i32", "stride_scale_t": "i32",
                "T": "i32", "C": "i32", "eps": "fp32",
            },
            {"HAS_WEIGHT": True, "HAS_BIAS": False, "HAS_ADALN": False, "BLOCK_SIZE": 2048},
        ),
        (
            "ln_adaln_quant_single_dec",
            triton_ops._fused_ln_adaln_quant_int8_kernel,
            {
                "x_ptr": "*bf16", "w_ptr": "*bf16", "b_ptr": "*bf16",
                "shift_ptr": "*bf16", "scale_ptr": "*bf16",
                "out_q_ptr": "*i8", "out_scale_ptr": "*fp32",
                "stride_x_row": "i32", "stride_out_row": "i32",
                "stride_shift_b": "i32", "stride_shift_t": "i32",
                "stride_scale_b": "i32", "stride_scale_t": "i32",
                "T": "i32", "C": "i32", "eps": "fp32",
            },
            {"HAS_WEIGHT": False, "HAS_BIAS": False, "HAS_ADALN": True, "BLOCK_SIZE": 2048},
        ),
        (
            "ln_adaln_quant_tiled",
            triton_ops._fused_ln_adaln_quant_int8_tiled_kernel,
            {
                "x_ptr": "*bf16", "w_ptr": "*bf16", "b_ptr": "*bf16",
                "shift_ptr": "*bf16", "scale_ptr": "*bf16",
                "out_q_ptr": "*i8", "out_scale_ptr": "*fp32",
                "stride_x_row": "i32", "stride_out_row": "i32",
                "stride_shift_b": "i32", "stride_shift_t": "i32",
                "stride_scale_b": "i32", "stride_scale_t": "i32",
                "T": "i32", "C": "i32", "eps": "fp32",
            },
            {"HAS_WEIGHT": False, "HAS_BIAS": False, "HAS_ADALN": True, "BLOCK_SIZE": 2048},
        ),
        (
            "gelu_quant_single",
            triton_ops._fused_gelu_quant_int8_single_kernel,
            {"x_ptr": "*bf16", "out_q_ptr": "*i8", "out_scale_ptr": "*fp32", "stride_x_row": "i32", "stride_out_row": "i32", "C": "i32"},
            {"BLOCK_SIZE": 4096},
        ),
        (
            "gelu_quant_tiled",
            triton_ops._fused_gelu_quant_int8_tiled_kernel,
            {"x_ptr": "*bf16", "out_q_ptr": "*i8", "out_scale_ptr": "*fp32", "stride_x_row": "i32", "stride_out_row": "i32", "C": "i32"},
            {"BLOCK_SIZE": 2048},
        ),
        (
            "row_quant_int8_single",
            triton_ops._fused_row_quant_int8_single_kernel,
            {"x_ptr": "*bf16", "out_q_ptr": "*i8", "out_scale_ptr": "*fp32", "stride_x_row": "i32", "stride_out_row": "i32", "C": "i32"},
            {"BLOCK_SIZE": 2048},
        ),
        (
            "row_quant_int8_tiled",
            triton_ops._fused_row_quant_int8_tiled_kernel,
            {"x_ptr": "*bf16", "out_q_ptr": "*i8", "out_scale_ptr": "*fp32", "stride_x_row": "i32", "stride_out_row": "i32", "C": "i32"},
            {"BLOCK_SIZE": 2048},
        ),
        (
            "row_quant_fp8_single",
            triton_ops._fused_row_quant_fp8_single_kernel,
            {"x_ptr": "*bf16", "out_q_ptr": "*fp8e4nv", "out_scale_ptr": "*fp32", "stride_x_row": "i32", "stride_out_row": "i32", "C": "i32"},
            {"BLOCK_SIZE": 2048},
        ),
        (
            "row_quant_fp8_tiled",
            triton_ops._fused_row_quant_fp8_tiled_kernel,
            {"x_ptr": "*bf16", "out_q_ptr": "*fp8e4nv", "out_scale_ptr": "*fp32", "stride_x_row": "i32", "stride_out_row": "i32", "C": "i32"},
            {"BLOCK_SIZE": 2048},
        ),
        (
            "block128_quant_fp8",
            triton_ops._fused_block128_quant_fp8_kernel,
            {"x_ptr": "*bf16", "out_q_ptr": "*fp8e4nv", "out_scale_ptr": "*fp32", "stride_x_row": "i32", "stride_out_row": "i32", "stride_scale_row": "i32", "K": "i32"},
            {"BLOCK_K": 128},
        ),
        (
            "fp8_dequant_block",
            triton_ops._fp8_dequantize_block_kernel,
            {
                "w_ptr": "*fp8e4nv", "s_ptr": "*fp32", "out_ptr": "*bf16",
                "N": "i32", "K": "i32",
                "stride_wn": "i32", "stride_wk": "i32",
                "stride_sn": "i32", "stride_sk": "i32",
                "stride_on": "i32", "stride_ok": "i32",
            },
            {"BLOCK_N": 128, "BLOCK_K": 128},
        ),
        (
            "w8a8_block128_fp8_mm",
            triton_ops._w8a8_block128_fp8_matmul_kernel,
            {
                "a_ptr": "*fp8e4nv", "b_ptr": "*fp8e4nv", "c_ptr": "*bf16",
                "a_scale_ptr": "*fp32", "b_scale_ptr": "*fp32", "bias_ptr": "*bf16",
                "M": "i32", "N": "i32", "K": "i32",
                "stride_am": "i32", "stride_ak": "i32",
                "stride_bn": "i32", "stride_bk": "i32",
                "stride_cm": "i32", "stride_cn": "i32",
                "stride_asm": "i32", "stride_ask": "i32",
                "stride_bsn": "i32", "stride_bsk": "i32",
            },
            {"HAS_BIAS": True, "BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 128, "GROUP_M": 8},
        ),
        (
            "int32_epilogue",
            triton_ops._fused_int32_dequant_epilogue_kernel,
            {
                "acc_ptr": "*i32", "scale_a_ptr": "*fp32", "scale_b_ptr": "*fp32",
                "bias_ptr": "*bf16", "out_ptr": "*bf16",
                "M": "i32", "N": "i32",
                "stride_acc_m": "i32", "stride_acc_n": "i32",
                "stride_out_m": "i32", "stride_out_n": "i32",
            },
            {"HAS_BIAS": True, "BLOCK_M": 32, "BLOCK_N": 128},
        ),
        (
            "qk_rmsnorm_fwd_infer",
            triton_ops._fused_qk_rmsnorm_fwd_kernel,
            {
                "q_ptr": "*bf16", "k_ptr": "*bf16", "qw_ptr": "*bf16", "kw_ptr": "*bf16",
                "q_out_ptr": "*bf16", "k_out_ptr": "*bf16",
                "q_rstd_ptr": "*bf16", "k_rstd_ptr": "*bf16",
                "sq_b": "i32", "sq_h": "i32", "sq_t": "i32",
                "sk_b": "i32", "sk_h": "i32", "sk_t": "i32",
                "H": "i32", "T": "i32", "D": "i32", "eps": "fp32",
            },
            {"SAVE_RSTD": False, "BLOCK_D": 128},
        ),
        (
            "qk_rmsnorm_fwd_grad",
            triton_ops._fused_qk_rmsnorm_fwd_kernel,
            {
                "q_ptr": "*bf16", "k_ptr": "*bf16", "qw_ptr": "*bf16", "kw_ptr": "*bf16",
                "q_out_ptr": "*bf16", "k_out_ptr": "*bf16",
                "q_rstd_ptr": "*fp32", "k_rstd_ptr": "*fp32",
                "sq_b": "i32", "sq_h": "i32", "sq_t": "i32",
                "sk_b": "i32", "sk_h": "i32", "sk_t": "i32",
                "H": "i32", "T": "i32", "D": "i32", "eps": "fp32",
            },
            {"SAVE_RSTD": True, "BLOCK_D": 128},
        ),
        (
            "qk_rmsnorm_bwd",
            triton_ops._fused_qk_rmsnorm_bwd_dx_kernel,
            {
                "dq_out_ptr": "*bf16", "dk_out_ptr": "*bf16",
                "q_ptr": "*bf16", "k_ptr": "*bf16", "qw_ptr": "*bf16", "kw_ptr": "*bf16",
                "q_rstd_ptr": "*fp32", "k_rstd_ptr": "*fp32",
                "dq_ptr": "*bf16", "dk_ptr": "*bf16",
                "sq_b": "i32", "sq_h": "i32", "sq_t": "i32",
                "sk_b": "i32", "sk_h": "i32", "sk_t": "i32",
                "sdqo_b": "i32", "sdqo_h": "i32", "sdqo_t": "i32",
                "sdko_b": "i32", "sdko_h": "i32", "sdko_t": "i32",
                "H": "i32", "T": "i32", "D": "i32",
            },
            {"BLOCK_D": 128},
        ),
    ]
    for name, fn, sig, consts in compile_cases:
        compiled = triton_compile(ASTSource(fn=fn, signature=sig, constexprs=consts), target=target)
        assert len(compiled.asm["ptx"]) > 0, f"Empty PTX for {name}"


# =============================================================================
# 2. Numerical parity of CPU reference paths vs Theta Block primitives
# =============================================================================


def test_fused_layernorm_quant_int8_matches_encoder_block_ln():
    torch.manual_seed(0)
    B, T, C = 2, 16, 256
    blk = Block(d_model=C, n_head=2, condition_dim=None)
    nn.init.normal_(blk.ln_1.weight, mean=1.0, std=0.2)

    x = torch.randn(B, T, C, dtype=torch.float32)
    ref_ln = blk.ln_1(x)
    q, scale = fused_layernorm_quant_int8(
        x, weight=blk.ln_1.weight, bias=blk.ln_1.bias, eps=blk.ln_1.eps
    )
    assert q.dtype == torch.int8
    assert q.shape == (B, T, C)
    assert scale.dtype == torch.float32
    assert scale.shape == (B, T)

    dequant = q.float() * scale.unsqueeze(-1)
    assert _cos_sim(dequant, ref_ln) > 0.9999
    # Verify zero-row edge case produces zero without NaN/Inf
    x_zero = torch.zeros(1, 4, C)
    qz, sz = fused_layernorm_quant_int8(x_zero, weight=blk.ln_1.weight, eps=blk.ln_1.eps)
    assert torch.isfinite(sz).all()
    assert (qz == 0).all()


@pytest.mark.parametrize("cond_seq_len", [1, 16])
def test_fused_adaln_layernorm_quant_int8_matches_decoder_block(cond_seq_len: int):
    torch.manual_seed(1)
    B, T, C, cond_dim = 2, 16, 256, 128
    blk = Block(d_model=C, n_head=2, condition_dim=cond_dim)
    # Give AdaLNHead non-zero weights to exercise non-trivial shift/scale
    nn.init.normal_(blk.adaln.linear.weight, std=0.1)
    nn.init.normal_(blk.adaln.linear.bias, std=0.1)

    x = torch.randn(B, T, C, dtype=torch.float32)
    cond = torch.randn(B, cond_seq_len, cond_dim, dtype=torch.float32)
    shift_1, scale_1, *_ = blk.adaln(cond)

    ref_h = blk.ln_1(x) * (1.0 + scale_1) + shift_1
    q, s = fused_adaln_layernorm_quant_int8(
        x,
        shift=shift_1,
        scale=scale_1,
        weight=blk.ln_1.weight,
        bias=blk.ln_1.bias,
        eps=blk.ln_1.eps,
    )
    assert q.dtype == torch.int8
    assert s.dtype == torch.float32
    dequant = q.float() * s.unsqueeze(-1)
    assert _cos_sim(dequant, ref_h) > 0.9999


def test_fused_gelu_quant_int8_matches_mlp_gelu():
    torch.manual_seed(2)
    B, T, hidden = 2, 16, 1024
    mlp = MLP(d_model=256)
    x = torch.randn(B, T, hidden, dtype=torch.float32) * 2.0

    ref = mlp.gelu(x)
    q, s = fused_gelu_quant_int8(x)
    assert q.dtype == torch.int8
    assert q.shape == (B, T, hidden)
    assert s.shape == (B, T)

    dequant = q.float() * s.unsqueeze(-1)
    assert _cos_sim(dequant, ref) > 0.9998


def test_fused_row_quant_and_fp8_block_helpers():
    torch.manual_seed(3)
    M, K, N = 32, 256, 256
    x = torch.randn(M, K, dtype=torch.bfloat16)

    # INT8 row quant
    q8, s8 = fused_row_quant_int8(x)
    assert q8.dtype == torch.int8
    assert _cos_sim(q8.float() * s8.unsqueeze(-1), x) > 0.9998

    # FP8 row quant
    qf, sf = fused_row_quant_fp8(x)
    assert qf.dtype == torch.float8_e4m3fn
    assert _cos_sim(qf.float() * sf.unsqueeze(-1), x) > 0.999

    # FP8 block-128 quant + block-128 matmul + block-128 dequant
    w = torch.randn(N, K, dtype=torch.float32)
    w_blk = w.view(N // 128, 128, K // 128, 128)
    w_scale = (w_blk.abs().amax(dim=(1, 3)).clamp(min=1e-12) / 448.0).contiguous()
    w_scale_exp = w_scale.repeat_interleave(128, dim=0).repeat_interleave(128, dim=1)
    w_fp8 = (w / w_scale_exp).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)

    w_dq = fp8_dequantize_block_128(w_fp8, w_scale, block_size=(128, 128), out_dtype=torch.float32)
    assert _cos_sim(w_dq, w) > 0.999

    x_fp8, x_scale = fused_block128_quant_fp8(x, block_k=128)
    bias = torch.randn(N, dtype=torch.bfloat16)
    y_fp8 = w8a8_block128_fp8_matmul(x_fp8, x_scale, w_fp8, w_scale, bias=bias, out_dtype=torch.bfloat16)
    y_ref = F.linear(x.float(), w, bias.float())
    assert _cos_sim(y_fp8, y_ref) > 0.998

    # INT32 epilogue parity
    acc = torch.randint(-1000, 1000, (M, N), dtype=torch.int32)
    sa = torch.rand(M, dtype=torch.float32) * 0.05
    sb = torch.rand(N, dtype=torch.float32) * 0.05
    epi = fused_int32_dequant_epilogue(acc, sa, sb, bias=bias, out_dtype=torch.float32)
    epi_ref = acc.float() * sa[:, None] * sb[None, :] + bias.float()[None, :]
    assert torch.allclose(epi, epi_ref, atol=1e-5, rtol=1e-5)


def test_fused_qk_rmsnorm_forward_and_backward_exact_parity():
    torch.manual_seed(4)
    B, T, H, D = 2, 16, 4, 128
    C = H * D
    q_norm = RMSNorm(D)
    k_norm = RMSNorm(D)
    nn.init.normal_(q_norm.weight, mean=1.0, std=0.2)
    nn.init.normal_(k_norm.weight, mean=1.0, std=0.2)

    # Exercise non-contiguous Q, K views exactly as SelfAttention produces them
    qkv_ref = torch.randn(B, T, 3 * C, dtype=torch.float32, requires_grad=True)
    qkv_fused = qkv_ref.detach().clone().requires_grad_(True)

    q_r, k_r, _ = qkv_ref.split(C, dim=2)
    q_r = q_r.view(B, T, H, D).transpose(1, 2)
    k_r = k_r.view(B, T, H, D).transpose(1, 2)
    qo_r, ko_r = q_norm(q_r), k_norm(k_r)

    q_norm_f = copy.deepcopy(q_norm)
    k_norm_f = copy.deepcopy(k_norm)
    q_f, k_f, _ = qkv_fused.split(C, dim=2)
    q_f = q_f.view(B, T, H, D).transpose(1, 2)
    k_f = k_f.view(B, T, H, D).transpose(1, 2)
    qo_f, ko_f = fused_qk_rmsnorm(q_f, k_f, q_norm_f.weight, k_norm_f.weight, eps=q_norm_f.eps)

    assert torch.allclose(qo_f, qo_r, atol=1e-6, rtol=1e-5)
    assert torch.allclose(ko_f, ko_r, atol=1e-6, rtol=1e-5)

    grad_q = torch.randn_like(qo_r)
    grad_k = torch.randn_like(ko_r)
    (qo_r * grad_q + ko_r * grad_k).sum().backward()
    (qo_f * grad_q + ko_f * grad_k).sum().backward()

    assert torch.allclose(qkv_fused.grad, qkv_ref.grad, atol=1e-5, rtol=1e-4)
    assert torch.allclose(q_norm_f.weight.grad, q_norm.weight.grad, atol=1e-5, rtol=1e-4)
    assert torch.allclose(k_norm_f.weight.grad, k_norm.weight.grad, atol=1e-5, rtol=1e-4)


# =============================================================================
# 3. FastInt8W8A8Linear & FastFp8W8A8Linear forward + backward + conversion
# =============================================================================


@pytest.mark.parametrize("backward_mode", ["bf16", "int8"])
@pytest.mark.parametrize("with_bias", [False, True])
def test_fast_int8_linear_forward_and_backward(backward_mode: str, with_bias: bool):
    torch.manual_seed(10)
    B, T, K, N = 2, 16, 256, 384
    ref = nn.Linear(K, N, bias=with_bias).to(torch.float32)
    fast = FastInt8W8A8Linear.from_module(ref, backward_mode=backward_mode)

    # Verify dtype preservation under .to(torch.bfloat16)
    fast_bf16 = copy.deepcopy(fast).to(torch.bfloat16)
    assert fast_bf16.weight_int8.dtype == torch.int8
    assert fast_bf16.weight_scale.dtype == torch.float32

    x_ref = torch.randn(B, T, K, dtype=torch.float32, requires_grad=True)
    x_fast = x_ref.detach().clone().requires_grad_(True)

    y_ref = ref(x_ref)
    y_fast = fast(x_fast)
    assert _cos_sim(y_fast, y_ref) > 0.998

    # Also test pre-quantized inference path matches forward()
    with torch.no_grad():
        qx, sx = fused_row_quant_int8(x_ref)
        y_preq = fast.forward_prequant(qx, sx, out_dtype=torch.float32)
        assert torch.allclose(y_preq, y_fast.detach(), atol=1e-5, rtol=1e-5)

    # Test autograd backward dX (and d_bias if bias=True)
    dy = torch.randn_like(y_ref)
    (y_ref * dy).sum().backward()
    (y_fast * dy).sum().backward()

    assert x_fast.grad is not None
    assert _cos_sim(x_fast.grad, x_ref.grad) > 0.997
    if with_bias:
        assert fast.bias is not None and fast.bias.grad is not None
        assert _cos_sim(fast.bias.grad, ref.bias.grad) > 0.9999


@pytest.mark.parametrize("backward_mode", ["bf16", "fp8"])
@pytest.mark.parametrize("with_bias", [False, True])
def test_fast_fp8_linear_forward_and_backward(backward_mode: str, with_bias: bool):
    torch.manual_seed(11)
    B, T, K, N = 2, 16, 256, 384
    ref = nn.Linear(K, N, bias=with_bias).to(torch.float32)
    fast = FastFp8W8A8Linear.from_module(ref, backward_mode=backward_mode)

    # Verify dtype preservation under .to(torch.bfloat16)
    fast_bf16 = copy.deepcopy(fast).to(torch.bfloat16)
    assert fast_bf16.weight_fp8.dtype == torch.float8_e4m3fn
    assert fast_bf16.weight_scale.dtype == torch.float32

    x_ref = torch.randn(B, T, K, dtype=torch.float32, requires_grad=True)
    x_fast = x_ref.detach().clone().requires_grad_(True)

    y_ref = ref(x_ref)
    y_fast = fast(x_fast)
    assert _cos_sim(y_fast, y_ref) > 0.997

    dy = torch.randn_like(y_ref)
    (y_ref * dy).sum().backward()
    (y_fast * dy).sum().backward()

    assert x_fast.grad is not None
    assert _cos_sim(x_fast.grad, x_ref.grad) > 0.996
    if with_bias:
        assert fast.bias is not None and fast.bias.grad is not None
        assert _cos_sim(fast.bias.grad, ref.bias.grad) > 0.9999


def test_from_module_conversions_torchao_and_finegrained_fp8():
    torch.manual_seed(12)
    K, N = 256, 256
    x = torch.randn(2, 16, K, dtype=torch.bfloat16)

    # 1. TorchAO Int8Tensor -> FastInt8W8A8Linear
    from torchao.quantization import Int8DynamicActivationInt8WeightConfig, quantize_

    m_ao = nn.Linear(K, N, bias=False).to(torch.bfloat16)
    ref_y = m_ao(x)
    quantize_(m_ao, Int8DynamicActivationInt8WeightConfig())
    fast_i8 = FastInt8W8A8Linear.from_module(m_ao, backward_mode="int8")
    assert fast_i8.weight_int8.dtype == torch.int8
    assert _cos_sim(fast_i8(x), ref_y) > 0.998

    # 2. Transformers FineGrainedFP8 FP8Linear (128x128 block) -> FastFp8W8A8Linear
    from transformers.integrations.finegrained_fp8 import FP8Linear

    m_fp8 = FP8Linear(K, N, block_size=(128, 128), has_bias=False)
    w_src = torch.randn(N, K, dtype=torch.float32) * 0.05
    w_blk = w_src.view(N // 128, 128, K // 128, 128)
    s_inv = (w_blk.abs().amax(dim=(1, 3)).clamp(min=1e-12) / 448.0).contiguous()
    s_exp = s_inv.repeat_interleave(128, dim=0).repeat_interleave(128, dim=1)
    m_fp8.weight.data = (w_src / s_exp).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    m_fp8.weight_scale_inv.data = s_inv

    ref_fp8_y = F.linear(x.float(), w_src)
    fast_fp8_blk = FastFp8W8A8Linear.from_module(m_fp8, backward_mode="fp8", repack_per_channel=False)
    assert fast_fp8_blk.block_size == (128, 128)
    assert _cos_sim(fast_fp8_blk(x), ref_fp8_y) > 0.997

    # Test block-128 backward in both bf16 and fp8 modes
    xb = x.detach().clone().requires_grad_(True)
    yb = fast_fp8_blk(xb)
    yb.sum().backward()
    assert xb.grad is not None and torch.isfinite(xb.grad).all()

    fast_fp8_pc = FastFp8W8A8Linear.from_module(m_fp8, backward_mode="bf16", repack_per_channel=True)
    assert fast_fp8_pc.block_size is None
    assert _cos_sim(fast_fp8_pc(x), ref_fp8_y) > 0.997


# =============================================================================
# 4. End-to-end accelerate_theta on tiny synthetic ThetaModel + WeightSpacePipeline
# =============================================================================


class _TinyTargetNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(16, 16)
        self.fc2 = nn.Linear(16, 8)


def _make_tiny_pipeline() -> WeightSpacePipeline:
    torch.manual_seed(99)
    cfg = ThetaConfig(d_model=256, num_layers=1)
    model = ThetaModel(cfg).eval()
    # Give AdaLN heads small non-zero weights so decoder blocks actually run non-trivial AdaLN modulation
    for name, mod in model.named_modules():
        if isinstance(mod, AdaLNHead):
            nn.init.normal_(mod.linear.weight, std=0.02)
            nn.init.normal_(mod.linear.bias, std=0.02)
    pipeline_cfg = {
        "tokenizer_config": {},
        "window_config": {"window_size": 32, "pad_windows": True},
        "signal_dims": PIPELINE_CONFIG["signal_dims"],
    }
    return WeightSpacePipeline(model=model, **pipeline_cfg)


@pytest.mark.parametrize(
    "mode,backward_mode,expected_cls",
    [
        ("int8", "bf16", FastInt8W8A8Linear),
        ("int8", "int8", FastInt8W8A8Linear),
        ("fp8", "bf16", FastFp8W8A8Linear),
        ("fp8", "fp8", FastFp8W8A8Linear),
        ("bf16", "bf16", nn.Linear),
    ],
)
def test_accelerate_theta_end_to_end_encode_decode_refine(
    mode: str,
    backward_mode: str,
    expected_cls: type[nn.Module],
):
    pipe_ref = _make_tiny_pipeline()
    pipe_acc = copy.deepcopy(pipe_ref)
    target_net = _TinyTargetNet()
    lape = {k: torch.randn(512) for k in target_net.state_dict()}

    returned = accelerate_theta(pipe_acc, mode=mode, backward_mode=backward_mode, fuse_ops=True)
    assert returned is pipe_acc
    assert isinstance(pipe_acc._theta_kernel_config, KernelConfig)
    assert pipe_acc._theta_kernel_config.mode == mode

    # Verify ONLY core Transformer blocks were swapped; non-core linears remain untouched nn.Linear
    for side in (pipe_acc.model.autoencoder.encoder, pipe_acc.model.autoencoder.decoder):
        assert len(side.transformer.transformer) == 1
        blk = side.transformer.transformer[0]
        assert isinstance(blk, AcceleratedBlock)
        assert isinstance(blk.attn.c_attn, expected_cls)
        assert isinstance(blk.attn.c_proj, expected_cls)
        assert isinstance(blk.mlp.c_fc, expected_cls)
        assert isinstance(blk.mlp.c_proj, expected_cls)

    for name, mod in pipe_acc.model.named_modules():
        if isinstance(mod, (FastInt8W8A8Linear, FastFp8W8A8Linear)):
            assert is_core_transformer_linear(name), f"Non-core linear was quantized: {name}"

    # 1. Pipeline encode() parity
    enc_ref = pipe_ref.encode(target_net, lape=lape, batch_size=2)
    enc_acc = pipe_acc.encode(target_net, lape=lape, batch_size=2)
    assert len(enc_acc.latents) == len(enc_ref.latents)
    for zr, za in zip(enc_ref.latents, enc_acc.latents, strict=True):
        assert _cos_sim(za, zr) > 0.995

    # 2. Pipeline decode() parity
    dec_ref = pipe_ref.decode(enc_ref, lape=lape, batch_size=2)
    dec_acc = pipe_acc.decode(enc_ref, lape=lape, batch_size=2)
    for k in dec_ref.state_dict:
        assert _cos_sim(dec_acc.state_dict[k], dec_ref.state_dict[k]) > 0.99

    # 3. Refine backward pass (autograd through model.decode -> latents.grad)
    windows = pipe_ref.prepare_state(enc_ref.state_dict, lape=lape)
    pos = torch.stack([w.pos for w in windows])
    sig = {name: torch.stack([w.signals[name] for w in windows]) for name in windows[0].signals}

    z_ref = torch.stack(enc_ref.latents).detach().clone().requires_grad_(True)
    z_acc = torch.stack(enc_ref.latents).detach().clone().requires_grad_(True)

    out_ref = pipe_ref.model.decode(z_ref, pos, signals=sig, batch_size=2)
    out_acc = pipe_acc.model.decode(z_acc, pos, signals=sig, batch_size=2)
    assert _cos_sim(out_acc, out_ref) > 0.995

    target_tokens = torch.randn_like(out_ref)
    F.mse_loss(out_ref, target_tokens).backward()
    F.mse_loss(out_acc, target_tokens).backward()

    assert z_acc.grad is not None
    assert torch.isfinite(z_acc.grad).all()
    assert _cos_sim(z_acc.grad, z_ref.grad) > 0.99


def test_accelerate_theta_auto_detects_torchao_int8():
    from torchao.quantization import Int8DynamicActivationInt8WeightConfig, quantize_

    pipe = _make_tiny_pipeline()
    # Quantize only core Transformer linears via TorchAO
    def _filter(mod: nn.Module, fqn: str) -> bool:
        return isinstance(mod, nn.Linear) and is_core_transformer_linear(fqn)

    quantize_(pipe.model, Int8DynamicActivationInt8WeightConfig(), filter_fn=_filter)
    accelerate_theta(pipe, mode="auto", backward_mode="int8", fuse_ops=True)
    assert pipe._theta_kernel_config.mode == "int8"
    blk = pipe.model.autoencoder.decoder.transformer.transformer[0]
    assert isinstance(blk, AcceleratedBlock)
    assert isinstance(blk.attn.c_attn, FastInt8W8A8Linear)
    assert blk.attn.c_attn.backward_mode == "int8"


def test_benchmark_kernels_cpu_smoke():
    """Verify benchmark_kernels harness runs end-to-end on CPU with tiny synthetic ThetaModel."""
    model = ThetaModel(ThetaConfig(d_model=256, num_layers=1)).eval()
    results = benchmark_kernels(
        base_model=model,
        variants=("bf16", "fp8+kernels", "int8-w8a8+kernels", "int8-w8a8+kernels(int8-bwd)"),
        workloads=("encode", "decode", "refine", "latent_opt"),
        batch_size=1,
        window_size=16,
        device="cpu",
        warmup=1,
        iters=1,
        refine_steps=2,
    )
    assert len(results) == 16
    for r in results:
        assert r.status == "ok", f"{r.variant}:{r.workload} failed: {r.note}"
        assert r.latency_ms_per_window > 0.0
        assert r.cos_sim is not None and r.cos_sim > 0.99
        if r.workload in ("refine", "latent_opt"):
            assert r.grad_cos_sim is not None and r.grad_cos_sim > 0.99
