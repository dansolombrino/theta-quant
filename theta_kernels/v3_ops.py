"""v3 High-throughput, low-memory Triton kernels for Theta inference, refinement & latent optimization.

Adds the Round 3 (v3) kernel breakthroughs on top of ``fast_ops.py``:
1. Fused INT32 dequant + bias + gate + residual epilogue (``fused_int32_dequant_res_gate_epilogue``)
   enabling cuBLASLt ``torch._int_mm`` on small-M (``M <= 256``, 1.7x-5.1x faster ``latent_opt``).
2. Zero-``W^T`` adjoint quantized backward GEMMs (``fused_int8_adjoint_matmul`` and
   ``fused_fp8_adjoint_matmul``) that read forward row-major ``W_q [K_bwd, N_bwd]`` directly,
   eliminating the ``~1.50 GiB`` ``W^T`` cache on ``theta-3B`` (with higher FP8 grad cosine).
3. Direct ``[B, H, T, D]`` attention-gradient output layout (``fused_int8_matmul_bhtd``,
   ``fused_fp8_matmul_bhtd``) eliminating the ``d_attn`` transpose copy on every layer.
4. Signed 2's-complement W4A8 INT4 kernels (``pack_int4_signed_for_w4a8``, ``fused_w4a8_signed_matmul``)
   supporting exact ``[-8, 7]`` AutoRound scaling, both ``group_size=128`` and ``group_size=64``,
   2-op register shift unpacking (``(bp << 4) >> 4``), and Split-K for ``M <= 256``.
5. Exact ``qkv``-free QK-RMSNorm backward (``fused_qk_rmsnorm_bwd_dqkv_quant_from_qk``) using
   ``q / w_q`` and ``k / w_k`` (eliminating ``-1.01 GiB`` at ``bs=2`` / ``-4.03 GiB`` at ``bs=8``).
6. 1-byte FP8 ``fc_out`` activation saving (``fused_gelu_quant_save_fp8`` + ``fused_gelu_bwd_quant_v3``)
   cutting MLP activation VRAM and backward HBM read traffic in half (``cos = 0.99988``), plus
   optional fused ``w_scale`` multiplication in ``fused_mul_gate_quant_v3`` / ``fused_gelu_bwd_quant_v3``
   / ``fused_qk_rmsnorm_bwd_dqkv_quant_from_qk`` for zero-extra-kernel adjoint backward.
7. Single-pass SageAttention QKV prep kernel (``fused_sage_attention_v3``) merging Q/K/V prep into 1 pass.
8. Fused masked relative-MSE loss + gradient kernel (``fused_rel_mse_loss_grad``) for ``refine_latents``.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F

from .fast_ops import _INV_SQRT_2PI, _LOG2E, _m_bucket
from .triton_ops import (
    FP8_E4M3_MAX,
    FP8_MIN_SCALE,
    INT8_MIN_SCALE,
    INT8_QMAX,
    _INV_SQRT2,
    _TRITON_AVAILABLE,
    _broadcast_adaln_strides,
    _should_use_triton,
)

if _TRITON_AVAILABLE:
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice
    from .fast_ops import _prune_gemm_configs


if _TRITON_AVAILABLE:

    # -------------------------------------------------------------------------
    # 1. Fused INT32 Dequant + Bias + Gate + Residual Epilogue (for small-M cuBLAS _int_mm)
    # -------------------------------------------------------------------------
    @triton.jit
    def _fused_int32_dequant_res_gate_kernel(
        acc_ptr,
        sa_ptr,
        sb_ptr,
        bias_ptr,
        res_ptr,
        gate_ptr,
        out_ptr,
        M,
        N,
        T,
        sacc_m,
        sacc_n,
        sr_m,
        sr_n,
        sg_b,
        sg_t,
        sout_m,
        sout_n,
        HAS_BIAS: tl.constexpr,
        HAS_RES: tl.constexpr,
        HAS_GATE: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        pid_n = tl.program_id(1).to(tl.int64)
        rm = pid_m * BM + tl.arange(0, BM)
        rn = pid_n * BN + tl.arange(0, BN)
        m_mask = rm < M
        n_mask = rn < N
        mask = m_mask[:, None] & n_mask[None, :]

        acc = tl.load(acc_ptr + rm[:, None] * sacc_m + rn[None, :] * sacc_n, mask=mask, other=0).to(tl.float32)
        sa = tl.load(sa_ptr + rm, mask=m_mask, other=0.0).to(tl.float32)[:, None]
        sb = tl.load(sb_ptr + rn, mask=n_mask, other=0.0).to(tl.float32)[None, :]
        y = acc * (sa * sb)
        if HAS_BIAS:
            bias = tl.load(bias_ptr + rn, mask=n_mask, other=0.0).to(tl.float32)
            y = y + bias[None, :]
        if HAS_GATE:
            b_idx = rm // T
            t_idx = rm % T
            g = tl.load(
                gate_ptr + b_idx[:, None] * sg_b + t_idx[:, None] * sg_t + rn[None, :],
                mask=mask,
                other=1.0,
            ).to(tl.float32)
            y = y * g
        if HAS_RES:
            res = tl.load(res_ptr + rm[:, None] * sr_m + rn[None, :] * sr_n, mask=mask, other=0.0).to(tl.float32)
            y = res + y
        tl.store(out_ptr + rm[:, None] * sout_m + rn[None, :] * sout_n, y.to(out_ptr.type.element_ty), mask=mask)

    # -------------------------------------------------------------------------
    # 2. Direct [B, H, T, D] Output INT8 & FP8 GEMMs (eliminates d_attn transpose)
    # -------------------------------------------------------------------------
    @triton.autotune(
        configs=[
            # SM 8.6 / 8.9+ Ampere & Ada pipelined configs (BK=64 always safe for FP8 f16-accum;
            # BK=128 pruned automatically when IS_FP8 and USE_F16_ACC or when EVEN_K and K % 128 != 0)
            triton.Config({"BM": 128, "BN": 128, "BK": 64, "GROUP_M": 8}, num_warps=4, num_stages=3),
            triton.Config({"BM": 128, "BN": 128, "BK": 64, "GROUP_M": 8}, num_warps=4, num_stages=4),
            triton.Config({"BM": 128, "BN": 128, "BK": 64, "GROUP_M": 4}, num_warps=4, num_stages=4),
            triton.Config({"BM": 128, "BN": 128, "BK": 64, "GROUP_M": 8}, num_warps=8, num_stages=3),
            triton.Config({"BM": 256, "BN": 128, "BK": 64, "GROUP_M": 8}, num_warps=8, num_stages=3),
            triton.Config({"BM": 128, "BN": 256, "BK": 64, "GROUP_M": 8}, num_warps=8, num_stages=3),
            triton.Config({"BM": 128, "BN": 128, "BK": 128, "GROUP_M": 8}, num_warps=8, num_stages=3),
            triton.Config({"BM": 128, "BN": 128, "BK": 128, "GROUP_M": 4}, num_warps=8, num_stages=3),
            triton.Config({"BM": 128, "BN": 64, "BK": 64, "GROUP_M": 8}, num_warps=4, num_stages=4),
            triton.Config({"BM": 64, "BN": 128, "BK": 64, "GROUP_M": 8}, num_warps=4, num_stages=4),
            triton.Config({"BM": 64, "BN": 64, "BK": 128, "GROUP_M": 8}, num_warps=4, num_stages=4),
            triton.Config({"BM": 32, "BN": 64, "BK": 64, "GROUP_M": 8}, num_warps=4, num_stages=4),
            # SM 7.5 Turing (64 KB SMEM) num_stages=2 configs
            triton.Config({"BM": 128, "BN": 128, "BK": 64, "GROUP_M": 4}, num_warps=4, num_stages=2),
            triton.Config({"BM": 128, "BN": 64, "BK": 64, "GROUP_M": 4}, num_warps=4, num_stages=2),
            triton.Config({"BM": 64, "BN": 128, "BK": 64, "GROUP_M": 4}, num_warps=4, num_stages=2),
            triton.Config({"BM": 64, "BN": 64, "BK": 128, "GROUP_M": 4}, num_warps=4, num_stages=2),
        ],
        key=["M_BUCKET", "N", "K", "IS_FP8", "ADJOINT", "USE_F16_ACC"],
        prune_configs_by={"early_config_prune": _prune_gemm_configs},
    )
    @triton.jit
    def _fused_gemm_bhtd_kernel(
        A_ptr,
        B_ptr,
        SA_ptr,
        SB_ptr,
        C_ptr,
        M,
        N,
        K,
        M_BUCKET,
        T,
        H,
        sa_m,
        sa_k,
        sb_n,
        sb_k,
        sc_b,
        sc_h,
        sc_t,
        D: tl.constexpr,
        IS_FP8: tl.constexpr,
        ADJOINT: tl.constexpr,
        USE_F16_ACC: tl.constexpr,
        EVEN_K: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        GROUP_M: tl.constexpr,
    ):
        # Writes [B*T, H*D] directly into contiguous [B, H, T, D] layout!
        pid = tl.program_id(0)
        num_pid_m = tl.cdiv(M, BM)
        num_pid_n = tl.cdiv(N, BN)
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

        rm = tl.max_contiguous(tl.multiple_of(pid_m * BM + tl.arange(0, BM), BM), BM)
        rn = tl.max_contiguous(tl.multiple_of(pid_n * BN + tl.arange(0, BN), BN), BN)
        rk = tl.max_contiguous(tl.multiple_of(tl.arange(0, BK), BK), BK)
        m_mask = rm < M
        n_mask = rn < N
        rm_s = tl.where(m_mask, rm, 0)
        rn_s = tl.where(n_mask, rn, 0)

        a_ptrs = A_ptr + rm_s[:, None].to(tl.int64) * sa_m + rk[None, :].to(tl.int64) * sa_k
        b_ptrs = B_ptr + rn_s[None, :].to(tl.int64) * sb_n + rk[:, None].to(tl.int64) * sb_k

        if IS_FP8:
            acc_f32 = tl.zeros((BM, BN), dtype=tl.float32)
            for kb in range(0, tl.cdiv(K, BK)):
                if EVEN_K:
                    a = tl.load(a_ptrs)
                    b = tl.load(b_ptrs)
                else:
                    k_mask = (kb * BK + rk) < K
                    a = tl.load(a_ptrs, mask=k_mask[None, :], other=0.0)
                    b = tl.load(b_ptrs, mask=k_mask[:, None], other=0.0)
                if USE_F16_ACC:
                    acc_f32 += tl.dot(a, b, out_dtype=tl.float16).to(tl.float32)
                else:
                    acc_f32 = tl.dot(a, b, acc=acc_f32, out_dtype=tl.float32)
                a_ptrs += BK * sa_k
                b_ptrs += BK * sb_k
            sa = tl.load(SA_ptr + rm, mask=m_mask, other=0.0).to(tl.float32)[:, None]
            if ADJOINT:
                y = acc_f32 * sa
            else:
                sb = tl.load(SB_ptr + rn, mask=n_mask, other=0.0).to(tl.float32)[None, :]
                y = acc_f32 * (sa * sb)
        else:
            acc = tl.zeros((BM, BN), dtype=tl.int32)
            for kb in range(0, tl.cdiv(K, BK)):
                if EVEN_K:
                    a = tl.load(a_ptrs)
                    b = tl.load(b_ptrs)
                else:
                    k_mask = (kb * BK + rk) < K
                    a = tl.load(a_ptrs, mask=k_mask[None, :], other=0)
                    b = tl.load(b_ptrs, mask=k_mask[:, None], other=0)
                acc = tl.dot(a, b, acc=acc, out_dtype=tl.int32)
                a_ptrs += BK * sa_k
                b_ptrs += BK * sb_k
            sa = tl.load(SA_ptr + rm, mask=m_mask, other=0.0).to(tl.float32)[:, None]
            if ADJOINT:
                y = acc.to(tl.float32) * sa
            else:
                sb = tl.load(SB_ptr + rn, mask=n_mask, other=0.0).to(tl.float32)[None, :]
                y = acc.to(tl.float32) * (sa * sb)

        b_idx = (rm // T).to(tl.int64)
        t_idx = (rm % T).to(tl.int64)
        h_idx = (rn // D).to(tl.int64)
        d_idx = (rn % D).to(tl.int64)
        c_ptrs = C_ptr + b_idx[:, None] * sc_b + h_idx[None, :] * sc_h + t_idx[:, None] * sc_t + d_idx[None, :]
        tl.store(c_ptrs, y.to(C_ptr.type.element_ty), mask=m_mask[:, None] & n_mask[None, :])

    # -------------------------------------------------------------------------
    # 3. Zero-W^T Adjoint Quantized Backward NN GEMMs (INT8 & SM89 FP8)
    # -------------------------------------------------------------------------
    @triton.autotune(
        configs=[
            # SM 8.6 / 8.9+ Ampere & Ada pipelined configs (GROUP_M=8 & GROUP_M=4)
            triton.Config({"BM": 128, "BN": 128, "BK": 64, "GROUP_M": 8}, num_warps=4, num_stages=3),
            triton.Config({"BM": 128, "BN": 128, "BK": 64, "GROUP_M": 8}, num_warps=4, num_stages=4),
            triton.Config({"BM": 128, "BN": 128, "BK": 64, "GROUP_M": 4}, num_warps=4, num_stages=4),
            triton.Config({"BM": 128, "BN": 128, "BK": 64, "GROUP_M": 8}, num_warps=8, num_stages=3),
            triton.Config({"BM": 128, "BN": 128, "BK": 64, "GROUP_M": 4}, num_warps=4, num_stages=3),
            triton.Config({"BM": 128, "BN": 128, "BK": 128, "GROUP_M": 8}, num_warps=8, num_stages=3),
            triton.Config({"BM": 128, "BN": 128, "BK": 128, "GROUP_M": 4}, num_warps=8, num_stages=3),
            triton.Config({"BM": 256, "BN": 128, "BK": 64, "GROUP_M": 8}, num_warps=8, num_stages=3),
            triton.Config({"BM": 256, "BN": 128, "BK": 64, "GROUP_M": 4}, num_warps=8, num_stages=3),
            triton.Config({"BM": 128, "BN": 256, "BK": 64, "GROUP_M": 8}, num_warps=8, num_stages=3),
            triton.Config({"BM": 128, "BN": 256, "BK": 64, "GROUP_M": 4}, num_warps=8, num_stages=3),
            triton.Config({"BM": 128, "BN": 64, "BK": 128, "GROUP_M": 4}, num_warps=4, num_stages=3),
            triton.Config({"BM": 64, "BN": 128, "BK": 128, "GROUP_M": 4}, num_warps=4, num_stages=3),
            triton.Config({"BM": 128, "BN": 64, "BK": 128, "GROUP_M": 8}, num_warps=4, num_stages=4),
            triton.Config({"BM": 64, "BN": 128, "BK": 128, "GROUP_M": 8}, num_warps=4, num_stages=4),
            triton.Config({"BM": 64, "BN": 64, "BK": 128, "GROUP_M": 8}, num_warps=4, num_stages=4),
            triton.Config({"BM": 32, "BN": 64, "BK": 128, "GROUP_M": 8}, num_warps=4, num_stages=4),
            # SM 7.5 Turing (64 KB SMEM) num_stages=2 configs
            triton.Config({"BM": 128, "BN": 128, "BK": 64, "GROUP_M": 4}, num_warps=4, num_stages=2),
            triton.Config({"BM": 128, "BN": 64, "BK": 64, "GROUP_M": 4}, num_warps=4, num_stages=2),
            triton.Config({"BM": 64, "BN": 128, "BK": 64, "GROUP_M": 4}, num_warps=4, num_stages=2),
            triton.Config({"BM": 64, "BN": 64, "BK": 128, "GROUP_M": 4}, num_warps=4, num_stages=2),
        ],
        key=["M_BUCKET", "N", "K"],
        prune_configs_by={"early_config_prune": _prune_gemm_configs},
    )
    @triton.jit
    def _adjoint_int8_nn_kernel(
        A_ptr,
        W_ptr,
        SA_ptr,
        C_ptr,
        M,
        N,
        K,
        M_BUCKET,
        sa_m,
        sa_k,
        sw_k,
        sw_n,
        sc_m,
        sc_n,
        EVEN_K: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        GROUP_M: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_pid_m = tl.cdiv(M, BM)
        num_pid_n = tl.cdiv(N, BN)
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

        rm = tl.max_contiguous(tl.multiple_of(pid_m * BM + tl.arange(0, BM), BM), BM)
        rn = tl.max_contiguous(tl.multiple_of(pid_n * BN + tl.arange(0, BN), BN), BN)
        rk = tl.max_contiguous(tl.multiple_of(tl.arange(0, BK), BK), BK)
        m_mask = rm < M
        n_mask = rn < N
        rm_s = tl.where(m_mask, rm, 0)
        rn_s = tl.where(n_mask, rn, 0)

        a_ptrs = A_ptr + rm_s[:, None].to(tl.int64) * sa_m + rk[None, :].to(tl.int64) * sa_k
        w_ptrs = W_ptr + rk[:, None].to(tl.int64) * sw_k + rn_s[None, :].to(tl.int64) * sw_n

        acc = tl.zeros((BM, BN), dtype=tl.int32)
        for kb in range(0, tl.cdiv(K, BK)):
            if EVEN_K:
                a = tl.load(a_ptrs)
                w = tl.load(w_ptrs)
            else:
                k_mask = (kb * BK + rk) < K
                a = tl.load(a_ptrs, mask=k_mask[None, :], other=0)
                w = tl.load(w_ptrs, mask=k_mask[:, None], other=0)
            acc = tl.dot(a, w, acc=acc, out_dtype=tl.int32)
            a_ptrs += BK * sa_k
            w_ptrs += BK * sw_k

        sa = tl.load(SA_ptr + rm, mask=m_mask, other=0.0).to(tl.float32)[:, None]
        y = acc.to(tl.float32) * sa
        tl.store(
            C_ptr + rm[:, None].to(tl.int64) * sc_m + rn[None, :].to(tl.int64) * sc_n,
            y.to(C_ptr.type.element_ty),
            mask=m_mask[:, None] & n_mask[None, :],
        )

    @triton.autotune(
        configs=[
            # SM 8.6 / 8.9+ Ampere & Ada pipelined configs (all BK=64 -> 64*448*1.75=50,176 < 65,504)
            triton.Config({"BM": 128, "BN": 128, "BK": 64, "GROUP_M": 8}, num_warps=4, num_stages=3),
            triton.Config({"BM": 128, "BN": 128, "BK": 64, "GROUP_M": 8}, num_warps=4, num_stages=4),
            triton.Config({"BM": 128, "BN": 128, "BK": 64, "GROUP_M": 4}, num_warps=4, num_stages=4),
            triton.Config({"BM": 128, "BN": 128, "BK": 64, "GROUP_M": 8}, num_warps=8, num_stages=3),
            triton.Config({"BM": 256, "BN": 128, "BK": 64, "GROUP_M": 8}, num_warps=8, num_stages=3),
            triton.Config({"BM": 256, "BN": 128, "BK": 64, "GROUP_M": 4}, num_warps=8, num_stages=3),
            triton.Config({"BM": 128, "BN": 256, "BK": 64, "GROUP_M": 8}, num_warps=8, num_stages=3),
            triton.Config({"BM": 128, "BN": 256, "BK": 64, "GROUP_M": 4}, num_warps=8, num_stages=3),
            triton.Config({"BM": 128, "BN": 64, "BK": 64, "GROUP_M": 8}, num_warps=4, num_stages=4),
            triton.Config({"BM": 128, "BN": 64, "BK": 64, "GROUP_M": 4}, num_warps=4, num_stages=4),
            triton.Config({"BM": 64, "BN": 128, "BK": 64, "GROUP_M": 8}, num_warps=4, num_stages=4),
            triton.Config({"BM": 64, "BN": 128, "BK": 64, "GROUP_M": 4}, num_warps=4, num_stages=4),
            triton.Config({"BM": 64, "BN": 64, "BK": 64, "GROUP_M": 8}, num_warps=4, num_stages=4),
            triton.Config({"BM": 32, "BN": 64, "BK": 64, "GROUP_M": 8}, num_warps=4, num_stages=4),
            # SM 7.5 Turing (64 KB SMEM) num_stages=2 configs
            triton.Config({"BM": 128, "BN": 128, "BK": 64, "GROUP_M": 4}, num_warps=4, num_stages=2),
            triton.Config({"BM": 128, "BN": 64, "BK": 64, "GROUP_M": 4}, num_warps=4, num_stages=2),
            triton.Config({"BM": 64, "BN": 128, "BK": 64, "GROUP_M": 4}, num_warps=4, num_stages=2),
            triton.Config({"BM": 64, "BN": 64, "BK": 64, "GROUP_M": 4}, num_warps=4, num_stages=2),
        ],
        key=["M_BUCKET", "N", "K", "USE_F16_ACC"],
        prune_configs_by={"early_config_prune": _prune_gemm_configs},
    )
    @triton.jit
    def _adjoint_fp8_nn_kernel(
        A_ptr,
        W_ptr,
        SA_ptr,
        C_ptr,
        M,
        N,
        K,
        M_BUCKET,
        sa_m,
        sa_k,
        sw_k,
        sw_n,
        sc_m,
        sc_n,
        USE_F16_ACC: tl.constexpr,
        EVEN_K: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        GROUP_M: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_pid_m = tl.cdiv(M, BM)
        num_pid_n = tl.cdiv(N, BN)
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

        rm = tl.max_contiguous(tl.multiple_of(pid_m * BM + tl.arange(0, BM), BM), BM)
        rn = tl.max_contiguous(tl.multiple_of(pid_n * BN + tl.arange(0, BN), BN), BN)
        rk = tl.max_contiguous(tl.multiple_of(tl.arange(0, BK), BK), BK)
        m_mask = rm < M
        n_mask = rn < N
        rm_s = tl.where(m_mask, rm, 0)
        rn_s = tl.where(n_mask, rn, 0)

        a_ptrs = A_ptr + rm_s[:, None].to(tl.int64) * sa_m + rk[None, :].to(tl.int64) * sa_k
        w_ptrs = W_ptr + rk[:, None].to(tl.int64) * sw_k + rn_s[None, :].to(tl.int64) * sw_n

        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for kb in range(0, tl.cdiv(K, BK)):
            if EVEN_K:
                a = tl.load(a_ptrs)
                w = tl.load(w_ptrs)
            else:
                k_mask = (kb * BK + rk) < K
                a = tl.load(a_ptrs, mask=k_mask[None, :], other=0.0)
                w = tl.load(w_ptrs, mask=k_mask[:, None], other=0.0)
            if USE_F16_ACC:
                acc += tl.dot(a, w, out_dtype=tl.float16).to(tl.float32)
            else:
                acc = tl.dot(a, w, acc=acc, out_dtype=tl.float32)
            a_ptrs += BK * sa_k
            w_ptrs += BK * sw_k

        sa = tl.load(SA_ptr + rm, mask=m_mask, other=0.0).to(tl.float32)[:, None]
        y = acc * sa
        tl.store(
            C_ptr + rm[:, None].to(tl.int64) * sc_m + rn[None, :].to(tl.int64) * sc_n,
            y.to(C_ptr.type.element_ty),
            mask=m_mask[:, None] & n_mask[None, :],
        )

    # -------------------------------------------------------------------------
    # 4. Signed 2's-Complement W4A8 INT4 Kernels (g128, g64, and Split-K for small M)
    # -------------------------------------------------------------------------
    @triton.autotune(
        configs=[
            triton.Config({"BM": 64, "BN": 128, "GROUP_M": 8}, num_warps=4, num_stages=3),
            triton.Config({"BM": 128, "BN": 128, "GROUP_M": 8}, num_warps=4, num_stages=3),
            triton.Config({"BM": 128, "BN": 128, "GROUP_M": 8}, num_warps=8, num_stages=3),
            triton.Config({"BM": 256, "BN": 128, "GROUP_M": 8}, num_warps=8, num_stages=3),
            triton.Config({"BM": 128, "BN": 256, "GROUP_M": 8}, num_warps=8, num_stages=3),
            triton.Config({"BM": 64, "BN": 64, "GROUP_M": 8}, num_warps=4, num_stages=4),
            triton.Config({"BM": 32, "BN": 64, "GROUP_M": 8}, num_warps=4, num_stages=4),
        ],
        key=["M_BUCKET", "N", "K", "HAS_RES", "HAS_GATE", "GROUP_SIZE"],
    )
    @triton.jit
    def _w4a8_signed_gemm_kernel(
        A_ptr,
        B_packed_ptr,
        SA_ptr,
        SB_ptr,
        Bias_ptr,
        Res_ptr,
        Gate_ptr,
        C_ptr,
        M,
        N,
        K,
        M_BUCKET,
        T,
        sa_m,
        sa_k,
        sb_n,
        sb_k,
        sbs_n,
        sbs_g,
        sr_m,
        sr_n,
        sg_b,
        sg_t,
        sc_m,
        sc_n,
        HAS_BIAS: tl.constexpr,
        HAS_RES: tl.constexpr,
        HAS_GATE: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        GROUP_M: tl.constexpr,
    ):
        # B_packed is signed int8 [N, K//2]: low nibble = (bp << 4) >> 4, high nibble = bp >> 4 (range [-8, 7]).
        pid = tl.program_id(0)
        num_pid_m = tl.cdiv(M, BM)
        num_pid_n = tl.cdiv(N, BN)
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

        rm = pid_m * BM + tl.arange(0, BM)
        rn = pid_n * BN + tl.arange(0, BN)
        m_mask = rm < M
        n_mask = rn < N
        rk_half = tl.arange(0, 64)

        acc_f32 = tl.zeros((BM, BN), dtype=tl.float32)
        b_ptrs = B_packed_ptr + rn[None, :].to(tl.int64) * sb_n + rk_half[:, None].to(tl.int64) * sb_k
        a_lo_ptrs = A_ptr + rm[:, None].to(tl.int64) * sa_m + rk_half[None, :].to(tl.int64) * sa_k
        a_hi_ptrs = A_ptr + rm[:, None].to(tl.int64) * sa_m + (64 + rk_half)[None, :].to(tl.int64) * sa_k
        sb_ptrs = SB_ptr + rn.to(tl.int64) * sbs_n

        for _ in range(0, K // 128):
            bp = tl.load(b_ptrs, mask=n_mask[None, :], other=0)
            b_lo = (bp << 4) >> 4
            b_hi = bp >> 4
            a_lo = tl.load(a_lo_ptrs, mask=m_mask[:, None], other=0)
            a_hi = tl.load(a_hi_ptrs, mask=m_mask[:, None], other=0)
            if GROUP_SIZE == 64:
                dot_lo = tl.dot(a_lo, b_lo, out_dtype=tl.int32)
                sb_lo = tl.load(sb_ptrs, mask=n_mask, other=0.0).to(tl.float32)
                acc_f32 += dot_lo.to(tl.float32) * sb_lo[None, :]
                dot_hi = tl.dot(a_hi, b_hi, out_dtype=tl.int32)
                sb_hi = tl.load(sb_ptrs + sbs_g, mask=n_mask, other=0.0).to(tl.float32)
                acc_f32 += dot_hi.to(tl.float32) * sb_hi[None, :]
                sb_ptrs += 2 * sbs_g
            else:
                dot_g = tl.dot(a_lo, b_lo, out_dtype=tl.int32)
                dot_g = tl.dot(a_hi, b_hi, acc=dot_g, out_dtype=tl.int32)
                sb = tl.load(sb_ptrs, mask=n_mask, other=0.0).to(tl.float32)
                acc_f32 += dot_g.to(tl.float32) * sb[None, :]
                sb_ptrs += sbs_g
            b_ptrs += 64 * sb_k
            a_lo_ptrs += 128 * sa_k
            a_hi_ptrs += 128 * sa_k

        sa = tl.load(SA_ptr + rm, mask=m_mask, other=0.0).to(tl.float32)[:, None]
        y = acc_f32 * sa
        if HAS_BIAS:
            bias = tl.load(Bias_ptr + rn, mask=n_mask, other=0.0).to(tl.float32)
            y = y + bias[None, :]
        if HAS_GATE:
            b_idx = rm // T
            t_idx = rm % T
            gate = tl.load(
                Gate_ptr + b_idx[:, None].to(tl.int64) * sg_b + t_idx[:, None].to(tl.int64) * sg_t + rn[None, :].to(tl.int64),
                mask=m_mask[:, None] & n_mask[None, :],
                other=1.0,
            ).to(tl.float32)
            y = y * gate
        if HAS_RES:
            res = tl.load(
                Res_ptr + rm[:, None].to(tl.int64) * sr_m + rn[None, :].to(tl.int64) * sr_n,
                mask=m_mask[:, None] & n_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            y = res + y

        tl.store(
            C_ptr + rm[:, None].to(tl.int64) * sc_m + rn[None, :].to(tl.int64) * sc_n,
            y.to(C_ptr.type.element_ty),
            mask=m_mask[:, None] & n_mask[None, :],
        )

    @triton.autotune(
        configs=[
            triton.Config({"BM": 64, "BN": 64, "SPLIT_K": 4}, num_warps=4, num_stages=3),
            triton.Config({"BM": 64, "BN": 64, "SPLIT_K": 8}, num_warps=4, num_stages=3),
            triton.Config({"BM": 64, "BN": 128, "SPLIT_K": 4}, num_warps=4, num_stages=3),
            triton.Config({"BM": 64, "BN": 128, "SPLIT_K": 8}, num_warps=4, num_stages=3),
            triton.Config({"BM": 32, "BN": 64, "SPLIT_K": 8}, num_warps=4, num_stages=3),
        ],
        key=["M_BUCKET", "N", "K", "GROUP_SIZE"],
    )
    @triton.jit
    def _w4a8_signed_splitk_kernel(
        A_ptr,
        B_packed_ptr,
        SA_ptr,
        SB_ptr,
        C_f32_ptr,
        M,
        N,
        K,
        M_BUCKET,
        sa_m,
        sa_k,
        sb_n,
        sb_k,
        sbs_n,
        sbs_g,
        sc_m,
        sc_n,
        GROUP_SIZE: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        SPLIT_K: tl.constexpr,
    ):
        pid_mn = tl.program_id(0)
        pid_k = tl.program_id(1)
        num_pid_n = tl.cdiv(N, BN)
        pid_m = pid_mn // num_pid_n
        pid_n = pid_mn % num_pid_n

        rm = pid_m * BM + tl.arange(0, BM)
        rn = pid_n * BN + tl.arange(0, BN)
        m_mask = rm < M
        n_mask = rn < N
        rk_half = tl.arange(0, 64)

        num_g128 = K // 128
        g_per_split = tl.cdiv(num_g128, SPLIT_K)
        g_start = pid_k * g_per_split
        g_end = tl.minimum(g_start + g_per_split, num_g128)

        acc_f32 = tl.zeros((BM, BN), dtype=tl.float32)
        b_ptrs = B_packed_ptr + rn[None, :].to(tl.int64) * sb_n + (g_start * 64 + rk_half)[:, None].to(tl.int64) * sb_k
        a_lo_ptrs = A_ptr + rm[:, None].to(tl.int64) * sa_m + (g_start * 128 + rk_half)[None, :].to(tl.int64) * sa_k
        a_hi_ptrs = A_ptr + rm[:, None].to(tl.int64) * sa_m + (g_start * 128 + 64 + rk_half)[None, :].to(tl.int64) * sa_k
        scale_mul = 2 if GROUP_SIZE == 64 else 1
        sb_ptrs = SB_ptr + rn.to(tl.int64) * sbs_n + (g_start * scale_mul) * sbs_g

        for _ in range(g_start, g_end):
            bp = tl.load(b_ptrs, mask=n_mask[None, :], other=0)
            b_lo = (bp << 4) >> 4
            b_hi = bp >> 4
            a_lo = tl.load(a_lo_ptrs, mask=m_mask[:, None], other=0)
            a_hi = tl.load(a_hi_ptrs, mask=m_mask[:, None], other=0)
            if GROUP_SIZE == 64:
                dot_lo = tl.dot(a_lo, b_lo, out_dtype=tl.int32)
                sb_lo = tl.load(sb_ptrs, mask=n_mask, other=0.0).to(tl.float32)
                acc_f32 += dot_lo.to(tl.float32) * sb_lo[None, :]
                dot_hi = tl.dot(a_hi, b_hi, out_dtype=tl.int32)
                sb_hi = tl.load(sb_ptrs + sbs_g, mask=n_mask, other=0.0).to(tl.float32)
                acc_f32 += dot_hi.to(tl.float32) * sb_hi[None, :]
                sb_ptrs += 2 * sbs_g
            else:
                dot_g = tl.dot(a_lo, b_lo, out_dtype=tl.int32)
                dot_g = tl.dot(a_hi, b_hi, acc=dot_g, out_dtype=tl.int32)
                sb = tl.load(sb_ptrs, mask=n_mask, other=0.0).to(tl.float32)
                acc_f32 += dot_g.to(tl.float32) * sb[None, :]
                sb_ptrs += sbs_g
            b_ptrs += 64 * sb_k
            a_lo_ptrs += 128 * sa_k
            a_hi_ptrs += 128 * sa_k

        sa = tl.load(SA_ptr + rm, mask=m_mask, other=0.0).to(tl.float32)[:, None]
        y = acc_f32 * sa
        tl.atomic_add(
            C_f32_ptr + rm[:, None].to(tl.int64) * sc_m + rn[None, :].to(tl.int64) * sc_n,
            y,
            mask=m_mask[:, None] & n_mask[None, :],
        )

    # -------------------------------------------------------------------------
    # 4b. SM89 FP8->FP16-Accum Split-K GEMM (for small M <= 256: saturates all 128 SMs,
    #     100% pure Triton -> immune to CUDA 12.8 cuBLASLt non-default-stream deadlocks!)
    # -------------------------------------------------------------------------
    @triton.autotune(
        configs=[
            triton.Config({"BM": 64, "BN": 64, "BK": 64, "SPLIT_K": 4}, num_warps=4, num_stages=3),
            triton.Config({"BM": 64, "BN": 64, "BK": 64, "SPLIT_K": 8}, num_warps=4, num_stages=3),
            triton.Config({"BM": 64, "BN": 128, "BK": 64, "SPLIT_K": 4}, num_warps=4, num_stages=3),
            triton.Config({"BM": 64, "BN": 128, "BK": 64, "SPLIT_K": 8}, num_warps=4, num_stages=3),
            triton.Config({"BM": 32, "BN": 64, "BK": 64, "SPLIT_K": 8}, num_warps=4, num_stages=3),
        ],
        key=["M_BUCKET", "N", "K"],
    )
    @triton.jit
    def _fp8_f16acc_splitk_kernel(
        A_ptr,
        B_ptr,
        SA_ptr,
        SB_ptr,
        C_f32_ptr,
        M,
        N,
        K,
        M_BUCKET,
        sa_m,
        sa_k,
        sb_n,
        sb_k,
        sc_m,
        sc_n,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        SPLIT_K: tl.constexpr,
    ):
        pid_mn = tl.program_id(0)
        pid_k = tl.program_id(1)
        num_pid_n = tl.cdiv(N, BN)
        pid_m = pid_mn // num_pid_n
        pid_n = pid_mn % num_pid_n

        rm = pid_m * BM + tl.arange(0, BM)
        rn = pid_n * BN + tl.arange(0, BN)
        rk = tl.arange(0, BK)
        m_mask = rm < M
        n_mask = rn < N

        num_kb = tl.cdiv(K, BK)
        kb_per_split = tl.cdiv(num_kb, SPLIT_K)
        kb_start = pid_k * kb_per_split
        kb_end = tl.minimum(kb_start + kb_per_split, num_kb)

        a_ptrs = A_ptr + rm[:, None].to(tl.int64) * sa_m + (kb_start * BK + rk)[None, :].to(tl.int64) * sa_k
        b_ptrs = B_ptr + rn[None, :].to(tl.int64) * sb_n + (kb_start * BK + rk)[:, None].to(tl.int64) * sb_k

        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for kb in range(kb_start, kb_end):
            k_mask = (kb * BK + rk) < K
            a = tl.load(a_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
            b = tl.load(b_ptrs, mask=k_mask[:, None] & n_mask[None, :], other=0.0)
            acc += tl.dot(a, b, out_dtype=tl.float16).to(tl.float32)
            a_ptrs += BK * sa_k
            b_ptrs += BK * sb_k

        sa = tl.load(SA_ptr + rm, mask=m_mask, other=0.0).to(tl.float32)[:, None]
        sb = tl.load(SB_ptr + rn, mask=n_mask, other=0.0).to(tl.float32)[None, :]
        y = acc * (sa * sb)
        tl.atomic_add(
            C_f32_ptr + rm[:, None].to(tl.int64) * sc_m + rn[None, :].to(tl.int64) * sc_n,
            y,
            mask=m_mask[:, None] & n_mask[None, :],
        )

    @triton.jit
    def _f32_bias_gate_res_cast_kernel(
        in_ptr,
        bias_ptr,
        res_ptr,
        gate_ptr,
        out_ptr,
        M,
        N,
        T,
        sin_m,
        sin_n,
        sr_m,
        sr_n,
        sg_b,
        sg_t,
        sout_m,
        sout_n,
        HAS_BIAS: tl.constexpr,
        HAS_RES: tl.constexpr,
        HAS_GATE: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        pid_n = tl.program_id(1).to(tl.int64)
        rm = pid_m * BM + tl.arange(0, BM)
        rn = pid_n * BN + tl.arange(0, BN)
        m_mask = rm < M
        n_mask = rn < N
        mask = m_mask[:, None] & n_mask[None, :]
        y = tl.load(in_ptr + rm[:, None] * sin_m + rn[None, :] * sin_n, mask=mask, other=0.0).to(tl.float32)
        if HAS_BIAS:
            y = y + tl.load(bias_ptr + rn, mask=n_mask, other=0.0).to(tl.float32)[None, :]
        if HAS_GATE:
            b_idx = rm // T
            t_idx = rm % T
            g = tl.load(gate_ptr + b_idx[:, None] * sg_b + t_idx[:, None] * sg_t + rn[None, :], mask=mask, other=1.0).to(tl.float32)
            y = y * g
        if HAS_RES:
            y = tl.load(res_ptr + rm[:, None] * sr_m + rn[None, :] * sr_n, mask=mask, other=0.0).to(tl.float32) + y
        tl.store(out_ptr + rm[:, None] * sout_m + rn[None, :] * sout_n, y.to(out_ptr.type.element_ty), mask=mask)

    # -------------------------------------------------------------------------
    # 5. Exact qkv-Free QK-RMSNorm Backward + dQ/dK/dV Concat + Quant (+ optional w_scale)
    # -------------------------------------------------------------------------
    @triton.jit
    def _fused_qk_rmsnorm_bwd_from_qk_kernel(
        dq_ptr,
        dk_ptr,
        dv_ptr,
        q_ptr,
        k_ptr,
        qw_ptr,
        kw_ptr,
        q_rstd_ptr,
        k_rstd_ptr,
        w_scale_ptr,
        out_q_ptr,
        out_s_ptr,
        sdq_b,
        sdq_h,
        sdq_t,
        sdk_b,
        sdk_h,
        sdk_t,
        sdv_b,
        sdv_h,
        sdv_t,
        sq_b,
        sq_h,
        sq_t,
        sk_b,
        sk_h,
        sk_t,
        stride_out,
        H,
        T,
        D: tl.constexpr,
        IS_FP8: tl.constexpr,
        HAS_W_SCALE: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        # Exact identity using saved normalized q, k (zero saved qkv!):
        #   q = q_raw * q_rstd * qw  =>  q_hat = q / qw = q_raw * q_rstd
        #   dot(dq * qw, q_hat) = dot(dq, q)
        #   dq_in = q_rstd * (dq * qw - (dot(dq, q) / D) * (q / qw))
        row = tl.program_id(0).to(tl.int64)
        b = row // T
        t = row % T
        C = H * D
        NH_PAD: tl.constexpr = BLOCK_C // D
        h_idx = tl.arange(0, NH_PAD)[:, None]
        d_1d = tl.arange(0, D)
        d_idx = d_1d[None, :]
        h_mask_1d = h_idx < H
        mask_2d = h_mask_1d & (d_idx < D)
        out_offs = h_idx * D + d_idx
        inv_d: tl.constexpr = 1.0 / D

        # Stage 1: Q backward -> dq_in + amax_q (minimizes peak live registers; D reciprocals vs BLOCK_C)
        q_norm = tl.load(q_ptr + b * sq_b + h_idx * sq_h + t * sq_t + d_idx, mask=mask_2d, other=0.0).to(tl.float32)
        dq = tl.load(dq_ptr + b * sdq_b + h_idx * sdq_h + t * sdq_t + d_idx, mask=mask_2d, other=0.0).to(tl.float32)
        qw = tl.load(qw_ptr + d_1d).to(tl.float32)[None, :]
        inv_qw = 1.0 / qw
        qr = tl.load(q_rstd_ptr + (b * H + h_idx) * T + t, mask=h_mask_1d, other=1.0).to(tl.float32)
        dot_q = tl.sum(dq * q_norm, axis=1)[:, None]
        dq_in = qr * (dq * qw - (dot_q * inv_d) * (q_norm * inv_qw))
        if HAS_W_SCALE:
            ws_q = tl.load(w_scale_ptr + out_offs, mask=mask_2d, other=0.0).to(tl.float32)
            dq_in = dq_in * ws_q
        dq_in = tl.where(mask_2d, dq_in, 0.0)
        amax_q = tl.max(tl.abs(dq_in))

        # Stage 2: K backward -> dk_in + amax_k
        k_norm = tl.load(k_ptr + b * sk_b + h_idx * sk_h + t * sk_t + d_idx, mask=mask_2d, other=0.0).to(tl.float32)
        dk = tl.load(dk_ptr + b * sdk_b + h_idx * sdk_h + t * sdk_t + d_idx, mask=mask_2d, other=0.0).to(tl.float32)
        kw = tl.load(kw_ptr + d_1d).to(tl.float32)[None, :]
        inv_kw = 1.0 / kw
        kr = tl.load(k_rstd_ptr + (b * H + h_idx) * T + t, mask=h_mask_1d, other=1.0).to(tl.float32)
        dot_k = tl.sum(dk * k_norm, axis=1)[:, None]
        dk_in = kr * (dk * kw - (dot_k * inv_d) * (k_norm * inv_kw))
        if HAS_W_SCALE:
            ws_k = tl.load(w_scale_ptr + C + out_offs, mask=mask_2d, other=0.0).to(tl.float32)
            dk_in = dk_in * ws_k
        dk_in = tl.where(mask_2d, dk_in, 0.0)
        amax_k = tl.max(tl.abs(dk_in))

        # Stage 3: V -> dv + amax_v
        dv = tl.load(dv_ptr + b * sdv_b + h_idx * sdv_h + t * sdv_t + d_idx, mask=mask_2d, other=0.0).to(tl.float32)
        if HAS_W_SCALE:
            ws_v = tl.load(w_scale_ptr + 2 * C + out_offs, mask=mask_2d, other=0.0).to(tl.float32)
            dv = dv * ws_v
        dv = tl.where(mask_2d, dv, 0.0)
        amax_v = tl.max(tl.abs(dv))

        amax = tl.maximum(tl.maximum(amax_q, amax_k), amax_v)

        out_base = out_q_ptr + row * stride_out
        if IS_FP8:
            scale = tl.maximum(amax / 448.0, 1e-12)
            inv_s = 1.0 / scale
            tl.store(out_base + out_offs, tl.clamp(dq_in * inv_s, -448.0, 448.0).to(tl.float8e4nv), mask=mask_2d)
            tl.store(out_base + C + out_offs, tl.clamp(dk_in * inv_s, -448.0, 448.0).to(tl.float8e4nv), mask=mask_2d)
            tl.store(out_base + 2 * C + out_offs, tl.clamp(dv * inv_s, -448.0, 448.0).to(tl.float8e4nv), mask=mask_2d)
        else:
            scale = tl.maximum(amax / 127.0, 1e-8)
            inv_s = 1.0 / scale
            tl.store(out_base + out_offs, tl.clamp(libdevice.rint(dq_in * inv_s), -127.0, 127.0).to(tl.int8), mask=mask_2d)
            tl.store(out_base + C + out_offs, tl.clamp(libdevice.rint(dk_in * inv_s), -127.0, 127.0).to(tl.int8), mask=mask_2d)
            tl.store(out_base + 2 * C + out_offs, tl.clamp(libdevice.rint(dv * inv_s), -127.0, 127.0).to(tl.int8), mask=mask_2d)
        tl.store(out_s_ptr + row, scale)

    # -------------------------------------------------------------------------
    # 6. Fused GELU + Quant + 1-Byte FP8 Input Save, GELU_bwd (+ FP8 input + w_scale), MulGate (+ w_scale)
    # -------------------------------------------------------------------------
    @triton.jit
    def _fused_gelu_quant_save_fp8_kernel(
        x_ptr,
        q_ptr,
        s_ptr,
        x_fp8_ptr,
        stride_x,
        stride_q,
        stride_xf,
        C,
        IS_FP8: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_C)
        mask = cols < C
        x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        # Save 1-byte FP8 fc_out directly in the same pass (-50% MLP activation VRAM!)
        x_f8 = tl.clamp(x, -448.0, 448.0).to(tl.float8e4nv)
        tl.store(x_fp8_ptr + row * stride_xf + cols, x_f8, mask=mask)

        y = 0.5 * x * (1.0 + tl.math.erf(x * 0.7071067811865476))
        amax = tl.max(tl.where(mask, tl.abs(y), 0.0), axis=0)
        if IS_FP8:
            scale = tl.maximum(amax / 448.0, 1e-12)
            inv_scale = 1.0 / scale
            q = tl.clamp(y * inv_scale, -448.0, 448.0).to(tl.float8e4nv)
        else:
            scale = tl.maximum(amax / 127.0, 1e-8)
            inv_scale = 1.0 / scale
            q = tl.clamp(libdevice.rint(y * inv_scale), -127.0, 127.0).to(tl.int8)
        tl.store(q_ptr + row * stride_q + cols, q, mask=mask)
        tl.store(s_ptr + row, scale)

    @triton.jit
    def _fused_gelu_bwd_quant_v3_kernel(
        dy_ptr,
        x_ptr,
        w_scale_ptr,
        q_ptr,
        s_ptr,
        stride_dy,
        stride_x,
        stride_q,
        C,
        IS_FP8: tl.constexpr,
        HAS_W_SCALE: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_C)
        mask = cols < C
        # Works seamlessly for both bf16/fp16 and 1-byte float8_e4m3fn x_ptr!
        x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + row * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
        cdf = 0.5 * (1.0 + tl.math.erf(x * 0.7071067811865476))
        pdf = 0.3989422804014327 * tl.exp(-0.5 * x * x)
        dx = dy * (cdf + x * pdf)
        if HAS_W_SCALE:
            ws = tl.load(w_scale_ptr + cols, mask=mask, other=1.0).to(tl.float32)
            dx = dx * ws
        amax = tl.max(tl.where(mask, tl.abs(dx), 0.0), axis=0)
        if IS_FP8:
            scale = tl.maximum(amax / 448.0, 1e-12)
            inv_scale = 1.0 / scale
            q = tl.clamp(dx * inv_scale, -448.0, 448.0).to(tl.float8e4nv)
        else:
            scale = tl.maximum(amax / 127.0, 1e-8)
            inv_scale = 1.0 / scale
            q = tl.clamp(libdevice.rint(dx * inv_scale), -127.0, 127.0).to(tl.int8)
        tl.store(q_ptr + row * stride_q + cols, q, mask=mask)
        tl.store(s_ptr + row, scale)

    @triton.jit
    def _fused_mul_gate_quant_v3_kernel(
        dy_ptr,
        gate_ptr,
        w_scale_ptr,
        out_q_ptr,
        out_s_ptr,
        stride_dy,
        stride_q,
        stride_g_b,
        stride_g_t,
        T,
        C,
        HAS_GATE: tl.constexpr,
        HAS_W_SCALE: tl.constexpr,
        IS_FP8: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_SIZE)
        mask = cols < C
        y = tl.load(dy_ptr + row * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
        if HAS_GATE:
            b_idx = row // T
            t_idx = row % T
            g = tl.load(
                gate_ptr + b_idx * stride_g_b + t_idx * stride_g_t + cols,
                mask=mask,
                other=1.0,
            ).to(tl.float32)
            y = y * g
        if HAS_W_SCALE:
            ws = tl.load(w_scale_ptr + cols, mask=mask, other=1.0).to(tl.float32)
            y = y * ws
        amax = tl.max(tl.where(mask, tl.abs(y), 0.0), axis=0)
        if IS_FP8:
            scale = tl.maximum(amax / 448.0, 1e-12)
            inv_scale = 1.0 / scale
            q = tl.clamp(y * inv_scale, -448.0, 448.0).to(tl.float8e4nv)
        else:
            scale = tl.maximum(amax / 127.0, 1e-8)
            inv_scale = 1.0 / scale
            q = tl.clamp(libdevice.rint(y * inv_scale), -127.0, 127.0).to(tl.int8)
        tl.store(out_q_ptr + row * stride_q + cols, q, mask=mask)
        tl.store(out_s_ptr + row, scale)

    # -------------------------------------------------------------------------
    # 7. Single-Pass SageAttention QKV Prep Kernel (merges v2's 2 prep kernels -> 1!)
    # -------------------------------------------------------------------------
    @triton.jit
    def _sage_prep_qkv_singlepass_kernel(
        qkv_ptr,
        qw_ptr,
        kw_ptr,
        q_i8_ptr,
        q_s_ptr,
        k_i8_ptr,
        k_s_ptr,
        v_f16_ptr,
        sqkv_b,
        sqkv_t,
        sq_b,
        sq_h,
        sq_t,
        H,
        T,
        C,
        eps,
        sm_scale_log2,
        D: tl.constexpr,
        BLK: tl.constexpr,
    ):
        # Single kernel over (cdiv(T, BLK), H, B): reads Q, K, V once and outputs INT8 Q/K + FP16 V!
        pid_blk = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        pid_b = tl.program_id(2).to(tl.int64)

        offs_t = pid_blk * BLK + tl.arange(0, BLK)
        cols = tl.arange(0, D)
        t_mask = offs_t < T

        base = pid_b * sqkv_b + offs_t[:, None] * sqkv_t + pid_h * D + cols[None, :]
        q = tl.load(qkv_ptr + base, mask=t_mask[:, None], other=0.0).to(tl.float32)
        k = tl.load(qkv_ptr + base + C, mask=t_mask[:, None], other=0.0).to(tl.float32)
        v = tl.load(qkv_ptr + base + 2 * C, mask=t_mask[:, None], other=0.0).to(tl.float16)
        qw = tl.load(qw_ptr + cols).to(tl.float32)
        kw = tl.load(kw_ptr + cols).to(tl.float32)

        q_rstd = tl.math.rsqrt(tl.sum(q * q, axis=1) / D + eps)
        k_rstd = tl.math.rsqrt(tl.sum(k * k, axis=1) / D + eps)
        q_norm = tl.where(t_mask[:, None], q * q_rstd[:, None] * qw[None, :] * sm_scale_log2, 0.0)
        k_norm = tl.where(t_mask[:, None], k * k_rstd[:, None] * kw[None, :], 0.0)

        qs = tl.maximum(tl.max(tl.abs(q_norm)) / 127.0, 1e-8)
        ks = tl.maximum(tl.max(tl.abs(k_norm)) / 127.0, 1e-8)
        inv_qs = 1.0 / qs
        inv_ks = 1.0 / ks
        q_i8 = tl.clamp(libdevice.rint(q_norm * inv_qs), -127.0, 127.0).to(tl.int8)
        k_i8 = tl.clamp(libdevice.rint(k_norm * inv_ks), -127.0, 127.0).to(tl.int8)

        out_base = pid_b * sq_b + pid_h * sq_h + offs_t[:, None] * sq_t + cols[None, :]
        tl.store(q_i8_ptr + out_base, q_i8, mask=t_mask[:, None])
        tl.store(k_i8_ptr + out_base, k_i8, mask=t_mask[:, None])
        tl.store(v_f16_ptr + out_base, v, mask=t_mask[:, None])

        n_blks = tl.cdiv(T, BLK)
        s_idx = (pid_b * H + pid_h) * n_blks + pid_blk
        tl.store(q_s_ptr + s_idx, qs)
        tl.store(k_s_ptr + s_idx, ks)

    @triton.autotune(
        configs=[
            triton.Config({}, num_warps=4, num_stages=3),
            triton.Config({}, num_warps=8, num_stages=3),
            triton.Config({}, num_warps=4, num_stages=4),
            triton.Config({}, num_warps=8, num_stages=4),
        ],
        key=["T", "D"],
    )
    @triton.jit
    def _sage_attn_v3_fwd_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        Qs_ptr,
        Ks_ptr,
        Out_ptr,
        sq_b,
        sq_h,
        sq_t,
        so_b,
        so_t,
        so_h,
        T,
        H,
        D: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
    ):
        # BM=128, BN=64; Qs/Ks both indexed at granularity BN=64 (2x finer Q scaling -> higher accuracy!)
        pid_m = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        pid_b = tl.program_id(2).to(tl.int64)

        offs_m = pid_m * BM + tl.arange(0, BM)
        offs_n = tl.arange(0, BN)
        offs_d = tl.arange(0, D)
        m_mask = offs_m < T
        bh = pid_b * H + pid_h
        n_blks = tl.cdiv(T, BN)

        q = tl.load(Q_ptr + pid_b * sq_b + pid_h * sq_h + offs_m[:, None] * sq_t + offs_d[None, :], mask=m_mask[:, None], other=0)
        q_scale = tl.load(Qs_ptr + bh * n_blks + (offs_m // BN), mask=m_mask, other=0.0)[:, None]

        k_scale_base = Ks_ptr + bh * n_blks
        k_ptrs = K_ptr + pid_b * sq_b + pid_h * sq_h + offs_n[None, :] * sq_t + offs_d[:, None]
        v_ptrs = V_ptr + pid_b * sq_b + pid_h * sq_h + offs_n[:, None] * sq_t + offs_d[None, :]

        m_i = tl.full([BM], -float("inf"), dtype=tl.float32)
        l_i = tl.zeros([BM], dtype=tl.float32) + 1e-6
        acc = tl.zeros([BM, D], dtype=tl.float32)

        for kb in range(0, n_blks):
            start_n = kb * BN
            n_mask = (start_n + offs_n) < T
            k = tl.load(k_ptrs, mask=n_mask[None, :], other=0)
            k_scale = tl.load(k_scale_base + kb)
            qk = tl.dot(q, k, out_dtype=tl.int32).to(tl.float32) * (q_scale * k_scale)
            qk = tl.where(n_mask[None, :], qk, -1.0e6)

            m_ij = tl.maximum(m_i, tl.max(qk, 1))
            p = tl.math.exp2(qk - m_ij[:, None])
            l_ij = tl.sum(p, 1)
            alpha = tl.math.exp2(m_i - m_ij)
            l_i = l_i * alpha + l_ij
            acc = acc * alpha[:, None]

            v = tl.load(v_ptrs, mask=n_mask[:, None], other=0.0)
            acc += tl.dot(p.to(tl.float16), v, out_dtype=tl.float16).to(tl.float32)
            m_i = m_ij
            k_ptrs += BN * sq_t
            v_ptrs += BN * sq_t

        acc = acc * (1.0 / l_i[:, None])
        o_ptrs = Out_ptr + pid_b * so_b + offs_m[:, None] * so_t + pid_h * so_h + offs_d[None, :]
        tl.store(o_ptrs, acc.to(Out_ptr.type.element_ty), mask=m_mask[:, None])

    # -------------------------------------------------------------------------
    # 8. Fused Relative-MSE Loss + Gradient Kernel for refine_latents
    # -------------------------------------------------------------------------
    @triton.jit
    def _fused_rel_mse_loss_grad_kernel(
        dec_ptr,
        tok_ptr,
        mask_ptr,
        denom_ptr,
        grad_ptr,
        err_out_ptr,
        B,
        T,
        D,
        sdec_b,
        sdec_t,
        stok_b,
        stok_t,
        smask_b,
        smask_t,
        sgrad_b,
        sgrad_t,
        BLOCK_D: tl.constexpr,
        RECORD_ERR: tl.constexpr,
    ):
        # One program per (b, t) row: computes grad = (2 / denom[b]) * (dec - tok) * mask
        # and optionally atomic_adds row squared error / denom[b] into err_out[b]!
        row = tl.program_id(0).to(tl.int64)
        b = row // T
        t = row % T
        cols = tl.arange(0, BLOCK_D)
        c_mask = cols < D

        dec = tl.load(dec_ptr + b * sdec_b + t * sdec_t + cols, mask=c_mask, other=0.0).to(tl.float32)
        tok = tl.load(tok_ptr + b * stok_b + t * stok_t + cols, mask=c_mask, other=0.0).to(tl.float32)
        m = tl.load(mask_ptr + b * smask_b + t * smask_t + cols, mask=c_mask, other=0.0).to(tl.float32)
        denom = tl.load(denom_ptr + b).to(tl.float32)

        diff = (dec - tok) * m
        inv_d = 1.0 / denom
        grad = (2.0 * inv_d) * diff
        tl.store(grad_ptr + b * sgrad_b + t * sgrad_t + cols, grad.to(grad_ptr.type.element_ty), mask=c_mask)

        if RECORD_ERR:
            row_sq = tl.sum(tl.where(c_mask, diff * diff, 0.0), axis=0) * inv_d
            tl.atomic_add(err_out_ptr + b, row_sq)


# =============================================================================
# Public Dispatched Ops (with exact CPU / reference fallbacks)
# =============================================================================


def fused_int32_dequant_res_gate_epilogue(
    acc_int32: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    out_dtype: torch.dtype = torch.bfloat16,
    *,
    res: Optional[torch.Tensor] = None,
    gate: Optional[torch.Tensor] = None,
    seq_len: int = 0,
    force_reference: bool = False,
) -> torch.Tensor:
    """Single-pass INT32 -> scale -> bias -> gate -> residual -> bf16/fp16 epilogue."""
    M, N = acc_int32.shape
    seq_len = int(seq_len or 0)
    if not _should_use_triton(acc_int32, force_reference):
        y = acc_int32.float() * (scale_a.float().reshape(M, 1) * scale_b.float().reshape(1, N))
        if bias is not None:
            y = y + bias.float().reshape(1, N)
        if gate is not None:
            B = M // max(seq_len, 1)
            y = y * gate.float().expand(B, seq_len, N).reshape(M, N)
        if res is not None:
            y = res.float().reshape(M, N) + y
        return y.to(out_dtype)

    acc_c = acc_int32 if acc_int32.is_contiguous() else acc_int32.contiguous()
    sa_c = scale_a.reshape(M).contiguous()
    sb_c = scale_b.reshape(N).contiguous()
    out = torch.empty((M, N), device=acc_c.device, dtype=out_dtype)
    bias_ptr = bias.contiguous() if bias is not None else out
    if res is not None:
        res_2d = res.reshape(M, N)
        if res_2d.stride(-1) != 1:
            res_2d = res_2d.contiguous()
        sr_m, sr_n = res_2d.stride(0), res_2d.stride(1)
    else:
        res_2d = out
        sr_m, sr_n = 0, 0
    if gate is not None:
        B = M // max(seq_len, 1)
        gate_c, sg_b, sg_t = _broadcast_adaln_strides(gate, B, seq_len, N)
    else:
        gate_c, sg_b, sg_t = out, 0, 0

    BM, BN = 32, 128
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    _fused_int32_dequant_res_gate_kernel[grid](
        acc_c,
        sa_c,
        sb_c,
        bias_ptr,
        res_2d,
        gate_c,
        out,
        M,
        N,
        max(seq_len, 1),
        acc_c.stride(0),
        acc_c.stride(1),
        sr_m,
        sr_n,
        sg_b,
        sg_t,
        out.stride(0),
        out.stride(1),
        HAS_BIAS=bias is not None,
        HAS_RES=res is not None,
        HAS_GATE=gate is not None,
        BM=BM,
        BN=BN,
        num_warps=4,
    )
    return out


def fused_gate_res_epilogue(
    x: torch.Tensor,
    *,
    res: Optional[torch.Tensor] = None,
    gate: Optional[torch.Tensor] = None,
    seq_len: int = 0,
    out_dtype: Optional[torch.dtype] = None,
    force_reference: bool = False,
) -> torch.Tensor:
    """Single-pass ``res + gate * x`` epilogue (for cuBLASLt ``_scaled_mm`` small-M path)."""
    M, N = x.shape
    dt = out_dtype if out_dtype is not None else x.dtype
    if res is None and gate is None:
        return x.to(dt)
    if not _should_use_triton(x, force_reference):
        y = x.float()
        if gate is not None:
            B = M // max(seq_len, 1)
            y = y * gate.float().expand(B, seq_len, N).reshape(M, N)
        if res is not None:
            y = res.float().reshape(M, N) + y
        return y.to(dt)

    x_c = x if x.is_contiguous() else x.contiguous()
    out = torch.empty((M, N), device=x_c.device, dtype=dt)
    if res is not None:
        res_2d = res.reshape(M, N)
        if res_2d.stride(-1) != 1:
            res_2d = res_2d.contiguous()
        sr_m, sr_n = res_2d.stride(0), res_2d.stride(1)
    else:
        res_2d, sr_m, sr_n = out, 0, 0
    if gate is not None:
        B = M // max(seq_len, 1)
        gate_c, sg_b, sg_t = _broadcast_adaln_strides(gate, B, seq_len, N)
    else:
        gate_c, sg_b, sg_t = out, 0, 0
    BM, BN = 32, 128
    _f32_bias_gate_res_cast_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
        x_c, out, res_2d, gate_c, out, M, N, max(seq_len, 1),
        x_c.stride(0), x_c.stride(1), sr_m, sr_n, sg_b, sg_t,
        out.stride(0), out.stride(1),
        HAS_BIAS=False, HAS_RES=res is not None, HAS_GATE=gate is not None,
        BM=BM, BN=BN, num_warps=4,
    )
    return out


def fused_fp8_splitk_matmul(
    a_fp8: torch.Tensor,
    b_fp8: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    out_dtype: torch.dtype = torch.bfloat16,
    *,
    res: Optional[torch.Tensor] = None,
    gate: Optional[torch.Tensor] = None,
    seq_len: int = 0,
    force_reference: bool = False,
) -> torch.Tensor:
    """SM89 pure-Triton Split-K FP8->FP16-accum GEMM for small M (<=256), 100% CUDAGraph safe."""
    M, K = a_fp8.shape
    N = b_fp8.shape[0]
    if not _should_use_triton(a_fp8, force_reference) or K < 256 or N < 64:
        y = torch.matmul(a_fp8.float(), b_fp8.t().float()) * (
            scale_a.float().reshape(M, 1) * scale_b.float().reshape(1, N)
        )
        if bias is not None:
            y = y + bias.float().reshape(1, N)
        if gate is not None:
            B = M // max(seq_len, 1)
            y = y * gate.float().expand(B, seq_len, N).reshape(M, N)
        if res is not None:
            y = res.float().reshape(M, N) + y
        return y.to(out_dtype)

    a_c = a_fp8 if a_fp8.is_contiguous() else a_fp8.contiguous()
    b_c = b_fp8 if b_fp8.is_contiguous() else b_fp8.contiguous()
    sa_c = scale_a.reshape(M).contiguous()
    sb_c = scale_b.reshape(N).contiguous() if scale_b.numel() == N else scale_b.reshape(1).expand(N).contiguous()
    m_bkt = _m_bucket(M)

    acc_f32 = torch.zeros((M, N), device=a_c.device, dtype=torch.float32)
    grid_sk = lambda meta: (triton.cdiv(M, meta["BM"]) * triton.cdiv(N, meta["BN"]), meta["SPLIT_K"])
    _fp8_f16acc_splitk_kernel[grid_sk](
        a_c, b_c, sa_c, sb_c, acc_f32, M, N, K, m_bkt,
        a_c.stride(0), a_c.stride(1), b_c.stride(0), b_c.stride(1),
        acc_f32.stride(0), acc_f32.stride(1),
    )
    if bias is None and res is None and gate is None:
        return acc_f32.to(out_dtype)

    out = torch.empty((M, N), device=a_c.device, dtype=out_dtype)
    bias_ptr = bias.contiguous() if bias is not None else out
    if res is not None:
        res_2d = res.reshape(M, N)
        if res_2d.stride(-1) != 1:
            res_2d = res_2d.contiguous()
        sr_m, sr_n = res_2d.stride(0), res_2d.stride(1)
    else:
        res_2d, sr_m, sr_n = out, 0, 0
    if gate is not None:
        B = M // max(seq_len, 1)
        gate_c, sg_b, sg_t = _broadcast_adaln_strides(gate, B, seq_len, N)
    else:
        gate_c, sg_b, sg_t = out, 0, 0
    BM, BN = 32, 128
    _f32_bias_gate_res_cast_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
        acc_f32, bias_ptr, res_2d, gate_c, out, M, N, max(seq_len, 1),
        acc_f32.stride(0), acc_f32.stride(1), sr_m, sr_n, sg_b, sg_t,
        out.stride(0), out.stride(1),
        HAS_BIAS=bias is not None, HAS_RES=res is not None, HAS_GATE=gate is not None,
        BM=BM, BN=BN, num_warps=4,
    )
    return out


def fused_int8_adjoint_matmul(
    dy_tilde_i8: torch.Tensor,
    w_fwd_i8: torch.Tensor,
    scale_a: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
    *,
    out_bhtd: Optional[tuple[int, int, int, int]] = None,
    force_reference: bool = False,
) -> torch.Tensor:
    """Zero-``W^T`` INT8 backward GEMM: ``(dy_tilde_i8 @ w_fwd_i8) * scale_a`` where ``w_fwd_i8`` is ``[K, N]``."""
    M, K = dy_tilde_i8.shape
    K_w, N = w_fwd_i8.shape
    assert K == K_w
    if not _should_use_triton(dy_tilde_i8, force_reference) or K < 32 or N < 32:
        y = torch.matmul(dy_tilde_i8.float(), w_fwd_i8.float()) * scale_a.float().reshape(M, 1)
        y = y.to(out_dtype)
        if out_bhtd is not None:
            B, H, T, D = out_bhtd
            return y.view(B, T, H, D).transpose(1, 2).contiguous()
        return y

    a_c = dy_tilde_i8 if dy_tilde_i8.is_contiguous() else dy_tilde_i8.contiguous()
    w_c = w_fwd_i8 if w_fwd_i8.is_contiguous() else w_fwd_i8.contiguous()
    sa_c = scale_a.reshape(M).contiguous()
    m_bkt = _m_bucket(M)

    if out_bhtd is not None:
        B, H, T, D = out_bhtd
        out = torch.empty((B, H, T, D), device=a_c.device, dtype=out_dtype)
        grid = lambda meta: (triton.cdiv(M, meta["BM"]) * triton.cdiv(N, meta["BN"]),)
        _fused_gemm_bhtd_kernel[grid](
            a_c, w_c, sa_c, sa_c, out, M, N, K, m_bkt, T, H,
            a_c.stride(0), a_c.stride(1), w_c.stride(1), w_c.stride(0),
            out.stride(0), out.stride(1), out.stride(2),
            D=D, IS_FP8=False, ADJOINT=True, USE_F16_ACC=False, EVEN_K=(K % 128 == 0),
        )
        return out

    out = torch.empty((M, N), device=a_c.device, dtype=out_dtype)
    grid = lambda meta: (triton.cdiv(M, meta["BM"]) * triton.cdiv(N, meta["BN"]),)
    _adjoint_int8_nn_kernel[grid](
        a_c, w_c, sa_c, out, M, N, K, m_bkt,
        a_c.stride(0), a_c.stride(1), w_c.stride(0), w_c.stride(1),
        out.stride(0), out.stride(1), EVEN_K=(K % 128 == 0),
    )
    return out


def fused_fp8_adjoint_matmul(
    dy_tilde_fp8: torch.Tensor,
    w_fwd_fp8: torch.Tensor,
    scale_a: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
    *,
    use_f16_accum: bool = True,
    out_bhtd: Optional[tuple[int, int, int, int]] = None,
    force_reference: bool = False,
) -> torch.Tensor:
    """Zero-``W^T`` FP8 backward GEMM: ``(dy_tilde_fp8 @ w_fwd_fp8) * scale_a``."""
    M, K = dy_tilde_fp8.shape
    K_w, N = w_fwd_fp8.shape
    assert K == K_w
    if not _should_use_triton(dy_tilde_fp8, force_reference) or K < 32 or N < 32:
        y = torch.matmul(dy_tilde_fp8.float(), w_fwd_fp8.float()) * scale_a.float().reshape(M, 1)
        y = y.to(out_dtype)
        if out_bhtd is not None:
            B, H, T, D = out_bhtd
            return y.view(B, T, H, D).transpose(1, 2).contiguous()
        return y

    a_c = dy_tilde_fp8 if dy_tilde_fp8.is_contiguous() else dy_tilde_fp8.contiguous()
    w_c = w_fwd_fp8 if w_fwd_fp8.is_contiguous() else w_fwd_fp8.contiguous()
    sa_c = scale_a.reshape(M).contiguous()
    m_bkt = _m_bucket(M)

    if out_bhtd is not None:
        B, H, T, D = out_bhtd
        out = torch.empty((B, H, T, D), device=a_c.device, dtype=out_dtype)
        grid = lambda meta: (triton.cdiv(M, meta["BM"]) * triton.cdiv(N, meta["BN"]),)
        _fused_gemm_bhtd_kernel[grid](
            a_c, w_c, sa_c, sa_c, out, M, N, K, m_bkt, T, H,
            a_c.stride(0), a_c.stride(1), w_c.stride(1), w_c.stride(0),
            out.stride(0), out.stride(1), out.stride(2),
            D=D, IS_FP8=True, ADJOINT=True, USE_F16_ACC=use_f16_accum,
            EVEN_K=(K % (64 if use_f16_accum else 128) == 0),
        )
        return out

    out = torch.empty((M, N), device=a_c.device, dtype=out_dtype)
    grid = lambda meta: (triton.cdiv(M, meta["BM"]) * triton.cdiv(N, meta["BN"]),)
    _adjoint_fp8_nn_kernel[grid](
        a_c, w_c, sa_c, out, M, N, K, m_bkt,
        a_c.stride(0), a_c.stride(1), w_c.stride(0), w_c.stride(1),
        out.stride(0), out.stride(1), USE_F16_ACC=use_f16_accum, EVEN_K=(K % 64 == 0),
    )
    return out


def fused_matmul_bhtd(
    a_q: torch.Tensor,
    b_q: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    bhtd: tuple[int, int, int, int],
    *,
    is_fp8: bool = False,
    use_f16_accum: bool = True,
    out_dtype: torch.dtype = torch.bfloat16,
    force_reference: bool = False,
) -> torch.Tensor:
    """Compute ``a_q @ b_q.T`` and store directly in contiguous ``[B, H, T, D]`` layout."""
    B, H, T, D = bhtd
    M, K = a_q.shape
    N = b_q.shape[0]
    if not _should_use_triton(a_q, force_reference) or K < 32 or N < 32:
        y = torch.matmul(a_q.float(), b_q.t().float()) * (scale_a.float().reshape(M, 1) * scale_b.float().reshape(1, N))
        return y.to(out_dtype).view(B, T, H, D).transpose(1, 2).contiguous()

    a_c = a_q if a_q.is_contiguous() else a_q.contiguous()
    b_c = b_q if b_q.is_contiguous() else b_q.contiguous()
    sa_c = scale_a.reshape(M).contiguous()
    sb_c = scale_b.reshape(N).contiguous()
    out = torch.empty((B, H, T, D), device=a_c.device, dtype=out_dtype)
    m_bkt = _m_bucket(M)
    grid = lambda meta: (triton.cdiv(M, meta["BM"]) * triton.cdiv(N, meta["BN"]),)
    use_f16 = is_fp8 and use_f16_accum
    _fused_gemm_bhtd_kernel[grid](
        a_c, b_c, sa_c, sb_c, out, M, N, K, m_bkt, T, H,
        a_c.stride(0), a_c.stride(1), b_c.stride(0), b_c.stride(1),
        out.stride(0), out.stride(1), out.stride(2),
        D=D, IS_FP8=is_fp8, ADJOINT=False, USE_F16_ACC=use_f16,
        EVEN_K=(K % (64 if use_f16 else 128) == 0),
    )
    return out


def pack_int4_signed_for_w4a8(
    w_fp32: torch.Tensor,
    *,
    group_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack ``[N, K]`` weights into signed 2's-complement INT4 (``[-8, 7]``) coalesced int8 layout.

    Uses ``scale = max(-min_g / 8, max_g / 7)`` so AutoRound / compressed-tensors ``[-8, 7]``
    checkpoints pack with minimal re-quantization error. Low nibble stores ``q[g*128 + j]`` and
    high nibble stores ``q[g*128 + 64 + j]`` as 4-bit 2's complement (unpackable via ``(b<<4)>>4``).
    Supports ``group_size in (64, 128)``.
    """
    if group_size not in (64, 128):
        raise ValueError(f"group_size must be 64 or 128, got {group_size}")
    N, K = w_fp32.shape
    if K % 128 != 0:
        raise ValueError(f"pack_int4_signed_for_w4a8 requires K % 128 == 0, got K={K}")
    num_g = K // group_size
    wg = w_fp32.float().view(N, num_g, group_size)
    w_min = wg.amin(dim=-1)
    w_max = wg.amax(dim=-1)
    scales = torch.maximum(-w_min / 8.0, w_max / 7.0).clamp(min=1e-8).contiguous()
    q = torch.round(wg / scales.unsqueeze(-1)).clamp(-8, 7).to(torch.int8)
    # Re-view into 128-element chunks for byte pairing (low=first 64, high=second 64)
    q128 = q.view(N, K // 128, 128)
    lo = q128[:, :, :64].to(torch.uint8) & 0x0F
    hi = (q128[:, :, 64:].to(torch.uint8) & 0x0F) << 4
    packed = (lo | hi).view(torch.int8).reshape(N, K // 2).contiguous()
    return packed, scales


def unpack_int4_signed_for_w4a8(
    b_packed: torch.Tensor,
    scales: torch.Tensor,
    *,
    group_size: int = 128,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize signed 2's-complement INT4 ``[N, K//2]`` int8 back to ``[N, K]`` ``out_dtype``."""
    N, half_k = b_packed.shape
    K = half_k * 2
    bp = b_packed.view(torch.int8).view(N, K // 128, 64)
    lo = ((bp << 4) >> 4).to(torch.int8)
    hi = (bp >> 4).to(torch.int8)
    q = torch.cat([lo, hi], dim=-1).float().view(N, K // group_size, group_size)
    return (q * scales.float().unsqueeze(-1)).reshape(N, K).to(out_dtype)


def fused_w4a8_signed_matmul(
    a_int8: torch.Tensor,
    b_packed_i8: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    out_dtype: torch.dtype = torch.bfloat16,
    *,
    group_size: int = 128,
    res: Optional[torch.Tensor] = None,
    gate: Optional[torch.Tensor] = None,
    seq_len: int = 0,
    force_reference: bool = False,
) -> torch.Tensor:
    """v3 Signed 2's-complement INT4 (g128 or g64) x INT8 W4A8 GEMM with Split-K on small M."""
    M, K = a_int8.shape
    N = b_packed_i8.shape[0]
    if not _should_use_triton(a_int8, force_reference) or K % 128 != 0 or N < 32:
        w = unpack_int4_signed_for_w4a8(b_packed_i8, scale_b, group_size=group_size, out_dtype=torch.float32)
        y = torch.matmul(a_int8.float() * scale_a.float().reshape(M, 1), w.t())
        if bias is not None:
            y = y + bias.float().reshape(1, N)
        if gate is not None:
            B = M // max(seq_len, 1)
            y = y * gate.float().expand(B, seq_len, N).reshape(M, N)
        if res is not None:
            y = res.float().reshape(M, N) + y
        return y.to(out_dtype)

    a_c = a_int8 if a_int8.is_contiguous() else a_int8.contiguous()
    b_c = b_packed_i8.view(torch.int8)
    if not b_c.is_contiguous():
        b_c = b_c.contiguous()
    sa_c = scale_a.reshape(M).contiguous()
    sb_c = scale_b.contiguous()
    m_bkt = _m_bucket(M)

    # Small-M + large-K Split-K fast path (e.g. latent_opt mlp.c_proj M=126, K=12288, N=3072!)
    if M <= 256 and K >= 6144 and N <= 4096:
        acc_f32 = torch.zeros((M, N), device=a_c.device, dtype=torch.float32)
        grid_sk = lambda meta: (triton.cdiv(M, meta["BM"]) * triton.cdiv(N, meta["BN"]), meta["SPLIT_K"])
        _w4a8_signed_splitk_kernel[grid_sk](
            a_c, b_c, sa_c, sb_c, acc_f32, M, N, K, m_bkt,
            a_c.stride(0), a_c.stride(1), b_c.stride(0), b_c.stride(1),
            sb_c.stride(0), sb_c.stride(1), acc_f32.stride(0), acc_f32.stride(1),
            GROUP_SIZE=group_size,
        )
        if bias is None and res is None and gate is None:
            return acc_f32.to(out_dtype)
        out = torch.empty((M, N), device=a_c.device, dtype=out_dtype)
        bias_ptr = bias.contiguous() if bias is not None else out
        if res is not None:
            res_2d = res.reshape(M, N)
            if res_2d.stride(-1) != 1:
                res_2d = res_2d.contiguous()
            sr_m, sr_n = res_2d.stride(0), res_2d.stride(1)
        else:
            res_2d, sr_m, sr_n = out, 0, 0
        if gate is not None:
            B = M // max(seq_len, 1)
            gate_c, sg_b, sg_t = _broadcast_adaln_strides(gate, B, seq_len, N)
        else:
            gate_c, sg_b, sg_t = out, 0, 0
        BM, BN = 32, 128
        _f32_bias_gate_res_cast_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
            acc_f32, bias_ptr, res_2d, gate_c, out, M, N, max(seq_len, 1),
            acc_f32.stride(0), acc_f32.stride(1), sr_m, sr_n, sg_b, sg_t,
            out.stride(0), out.stride(1),
            HAS_BIAS=bias is not None, HAS_RES=res is not None, HAS_GATE=gate is not None,
            BM=BM, BN=BN, num_warps=4,
        )
        return out

    out = torch.empty((M, N), device=a_c.device, dtype=out_dtype)
    bias_ptr = bias.contiguous() if bias is not None else out
    if res is not None:
        res_2d = res.reshape(M, N)
        if res_2d.stride(-1) != 1:
            res_2d = res_2d.contiguous()
        sr_m, sr_n = res_2d.stride(0), res_2d.stride(1)
    else:
        res_2d, sr_m, sr_n = out, 0, 0
    if gate is not None:
        B = M // max(seq_len, 1)
        gate_c, sg_b, sg_t = _broadcast_adaln_strides(gate, B, seq_len, N)
    else:
        gate_c, sg_b, sg_t = out, 0, 0

    grid = lambda meta: (triton.cdiv(M, meta["BM"]) * triton.cdiv(N, meta["BN"]),)
    _w4a8_signed_gemm_kernel[grid](
        a_c, b_c, sa_c, sb_c, bias_ptr, res_2d, gate_c, out,
        M, N, K, m_bkt, max(seq_len, 1),
        a_c.stride(0), a_c.stride(1), b_c.stride(0), b_c.stride(1),
        sb_c.stride(0), sb_c.stride(1), sr_m, sr_n, sg_b, sg_t,
        out.stride(0), out.stride(1),
        HAS_BIAS=bias is not None, HAS_RES=res is not None, HAS_GATE=gate is not None,
        GROUP_SIZE=group_size,
    )
    return out


def fused_qk_rmsnorm_bwd_dqkv_quant_from_qk(
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    q_rstd: torch.Tensor,
    k_rstd: torch.Tensor,
    *,
    quant: str = "int8",
    w_scale: Optional[torch.Tensor] = None,
    force_reference: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact ``qkv``-free QK-RMSNorm backward + dQ/dK/dV concat + rowwise INT8/FP8 quantization.

    Uses ``q_hat = q / q_weight`` and ``k_hat = k / k_weight``, eliminating saving ``qkv [B, T, 3C]``.
    Optionally multiplies ``[dq_in, dk_in, dv]`` by ``w_scale [3C]`` for zero-``W^T`` adjoint backward.
    """
    is_fp8 = quant == "fp8"
    q_dtype = torch.float8_e4m3fn if is_fp8 else torch.int8
    B, H, T, D = dq.shape
    C = H * D

    if not _should_use_triton(dq, force_reference) or C > 4096 or (D & (D - 1)) != 0:
        qf, kf = q.float(), k.float()
        dqf, dkf, dvf = dq.float(), dk.float(), dv.float()
        qw, kw = q_weight.float(), k_weight.float()
        qr, kr = q_rstd.float().unsqueeze(-1), k_rstd.float().unsqueeze(-1)
        dot_q = (dqf * qf).sum(dim=-1, keepdim=True)
        dot_k = (dkf * kf).sum(dim=-1, keepdim=True)
        dq_in = qr * (dqf * qw - (dot_q / D) * (qf / qw))
        dk_in = kr * (dkf * kw - (dot_k / D) * (kf / kw))
        dqkv = torch.cat(
            [
                dq_in.transpose(1, 2).contiguous().view(B, T, C),
                dk_in.transpose(1, 2).contiguous().view(B, T, C),
                dvf.transpose(1, 2).contiguous().view(B, T, C),
            ],
            dim=-1,
        )
        if w_scale is not None:
            dqkv = dqkv * w_scale.float().view(1, 1, 3 * C)
        amax = dqkv.abs().amax(dim=-1)
        if is_fp8:
            s = torch.clamp(amax / FP8_E4M3_MAX, min=FP8_MIN_SCALE)
            q_out = (dqkv / s.unsqueeze(-1)).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(q_dtype)
        else:
            s = torch.clamp(amax / INT8_QMAX, min=INT8_MIN_SCALE)
            q_out = torch.round(dqkv / s.unsqueeze(-1)).clamp(-INT8_QMAX, INT8_QMAX).to(q_dtype)
        return q_out, s

    dq_c = dq if dq.stride(-1) == 1 else dq.contiguous()
    dk_c = dk if dk.stride(-1) == 1 else dk.contiguous()
    dv_c = dv if dv.stride(-1) == 1 else dv.contiguous()
    q_c = q if q.stride(-1) == 1 else q.contiguous()
    k_c = k if k.stride(-1) == 1 else k.contiguous()
    ws_c = w_scale.contiguous() if w_scale is not None else dq_c

    out_q = torch.empty((B * T, 3 * C), device=dq.device, dtype=q_dtype)
    out_s = torch.empty((B * T,), device=dq.device, dtype=torch.float32)

    block_c = triton.next_power_of_2(C)
    num_warps = 4 if block_c <= 1024 else 8
    _fused_qk_rmsnorm_bwd_from_qk_kernel[(B * T,)](
        dq_c, dk_c, dv_c, q_c, k_c,
        q_weight.contiguous(), k_weight.contiguous(),
        q_rstd.contiguous(), k_rstd.contiguous(),
        ws_c, out_q, out_s,
        dq_c.stride(0), dq_c.stride(1), dq_c.stride(2),
        dk_c.stride(0), dk_c.stride(1), dk_c.stride(2),
        dv_c.stride(0), dv_c.stride(1), dv_c.stride(2),
        q_c.stride(0), q_c.stride(1), q_c.stride(2),
        k_c.stride(0), k_c.stride(1), k_c.stride(2),
        out_q.stride(0), H, T,
        D=D, IS_FP8=is_fp8, HAS_W_SCALE=w_scale is not None, BLOCK_C=block_c,
        num_warps=num_warps,
    )
    return out_q.view(B, T, 3 * C), out_s.view(B, T)


def fused_gelu_quant_save_fp8(
    x: torch.Tensor,
    *,
    quant: str = "int8",
    force_reference: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-pass ``GELU(x)`` + rowwise INT8/FP8 quant AND 1-byte FP8 copy of ``x`` for backward."""
    is_fp8 = quant == "fp8"
    q_dtype = torch.float8_e4m3fn if is_fp8 else torch.int8
    orig_shape = x.shape
    C = orig_shape[-1]

    if not _should_use_triton(x, force_reference) or C > 16384:
        x32 = x.float()
        x_fp8 = x32.clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
        y = 0.5 * x32 * (1.0 + torch.erf(x32 * _INV_SQRT2))
        amax = y.abs().amax(dim=-1)
        if is_fp8:
            s = torch.clamp(amax / FP8_E4M3_MAX, min=FP8_MIN_SCALE)
            q = (y / s.unsqueeze(-1)).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(q_dtype)
        else:
            s = torch.clamp(amax / INT8_QMAX, min=INT8_MIN_SCALE)
            q = torch.round(y / s.unsqueeze(-1)).clamp(-INT8_QMAX, INT8_QMAX).to(q_dtype)
        return q, s, x_fp8

    x_2d = x.reshape(-1, C)
    if x_2d.stride(-1) != 1:
        x_2d = x_2d.contiguous()
    M = x_2d.shape[0]
    q_out = torch.empty((M, C), device=x.device, dtype=q_dtype)
    s_out = torch.empty((M,), device=x.device, dtype=torch.float32)
    x_fp8_out = torch.empty((M, C), device=x.device, dtype=torch.float8_e4m3fn)

    block_c = triton.next_power_of_2(C)
    num_warps = 4 if block_c <= 1024 else 8
    _fused_gelu_quant_save_fp8_kernel[(M,)](
        x_2d, q_out, s_out, x_fp8_out,
        x_2d.stride(0), q_out.stride(0), x_fp8_out.stride(0),
        C, IS_FP8=is_fp8, BLOCK_C=block_c, num_warps=num_warps,
    )
    return q_out.view(orig_shape), s_out.view(orig_shape[:-1]), x_fp8_out.view(orig_shape)


def fused_gelu_bwd_quant_v3(
    dy: torch.Tensor,
    x: torch.Tensor,
    *,
    quant: str = "int8",
    w_scale: Optional[torch.Tensor] = None,
    force_reference: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass ``dy * GELU'(x)`` (supports BF16/FP16 or 1-byte FP8 ``x``) + optional ``w_scale`` + quant."""
    is_fp8 = quant == "fp8"
    q_dtype = torch.float8_e4m3fn if is_fp8 else torch.int8
    orig_shape = x.shape
    C = orig_shape[-1]

    if not _should_use_triton(x, force_reference) or C > 16384:
        x32 = x.float()
        cdf = 0.5 * (1.0 + torch.erf(x32 * _INV_SQRT2))
        pdf = _INV_SQRT_2PI * torch.exp(-0.5 * x32 * x32)
        dx = dy.float() * (cdf + x32 * pdf)
        if w_scale is not None:
            dx = dx * w_scale.float()
        amax = dx.abs().amax(dim=-1)
        if is_fp8:
            s = torch.clamp(amax / FP8_E4M3_MAX, min=FP8_MIN_SCALE)
            q = (dx / s.unsqueeze(-1)).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(q_dtype)
        else:
            s = torch.clamp(amax / INT8_QMAX, min=INT8_MIN_SCALE)
            q = torch.round(dx / s.unsqueeze(-1)).clamp(-INT8_QMAX, INT8_QMAX).to(q_dtype)
        return q, s

    x_2d = x.reshape(-1, C)
    dy_2d = dy.reshape(-1, C)
    if x_2d.stride(-1) != 1:
        x_2d = x_2d.contiguous()
    if dy_2d.stride(-1) != 1:
        dy_2d = dy_2d.contiguous()
    M = x_2d.shape[0]
    q_out = torch.empty((M, C), device=x.device, dtype=q_dtype)
    s_out = torch.empty((M,), device=x.device, dtype=torch.float32)
    ws_c = w_scale.contiguous() if w_scale is not None else dy_2d

    block_c = triton.next_power_of_2(C)
    num_warps = 4 if block_c <= 1024 else 8
    _fused_gelu_bwd_quant_v3_kernel[(M,)](
        dy_2d, x_2d, ws_c, q_out, s_out,
        dy_2d.stride(0), x_2d.stride(0), q_out.stride(0),
        C, IS_FP8=is_fp8, HAS_W_SCALE=w_scale is not None, BLOCK_C=block_c,
        num_warps=num_warps,
    )
    return q_out.view(orig_shape), s_out.view(orig_shape[:-1])


def fused_mul_gate_quant_v3(
    dy: torch.Tensor,
    gate: Optional[torch.Tensor] = None,
    *,
    quant: str = "int8",
    w_scale: Optional[torch.Tensor] = None,
    force_reference: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass ``dy * gate * w_scale`` + dynamic rowwise INT8/FP8 quantization."""
    is_fp8 = quant == "fp8"
    q_dtype = torch.float8_e4m3fn if is_fp8 else torch.int8
    orig_shape = dy.shape
    C = orig_shape[-1]

    if not _should_use_triton(dy, force_reference) or C > 8192:
        y = dy.float() * gate.float() if gate is not None else dy.float()
        if w_scale is not None:
            y = y * w_scale.float()
        amax = y.abs().amax(dim=-1)
        if is_fp8:
            s = torch.clamp(amax / FP8_E4M3_MAX, min=FP8_MIN_SCALE)
            q = (y / s.unsqueeze(-1)).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(q_dtype)
        else:
            s = torch.clamp(amax / INT8_QMAX, min=INT8_MIN_SCALE)
            q = torch.round(y / s.unsqueeze(-1)).clamp(-INT8_QMAX, INT8_QMAX).to(q_dtype)
        return q, s

    if dy.ndim == 3:
        B, T, _ = orig_shape
    else:
        B, T = 1, dy.numel() // C
    dy_2d = dy.reshape(-1, C)
    if dy_2d.stride(-1) != 1:
        dy_2d = dy_2d.contiguous()
    M = dy_2d.shape[0]
    q_out = torch.empty((M, C), device=dy.device, dtype=q_dtype)
    s_out = torch.empty((M,), device=dy.device, dtype=torch.float32)

    if gate is not None:
        g_c, sg_b, sg_t = _broadcast_adaln_strides(gate, B, T, C)
    else:
        g_c, sg_b, sg_t = dy_2d, 0, 0
    ws_c = w_scale.contiguous() if w_scale is not None else dy_2d

    block_size = triton.next_power_of_2(C)
    num_warps = 4 if block_size <= 1024 else (8 if block_size <= 4096 else 16)
    _fused_mul_gate_quant_v3_kernel[(M,)](
        dy_2d, g_c, ws_c, q_out, s_out,
        dy_2d.stride(0), q_out.stride(0), sg_b, sg_t, T, C,
        HAS_GATE=gate is not None, HAS_W_SCALE=w_scale is not None, IS_FP8=is_fp8,
        BLOCK_SIZE=block_size, num_warps=num_warps,
    )
    return q_out.view(orig_shape), s_out.view(orig_shape[:-1])


def fused_sage_attention_v3(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    n_head: int,
    eps: float = 1e-6,
    *,
    force_reference: bool = False,
) -> torch.Tensor:
    """v3 Inference-only SageAttention with single-pass QKV prep and finer 64-token Q block scaling."""
    B, T, three_c = qkv.shape
    C = three_c // 3
    D = C // n_head

    if not _should_use_triton(qkv, force_reference) or D not in (64, 128) or T < 128:
        from .fast_ops import fused_qkv_qk_rmsnorm

        q, k, v = fused_qkv_qk_rmsnorm(qkv, q_weight, k_weight, n_head, eps=eps, force_reference=force_reference)
        y = F.scaled_dot_product_attention(q, k, v)
        return y.transpose(1, 2).contiguous().view(B, T, C)

    BLK = 64
    BM = 128
    n_blks = triton.cdiv(T, BLK)
    qkv_c = qkv if qkv.stride(-1) == 1 else qkv.contiguous()
    q_i8 = torch.empty((B, n_head, T, D), device=qkv.device, dtype=torch.int8)
    k_i8 = torch.empty((B, n_head, T, D), device=qkv.device, dtype=torch.int8)
    v_f16 = torch.empty((B, n_head, T, D), device=qkv.device, dtype=torch.float16)
    q_s = torch.empty((B, n_head, n_blks), device=qkv.device, dtype=torch.float32)
    k_s = torch.empty((B, n_head, n_blks), device=qkv.device, dtype=torch.float32)

    sm_scale_log2 = (D ** -0.5) * _LOG2E
    _sage_prep_qkv_singlepass_kernel[(n_blks, n_head, B)](
        qkv_c, q_weight.contiguous(), k_weight.contiguous(),
        q_i8, q_s, k_i8, k_s, v_f16,
        qkv_c.stride(0), qkv_c.stride(1),
        q_i8.stride(0), q_i8.stride(1), q_i8.stride(2),
        n_head, T, C, float(eps), sm_scale_log2,
        D=D, BLK=BLK, num_warps=4,
    )
    out = torch.empty((B, T, n_head, D), device=qkv.device, dtype=qkv.dtype)
    _sage_attn_v3_fwd_kernel[(triton.cdiv(T, BM), n_head, B)](
        q_i8, k_i8, v_f16, q_s, k_s, out,
        q_i8.stride(0), q_i8.stride(1), q_i8.stride(2),
        out.stride(0), out.stride(1), out.stride(2),
        T, n_head, D=D, BM=BM, BN=BLK,
    )
    return out.view(B, T, C)


def fused_rel_mse_loss_grad(
    decoded: torch.Tensor,
    tokens: torch.Tensor,
    mask: torch.Tensor,
    denom: torch.Tensor,
    *,
    grad_out: Optional[torch.Tensor] = None,
    record_err: bool = False,
    force_reference: bool = False,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Fused masked relative-MSE gradient (and optional per-window error) for ``refine_latents``.

    Computes ``grad = (2 / denom[b]) * (decoded - tokens) * mask`` directly in ``decoded.dtype``
    with zero ``[B, T, D]`` FP32 intermediate buffers.
    """
    B, T, D = decoded.shape
    if not _should_use_triton(decoded, force_reference) or D > 2048:
        diff = (decoded.float() - tokens.float()) * mask.float()
        inv_d = (1.0 / denom.float()).view(B, 1, 1)
        g = (2.0 * inv_d * diff).to(decoded.dtype)
        if grad_out is not None:
            grad_out.copy_(g)
            g = grad_out
        err = ((diff * diff).sum((1, 2)) / denom.float()) if record_err else None
        return g, err

    dec_c = decoded if decoded.stride(-1) == 1 else decoded.contiguous()
    tok_c = tokens if tokens.stride(-1) == 1 else tokens.contiguous()
    mask_c = mask if mask.stride(-1) == 1 else mask.contiguous()
    denom_c = denom.contiguous()
    g_out = grad_out if grad_out is not None else torch.empty_like(dec_c)
    err_out = torch.zeros((B,), device=dec_c.device, dtype=torch.float32) if record_err else denom_c

    block_d = triton.next_power_of_2(D)
    num_warps = 2 if block_d <= 256 else 4
    _fused_rel_mse_loss_grad_kernel[(B * T,)](
        dec_c, tok_c, mask_c, denom_c, g_out, err_out,
        B, T, D,
        dec_c.stride(0), dec_c.stride(1),
        tok_c.stride(0), tok_c.stride(1),
        mask_c.stride(0), mask_c.stride(1),
        g_out.stride(0), g_out.stride(1),
        BLOCK_D=block_d, RECORD_ERR=record_err, num_warps=num_warps,
    )
    return g_out, (err_out if record_err else None)
