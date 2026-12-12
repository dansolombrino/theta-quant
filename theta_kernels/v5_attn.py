"""v5 Quantized FlashAttention-2 Forward & Backward Triton Kernels for Theta.

Implements the Round 5 (v5) attention kernel suite:
1. ``fused_sage_prep_from_qkv_bf16``: Single-launch per-64-token QKV quantizer
   producing ``(q_i8, q_s, k_i8, k_s, v_q, v_s)`` 100% compatible with
   ``v4_ops.fused_c_attn_sage_prep`` (``sm_scale * log2(e)`` folded into ``q_s``,
   ``v_q`` in FP8 ``[-16, 16]`` on SM89+ or FP16).
2. ``fused_sage_attention_v5_fwd``: SageAttention v5 forward supporting:
   - ``save_lse=True`` returning natural log-sum-exp ``[B, H, T]`` FP32 matching
     ``aten._scaled_dot_product_flash_attention``.
   - ``out_quant`` in ``{None, "int8", "fp8"}`` for zero-BF16-roundtrip direct
     per-token per-head quantization (each CTA owns 1 head = exact Group-128
     for ``D=128``), returning ``(q_out [B, T, H*D], s_out [B*T, H])`` (or with
     ``lse`` if ``save_lse=True``).
3. ``fused_sage_attention_v5_bwd``: Pure-Triton 2-pass zero-atomic Quantized
   FlashAttention-2 backward for non-causal bidirectional attention (``D in {64, 128}``,
   arbitrary ``T``, CUDA-Graph safe):
   - SM 8.9+ (Ada/Hopper, ``use_fp8=True``): Hybrid INT8 (``S = Q@K^T``, ``dP = dO@V^T``
     at 660 TOPS with 7-bit logit/dP precision) + Col-Major FP8 FP16-accumulate
     (``dV = P^T@dO``, ``dK = dS^T@Q``, ``dQ = dS@K`` at 660 TFLOPS with zero SMEM
     8-bit byte-transpose and 100% overflow-proof ``64 * 64 * 8 = 32768 < 65504``
     dynamic per-tile scaling).
   - SM 8.0/8.6 (Ampere) or ``use_fp8=False``: All-5 INT8 Col-Major backward
     (``cos >= 0.9997``) using INT8 Tensor Cores (2x BF16 on Ampere, 4x on Ada).
   - Supports both BF16/FP16 ``(q, k, v)`` inputs AND pre-quantized
     ``(q_i8, k_i8, v_fp8, q_s, k_s, v_s)`` directly from forward.
"""

from __future__ import annotations

import math
from typing import Any, Optional

import torch
import torch.nn.functional as F

from .fast_ops import _LOG2E, _m_bucket
from .triton_ops import (
    FP8_E4M3_MAX,
    FP8_MIN_SCALE,
    INT8_MIN_SCALE,
    INT8_QMAX,
    _TRITON_AVAILABLE,
    _should_use_triton,
)
from .v4_ops import _get_cc, _max_smem, prune_configs_for_sm

if _TRITON_AVAILABLE:
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice


__all__ = [
    "fused_sage_prep_from_qkv_bf16",
    "fused_sage_attention_v5_fwd",
    "fused_sage_attention_v5_bwd",
]

_LN2: float = 0.6931471805599453


# =============================================================================
# SMEM-Aware Config Pruning for v5 Backward Kernels
# =============================================================================


def _prune_v5_bwd_configs(configs: list[Any], named_args: dict[str, Any], **kwargs: Any) -> list[Any]:
    """Prune v5 backward autotune configs by device SMEM budget and SM capability."""
    dev: Optional[torch.device] = None
    for v in named_args.values():
        if isinstance(v, torch.Tensor) and v.is_cuda:
            dev = v.device
            break
    cc = _get_cc(dev)
    max_smem = _max_smem(dev)
    d = int(kwargs.get("D", named_args.get("D", 128)))
    is_dkdv = "dK_ptr" in named_args
    # Number of 1-byte tiles staged per inner-loop iteration:
    # dkdv stages (q_t, do_t, q_c, do_c) = 4 tiles of [BM, D];
    # dq   stages (k_t, v_t, k_c)        = 3 tiles of [BN, D].
    n_stream = 4 if is_dkdv else 3

    def _est_smem(cfg: Any) -> int:
        ckw = cfg.kwargs
        stages = int(getattr(cfg, "num_stages", 2))
        eff_stages = max(stages - 1, 1) if cc >= (8, 0) else stages
        bm = int(ckw.get("BM", kwargs.get("BM", 64)))
        bn = int(ckw.get("BN", kwargs.get("BN", 64)))
        # Matches measured SM89 Triton pipeline allocations:
        # dkdv BN=128,s=3 -> ~99.4 KB (<= 101.4 KB); dq BM=128,s=3 -> ~82.0 KB.
        stationary = (bn if is_dkdv else bm) * d
        stream_tile = (bm if is_dkdv else bn) * d * n_stream
        return eff_stages * stream_tile + stationary + 17408

    fitted: list[Any] = []
    for cfg in configs:
        stages = int(getattr(cfg, "num_stages", 2))
        if cc < (8, 0) and stages > 2:
            continue
        if _est_smem(cfg) <= max_smem:
            fitted.append(cfg)
    if fitted:
        return fitted
    return [min(configs, key=lambda c: (_est_smem(c), int(getattr(c, "num_stages", 2))))]


# =============================================================================
# Triton Kernels
# =============================================================================

if _TRITON_AVAILABLE:

    # -------------------------------------------------------------------------
    # 1. Single-Launch QKV BF16 -> SageAttention Prep Kernel
    # -------------------------------------------------------------------------
    @triton.jit
    def _sage_prep_qkv_bf16_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        Q_i8_ptr,
        Q_s_ptr,
        K_i8_ptr,
        K_s_ptr,
        V_out_ptr,
        V_s_ptr,
        T,
        H,
        sm_scale_log2,
        sq_b,
        sq_h,
        sq_t,
        sk_b,
        sk_h,
        sk_t,
        sv_b,
        sv_h,
        sv_t,
        so_b,
        so_h,
        so_t,
        D: tl.constexpr,
        BLK: tl.constexpr,
        V_FP8: tl.constexpr,
    ):
        pid_t = tl.program_id(0)
        pid_bh = tl.program_id(1)
        pid_z = tl.program_id(2)
        pid_b = pid_bh // H
        pid_h = pid_bh % H

        offs_t = pid_t * BLK + tl.arange(0, BLK)
        offs_d = tl.arange(0, D)
        t_mask = offs_t < T
        n_blks = tl.cdiv(T, BLK)
        blk_off = pid_bh.to(tl.int64) * n_blks + pid_t.to(tl.int64)
        out_base = pid_b.to(tl.int64) * so_b + pid_h.to(tl.int64) * so_h
        out_offs = out_base + offs_t[:, None].to(tl.int64) * so_t + offs_d[None, :].to(tl.int64)

        if pid_z == 0:
            in_offs = (
                pid_b.to(tl.int64) * sq_b
                + pid_h.to(tl.int64) * sq_h
                + offs_t[:, None].to(tl.int64) * sq_t
                + offs_d[None, :].to(tl.int64)
            )
            x = tl.load(Q_ptr + in_offs, mask=t_mask[:, None], other=0.0).to(tl.float32) * sm_scale_log2
            qs = tl.maximum(tl.max(tl.abs(x)) * (1.0 / 127.0), 1e-8)
            q_i8 = tl.clamp(libdevice.rint(x * libdevice.fast_dividef(1.0, qs)), -127.0, 127.0).to(tl.int8)
            tl.store(Q_i8_ptr + out_offs, q_i8, mask=t_mask[:, None])
            tl.store(Q_s_ptr + blk_off, qs)
        elif pid_z == 1:
            in_offs = (
                pid_b.to(tl.int64) * sk_b
                + pid_h.to(tl.int64) * sk_h
                + offs_t[:, None].to(tl.int64) * sk_t
                + offs_d[None, :].to(tl.int64)
            )
            x = tl.load(K_ptr + in_offs, mask=t_mask[:, None], other=0.0).to(tl.float32)
            ks = tl.maximum(tl.max(tl.abs(x)) * (1.0 / 127.0), 1e-8)
            k_i8 = tl.clamp(libdevice.rint(x * libdevice.fast_dividef(1.0, ks)), -127.0, 127.0).to(tl.int8)
            tl.store(K_i8_ptr + out_offs, k_i8, mask=t_mask[:, None])
            tl.store(K_s_ptr + blk_off, ks)
        else:
            in_offs = (
                pid_b.to(tl.int64) * sv_b
                + pid_h.to(tl.int64) * sv_h
                + offs_t[:, None].to(tl.int64) * sv_t
                + offs_d[None, :].to(tl.int64)
            )
            x = tl.load(V_ptr + in_offs, mask=t_mask[:, None], other=0.0).to(tl.float32)
            if V_FP8:
                vs = tl.maximum(tl.max(tl.abs(x)) * 0.0625, 1e-8)
                v_f8 = tl.clamp(x * libdevice.fast_dividef(1.0, vs), -16.0, 16.0).to(tl.float8e4nv)
                tl.store(V_out_ptr + out_offs, v_f8, mask=t_mask[:, None])
                tl.store(V_s_ptr + blk_off, vs)
            else:
                tl.store(V_out_ptr + out_offs, x.to(tl.float16), mask=t_mask[:, None])

    # -------------------------------------------------------------------------
    # 2. SageAttention v5 Forward (save_lse + zero-BF16-roundtrip out_quant)
    # -------------------------------------------------------------------------
    @triton.autotune(
        configs=[
            triton.Config({"BM": 128}, num_warps=4, num_stages=3),
            triton.Config({"BM": 128}, num_warps=4, num_stages=2),
            triton.Config({"BM": 64}, num_warps=4, num_stages=3),
            triton.Config({"BM": 64}, num_warps=4, num_stages=2),
            triton.Config({"BM": 128}, num_warps=8, num_stages=3),
        ],
        key=["T_BUCKET", "D", "V_FP8", "EVEN_T", "EVEN_M", "SAVE_LSE", "OUT_QUANT_MODE"],
        prune_configs_by={"early_config_prune": prune_configs_for_sm},
    )
    @triton.jit
    def _sage_attn_v5_fwd_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        Qs_ptr,
        Ks_ptr,
        Vs_ptr,
        Out_ptr,
        Out_s_ptr,
        Lse_ptr,
        sq_b,
        sq_h,
        sq_t,
        sv_b,
        sv_h,
        sv_t,
        so_b,
        so_t,
        so_h,
        ss_m,
        ss_h,
        T,
        T_BUCKET,
        H,
        D: tl.constexpr,
        BN: tl.constexpr,
        V_FP8: tl.constexpr,
        EVEN_T: tl.constexpr,
        EVEN_M: tl.constexpr,
        SAVE_LSE: tl.constexpr,
        OUT_QUANT_MODE: tl.constexpr,  # 0=none (bf16/fp16), 1=int8, 2=fp8
        BM: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        pid_b = pid_bh // H
        pid_h = pid_bh % H

        offs_m = pid_m * BM + tl.arange(0, BM)
        offs_d = tl.arange(0, D)
        n_blks = tl.cdiv(T, BN)

        q_base = Q_ptr + pid_b.to(tl.int64) * sq_b + pid_h.to(tl.int64) * sq_h
        if EVEN_M:
            q = tl.load(q_base + offs_m[:, None].to(tl.int64) * sq_t + offs_d[None, :].to(tl.int64))
            q_scale = tl.load(Qs_ptr + pid_bh.to(tl.int64) * n_blks + (offs_m // BN)).to(tl.float32)[:, None]
        else:
            m_mask = offs_m < T
            q_blk = tl.minimum(offs_m // BN, n_blks - 1)
            q = tl.load(
                q_base + offs_m[:, None].to(tl.int64) * sq_t + offs_d[None, :].to(tl.int64),
                mask=m_mask[:, None],
                other=0,
            )
            q_scale = tl.load(
                Qs_ptr + pid_bh.to(tl.int64) * n_blks + q_blk,
                mask=m_mask,
                other=0.0,
            ).to(tl.float32)[:, None]

        k_base = K_ptr + pid_b.to(tl.int64) * sq_b + pid_h.to(tl.int64) * sq_h
        v_base = V_ptr + pid_b.to(tl.int64) * sv_b + pid_h.to(tl.int64) * sv_h
        k_scale_base = Ks_ptr + pid_bh.to(tl.int64) * n_blks
        v_scale_base = Vs_ptr + pid_bh.to(tl.int64) * n_blks

        m_i = tl.full([BM], -float("inf"), dtype=tl.float32)
        l_i = tl.zeros([BM], dtype=tl.float32) + 1e-6
        acc = tl.zeros([BM, D], dtype=tl.float32)

        for kb in range(0, n_blks):
            rn = kb * BN + tl.arange(0, BN)
            k_scale = tl.load(k_scale_base + kb).to(tl.float32)
            if EVEN_T:
                k = tl.load(k_base + rn[None, :].to(tl.int64) * sq_t + offs_d[:, None].to(tl.int64))
                qk = tl.dot(q, k, out_dtype=tl.int32).to(tl.float32) * (q_scale * k_scale)
            else:
                n_mask = rn < T
                k = tl.load(
                    k_base + rn[None, :].to(tl.int64) * sq_t + offs_d[:, None].to(tl.int64),
                    mask=n_mask[None, :],
                    other=0,
                )
                qk = tl.dot(q, k, out_dtype=tl.int32).to(tl.float32) * (q_scale * k_scale)
                qk = tl.where(n_mask[None, :], qk, -1.0e6)

            m_ij = tl.maximum(m_i, tl.max(qk, 1))
            p = tl.math.exp2(qk - m_ij[:, None])
            alpha = tl.math.exp2(m_i - m_ij)
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None]

            if EVEN_T:
                v = tl.load(v_base + rn[:, None].to(tl.int64) * sv_t + offs_d[None, :].to(tl.int64))
            else:
                v = tl.load(
                    v_base + rn[:, None].to(tl.int64) * sv_t + offs_d[None, :].to(tl.int64),
                    mask=n_mask[:, None],
                    other=0.0,
                )

            if V_FP8:
                v_scale = tl.load(v_scale_base + kb).to(tl.float32)
                # 64 * 32 * 16 = 32768 < 65504 (100% FP16-accum overflow-proof, 2x dynamic range vs *16)
                p_fp8 = (p * 32.0).to(tl.float8e4nv)
                acc += tl.dot(p_fp8, v, out_dtype=tl.float16).to(tl.float32) * v_scale
            else:
                acc += tl.dot(p.to(tl.float16), v, out_dtype=tl.float16).to(tl.float32)

            m_i = m_ij

        inv_l = (0.03125 / l_i)[:, None] if V_FP8 else (1.0 / l_i)[:, None]
        acc = acc * inv_l

        o_ptrs = (
            Out_ptr
            + pid_b.to(tl.int64) * so_b
            + offs_m[:, None].to(tl.int64) * so_t
            + pid_h.to(tl.int64) * so_h
            + offs_d[None, :].to(tl.int64)
        )
        m_global = pid_b.to(tl.int64) * T + offs_m.to(tl.int64)

        if OUT_QUANT_MODE == 0:
            if EVEN_M:
                tl.store(o_ptrs, acc.to(Out_ptr.type.element_ty))
            else:
                tl.store(o_ptrs, acc.to(Out_ptr.type.element_ty), mask=m_mask[:, None])
        elif OUT_QUANT_MODE == 1:
            # Direct Group-D (g128) INT8 quantization in registers: ZERO BF16 roundtrip!
            s_row = tl.maximum(tl.max(tl.abs(acc), axis=1) * (1.0 / 127.0), 1e-12)
            q_out = tl.clamp(libdevice.rint(acc * libdevice.fast_dividef(1.0, s_row)[:, None]), -127.0, 127.0).to(
                tl.int8
            )
            s_ptrs = Out_s_ptr + m_global * ss_m + pid_h.to(tl.int64) * ss_h
            if EVEN_M:
                tl.store(o_ptrs, q_out)
                tl.store(s_ptrs, s_row)
            else:
                tl.store(o_ptrs, q_out, mask=m_mask[:, None])
                tl.store(s_ptrs, s_row, mask=m_mask)
        else:
            # Direct Group-D (g128) FP8 E4M3FN quantization in registers: ZERO BF16 roundtrip!
            s_row = tl.maximum(tl.max(tl.abs(acc), axis=1) * (1.0 / 448.0), 1e-12)
            q_out = tl.clamp(acc * libdevice.fast_dividef(1.0, s_row)[:, None], -448.0, 448.0).to(tl.float8e4nv)
            s_ptrs = Out_s_ptr + m_global * ss_m + pid_h.to(tl.int64) * ss_h
            if EVEN_M:
                tl.store(o_ptrs, q_out)
                tl.store(s_ptrs, s_row)
            else:
                tl.store(o_ptrs, q_out, mask=m_mask[:, None])
                tl.store(s_ptrs, s_row, mask=m_mask)

        if SAVE_LSE:
            lse = (m_i + tl.math.log2(l_i)) * 0.6931471805599453
            if EVEN_M:
                tl.store(Lse_ptr + pid_bh.to(tl.int64) * T + offs_m.to(tl.int64), lse)
            else:
                tl.store(Lse_ptr + pid_bh.to(tl.int64) * T + offs_m.to(tl.int64), lse, mask=m_mask)

    # -------------------------------------------------------------------------
    # 3. v5 Backward Preprocess Kernels (Mode A BF16 & Mode B Pre-Quantized)
    # -------------------------------------------------------------------------
    @triton.jit
    def _bwd_v5_prep_mode_a_kernel(
        dO_ptr,
        O_ptr,
        Q_ptr,
        K_ptr,
        V_ptr,
        dO_i8_ptr,
        Q_i8_ptr,
        K_i8_ptr,
        V_i8_ptr,
        dO_col_ptr,
        Q_col_ptr,
        K_col_ptr,
        dO_rs_ptr,
        Q_rs_ptr,
        K_rs_ptr,
        V_rs_ptr,
        dO_cs_ptr,
        Q_cs_ptr,
        K_cs_ptr,
        Delta_ptr,
        T,
        H,
        sm_scale,
        sm_scale_log2,
        sd_b,
        sd_h,
        sd_t,
        so_b,
        so_h,
        so_t,
        sq_b,
        sq_h,
        sq_t,
        sk_b,
        sk_h,
        sk_t,
        sv_b,
        sv_h,
        sv_t,
        si_b,
        si_h,
        si_t,
        D: tl.constexpr,
        BLK: tl.constexpr,
        COL_IS_FP8: tl.constexpr,
        F8_MAX: tl.constexpr,
    ):
        """Unified single-launch preprocess for BF16/FP16 Q, K, V, dO, O.

        Computes:
          - ``delta = sum(dO * O, dim=-1)`` [B, H, T] FP32
          - Per-row INT8 ``dO_i8, Q_i8, K_i8, V_i8`` [B, H, T, D] + [B, H, T] scales
            (with ``sm_scale * log2(e)`` folded into ``Q_rs``) for 7-bit S & dP
          - Per-64-block col-major ``dO_col, Q_col, K_col`` [B, H, n_blks, D, 64]
            in FP8 (``[-F8_MAX, F8_MAX]``) or INT8 (``[-127, 127]``) with zero
            padding contamination for zero-byte-transpose dV, dK, dQ Tensor-Core dots.
        """
        pid_t = tl.program_id(0)
        pid_bh = tl.program_id(1)
        pid_z = tl.program_id(2)
        pid_b = pid_bh // H
        pid_h = pid_bh % H

        offs_t = pid_t * BLK + tl.arange(0, BLK)
        offs_d = tl.arange(0, D)
        t_mask = offs_t < T

        i8_offs = (
            pid_b.to(tl.int64) * si_b
            + pid_h.to(tl.int64) * si_h
            + offs_t[:, None].to(tl.int64) * si_t
            + offs_d[None, :].to(tl.int64)
        )
        row_offs = pid_bh.to(tl.int64) * T + offs_t.to(tl.int64)
        n_blks = tl.cdiv(T, BLK)
        blk_off = pid_bh.to(tl.int64) * n_blks + pid_t.to(tl.int64)
        col_offs = blk_off * (D * BLK) + offs_d[:, None].to(tl.int64) * BLK + tl.arange(0, BLK)[None, :].to(tl.int64)
        INV_F8: tl.constexpr = 1.0 / F8_MAX
        INV127: tl.constexpr = 1.0 / 127.0

        if pid_z == 0:
            do_offs = (
                pid_b.to(tl.int64) * sd_b
                + pid_h.to(tl.int64) * sd_h
                + offs_t[:, None].to(tl.int64) * sd_t
                + offs_d[None, :].to(tl.int64)
            )
            o_offs = (
                pid_b.to(tl.int64) * so_b
                + pid_h.to(tl.int64) * so_h
                + offs_t[:, None].to(tl.int64) * so_t
                + offs_d[None, :].to(tl.int64)
            )
            do = tl.load(dO_ptr + do_offs, mask=t_mask[:, None], other=0.0).to(tl.float32)
            o = tl.load(O_ptr + o_offs, mask=t_mask[:, None], other=0.0).to(tl.float32)
            tl.store(Delta_ptr + row_offs, tl.sum(do * o, axis=1), mask=t_mask)

            amax_r = tl.maximum(tl.max(tl.abs(do), axis=1), 1e-30)
            do_i8 = libdevice.float2int_rn(
                tl.clamp(do * libdevice.fast_dividef(127.0, amax_r)[:, None], -127.0, 127.0)
            ).to(tl.int8)
            tl.store(dO_i8_ptr + i8_offs, do_i8, mask=t_mask[:, None])
            tl.store(dO_rs_ptr + row_offs, amax_r * INV127, mask=t_mask)

            amax_b = tl.maximum(tl.max(amax_r), 1e-30)
            if COL_IS_FP8:
                do_c = tl.clamp(do * libdevice.fast_dividef(F8_MAX, amax_b), -F8_MAX, F8_MAX).to(tl.float8e4nv)
                tl.store(dO_col_ptr + col_offs, tl.trans(do_c))
                tl.store(dO_cs_ptr + blk_off, amax_b * INV_F8)
            else:
                do_c = libdevice.float2int_rn(
                    tl.clamp(do * libdevice.fast_dividef(127.0, amax_b), -127.0, 127.0)
                ).to(tl.int8)
                tl.store(dO_col_ptr + col_offs, tl.trans(do_c))
                tl.store(dO_cs_ptr + blk_off, amax_b * INV127)
        elif pid_z == 1:
            q_offs = (
                pid_b.to(tl.int64) * sq_b
                + pid_h.to(tl.int64) * sq_h
                + offs_t[:, None].to(tl.int64) * sq_t
                + offs_d[None, :].to(tl.int64)
            )
            x = tl.load(Q_ptr + q_offs, mask=t_mask[:, None], other=0.0).to(tl.float32)
            amax_r = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-30)
            x_i8 = libdevice.float2int_rn(
                tl.clamp(x * libdevice.fast_dividef(127.0, amax_r)[:, None], -127.0, 127.0)
            ).to(tl.int8)
            tl.store(Q_i8_ptr + i8_offs, x_i8, mask=t_mask[:, None])
            tl.store(Q_rs_ptr + row_offs, amax_r * (sm_scale_log2 * INV127), mask=t_mask)

            amax_b = tl.maximum(tl.max(amax_r), 1e-30)
            if COL_IS_FP8:
                q_c = tl.clamp(x * libdevice.fast_dividef(F8_MAX, amax_b), -F8_MAX, F8_MAX).to(tl.float8e4nv)
                tl.store(Q_col_ptr + col_offs, tl.trans(q_c))
                tl.store(Q_cs_ptr + blk_off, amax_b * (INV_F8 * sm_scale))
            else:
                q_c = libdevice.float2int_rn(
                    tl.clamp(x * libdevice.fast_dividef(127.0, amax_b), -127.0, 127.0)
                ).to(tl.int8)
                tl.store(Q_col_ptr + col_offs, tl.trans(q_c))
                tl.store(Q_cs_ptr + blk_off, amax_b * (INV127 * sm_scale))
        elif pid_z == 2:
            k_offs = (
                pid_b.to(tl.int64) * sk_b
                + pid_h.to(tl.int64) * sk_h
                + offs_t[:, None].to(tl.int64) * sk_t
                + offs_d[None, :].to(tl.int64)
            )
            x = tl.load(K_ptr + k_offs, mask=t_mask[:, None], other=0.0).to(tl.float32)
            amax_r = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-30)
            x_i8 = libdevice.float2int_rn(
                tl.clamp(x * libdevice.fast_dividef(127.0, amax_r)[:, None], -127.0, 127.0)
            ).to(tl.int8)
            tl.store(K_i8_ptr + i8_offs, x_i8, mask=t_mask[:, None])
            tl.store(K_rs_ptr + row_offs, amax_r * INV127, mask=t_mask)

            amax_b = tl.maximum(tl.max(amax_r), 1e-30)
            if COL_IS_FP8:
                k_c = tl.clamp(x * libdevice.fast_dividef(F8_MAX, amax_b), -F8_MAX, F8_MAX).to(tl.float8e4nv)
                tl.store(K_col_ptr + col_offs, tl.trans(k_c))
                tl.store(K_cs_ptr + blk_off, amax_b * (INV_F8 * sm_scale))
            else:
                k_c = libdevice.float2int_rn(
                    tl.clamp(x * libdevice.fast_dividef(127.0, amax_b), -127.0, 127.0)
                ).to(tl.int8)
                tl.store(K_col_ptr + col_offs, tl.trans(k_c))
                tl.store(K_cs_ptr + blk_off, amax_b * (INV127 * sm_scale))
        else:
            v_offs = (
                pid_b.to(tl.int64) * sv_b
                + pid_h.to(tl.int64) * sv_h
                + offs_t[:, None].to(tl.int64) * sv_t
                + offs_d[None, :].to(tl.int64)
            )
            x = tl.load(V_ptr + v_offs, mask=t_mask[:, None], other=0.0).to(tl.float32)
            amax_r = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-30)
            x_i8 = libdevice.float2int_rn(
                tl.clamp(x * libdevice.fast_dividef(127.0, amax_r)[:, None], -127.0, 127.0)
            ).to(tl.int8)
            tl.store(V_i8_ptr + i8_offs, x_i8, mask=t_mask[:, None])
            tl.store(V_rs_ptr + row_offs, amax_r * INV127, mask=t_mask)

    @triton.jit
    def _bwd_v5_prep_mode_b_kernel(
        dO_ptr,
        O_ptr,
        Q_i8_ptr,
        K_i8_ptr,
        V_in_ptr,
        Q_s_ptr,
        K_s_ptr,
        dO_dp_ptr,
        dO_rs_ptr,
        V_i8_ptr,
        V_rs_ptr,
        dO_col_ptr,
        Q_col_ptr,
        K_col_ptr,
        dO_cs_ptr,
        Q_cs_ptr,
        K_cs_ptr,
        Delta_ptr,
        T,
        H,
        sm_scale,
        sd_b,
        sd_h,
        sd_t,
        so_b,
        so_h,
        so_t,
        sq_b,
        sq_h,
        sq_t,
        sv_b,
        sv_h,
        sv_t,
        si_b,
        si_h,
        si_t,
        D: tl.constexpr,
        BLK: tl.constexpr,
        V_IS_FP8: tl.constexpr,
        COL_IS_FP8: tl.constexpr,
        F8_MAX: tl.constexpr,
    ):
        """Ultra-fast preprocess for pre-quantized (q_i8, k_i8, v_fp8/v_f16) Mode B."""
        pid_t = tl.program_id(0)
        pid_bh = tl.program_id(1)
        pid_z = tl.program_id(2)
        pid_b = pid_bh // H
        pid_h = pid_bh % H

        offs_t = pid_t * BLK + tl.arange(0, BLK)
        offs_d = tl.arange(0, D)
        t_mask = offs_t < T

        i8_offs = (
            pid_b.to(tl.int64) * si_b
            + pid_h.to(tl.int64) * si_h
            + offs_t[:, None].to(tl.int64) * si_t
            + offs_d[None, :].to(tl.int64)
        )
        row_offs = pid_bh.to(tl.int64) * T + offs_t.to(tl.int64)
        n_blks = tl.cdiv(T, BLK)
        blk_off = pid_bh.to(tl.int64) * n_blks + pid_t.to(tl.int64)
        col_offs = blk_off * (D * BLK) + offs_d[:, None].to(tl.int64) * BLK + tl.arange(0, BLK)[None, :].to(tl.int64)
        INV_F8: tl.constexpr = 1.0 / F8_MAX
        INV127: tl.constexpr = 1.0 / 127.0
        LN2: tl.constexpr = 0.6931471805599453

        if pid_z == 0:
            do_offs = (
                pid_b.to(tl.int64) * sd_b
                + pid_h.to(tl.int64) * sd_h
                + offs_t[:, None].to(tl.int64) * sd_t
                + offs_d[None, :].to(tl.int64)
            )
            o_offs = (
                pid_b.to(tl.int64) * so_b
                + pid_h.to(tl.int64) * so_h
                + offs_t[:, None].to(tl.int64) * so_t
                + offs_d[None, :].to(tl.int64)
            )
            do = tl.load(dO_ptr + do_offs, mask=t_mask[:, None], other=0.0).to(tl.float32)
            o = tl.load(O_ptr + o_offs, mask=t_mask[:, None], other=0.0).to(tl.float32)
            tl.store(Delta_ptr + row_offs, tl.sum(do * o, axis=1), mask=t_mask)

            amax_r = tl.maximum(tl.max(tl.abs(do), axis=1), 1e-30)
            if V_IS_FP8:
                # Match v_fp8 in [-16, 16]: 128 * 16 * 16 = 32768 < 65504 (100% overflow-proof)
                do_dp = tl.clamp(do * libdevice.fast_dividef(16.0, amax_r)[:, None], -16.0, 16.0).to(tl.float8e4nv)
                tl.store(dO_dp_ptr + i8_offs, do_dp, mask=t_mask[:, None])
                tl.store(dO_rs_ptr + row_offs, amax_r * 0.0625, mask=t_mask)
            else:
                do_dp = tl.clamp(libdevice.rint(do * libdevice.fast_dividef(127.0, amax_r)[:, None]), -127.0, 127.0).to(
                    tl.int8
                )
                tl.store(dO_dp_ptr + i8_offs, do_dp, mask=t_mask[:, None])
                tl.store(dO_rs_ptr + row_offs, amax_r * INV127, mask=t_mask)

            amax_b = tl.maximum(tl.max(amax_r), 1e-30)
            if COL_IS_FP8:
                do_c = tl.clamp(do * libdevice.fast_dividef(F8_MAX, amax_b), -F8_MAX, F8_MAX).to(tl.float8e4nv)
                tl.store(dO_col_ptr + col_offs, tl.trans(do_c))
                tl.store(dO_cs_ptr + blk_off, amax_b * INV_F8)
            else:
                do_c = tl.clamp(libdevice.rint(do * libdevice.fast_dividef(127.0, amax_b)), -127.0, 127.0).to(tl.int8)
                tl.store(dO_col_ptr + col_offs, tl.trans(do_c))
                tl.store(dO_cs_ptr + blk_off, amax_b * INV127)
        elif pid_z == 1:
            q_offs = (
                pid_b.to(tl.int64) * sq_b
                + pid_h.to(tl.int64) * sq_h
                + offs_t[:, None].to(tl.int64) * sq_t
                + offs_d[None, :].to(tl.int64)
            )
            qi = tl.load(Q_i8_ptr + q_offs, mask=t_mask[:, None], other=0)
            qs = tl.load(Q_s_ptr + blk_off).to(tl.float32)
            # q_i8 * q_s ~= Q * sm_scale * log2(e), so * LN2 recovers Q * sm_scale
            if COL_IS_FP8:
                q_c = (qi.to(tl.float32) * (F8_MAX * INV127)).to(tl.float8e4nv)
                tl.store(Q_col_ptr + col_offs, tl.trans(q_c))
                tl.store(Q_cs_ptr + blk_off, qs * ((127.0 * INV_F8) * LN2))
            else:
                tl.store(Q_col_ptr + col_offs, tl.trans(qi))
                tl.store(Q_cs_ptr + blk_off, qs * LN2)
        elif pid_z == 2:
            k_offs = (
                pid_b.to(tl.int64) * sq_b
                + pid_h.to(tl.int64) * sq_h
                + offs_t[:, None].to(tl.int64) * sq_t
                + offs_d[None, :].to(tl.int64)
            )
            ki = tl.load(K_i8_ptr + k_offs, mask=t_mask[:, None], other=0)
            ks = tl.load(K_s_ptr + blk_off).to(tl.float32)
            if COL_IS_FP8:
                k_c = (ki.to(tl.float32) * (F8_MAX * INV127)).to(tl.float8e4nv)
                tl.store(K_col_ptr + col_offs, tl.trans(k_c))
                tl.store(K_cs_ptr + blk_off, ks * ((127.0 * INV_F8) * sm_scale))
            else:
                tl.store(K_col_ptr + col_offs, tl.trans(ki))
                tl.store(K_cs_ptr + blk_off, ks * sm_scale)
        else:
            # Only launched when V_IS_FP8 == False and V_in is float16/bf16 (e.g. Ampere v_fp8=False)
            if not V_IS_FP8:
                v_offs = (
                    pid_b.to(tl.int64) * sv_b
                    + pid_h.to(tl.int64) * sv_h
                    + offs_t[:, None].to(tl.int64) * sv_t
                    + offs_d[None, :].to(tl.int64)
                )
                x = tl.load(V_in_ptr + v_offs, mask=t_mask[:, None], other=0.0).to(tl.float32)
                amax_r = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-30)
                x_i8 = tl.clamp(libdevice.rint(x * libdevice.fast_dividef(127.0, amax_r)[:, None]), -127.0, 127.0).to(
                    tl.int8
                )
                tl.store(V_i8_ptr + i8_offs, x_i8, mask=t_mask[:, None])
                tl.store(V_rs_ptr + row_offs, amax_r * INV127, mask=t_mask)

    # -------------------------------------------------------------------------
    # 4. v5 Backward Pass 1: Zero-Atomic dK, dV (Hybrid INT8+FP8 & All-INT8)
    # -------------------------------------------------------------------------
    @triton.autotune(
        configs=[
            triton.Config({"BN": 128}, num_warps=8, num_stages=3),
            triton.Config({"BN": 128}, num_warps=8, num_stages=2),
            triton.Config({"BN": 64}, num_warps=4, num_stages=3),
            triton.Config({"BN": 64}, num_warps=4, num_stages=2),
        ],
        key=["T_BUCKET", "D", "EVEN_T", "PER_ROW_QK", "V_IS_FP8", "GRAD_FP8"],
        prune_configs_by={"early_config_prune": _prune_v5_bwd_configs},
    )
    @triton.jit
    def _sage_attn_v5_bwd_dkdv_kernel(
        Q_i8_ptr,
        K_i8_ptr,
        V_dp_ptr,
        dO_dp_ptr,
        Q_col_ptr,
        dO_col_ptr,
        Qs_ptr,
        Ks_ptr,
        Vs_ptr,
        dOs_ptr,
        Qcs_ptr,
        dOcs_ptr,
        Lse_ptr,
        Delta_ptr,
        dK_ptr,
        dV_ptr,
        T,
        T_BUCKET,
        H,
        sq_b,
        sq_h,
        sq_t,
        sv_b,
        sv_h,
        sv_t,
        sd_b,
        sd_h,
        sd_t,
        so_b,
        so_h,
        so_t,
        D: tl.constexpr,
        BM: tl.constexpr,  # 64 fixed (matches 64-token col-major blocks)
        EVEN_T: tl.constexpr,
        PER_ROW_QK: tl.constexpr,
        V_IS_FP8: tl.constexpr,
        GRAD_FP8: tl.constexpr,
        P_SCALE: tl.constexpr,
        BN: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_bh = tl.program_id(1)
        pid_b = pid_bh // H
        pid_h = pid_bh % H

        offs_n = pid_n * BN + tl.arange(0, BN)
        offs_d = tl.arange(0, D)
        n_blks = tl.cdiv(T, 64)
        row_base = pid_bh.to(tl.int64) * T
        blk_base = pid_bh.to(tl.int64) * n_blks

        q_base = Q_i8_ptr + pid_b.to(tl.int64) * sq_b + pid_h.to(tl.int64) * sq_h
        k_base = K_i8_ptr + pid_b.to(tl.int64) * sq_b + pid_h.to(tl.int64) * sq_h
        v_base = V_dp_ptr + pid_b.to(tl.int64) * sv_b + pid_h.to(tl.int64) * sv_h
        do_base = dO_dp_ptr + pid_b.to(tl.int64) * sd_b + pid_h.to(tl.int64) * sd_h

        if EVEN_T:
            k = tl.load(k_base + offs_n[:, None] * sq_t + offs_d[None, :])
            v = tl.load(v_base + offs_n[:, None] * sv_t + offs_d[None, :])
            if PER_ROW_QK:
                ks = tl.load(Ks_ptr + row_base + offs_n).to(tl.float32)
            else:
                ks = tl.load(Ks_ptr + blk_base + (offs_n // 64)).to(tl.float32)
            if V_IS_FP8:
                vs = tl.load(Vs_ptr + blk_base + (offs_n // 64)).to(tl.float32)
            else:
                vs = tl.load(Vs_ptr + row_base + offs_n).to(tl.float32)
        else:
            n_mask = offs_n < T
            n_blk = tl.minimum(offs_n // 64, n_blks - 1)
            k = tl.load(k_base + offs_n[:, None] * sq_t + offs_d[None, :], mask=n_mask[:, None], other=0)
            v = tl.load(
                v_base + offs_n[:, None] * sv_t + offs_d[None, :],
                mask=n_mask[:, None],
                other=0.0 if V_IS_FP8 else 0,
            )
            if PER_ROW_QK:
                ks = tl.load(Ks_ptr + row_base + offs_n, mask=n_mask, other=0.0).to(tl.float32)
            else:
                ks = tl.load(Ks_ptr + blk_base + n_blk, mask=n_mask, other=0.0).to(tl.float32)
            if V_IS_FP8:
                vs = tl.load(Vs_ptr + blk_base + n_blk, mask=n_mask, other=0.0).to(tl.float32)
            else:
                vs = tl.load(Vs_ptr + row_base + offs_n, mask=n_mask, other=0.0).to(tl.float32)

        dk = tl.zeros((BN, D), dtype=tl.float32)
        dv = tl.zeros((BN, D), dtype=tl.float32)
        num_m = tl.cdiv(T, BM)
        LOG2E: tl.constexpr = 1.4426950408889634
        INV_PS: tl.constexpr = 1.0 / P_SCALE
        INV127: tl.constexpr = 1.0 / 127.0

        qt_ptrs = q_base + tl.arange(0, BM)[None, :] * sq_t + offs_d[:, None]
        dot_ptrs = do_base + tl.arange(0, BM)[None, :] * sd_t + offs_d[:, None]
        qc_ptrs = Q_col_ptr + blk_base * (D * 64) + tl.arange(0, BM)[:, None] + offs_d[None, :] * 64
        doc_ptrs = dO_col_ptr + blk_base * (D * 64) + tl.arange(0, BM)[:, None] + offs_d[None, :] * 64
        lse_ptrs = Lse_ptr + row_base + tl.arange(0, BM)
        del_ptrs = Delta_ptr + row_base + tl.arange(0, BM)
        dos_ptrs = dOs_ptr + row_base + tl.arange(0, BM)
        if PER_ROW_QK:
            qs_ptrs = Qs_ptr + row_base + tl.arange(0, BM)

        for mb in range(0, num_m):
            if EVEN_T:
                q_t = tl.load(qt_ptrs)
                do_t = tl.load(dot_ptrs)
                lse = tl.load(lse_ptrs).to(tl.float32) * LOG2E
                delta = tl.load(del_ptrs).to(tl.float32)
                dos = tl.load(dos_ptrs).to(tl.float32)
                if PER_ROW_QK:
                    qs = tl.load(qs_ptrs).to(tl.float32)
                else:
                    qs = tl.load(Qs_ptr + blk_base + mb).to(tl.float32)
            else:
                offs_m = mb * BM + tl.arange(0, BM)
                m_mask = offs_m < T
                q_t = tl.load(qt_ptrs, mask=m_mask[None, :], other=0)
                do_t = tl.load(dot_ptrs, mask=m_mask[None, :], other=0.0 if V_IS_FP8 else 0)
                lse = tl.load(lse_ptrs, mask=m_mask, other=0.0).to(tl.float32) * LOG2E
                delta = tl.load(del_ptrs, mask=m_mask, other=0.0).to(tl.float32)
                dos = tl.load(dos_ptrs, mask=m_mask, other=0.0).to(tl.float32)
                if PER_ROW_QK:
                    qs = tl.load(qs_ptrs, mask=m_mask, other=0.0).to(tl.float32)
                else:
                    qs = tl.load(Qs_ptr + blk_base + mb).to(tl.float32)

            qcs = tl.load(Qcs_ptr + blk_base + mb).to(tl.float32)
            docs = tl.load(dOcs_ptr + blk_base + mb).to(tl.float32)

            # 1. S^T = K @ Q^T (INT8 -> INT32, 660 TOPS!)
            if PER_ROW_QK:
                qk_t = tl.dot(k, q_t, out_dtype=tl.int32).to(tl.float32) * (ks[:, None] * qs[None, :])
            else:
                qk_t = tl.dot(k, q_t, out_dtype=tl.int32).to(tl.float32) * (ks[:, None] * qs)
            p_t = tl.math.exp2(qk_t - lse[None, :])
            if not EVEN_T:
                p_t = tl.where(n_mask[:, None] & m_mask[None, :], p_t, 0.0)

            # 2. dP^T = V @ dO^T (INT8 in Mode A, FP8 in Mode B with v_fp8)
            if V_IS_FP8:
                dp_t = tl.dot(v, do_t, out_dtype=tl.float16).to(tl.float32) * (vs[:, None] * dos[None, :])
            else:
                dp_t = tl.dot(v, do_t, out_dtype=tl.int32).to(tl.float32) * (vs[:, None] * dos[None, :])

            ds_t = p_t * (dp_t - delta[None, :])

            # 3. Quantize P^T and dS^T BEFORE loading col-major tiles so FP32 matrices die!
            if GRAD_FP8:
                # P in [0, 1] -> P*128 spans 13 octaves in FP8 normal range with ZERO tl.max / bar.sync!
                # Clamped at 128.0: 64 * 128 * 4 = 32768 < 65504 (100% overflow-proof in FP16 accum).
                p_q = tl.minimum(p_t * P_SCALE, P_SCALE).to(tl.float8e4nv)
                ds_max = tl.maximum(tl.max(tl.abs(ds_t)), 1e-30)
                ds_q = (ds_t * libdevice.fast_dividef(P_SCALE, ds_max)).to(tl.float8e4nv)

                do_c = tl.load(doc_ptrs)
                dv += tl.dot(p_q, do_c, out_dtype=tl.float16).to(tl.float32) * docs
                q_c = tl.load(qc_ptrs)
                dk += tl.dot(ds_q, q_c, out_dtype=tl.float16).to(tl.float32) * (ds_max * INV_PS * qcs)
            else:
                # All-5 INT8 path (SM80/86 or use_fp8=False): per-row dynamic INT8 quantization
                p_max = tl.maximum(tl.max(p_t, axis=1), 1e-30)
                ds_max = tl.maximum(tl.max(tl.abs(ds_t), axis=1), 1e-30)
                p_q = libdevice.float2int_rn(p_t * libdevice.fast_dividef(127.0, p_max)[:, None]).to(tl.int8)
                ds_q = libdevice.float2int_rn(ds_t * libdevice.fast_dividef(127.0, ds_max)[:, None]).to(tl.int8)

                do_c = tl.load(doc_ptrs)
                dv += tl.dot(p_q, do_c, out_dtype=tl.int32).to(tl.float32) * (p_max * (INV127 * docs))[:, None]
                q_c = tl.load(qc_ptrs)
                dk += tl.dot(ds_q, q_c, out_dtype=tl.int32).to(tl.float32) * (ds_max * (INV127 * qcs))[:, None]

            qt_ptrs += BM * sq_t
            dot_ptrs += BM * sd_t
            qc_ptrs += D * 64
            doc_ptrs += D * 64
            lse_ptrs += BM
            del_ptrs += BM
            dos_ptrs += BM
            if PER_ROW_QK:
                qs_ptrs += BM

        if GRAD_FP8:
            dv = dv * INV_PS
        out_base = pid_b.to(tl.int64) * so_b + pid_h.to(tl.int64) * so_h
        out_offs = out_base + offs_n[:, None].to(tl.int64) * so_t + offs_d[None, :].to(tl.int64)
        if EVEN_T:
            tl.store(dK_ptr + out_offs, dk.to(dK_ptr.type.element_ty))
            tl.store(dV_ptr + out_offs, dv.to(dV_ptr.type.element_ty))
        else:
            tl.store(dK_ptr + out_offs, dk.to(dK_ptr.type.element_ty), mask=n_mask[:, None])
            tl.store(dV_ptr + out_offs, dv.to(dV_ptr.type.element_ty), mask=n_mask[:, None])

    # -------------------------------------------------------------------------
    # 5. v5 Backward Pass 2: Zero-Atomic dQ (Hybrid INT8+FP8 & All-INT8)
    # -------------------------------------------------------------------------
    @triton.autotune(
        configs=[
            triton.Config({"BM": 64}, num_warps=4, num_stages=2),
            triton.Config({"BM": 128}, num_warps=8, num_stages=3),
            triton.Config({"BM": 128}, num_warps=8, num_stages=2),
            triton.Config({"BM": 64}, num_warps=4, num_stages=3),
        ],
        key=["T_BUCKET", "D", "EVEN_T", "PER_ROW_QK", "V_IS_FP8", "GRAD_FP8"],
        prune_configs_by={"early_config_prune": _prune_v5_bwd_configs},
    )
    @triton.jit
    def _sage_attn_v5_bwd_dq_kernel(
        Q_i8_ptr,
        K_i8_ptr,
        V_dp_ptr,
        dO_dp_ptr,
        K_col_ptr,
        Qs_ptr,
        Ks_ptr,
        Vs_ptr,
        dOs_ptr,
        Kcs_ptr,
        Lse_ptr,
        Delta_ptr,
        dQ_ptr,
        T,
        T_BUCKET,
        H,
        sq_b,
        sq_h,
        sq_t,
        sv_b,
        sv_h,
        sv_t,
        sd_b,
        sd_h,
        sd_t,
        so_b,
        so_h,
        so_t,
        D: tl.constexpr,
        BN: tl.constexpr,  # 64 fixed (matches 64-token col-major blocks)
        EVEN_T: tl.constexpr,
        PER_ROW_QK: tl.constexpr,
        V_IS_FP8: tl.constexpr,
        GRAD_FP8: tl.constexpr,
        P_SCALE: tl.constexpr,
        BM: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        pid_b = pid_bh // H
        pid_h = pid_bh % H

        offs_m = pid_m * BM + tl.arange(0, BM)
        offs_d = tl.arange(0, D)
        n_blks = tl.cdiv(T, 64)
        row_base = pid_bh.to(tl.int64) * T
        blk_base = pid_bh.to(tl.int64) * n_blks
        LOG2E: tl.constexpr = 1.4426950408889634
        INV_PS: tl.constexpr = 1.0 / P_SCALE
        INV127: tl.constexpr = 1.0 / 127.0

        q_base = Q_i8_ptr + pid_b.to(tl.int64) * sq_b + pid_h.to(tl.int64) * sq_h
        k_base = K_i8_ptr + pid_b.to(tl.int64) * sq_b + pid_h.to(tl.int64) * sq_h
        v_base = V_dp_ptr + pid_b.to(tl.int64) * sv_b + pid_h.to(tl.int64) * sv_h
        do_base = dO_dp_ptr + pid_b.to(tl.int64) * sd_b + pid_h.to(tl.int64) * sd_h

        if EVEN_T:
            q = tl.load(q_base + offs_m[:, None] * sq_t + offs_d[None, :])
            do = tl.load(do_base + offs_m[:, None] * sd_t + offs_d[None, :])
            dos = tl.load(dOs_ptr + row_base + offs_m).to(tl.float32)
            lse = tl.load(Lse_ptr + row_base + offs_m).to(tl.float32) * LOG2E
            delta = tl.load(Delta_ptr + row_base + offs_m).to(tl.float32)
            if PER_ROW_QK:
                qs = tl.load(Qs_ptr + row_base + offs_m).to(tl.float32)
            else:
                qs = tl.load(Qs_ptr + blk_base + (offs_m // 64)).to(tl.float32)
        else:
            m_mask = offs_m < T
            m_blk = tl.minimum(offs_m // 64, n_blks - 1)
            q = tl.load(q_base + offs_m[:, None] * sq_t + offs_d[None, :], mask=m_mask[:, None], other=0)
            do = tl.load(
                do_base + offs_m[:, None] * sd_t + offs_d[None, :],
                mask=m_mask[:, None],
                other=0.0 if V_IS_FP8 else 0,
            )
            dos = tl.load(dOs_ptr + row_base + offs_m, mask=m_mask, other=0.0).to(tl.float32)
            lse = tl.load(Lse_ptr + row_base + offs_m, mask=m_mask, other=0.0).to(tl.float32) * LOG2E
            delta = tl.load(Delta_ptr + row_base + offs_m, mask=m_mask, other=0.0).to(tl.float32)
            if PER_ROW_QK:
                qs = tl.load(Qs_ptr + row_base + offs_m, mask=m_mask, other=0.0).to(tl.float32)
            else:
                qs = tl.load(Qs_ptr + blk_base + m_blk, mask=m_mask, other=0.0).to(tl.float32)

        dq = tl.zeros((BM, D), dtype=tl.float32)
        num_n = tl.cdiv(T, BN)
        kt_ptrs = k_base + tl.arange(0, BN)[None, :] * sq_t + offs_d[:, None]
        vt_ptrs = v_base + tl.arange(0, BN)[None, :] * sv_t + offs_d[:, None]
        kc_ptrs = K_col_ptr + blk_base * (D * 64) + tl.arange(0, BN)[:, None] + offs_d[None, :] * 64
        if PER_ROW_QK:
            ks_ptrs = Ks_ptr + row_base + tl.arange(0, BN)
        if not V_IS_FP8:
            vs_ptrs = Vs_ptr + row_base + tl.arange(0, BN)

        for nb in range(0, num_n):
            if EVEN_T:
                k_t = tl.load(kt_ptrs)
                v_t = tl.load(vt_ptrs)
                if PER_ROW_QK:
                    ks = tl.load(ks_ptrs).to(tl.float32)
                else:
                    ks = tl.load(Ks_ptr + blk_base + nb).to(tl.float32)
                if V_IS_FP8:
                    vs = tl.load(Vs_ptr + blk_base + nb).to(tl.float32)
                else:
                    vs = tl.load(vs_ptrs).to(tl.float32)
            else:
                offs_n = nb * BN + tl.arange(0, BN)
                n_mask = offs_n < T
                k_t = tl.load(kt_ptrs, mask=n_mask[None, :], other=0)
                v_t = tl.load(vt_ptrs, mask=n_mask[None, :], other=0.0 if V_IS_FP8 else 0)
                if PER_ROW_QK:
                    ks = tl.load(ks_ptrs, mask=n_mask, other=0.0).to(tl.float32)
                else:
                    ks = tl.load(Ks_ptr + blk_base + nb).to(tl.float32)
                if V_IS_FP8:
                    vs = tl.load(Vs_ptr + blk_base + nb).to(tl.float32)
                else:
                    vs = tl.load(vs_ptrs, mask=n_mask, other=0.0).to(tl.float32)

            kcs = tl.load(Kcs_ptr + blk_base + nb).to(tl.float32)

            # 1. S = Q @ K^T (INT8 -> INT32)
            if PER_ROW_QK:
                qk = tl.dot(q, k_t, out_dtype=tl.int32).to(tl.float32) * (qs[:, None] * ks[None, :])
            else:
                qk = tl.dot(q, k_t, out_dtype=tl.int32).to(tl.float32) * (qs[:, None] * ks)
            p = tl.math.exp2(qk - lse[:, None])
            if not EVEN_T:
                p = tl.where(m_mask[:, None] & n_mask[None, :], p, 0.0)

            # 2. dP = dO @ V^T
            if V_IS_FP8:
                dp = tl.dot(do, v_t, out_dtype=tl.float16).to(tl.float32) * (dos[:, None] * vs)
            else:
                dp = tl.dot(do, v_t, out_dtype=tl.int32).to(tl.float32) * (dos[:, None] * vs[None, :])

            ds = p * (dp - delta[:, None])

            # 3. dQ += dS @ K_col
            if GRAD_FP8:
                ds_max = tl.maximum(tl.max(tl.abs(ds)), 1e-30)
                ds_q = (ds * libdevice.fast_dividef(P_SCALE, ds_max)).to(tl.float8e4nv)
                k_c = tl.load(kc_ptrs)
                dq += tl.dot(ds_q, k_c, out_dtype=tl.float16).to(tl.float32) * (ds_max * INV_PS * kcs)
            else:
                ds_max = tl.maximum(tl.max(tl.abs(ds), axis=1), 1e-30)
                ds_q = libdevice.float2int_rn(ds * libdevice.fast_dividef(127.0, ds_max)[:, None]).to(tl.int8)
                k_c = tl.load(kc_ptrs)
                dq += tl.dot(ds_q, k_c, out_dtype=tl.int32).to(tl.float32) * (ds_max * (INV127 * kcs))[:, None]

            kt_ptrs += BN * sq_t
            vt_ptrs += BN * sv_t
            kc_ptrs += D * 64
            if PER_ROW_QK:
                ks_ptrs += BN
            if not V_IS_FP8:
                vs_ptrs += BN

        out_base = pid_b.to(tl.int64) * so_b + pid_h.to(tl.int64) * so_h
        out_offs = out_base + offs_m[:, None].to(tl.int64) * so_t + offs_d[None, :].to(tl.int64)
        if EVEN_T:
            tl.store(dQ_ptr + out_offs, dq.to(dQ_ptr.type.element_ty))
        else:
            tl.store(dQ_ptr + out_offs, dq.to(dQ_ptr.type.element_ty), mask=m_mask[:, None])


# =============================================================================
# Python Wrappers
# =============================================================================


def fused_sage_prep_from_qkv_bf16(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    v_fp8: bool = True,
    sm_scale: Optional[float] = None,
    force_reference: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Quantize contiguous/strided ``[B, H, T, D]`` Q, K, V into SageAttention v4/v5 format.

    Returns ``(q_i8, q_s, k_i8, k_s, v_q, v_s)`` matching ``v4_ops.fused_c_attn_sage_prep``:
    - ``q_i8, k_i8``: ``[B, H, T, D]`` ``int8`` (per-64-token symmetric)
    - ``q_s, k_s``: ``[B, H, ceil(T/64)]`` ``float32`` (``sm_scale * log2(e)`` folded into ``q_s``)
    - ``v_q``: ``[B, H, T, D]`` ``float8_e4m3fn`` (``[-16, 16]``) if ``v_fp8`` on SM89+/ref, else ``float16``
    - ``v_s``: ``[B, H, ceil(T/64)]`` ``float32`` if ``v_q`` is FP8, else ``None``
    """
    B, H, T, D = q.shape
    BLK = 64
    n_blks = (T + BLK - 1) // BLK
    scale = (D ** -0.5) if sm_scale is None else float(sm_scale)
    sm_scale_log2 = scale * _LOG2E
    use_v_fp8 = bool(v_fp8) and (not q.is_cuda or _get_cc(q.device) >= (8, 9))

    if not _should_use_triton(q, force_reference) or D not in (64, 128):
        pad_t = n_blks * BLK - T
        qf = q.float() * sm_scale_log2
        kf = k.float()
        vf = v.float()
        q_pad = F.pad(qf, (0, 0, 0, pad_t)) if pad_t > 0 else qf
        k_pad = F.pad(kf, (0, 0, 0, pad_t)) if pad_t > 0 else kf
        q_s = (q_pad.view(B, H, n_blks, BLK, D).abs().amax(dim=(-2, -1)) / INT8_QMAX).clamp(min=INT8_MIN_SCALE)
        k_s = (k_pad.view(B, H, n_blks, BLK, D).abs().amax(dim=(-2, -1)) / INT8_QMAX).clamp(min=INT8_MIN_SCALE)
        q_i8 = (
            torch.round(q_pad.view(B, H, n_blks, BLK, D) / q_s[..., None, None])
            .clamp(-127, 127)
            .to(torch.int8)
            .view(B, H, n_blks * BLK, D)[:, :, :T, :]
            .contiguous()
        )
        k_i8 = (
            torch.round(k_pad.view(B, H, n_blks, BLK, D) / k_s[..., None, None])
            .clamp(-127, 127)
            .to(torch.int8)
            .view(B, H, n_blks * BLK, D)[:, :, :T, :]
            .contiguous()
        )
        if use_v_fp8:
            v_pad = F.pad(vf, (0, 0, 0, pad_t)) if pad_t > 0 else vf
            v_s = (v_pad.view(B, H, n_blks, BLK, D).abs().amax(dim=(-2, -1)) / 16.0).clamp(min=1e-8)
            v_out = (
                (v_pad.view(B, H, n_blks, BLK, D) / v_s[..., None, None])
                .clamp(-16.0, 16.0)
                .to(torch.float8_e4m3fn)
                .view(B, H, n_blks * BLK, D)[:, :, :T, :]
                .contiguous()
            )
            return q_i8, q_s.contiguous(), k_i8, k_s.contiguous(), v_out, v_s.contiguous()
        return q_i8, q_s.contiguous(), k_i8, k_s.contiguous(), vf.to(torch.float16).contiguous(), None

    q_c = q if q.stride(-1) == 1 else q.contiguous()
    k_c = k if k.stride(-1) == 1 else k.contiguous()
    v_c = v if v.stride(-1) == 1 else v.contiguous()

    q_i8 = torch.empty((B, H, T, D), device=q.device, dtype=torch.int8)
    k_i8 = torch.empty((B, H, T, D), device=q.device, dtype=torch.int8)
    q_s = torch.empty((B, H, n_blks), device=q.device, dtype=torch.float32)
    k_s = torch.empty((B, H, n_blks), device=q.device, dtype=torch.float32)
    if use_v_fp8:
        v_out = torch.empty((B, H, T, D), device=q.device, dtype=torch.float8_e4m3fn)
        v_s: Optional[torch.Tensor] = torch.empty((B, H, n_blks), device=q.device, dtype=torch.float32)
    else:
        v_out = torch.empty((B, H, T, D), device=q.device, dtype=torch.float16)
        v_s = None

    _sage_prep_qkv_bf16_kernel[(n_blks, B * H, 3)](
        q_c,
        k_c,
        v_c,
        q_i8,
        q_s,
        k_i8,
        k_s,
        v_out,
        v_s if v_s is not None else q_s,
        T,
        H,
        float(sm_scale_log2),
        q_c.stride(0),
        q_c.stride(1),
        q_c.stride(2),
        k_c.stride(0),
        k_c.stride(1),
        k_c.stride(2),
        v_c.stride(0),
        v_c.stride(1),
        v_c.stride(2),
        q_i8.stride(0),
        q_i8.stride(1),
        q_i8.stride(2),
        D=D,
        BLK=BLK,
        V_FP8=use_v_fp8,
        num_warps=4,
    )
    return q_i8, q_s, k_i8, k_s, v_out, v_s


def fused_sage_attention_v5_fwd(
    q_i8: torch.Tensor,
    q_s: torch.Tensor,
    k_i8: torch.Tensor,
    k_s: torch.Tensor,
    v: torch.Tensor,
    v_s: Optional[torch.Tensor] = None,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
    save_lse: bool = False,
    out_quant: Optional[str] = None,
    scale_layout: str = "mh",
    out_layout: str = "btd",
    force_reference: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, ...]:
    """SageAttention v5 forward with optional ``save_lse`` and zero-BF16-roundtrip ``out_quant``.

    Args:
        q_i8, k_i8: ``[B, H, T, D]`` ``int8`` (from ``v4_ops.fused_c_attn_sage_prep`` or
            ``fused_sage_prep_from_qkv_bf16``).
        q_s, k_s: ``[B, H, ceil(T/64)]`` or ``[B*H, ceil(T/64)]`` ``float32`` scales
            (``q_s`` includes ``sm_scale * log2(e)``).
        v: ``[B, H, T, D]`` ``float8_e4m3fn`` (when ``v_s`` is given) or ``float16``.
        v_s: Optional ``[B, H, ceil(T/64)]`` or ``[B*H, ceil(T/64)]`` ``float32`` scale for FP8 ``v``.
        out_dtype: Output dtype when ``out_quant is None``.
        save_lse: If ``True``, also return natural log-sum-exp ``lse [B, H, T]`` FP32.
        out_quant: ``None`` | ``"int8"`` | ``"fp8"``. When set, quantizes each head's
            ``[BM, D]`` tile directly in registers (exact Group-128 for ``D=128``) to
            ``q_out [B, T, H*D]`` and per-token per-head scale ``s_out [B*T, H]`` FP32
            (or ``[H, B*T]`` when ``scale_layout="hm"``) with zero BF16 roundtrip.
        scale_layout: ``"mh"`` (``[B*T, H]``, default) or ``"hm"`` (``[H, B*T]``).
        out_layout: ``"btd"`` (``[B, T, H*D]``, default) or ``"bhtd"`` (``[B, H, T, D]``,
            only when ``out_quant is None``).
    """
    if out_quant not in (None, "int8", "fp8"):
        raise ValueError(f"Unsupported out_quant={out_quant!r}; expected None, 'int8', or 'fp8'.")
    if scale_layout not in ("mh", "hm"):
        raise ValueError(f"Unsupported scale_layout={scale_layout!r}; expected 'mh' or 'hm'.")
    if out_layout not in ("btd", "bhtd"):
        raise ValueError(f"Unsupported out_layout={out_layout!r}; expected 'btd' or 'bhtd'.")

    B, H, T, D = q_i8.shape
    BN = 64
    n_blks = (T + BN - 1) // BN
    v_fp8 = v_s is not None
    out_q_mode = 0 if out_quant is None else (1 if out_quant == "int8" else 2)

    if not _should_use_triton(q_i8, force_reference) or D not in (64, 128) or (q_i8.is_cuda and _get_cc(q_i8.device) < (8, 0)):
        idx_blk = torch.arange(T, device=q_i8.device) // BN
        qs_3d = q_s.reshape(B, H, n_blks).float()
        ks_3d = k_s.reshape(B, H, n_blks).float()
        qf = q_i8.float() * qs_3d[:, :, idx_blk].unsqueeze(-1)
        kf = k_i8.float() * ks_3d[:, :, idx_blk].unsqueeze(-1)
        if v_fp8:
            assert v_s is not None
            vs_3d = v_s.reshape(B, H, n_blks).float()
            vf = v.float() * vs_3d[:, :, idx_blk].unsqueeze(-1)
        else:
            vf = v.float()
        logits = torch.matmul(qf, kf.transpose(-2, -1)) * _LN2
        lse = torch.logsumexp(logits, dim=-1)
        p = torch.softmax(logits, dim=-1)
        o_bhtd = torch.matmul(p, vf)  # [B, H, T, D]
        if out_quant is None:
            if out_layout == "bhtd":
                out_t = o_bhtd.contiguous().to(out_dtype)
            else:
                out_t = o_bhtd.transpose(1, 2).contiguous().view(B, T, H * D).to(out_dtype)
            return (out_t, lse) if save_lse else out_t

        o_bthd = o_bhtd.transpose(1, 2).contiguous()  # [B, T, H, D]
        if out_quant == "int8":
            s_bth = (o_bthd.abs().amax(dim=-1) / INT8_QMAX).clamp(min=1e-12)
            q_out = torch.round(o_bthd / s_bth.unsqueeze(-1)).clamp(-127, 127).to(torch.int8).view(B, T, H * D)
        else:
            s_bth = (o_bthd.abs().amax(dim=-1) / FP8_E4M3_MAX).clamp(min=1e-12)
            q_out = (
                (o_bthd / s_bth.unsqueeze(-1))
                .clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)
                .to(torch.float8_e4m3fn)
                .view(B, T, H * D)
            )
        s_mh = s_bth.view(B * T, H)
        s_out = s_mh.contiguous() if scale_layout == "mh" else s_mh.t().contiguous()
        return (q_out, s_out, lse) if save_lse else (q_out, s_out)

    q_c = q_i8 if q_i8.is_contiguous() else q_i8.contiguous()
    k_c = k_i8 if k_i8.is_contiguous() else k_i8.contiguous()
    v_c = v if v.is_contiguous() else v.contiguous()
    qs_c = q_s.reshape(B * H, n_blks).contiguous()
    ks_c = k_s.reshape(B * H, n_blks).contiguous()
    vs_c = v_s.reshape(B * H, n_blks).contiguous() if v_s is not None else ks_c

    if out_quant is None:
        if out_layout == "bhtd":
            out = torch.empty((B, H, T, D), device=q_c.device, dtype=out_dtype)
            so_b, so_t, so_h = out.stride(0), out.stride(2), out.stride(1)
        else:
            out = torch.empty((B, T, H, D), device=q_c.device, dtype=out_dtype)
            so_b, so_t, so_h = out.stride(0), out.stride(1), out.stride(2)
        s_out = qs_c  # dummy pointer when OUT_QUANT_MODE == 0
        ss_m, ss_h = 1, 1
    else:
        q_dt = torch.int8 if out_quant == "int8" else torch.float8_e4m3fn
        out = torch.empty((B, T, H, D), device=q_c.device, dtype=q_dt)
        so_b, so_t, so_h = out.stride(0), out.stride(1), out.stride(2)
        if scale_layout == "mh":
            s_out = torch.empty((B * T, H), device=q_c.device, dtype=torch.float32)
            ss_m, ss_h = s_out.stride(0), s_out.stride(1)
        else:
            s_out = torch.empty((H, B * T), device=q_c.device, dtype=torch.float32)
            ss_m, ss_h = s_out.stride(1), s_out.stride(0)

    lse = torch.empty((B, H, T), device=q_c.device, dtype=torch.float32) if save_lse else qs_c

    t_bkt = _m_bucket(T)
    even_t = (T % BN) == 0
    even_m = (T % 128) == 0
    grid = lambda meta: (triton.cdiv(T, meta["BM"]), B * H)
    _sage_attn_v5_fwd_kernel[grid](
        q_c,
        k_c,
        v_c,
        qs_c,
        ks_c,
        vs_c,
        out,
        s_out,
        lse,
        q_c.stride(0),
        q_c.stride(1),
        q_c.stride(2),
        v_c.stride(0),
        v_c.stride(1),
        v_c.stride(2),
        so_b,
        so_t,
        so_h,
        ss_m,
        ss_h,
        T,
        t_bkt,
        H,
        D=D,
        BN=BN,
        V_FP8=v_fp8,
        EVEN_T=even_t,
        EVEN_M=even_m,
        SAVE_LSE=save_lse,
        OUT_QUANT_MODE=out_q_mode,
    )

    if out_quant is None:
        out_res = out if out_layout == "bhtd" else out.view(B, T, H * D)
        return (out_res, lse) if save_lse else out_res
    q_out_2d = out.view(B, T, H * D)
    return (q_out_2d, s_out, lse) if save_lse else (q_out_2d, s_out)


def _sage_attn_v5_bwd_reference(
    dO: torch.Tensor,
    q: Optional[torch.Tensor],
    k: Optional[torch.Tensor],
    v: Optional[torch.Tensor],
    out: torch.Tensor,
    lse: torch.Tensor,
    *,
    q_i8: Optional[torch.Tensor] = None,
    k_i8: Optional[torch.Tensor] = None,
    v_fp8: Optional[torch.Tensor] = None,
    q_s: Optional[torch.Tensor] = None,
    k_s: Optional[torch.Tensor] = None,
    v_s: Optional[torch.Tensor] = None,
    sm_scale: Optional[float] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, H, T, D = dO.shape
    scale = (D ** -0.5) if sm_scale is None else float(sm_scale)
    out_4d = out.view(B, T, H, D).permute(0, 2, 1, 3) if out.ndim == 3 else out

    if q_i8 is not None and k_i8 is not None and v_fp8 is not None and q_s is not None and k_s is not None:
        n_blks = (T + 63) // 64
        idx_blk = torch.arange(T, device=dO.device) // 64
        qs_3d = q_s.reshape(B, H, n_blks).float()
        ks_3d = k_s.reshape(B, H, n_blks).float()
        # q_s already includes sm_scale * log2(e)
        qf = (q_i8.float() * qs_3d[:, :, idx_blk].unsqueeze(-1)) * (_LN2 / scale)
        kf = k_i8.float() * ks_3d[:, :, idx_blk].unsqueeze(-1)
        if v_s is not None:
            vs_3d = v_s.reshape(B, H, n_blks).float()
            vf = v_fp8.float() * vs_3d[:, :, idx_blk].unsqueeze(-1)
        else:
            vf = v_fp8.float()
    else:
        assert q is not None and k is not None and v is not None
        qf, kf, vf = q.float(), k.float(), v.float()

    dof = dO.float()
    outf = out_4d.float()
    delta = (dof * outf).sum(dim=-1, keepdim=True)
    logits = torch.matmul(qf, kf.transpose(-2, -1)) * scale
    p = torch.exp(logits - lse.float().unsqueeze(-1))
    dp = torch.matmul(dof, vf.transpose(-2, -1))
    ds = p * (dp - delta)
    dq = (torch.matmul(ds, kf) * scale).to(dO.dtype)
    dk = (torch.matmul(ds.transpose(-2, -1), qf) * scale).to(dO.dtype)
    dv = torch.matmul(p.transpose(-2, -1), dof).to(dO.dtype)
    return dq, dk, dv


def fused_sage_attention_v5_bwd(
    dO: torch.Tensor,
    q: Optional[torch.Tensor],
    k: Optional[torch.Tensor],
    v: Optional[torch.Tensor],
    out: torch.Tensor,
    lse: torch.Tensor,
    *,
    q_i8: Optional[torch.Tensor] = None,
    k_i8: Optional[torch.Tensor] = None,
    v_fp8: Optional[torch.Tensor] = None,
    q_s: Optional[torch.Tensor] = None,
    k_s: Optional[torch.Tensor] = None,
    v_s: Optional[torch.Tensor] = None,
    sm_scale: Optional[float] = None,
    use_fp8: bool = True,
    force_reference: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-Triton 2-pass zero-atomic Quantized FlashAttention-2 backward (non-causal).

    Supports both:
      (a) BF16/FP16 ``q, k, v`` inputs (quantized inside the unified preprocess kernel
          alongside ``delta = sum(dO * out, dim=-1)`` and ``dO``), and
      (b) Pre-quantized ``q_i8, k_i8, v_fp8, q_s, k_s, v_s`` directly from
          ``v4_ops.fused_c_attn_sage_prep`` or ``fused_sage_prep_from_qkv_bf16``
          (``q, k, v`` may be ``None`` in this mode).

    Args:
        dO: ``[B, H, T, D]`` output gradient (BF16/FP16/FP32).
        q, k, v: ``[B, H, T, D]`` tensors (or ``None`` when pre-quantized tensors are passed).
        out: ``[B, H, T, D]`` or ``[B, T, H*D]`` forward attention output.
        lse: ``[B, H, T]`` FP32 natural log-sum-exp from forward.
        q_i8, k_i8, v_fp8, q_s, k_s, v_s: Optional pre-quantized forward tensors.
        sm_scale: Softmax scale (default ``D ** -0.5``).
        use_fp8: Enable SM89+ FP8 FP16-accumulate gradient matmuls (auto-falls back to
            All-5 INT8 on SM80/86).
        force_reference: Use exact FP32 PyTorch reference implementation.

    Returns:
        ``(dq, dk, dv)``, each contiguous ``[B, H, T, D]`` with dtype ``dO.dtype``.
    """
    B, H, T, D = dO.shape
    scale = (D ** -0.5) if sm_scale is None else float(sm_scale)
    has_prequant = (
        q_i8 is not None and k_i8 is not None and v_fp8 is not None and q_s is not None and k_s is not None
    )

    if (
        not _should_use_triton(dO, force_reference)
        or D not in (64, 128)
        or (dO.is_cuda and _get_cc(dO.device) < (8, 0))
    ):
        return _sage_attn_v5_bwd_reference(
            dO,
            q,
            k,
            v,
            out,
            lse,
            q_i8=q_i8,
            k_i8=k_i8,
            v_fp8=v_fp8,
            q_s=q_s,
            k_s=k_s,
            v_s=v_s,
            sm_scale=scale,
        )

    cc = _get_cc(dO.device)
    grad_fp8 = bool(use_fp8) and (cc >= (8, 9))
    BLK = 64
    n_blks = (T + BLK - 1) // BLK
    dev = dO.device
    out_4d = out.view(B, T, H, D).permute(0, 2, 1, 3) if out.ndim == 3 else out

    do_c = dO if dO.stride(-1) == 1 else dO.contiguous()
    o_c = out_4d if out_4d.stride(-1) == 1 else out_4d.contiguous()
    lse_c = lse.reshape(B, H, T).contiguous()

    # Scaling constants for FP8 FP16-accum: 64 * P_SCALE * F8_MAX = 64 * 128 * 4 = 32768 < 65504
    F8_MAX: float = 4.0
    P_SCALE: float = 128.0
    col_dtype = torch.float8_e4m3fn if grad_fp8 else torch.int8

    delta = torch.empty((B, H, T), device=dev, dtype=torch.float32)
    do_col = torch.empty((B, H, n_blks, D, BLK), device=dev, dtype=col_dtype)
    q_col = torch.empty((B, H, n_blks, D, BLK), device=dev, dtype=col_dtype)
    k_col = torch.empty((B, H, n_blks, D, BLK), device=dev, dtype=col_dtype)
    do_cs = torch.empty((B, H, n_blks), device=dev, dtype=torch.float32)
    q_cs = torch.empty((B, H, n_blks), device=dev, dtype=torch.float32)
    k_cs = torch.empty((B, H, n_blks), device=dev, dtype=torch.float32)
    do_rs = torch.empty((B, H, T), device=dev, dtype=torch.float32)

    if has_prequant:
        assert q_i8 is not None and k_i8 is not None and v_fp8 is not None and q_s is not None and k_s is not None
        qi_buf = q_i8 if q_i8.is_contiguous() else q_i8.contiguous()
        ki_buf = k_i8 if k_i8.is_contiguous() else k_i8.contiguous()
        qs_buf = q_s.reshape(B, H, n_blks).contiguous()
        ks_buf = k_s.reshape(B, H, n_blks).contiguous()
        v_is_fp8 = (v_fp8.dtype == torch.float8_e4m3fn) and (v_s is not None) and (cc >= (8, 9))

        if v_is_fp8:
            assert v_s is not None
            v_dp_buf = v_fp8 if v_fp8.is_contiguous() else v_fp8.contiguous()
            vs_buf = v_s.reshape(B, H, n_blks).contiguous()
            do_dp_buf = torch.empty((B, H, T, D), device=dev, dtype=torch.float8_e4m3fn)
            grid_z = 3
        else:
            v_in_c = v_fp8 if v_fp8.stride(-1) == 1 else v_fp8.contiguous()
            v_dp_buf = torch.empty((B, H, T, D), device=dev, dtype=torch.int8)
            vs_buf = torch.empty((B, H, T), device=dev, dtype=torch.float32)
            do_dp_buf = torch.empty((B, H, T, D), device=dev, dtype=torch.int8)
            grid_z = 4

        _bwd_v5_prep_mode_b_kernel[(n_blks, B * H, grid_z)](
            do_c,
            o_c,
            qi_buf,
            ki_buf,
            v_fp8 if v_is_fp8 else v_in_c,
            qs_buf,
            ks_buf,
            do_dp_buf,
            do_rs,
            v_dp_buf,
            vs_buf,
            do_col,
            q_col,
            k_col,
            do_cs,
            q_cs,
            k_cs,
            delta,
            T,
            H,
            float(scale),
            do_c.stride(0),
            do_c.stride(1),
            do_c.stride(2),
            o_c.stride(0),
            o_c.stride(1),
            o_c.stride(2),
            qi_buf.stride(0),
            qi_buf.stride(1),
            qi_buf.stride(2),
            v_fp8.stride(0) if v_is_fp8 else v_in_c.stride(0),
            v_fp8.stride(1) if v_is_fp8 else v_in_c.stride(1),
            v_fp8.stride(2) if v_is_fp8 else v_in_c.stride(2),
            do_dp_buf.stride(0),
            do_dp_buf.stride(1),
            do_dp_buf.stride(2),
            D=D,
            BLK=BLK,
            V_IS_FP8=v_is_fp8,
            COL_IS_FP8=grad_fp8,
            F8_MAX=F8_MAX,
            num_warps=4,
        )
        per_row_qk = False
    else:
        assert q is not None and k is not None and v is not None
        q_c = q if q.stride(-1) == 1 else q.contiguous()
        k_c = k if k.stride(-1) == 1 else k.contiguous()
        v_c = v if v.stride(-1) == 1 else v.contiguous()

        qi_buf = torch.empty((B, H, T, D), device=dev, dtype=torch.int8)
        ki_buf = torch.empty((B, H, T, D), device=dev, dtype=torch.int8)
        v_dp_buf = torch.empty((B, H, T, D), device=dev, dtype=torch.int8)
        do_dp_buf = torch.empty((B, H, T, D), device=dev, dtype=torch.int8)
        qs_buf = torch.empty((B, H, T), device=dev, dtype=torch.float32)
        ks_buf = torch.empty((B, H, T), device=dev, dtype=torch.float32)
        vs_buf = torch.empty((B, H, T), device=dev, dtype=torch.float32)

        _bwd_v5_prep_mode_a_kernel[(n_blks, B * H, 4)](
            do_c,
            o_c,
            q_c,
            k_c,
            v_c,
            do_dp_buf,
            qi_buf,
            ki_buf,
            v_dp_buf,
            do_col,
            q_col,
            k_col,
            do_rs,
            qs_buf,
            ks_buf,
            vs_buf,
            do_cs,
            q_cs,
            k_cs,
            delta,
            T,
            H,
            float(scale),
            float(scale * _LOG2E),
            do_c.stride(0),
            do_c.stride(1),
            do_c.stride(2),
            o_c.stride(0),
            o_c.stride(1),
            o_c.stride(2),
            q_c.stride(0),
            q_c.stride(1),
            q_c.stride(2),
            k_c.stride(0),
            k_c.stride(1),
            k_c.stride(2),
            v_c.stride(0),
            v_c.stride(1),
            v_c.stride(2),
            qi_buf.stride(0),
            qi_buf.stride(1),
            qi_buf.stride(2),
            D=D,
            BLK=BLK,
            COL_IS_FP8=grad_fp8,
            F8_MAX=F8_MAX,
            num_warps=4,
        )
        per_row_qk = True
        v_is_fp8 = False

    dq = torch.empty((B, H, T, D), device=dev, dtype=dO.dtype)
    dk = torch.empty((B, H, T, D), device=dev, dtype=dO.dtype)
    dv = torch.empty((B, H, T, D), device=dev, dtype=dO.dtype)

    t_bkt = _m_bucket(T)
    even_t = (T % 128) == 0

    grid_dkdv = lambda meta: (triton.cdiv(T, meta["BN"]), B * H)
    _sage_attn_v5_bwd_dkdv_kernel[grid_dkdv](
        qi_buf,
        ki_buf,
        v_dp_buf,
        do_dp_buf,
        q_col,
        do_col,
        qs_buf,
        ks_buf,
        vs_buf,
        do_rs,
        q_cs,
        do_cs,
        lse_c,
        delta,
        dk,
        dv,
        T,
        t_bkt,
        H,
        qi_buf.stride(0),
        qi_buf.stride(1),
        qi_buf.stride(2),
        v_dp_buf.stride(0),
        v_dp_buf.stride(1),
        v_dp_buf.stride(2),
        do_dp_buf.stride(0),
        do_dp_buf.stride(1),
        do_dp_buf.stride(2),
        dk.stride(0),
        dk.stride(1),
        dk.stride(2),
        D=D,
        BM=BLK,
        EVEN_T=even_t,
        PER_ROW_QK=per_row_qk,
        V_IS_FP8=v_is_fp8,
        GRAD_FP8=grad_fp8,
        P_SCALE=P_SCALE,
    )

    grid_dq = lambda meta: (triton.cdiv(T, meta["BM"]), B * H)
    _sage_attn_v5_bwd_dq_kernel[grid_dq](
        qi_buf,
        ki_buf,
        v_dp_buf,
        do_dp_buf,
        k_col,
        qs_buf,
        ks_buf,
        vs_buf,
        do_rs,
        k_cs,
        lse_c,
        delta,
        dq,
        T,
        t_bkt,
        H,
        qi_buf.stride(0),
        qi_buf.stride(1),
        qi_buf.stride(2),
        v_dp_buf.stride(0),
        v_dp_buf.stride(1),
        v_dp_buf.stride(2),
        do_dp_buf.stride(0),
        do_dp_buf.stride(1),
        do_dp_buf.stride(2),
        dq.stride(0),
        dq.stride(1),
        dq.stride(2),
        D=D,
        BN=BLK,
        EVEN_T=even_t,
        PER_ROW_QK=per_row_qk,
        V_IS_FP8=v_is_fp8,
        GRAD_FP8=grad_fp8,
        P_SCALE=P_SCALE,
    )

    return dq, dk, dv
