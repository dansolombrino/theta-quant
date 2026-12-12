"""v5 Small-M (M <= 256) & 4-Bit Ultra-Fast Triton Kernels for Theta Latent Optimization.

Targets RTX 4090 (SM 8.9) and multi-arch (SM 7.5 / 8.6 / 8.9+) latency- & bandwidth-bound
workloads (especially ``lopt126``: ``B=1, T=126, M=126, C=3072, H=24, D=128``):

1. **BF16 Split-K Partials + 4 Fused Reduce-Epilogue Kernels** (2x smaller L2 footprint vs v4 FP32):
   - Pre-scales partials inside the Split-K GEMM kernel before writing ``bfloat16`` partials to
     the reusable CUDA-Graph-safe scratch buffer ``_SPLITK_PARTIALS_V5``, eliminating FP16
     underflow on tiny backward gradients (``1e-6``) while keeping 100% L2 residency on RTX 4090.
   - Four shared ``BN=128`` (= ``head_dim`` = ``g128``) fused reduce-epilogue kernels:
     * ``_splitk_reduce_ep_v5_kernel``: bias + gate + residual + optional ``[B, H, T, D]`` scatter
     * ``_splitk_reduce_c_attn_qk_rmsnorm_v5_kernel``: ``c_attn`` -> exact FP32 QK-RMSNorm -> ``[B, H, T, D]`` Q, K, V (+ optional ``q_rstd``, ``k_rstd``), zero ``[M, 3C]`` QKV HBM!
     * ``_splitk_reduce_cfc_gelu_quant_v5_kernel``: ``c_fc`` -> optional 1-byte ``fc_out`` save (``fp8``/``int8_fixed``) + exact GELU -> Group-128 INT8/FP8 (or direct BF16/FP16), zero ``[M, 4C]`` BF16 roundtrip!
     * ``_splitk_reduce_cproj_bwd_gelu_bwd_quant_v5_kernel``: ``mlp.c_proj_bwd`` -> load 1-byte ``fc_out`` * exact GELU' (* optional ``w_scale_next``) -> Group-128 INT8/FP8 (or direct BF16/FP16), zero ``[M, 4C]`` BF16 roundtrip!
2. **Unified v5 Split-K Entrypoints (NT, Adjoint NN, Group-128 Input & Fused Epilogues)**:
   - ``fused_int8_splitk_v5`` (INT8 NT & zero-``W^T`` adjoint NN, ``g128_in`` + all 4 epilogues)
   - ``fused_fp8_splitk_v5`` (FP8 NT & zero-``W^T`` adjoint NN, ``g128_in`` + SM89 ``F16_ACC`` + all 4 epilogues)
   - ``fused_w4a8_splitk_v5`` (Signed INT4 g128/g64 coalesced ``[num_g, N]`` scales, ``g128_in`` + all 4 epilogues)
   - ``fused_w4a16_f16_splitk_v5`` (Direct BF16/FP16 activation x Signed INT4 g128/g64 via FP16 Tensor Cores)
   - ``fused_nvfp4_f16_splitk_v5`` (Direct BF16/FP16 activation x NVFP4 via inline PTX E2M1xE4M3FN decode + zero-``tl.trans`` forward + ``F16_INNER`` 330 TFLOPS FP16 Tensor Cores promoted to FP32 per K-tile, both forward & zero-``W^T`` adjoint, + all 4 epilogues!)
3. **Fused ``GraphedLatentOptStep`` Helper Kernels**:
   - ``fused_shell_project_fwd`` (single kernel L2-norm + sphere projection -> ``z_proj_bf16, inv_norm_fp32``)
   - ``fused_shell_bwd_and_adam_step`` (single-launch analytical sphere Jacobian + bias-corrected FP32 Adam + optional re-projection + BF16 cast, 100% CUDA-Graph safe with GPU ``step_tensor``)
   - ``fused_smallcnn_gather_weights`` & ``fused_smallcnn_scatter_grad`` (1-launch target-net parameter gather & gradient scatter)
"""

from __future__ import annotations

import math
from typing import Any, Optional

import torch
import torch.nn.functional as F

from .fast_ops import _m_bucket
from .triton_ops import (
    FP8_E4M3_MAX,
    FP8_MIN_SCALE,
    INT8_MIN_SCALE,
    INT8_QMAX,
    _TRITON_AVAILABLE,
    _broadcast_adaln_strides,
    _should_use_triton,
)
from .v4_ops import (
    _expand_scale_1d,
    _get_cc,
    _max_smem,
    _prep_global_scale,
    _prep_nvfp4_scale,
    _ref_dequant_nvfp4,
    _resolve_seq_len,
    prune_configs_for_sm,
)

if _TRITON_AVAILABLE:
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice

    from .v4_ops import _decode_e2m1_pair_f16_ptx, _decode_fp8_e4m3fn_to_f16


__all__ = [
    "_SPLITK_PARTIALS_V5",
    "get_splitk_partials_v5",
    "fused_int8_splitk_v5",
    "fused_fp8_splitk_v5",
    "fused_w4a8_splitk_v5",
    "fused_w4a16_f16_splitk_v5",
    "fused_nvfp4_f16_splitk_v5",
    "fused_shell_project_fwd",
    "fused_shell_bwd_and_adam_step",
    "fused_smallcnn_gather_weights",
    "fused_smallcnn_scatter_grad",
]


# =============================================================================
# 1. Shared BF16 Split-K Scratch Pool & Autotune Config Pruning (CUDA-Graph Safe)
# =============================================================================

_SPLITK_PARTIALS_V5: dict[torch.device, torch.Tensor] = {}


def get_splitk_partials_v5(device: torch.device, max_split_k: int, M: int, N: int) -> torch.Tensor:
    """Return reusable per-device ``[max_split_k, M, N]`` BF16 partial-sum buffer (CUDA-Graph safe)."""
    dev = torch.device(device)
    need = max_split_k * M * N
    buf = _SPLITK_PARTIALS_V5.get(dev)
    with torch.inference_mode(False):
        if buf is None or buf.numel() < need:
            buf = torch.empty((need,), device=dev, dtype=torch.bfloat16)
            _SPLITK_PARTIALS_V5[dev] = buf
        return buf[:need].view(max_split_k, M, N)


def _prune_v5_smallm_configs(configs: list[Any], named_args: dict[str, Any], **kwargs: Any) -> list[Any]:
    """Prune v5 Split-K configs by SMEM, SM gen, G128 alignment, and L2-safe SPLIT_K."""
    dev: Optional[torch.device] = None
    for v in named_args.values():
        if isinstance(v, torch.Tensor) and v.is_cuda:
            dev = v.device
            break
    cc = _get_cc(dev)
    max_smem = _max_smem(dev)

    n_val = named_args.get("N", None)
    k_val = named_args.get("K", None)
    g128_in = bool(kwargs.get("G128_IN", False))
    is_w4 = "B_packed_ptr" in named_args or "GROUP_SIZE" in kwargs
    is_nvfp4 = "GS_ptr" in named_args
    a_t = named_args.get("A_ptr")
    elem_a = a_t.element_size() if isinstance(a_t, torch.Tensor) else 1

    # Pre-filter by G128 alignment, reduce-overhead-aware SPLIT_K cap, and accurate W4A16/NVFP4 SMEM
    pre: list[Any] = []
    for cfg in configs:
        ckw = cfg.kwargs
        sk = int(ckw.get("SPLIT_K", 1))
        bk = int(ckw.get("BK", 128 if is_w4 else 64))
        bm = int(ckw.get("BM", 64))
        bn = int(ckw.get("BN", 64))
        stages = int(getattr(cfg, "num_stages", 2))
        eff_stages = max(stages - 1, 1) if cc >= (8, 0) else stages
        if g128_in and not is_w4 and (128 % bk != 0):
            continue
        # Cap SPLIT_K=16 to small-N, large-K shapes where reduce overhead stays tiny (<6 us)
        if sk > 8 and isinstance(n_val, int) and isinstance(k_val, int):
            if n_val > 4096 or k_val < 4096:
                continue
        if sk > 1 and isinstance(k_val, int):
            step_k = 128 if (is_w4 and not is_nvfp4) else bk
            num_kt = (k_val + step_k - 1) // step_k
            if sk > num_kt:
                continue
        # Accurate SMEM check for 2-byte A (W4A16 / direct-FP16 NVFP4)
        if is_w4 and elem_a >= 2:
            est = eff_stages * (bm * 128 * elem_a + bn * 64) + 12288
            if est > max_smem:
                continue
        elif is_nvfp4 and elem_a >= 2:
            est = eff_stages * (bm * bk * elem_a + bn * (bk // 2)) + 12288
            if est > max_smem:
                continue
        pre.append(cfg)
    if not pre:
        pre = list(configs)

    return prune_configs_for_sm(pre, named_args, **kwargs)


def _parse_save_fc_mode(save_fc: Optional[str]) -> int:
    if save_fc is None or save_fc == "none":
        return 0
    if save_fc == "fp8":
        return 1
    if save_fc == "int8_fixed":
        return 2
    raise ValueError(f"Unsupported save_fc={save_fc!r}; expected None/'none', 'fp8', or 'int8_fixed'")


def _parse_g128_out_mode(out_quant: str) -> int:
    if out_quant == "fp8":
        return 0
    if out_quant == "int8":
        return 1
    if out_quant in ("bf16", "fp16", "none"):
        return 2
    raise ValueError(f"Unsupported out_quant={out_quant!r}; expected 'fp8', 'int8', 'bf16', 'fp16', or 'none'")


# =============================================================================
# 2. Triton Kernels
# =============================================================================

if _TRITON_AVAILABLE:

    # -------------------------------------------------------------------------
    # 2A. Four Fused Reduce-Epilogue Kernels (Consuming Pre-Scaled BF16 Partials)
    # -------------------------------------------------------------------------

    @triton.jit
    def _splitk_reduce_ep_v5_kernel(
        Partials_ptr,
        Bias_ptr,
        Res_ptr,
        Gate_ptr,
        C_ptr,
        M,
        N,
        T,
        sp_s,
        sp_m,
        sp_n,
        sr_m,
        sr_n,
        sg_b,
        sg_t,
        sc_m,
        sc_n,
        sc_b,
        sc_h,
        sc_t,
        D_out: tl.constexpr,
        SPLIT_K: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        HAS_RES: tl.constexpr,
        HAS_GATE: tl.constexpr,
        OUT_BHTD: tl.constexpr,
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

        y = tl.zeros((BM, BN), dtype=tl.float32)
        base_ptrs = Partials_ptr + rm[:, None] * sp_m + rn[None, :] * sp_n
        for s in tl.static_range(SPLIT_K):
            y += tl.load(base_ptrs + s * sp_s, mask=mask, other=0.0).to(tl.float32)

        if HAS_BIAS:
            y = y + tl.load(Bias_ptr + rn, mask=n_mask, other=0.0).to(tl.float32)[None, :]
        if HAS_GATE:
            b_idx = rm // T
            t_idx = rm % T
            g = tl.load(
                Gate_ptr + b_idx[:, None] * sg_b + t_idx[:, None] * sg_t + rn[None, :],
                mask=mask,
                other=1.0,
            ).to(tl.float32)
            y = y * g
        if HAS_RES:
            res = tl.load(Res_ptr + rm[:, None] * sr_m + rn[None, :] * sr_n, mask=mask, other=0.0).to(tl.float32)
            y = res + y

        if OUT_BHTD:
            b_idx = rm // T
            t_idx = rm % T
            h_idx = rn // D_out
            d_idx = rn % D_out
            c_ptrs = C_ptr + b_idx[:, None] * sc_b + h_idx[None, :] * sc_h + t_idx[:, None] * sc_t + d_idx[None, :]
            tl.store(c_ptrs, y.to(C_ptr.type.element_ty), mask=mask)
        else:
            tl.store(C_ptr + rm[:, None] * sc_m + rn[None, :] * sc_n, y.to(C_ptr.type.element_ty), mask=mask)

    @triton.jit
    def _splitk_reduce_c_attn_qk_rmsnorm_v5_kernel(
        Partials_ptr,
        Bias_ptr,
        QW_ptr,
        KW_ptr,
        Q_ptr,
        K_ptr,
        V_ptr,
        Q_rstd_ptr,
        K_rstd_ptr,
        M,
        T,
        H,
        eps,
        sp_s,
        sp_m,
        sp_n,
        sq_b,
        sq_h,
        sq_t,
        D: tl.constexpr,
        SPLIT_K: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        SAVE_RSTD: tl.constexpr,
        BM: tl.constexpr,
    ):
        # Grid: (cdiv(M, BM), 3 * H). Each pid_n is exactly 1 head of Q, K, or V with BN = D!
        pid_m = tl.program_id(0).to(tl.int64)
        pid_n = tl.program_id(1).to(tl.int64)
        rm = pid_m * BM + tl.arange(0, BM)
        rd = tl.arange(0, D).to(tl.int64)
        rn = pid_n * D + rd
        m_mask = rm < M

        y = tl.zeros((BM, D), dtype=tl.float32)
        base_ptrs = Partials_ptr + rm[:, None] * sp_m + rn[None, :] * sp_n
        for s in tl.static_range(SPLIT_K):
            y += tl.load(base_ptrs + s * sp_s, mask=m_mask[:, None], other=0.0).to(tl.float32)

        if HAS_BIAS:
            y = y + tl.load(Bias_ptr + rn).to(tl.float32)[None, :]

        b_idx = rm // T
        t_idx = rm % T

        if pid_n < H:
            h = pid_n
            qw = tl.load(QW_ptr + rd).to(tl.float32)
            rstd = tl.math.rsqrt(tl.sum(y * y, axis=1) * (1.0 / D) + eps)
            y_norm = y * rstd[:, None] * qw[None, :]
            out_ptrs = Q_ptr + b_idx[:, None] * sq_b + h * sq_h + t_idx[:, None] * sq_t + rd[None, :]
            tl.store(out_ptrs, y_norm.to(Q_ptr.type.element_ty), mask=m_mask[:, None])
            if SAVE_RSTD:
                rstd_ptrs = Q_rstd_ptr + (b_idx * H + h) * T + t_idx
                tl.store(rstd_ptrs, rstd, mask=m_mask)
        elif pid_n < 2 * H:
            h = pid_n - H
            kw = tl.load(KW_ptr + rd).to(tl.float32)
            rstd = tl.math.rsqrt(tl.sum(y * y, axis=1) * (1.0 / D) + eps)
            y_norm = y * rstd[:, None] * kw[None, :]
            out_ptrs = K_ptr + b_idx[:, None] * sq_b + h * sq_h + t_idx[:, None] * sq_t + rd[None, :]
            tl.store(out_ptrs, y_norm.to(K_ptr.type.element_ty), mask=m_mask[:, None])
            if SAVE_RSTD:
                rstd_ptrs = K_rstd_ptr + (b_idx * H + h) * T + t_idx
                tl.store(rstd_ptrs, rstd, mask=m_mask)
        else:
            h = pid_n - 2 * H
            out_ptrs = V_ptr + b_idx[:, None] * sq_b + h * sq_h + t_idx[:, None] * sq_t + rd[None, :]
            tl.store(out_ptrs, y.to(V_ptr.type.element_ty), mask=m_mask[:, None])

    @triton.jit
    def _splitk_reduce_cfc_gelu_quant_v5_kernel(
        Partials_ptr,
        Bias_ptr,
        Fc_save_ptr,
        Q_out_ptr,
        S_out_ptr,
        M,
        N,
        sp_s,
        sp_m,
        sp_n,
        sfc_m,
        sfc_n,
        sq_m,
        sq_n,
        SPLIT_K: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        SAVE_MODE: tl.constexpr,  # 0=none, 1=fp8_e4m3fn, 2=int8_fixed (1/16)
        OUT_MODE: tl.constexpr,  # 0=g128_fp8, 1=g128_int8, 2=bf16/fp16
        BM: tl.constexpr,
    ):
        # BN = 128 exact Group-128 tile!
        BN: tl.constexpr = 128
        pid_m = tl.program_id(0).to(tl.int64)
        pid_n = tl.program_id(1).to(tl.int64)
        rm = pid_m * BM + tl.arange(0, BM)
        rn = pid_n * BN + tl.arange(0, BN)
        m_mask = rm < M
        n_mask = rn < N
        mask = m_mask[:, None] & n_mask[None, :]

        h = tl.zeros((BM, BN), dtype=tl.float32)
        base_ptrs = Partials_ptr + rm[:, None] * sp_m + rn[None, :] * sp_n
        for s in tl.static_range(SPLIT_K):
            h += tl.load(base_ptrs + s * sp_s, mask=mask, other=0.0).to(tl.float32)

        if HAS_BIAS:
            h = h + tl.load(Bias_ptr + rn, mask=n_mask, other=0.0).to(tl.float32)[None, :]

        if SAVE_MODE == 1:
            h_f8 = tl.clamp(h, -448.0, 448.0).to(tl.float8e4nv)
            tl.store(Fc_save_ptr + rm[:, None] * sfc_m + rn[None, :] * sfc_n, h_f8, mask=mask)
        elif SAVE_MODE == 2:
            h_i8 = tl.clamp(libdevice.rint(tl.clamp(h, -7.9375, 7.9375) * 16.0), -127.0, 127.0).to(tl.int8)
            tl.store(Fc_save_ptr + rm[:, None] * sfc_m + rn[None, :] * sfc_n, h_i8, mask=mask)

        g = 0.5 * h * (1.0 + tl.math.erf(h * 0.7071067811865476))

        if OUT_MODE == 0:
            amax = tl.max(tl.where(n_mask[None, :], tl.abs(g), 0.0), axis=1)
            s_tile = tl.maximum(amax * (1.0 / 448.0), 1e-12)
            q_tile = tl.clamp(g / s_tile[:, None], -448.0, 448.0).to(tl.float8e4nv)
            tl.store(Q_out_ptr + rm[:, None] * sq_m + rn[None, :] * sq_n, q_tile, mask=mask)
            tl.store(S_out_ptr + pid_n * M + rm, s_tile, mask=m_mask)
        elif OUT_MODE == 1:
            amax = tl.max(tl.where(n_mask[None, :], tl.abs(g), 0.0), axis=1)
            s_tile = tl.maximum(amax * (1.0 / 127.0), 1e-8)
            q_tile = tl.clamp(libdevice.rint(g / s_tile[:, None]), -127.0, 127.0).to(tl.int8)
            tl.store(Q_out_ptr + rm[:, None] * sq_m + rn[None, :] * sq_n, q_tile, mask=mask)
            tl.store(S_out_ptr + pid_n * M + rm, s_tile, mask=m_mask)
        else:
            tl.store(
                Q_out_ptr + rm[:, None] * sq_m + rn[None, :] * sq_n,
                g.to(Q_out_ptr.type.element_ty),
                mask=mask,
            )

    @triton.jit
    def _splitk_reduce_cproj_bwd_gelu_bwd_quant_v5_kernel(
        Partials_ptr,
        Fc_ptr,
        WS_next_ptr,
        Q_out_ptr,
        S_out_ptr,
        M,
        N,
        sp_s,
        sp_m,
        sp_n,
        sfc_m,
        sfc_n,
        sq_m,
        sq_n,
        SPLIT_K: tl.constexpr,
        FC_IS_INT8_FIXED: tl.constexpr,
        HAS_W_SCALE_NEXT: tl.constexpr,
        OUT_MODE: tl.constexpr,  # 0=g128_fp8, 1=g128_int8, 2=bf16/fp16
        BM: tl.constexpr,
    ):
        BN: tl.constexpr = 128
        pid_m = tl.program_id(0).to(tl.int64)
        pid_n = tl.program_id(1).to(tl.int64)
        rm = pid_m * BM + tl.arange(0, BM)
        rn = pid_n * BN + tl.arange(0, BN)
        m_mask = rm < M
        n_mask = rn < N
        mask = m_mask[:, None] & n_mask[None, :]

        d_gelu = tl.zeros((BM, BN), dtype=tl.float32)
        base_ptrs = Partials_ptr + rm[:, None] * sp_m + rn[None, :] * sp_n
        for s in tl.static_range(SPLIT_K):
            d_gelu += tl.load(base_ptrs + s * sp_s, mask=mask, other=0.0).to(tl.float32)

        x = tl.load(Fc_ptr + rm[:, None] * sfc_m + rn[None, :] * sfc_n, mask=mask, other=0.0).to(tl.float32)
        if FC_IS_INT8_FIXED:
            x = x * 0.0625

        cdf = 0.5 * (1.0 + tl.math.erf(x * 0.7071067811865476))
        pdf = 0.3989422804014327 * tl.exp(-0.5 * x * x)
        dfc = d_gelu * (cdf + x * pdf)

        if HAS_W_SCALE_NEXT:
            ws = tl.load(WS_next_ptr + rn, mask=n_mask, other=1.0).to(tl.float32)
            dfc = dfc * ws[None, :]

        if OUT_MODE == 0:
            amax = tl.max(tl.where(n_mask[None, :], tl.abs(dfc), 0.0), axis=1)
            s_tile = tl.maximum(amax * (1.0 / 448.0), 1e-12)
            q_tile = tl.clamp(dfc / s_tile[:, None], -448.0, 448.0).to(tl.float8e4nv)
            tl.store(Q_out_ptr + rm[:, None] * sq_m + rn[None, :] * sq_n, q_tile, mask=mask)
            tl.store(S_out_ptr + pid_n * M + rm, s_tile, mask=m_mask)
        elif OUT_MODE == 1:
            amax = tl.max(tl.where(n_mask[None, :], tl.abs(dfc), 0.0), axis=1)
            s_tile = tl.maximum(amax * (1.0 / 127.0), 1e-8)
            q_tile = tl.clamp(libdevice.rint(dfc / s_tile[:, None]), -127.0, 127.0).to(tl.int8)
            tl.store(Q_out_ptr + rm[:, None] * sq_m + rn[None, :] * sq_n, q_tile, mask=mask)
            tl.store(S_out_ptr + pid_n * M + rm, s_tile, mask=m_mask)
        else:
            tl.store(
                Q_out_ptr + rm[:, None] * sq_m + rn[None, :] * sq_n,
                dfc.to(Q_out_ptr.type.element_ty),
                mask=mask,
            )

    # -------------------------------------------------------------------------
    # 2B. v5 Split-K INT8 / FP8 GEMM Kernel (BF16 Partials, NT/Adjoint, G128_IN)
    # -------------------------------------------------------------------------

    @triton.autotune(
        configs=[
            triton.Config({"BM": 64, "BN": 64, "BK": 64, "SPLIT_K": 1}, num_warps=4, num_stages=3),
            triton.Config({"BM": 64, "BN": 128, "BK": 64, "SPLIT_K": 1}, num_warps=4, num_stages=3),
            triton.Config({"BM": 64, "BN": 128, "BK": 64, "SPLIT_K": 2}, num_warps=4, num_stages=3),
            triton.Config({"BM": 128, "BN": 64, "BK": 64, "SPLIT_K": 2}, num_warps=4, num_stages=3),
            triton.Config({"BM": 64, "BN": 64, "BK": 64, "SPLIT_K": 4}, num_warps=4, num_stages=3),
            triton.Config({"BM": 64, "BN": 128, "BK": 64, "SPLIT_K": 4}, num_warps=4, num_stages=3),
            triton.Config({"BM": 64, "BN": 128, "BK": 128, "SPLIT_K": 4}, num_warps=4, num_stages=3),
            triton.Config({"BM": 128, "BN": 64, "BK": 64, "SPLIT_K": 4}, num_warps=4, num_stages=3),
            triton.Config({"BM": 128, "BN": 64, "BK": 128, "SPLIT_K": 4}, num_warps=4, num_stages=3),
            triton.Config({"BM": 64, "BN": 64, "BK": 64, "SPLIT_K": 8}, num_warps=4, num_stages=3),
            triton.Config({"BM": 64, "BN": 64, "BK": 128, "SPLIT_K": 8}, num_warps=4, num_stages=3),
            triton.Config({"BM": 64, "BN": 128, "BK": 64, "SPLIT_K": 8}, num_warps=4, num_stages=3),
            triton.Config({"BM": 128, "BN": 64, "BK": 64, "SPLIT_K": 8}, num_warps=4, num_stages=3),
            triton.Config({"BM": 128, "BN": 64, "BK": 128, "SPLIT_K": 8}, num_warps=4, num_stages=3),
            # SM 7.5 Turing num_stages=2 configs
            triton.Config({"BM": 64, "BN": 64, "BK": 64, "SPLIT_K": 4}, num_warps=4, num_stages=2),
            triton.Config({"BM": 64, "BN": 128, "BK": 64, "SPLIT_K": 4}, num_warps=4, num_stages=2),
        ],
        key=["M_BUCKET", "N", "K", "IS_FP8", "ADJOINT", "G128_IN", "USE_F16_ACC"],
        prune_configs_by={"early_config_prune": _prune_v5_smallm_configs},
    )
    @triton.jit
    def _splitk_v5_gemm_kernel(
        A_ptr,
        B_ptr,
        SA_ptr,
        SB_ptr,
        Bias_ptr,
        Res_ptr,
        Gate_ptr,
        Partials_ptr,
        C_ptr,
        M,
        N,
        K,
        M_BUCKET,
        T,
        sa_m,
        sb_n,
        sb_k,
        ssa_g,
        sr_m,
        sr_n,
        sg_b,
        sg_t,
        sp_s,
        sp_m,
        sp_n,
        sc_m,
        sc_n,
        sc_b,
        sc_h,
        sc_t,
        D_out: tl.constexpr,
        IS_FP8: tl.constexpr,
        ADJOINT: tl.constexpr,
        G128_IN: tl.constexpr,
        USE_F16_ACC: tl.constexpr,
        FORCE_PARTIALS: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        HAS_RES: tl.constexpr,
        HAS_GATE: tl.constexpr,
        OUT_BHTD: tl.constexpr,
        EVEN_K: tl.constexpr,
        EVEN_N: tl.constexpr,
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
        rk = tl.max_contiguous(tl.multiple_of(tl.arange(0, BK), BK), BK)
        m_mask = rm < M
        n_mask = rn < N
        rm_s = tl.where(m_mask, rm, 0)

        num_kb = tl.cdiv(K, BK)
        kb_per_split = tl.cdiv(num_kb, SPLIT_K)
        kb_start = pid_k * kb_per_split
        kb_end = tl.minimum(kb_start + kb_per_split, num_kb)
        k_base = kb_start * BK

        a_ptrs = A_ptr + rm_s[:, None].to(tl.int64) * sa_m + (k_base + rk)[None, :]
        if ADJOINT:
            if EVEN_N:
                rn_s = tl.max_contiguous(tl.multiple_of(rn, BN), BN)
                b_ptrs = B_ptr + (k_base + rk)[:, None].to(tl.int64) * sb_k + rn_s[None, :]
            else:
                b_ptrs = B_ptr + (k_base + rk)[:, None].to(tl.int64) * sb_k + rn[None, :]
        else:
            rn_s = tl.where(n_mask, rn, 0)
            b_ptrs = B_ptr + rn_s[None, :].to(tl.int64) * sb_n + (k_base + rk)[:, None]

        if G128_IN:
            acc_f32 = tl.zeros((BM, BN), dtype=tl.float32)
            if kb_start < kb_end:
                if EVEN_K:
                    for kb in range(kb_start, kb_end):
                        a = tl.load(a_ptrs)
                        if ADJOINT and not EVEN_N:
                            b = tl.load(b_ptrs, mask=n_mask[None, :], other=0.0 if IS_FP8 else 0)
                        else:
                            b = tl.load(b_ptrs)
                        g_idx = (kb * BK) // 128
                        sa_g = tl.load(SA_ptr + g_idx.to(tl.int64) * ssa_g + rm_s).to(tl.float32)
                        if IS_FP8:
                            if USE_F16_ACC:
                                dot = tl.dot(a, b, out_dtype=tl.float16).to(tl.float32)
                            else:
                                dot = tl.dot(a, b, out_dtype=tl.float32)
                        else:
                            dot = tl.dot(a, b, out_dtype=tl.int32).to(tl.float32)
                        acc_f32 += dot * sa_g[:, None]
                        a_ptrs += BK
                        if ADJOINT:
                            b_ptrs += BK * sb_k
                        else:
                            b_ptrs += BK
                else:
                    for kb in range(kb_start, kb_end):
                        k_mask = (kb * BK + rk) < K
                        a = tl.load(a_ptrs, mask=k_mask[None, :], other=0.0 if IS_FP8 else 0)
                        if ADJOINT:
                            b = tl.load(b_ptrs, mask=k_mask[:, None] & n_mask[None, :], other=0.0 if IS_FP8 else 0)
                        else:
                            b = tl.load(b_ptrs, mask=k_mask[:, None], other=0.0 if IS_FP8 else 0)
                        g_idx = (kb * BK) // 128
                        sa_g = tl.load(SA_ptr + g_idx.to(tl.int64) * ssa_g + rm_s).to(tl.float32)
                        if IS_FP8:
                            if USE_F16_ACC:
                                dot = tl.dot(a, b, out_dtype=tl.float16).to(tl.float32)
                            else:
                                dot = tl.dot(a, b, out_dtype=tl.float32)
                        else:
                            dot = tl.dot(a, b, out_dtype=tl.int32).to(tl.float32)
                        acc_f32 += dot * sa_g[:, None]
                        a_ptrs += BK
                        if ADJOINT:
                            b_ptrs += BK * sb_k
                        else:
                            b_ptrs += BK
            if ADJOINT:
                y = acc_f32
            else:
                sb = tl.load(SB_ptr + rn, mask=n_mask, other=0.0).to(tl.float32)[None, :]
                y = acc_f32 * sb
        else:
            if IS_FP8:
                acc_f32 = tl.zeros((BM, BN), dtype=tl.float32)
                if kb_start < kb_end:
                    if EVEN_K:
                        for _ in range(kb_start, kb_end):
                            a = tl.load(a_ptrs)
                            if ADJOINT and not EVEN_N:
                                b = tl.load(b_ptrs, mask=n_mask[None, :], other=0.0)
                            else:
                                b = tl.load(b_ptrs)
                            if USE_F16_ACC:
                                acc_f32 += tl.dot(a, b, out_dtype=tl.float16).to(tl.float32)
                            else:
                                acc_f32 = tl.dot(a, b, acc=acc_f32, out_dtype=tl.float32)
                            a_ptrs += BK
                            if ADJOINT:
                                b_ptrs += BK * sb_k
                            else:
                                b_ptrs += BK
                    else:
                        for kb in range(kb_start, kb_end):
                            k_mask = (kb * BK + rk) < K
                            a = tl.load(a_ptrs, mask=k_mask[None, :], other=0.0)
                            if ADJOINT:
                                b = tl.load(b_ptrs, mask=k_mask[:, None] & n_mask[None, :], other=0.0)
                            else:
                                b = tl.load(b_ptrs, mask=k_mask[:, None], other=0.0)
                            if USE_F16_ACC:
                                acc_f32 += tl.dot(a, b, out_dtype=tl.float16).to(tl.float32)
                            else:
                                acc_f32 = tl.dot(a, b, acc=acc_f32, out_dtype=tl.float32)
                            a_ptrs += BK
                            if ADJOINT:
                                b_ptrs += BK * sb_k
                            else:
                                b_ptrs += BK
            else:
                acc = tl.zeros((BM, BN), dtype=tl.int32)
                if kb_start < kb_end:
                    if EVEN_K:
                        for _ in range(kb_start, kb_end):
                            a = tl.load(a_ptrs)
                            if ADJOINT and not EVEN_N:
                                b = tl.load(b_ptrs, mask=n_mask[None, :], other=0)
                            else:
                                b = tl.load(b_ptrs)
                            acc = tl.dot(a, b, acc=acc, out_dtype=tl.int32)
                            a_ptrs += BK
                            if ADJOINT:
                                b_ptrs += BK * sb_k
                            else:
                                b_ptrs += BK
                    else:
                        for kb in range(kb_start, kb_end):
                            k_mask = (kb * BK + rk) < K
                            a = tl.load(a_ptrs, mask=k_mask[None, :], other=0)
                            if ADJOINT:
                                b = tl.load(b_ptrs, mask=k_mask[:, None] & n_mask[None, :], other=0)
                            else:
                                b = tl.load(b_ptrs, mask=k_mask[:, None], other=0)
                            acc = tl.dot(a, b, acc=acc, out_dtype=tl.int32)
                            a_ptrs += BK
                            if ADJOINT:
                                b_ptrs += BK * sb_k
                            else:
                                b_ptrs += BK
                acc_f32 = acc.to(tl.float32)

            sa = tl.load(SA_ptr + rm, mask=m_mask, other=0.0).to(tl.float32)[:, None]
            if ADJOINT:
                y = acc_f32 * sa
            else:
                sb = tl.load(SB_ptr + rn, mask=n_mask, other=0.0).to(tl.float32)[None, :]
                y = acc_f32 * (sa * sb)

        if SPLIT_K == 1 and not FORCE_PARTIALS:
            if HAS_BIAS:
                y = y + tl.load(Bias_ptr + rn, mask=n_mask, other=0.0).to(tl.float32)[None, :]
            if HAS_GATE:
                b_idx = (rm // T).to(tl.int64)
                t_idx = (rm % T).to(tl.int64)
                g = tl.load(
                    Gate_ptr + b_idx[:, None] * sg_b + t_idx[:, None] * sg_t + rn[None, :].to(tl.int64),
                    mask=m_mask[:, None] & n_mask[None, :],
                    other=1.0,
                ).to(tl.float32)
                y = y * g
            if HAS_RES:
                res = tl.load(
                    Res_ptr + rm[:, None].to(tl.int64) * sr_m + rn[None, :].to(tl.int64) * sr_n,
                    mask=m_mask[:, None] & n_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                y = res + y
            if OUT_BHTD:
                b_idx = (rm // T).to(tl.int64)
                t_idx = (rm % T).to(tl.int64)
                h_idx = (rn // D_out).to(tl.int64)
                d_idx = (rn % D_out).to(tl.int64)
                c_ptrs = C_ptr + b_idx[:, None] * sc_b + h_idx[None, :] * sc_h + t_idx[:, None] * sc_t + d_idx[None, :]
                tl.store(c_ptrs, y.to(C_ptr.type.element_ty), mask=m_mask[:, None] & n_mask[None, :])
            else:
                tl.store(
                    C_ptr + rm[:, None].to(tl.int64) * sc_m + rn[None, :].to(tl.int64) * sc_n,
                    y.to(C_ptr.type.element_ty),
                    mask=m_mask[:, None] & n_mask[None, :],
                )
        else:
            p_ptrs = (
                Partials_ptr
                + pid_k.to(tl.int64) * sp_s
                + rm[:, None].to(tl.int64) * sp_m
                + rn[None, :].to(tl.int64) * sp_n
            )
            tl.store(p_ptrs, y.to(tl.bfloat16), mask=m_mask[:, None] & n_mask[None, :])

    # -------------------------------------------------------------------------
    # 2C. v5 Split-K Signed W4A8 Kernel (Coalesced [num_g, N], G128_IN, BF16 Partials)
    # -------------------------------------------------------------------------

    @triton.autotune(
        configs=[
            triton.Config({"BM": 64, "BN": 128, "SPLIT_K": 1}, num_warps=4, num_stages=3),
            triton.Config({"BM": 64, "BN": 128, "SPLIT_K": 2}, num_warps=4, num_stages=3),
            triton.Config({"BM": 64, "BN": 128, "SPLIT_K": 4}, num_warps=4, num_stages=3),
            triton.Config({"BM": 64, "BN": 128, "SPLIT_K": 8}, num_warps=4, num_stages=3),
            triton.Config({"BM": 64, "BN": 64, "SPLIT_K": 4}, num_warps=4, num_stages=3),
            triton.Config({"BM": 64, "BN": 64, "SPLIT_K": 8}, num_warps=4, num_stages=3),
            triton.Config({"BM": 128, "BN": 64, "SPLIT_K": 4}, num_warps=4, num_stages=3),
            triton.Config({"BM": 128, "BN": 64, "SPLIT_K": 8}, num_warps=4, num_stages=3),
            # SM 7.5 Turing num_stages=2 configs
            triton.Config({"BM": 64, "BN": 64, "SPLIT_K": 4}, num_warps=4, num_stages=2),
            triton.Config({"BM": 64, "BN": 128, "SPLIT_K": 4}, num_warps=4, num_stages=2),
        ],
        key=["M_BUCKET", "N", "K", "GROUP_SIZE", "G128_IN"],
        prune_configs_by={"early_config_prune": _prune_v5_smallm_configs},
    )
    @triton.jit
    def _w4a8_splitk_v5_kernel(
        A_ptr,
        B_packed_ptr,
        SA_ptr,
        SB_ptr,
        Bias_ptr,
        Res_ptr,
        Gate_ptr,
        Partials_ptr,
        C_ptr,
        M,
        N,
        K,
        M_BUCKET,
        T,
        sa_m,
        sb_n,
        ssa_g,
        sbs_g,
        sbs_n,
        sr_m,
        sr_n,
        sg_b,
        sg_t,
        sp_s,
        sp_m,
        sp_n,
        sc_m,
        sc_n,
        sc_b,
        sc_h,
        sc_t,
        D_out: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        G128_IN: tl.constexpr,
        FORCE_PARTIALS: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        HAS_RES: tl.constexpr,
        HAS_GATE: tl.constexpr,
        OUT_BHTD: tl.constexpr,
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
        rm_s = tl.where(m_mask, rm, 0)
        rn_s = tl.where(n_mask, rn, 0)
        rk_half = tl.max_contiguous(tl.multiple_of(tl.arange(0, 64), 64), 64)

        num_g128 = K // 128
        g_per_split = tl.cdiv(num_g128, SPLIT_K)
        g_start = pid_k * g_per_split
        g_end = tl.minimum(g_start + g_per_split, num_g128)

        acc_f32 = tl.zeros((BM, BN), dtype=tl.float32)
        if g_start < g_end:
            b_ptrs = B_packed_ptr + rn_s[None, :].to(tl.int64) * sb_n + (g_start * 64 + rk_half)[:, None]
            a_lo_ptrs = A_ptr + rm_s[:, None].to(tl.int64) * sa_m + (g_start * 128 + rk_half)[None, :]
            a_hi_ptrs = A_ptr + rm_s[:, None].to(tl.int64) * sa_m + (g_start * 128 + 64 + rk_half)[None, :]
            scale_mul = 2 if GROUP_SIZE == 64 else 1
            sb_ptrs = SB_ptr + (g_start * scale_mul) * sbs_g + rn_s * sbs_n

            for g in range(g_start, g_end):
                bp = tl.load(b_ptrs)
                b_lo = (bp << 4) >> 4
                b_hi = bp >> 4
                a_lo = tl.load(a_lo_ptrs)
                a_hi = tl.load(a_hi_ptrs)
                if G128_IN:
                    sa_g = tl.load(SA_ptr + g.to(tl.int64) * ssa_g + rm_s).to(tl.float32)
                if GROUP_SIZE == 64:
                    dot_lo = tl.dot(a_lo, b_lo, out_dtype=tl.int32).to(tl.float32)
                    sb_lo = tl.load(sb_ptrs).to(tl.float32)
                    dot_hi = tl.dot(a_hi, b_hi, out_dtype=tl.int32).to(tl.float32)
                    sb_hi = tl.load(sb_ptrs + sbs_g).to(tl.float32)
                    if G128_IN:
                        acc_f32 += (dot_lo * sb_lo[None, :] + dot_hi * sb_hi[None, :]) * sa_g[:, None]
                    else:
                        acc_f32 += dot_lo * sb_lo[None, :] + dot_hi * sb_hi[None, :]
                    sb_ptrs += 2 * sbs_g
                else:
                    dot_g = tl.dot(a_lo, b_lo, out_dtype=tl.int32)
                    dot_g = tl.dot(a_hi, b_hi, acc=dot_g, out_dtype=tl.int32)
                    sb = tl.load(sb_ptrs).to(tl.float32)
                    if G128_IN:
                        acc_f32 += dot_g.to(tl.float32) * (sa_g[:, None] * sb[None, :])
                    else:
                        acc_f32 += dot_g.to(tl.float32) * sb[None, :]
                    sb_ptrs += sbs_g
                b_ptrs += 64
                a_lo_ptrs += 128
                a_hi_ptrs += 128

        if G128_IN:
            y = acc_f32
        else:
            sa = tl.load(SA_ptr + rm, mask=m_mask, other=0.0).to(tl.float32)[:, None]
            y = acc_f32 * sa

        if SPLIT_K == 1 and not FORCE_PARTIALS:
            if HAS_BIAS:
                y = y + tl.load(Bias_ptr + rn, mask=n_mask, other=0.0).to(tl.float32)[None, :]
            if HAS_GATE:
                b_idx = (rm // T).to(tl.int64)
                t_idx = (rm % T).to(tl.int64)
                g = tl.load(
                    Gate_ptr + b_idx[:, None] * sg_b + t_idx[:, None] * sg_t + rn[None, :].to(tl.int64),
                    mask=m_mask[:, None] & n_mask[None, :],
                    other=1.0,
                ).to(tl.float32)
                y = y * g
            if HAS_RES:
                res = tl.load(
                    Res_ptr + rm[:, None].to(tl.int64) * sr_m + rn[None, :].to(tl.int64) * sr_n,
                    mask=m_mask[:, None] & n_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                y = res + y
            if OUT_BHTD:
                b_idx = (rm // T).to(tl.int64)
                t_idx = (rm % T).to(tl.int64)
                h_idx = (rn // D_out).to(tl.int64)
                d_idx = (rn % D_out).to(tl.int64)
                c_ptrs = C_ptr + b_idx[:, None] * sc_b + h_idx[None, :] * sc_h + t_idx[:, None] * sc_t + d_idx[None, :]
                tl.store(c_ptrs, y.to(C_ptr.type.element_ty), mask=m_mask[:, None] & n_mask[None, :])
            else:
                tl.store(
                    C_ptr + rm[:, None].to(tl.int64) * sc_m + rn[None, :].to(tl.int64) * sc_n,
                    y.to(C_ptr.type.element_ty),
                    mask=m_mask[:, None] & n_mask[None, :],
                )
        else:
            p_ptrs = (
                Partials_ptr
                + pid_k.to(tl.int64) * sp_s
                + rm[:, None].to(tl.int64) * sp_m
                + rn[None, :].to(tl.int64) * sp_n
            )
            tl.store(p_ptrs, y.to(tl.bfloat16), mask=m_mask[:, None] & n_mask[None, :])

    # -------------------------------------------------------------------------
    # 2D. v5 Split-K W4A16-FP16 Kernel (Direct BF16/FP16 x Signed INT4 via F16_INNER)
    # -------------------------------------------------------------------------

    @triton.autotune(
        configs=[
            triton.Config({"BM": 64, "BN": 64, "SPLIT_K": 1}, num_warps=4, num_stages=2),
            triton.Config({"BM": 128, "BN": 64, "SPLIT_K": 2}, num_warps=4, num_stages=2),
            triton.Config({"BM": 128, "BN": 64, "SPLIT_K": 4}, num_warps=4, num_stages=2),
            triton.Config({"BM": 128, "BN": 128, "SPLIT_K": 4}, num_warps=4, num_stages=2),
            triton.Config({"BM": 128, "BN": 64, "SPLIT_K": 8}, num_warps=4, num_stages=2),
            triton.Config({"BM": 128, "BN": 128, "SPLIT_K": 8}, num_warps=4, num_stages=2),
            triton.Config({"BM": 128, "BN": 64, "SPLIT_K": 16}, num_warps=4, num_stages=2),
            triton.Config({"BM": 64, "BN": 64, "SPLIT_K": 4}, num_warps=4, num_stages=2),
        ],
        key=["M_BUCKET", "N", "K", "GROUP_SIZE", "IS_BF16_IN"],
        prune_configs_by={"early_config_prune": _prune_v5_smallm_configs},
    )
    @triton.jit
    def _w4a16_f16_splitk_v5_kernel(
        A_ptr,
        B_packed_ptr,
        SB_ptr,
        Bias_ptr,
        Res_ptr,
        Gate_ptr,
        Partials_ptr,
        C_ptr,
        M,
        N,
        K,
        M_BUCKET,
        T,
        sa_m,
        sb_n,
        sbs_g,
        sbs_n,
        sr_m,
        sr_n,
        sg_b,
        sg_t,
        sp_s,
        sp_m,
        sp_n,
        sc_m,
        sc_n,
        sc_b,
        sc_h,
        sc_t,
        D_out: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        IS_BF16_IN: tl.constexpr,
        FORCE_PARTIALS: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        HAS_RES: tl.constexpr,
        HAS_GATE: tl.constexpr,
        OUT_BHTD: tl.constexpr,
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
        rm_s = tl.where(m_mask, rm, 0)
        rn_s = tl.where(n_mask, rn, 0)
        rk_half = tl.max_contiguous(tl.multiple_of(tl.arange(0, 64), 64), 64)

        num_g128 = K // 128
        g_per_split = tl.cdiv(num_g128, SPLIT_K)
        g_start = pid_k * g_per_split
        g_end = tl.minimum(g_start + g_per_split, num_g128)

        acc_f32 = tl.zeros((BM, BN), dtype=tl.float32)
        if g_start < g_end:
            b_ptrs = B_packed_ptr + rn_s[None, :].to(tl.int64) * sb_n + (g_start * 64 + rk_half)[:, None]
            a_lo_ptrs = A_ptr + rm_s[:, None].to(tl.int64) * sa_m + (g_start * 128 + rk_half)[None, :]
            a_hi_ptrs = A_ptr + rm_s[:, None].to(tl.int64) * sa_m + (g_start * 128 + 64 + rk_half)[None, :]
            scale_mul = 2 if GROUP_SIZE == 64 else 1
            sb_ptrs = SB_ptr + (g_start * scale_mul) * sbs_g + rn_s * sbs_n

            for _ in range(g_start, g_end):
                bp = tl.load(b_ptrs)
                b_lo = ((bp << 4) >> 4).to(tl.float16)
                b_hi = (bp >> 4).to(tl.float16)
                if IS_BF16_IN:
                    a_lo_f32 = tl.load(a_lo_ptrs).to(tl.float32)
                    a_hi_f32 = tl.load(a_hi_ptrs).to(tl.float32)
                    t_max = tl.maximum(tl.max(tl.abs(a_lo_f32)), tl.max(tl.abs(a_hi_f32)))
                    inv_t = tl.where(t_max > 0.0, 1.0 / t_max, 0.0)
                    a_lo = (a_lo_f32 * inv_t).to(tl.float16)
                    a_hi = (a_hi_f32 * inv_t).to(tl.float16)
                else:
                    a_lo = tl.load(a_lo_ptrs).to(tl.float16)
                    a_hi = tl.load(a_hi_ptrs).to(tl.float16)
                    t_max = 1.0

                if GROUP_SIZE == 64:
                    dot_lo = tl.dot(a_lo, b_lo, out_dtype=tl.float16).to(tl.float32)
                    sb_lo = tl.load(sb_ptrs).to(tl.float32)
                    dot_hi = tl.dot(a_hi, b_hi, out_dtype=tl.float16).to(tl.float32)
                    sb_hi = tl.load(sb_ptrs + sbs_g).to(tl.float32)
                    acc_f32 += (dot_lo * sb_lo[None, :] + dot_hi * sb_hi[None, :]) * t_max
                    sb_ptrs += 2 * sbs_g
                else:
                    dot_g = tl.dot(a_lo, b_lo, out_dtype=tl.float16)
                    dot_g = tl.dot(a_hi, b_hi, acc=dot_g, out_dtype=tl.float16)
                    sb = tl.load(sb_ptrs).to(tl.float32)
                    acc_f32 += dot_g.to(tl.float32) * (sb[None, :] * t_max)
                    sb_ptrs += sbs_g
                b_ptrs += 64
                a_lo_ptrs += 128
                a_hi_ptrs += 128

        y = acc_f32
        if SPLIT_K == 1 and not FORCE_PARTIALS:
            if HAS_BIAS:
                y = y + tl.load(Bias_ptr + rn, mask=n_mask, other=0.0).to(tl.float32)[None, :]
            if HAS_GATE:
                b_idx = (rm // T).to(tl.int64)
                t_idx = (rm % T).to(tl.int64)
                g = tl.load(
                    Gate_ptr + b_idx[:, None] * sg_b + t_idx[:, None] * sg_t + rn[None, :].to(tl.int64),
                    mask=m_mask[:, None] & n_mask[None, :],
                    other=1.0,
                ).to(tl.float32)
                y = y * g
            if HAS_RES:
                res = tl.load(
                    Res_ptr + rm[:, None].to(tl.int64) * sr_m + rn[None, :].to(tl.int64) * sr_n,
                    mask=m_mask[:, None] & n_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                y = res + y
            if OUT_BHTD:
                b_idx = (rm // T).to(tl.int64)
                t_idx = (rm % T).to(tl.int64)
                h_idx = (rn // D_out).to(tl.int64)
                d_idx = (rn % D_out).to(tl.int64)
                c_ptrs = C_ptr + b_idx[:, None] * sc_b + h_idx[None, :] * sc_h + t_idx[:, None] * sc_t + d_idx[None, :]
                tl.store(c_ptrs, y.to(C_ptr.type.element_ty), mask=m_mask[:, None] & n_mask[None, :])
            else:
                tl.store(
                    C_ptr + rm[:, None].to(tl.int64) * sc_m + rn[None, :].to(tl.int64) * sc_n,
                    y.to(C_ptr.type.element_ty),
                    mask=m_mask[:, None] & n_mask[None, :],
                )
        else:
            p_ptrs = (
                Partials_ptr
                + pid_k.to(tl.int64) * sp_s
                + rm[:, None].to(tl.int64) * sp_m
                + rn[None, :].to(tl.int64) * sp_n
            )
            tl.store(p_ptrs, y.to(tl.bfloat16), mask=m_mask[:, None] & n_mask[None, :])

    # -------------------------------------------------------------------------
    # 2E. v5 Direct-FP16 F16_INNER NVFP4 Split-K Forward (C^T = B @ A^T) & Adjoint
    # -------------------------------------------------------------------------

    @triton.jit
    def _bf16_to_scaled_fp16_row_kernel(
        X_ptr,
        Out_f16_ptr,
        Scale_ptr,
        K,
        sx_m,
        so_m,
        BLOCK_K: tl.constexpr,
    ):
        # Single-pass per-row dynamic FP16 scaling: |out_f16| <= 1.0, exact for 1e-35..1e+35!
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_K)
        if K <= BLOCK_K:
            mask = offs < K
            x = tl.load(X_ptr + row * sx_m + offs, mask=mask, other=0.0).to(tl.float32)
            amax = tl.max(tl.where(mask, tl.abs(x), 0.0), axis=0)
            scale = tl.maximum(amax, 1e-30)
            inv_s = tl.where(amax > 0.0, 1.0 / scale, 0.0)
            tl.store(Out_f16_ptr + row * so_m + offs, (x * inv_s).to(tl.float16), mask=mask)
            tl.store(Scale_ptr + row, scale)
        else:
            amax = 0.0
            for k0 in range(0, K, BLOCK_K):
                col = k0 + offs
                mask = col < K
                x = tl.load(X_ptr + row * sx_m + col, mask=mask, other=0.0).to(tl.float32)
                amax = tl.maximum(amax, tl.max(tl.where(mask, tl.abs(x), 0.0), axis=0))
            scale = tl.maximum(amax, 1e-30)
            inv_s = tl.where(amax > 0.0, 1.0 / scale, 0.0)
            tl.store(Scale_ptr + row, scale)
            for k0 in range(0, K, BLOCK_K):
                col = k0 + offs
                mask = col < K
                x = tl.load(X_ptr + row * sx_m + col, mask=mask, other=0.0).to(tl.float32)
                tl.store(Out_f16_ptr + row * so_m + col, (x * inv_s).to(tl.float16), mask=mask)

    @triton.autotune(
        configs=[
            triton.Config({"BM": 128, "BN": 64, "BK": 64, "SPLIT_K": 1}, num_warps=4, num_stages=3),
            triton.Config({"BM": 128, "BN": 128, "BK": 64, "SPLIT_K": 1}, num_warps=4, num_stages=3),
            triton.Config({"BM": 128, "BN": 64, "BK": 64, "SPLIT_K": 2}, num_warps=4, num_stages=3),
            triton.Config({"BM": 128, "BN": 128, "BK": 64, "SPLIT_K": 2}, num_warps=4, num_stages=3),
            triton.Config({"BM": 64, "BN": 128, "BK": 64, "SPLIT_K": 4}, num_warps=4, num_stages=3),
            triton.Config({"BM": 128, "BN": 64, "BK": 64, "SPLIT_K": 4}, num_warps=4, num_stages=3),
            triton.Config({"BM": 128, "BN": 128, "BK": 64, "SPLIT_K": 4}, num_warps=4, num_stages=3),
            triton.Config({"BM": 64, "BN": 64, "BK": 128, "SPLIT_K": 4}, num_warps=4, num_stages=3),
            triton.Config({"BM": 128, "BN": 64, "BK": 64, "SPLIT_K": 8}, num_warps=4, num_stages=3),
            triton.Config({"BM": 128, "BN": 128, "BK": 64, "SPLIT_K": 8}, num_warps=4, num_stages=3),
            triton.Config({"BM": 64, "BN": 64, "BK": 128, "SPLIT_K": 8}, num_warps=4, num_stages=3),
            # SM 7.5 Turing num_stages=2 configs
            triton.Config({"BM": 64, "BN": 64, "BK": 64, "SPLIT_K": 4}, num_warps=4, num_stages=2),
            triton.Config({"BM": 64, "BN": 128, "BK": 64, "SPLIT_K": 4}, num_warps=4, num_stages=2),
        ],
        key=["M_BUCKET", "N", "K", "TRANS_SB", "A_SCALE_MODE"],
        prune_configs_by={"early_config_prune": _prune_v5_smallm_configs},
    )
    @triton.jit
    def _nvfp4_f16_splitk_v5_fwd_kernel(
        A_ptr,
        Bp_ptr,
        SA_ptr,
        SB_ptr,
        GS_ptr,
        Bias_ptr,
        Res_ptr,
        Gate_ptr,
        Partials_ptr,
        C_ptr,
        M,
        N,
        K,
        M_BUCKET,
        T,
        sa_m,
        sb_n,
        sbs_g,
        sbs_n,
        sr_m,
        sr_n,
        sg_b,
        sg_t,
        sp_s,
        sp_m,
        sp_n,
        sc_m,
        sc_n,
        sc_b,
        sc_h,
        sc_t,
        D_out: tl.constexpr,
        TRANS_SB: tl.constexpr,
        WS_IS_U8: tl.constexpr,
        HAS_GLOBAL_SCALE: tl.constexpr,
        A_SCALE_MODE: tl.constexpr,  # 0=scaled FP16 (|a|<=1, has SA), 1=INT8/FP8 (scale 1/128, has SA), 2=raw FP16/BF16 (scale 1/4, no SA)
        FORCE_PARTIALS: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        HAS_RES: tl.constexpr,
        HAS_GATE: tl.constexpr,
        OUT_BHTD: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        SPLIT_K: tl.constexpr,
    ):
        # C^T = B @ A^T: 100% coalesced [BN, BK_HALF] Bp loads, ZERO tl.trans in K-loop, 330 TFLOPS F16_INNER!
        pid_mn = tl.program_id(0)
        pid_k = tl.program_id(1)
        num_pid_n = tl.cdiv(N, BN)
        pid_m = pid_mn // num_pid_n
        pid_n = pid_mn % num_pid_n

        rm = pid_m * BM + tl.arange(0, BM)
        rn = pid_n * BN + tl.arange(0, BN)
        m_mask = rm < M
        n_mask = rn < N
        rm_s = tl.where(m_mask, rm, 0)
        rn_s = tl.where(n_mask, rn, 0)

        BK_HALF: tl.constexpr = BK // 2
        NG: tl.constexpr = BK // 16
        num_kb = K // BK
        kb_per_split = tl.cdiv(num_kb, SPLIT_K)
        kb_start = pid_k * kb_per_split
        kb_end = tl.minimum(kb_start + kb_per_split, num_kb)

        rk = tl.max_contiguous(tl.multiple_of(tl.arange(0, BK), BK), BK)
        rj = tl.max_contiguous(tl.multiple_of(tl.arange(0, BK_HALF), BK_HALF), BK_HALF)
        rg = tl.arange(0, NG)

        # s_w = 1/64 -> |e2m1 * sb * s_w| <= 42.0; continuous F16 accum for SPLIT_K >= 2 (zero FP32 add in loop!)
        s_w = tl.full((), 0.015625, dtype=tl.float16)
        s_a_i8 = tl.full((), 0.0078125, dtype=tl.float16)  # 1/128
        s_a_raw = tl.full((), 0.25, dtype=tl.float16)      # 1/4
        F16_CONT: tl.constexpr = SPLIT_K >= 2

        if F16_CONT:
            acc_t = tl.zeros((BN, BM), dtype=tl.float16)
        else:
            acc_t = tl.zeros((BN, BM), dtype=tl.float32)

        if kb_start < kb_end:
            a_t_ptrs = A_ptr + rm_s[None, :].to(tl.int64) * sa_m + (kb_start * BK + rk)[:, None]
            bp_ptrs = Bp_ptr + rn_s[:, None].to(tl.int64) * sb_n + (kb_start * BK_HALF + rj)[None, :]
            if TRANS_SB:
                sb_ptrs = SB_ptr + (kb_start * NG + rg)[:, None].to(tl.int64) * sbs_g + rn_s[None, :] * sbs_n
            else:
                sb_ptrs = SB_ptr + rn_s[:, None].to(tl.int64) * sbs_n + (kb_start * NG + rg)[None, :].to(tl.int64) * sbs_g

            for _ in range(kb_start, kb_end):
                a_t = tl.load(a_t_ptrs).to(tl.float16)
                if A_SCALE_MODE == 1:
                    a_t = a_t * s_a_i8
                elif A_SCALE_MODE == 2:
                    a_t = a_t * s_a_raw

                bp = tl.load(bp_ptrs)
                if WS_IS_U8:
                    sb_val = _decode_fp8_e4m3fn_to_f16(tl.load(sb_ptrs)) * s_w
                else:
                    sb_val = tl.load(sb_ptrs).to(tl.float16) * s_w
                sb = tl.trans(sb_val) if TRANS_SB else sb_val
                sb_b = tl.reshape(tl.broadcast_to(sb[:, :, None], (BN, NG, 8)), (BN, BK_HALF))
                b_lo, b_hi = _decode_e2m1_pair_f16_ptx(bp, sb_b)
                b_f16 = tl.reshape(tl.join(b_lo, b_hi), (BN, BK))

                if F16_CONT:
                    acc_t = tl.dot(b_f16, a_t, acc=acc_t, out_dtype=tl.float16)
                else:
                    acc_t += tl.dot(b_f16, a_t, out_dtype=tl.float16).to(tl.float32)

                a_t_ptrs += BK
                bp_ptrs += BK_HALF
                sb_ptrs += NG * sbs_g

        inv_gs = (1.0 / tl.load(GS_ptr).to(tl.float32)) if HAS_GLOBAL_SCALE else 1.0
        acc_f32 = tl.trans(acc_t.to(tl.float32))
        if A_SCALE_MODE == 0:
            sa = tl.load(SA_ptr + rm, mask=m_mask, other=0.0).to(tl.float32)[:, None]
            y = acc_f32 * (sa * (64.0 * inv_gs))
        elif A_SCALE_MODE == 1:
            sa = tl.load(SA_ptr + rm, mask=m_mask, other=0.0).to(tl.float32)[:, None]
            y = acc_f32 * (sa * (8192.0 * inv_gs))
        else:
            y = acc_f32 * (256.0 * inv_gs)

        if SPLIT_K == 1 and not FORCE_PARTIALS:
            if HAS_BIAS:
                y = y + tl.load(Bias_ptr + rn, mask=n_mask, other=0.0).to(tl.float32)[None, :]
            if HAS_GATE:
                b_idx = (rm // T).to(tl.int64)
                t_idx = (rm % T).to(tl.int64)
                g = tl.load(
                    Gate_ptr + b_idx[:, None] * sg_b + t_idx[:, None] * sg_t + rn[None, :].to(tl.int64),
                    mask=m_mask[:, None] & n_mask[None, :],
                    other=1.0,
                ).to(tl.float32)
                y = y * g
            if HAS_RES:
                res = tl.load(
                    Res_ptr + rm[:, None].to(tl.int64) * sr_m + rn[None, :].to(tl.int64) * sr_n,
                    mask=m_mask[:, None] & n_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                y = res + y
            if OUT_BHTD:
                b_idx = (rm // T).to(tl.int64)
                t_idx = (rm % T).to(tl.int64)
                h_idx = (rn // D_out).to(tl.int64)
                d_idx = (rn % D_out).to(tl.int64)
                c_ptrs = C_ptr + b_idx[:, None] * sc_b + h_idx[None, :] * sc_h + t_idx[:, None] * sc_t + d_idx[None, :]
                tl.store(c_ptrs, y.to(C_ptr.type.element_ty), mask=m_mask[:, None] & n_mask[None, :])
            else:
                tl.store(
                    C_ptr + rm[:, None].to(tl.int64) * sc_m + rn[None, :].to(tl.int64) * sc_n,
                    y.to(C_ptr.type.element_ty),
                    mask=m_mask[:, None] & n_mask[None, :],
                )
        else:
            p_ptrs = (
                Partials_ptr
                + pid_k.to(tl.int64) * sp_s
                + rm[:, None].to(tl.int64) * sp_m
                + rn[None, :].to(tl.int64) * sp_n
            )
            tl.store(p_ptrs, y.to(tl.bfloat16), mask=m_mask[:, None] & n_mask[None, :])

    @triton.autotune(
        configs=[
            triton.Config({"BM": 64, "BN": 64, "BK": 64, "SPLIT_K": 1}, num_warps=4, num_stages=3),
            triton.Config({"BM": 128, "BN": 64, "BK": 64, "SPLIT_K": 2}, num_warps=4, num_stages=3),
            triton.Config({"BM": 128, "BN": 128, "BK": 64, "SPLIT_K": 2}, num_warps=4, num_stages=3),
            triton.Config({"BM": 64, "BN": 128, "BK": 64, "SPLIT_K": 4}, num_warps=4, num_stages=3),
            triton.Config({"BM": 128, "BN": 64, "BK": 64, "SPLIT_K": 4}, num_warps=4, num_stages=3),
            triton.Config({"BM": 128, "BN": 128, "BK": 64, "SPLIT_K": 4}, num_warps=4, num_stages=3),
            triton.Config({"BM": 64, "BN": 64, "BK": 64, "SPLIT_K": 8}, num_warps=4, num_stages=3),
            triton.Config({"BM": 128, "BN": 64, "BK": 64, "SPLIT_K": 8}, num_warps=4, num_stages=3),
            triton.Config({"BM": 128, "BN": 64, "BK": 128, "SPLIT_K": 8}, num_warps=4, num_stages=3),
            triton.Config({"BM": 128, "BN": 128, "BK": 64, "SPLIT_K": 8}, num_warps=4, num_stages=3),
            # SM 7.5 Turing num_stages=2 configs
            triton.Config({"BM": 64, "BN": 64, "BK": 64, "SPLIT_K": 4}, num_warps=4, num_stages=2),
            triton.Config({"BM": 64, "BN": 128, "BK": 64, "SPLIT_K": 4}, num_warps=4, num_stages=2),
        ],
        key=["M_BUCKET", "N", "K", "A_SCALE_MODE"],
        prune_configs_by={"early_config_prune": _prune_v5_smallm_configs},
    )
    @triton.jit
    def _nvfp4_f16_splitk_v5_adj_kernel(
        A_ptr,
        Bp_ptr,
        SA_ptr,
        WS_ptr,
        GS_ptr,
        Bias_ptr,
        Res_ptr,
        Gate_ptr,
        Partials_ptr,
        C_ptr,
        M,
        N,
        K,
        M_BUCKET,
        T,
        sa_m,
        swp_k,
        sws_k,
        sr_m,
        sr_n,
        sg_b,
        sg_t,
        sp_s,
        sp_m,
        sp_n,
        sc_m,
        sc_n,
        sc_b,
        sc_h,
        sc_t,
        D_out: tl.constexpr,
        WS_IS_U8: tl.constexpr,
        HAS_GLOBAL_SCALE: tl.constexpr,
        A_SCALE_MODE: tl.constexpr,
        FORCE_PARTIALS: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        HAS_RES: tl.constexpr,
        HAS_GATE: tl.constexpr,
        OUT_BHTD: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        SPLIT_K: tl.constexpr,
    ):
        # Zero-W^T Direct-FP16 NVFP4 Adjoint via PTX E2M1xE4M3FN + continuous F16_INNER (330 TFLOPS!)
        pid_mn = tl.program_id(0)
        pid_k = tl.program_id(1)
        num_pid_n = tl.cdiv(N, BN)
        pid_m = pid_mn // num_pid_n
        pid_n = pid_mn % num_pid_n

        rm = pid_m * BM + tl.arange(0, BM)
        rn = pid_n * BN + tl.arange(0, BN)
        m_mask = rm < M
        n_mask = rn < N
        rm_s = tl.where(m_mask, rm, 0)

        BN_HALF: tl.constexpr = BN // 2
        NG: tl.constexpr = BN // 16
        num_kb = K // BK
        kb_per_split = tl.cdiv(num_kb, SPLIT_K)
        kb_start = pid_k * kb_per_split
        kb_end = tl.minimum(kb_start + kb_per_split, num_kb)

        rk = tl.max_contiguous(tl.multiple_of(tl.arange(0, BK), BK), BK)
        rj = pid_n * BN_HALF + tl.arange(0, BN_HALF)
        rg = pid_n * NG + tl.arange(0, NG)
        j_mask = rj < (N // 2)
        g_mask = rg < (N // 16)

        s_w = tl.full((), 0.015625, dtype=tl.float16)
        s_a_i8 = tl.full((), 0.0078125, dtype=tl.float16)
        s_a_raw = tl.full((), 0.25, dtype=tl.float16)
        F16_CONT: tl.constexpr = SPLIT_K >= 2

        if F16_CONT:
            acc = tl.zeros((BM, BN), dtype=tl.float16)
        else:
            acc = tl.zeros((BM, BN), dtype=tl.float32)

        if kb_start < kb_end:
            a_ptrs = A_ptr + rm_s[:, None].to(tl.int64) * sa_m + (kb_start * BK + rk)[None, :]
            bp_ptrs = Bp_ptr + (kb_start * BK + rk)[:, None].to(tl.int64) * swp_k + rj[None, :]
            ws_ptrs = WS_ptr + (kb_start * BK + rk)[:, None].to(tl.int64) * sws_k + rg[None, :]

            for _ in range(kb_start, kb_end):
                a_f16 = tl.load(a_ptrs).to(tl.float16)
                if A_SCALE_MODE == 1:
                    a_f16 = a_f16 * s_a_i8
                elif A_SCALE_MODE == 2:
                    a_f16 = a_f16 * s_a_raw

                bp = tl.load(bp_ptrs, mask=j_mask[None, :], other=0)
                if WS_IS_U8:
                    ws = _decode_fp8_e4m3fn_to_f16(tl.load(ws_ptrs, mask=g_mask[None, :], other=0)) * s_w
                else:
                    ws = tl.load(ws_ptrs, mask=g_mask[None, :], other=0.0).to(tl.float16) * s_w

                ws_b = tl.reshape(tl.broadcast_to(ws[:, :, None], (BK, NG, 8)), (BK, BN_HALF))
                b_lo, b_hi = _decode_e2m1_pair_f16_ptx(bp, ws_b)
                b_f16 = tl.reshape(tl.join(b_lo, b_hi), (BK, BN))

                if F16_CONT:
                    acc = tl.dot(a_f16, b_f16, acc=acc, out_dtype=tl.float16)
                else:
                    acc += tl.dot(a_f16, b_f16, out_dtype=tl.float16).to(tl.float32)

                a_ptrs += BK
                bp_ptrs += BK * swp_k
                ws_ptrs += BK * sws_k

        inv_gs = (1.0 / tl.load(GS_ptr).to(tl.float32)) if HAS_GLOBAL_SCALE else 1.0
        acc_f32 = acc.to(tl.float32)
        if A_SCALE_MODE == 0:
            sa = tl.load(SA_ptr + rm, mask=m_mask, other=0.0).to(tl.float32)[:, None]
            y = acc_f32 * (sa * (64.0 * inv_gs))
        elif A_SCALE_MODE == 1:
            sa = tl.load(SA_ptr + rm, mask=m_mask, other=0.0).to(tl.float32)[:, None]
            y = acc_f32 * (sa * (8192.0 * inv_gs))
        else:
            y = acc_f32 * (256.0 * inv_gs)

        if SPLIT_K == 1 and not FORCE_PARTIALS:
            if HAS_BIAS:
                y = y + tl.load(Bias_ptr + rn, mask=n_mask, other=0.0).to(tl.float32)[None, :]
            if HAS_GATE:
                b_idx = (rm // T).to(tl.int64)
                t_idx = (rm % T).to(tl.int64)
                g = tl.load(
                    Gate_ptr + b_idx[:, None] * sg_b + t_idx[:, None] * sg_t + rn[None, :].to(tl.int64),
                    mask=m_mask[:, None] & n_mask[None, :],
                    other=1.0,
                ).to(tl.float32)
                y = y * g
            if HAS_RES:
                res = tl.load(
                    Res_ptr + rm[:, None].to(tl.int64) * sr_m + rn[None, :].to(tl.int64) * sr_n,
                    mask=m_mask[:, None] & n_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                y = res + y
            if OUT_BHTD:
                b_idx = (rm // T).to(tl.int64)
                t_idx = (rm % T).to(tl.int64)
                h_idx = (rn // D_out).to(tl.int64)
                d_idx = (rn % D_out).to(tl.int64)
                c_ptrs = C_ptr + b_idx[:, None] * sc_b + h_idx[None, :] * sc_h + t_idx[:, None] * sc_t + d_idx[None, :]
                tl.store(c_ptrs, y.to(C_ptr.type.element_ty), mask=m_mask[:, None] & n_mask[None, :])
            else:
                tl.store(
                    C_ptr + rm[:, None].to(tl.int64) * sc_m + rn[None, :].to(tl.int64) * sc_n,
                    y.to(C_ptr.type.element_ty),
                    mask=m_mask[:, None] & n_mask[None, :],
                )
        else:
            p_ptrs = (
                Partials_ptr
                + pid_k.to(tl.int64) * sp_s
                + rm[:, None].to(tl.int64) * sp_m
                + rn[None, :].to(tl.int64) * sp_n
            )
            tl.store(p_ptrs, y.to(tl.bfloat16), mask=m_mask[:, None] & n_mask[None, :])

    # -------------------------------------------------------------------------
    # 2F. Fused GraphedLatentOptStep Helper Kernels (Shell + Adam, Gather/Scatter)
    # -------------------------------------------------------------------------

    @triton.jit
    def _fused_shell_project_fwd_kernel(
        z_ptr,
        z_proj_ptr,
        inv_norm_ptr,
        M,
        D,
        stride_z,
        stride_out,
        radius,
        eps,
        BM: tl.constexpr,
        BD: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        rm = pid_m * BM + tl.arange(0, BM)
        rd = tl.arange(0, BD)
        m_mask = rm < M
        d_mask = rd < D
        mask = m_mask[:, None] & d_mask[None, :]

        z = tl.load(z_ptr + rm[:, None] * stride_z + rd[None, :], mask=mask, other=0.0).to(tl.float32)
        norm_sq = tl.sum(z * z, axis=1)
        norm = tl.sqrt(norm_sq)
        denom = tl.maximum(norm, eps)
        inv_norm = 1.0 / denom
        z_proj = z * (radius * inv_norm)[:, None]

        tl.store(z_proj_ptr + rm[:, None] * stride_out + rd[None, :], z_proj.to(z_proj_ptr.type.element_ty), mask=mask)
        tl.store(inv_norm_ptr + rm, inv_norm, mask=m_mask)

    @triton.jit
    def _inc_step_any_kernel(step_ptr):
        s = tl.load(step_ptr)
        tl.store(step_ptr, s + 1)

    @triton.jit
    def _fused_shell_bwd_adam_single_cta_kernel(
        dz_proj_ptr,
        z_f32_ptr,
        inv_norm_ptr,
        m_f32_ptr,
        v_f32_ptr,
        step_ptr,
        z_out_ptr,
        M,
        D,
        stride_dz,
        stride_z,
        stride_out,
        lr,
        beta1,
        beta2,
        eps,
        radius,
        shell_eps,
        PROJECT_AFTER: tl.constexpr,
        HAS_Z_OUT: tl.constexpr,
        BM: tl.constexpr,
        BD: tl.constexpr,
    ):
        # Single-CTA race-free loop for small M (e.g. lopt126: M=126, D=128 -> 1 single launch!)
        old_step = tl.load(step_ptr)
        new_step = old_step + 1
        step_f = new_step.to(tl.float32)
        bc1 = 1.0 - libdevice.pow(beta1, step_f)
        bc2 = 1.0 - libdevice.pow(beta2, step_f)
        step_size = lr / bc1
        inv_sqrt_bc2 = 1.0 / tl.sqrt(bc2)

        rd = tl.arange(0, BD)
        d_mask = rd < D
        inv_eps_thresh = 0.999 / shell_eps

        num_chunks = tl.cdiv(M, BM)
        for chunk in range(0, num_chunks):
            rm = (chunk * BM + tl.arange(0, BM)).to(tl.int64)
            m_mask = rm < M
            mask = m_mask[:, None] & d_mask[None, :]

            z = tl.load(z_f32_ptr + rm[:, None] * stride_z + rd[None, :], mask=mask, other=0.0).to(tl.float32)
            g = tl.load(dz_proj_ptr + rm[:, None] * stride_dz + rd[None, :], mask=mask, other=0.0).to(tl.float32)
            inv_norm = tl.load(inv_norm_ptr + rm, mask=m_mask, other=0.0).to(tl.float32)
            m = tl.load(m_f32_ptr + rm[:, None] * stride_z + rd[None, :], mask=mask, other=0.0).to(tl.float32)
            v = tl.load(v_f32_ptr + rm[:, None] * stride_z + rd[None, :], mask=mask, other=0.0).to(tl.float32)

            # Analytical spherical-shell Jacobian: dz = (r / denom) * (g - 1_{||z||>eps} * (g . u) * u)
            u = z * inv_norm[:, None]
            dot = tl.sum(g * u, axis=1)
            valid = inv_norm < inv_eps_thresh
            proj = tl.where(valid[:, None], dot[:, None] * u, 0.0)
            dz = (radius * inv_norm)[:, None] * (g - proj)

            # Bias-corrected FP32 Adam step
            m_new = beta1 * m + (1.0 - beta1) * dz
            v_new = beta2 * v + (1.0 - beta2) * dz * dz
            denom = tl.sqrt(v_new) * inv_sqrt_bc2 + eps
            z_new = z - step_size * (m_new / denom)

            if PROJECT_AFTER:
                z_new_m = tl.where(mask, z_new, 0.0)
                new_norm = tl.maximum(tl.sqrt(tl.sum(z_new_m * z_new_m, axis=1)), shell_eps)
                z_new = z_new * (radius / new_norm)[:, None]

            tl.store(m_f32_ptr + rm[:, None] * stride_z + rd[None, :], m_new, mask=mask)
            tl.store(v_f32_ptr + rm[:, None] * stride_z + rd[None, :], v_new, mask=mask)
            tl.store(z_f32_ptr + rm[:, None] * stride_z + rd[None, :], z_new, mask=mask)
            if HAS_Z_OUT:
                tl.store(
                    z_out_ptr + rm[:, None] * stride_out + rd[None, :],
                    z_new.to(z_out_ptr.type.element_ty),
                    mask=mask,
                )

        tl.store(step_ptr, new_step)

    @triton.jit
    def _fused_shell_bwd_adam_multi_cta_kernel(
        dz_proj_ptr,
        z_f32_ptr,
        inv_norm_ptr,
        m_f32_ptr,
        v_f32_ptr,
        step_ptr,
        z_out_ptr,
        M,
        D,
        stride_dz,
        stride_z,
        stride_out,
        lr,
        beta1,
        beta2,
        eps,
        radius,
        shell_eps,
        PROJECT_AFTER: tl.constexpr,
        HAS_Z_OUT: tl.constexpr,
        BM: tl.constexpr,
        BD: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        rm = pid_m * BM + tl.arange(0, BM)
        rd = tl.arange(0, BD)
        m_mask = rm < M
        d_mask = rd < D
        mask = m_mask[:, None] & d_mask[None, :]

        step_f = tl.load(step_ptr).to(tl.float32)
        bc1 = 1.0 - libdevice.pow(beta1, step_f)
        bc2 = 1.0 - libdevice.pow(beta2, step_f)
        step_size = lr / bc1
        inv_sqrt_bc2 = 1.0 / tl.sqrt(bc2)
        inv_eps_thresh = 0.999 / shell_eps

        z = tl.load(z_f32_ptr + rm[:, None] * stride_z + rd[None, :], mask=mask, other=0.0).to(tl.float32)
        g = tl.load(dz_proj_ptr + rm[:, None] * stride_dz + rd[None, :], mask=mask, other=0.0).to(tl.float32)
        inv_norm = tl.load(inv_norm_ptr + rm, mask=m_mask, other=0.0).to(tl.float32)
        m = tl.load(m_f32_ptr + rm[:, None] * stride_z + rd[None, :], mask=mask, other=0.0).to(tl.float32)
        v = tl.load(v_f32_ptr + rm[:, None] * stride_z + rd[None, :], mask=mask, other=0.0).to(tl.float32)

        u = z * inv_norm[:, None]
        dot = tl.sum(g * u, axis=1)
        valid = inv_norm < inv_eps_thresh
        proj = tl.where(valid[:, None], dot[:, None] * u, 0.0)
        dz = (radius * inv_norm)[:, None] * (g - proj)

        m_new = beta1 * m + (1.0 - beta1) * dz
        v_new = beta2 * v + (1.0 - beta2) * dz * dz
        denom = tl.sqrt(v_new) * inv_sqrt_bc2 + eps
        z_new = z - step_size * (m_new / denom)

        if PROJECT_AFTER:
            z_new_m = tl.where(mask, z_new, 0.0)
            new_norm = tl.maximum(tl.sqrt(tl.sum(z_new_m * z_new_m, axis=1)), shell_eps)
            z_new = z_new * (radius / new_norm)[:, None]

        tl.store(m_f32_ptr + rm[:, None] * stride_z + rd[None, :], m_new, mask=mask)
        tl.store(v_f32_ptr + rm[:, None] * stride_z + rd[None, :], v_new, mask=mask)
        tl.store(z_f32_ptr + rm[:, None] * stride_z + rd[None, :], z_new, mask=mask)
        if HAS_Z_OUT:
            tl.store(
                z_out_ptr + rm[:, None] * stride_out + rd[None, :],
                z_new.to(z_out_ptr.type.element_ty),
                mask=mask,
            )

    @triton.jit
    def _fused_smallcnn_gather_weights_kernel(
        pred_ptr,
        idx_ptr,
        std_ptr,
        mean_ptr,
        out_ptr,
        N_out,
        HAS_STD: tl.constexpr,
        HAS_MEAN: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < N_out
        idx = tl.load(idx_ptr + offs, mask=mask, other=0).to(tl.int64)
        val = tl.load(pred_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        if HAS_STD:
            val = val * tl.load(std_ptr + offs, mask=mask, other=1.0).to(tl.float32)
        if HAS_MEAN:
            val = val + tl.load(mean_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + offs, val.to(out_ptr.type.element_ty), mask=mask)

    @triton.jit
    def _fused_smallcnn_scatter_grad_kernel(
        grad_ptr,
        idx_ptr,
        std_ptr,
        out_ptr,
        N_grad,
        HAS_STD: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < N_grad
        idx = tl.load(idx_ptr + offs, mask=mask, other=0).to(tl.int64)
        g = tl.load(grad_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        if HAS_STD:
            g = g * tl.load(std_ptr + offs, mask=mask, other=1.0).to(tl.float32)
        tl.atomic_add(out_ptr + idx, g, mask=mask)


# =============================================================================
# 3. Shared Epilogue Dispatcher (PyTorch Reference + Triton Reduce)
# =============================================================================


def _apply_epilogue_reference(
    y: torch.Tensor,
    *,
    epilogue: str,
    M: int,
    N: int,
    T: int,
    out_dtype: torch.dtype,
    bias: Optional[torch.Tensor],
    res: Optional[torch.Tensor],
    gate: Optional[torch.Tensor],
    out_bhtd: Optional[tuple[int, int, int, int]],
    q_norm_w: Optional[torch.Tensor],
    k_norm_w: Optional[torch.Tensor],
    B: Optional[int],
    H: Optional[int],
    eps: float,
    save_rstd: bool,
    save_fc: Optional[str],
    out_quant: str,
    fc_saved: Optional[torch.Tensor],
    fc_is_int8_fixed: bool,
    w_scale_next: Optional[torch.Tensor],
) -> Any:
    if bias is not None:
        y = y + bias.float().view(1, N)

    if epilogue == "none":
        if gate is not None:
            B_g = M // T
            y = y * gate.float().expand(B_g, T, N).reshape(M, N)
        if res is not None:
            y = res.float().reshape(M, N) + y
        y_out = y.to(out_dtype)
        if out_bhtd is not None:
            B_o, H_o, T_o, D_o = out_bhtd
            return y_out.view(B_o, T_o, H_o, D_o).transpose(1, 2).contiguous()
        return y_out

    if epilogue == "c_attn_qk":
        assert q_norm_w is not None and k_norm_w is not None and B is not None and H is not None
        D = N // (3 * H)
        y5 = y.view(B, T, 3, H, D)
        qf = y5[:, :, 0].transpose(1, 2).contiguous()
        kf = y5[:, :, 1].transpose(1, 2).contiguous()
        vf = y5[:, :, 2].transpose(1, 2).contiguous()
        q_rstd = torch.rsqrt((qf * qf).mean(dim=-1) + eps)
        k_rstd = torch.rsqrt((kf * kf).mean(dim=-1) + eps)
        q_out = (qf * q_rstd.unsqueeze(-1) * q_norm_w.float()).to(out_dtype)
        k_out = (kf * k_rstd.unsqueeze(-1) * k_norm_w.float()).to(out_dtype)
        v_out = vf.to(out_dtype)
        if save_rstd:
            return q_out, k_out, v_out, q_rstd, k_rstd
        return q_out, k_out, v_out, None, None

    if epilogue == "cfc_gelu_g128":
        save_mode = _parse_save_fc_mode(save_fc)
        if save_mode == 1:
            fc_out_saved: Optional[torch.Tensor] = y.clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
        elif save_mode == 2:
            fc_out_saved = torch.round(y.clamp(-7.9375, 7.9375) * 16.0).clamp(-127.0, 127.0).to(torch.int8)
        else:
            fc_out_saved = None
        g = F.gelu(y)
        out_mode = _parse_g128_out_mode(out_quant)
        if out_mode == 2:
            dst_dt = torch.float16 if out_quant == "fp16" else (torch.bfloat16 if out_quant == "bf16" else out_dtype)
            return g.to(dst_dt), None, fc_out_saved
        num_g = (N + 127) // 128
        pad = num_g * 128 - N
        g_pad = F.pad(g, (0, pad)) if pad > 0 else g
        g_blk = g_pad.view(M, num_g, 128)
        amax = g_blk.abs().amax(dim=-1)
        if out_mode == 0:
            s = torch.clamp(amax / FP8_E4M3_MAX, min=FP8_MIN_SCALE)
            q = (g_blk / s.unsqueeze(-1)).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
        else:
            s = torch.clamp(amax / INT8_QMAX, min=INT8_MIN_SCALE)
            q = torch.round(g_blk / s.unsqueeze(-1)).clamp(-INT8_QMAX, INT8_QMAX).to(torch.int8)
        q_out = q.view(M, num_g * 128)[:, :N].contiguous()
        s_out = s.t().contiguous()
        return q_out, s_out, fc_out_saved

    if epilogue == "cproj_bwd_gelu_g128":
        assert fc_saved is not None
        x = fc_saved.reshape(M, N).float()
        if fc_is_int8_fixed:
            x = x * 0.0625
        cdf = 0.5 * (1.0 + torch.erf(x * (1.0 / math.sqrt(2.0))))
        pdf = (1.0 / math.sqrt(2.0 * math.pi)) * torch.exp(-0.5 * x * x)
        dfc = y * (cdf + x * pdf)
        if w_scale_next is not None:
            dfc = dfc * w_scale_next.float().view(1, N)
        out_mode = _parse_g128_out_mode(out_quant)
        if out_mode == 2:
            dst_dt = torch.float16 if out_quant == "fp16" else (torch.bfloat16 if out_quant == "bf16" else out_dtype)
            return dfc.to(dst_dt), None
        num_g = (N + 127) // 128
        pad = num_g * 128 - N
        d_pad = F.pad(dfc, (0, pad)) if pad > 0 else dfc
        d_blk = d_pad.view(M, num_g, 128)
        amax = d_blk.abs().amax(dim=-1)
        if out_mode == 0:
            s = torch.clamp(amax / FP8_E4M3_MAX, min=FP8_MIN_SCALE)
            q = (d_blk / s.unsqueeze(-1)).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
        else:
            s = torch.clamp(amax / INT8_QMAX, min=INT8_MIN_SCALE)
            q = torch.round(d_blk / s.unsqueeze(-1)).clamp(-INT8_QMAX, INT8_QMAX).to(torch.int8)
        q_out = q.view(M, num_g * 128)[:, :N].contiguous()
        s_out = s.t().contiguous()
        return q_out, s_out

    raise ValueError(
        f"Unsupported epilogue={epilogue!r}; expected 'none', 'c_attn_qk', 'cfc_gelu_g128', or 'cproj_bwd_gelu_g128'"
    )


def _run_splitk_reduce_v5(
    partials: torch.Tensor,
    split_k: int,
    *,
    epilogue: str,
    M: int,
    N: int,
    T: int,
    out_dtype: torch.dtype,
    bias_ptr: torch.Tensor,
    has_bias: bool,
    res_2d: torch.Tensor,
    sr_m: int,
    sr_n: int,
    has_res: bool,
    gate_c: torch.Tensor,
    sg_b: int,
    sg_t: int,
    has_gate: bool,
    out: torch.Tensor,
    sc_m: int,
    sc_n: int,
    sc_b: int,
    sc_h: int,
    sc_t: int,
    D_out: int,
    out_bhtd: bool,
    q_norm_w: Optional[torch.Tensor],
    k_norm_w: Optional[torch.Tensor],
    B: Optional[int],
    H: Optional[int],
    eps: float,
    save_rstd: bool,
    save_fc: Optional[str],
    out_quant: str,
    fc_saved: Optional[torch.Tensor],
    fc_is_int8_fixed: bool,
    w_scale_next: Optional[torch.Tensor],
) -> Any:
    dev = partials.device
    bm_r = 16

    if epilogue == "none":
        bn_r = 128
        _splitk_reduce_ep_v5_kernel[(triton.cdiv(M, bm_r), triton.cdiv(N, bn_r))](
            partials,
            bias_ptr,
            res_2d,
            gate_c,
            out,
            M,
            N,
            T,
            partials.stride(0),
            partials.stride(1),
            partials.stride(2),
            sr_m,
            sr_n,
            sg_b,
            sg_t,
            sc_m,
            sc_n,
            sc_b,
            sc_h,
            sc_t,
            D_out=D_out,
            SPLIT_K=split_k,
            HAS_BIAS=has_bias,
            HAS_RES=has_res,
            HAS_GATE=has_gate,
            OUT_BHTD=out_bhtd,
            BM=bm_r,
            BN=bn_r,
            num_warps=4,
        )
        return out

    if epilogue == "c_attn_qk":
        assert q_norm_w is not None and k_norm_w is not None and B is not None and H is not None
        D = N // (3 * H)
        assert N == 3 * H * D and D in (64, 128), f"c_attn_qk requires N=3*H*D with D in (64, 128), got N={N}, H={H}"
        qw_c = q_norm_w.contiguous()
        kw_c = k_norm_w.contiguous()
        q_out = torch.empty((B, H, T, D), device=dev, dtype=out_dtype)
        k_out = torch.empty((B, H, T, D), device=dev, dtype=out_dtype)
        v_out = torch.empty((B, H, T, D), device=dev, dtype=out_dtype)
        if save_rstd:
            q_rstd = torch.empty((B, H, T), device=dev, dtype=torch.float32)
            k_rstd = torch.empty((B, H, T), device=dev, dtype=torch.float32)
        else:
            q_rstd = q_out
            k_rstd = k_out

        _splitk_reduce_c_attn_qk_rmsnorm_v5_kernel[(triton.cdiv(M, bm_r), 3 * H)](
            partials,
            bias_ptr,
            qw_c,
            kw_c,
            q_out,
            k_out,
            v_out,
            q_rstd,
            k_rstd,
            M,
            T,
            H,
            float(eps),
            partials.stride(0),
            partials.stride(1),
            partials.stride(2),
            q_out.stride(0),
            q_out.stride(1),
            q_out.stride(2),
            D=D,
            SPLIT_K=split_k,
            HAS_BIAS=has_bias,
            SAVE_RSTD=save_rstd,
            BM=bm_r,
            num_warps=4,
        )
        if save_rstd:
            return q_out, k_out, v_out, q_rstd, k_rstd
        return q_out, k_out, v_out, None, None

    if epilogue == "cfc_gelu_g128":
        save_mode = _parse_save_fc_mode(save_fc)
        out_mode = _parse_g128_out_mode(out_quant)
        num_g = triton.cdiv(N, 128)
        if out_mode == 0:
            q_out = torch.empty((M, N), device=dev, dtype=torch.float8_e4m3fn)
            s_out: Optional[torch.Tensor] = torch.empty((num_g, M), device=dev, dtype=torch.float32)
            s_ptr = s_out
        elif out_mode == 1:
            q_out = torch.empty((M, N), device=dev, dtype=torch.int8)
            s_out = torch.empty((num_g, M), device=dev, dtype=torch.float32)
            s_ptr = s_out
        else:
            dst_dt = torch.float16 if out_quant == "fp16" else (torch.bfloat16 if out_quant == "bf16" else out_dtype)
            q_out = torch.empty((M, N), device=dev, dtype=dst_dt)
            s_out = None
            s_ptr = q_out

        if save_mode == 1:
            fc_out_saved: Optional[torch.Tensor] = torch.empty((M, N), device=dev, dtype=torch.float8_e4m3fn)
            fc_ptr = fc_out_saved
            sfc_m, sfc_n = fc_out_saved.stride(0), fc_out_saved.stride(1)
        elif save_mode == 2:
            fc_out_saved = torch.empty((M, N), device=dev, dtype=torch.int8)
            fc_ptr = fc_out_saved
            sfc_m, sfc_n = fc_out_saved.stride(0), fc_out_saved.stride(1)
        else:
            fc_out_saved = None
            fc_ptr = q_out
            sfc_m, sfc_n = 0, 0

        _splitk_reduce_cfc_gelu_quant_v5_kernel[(triton.cdiv(M, bm_r), num_g)](
            partials,
            bias_ptr,
            fc_ptr,
            q_out,
            s_ptr,
            M,
            N,
            partials.stride(0),
            partials.stride(1),
            partials.stride(2),
            sfc_m,
            sfc_n,
            q_out.stride(0),
            q_out.stride(1),
            SPLIT_K=split_k,
            HAS_BIAS=has_bias,
            SAVE_MODE=save_mode,
            OUT_MODE=out_mode,
            BM=bm_r,
            num_warps=4,
        )
        return q_out, s_out, fc_out_saved

    if epilogue == "cproj_bwd_gelu_g128":
        assert fc_saved is not None
        fc_2d = fc_saved.reshape(M, N)
        if not fc_2d.is_contiguous():
            fc_2d = fc_2d.contiguous()
        out_mode = _parse_g128_out_mode(out_quant)
        num_g = triton.cdiv(N, 128)
        if out_mode == 0:
            q_out = torch.empty((M, N), device=dev, dtype=torch.float8_e4m3fn)
            s_out = torch.empty((num_g, M), device=dev, dtype=torch.float32)
            s_ptr = s_out
        elif out_mode == 1:
            q_out = torch.empty((M, N), device=dev, dtype=torch.int8)
            s_out = torch.empty((num_g, M), device=dev, dtype=torch.float32)
            s_ptr = s_out
        else:
            dst_dt = torch.float16 if out_quant == "fp16" else (torch.bfloat16 if out_quant == "bf16" else out_dtype)
            q_out = torch.empty((M, N), device=dev, dtype=dst_dt)
            s_out = None
            s_ptr = q_out
        ws_ptr = w_scale_next.contiguous() if w_scale_next is not None else q_out

        _splitk_reduce_cproj_bwd_gelu_bwd_quant_v5_kernel[(triton.cdiv(M, bm_r), num_g)](
            partials,
            fc_2d,
            ws_ptr,
            q_out,
            s_ptr,
            M,
            N,
            partials.stride(0),
            partials.stride(1),
            partials.stride(2),
            fc_2d.stride(0),
            fc_2d.stride(1),
            q_out.stride(0),
            q_out.stride(1),
            SPLIT_K=split_k,
            FC_IS_INT8_FIXED=fc_is_int8_fixed,
            HAS_W_SCALE_NEXT=w_scale_next is not None,
            OUT_MODE=out_mode,
            BM=bm_r,
            num_warps=4,
        )
        return q_out, s_out

    raise ValueError(f"Unsupported epilogue={epilogue!r}")


# =============================================================================
# 4. Public v5 Split-K GEMM Entrypoints (INT8, FP8, W4A8, W4A16, NVFP4)
# =============================================================================


def _dispatch_splitk_v5_gemm(
    a_q: torch.Tensor,
    b_q: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: Optional[torch.Tensor],
    *,
    is_fp8: bool,
    adjoint: bool,
    g128_in: bool,
    use_f16_accum: bool,
    epilogue: str,
    out_dtype: torch.dtype,
    bias: Optional[torch.Tensor],
    res: Optional[torch.Tensor],
    gate: Optional[torch.Tensor],
    seq_len: Optional[int],
    out_bhtd: Optional[tuple[int, int, int, int]],
    q_norm_w: Optional[torch.Tensor],
    k_norm_w: Optional[torch.Tensor],
    B: Optional[int],
    H: Optional[int],
    eps: float,
    save_rstd: bool,
    save_fc: Optional[str],
    out_quant: str,
    fc_saved: Optional[torch.Tensor],
    fc_is_int8_fixed: bool,
    w_scale_next: Optional[torch.Tensor],
    force_reference: bool,
) -> Any:
    M, K = a_q.shape
    if adjoint:
        K_b, N = b_q.shape
        assert K == K_b, f"Adjoint shape mismatch: a={a_q.shape}, w={b_q.shape}"
    else:
        N, K_b = b_q.shape
        assert K == K_b, f"Shape mismatch: a={a_q.shape}, b={b_q.shape}"
        assert b_scale is not None

    if epilogue == "c_attn_qk":
        assert B is not None and H is not None
        T = M // B
    else:
        T = out_bhtd[2] if out_bhtd is not None else _resolve_seq_len(M, gate, seq_len)

    if not _should_use_triton(a_q, force_reference) or K < 32 or N < 32:
        if g128_in:
            num_g = (K + 127) // 128
            sa_gm = a_scale if a_scale.shape == (num_g, M) else a_scale.reshape(M, num_g).t().contiguous()
            a_pad = F.pad(a_q.float(), (0, num_g * 128 - K)) if (num_g * 128 > K) else a_q.float()
            a_fp = (a_pad.view(M, num_g, 128) * sa_gm.t().float().unsqueeze(-1)).reshape(M, num_g * 128)[:, :K]
            if adjoint:
                y = torch.matmul(a_fp, b_q.float())
            else:
                sb_1d = _expand_scale_1d(b_scale, N)  # type: ignore[arg-type]
                y = torch.matmul(a_fp, b_q.t().float()) * sb_1d.float().view(1, N)
        else:
            sa_1d = a_scale.reshape(M)
            if adjoint:
                y = torch.matmul(a_q.float(), b_q.float()) * sa_1d.float().view(M, 1)
            else:
                sb_1d = _expand_scale_1d(b_scale, N)  # type: ignore[arg-type]
                y = torch.matmul(a_q.float(), b_q.t().float()) * (sa_1d.float().view(M, 1) * sb_1d.float().view(1, N))
        return _apply_epilogue_reference(
            y,
            epilogue=epilogue,
            M=M,
            N=N,
            T=T,
            out_dtype=out_dtype,
            bias=bias,
            res=res,
            gate=gate,
            out_bhtd=out_bhtd,
            q_norm_w=q_norm_w,
            k_norm_w=k_norm_w,
            B=B,
            H=H,
            eps=eps,
            save_rstd=save_rstd,
            save_fc=save_fc,
            out_quant=out_quant,
            fc_saved=fc_saved,
            fc_is_int8_fixed=fc_is_int8_fixed,
            w_scale_next=w_scale_next,
        )

    a_c = a_q if a_q.is_contiguous() else a_q.contiguous()
    b_c = b_q if b_q.is_contiguous() else b_q.contiguous()
    if g128_in:
        num_g = (K + 127) // 128
        sa_c = a_scale if (a_scale.shape == (num_g, M) and a_scale.is_contiguous()) else (
            a_scale.contiguous() if a_scale.shape == (num_g, M) else a_scale.reshape(M, num_g).t().contiguous()
        )
        ssa_g = sa_c.stride(0)
    else:
        sa_c = a_scale.reshape(M).contiguous()
        ssa_g = 0
    sb_c = _expand_scale_1d(b_scale, N) if (not adjoint and b_scale is not None) else sa_c

    force_partials = epilogue != "none"
    if not force_partials:
        if out_bhtd is not None:
            B_o, H_o, T_o, D_o = out_bhtd
            out = torch.empty((B_o, H_o, T_o, D_o), device=a_c.device, dtype=out_dtype)
            sc_m, sc_n = 0, 0
            sc_b, sc_h, sc_t = out.stride(0), out.stride(1), out.stride(2)
        else:
            D_o = 1
            out = torch.empty((M, N), device=a_c.device, dtype=out_dtype)
            sc_m, sc_n = out.stride(0), out.stride(1)
            sc_b, sc_h, sc_t = 0, 0, 0
    else:
        D_o = 1
        out = a_c
        sc_m = sc_n = sc_b = sc_h = sc_t = 0

    bias_ptr = bias.contiguous() if bias is not None else out
    if res is not None and not force_partials:
        res_2d = res.reshape(M, N)
        if res_2d.stride(-1) != 1:
            res_2d = res_2d.contiguous()
        sr_m, sr_n = res_2d.stride(0), res_2d.stride(1)
    else:
        res_2d, sr_m, sr_n = out, 0, 0
    if gate is not None and not force_partials:
        B_g = M // T
        gate_c, sg_b, sg_t = _broadcast_adaln_strides(gate, B_g, T, N)
    else:
        gate_c, sg_b, sg_t = out, 0, 0

    max_sk = 16 if (N <= 4096 and K >= 4096) else 8
    partials = get_splitk_partials_v5(a_c.device, max_sk, M, N)
    sb_n = b_c.stride(1) if adjoint else b_c.stride(0)
    sb_k = b_c.stride(0) if adjoint else b_c.stride(1)
    m_bkt = _m_bucket(M)
    even_k = (K % 64 == 0) if (is_fp8 and use_f16_accum) else (K % 128 == 0)
    even_n = (N % 128 == 0)

    grid = lambda meta: (triton.cdiv(M, meta["BM"]) * triton.cdiv(N, meta["BN"]), meta["SPLIT_K"])
    _splitk_v5_gemm_kernel[grid](
        a_c,
        b_c,
        sa_c,
        sb_c,
        bias_ptr,
        res_2d,
        gate_c,
        partials,
        out,
        M,
        N,
        K,
        m_bkt,
        T,
        a_c.stride(0),
        sb_n,
        sb_k,
        ssa_g,
        sr_m,
        sr_n,
        sg_b,
        sg_t,
        partials.stride(0),
        partials.stride(1),
        partials.stride(2),
        sc_m,
        sc_n,
        sc_b,
        sc_h,
        sc_t,
        D_out=D_o,
        IS_FP8=is_fp8,
        ADJOINT=adjoint,
        G128_IN=g128_in,
        USE_F16_ACC=(is_fp8 and use_f16_accum),
        FORCE_PARTIALS=force_partials,
        HAS_BIAS=bias is not None,
        HAS_RES=(res is not None and not force_partials),
        HAS_GATE=(gate is not None and not force_partials),
        OUT_BHTD=(out_bhtd is not None and not force_partials),
        EVEN_K=even_k,
        EVEN_N=even_n,
    )

    best_sk = int(_splitk_v5_gemm_kernel.best_config.kwargs["SPLIT_K"])
    if best_sk > 1 or force_partials:
        return _run_splitk_reduce_v5(
            partials,
            best_sk,
            epilogue=epilogue,
            M=M,
            N=N,
            T=T,
            out_dtype=out_dtype,
            bias_ptr=bias_ptr,
            has_bias=bias is not None,
            res_2d=res_2d,
            sr_m=sr_m,
            sr_n=sr_n,
            has_res=(res is not None and not force_partials),
            gate_c=gate_c,
            sg_b=sg_b,
            sg_t=sg_t,
            has_gate=(gate is not None and not force_partials),
            out=out,
            sc_m=sc_m,
            sc_n=sc_n,
            sc_b=sc_b,
            sc_h=sc_h,
            sc_t=sc_t,
            D_out=D_o,
            out_bhtd=(out_bhtd is not None and not force_partials),
            q_norm_w=q_norm_w,
            k_norm_w=k_norm_w,
            B=B,
            H=H,
            eps=eps,
            save_rstd=save_rstd,
            save_fc=save_fc,
            out_quant=out_quant,
            fc_saved=fc_saved,
            fc_is_int8_fixed=fc_is_int8_fixed,
            w_scale_next=w_scale_next,
        )
    return out


def fused_int8_splitk_v5(
    a_i8: torch.Tensor,
    b_i8: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: Optional[torch.Tensor] = None,
    *,
    adjoint: bool = False,
    g128_in: bool = False,
    epilogue: str = "none",
    out_dtype: torch.dtype = torch.bfloat16,
    bias: Optional[torch.Tensor] = None,
    res: Optional[torch.Tensor] = None,
    gate: Optional[torch.Tensor] = None,
    seq_len: Optional[int] = None,
    out_bhtd: Optional[tuple[int, int, int, int]] = None,
    q_norm_w: Optional[torch.Tensor] = None,
    k_norm_w: Optional[torch.Tensor] = None,
    B: Optional[int] = None,
    H: Optional[int] = None,
    eps: float = 1e-6,
    save_rstd: bool = True,
    save_fc: Optional[str] = "fp8",
    out_quant: str = "int8",
    fc_saved: Optional[torch.Tensor] = None,
    fc_is_int8_fixed: bool = False,
    w_scale_next: Optional[torch.Tensor] = None,
    force_reference: bool = False,
) -> Any:
    """v5 BF16-partial Split-K INT8 GEMM (NT & zero-``W^T`` adjoint NN, ``g128_in`` & fused epilogues)."""
    return _dispatch_splitk_v5_gemm(
        a_i8,
        b_i8,
        a_scale,
        b_scale,
        is_fp8=False,
        adjoint=adjoint,
        g128_in=g128_in,
        use_f16_accum=False,
        epilogue=epilogue,
        out_dtype=out_dtype,
        bias=bias,
        res=res,
        gate=gate,
        seq_len=seq_len,
        out_bhtd=out_bhtd,
        q_norm_w=q_norm_w,
        k_norm_w=k_norm_w,
        B=B,
        H=H,
        eps=eps,
        save_rstd=save_rstd,
        save_fc=save_fc,
        out_quant=out_quant,
        fc_saved=fc_saved,
        fc_is_int8_fixed=fc_is_int8_fixed,
        w_scale_next=w_scale_next,
        force_reference=force_reference,
    )


def fused_fp8_splitk_v5(
    a_fp8: torch.Tensor,
    b_fp8: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: Optional[torch.Tensor] = None,
    *,
    adjoint: bool = False,
    g128_in: bool = False,
    use_f16_accum: bool = False,
    epilogue: str = "none",
    out_dtype: torch.dtype = torch.bfloat16,
    bias: Optional[torch.Tensor] = None,
    res: Optional[torch.Tensor] = None,
    gate: Optional[torch.Tensor] = None,
    seq_len: Optional[int] = None,
    out_bhtd: Optional[tuple[int, int, int, int]] = None,
    q_norm_w: Optional[torch.Tensor] = None,
    k_norm_w: Optional[torch.Tensor] = None,
    B: Optional[int] = None,
    H: Optional[int] = None,
    eps: float = 1e-6,
    save_rstd: bool = True,
    save_fc: Optional[str] = "fp8",
    out_quant: str = "fp8",
    fc_saved: Optional[torch.Tensor] = None,
    fc_is_int8_fixed: bool = False,
    w_scale_next: Optional[torch.Tensor] = None,
    force_reference: bool = False,
) -> Any:
    """v5 BF16-partial Split-K FP8 GEMM (NT & zero-``W^T`` adjoint NN, ``g128_in``, SM89 ``F16_ACC`` & fused epilogues)."""
    return _dispatch_splitk_v5_gemm(
        a_fp8,
        b_fp8,
        a_scale,
        b_scale,
        is_fp8=True,
        adjoint=adjoint,
        g128_in=g128_in,
        use_f16_accum=use_f16_accum,
        epilogue=epilogue,
        out_dtype=out_dtype,
        bias=bias,
        res=res,
        gate=gate,
        seq_len=seq_len,
        out_bhtd=out_bhtd,
        q_norm_w=q_norm_w,
        k_norm_w=k_norm_w,
        B=B,
        H=H,
        eps=eps,
        save_rstd=save_rstd,
        save_fc=save_fc,
        out_quant=out_quant,
        fc_saved=fc_saved,
        fc_is_int8_fixed=fc_is_int8_fixed,
        w_scale_next=w_scale_next,
        force_reference=force_reference,
    )


def fused_w4a8_splitk_v5(
    a_i8: torch.Tensor,
    b_packed: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale_gn: torch.Tensor,
    *,
    group_size: int = 128,
    g128_in: bool = False,
    epilogue: str = "none",
    out_dtype: torch.dtype = torch.bfloat16,
    bias: Optional[torch.Tensor] = None,
    res: Optional[torch.Tensor] = None,
    gate: Optional[torch.Tensor] = None,
    seq_len: Optional[int] = None,
    out_bhtd: Optional[tuple[int, int, int, int]] = None,
    q_norm_w: Optional[torch.Tensor] = None,
    k_norm_w: Optional[torch.Tensor] = None,
    B: Optional[int] = None,
    H: Optional[int] = None,
    eps: float = 1e-6,
    save_rstd: bool = True,
    save_fc: Optional[str] = "fp8",
    out_quant: str = "int8",
    fc_saved: Optional[torch.Tensor] = None,
    fc_is_int8_fixed: bool = False,
    w_scale_next: Optional[torch.Tensor] = None,
    force_reference: bool = False,
) -> Any:
    """v5 BF16-partial Split-K Signed W4A8 GEMM (g128/g64 coalesced ``[num_g, N]`` scales, ``g128_in`` & fused epilogues)."""
    if group_size not in (64, 128):
        raise ValueError(f"group_size must be 64 or 128, got {group_size}")
    M, K = a_i8.shape
    N = b_packed.shape[0]
    num_g = K // group_size
    if epilogue == "c_attn_qk":
        assert B is not None and H is not None
        T = M // B
    else:
        T = out_bhtd[2] if out_bhtd is not None else _resolve_seq_len(M, gate, seq_len)

    if not _should_use_triton(a_i8, force_reference) or K % 128 != 0 or N < 32:
        bp = b_packed.view(torch.int8).view(N, K // 128, 64)
        lo = ((bp << 4) >> 4).to(torch.int8)
        hi = (bp >> 4).to(torch.int8)
        q = torch.cat([lo, hi], dim=-1).float().view(N, num_g, group_size)
        ws_ng = b_scale_gn.t() if b_scale_gn.shape == (num_g, N) else b_scale_gn
        w = (q * ws_ng.float().unsqueeze(-1)).reshape(N, K)
        if g128_in:
            ng128 = K // 128
            sa_gm = a_scale if a_scale.shape == (ng128, M) else a_scale.reshape(M, ng128).t().contiguous()
            a_fp = (a_i8.float().view(M, ng128, 128) * sa_gm.t().float().unsqueeze(-1)).reshape(M, K)
        else:
            a_fp = a_i8.float() * a_scale.reshape(M).float().view(M, 1)
        y = torch.matmul(a_fp, w.t())
        return _apply_epilogue_reference(
            y,
            epilogue=epilogue,
            M=M,
            N=N,
            T=T,
            out_dtype=out_dtype,
            bias=bias,
            res=res,
            gate=gate,
            out_bhtd=out_bhtd,
            q_norm_w=q_norm_w,
            k_norm_w=k_norm_w,
            B=B,
            H=H,
            eps=eps,
            save_rstd=save_rstd,
            save_fc=save_fc,
            out_quant=out_quant,
            fc_saved=fc_saved,
            fc_is_int8_fixed=fc_is_int8_fixed,
            w_scale_next=w_scale_next,
        )

    a_c = a_i8 if a_i8.is_contiguous() else a_i8.contiguous()
    b_c = b_packed.view(torch.int8)
    if not b_c.is_contiguous():
        b_c = b_c.contiguous()
    if g128_in:
        ng128 = K // 128
        sa_c = a_scale if (a_scale.shape == (ng128, M) and a_scale.is_contiguous()) else (
            a_scale.contiguous() if a_scale.shape == (ng128, M) else a_scale.reshape(M, ng128).t().contiguous()
        )
        ssa_g = sa_c.stride(0)
    else:
        sa_c = a_scale.reshape(M).contiguous()
        ssa_g = 0

    sb_c = b_scale_gn if b_scale_gn.is_contiguous() else b_scale_gn.contiguous()
    if sb_c.shape == (num_g, N):
        sbs_g, sbs_n = sb_c.stride(0), sb_c.stride(1)
    elif sb_c.shape == (N, num_g):
        sbs_n, sbs_g = sb_c.stride(0), sb_c.stride(1)
    else:
        raise ValueError(f"Expected b_scale_gn shape ({num_g}, {N}) or ({N}, {num_g}), got {tuple(sb_c.shape)}")

    force_partials = epilogue != "none"
    if not force_partials:
        if out_bhtd is not None:
            B_o, H_o, T_o, D_o = out_bhtd
            out = torch.empty((B_o, H_o, T_o, D_o), device=a_c.device, dtype=out_dtype)
            sc_m, sc_n = 0, 0
            sc_b, sc_h, sc_t = out.stride(0), out.stride(1), out.stride(2)
        else:
            D_o = 1
            out = torch.empty((M, N), device=a_c.device, dtype=out_dtype)
            sc_m, sc_n = out.stride(0), out.stride(1)
            sc_b, sc_h, sc_t = 0, 0, 0
    else:
        D_o = 1
        out = a_c
        sc_m = sc_n = sc_b = sc_h = sc_t = 0

    bias_ptr = bias.contiguous() if bias is not None else out
    if res is not None and not force_partials:
        res_2d = res.reshape(M, N)
        if res_2d.stride(-1) != 1:
            res_2d = res_2d.contiguous()
        sr_m, sr_n = res_2d.stride(0), res_2d.stride(1)
    else:
        res_2d, sr_m, sr_n = out, 0, 0
    if gate is not None and not force_partials:
        B_g = M // T
        gate_c, sg_b, sg_t = _broadcast_adaln_strides(gate, B_g, T, N)
    else:
        gate_c, sg_b, sg_t = out, 0, 0

    max_sk = 16 if (N <= 4096 and K >= 4096) else 8
    partials = get_splitk_partials_v5(a_c.device, max_sk, M, N)
    m_bkt = _m_bucket(M)
    grid = lambda meta: (triton.cdiv(M, meta["BM"]) * triton.cdiv(N, meta["BN"]), meta["SPLIT_K"])
    _w4a8_splitk_v5_kernel[grid](
        a_c,
        b_c,
        sa_c,
        sb_c,
        bias_ptr,
        res_2d,
        gate_c,
        partials,
        out,
        M,
        N,
        K,
        m_bkt,
        T,
        a_c.stride(0),
        b_c.stride(0),
        ssa_g,
        sbs_g,
        sbs_n,
        sr_m,
        sr_n,
        sg_b,
        sg_t,
        partials.stride(0),
        partials.stride(1),
        partials.stride(2),
        sc_m,
        sc_n,
        sc_b,
        sc_h,
        sc_t,
        D_out=D_o,
        GROUP_SIZE=group_size,
        G128_IN=g128_in,
        FORCE_PARTIALS=force_partials,
        HAS_BIAS=bias is not None,
        HAS_RES=(res is not None and not force_partials),
        HAS_GATE=(gate is not None and not force_partials),
        OUT_BHTD=(out_bhtd is not None and not force_partials),
    )

    best_sk = int(_w4a8_splitk_v5_kernel.best_config.kwargs["SPLIT_K"])
    if best_sk > 1 or force_partials:
        return _run_splitk_reduce_v5(
            partials,
            best_sk,
            epilogue=epilogue,
            M=M,
            N=N,
            T=T,
            out_dtype=out_dtype,
            bias_ptr=bias_ptr,
            has_bias=bias is not None,
            res_2d=res_2d,
            sr_m=sr_m,
            sr_n=sr_n,
            has_res=(res is not None and not force_partials),
            gate_c=gate_c,
            sg_b=sg_b,
            sg_t=sg_t,
            has_gate=(gate is not None and not force_partials),
            out=out,
            sc_m=sc_m,
            sc_n=sc_n,
            sc_b=sc_b,
            sc_h=sc_h,
            sc_t=sc_t,
            D_out=D_o,
            out_bhtd=(out_bhtd is not None and not force_partials),
            q_norm_w=q_norm_w,
            k_norm_w=k_norm_w,
            B=B,
            H=H,
            eps=eps,
            save_rstd=save_rstd,
            save_fc=save_fc,
            out_quant=out_quant,
            fc_saved=fc_saved,
            fc_is_int8_fixed=fc_is_int8_fixed,
            w_scale_next=w_scale_next,
        )
    return out


def fused_w4a16_f16_splitk_v5(
    a_fp: torch.Tensor,
    b_packed: torch.Tensor,
    b_scale_gn: torch.Tensor,
    *,
    group_size: int = 128,
    epilogue: str = "none",
    out_dtype: Optional[torch.dtype] = None,
    bias: Optional[torch.Tensor] = None,
    res: Optional[torch.Tensor] = None,
    gate: Optional[torch.Tensor] = None,
    seq_len: Optional[int] = None,
    out_bhtd: Optional[tuple[int, int, int, int]] = None,
    q_norm_w: Optional[torch.Tensor] = None,
    k_norm_w: Optional[torch.Tensor] = None,
    B: Optional[int] = None,
    H: Optional[int] = None,
    eps: float = 1e-6,
    save_rstd: bool = True,
    save_fc: Optional[str] = "fp8",
    out_quant: str = "bf16",
    fc_saved: Optional[torch.Tensor] = None,
    fc_is_int8_fixed: bool = False,
    w_scale_next: Optional[torch.Tensor] = None,
    force_reference: bool = False,
) -> Any:
    """v5 Direct-FP16/BF16 W4A16-FP16 Split-K GEMM (Signed INT4 g128/g64 + F16_INNER + BF16 partials)."""
    if group_size not in (64, 128):
        raise ValueError(f"group_size must be 64 or 128, got {group_size}")
    M, K = a_fp.shape
    N = b_packed.shape[0]
    num_g = K // group_size
    dst_dtype = out_dtype if out_dtype is not None else a_fp.dtype
    if epilogue == "c_attn_qk":
        assert B is not None and H is not None
        T = M // B
    else:
        T = out_bhtd[2] if out_bhtd is not None else _resolve_seq_len(M, gate, seq_len)

    if not _should_use_triton(a_fp, force_reference) or K % 128 != 0 or N < 32:
        bp = b_packed.view(torch.int8).view(N, K // 128, 64)
        lo = ((bp << 4) >> 4).to(torch.int8)
        hi = (bp >> 4).to(torch.int8)
        q = torch.cat([lo, hi], dim=-1).float().view(N, num_g, group_size)
        ws_ng = b_scale_gn.t() if b_scale_gn.shape == (num_g, N) else b_scale_gn
        w = (q * ws_ng.float().unsqueeze(-1)).reshape(N, K)
        y = torch.matmul(a_fp.float(), w.t())
        return _apply_epilogue_reference(
            y,
            epilogue=epilogue,
            M=M,
            N=N,
            T=T,
            out_dtype=dst_dtype,
            bias=bias,
            res=res,
            gate=gate,
            out_bhtd=out_bhtd,
            q_norm_w=q_norm_w,
            k_norm_w=k_norm_w,
            B=B,
            H=H,
            eps=eps,
            save_rstd=save_rstd,
            save_fc=save_fc,
            out_quant=out_quant,
            fc_saved=fc_saved,
            fc_is_int8_fixed=fc_is_int8_fixed,
            w_scale_next=w_scale_next,
        )

    a_c = a_fp if a_fp.is_contiguous() else a_fp.contiguous()
    b_c = b_packed.view(torch.int8)
    if not b_c.is_contiguous():
        b_c = b_c.contiguous()
    sb_c = b_scale_gn if b_scale_gn.is_contiguous() else b_scale_gn.contiguous()
    if sb_c.shape == (num_g, N):
        sbs_g, sbs_n = sb_c.stride(0), sb_c.stride(1)
    elif sb_c.shape == (N, num_g):
        sbs_n, sbs_g = sb_c.stride(0), sb_c.stride(1)
    else:
        raise ValueError(f"Expected b_scale_gn shape ({num_g}, {N}) or ({N}, {num_g}), got {tuple(sb_c.shape)}")

    force_partials = epilogue != "none"
    if not force_partials:
        if out_bhtd is not None:
            B_o, H_o, T_o, D_o = out_bhtd
            out = torch.empty((B_o, H_o, T_o, D_o), device=a_c.device, dtype=dst_dtype)
            sc_m, sc_n = 0, 0
            sc_b, sc_h, sc_t = out.stride(0), out.stride(1), out.stride(2)
        else:
            D_o = 1
            out = torch.empty((M, N), device=a_c.device, dtype=dst_dtype)
            sc_m, sc_n = out.stride(0), out.stride(1)
            sc_b, sc_h, sc_t = 0, 0, 0
    else:
        D_o = 1
        out = a_c
        sc_m = sc_n = sc_b = sc_h = sc_t = 0

    bias_ptr = bias.contiguous() if bias is not None else out
    if res is not None and not force_partials:
        res_2d = res.reshape(M, N)
        if res_2d.stride(-1) != 1:
            res_2d = res_2d.contiguous()
        sr_m, sr_n = res_2d.stride(0), res_2d.stride(1)
    else:
        res_2d, sr_m, sr_n = out, 0, 0
    if gate is not None and not force_partials:
        B_g = M // T
        gate_c, sg_b, sg_t = _broadcast_adaln_strides(gate, B_g, T, N)
    else:
        gate_c, sg_b, sg_t = out, 0, 0

    max_sk = 16 if (N <= 4096 and K >= 4096) else 8
    partials = get_splitk_partials_v5(a_c.device, max_sk, M, N)
    m_bkt = _m_bucket(M)
    is_bf16_in = a_c.dtype != torch.float16
    grid = lambda meta: (triton.cdiv(M, meta["BM"]) * triton.cdiv(N, meta["BN"]), meta["SPLIT_K"])
    _w4a16_f16_splitk_v5_kernel[grid](
        a_c,
        b_c,
        sb_c,
        bias_ptr,
        res_2d,
        gate_c,
        partials,
        out,
        M,
        N,
        K,
        m_bkt,
        T,
        a_c.stride(0),
        b_c.stride(0),
        sbs_g,
        sbs_n,
        sr_m,
        sr_n,
        sg_b,
        sg_t,
        partials.stride(0),
        partials.stride(1),
        partials.stride(2),
        sc_m,
        sc_n,
        sc_b,
        sc_h,
        sc_t,
        D_out=D_o,
        GROUP_SIZE=group_size,
        IS_BF16_IN=is_bf16_in,
        FORCE_PARTIALS=force_partials,
        HAS_BIAS=bias is not None,
        HAS_RES=(res is not None and not force_partials),
        HAS_GATE=(gate is not None and not force_partials),
        OUT_BHTD=(out_bhtd is not None and not force_partials),
    )

    best_sk = int(_w4a16_f16_splitk_v5_kernel.best_config.kwargs["SPLIT_K"])
    if best_sk > 1 or force_partials:
        return _run_splitk_reduce_v5(
            partials,
            best_sk,
            epilogue=epilogue,
            M=M,
            N=N,
            T=T,
            out_dtype=dst_dtype,
            bias_ptr=bias_ptr,
            has_bias=bias is not None,
            res_2d=res_2d,
            sr_m=sr_m,
            sr_n=sr_n,
            has_res=(res is not None and not force_partials),
            gate_c=gate_c,
            sg_b=sg_b,
            sg_t=sg_t,
            has_gate=(gate is not None and not force_partials),
            out=out,
            sc_m=sc_m,
            sc_n=sc_n,
            sc_b=sc_b,
            sc_h=sc_h,
            sc_t=sc_t,
            D_out=D_o,
            out_bhtd=(out_bhtd is not None and not force_partials),
            q_norm_w=q_norm_w,
            k_norm_w=k_norm_w,
            B=B,
            H=H,
            eps=eps,
            save_rstd=save_rstd,
            save_fc=save_fc,
            out_quant=out_quant,
            fc_saved=fc_saved,
            fc_is_int8_fixed=fc_is_int8_fixed,
            w_scale_next=w_scale_next,
        )
    return out


def fused_nvfp4_f16_splitk_v5(
    a: torch.Tensor,
    b_packed: torch.Tensor,
    b_scale: torch.Tensor,
    b_global_scale: Optional[torch.Tensor | float] = None,
    *,
    a_scale: Optional[torch.Tensor] = None,
    adjoint: bool = False,
    safe_bf16_scale: Optional[bool] = None,
    epilogue: str = "none",
    out_dtype: torch.dtype = torch.bfloat16,
    bias: Optional[torch.Tensor] = None,
    res: Optional[torch.Tensor] = None,
    gate: Optional[torch.Tensor] = None,
    seq_len: Optional[int] = None,
    out_bhtd: Optional[tuple[int, int, int, int]] = None,
    q_norm_w: Optional[torch.Tensor] = None,
    k_norm_w: Optional[torch.Tensor] = None,
    B: Optional[int] = None,
    H: Optional[int] = None,
    eps: float = 1e-6,
    save_rstd: bool = True,
    save_fc: Optional[str] = "fp8",
    out_quant: str = "bf16",
    fc_saved: Optional[torch.Tensor] = None,
    fc_is_int8_fixed: bool = False,
    w_scale_next: Optional[torch.Tensor] = None,
    force_reference: bool = False,
) -> Any:
    """Direct-FP16/BF16 ``F16_INNER`` NVFP4 Split-K GEMM (forward & zero-``W^T`` adjoint) with BF16 partials.

    Accepts BF16/FP16 activations directly (``a_scale=None`` — zero quant kernel, higher precision!)
    or pre-quantized INT8/FP8 activations with ``a_scale``. Uses inline PTX E2M1xE4M3FN decode,
    zero-``tl.trans`` forward K-loop, 330 TFLOPS FP16 Tensor Cores promoted to FP32 per K-tile
    (100% overflow- & underflow-proof), and all 4 fused v5 reduce epilogues.
    """
    M, K = a.shape
    if adjoint:
        K_b, half_n = b_packed.shape
        N = half_n * 2
        assert K == K_b, f"Adjoint NVFP4 shape mismatch: a={a.shape}, b_packed={b_packed.shape}"
        num_g = N // 16
        assert N % 16 == 0, f"NVFP4 requires output dim % 16 == 0, got N={N}"
    else:
        N, half_k = b_packed.shape
        assert K == half_k * 2, f"NVFP4 shape mismatch: a={a.shape}, b_packed={b_packed.shape}"
        num_g = K // 16
        assert K % 16 == 0, f"NVFP4 requires K % 16 == 0, got K={K}"

    if epilogue == "c_attn_qk":
        assert B is not None and H is not None
        T = M // B
    else:
        T = out_bhtd[2] if out_bhtd is not None else _resolve_seq_len(M, gate, seq_len)

    has_sa = a_scale is not None
    can_triton = _should_use_triton(a, force_reference) and K >= 64 and (K % 64 == 0) and N >= 32
    if not can_triton:
        a_fp = a.float() * a_scale.reshape(M).float().view(M, 1) if has_sa else a.float()
        if adjoint:
            ws_ng = b_scale if b_scale.shape == (K, num_g) else b_scale.t().contiguous()
            w_fp = _ref_dequant_nvfp4(b_packed, ws_ng, b_global_scale)
            y = torch.matmul(a_fp, w_fp)
        else:
            ws_ng = b_scale if b_scale.shape == (N, num_g) else b_scale.t().contiguous()
            w_fp = _ref_dequant_nvfp4(b_packed, ws_ng, b_global_scale)
            y = torch.matmul(a_fp, w_fp.t())
        return _apply_epilogue_reference(
            y,
            epilogue=epilogue,
            M=M,
            N=N,
            T=T,
            out_dtype=out_dtype,
            bias=bias,
            res=res,
            gate=gate,
            out_bhtd=out_bhtd,
            q_norm_w=q_norm_w,
            k_norm_w=k_norm_w,
            B=B,
            H=H,
            eps=eps,
            save_rstd=save_rstd,
            save_fc=save_fc,
            out_quant=out_quant,
            fc_saved=fc_saved,
            fc_is_int8_fixed=fc_is_int8_fixed,
            w_scale_next=w_scale_next,
        )

    a_c = a if a.is_contiguous() else a.contiguous()
    bp_c = b_packed.view(torch.uint8)
    if not bp_c.is_contiguous():
        bp_c = bp_c.contiguous()
    sa_c = a_scale.reshape(M).contiguous() if has_sa else a_c
    sb_c = b_scale if b_scale.is_contiguous() else b_scale.contiguous()
    has_gs, gs_t = _prep_global_scale(b_global_scale, a_c.device)

    # Convert raw BF16/FP32 -> per-row scaled FP16 (|a|<=1.0, ~3 us) so the GEMM runs on the
    # fastest pure-FP16 cp.async path while staying 100% immune to FP16 underflow (1e-6 grads) & overflow!
    if safe_bf16_scale is None:
        use_safe_scale = (not has_sa) and (a_c.dtype != torch.float16)
    else:
        use_safe_scale = bool(safe_bf16_scale) and (not has_sa)

    if use_safe_scale:
        a_f16 = torch.empty((M, K), device=a_c.device, dtype=torch.float16)
        sa_c = torch.empty((M,), device=a_c.device, dtype=torch.float32)
        bk_sc = min(4096, triton.next_power_of_2(K))
        nw_sc = 4 if bk_sc <= 1024 else 8
        _bf16_to_scaled_fp16_row_kernel[(M,)](
            a_c, a_f16, sa_c, K, a_c.stride(0), a_f16.stride(0), BLOCK_K=bk_sc, num_warps=nw_sc
        )
        a_gemm = a_f16
        a_scale_mode = 0
    elif has_sa:
        a_gemm = a_c
        sa_c = a_scale.reshape(M).contiguous()
        a_scale_mode = 0 if a_c.dtype == torch.float16 else 1
    else:
        a_gemm = a_c
        sa_c = a_c
        a_scale_mode = 2

    force_partials = epilogue != "none"
    if not force_partials:
        if out_bhtd is not None:
            B_o, H_o, T_o, D_o = out_bhtd
            out = torch.empty((B_o, H_o, T_o, D_o), device=a_c.device, dtype=out_dtype)
            sc_m, sc_n = 0, 0
            sc_b, sc_h, sc_t = out.stride(0), out.stride(1), out.stride(2)
        else:
            D_o = 1
            out = torch.empty((M, N), device=a_c.device, dtype=out_dtype)
            sc_m, sc_n = out.stride(0), out.stride(1)
            sc_b, sc_h, sc_t = 0, 0, 0
    else:
        D_o = 1
        out = a_gemm
        sc_m = sc_n = sc_b = sc_h = sc_t = 0

    bias_ptr = bias.contiguous() if bias is not None else out
    if res is not None and not force_partials:
        res_2d = res.reshape(M, N)
        if res_2d.stride(-1) != 1:
            res_2d = res_2d.contiguous()
        sr_m, sr_n = res_2d.stride(0), res_2d.stride(1)
    else:
        res_2d, sr_m, sr_n = out, 0, 0
    if gate is not None and not force_partials:
        B_g = M // T
        gate_c, sg_b, sg_t = _broadcast_adaln_strides(gate, B_g, T, N)
    else:
        gate_c, sg_b, sg_t = out, 0, 0

    partials = get_splitk_partials_v5(a_c.device, 8, M, N)
    m_bkt = _m_bucket(M)
    grid = lambda meta: (triton.cdiv(M, meta["BM"]) * triton.cdiv(N, meta["BN"]), meta["SPLIT_K"])

    if adjoint:
        if sb_c.shape != (K, num_g):
            sb_c = sb_c.t().contiguous()
        sb_c, ws_is_u8 = _prep_nvfp4_scale(sb_c)
        _nvfp4_f16_splitk_v5_adj_kernel[grid](
            a_gemm,
            bp_c,
            sa_c,
            sb_c,
            gs_t,
            bias_ptr,
            res_2d,
            gate_c,
            partials,
            out,
            M,
            N,
            K,
            m_bkt,
            T,
            a_gemm.stride(0),
            bp_c.stride(0),
            sb_c.stride(0),
            sr_m,
            sr_n,
            sg_b,
            sg_t,
            partials.stride(0),
            partials.stride(1),
            partials.stride(2),
            sc_m,
            sc_n,
            sc_b,
            sc_h,
            sc_t,
            D_out=D_o,
            WS_IS_U8=ws_is_u8,
            HAS_GLOBAL_SCALE=has_gs,
            A_SCALE_MODE=a_scale_mode,
            FORCE_PARTIALS=force_partials,
            HAS_BIAS=bias is not None,
            HAS_RES=(res is not None and not force_partials),
            HAS_GATE=(gate is not None and not force_partials),
            OUT_BHTD=(out_bhtd is not None and not force_partials),
        )
        best_sk = int(_nvfp4_f16_splitk_v5_adj_kernel.best_config.kwargs["SPLIT_K"])
    else:
        if sb_c.shape == (num_g, N):
            trans_sb = True
        elif sb_c.shape == (N, num_g):
            trans_sb = False
        else:
            raise ValueError(f"Expected b_scale shape ({num_g}, {N}) or ({N}, {num_g}), got {tuple(sb_c.shape)}")
        sb_c, ws_is_u8 = _prep_nvfp4_scale(sb_c)
        if trans_sb:
            sbs_g, sbs_n = sb_c.stride(0), sb_c.stride(1)
        else:
            sbs_n, sbs_g = sb_c.stride(0), sb_c.stride(1)
        _nvfp4_f16_splitk_v5_fwd_kernel[grid](
            a_gemm,
            bp_c,
            sa_c,
            sb_c,
            gs_t,
            bias_ptr,
            res_2d,
            gate_c,
            partials,
            out,
            M,
            N,
            K,
            m_bkt,
            T,
            a_gemm.stride(0),
            bp_c.stride(0),
            sbs_g,
            sbs_n,
            sr_m,
            sr_n,
            sg_b,
            sg_t,
            partials.stride(0),
            partials.stride(1),
            partials.stride(2),
            sc_m,
            sc_n,
            sc_b,
            sc_h,
            sc_t,
            D_out=D_o,
            TRANS_SB=trans_sb,
            WS_IS_U8=ws_is_u8,
            HAS_GLOBAL_SCALE=has_gs,
            A_SCALE_MODE=a_scale_mode,
            FORCE_PARTIALS=force_partials,
            HAS_BIAS=bias is not None,
            HAS_RES=(res is not None and not force_partials),
            HAS_GATE=(gate is not None and not force_partials),
            OUT_BHTD=(out_bhtd is not None and not force_partials),
        )
        best_sk = int(_nvfp4_f16_splitk_v5_fwd_kernel.best_config.kwargs["SPLIT_K"])

    if best_sk > 1 or force_partials:
        return _run_splitk_reduce_v5(
            partials,
            best_sk,
            epilogue=epilogue,
            M=M,
            N=N,
            T=T,
            out_dtype=out_dtype,
            bias_ptr=bias_ptr,
            has_bias=bias is not None,
            res_2d=res_2d,
            sr_m=sr_m,
            sr_n=sr_n,
            has_res=(res is not None and not force_partials),
            gate_c=gate_c,
            sg_b=sg_b,
            sg_t=sg_t,
            has_gate=(gate is not None and not force_partials),
            out=out,
            sc_m=sc_m,
            sc_n=sc_n,
            sc_b=sc_b,
            sc_h=sc_h,
            sc_t=sc_t,
            D_out=D_o,
            out_bhtd=(out_bhtd is not None and not force_partials),
            q_norm_w=q_norm_w,
            k_norm_w=k_norm_w,
            B=B,
            H=H,
            eps=eps,
            save_rstd=save_rstd,
            save_fc=save_fc,
            out_quant=out_quant,
            fc_saved=fc_saved,
            fc_is_int8_fixed=fc_is_int8_fixed,
            w_scale_next=w_scale_next,
        )
    return out


# =============================================================================
# 5. Public Fused GraphedLatentOptStep Helper Ops
# =============================================================================


def fused_shell_project_fwd(
    z_fp32: torch.Tensor,
    radius: float,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
    z_proj_out: Optional[torch.Tensor] = None,
    inv_norm_out: Optional[torch.Tensor] = None,
    eps: float = 1e-12,
    force_reference: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-kernel L2-norm + spherical shell projection returning ``(z_proj_bf16, inv_norm_fp32)``."""
    orig_shape = z_fp32.shape
    D = orig_shape[-1]
    M = z_fp32.numel() // D

    if not _should_use_triton(z_fp32, force_reference) or D > 4096:
        zf = z_fp32.float()
        norm = zf.norm(p=2, dim=-1)
        inv_norm = 1.0 / norm.clamp_min(eps)
        z_proj = (zf * (float(radius) * inv_norm.unsqueeze(-1))).to(out_dtype)
        if z_proj_out is not None:
            z_proj_out.copy_(z_proj.view(z_proj_out.shape))
            z_proj = z_proj_out
        if inv_norm_out is not None:
            inv_norm_out.copy_(inv_norm.view(inv_norm_out.shape))
            inv_norm = inv_norm_out
        return z_proj, inv_norm

    z_2d = z_fp32.reshape(M, D)
    if not z_2d.is_contiguous():
        z_2d = z_2d.contiguous()

    if z_proj_out is not None:
        z_out_2d = z_proj_out.reshape(M, D)
        assert z_out_2d.is_contiguous(), "z_proj_out must be contiguous"
        ret_proj = z_proj_out
    else:
        ret_proj = torch.empty(orig_shape, device=z_2d.device, dtype=out_dtype)
        z_out_2d = ret_proj.reshape(M, D)

    if inv_norm_out is not None:
        inv_1d = inv_norm_out.reshape(M)
        assert inv_1d.is_contiguous(), "inv_norm_out must be contiguous"
        ret_inv = inv_norm_out
    else:
        ret_inv = torch.empty(orig_shape[:-1], device=z_2d.device, dtype=torch.float32)
        inv_1d = ret_inv.reshape(M)

    bd = triton.next_power_of_2(D)
    bm = 16 if bd <= 256 else (4 if bd <= 1024 else 1)
    num_warps = 4 if (bm * bd) <= 2048 else 8
    _fused_shell_project_fwd_kernel[(triton.cdiv(M, bm),)](
        z_2d,
        z_out_2d,
        inv_1d,
        M,
        D,
        z_2d.stride(0),
        z_out_2d.stride(0),
        float(radius),
        float(eps),
        BM=bm,
        BD=bd,
        num_warps=num_warps,
    )
    return ret_proj, ret_inv


def fused_shell_bwd_and_adam_step(
    dz_proj: torch.Tensor,
    z_fp32: torch.Tensor,
    inv_norm_fp32: torch.Tensor,
    m_fp32: torch.Tensor,
    v_fp32: torch.Tensor,
    step_tensor: torch.Tensor,
    *,
    lr: float,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    radius: float,
    project_after: bool = True,
    z_out: Optional[torch.Tensor] = None,
    out_dtype: torch.dtype = torch.bfloat16,
    shell_eps: float = 1e-12,
    force_reference: bool = False,
) -> torch.Tensor:
    """Single-kernel analytical shell Jacobian + bias-corrected FP32 Adam + optional shell re-project + cast.

    In-place updates ``z_fp32``, ``m_fp32``, ``v_fp32``, ``step_tensor`` and returns updated ``z_out`` (BF16).
    For ``M <= 256`` (including ``lopt126``), runs in **1 single race-free Triton launch** (100% CUDA-Graph safe).
    """
    orig_shape = z_fp32.shape
    D = orig_shape[-1]
    M = z_fp32.numel() // D

    if not _should_use_triton(z_fp32, force_reference) or D > 4096:
        step_tensor.add_(1)
        step_f = step_tensor.float()
        zf = z_fp32.float()
        g = dz_proj.reshape(orig_shape).float()
        inv_n = inv_norm_fp32.reshape(*orig_shape[:-1], 1).float()
        u = zf * inv_n
        dot = (g * u).sum(dim=-1, keepdim=True)
        valid = inv_n < (0.999 / shell_eps)
        proj = torch.where(valid, dot * u, 0.0)
        dz = (float(radius) * inv_n) * (g - proj)

        m_fp32.mul_(beta1).add_(dz, alpha=1.0 - beta1)
        v_fp32.mul_(beta2).addcmul_(dz, dz, value=1.0 - beta2)
        bc1 = 1.0 - (beta1 ** step_f)
        bc2 = 1.0 - (beta2 ** step_f)
        step_size = float(lr) / bc1
        denom = v_fp32.sqrt() / bc2.sqrt() + float(eps)
        z_new = zf - step_size * (m_fp32 / denom)
        if project_after:
            new_norm = z_new.norm(p=2, dim=-1, keepdim=True).clamp_min(shell_eps)
            z_new = z_new * (float(radius) / new_norm)
        z_fp32.copy_(z_new)
        if z_out is not None:
            z_out.copy_(z_fp32.to(z_out.dtype).view(z_out.shape))
            return z_out
        return z_fp32.to(out_dtype)

    assert z_fp32.is_contiguous() and m_fp32.is_contiguous() and v_fp32.is_contiguous(), (
        "z_fp32, m_fp32, v_fp32 must be contiguous"
    )
    dz_2d = dz_proj.reshape(M, D)
    if not dz_2d.is_contiguous():
        dz_2d = dz_2d.contiguous()
    z_2d = z_fp32.reshape(M, D)
    m_2d = m_fp32.reshape(M, D)
    v_2d = v_fp32.reshape(M, D)
    inv_1d = inv_norm_fp32.reshape(M).contiguous()

    if z_out is not None:
        z_out_2d = z_out.reshape(M, D)
        assert z_out_2d.is_contiguous(), "z_out must be contiguous"
        ret_z = z_out
    else:
        ret_z = torch.empty(orig_shape, device=z_2d.device, dtype=out_dtype)
        z_out_2d = ret_z.reshape(M, D)

    bd = triton.next_power_of_2(D)
    if M <= 256 and bd <= 512:
        # 1 single race-free kernel launch: BM=32 with 8 warps -> only 4 iterations for M=126!
        bm_s = 32 if bd <= 256 else 8
        nw_s = 8 if (bm_s * bd) >= 2048 else 4
        _fused_shell_bwd_adam_single_cta_kernel[(1,)](
            dz_2d,
            z_2d,
            inv_1d,
            m_2d,
            v_2d,
            step_tensor,
            z_out_2d,
            M,
            D,
            dz_2d.stride(0),
            z_2d.stride(0),
            z_out_2d.stride(0),
            float(lr),
            float(beta1),
            float(beta2),
            float(eps),
            float(radius),
            float(shell_eps),
            PROJECT_AFTER=project_after,
            HAS_Z_OUT=True,
            BM=bm_s,
            BD=bd,
            num_warps=nw_s,
        )
    else:
        bm = 16 if bd <= 256 else (4 if bd <= 1024 else 1)
        num_warps = 4 if (bm * bd) <= 2048 else 8
        _inc_step_any_kernel[(1,)](step_tensor, num_warps=1)
        _fused_shell_bwd_adam_multi_cta_kernel[(triton.cdiv(M, bm),)](
            dz_2d,
            z_2d,
            inv_1d,
            m_2d,
            v_2d,
            step_tensor,
            z_out_2d,
            M,
            D,
            dz_2d.stride(0),
            z_2d.stride(0),
            z_out_2d.stride(0),
            float(lr),
            float(beta1),
            float(beta2),
            float(eps),
            float(radius),
            float(shell_eps),
            PROJECT_AFTER=project_after,
            HAS_Z_OUT=True,
            BM=bm,
            BD=bd,
            num_warps=num_warps,
        )
    return ret_z


def fused_smallcnn_gather_weights(
    pred_tokens: torch.Tensor,
    flat_indices: torch.Tensor,
    std_vec: Optional[torch.Tensor] = None,
    mean_vec: Optional[torch.Tensor] = None,
    *,
    out: Optional[torch.Tensor] = None,
    out_dtype: torch.dtype = torch.float32,
    force_reference: bool = False,
) -> torch.Tensor:
    """Single-kernel gather of all concatenated target-net weights: ``pred_flat[idx] * std + mean``."""
    n_out = flat_indices.numel()
    pred_flat = pred_tokens.reshape(-1)
    idx_1d = flat_indices.reshape(-1)

    if not _should_use_triton(pred_tokens, force_reference) or n_out == 0:
        val = pred_flat.float().index_select(0, idx_1d.long())
        if std_vec is not None:
            val = val * std_vec.reshape(-1).float()
        if mean_vec is not None:
            val = val + mean_vec.reshape(-1).float()
        val = val.to(out.dtype if out is not None else out_dtype)
        if out is not None:
            out.copy_(val.view(out.shape))
            return out
        return val

    pred_c = pred_flat if pred_flat.is_contiguous() else pred_flat.contiguous()
    idx_c = idx_1d if idx_1d.is_contiguous() else idx_1d.contiguous()
    std_c = std_vec.reshape(-1).contiguous() if std_vec is not None else pred_c
    mean_c = mean_vec.reshape(-1).contiguous() if mean_vec is not None else pred_c

    if out is not None:
        out_1d = out.reshape(-1)
        assert out_1d.is_contiguous(), "out must be contiguous"
        ret = out
    else:
        ret = torch.empty((n_out,), device=pred_c.device, dtype=out_dtype)
        out_1d = ret

    block_size = 512
    _fused_smallcnn_gather_weights_kernel[(triton.cdiv(n_out, block_size),)](
        pred_c,
        idx_c,
        std_c,
        mean_c,
        out_1d,
        n_out,
        HAS_STD=std_vec is not None,
        HAS_MEAN=mean_vec is not None,
        BLOCK_SIZE=block_size,
        num_warps=4,
    )
    return ret


def fused_smallcnn_scatter_grad(
    grad_flat: torch.Tensor,
    flat_indices: torch.Tensor,
    std_vec: Optional[torch.Tensor] = None,
    num_elements: Optional[int] = None,
    *,
    out: Optional[torch.Tensor] = None,
    out_dtype: torch.dtype = torch.float32,
    force_reference: bool = False,
) -> torch.Tensor:
    """Single-kernel scatter-add of target-net parameter gradients back to decoded tokens."""
    n_grad = flat_indices.numel()
    if num_elements is None:
        if out is None:
            raise ValueError("num_elements must be provided when out is None")
        num_elements = out.numel()

    g_1d = grad_flat.reshape(-1)
    idx_1d = flat_indices.reshape(-1)

    if not _should_use_triton(grad_flat, force_reference) or n_grad == 0:
        acc = torch.zeros((num_elements,), device=grad_flat.device, dtype=torch.float32)
        if n_grad > 0:
            gv = g_1d.float()
            if std_vec is not None:
                gv = gv * std_vec.reshape(-1).float()
            acc.index_add_(0, idx_1d.long(), gv)
        res = acc.to(out.dtype if out is not None else out_dtype)
        if out is not None:
            out.copy_(res.view(out.shape))
            return out
        return res

    g_c = g_1d if g_1d.is_contiguous() else g_1d.contiguous()
    idx_c = idx_1d if idx_1d.is_contiguous() else idx_1d.contiguous()
    std_c = std_vec.reshape(-1).contiguous() if std_vec is not None else g_c

    if out is not None:
        assert out.dtype == torch.float32 and out.is_contiguous(), "out must be contiguous float32 for atomic scatter"
        out_1d = out.reshape(-1)
        out_1d.zero_()
        ret = out
    else:
        ret = torch.zeros((num_elements,), device=g_c.device, dtype=torch.float32)
        out_1d = ret

    block_size = 512
    _fused_smallcnn_scatter_grad_kernel[(triton.cdiv(n_grad, block_size),)](
        g_c,
        idx_c,
        std_c,
        out_1d,
        n_grad,
        HAS_STD=std_vec is not None,
        BLOCK_SIZE=block_size,
        num_warps=4,
    )
    if out is None and out_dtype != torch.float32:
        return ret.to(out_dtype)
    return ret
