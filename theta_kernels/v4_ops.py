"""v4 Ultra-fast, multi-arch (SM 7.5 / 8.6 / 8.9+), CUDA-Graph-safe Triton kernels for Theta.

Implements the Round 4 (v4) kernel suite on top of ``triton_ops.py`` / ``fast_ops.py`` / ``v3_ops.py``:
1. Cached device-capability & shared-memory helpers (``_get_cc``, ``_max_smem``, ``prune_configs_for_sm``)
   for automatic multi-arch SMEM pruning (64 KB Turing SM 7.5, 101 KB Ampere/Ada SM 8.6/8.9).
2. Fused ``c_attn`` GEMM + exact FP32 QK-RMSNorm (``fused_c_attn_qk_rmsnorm``) writing contiguous
   ``[B, H, T, D]`` Q/K/V (and optional ``q_rstd``, ``k_rstd``) directly with zero ``[B, T, 3C]`` QKV HBM.
3. Fused ``c_attn`` GEMM + SageAttention QKV prep (``fused_c_attn_sage_prep``) outputting per-64-token
   INT8 Q/K (with ``sm_scale_log2`` folded into ``q_s``) and FP16 or per-block FP8 V.
4. SageAttention v4 (``fused_sage_attention_v4``) supporting FP16 V (SM 7.5/8.6/8.9) and FP8 PV (SM 8.9+),
   ``EVEN_T`` fast inner loop, arbitrary ``T`` (including ``T=126``), and optional ``save_lse``.
5. Fused Group-128 FP8 MLP forward & backward (``fused_cfc_gelu_g128_fp8``, ``fused_g128_fp8_matmul``,
   ``fused_cproj_bwd_gelu_bwd_g128_fp8``, ``fused_g128_fp8_adjoint_matmul``).
6. Zero-BF16-roundtrip INT8 MLP helpers (``fused_int8_matmul_fp8_out``, ``fused_gelu_quant_from_fp8``,
   ``fused_fp8_to_int8_row_quant``) and universal SM 7.5/8.6/8.9 fixed-scale INT8 ``fc_out`` saving
   (``fused_gelu_quant_save_int8_fixed``, ``fused_gelu_bwd_quant_from_int8_fixed``).
7. On-the-fly single-buffer W4 -> INT8 & NVFP4 -> INT8 forward and transposed backward unpackers
   (``_W4_SCRATCH``, ``get_w4_scratch``, ``unpack_w4_signed_to_int8``, ``unpack_w4_signed_to_int8_transposed``,
   ``unpack_nvfp4_to_int8``, ``unpack_nvfp4_to_int8_transposed``).
8. Non-atomic L2-resident Split-K GEMMs for small ``M <= 256`` (``fused_int8_splitk_l2_matmul``,
   ``fused_fp8_splitk_l2_matmul``, ``fused_adjoint_int8_splitk_l2_matmul``,
   ``fused_adjoint_fp8_splitk_l2_matmul``, ``fused_w4a8_coalesced_splitk_l2_matmul``).
9. Fused backward ``adaln_ln_bwd_add`` + ``mul_gate_quant`` (``fused_adaln_ln_bwd_add_mul_gate_quant``).
10. Fused final LayerNorm + AdaLN forward & backward (``fused_ln_adaln_out``, ``fused_ln_adaln_out_bwd``).
11. Fused CUDA-Graph-capturable Adam step + BF16/FP16 cast (``fused_adam_step_bf16_cast``).
"""

from __future__ import annotations

import math
from typing import Any, Optional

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


__all__ = [
    "_get_cc",
    "_max_smem",
    "prune_configs_for_sm",
    "fused_c_attn_qk_rmsnorm",
    "fused_c_attn_sage_prep",
    "fused_sage_attention_v4",
    "fused_cfc_gelu_g128_fp8",
    "fused_g128_fp8_matmul",
    "fused_cproj_bwd_gelu_bwd_g128_fp8",
    "fused_g128_fp8_adjoint_matmul",
    "fused_int8_matmul_fp8_out",
    "fused_gelu_quant_from_fp8",
    "fused_fp8_to_int8_row_quant",
    "fused_gelu_quant_save_int8_fixed",
    "fused_gelu_bwd_quant_from_int8_fixed",
    "_W4_SCRATCH",
    "get_w4_scratch",
    "compute_w4_signed_col_scale",
    "compute_nvfp4_col_scale",
    "unpack_w4_signed_to_int8",
    "unpack_w4_signed_to_int8_transposed",
    "unpack_nvfp4_to_int8",
    "unpack_nvfp4_to_int8_transposed",
    "fused_int8_splitk_l2_matmul",
    "fused_fp8_splitk_l2_matmul",
    "fused_adjoint_int8_splitk_l2_matmul",
    "fused_adjoint_fp8_splitk_l2_matmul",
    "fused_w4a8_coalesced_splitk_l2_matmul",
    "fused_nvfp4_fp8_splitk_l2_matmul",
    "fused_adaln_ln_bwd_add_mul_gate_quant",
    "fused_ln_adaln_out",
    "fused_ln_adaln_out_bwd",
    "fused_adam_step_bf16_cast",
]


_LN2: float = 0.6931471805599453


# =============================================================================
# 1. Device Capability, SMEM Helper & Autotune Config Pruning
# =============================================================================

_CC_CACHE: dict[int, tuple[int, int]] = {}
_SMEM_CACHE: dict[int, int] = {}


def _dev_index(device: Optional[torch.device | int]) -> int:
    if device is None:
        return torch.cuda.current_device() if torch.cuda.is_available() else -1
    if isinstance(device, int):
        return device
    if device.type != "cuda":
        return -1
    return device.index if device.index is not None else torch.cuda.current_device()


def _get_cc(device: Optional[torch.device | int] = None) -> tuple[int, int]:
    """Return cached ``(major, minor)`` CUDA compute capability for ``device``."""
    idx = _dev_index(device)
    if idx < 0:
        return (0, 0)
    cc = _CC_CACHE.get(idx)
    if cc is None:
        cc = torch.cuda.get_device_capability(idx)
        _CC_CACHE[idx] = cc
    return cc


def _max_smem(device: Optional[torch.device | int] = None) -> int:
    """Return cached max per-CTA shared memory (bytes) for ``device``."""
    idx = _dev_index(device)
    if idx < 0:
        return 49152
    smem = _SMEM_CACHE.get(idx)
    if smem is None:
        props = torch.cuda.get_device_properties(idx)
        optin = getattr(props, "shared_memory_per_block_optin", None)
        if isinstance(optin, int) and optin > 0:
            smem = optin
        else:
            cc = _get_cc(idx)
            if cc < (8, 0):
                smem = 65536
            elif cc in ((8, 6), (8, 9)):
                smem = 101376
            else:
                smem = 166912
        _SMEM_CACHE[idx] = smem
    return smem


def _estimate_config_smem(
    cfg: Any, named_args: dict[str, Any], kwargs: dict[str, Any], cc: tuple[int, int] = (8, 9)
) -> int:
    """Conservative SMEM byte estimate for a Triton autotune config."""
    ckw = cfg.kwargs
    num_stages = int(getattr(cfg, "num_stages", 2))
    # On SM 8.0+ (cp.async), Triton pipelines num_stages - 1 buffers in SMEM; on SM 7.5 use num_stages.
    eff_stages = max(num_stages - 1, 1) if cc >= (8, 0) else num_stages
    bm = int(ckw.get("BM", kwargs.get("BM", named_args.get("BM", 64))))
    bn = int(ckw.get("BN", kwargs.get("BN", named_args.get("BN", kwargs.get("D", 128)))))
    bk = int(ckw.get("BK", kwargs.get("BK", named_args.get("BK", 64))))

    # Attention kernels (Q_ptr + K_ptr + V_ptr)
    if "Q_ptr" in named_args and "V_ptr" in named_args:
        d = int(kwargs.get("D", ckw.get("D", 128)))
        v_bytes = 1 if kwargs.get("V_FP8", False) else 2
        # Q resident + pipelined K (int8) & V (fp8 or fp16)
        return bm * d + eff_stages * bn * d * (1 + v_bytes) + 4096

    # W4A8 packed GEMM (reads 128 cols of A int8 + 64 packed bytes of B int8 per stage)
    if "B_packed_ptr" in named_args or "GROUP_SIZE" in kwargs:
        return eff_stages * (bm * 128 + bn * 64) + 4096

    # General INT8 / FP8 GEMM
    elem_a = 1
    elem_b = 1
    a_t = named_args.get("A_ptr")
    b_t = named_args.get("B_ptr", named_args.get("W_ptr"))
    if isinstance(a_t, torch.Tensor):
        elem_a = a_t.element_size()
    if isinstance(b_t, torch.Tensor):
        elem_b = b_t.element_size()
    return eff_stages * (bm * bk * elem_a + bn * bk * elem_b) + 4096


def prune_configs_for_sm(configs: list[Any], named_args: dict[str, Any], **kwargs: Any) -> list[Any]:
    """Filter Triton autotune configs by device SMEM budget, SM generation, FP8 f16acc BK, EVEN_K, and Split-K."""
    dev: Optional[torch.device] = None
    for v in named_args.values():
        if isinstance(v, torch.Tensor) and v.is_cuda:
            dev = v.device
            break
    cc = _get_cc(dev)
    max_smem = _max_smem(dev)

    is_fp8 = kwargs.get("IS_FP8", None)
    use_f16_acc = bool(kwargs.get("USE_F16_ACC", False))
    even_k = bool(kwargs.get("EVEN_K", named_args.get("EVEN_K", False)))
    k_val = named_args.get("K", None)
    is_w4 = "B_packed_ptr" in named_args or "GROUP_SIZE" in kwargs
    is_attn = "Q_ptr" in named_args and "V_ptr" in named_args

    # Step 1: Hard correctness constraints (FP8 f16-accum BK <= 64, EVEN_K % BK == 0, Split-K <= num_k_tiles)
    valid: list[Any] = []
    for cfg in configs:
        ckw = cfg.kwargs
        bk = int(ckw.get("BK", kwargs.get("BK", 64)))
        if use_f16_acc and (is_fp8 is True or (is_fp8 is None and "A_ptr" in named_args)):
            if bk > 64:
                continue
        if even_k and isinstance(k_val, int) and (not is_w4) and (not is_attn) and (k_val % bk != 0):
            continue
        sk = int(ckw.get("SPLIT_K", 1))
        if sk > 1 and isinstance(k_val, int):
            step_k = 128 if is_w4 else bk
            num_kt = (k_val + step_k - 1) // step_k
            if sk > num_kt:
                continue
        valid.append(cfg)
    if not valid:
        valid = list(configs)

    # Step 2: SMEM + architecture stage filter
    fitted: list[Any] = []
    for cfg in valid:
        stages = int(getattr(cfg, "num_stages", 2))
        if cc < (8, 0) and stages > 2:
            continue
        est = _estimate_config_smem(cfg, named_args, kwargs, cc=cc)
        if est <= max_smem:
            fitted.append(cfg)

    if fitted:
        if cc >= (8, 0) and not is_attn:
            ampere_plus = [c for c in fitted if int(getattr(c, "num_stages", 2)) >= 3]
            if ampere_plus:
                return ampere_plus
        return fitted

    # Fallback: pick the smallest-SMEM valid config so autotuner never receives an empty list
    return [
        min(
            valid,
            key=lambda c: (_estimate_config_smem(c, named_args, kwargs, cc=cc), int(getattr(c, "num_stages", 2))),
        )
    ]


def _prune_nvfp4_configs(configs: list[Any], named_args: dict[str, Any], **kwargs: Any) -> list[Any]:
    """Prune NVFP4 Split-K configs by SMEM/SM and avoid 2x cold-L2 weight reads from BM=64 when M > 64."""
    fitted = prune_configs_for_sm(configs, named_args, **kwargs)
    m_val = named_args.get("M", None)
    if isinstance(m_val, int) and m_val > 64:
        bm128 = [c for c in fitted if int(c.kwargs.get("BM", 64)) >= 128]
        if bm128:
            return bm128
    return fitted


# =============================================================================
# Shared Scratch Pools (CUDA-Graph Safe)
# =============================================================================

_W4_SCRATCH: dict[torch.device, dict[str, torch.Tensor]] = {}
_SPLITK_SCRATCH: dict[torch.device, torch.Tensor] = {}


def get_w4_scratch(device: torch.device, N: int, K: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return reusable per-device ``(buf_i8 [N, K], buf_sc [N])`` scratch tensors."""
    dev = torch.device(device)
    entry = _W4_SCRATCH.get(dev)
    need_i8 = N * K
    need_sc = N
    with torch.inference_mode(False):
        if entry is None:
            entry = {
                "i8": torch.empty((need_i8,), device=dev, dtype=torch.int8),
                "sc": torch.empty((need_sc,), device=dev, dtype=torch.float32),
                "amax": torch.empty((max(N, K),), device=dev, dtype=torch.int32),
            }
            _W4_SCRATCH[dev] = entry
        else:
            if entry["i8"].numel() < need_i8:
                entry["i8"] = torch.empty((need_i8,), device=dev, dtype=torch.int8)
            if entry["sc"].numel() < need_sc:
                entry["sc"] = torch.empty((need_sc,), device=dev, dtype=torch.float32)
            if entry["amax"].numel() < max(N, K):
                entry["amax"] = torch.empty((max(N, K),), device=dev, dtype=torch.int32)
        return entry["i8"][:need_i8].view(N, K), entry["sc"][:need_sc]


def _get_w4_amax_scratch(device: torch.device, length: int) -> torch.Tensor:
    dev = torch.device(device)
    entry = _W4_SCRATCH.get(dev)
    with torch.inference_mode(False):
        if entry is None or entry["amax"].numel() < length:
            get_w4_scratch(dev, max(length, 1), 1)
            entry = _W4_SCRATCH[dev]
        buf = entry["amax"][:length]
        buf.zero_()
        return buf


def _get_splitk_scratch(device: torch.device, max_split_k: int, M: int, N: int) -> torch.Tensor:
    """Return reusable per-device ``[max_split_k, M, N]`` FP32 partial-sum buffer (CUDA-Graph safe)."""
    dev = torch.device(device)
    need = max_split_k * M * N
    buf = _SPLITK_SCRATCH.get(dev)
    with torch.inference_mode(False):
        if buf is None or buf.numel() < need:
            buf = torch.empty((need,), device=dev, dtype=torch.float32)
            _SPLITK_SCRATCH[dev] = buf
        return buf[:need].view(max_split_k, M, N)


def _resolve_seq_len(M: int, gate: Optional[torch.Tensor], seq_len: Optional[int]) -> int:
    if seq_len is not None and seq_len > 0:
        return int(seq_len)
    if gate is not None:
        if gate.ndim == 3 and gate.shape[0] > 0:
            if M % gate.shape[0] == 0:
                return M // gate.shape[0]
        if gate.ndim == 2 and gate.shape[0] > 0 and M % gate.shape[0] == 0:
            return M // gate.shape[0]
    return max(M, 1)


def _expand_scale_1d(scale: torch.Tensor, length: int) -> torch.Tensor:
    s = scale.reshape(-1)
    if s.numel() == 1 and length > 1:
        return s.expand(length).contiguous()
    return s.contiguous()


# =============================================================================
# Triton Kernels
# =============================================================================

if _TRITON_AVAILABLE:

    # -------------------------------------------------------------------------
    # 2. Fused c_attn GEMM + Exact FP32 QK-RMSNorm -> Contiguous [B, H, T, D]
    # -------------------------------------------------------------------------
    @triton.autotune(
        configs=[
            triton.Config({"BM": 128, "BK": 128, "GROUP_M": 8}, num_warps=8, num_stages=3),
            triton.Config({"BM": 128, "BK": 128, "GROUP_M": 4}, num_warps=8, num_stages=3),
            triton.Config({"BM": 128, "BK": 64, "GROUP_M": 8}, num_warps=4, num_stages=4),
            triton.Config({"BM": 128, "BK": 64, "GROUP_M": 4}, num_warps=4, num_stages=4),
            triton.Config({"BM": 128, "BK": 64, "GROUP_M": 8}, num_warps=4, num_stages=3),
            triton.Config({"BM": 128, "BK": 64, "GROUP_M": 8}, num_warps=8, num_stages=3),
            triton.Config({"BM": 256, "BK": 64, "GROUP_M": 8}, num_warps=8, num_stages=3),
            triton.Config({"BM": 256, "BK": 64, "GROUP_M": 4}, num_warps=8, num_stages=3),
            triton.Config({"BM": 64, "BK": 128, "GROUP_M": 8}, num_warps=4, num_stages=4),
            triton.Config({"BM": 64, "BK": 64, "GROUP_M": 8}, num_warps=4, num_stages=4),
            # SM 7.5 Turing (64 KB SMEM) num_stages=2 configs
            triton.Config({"BM": 128, "BK": 64, "GROUP_M": 4}, num_warps=4, num_stages=2),
            triton.Config({"BM": 64, "BK": 64, "GROUP_M": 4}, num_warps=4, num_stages=2),
        ],
        key=["M_BUCKET", "H", "K", "D", "IS_FP8", "USE_F16_ACC", "SAVE_RSTD"],
        prune_configs_by={"early_config_prune": prune_configs_for_sm},
    )
    @triton.jit
    def _fused_c_attn_qk_rmsnorm_kernel(
        A_ptr,
        B_ptr,
        SA_ptr,
        SB_ptr,
        QW_ptr,
        KW_ptr,
        Q_ptr,
        K_ptr,
        V_ptr,
        Q_rstd_ptr,
        K_rstd_ptr,
        M,
        K,
        M_BUCKET,
        T,
        H,
        eps,
        sa_m,
        sb_n,
        sq_b,
        sq_h,
        sq_t,
        D: tl.constexpr,
        IS_FP8: tl.constexpr,
        USE_F16_ACC: tl.constexpr,
        SAVE_RSTD: tl.constexpr,
        EVEN_K: tl.constexpr,
        BM: tl.constexpr,
        BK: tl.constexpr,
        GROUP_M: tl.constexpr,
    ):
        # BN = D (128 or 64): each pid_n in [0, 3*H) is exactly 1 head of Q, K, or V!
        pid = tl.program_id(0)
        num_pid_m = tl.cdiv(M, BM)
        num_pid_n = 3 * H
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

        rm = pid_m * BM + tl.arange(0, BM)
        rd = tl.arange(0, D)
        rn = pid_n * D + rd
        rk = tl.max_contiguous(tl.multiple_of(tl.arange(0, BK), BK), BK)
        m_mask = rm < M
        rm_s = tl.where(m_mask, rm, 0)
        rn_s = tl.max_contiguous(tl.multiple_of(rn, D), D)

        a_ptrs = A_ptr + rm_s[:, None] * sa_m + rk[None, :]
        b_ptrs = B_ptr + rn_s[None, :] * sb_n + rk[:, None]

        if IS_FP8:
            acc_f32 = tl.zeros((BM, D), dtype=tl.float32)
            if EVEN_K:
                for _ in range(0, K // BK):
                    a = tl.load(a_ptrs)
                    b = tl.load(b_ptrs)
                    if USE_F16_ACC:
                        acc_f32 += tl.dot(a, b, out_dtype=tl.float16).to(tl.float32)
                    else:
                        acc_f32 = tl.dot(a, b, acc=acc_f32, out_dtype=tl.float32)
                    a_ptrs += BK
                    b_ptrs += BK
            else:
                for kb in range(0, tl.cdiv(K, BK)):
                    k_mask = (kb * BK + rk) < K
                    a = tl.load(a_ptrs, mask=k_mask[None, :], other=0.0)
                    b = tl.load(b_ptrs, mask=k_mask[:, None], other=0.0)
                    if USE_F16_ACC:
                        acc_f32 += tl.dot(a, b, out_dtype=tl.float16).to(tl.float32)
                    else:
                        acc_f32 = tl.dot(a, b, acc=acc_f32, out_dtype=tl.float32)
                    a_ptrs += BK
                    b_ptrs += BK
        else:
            acc = tl.zeros((BM, D), dtype=tl.int32)
            if EVEN_K:
                for _ in range(0, K // BK):
                    a = tl.load(a_ptrs)
                    b = tl.load(b_ptrs)
                    acc = tl.dot(a, b, acc=acc, out_dtype=tl.int32)
                    a_ptrs += BK
                    b_ptrs += BK
            else:
                for kb in range(0, tl.cdiv(K, BK)):
                    k_mask = (kb * BK + rk) < K
                    a = tl.load(a_ptrs, mask=k_mask[None, :], other=0)
                    b = tl.load(b_ptrs, mask=k_mask[:, None], other=0)
                    acc = tl.dot(a, b, acc=acc, out_dtype=tl.int32)
                    a_ptrs += BK
                    b_ptrs += BK
            acc_f32 = acc.to(tl.float32)

        sa = tl.load(SA_ptr + rm, mask=m_mask, other=0.0).to(tl.float32)[:, None]
        sb = tl.load(SB_ptr + rn).to(tl.float32)[None, :]
        y = acc_f32 * (sa * sb)

        b_idx = (rm // T).to(tl.int64)
        t_idx = (rm % T).to(tl.int64)
        rd64 = rd.to(tl.int64)

        if pid_n < H:
            h = pid_n.to(tl.int64)
            qw = tl.load(QW_ptr + rd).to(tl.float32)
            rstd = tl.math.rsqrt(tl.sum(y * y, axis=1) * (1.0 / D) + eps)
            y_norm = y * rstd[:, None] * qw[None, :]
            out_ptrs = Q_ptr + b_idx[:, None] * sq_b + h * sq_h + t_idx[:, None] * sq_t + rd64[None, :]
            tl.store(out_ptrs, y_norm.to(Q_ptr.type.element_ty), mask=m_mask[:, None])
            if SAVE_RSTD:
                rstd_ptrs = Q_rstd_ptr + (b_idx * H + h) * T + t_idx
                tl.store(rstd_ptrs, rstd, mask=m_mask)
        elif pid_n < 2 * H:
            h = (pid_n - H).to(tl.int64)
            kw = tl.load(KW_ptr + rd).to(tl.float32)
            rstd = tl.math.rsqrt(tl.sum(y * y, axis=1) * (1.0 / D) + eps)
            y_norm = y * rstd[:, None] * kw[None, :]
            out_ptrs = K_ptr + b_idx[:, None] * sq_b + h * sq_h + t_idx[:, None] * sq_t + rd64[None, :]
            tl.store(out_ptrs, y_norm.to(K_ptr.type.element_ty), mask=m_mask[:, None])
            if SAVE_RSTD:
                rstd_ptrs = K_rstd_ptr + (b_idx * H + h) * T + t_idx
                tl.store(rstd_ptrs, rstd, mask=m_mask)
        else:
            h = (pid_n - 2 * H).to(tl.int64)
            out_ptrs = V_ptr + b_idx[:, None] * sq_b + h * sq_h + t_idx[:, None] * sq_t + rd64[None, :]
            tl.store(out_ptrs, y.to(V_ptr.type.element_ty), mask=m_mask[:, None])

    # -------------------------------------------------------------------------
    # 3. Fused c_attn GEMM + SageAttention QKV Prep (BM=128 when T%128==0, else BM=64; BN=D)
    # -------------------------------------------------------------------------
    @triton.autotune(
        configs=[
            triton.Config({"BK": 128, "GROUP_M": 8}, num_warps=8, num_stages=3),
            triton.Config({"BK": 128, "GROUP_M": 4}, num_warps=8, num_stages=3),
            triton.Config({"BK": 64, "GROUP_M": 8}, num_warps=4, num_stages=4),
            triton.Config({"BK": 64, "GROUP_M": 4}, num_warps=4, num_stages=4),
            triton.Config({"BK": 64, "GROUP_M": 8}, num_warps=4, num_stages=3),
            triton.Config({"BK": 64, "GROUP_M": 8}, num_warps=8, num_stages=3),
            triton.Config({"BK": 128, "GROUP_M": 8}, num_warps=4, num_stages=3),
            # SM 7.5 Turing (64 KB SMEM) num_stages=2 config
            triton.Config({"BK": 64, "GROUP_M": 4}, num_warps=4, num_stages=2),
        ],
        key=["M_BUCKET", "H", "K", "D", "BM", "IS_FP8", "V_FP8", "USE_F16_ACC"],
        prune_configs_by={"early_config_prune": prune_configs_for_sm},
    )
    @triton.jit
    def _fused_c_attn_sage_prep_kernel(
        A_ptr,
        B_ptr,
        SA_ptr,
        SB_ptr,
        QW_ptr,
        KW_ptr,
        Q_i8_ptr,
        Q_s_ptr,
        K_i8_ptr,
        K_s_ptr,
        V_out_ptr,
        V_s_ptr,
        B,
        T,
        H,
        K,
        M_BUCKET,
        eps,
        sm_scale_log2,
        sa_m,
        sb_n,
        sq_b,
        sq_h,
        sq_t,
        D: tl.constexpr,
        BM: tl.constexpr,
        IS_FP8: tl.constexpr,
        V_FP8: tl.constexpr,
        USE_F16_ACC: tl.constexpr,
        EVEN_K: tl.constexpr,
        BK: tl.constexpr,
        GROUP_M: tl.constexpr,
    ):
        # BM=128 (2 consecutive 64-token blocks per CTA when T%128==0 -> 2x weight reuse!)
        # BM=64  (1 64-token block per CTA when T%128!=0)
        BLK: tl.constexpr = 64
        n_blks = tl.cdiv(T, BLK)
        n_tiles_t = tl.cdiv(T, BM)
        num_pid_tb = B * n_tiles_t
        num_pid_n = 3 * H

        pid = tl.program_id(0)
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_tb = group_id * GROUP_M
        group_size_tb = tl.minimum(num_pid_tb - first_pid_tb, GROUP_M)
        pid_tb = first_pid_tb + ((pid % num_pid_in_group) % group_size_tb)
        pid_n = (pid % num_pid_in_group) // group_size_tb

        pid_b = pid_tb // n_tiles_t
        pid_tile = pid_tb % n_tiles_t
        offs_t = pid_tile * BM + tl.arange(0, BM)
        t_mask = offs_t < T
        rm = pid_b * T + offs_t
        rd = tl.arange(0, D)
        rn = pid_n * D + rd
        rk = tl.max_contiguous(tl.multiple_of(tl.arange(0, BK), BK), BK)

        rm_s = rm if BM == 128 else tl.where(t_mask, rm, 0)
        rn_s = tl.max_contiguous(tl.multiple_of(rn, D), D)

        a_ptrs = A_ptr + rm_s[:, None] * sa_m + rk[None, :]
        b_ptrs = B_ptr + rn_s[None, :] * sb_n + rk[:, None]

        if IS_FP8:
            acc_f32 = tl.zeros((BM, D), dtype=tl.float32)
            if EVEN_K:
                for _ in range(0, K // BK):
                    a = tl.load(a_ptrs)
                    b = tl.load(b_ptrs)
                    if USE_F16_ACC:
                        acc_f32 += tl.dot(a, b, out_dtype=tl.float16).to(tl.float32)
                    else:
                        acc_f32 = tl.dot(a, b, acc=acc_f32, out_dtype=tl.float32)
                    a_ptrs += BK
                    b_ptrs += BK
            else:
                for kb in range(0, tl.cdiv(K, BK)):
                    k_mask = (kb * BK + rk) < K
                    a = tl.load(a_ptrs, mask=k_mask[None, :], other=0.0)
                    b = tl.load(b_ptrs, mask=k_mask[:, None], other=0.0)
                    if USE_F16_ACC:
                        acc_f32 += tl.dot(a, b, out_dtype=tl.float16).to(tl.float32)
                    else:
                        acc_f32 = tl.dot(a, b, acc=acc_f32, out_dtype=tl.float32)
                    a_ptrs += BK
                    b_ptrs += BK
        else:
            acc = tl.zeros((BM, D), dtype=tl.int32)
            if EVEN_K:
                for _ in range(0, K // BK):
                    a = tl.load(a_ptrs)
                    b = tl.load(b_ptrs)
                    acc = tl.dot(a, b, acc=acc, out_dtype=tl.int32)
                    a_ptrs += BK
                    b_ptrs += BK
            else:
                for kb in range(0, tl.cdiv(K, BK)):
                    k_mask = (kb * BK + rk) < K
                    a = tl.load(a_ptrs, mask=k_mask[None, :], other=0)
                    b = tl.load(b_ptrs, mask=k_mask[:, None], other=0)
                    acc = tl.dot(a, b, acc=acc, out_dtype=tl.int32)
                    a_ptrs += BK
                    b_ptrs += BK
            acc_f32 = acc.to(tl.float32)

        if BM == 128:
            sa = tl.load(SA_ptr + rm).to(tl.float32)[:, None]
        else:
            sa = tl.load(SA_ptr + rm, mask=t_mask, other=0.0).to(tl.float32)[:, None]
        sb = tl.load(SB_ptr + rn).to(tl.float32)[None, :]
        y = acc_f32 * (sa * sb)

        pid_b64 = pid_b.to(tl.int64)
        offs_t64 = offs_t.to(tl.int64)
        rd64 = rd.to(tl.int64)

        if pid_n < H:
            h = pid_n.to(tl.int64)
            qw = tl.load(QW_ptr + rd).to(tl.float32)
            rstd = tl.math.rsqrt(tl.sum(y * y, axis=1) * (1.0 / D) + eps)
            out_base = pid_b64 * sq_b + h * sq_h + offs_t64[:, None] * sq_t + rd64[None, :]
            if BM == 128:
                q_norm = y * rstd[:, None] * qw[None, :] * sm_scale_log2
                q2 = tl.reshape(q_norm, (2, 64, D))
                qs2 = tl.maximum(tl.max(tl.max(tl.abs(q2), axis=2), axis=1) * (1.0 / 127.0), 1e-8)
                q_i8 = tl.reshape(
                    tl.clamp(libdevice.rint(q2 / qs2[:, None, None]), -127.0, 127.0).to(tl.int8),
                    (128, D),
                )
                tl.store(Q_i8_ptr + out_base, q_i8)
                tl.store(Q_s_ptr + (pid_b64 * H + h) * n_blks + pid_tile.to(tl.int64) * 2 + tl.arange(0, 2), qs2)
            else:
                q_norm = tl.where(t_mask[:, None], y * rstd[:, None] * qw[None, :] * sm_scale_log2, 0.0)
                qs = tl.maximum(tl.max(tl.abs(q_norm)) * (1.0 / 127.0), 1e-8)
                q_i8 = tl.clamp(libdevice.rint(q_norm / qs), -127.0, 127.0).to(tl.int8)
                tl.store(Q_i8_ptr + out_base, q_i8, mask=t_mask[:, None])
                tl.store(Q_s_ptr + (pid_b64 * H + h) * n_blks + pid_tile.to(tl.int64), qs)
        elif pid_n < 2 * H:
            h = (pid_n - H).to(tl.int64)
            kw = tl.load(KW_ptr + rd).to(tl.float32)
            rstd = tl.math.rsqrt(tl.sum(y * y, axis=1) * (1.0 / D) + eps)
            out_base = pid_b64 * sq_b + h * sq_h + offs_t64[:, None] * sq_t + rd64[None, :]
            if BM == 128:
                k_norm = y * rstd[:, None] * kw[None, :]
                k2 = tl.reshape(k_norm, (2, 64, D))
                ks2 = tl.maximum(tl.max(tl.max(tl.abs(k2), axis=2), axis=1) * (1.0 / 127.0), 1e-8)
                k_i8 = tl.reshape(
                    tl.clamp(libdevice.rint(k2 / ks2[:, None, None]), -127.0, 127.0).to(tl.int8),
                    (128, D),
                )
                tl.store(K_i8_ptr + out_base, k_i8)
                tl.store(K_s_ptr + (pid_b64 * H + h) * n_blks + pid_tile.to(tl.int64) * 2 + tl.arange(0, 2), ks2)
            else:
                k_norm = tl.where(t_mask[:, None], y * rstd[:, None] * kw[None, :], 0.0)
                ks = tl.maximum(tl.max(tl.abs(k_norm)) * (1.0 / 127.0), 1e-8)
                k_i8 = tl.clamp(libdevice.rint(k_norm / ks), -127.0, 127.0).to(tl.int8)
                tl.store(K_i8_ptr + out_base, k_i8, mask=t_mask[:, None])
                tl.store(K_s_ptr + (pid_b64 * H + h) * n_blks + pid_tile.to(tl.int64), ks)
        else:
            h = (pid_n - 2 * H).to(tl.int64)
            out_base = pid_b64 * sq_b + h * sq_h + offs_t64[:, None] * sq_t + rd64[None, :]
            if V_FP8:
                if BM == 128:
                    v2 = tl.reshape(y, (2, 64, D))
                    vs2 = tl.maximum(tl.max(tl.max(tl.abs(v2), axis=2), axis=1) * 0.0625, 1e-8)
                    v_f8 = tl.reshape(
                        tl.clamp(v2 / vs2[:, None, None], -16.0, 16.0).to(tl.float8e4nv),
                        (128, D),
                    )
                    tl.store(V_out_ptr + out_base, v_f8)
                    tl.store(V_s_ptr + (pid_b64 * H + h) * n_blks + pid_tile.to(tl.int64) * 2 + tl.arange(0, 2), vs2)
                else:
                    v_clean = tl.where(t_mask[:, None], y, 0.0)
                    vs = tl.maximum(tl.max(tl.abs(v_clean)) * 0.0625, 1e-8)
                    v_f8 = tl.clamp(v_clean / vs, -16.0, 16.0).to(tl.float8e4nv)
                    tl.store(V_out_ptr + out_base, v_f8, mask=t_mask[:, None])
                    tl.store(V_s_ptr + (pid_b64 * H + h) * n_blks + pid_tile.to(tl.int64), vs)
            else:
                if BM == 128:
                    tl.store(V_out_ptr + out_base, y.to(tl.float16))
                else:
                    tl.store(V_out_ptr + out_base, y.to(tl.float16), mask=t_mask[:, None])

    # -------------------------------------------------------------------------
    # 4. SageAttention v4 (FP16 V on SM 7.5/8.6/8.9, FP8 PV on SM 8.9+, EVEN_T, save_lse)
    # -------------------------------------------------------------------------
    @triton.autotune(
        configs=[
            triton.Config({"BM": 128}, num_warps=4, num_stages=3),
            triton.Config({"BM": 128}, num_warps=4, num_stages=2),
            triton.Config({"BM": 64}, num_warps=4, num_stages=3),
            triton.Config({"BM": 64}, num_warps=4, num_stages=2),
            triton.Config({"BM": 128}, num_warps=8, num_stages=3),
        ],
        key=["T_BUCKET", "D", "V_FP8", "EVEN_T", "EVEN_M", "SAVE_LSE"],
        prune_configs_by={"early_config_prune": prune_configs_for_sm},
    )
    @triton.jit
    def _sage_attn_v4_fwd_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        Qs_ptr,
        Ks_ptr,
        Vs_ptr,
        Out_ptr,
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
        T,
        T_BUCKET,
        H,
        D: tl.constexpr,
        BN: tl.constexpr,
        V_FP8: tl.constexpr,
        EVEN_T: tl.constexpr,
        EVEN_M: tl.constexpr,
        SAVE_LSE: tl.constexpr,
        BM: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        pid_b = pid_bh // H
        pid_h = pid_bh % H

        offs_m = pid_m * BM + tl.arange(0, BM)
        offs_d = tl.arange(0, D)
        n_blks = tl.cdiv(T, BN)

        q_base = Q_ptr + pid_b * sq_b + pid_h * sq_h
        if EVEN_M:
            q = tl.load(q_base + offs_m[:, None] * sq_t + offs_d[None, :])
            q_scale = tl.load(Qs_ptr + pid_bh * n_blks + (offs_m // BN)).to(tl.float32)[:, None]
        else:
            m_mask = offs_m < T
            q = tl.load(q_base + offs_m[:, None] * sq_t + offs_d[None, :], mask=m_mask[:, None], other=0)
            q_scale = tl.load(Qs_ptr + pid_bh * n_blks + (offs_m // BN), mask=m_mask, other=0.0).to(tl.float32)[:, None]

        k_base = K_ptr + pid_b * sq_b + pid_h * sq_h
        v_base = V_ptr + pid_b * sv_b + pid_h * sv_h
        k_scale_base = Ks_ptr + pid_bh * n_blks
        v_scale_base = Vs_ptr + pid_bh * n_blks

        m_i = tl.full([BM], -float("inf"), dtype=tl.float32)
        l_i = tl.zeros([BM], dtype=tl.float32) + 1e-6
        acc = tl.zeros([BM, D], dtype=tl.float32)

        for kb in range(0, n_blks):
            rn = kb * BN + tl.arange(0, BN)
            k_scale = tl.load(k_scale_base + kb).to(tl.float32)
            if EVEN_T:
                k = tl.load(k_base + rn[None, :] * sq_t + offs_d[:, None])
                qk = tl.dot(q, k, out_dtype=tl.int32).to(tl.float32) * (q_scale * k_scale)
            else:
                n_mask = rn < T
                k = tl.load(k_base + rn[None, :] * sq_t + offs_d[:, None], mask=n_mask[None, :], other=0)
                qk = tl.dot(q, k, out_dtype=tl.int32).to(tl.float32) * (q_scale * k_scale)
                qk = tl.where(n_mask[None, :], qk, -1.0e6)

            m_ij = tl.maximum(m_i, tl.max(qk, 1))
            p = tl.math.exp2(qk - m_ij[:, None])
            alpha = tl.math.exp2(m_i - m_ij)
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None]

            if EVEN_T:
                v = tl.load(v_base + rn[:, None] * sv_t + offs_d[None, :])
            else:
                v = tl.load(v_base + rn[:, None] * sv_t + offs_d[None, :], mask=n_mask[:, None], other=0.0)

            if V_FP8:
                v_scale = tl.load(v_scale_base + kb).to(tl.float32)
                p_fp8 = (p * 16.0).to(tl.float8e4nv)
                acc += tl.dot(p_fp8, v, out_dtype=tl.float16).to(tl.float32) * v_scale
            else:
                acc += tl.dot(p.to(tl.float16), v, out_dtype=tl.float16).to(tl.float32)

            m_i = m_ij

        inv_l = (0.0625 / l_i)[:, None] if V_FP8 else (1.0 / l_i)[:, None]
        acc = acc * inv_l
        o_ptrs = Out_ptr + pid_b * so_b + offs_m[:, None] * so_t + pid_h * so_h + offs_d[None, :]
        if EVEN_M:
            tl.store(o_ptrs, acc.to(Out_ptr.type.element_ty))
            if SAVE_LSE:
                lse = (m_i + tl.math.log2(l_i)) * 0.6931471805599453
                tl.store(Lse_ptr + pid_bh * T + offs_m, lse)
        else:
            m_mask = offs_m < T
            tl.store(o_ptrs, acc.to(Out_ptr.type.element_ty), mask=m_mask[:, None])
            if SAVE_LSE:
                lse = (m_i + tl.math.log2(l_i)) * 0.6931471805599453
                tl.store(Lse_ptr + pid_bh * T + offs_m, lse, mask=m_mask)

    # -------------------------------------------------------------------------
    # 5. Fused Group-128 FP8 MLP Forward & Backward Kernels
    # -------------------------------------------------------------------------
    @triton.autotune(
        configs=[
            triton.Config({"BM": 128, "BK": 64, "GROUP_M": 8}, num_warps=4, num_stages=4),
            triton.Config({"BM": 128, "BK": 64, "GROUP_M": 4}, num_warps=4, num_stages=4),
            triton.Config({"BM": 128, "BK": 64, "GROUP_M": 8}, num_warps=8, num_stages=4),
            triton.Config({"BM": 128, "BK": 64, "GROUP_M": 4}, num_warps=8, num_stages=4),
            triton.Config({"BM": 128, "BK": 64, "GROUP_M": 8}, num_warps=4, num_stages=3),
            triton.Config({"BM": 128, "BK": 64, "GROUP_M": 8}, num_warps=8, num_stages=3),
            triton.Config({"BM": 256, "BK": 64, "GROUP_M": 8}, num_warps=8, num_stages=3),
            triton.Config({"BM": 256, "BK": 64, "GROUP_M": 4}, num_warps=8, num_stages=3),
            triton.Config({"BM": 64, "BK": 64, "GROUP_M": 8}, num_warps=4, num_stages=4),
            triton.Config({"BM": 64, "BK": 64, "GROUP_M": 8}, num_warps=4, num_stages=3),
            triton.Config({"BM": 128, "BK": 128, "GROUP_M": 8}, num_warps=8, num_stages=3),
            # SM 7.5 Turing (64 KB SMEM) num_stages=2 configs
            triton.Config({"BM": 128, "BK": 64, "GROUP_M": 4}, num_warps=4, num_stages=2),
            triton.Config({"BM": 64, "BK": 64, "GROUP_M": 4}, num_warps=4, num_stages=2),
        ],
        key=["M_BUCKET", "N", "K", "SAVE_FP8", "USE_F16_ACC"],
        prune_configs_by={"early_config_prune": prune_configs_for_sm},
    )
    @triton.jit
    def _fused_cfc_gelu_g128_fp8_kernel(
        A_ptr,
        B_ptr,
        SA_ptr,
        SB_ptr,
        Q_out_ptr,
        S_out_ptr,
        Fc_fp8_ptr,
        M,
        N,
        K,
        M_BUCKET,
        sa_m,
        sb_n,
        sq_m,
        sq_n,
        sfc_m,
        sfc_n,
        SAVE_FP8: tl.constexpr,
        USE_F16_ACC: tl.constexpr,
        EVEN_K: tl.constexpr,
        BM: tl.constexpr,
        BK: tl.constexpr,
        GROUP_M: tl.constexpr,
    ):
        # BN = 128 fixed: each pid_n is exactly one 128-column quantization group!
        BN: tl.constexpr = 128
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
        rk = tl.max_contiguous(tl.multiple_of(tl.arange(0, BK), BK), BK)
        m_mask = rm < M
        n_mask = rn < N
        rm_s = tl.where(m_mask, rm, 0)
        rn_s = tl.where(n_mask, rn, 0)

        a_ptrs = A_ptr + rm_s[:, None] * sa_m + rk[None, :]
        b_ptrs = B_ptr + rn_s[None, :] * sb_n + rk[:, None]

        acc_f32 = tl.zeros((BM, BN), dtype=tl.float32)
        if EVEN_K:
            for _ in range(0, K // BK):
                a = tl.load(a_ptrs)
                b = tl.load(b_ptrs)
                if USE_F16_ACC:
                    acc_f32 += tl.dot(a, b, out_dtype=tl.float16).to(tl.float32)
                else:
                    acc_f32 = tl.dot(a, b, acc=acc_f32, out_dtype=tl.float32)
                a_ptrs += BK
                b_ptrs += BK
        else:
            for kb in range(0, tl.cdiv(K, BK)):
                k_mask = (kb * BK + rk) < K
                a = tl.load(a_ptrs, mask=k_mask[None, :], other=0.0)
                b = tl.load(b_ptrs, mask=k_mask[:, None], other=0.0)
                if USE_F16_ACC:
                    acc_f32 += tl.dot(a, b, out_dtype=tl.float16).to(tl.float32)
                else:
                    acc_f32 = tl.dot(a, b, acc=acc_f32, out_dtype=tl.float32)
                a_ptrs += BK
                b_ptrs += BK

        sa = tl.load(SA_ptr + rm, mask=m_mask, other=0.0).to(tl.float32)[:, None]
        sb = tl.load(SB_ptr + rn, mask=n_mask, other=0.0).to(tl.float32)[None, :]
        h = acc_f32 * (sa * sb)

        if SAVE_FP8:
            h_f8 = tl.clamp(h, -448.0, 448.0).to(tl.float8e4nv)
            tl.store(
                Fc_fp8_ptr + rm[:, None].to(tl.int64) * sfc_m + rn[None, :].to(tl.int64) * sfc_n,
                h_f8,
                mask=m_mask[:, None] & n_mask[None, :],
            )

        g = 0.5 * h * (1.0 + tl.math.erf(h * 0.7071067811865476))
        amax = tl.max(tl.where(n_mask[None, :], tl.abs(g), 0.0), axis=1)
        s_tile = tl.maximum(amax * (1.0 / 448.0), 1e-12)
        q_tile = tl.clamp(g / s_tile[:, None], -448.0, 448.0).to(tl.float8e4nv)

        tl.store(
            Q_out_ptr + rm[:, None].to(tl.int64) * sq_m + rn[None, :].to(tl.int64) * sq_n,
            q_tile,
            mask=m_mask[:, None] & n_mask[None, :],
        )
        tl.store(S_out_ptr + pid_n.to(tl.int64) * M + rm, s_tile, mask=m_mask)

    @triton.autotune(
        configs=[
            triton.Config({"BM": 128, "BN": 128, "BK": 64, "GROUP_M": 8}, num_warps=4, num_stages=4),
            triton.Config({"BM": 128, "BN": 128, "BK": 64, "GROUP_M": 4}, num_warps=4, num_stages=4),
            triton.Config({"BM": 128, "BN": 128, "BK": 64, "GROUP_M": 8}, num_warps=4, num_stages=3),
            triton.Config({"BM": 128, "BN": 128, "BK": 64, "GROUP_M": 8}, num_warps=8, num_stages=3),
            triton.Config({"BM": 256, "BN": 128, "BK": 64, "GROUP_M": 8}, num_warps=8, num_stages=3),
            triton.Config({"BM": 256, "BN": 128, "BK": 64, "GROUP_M": 4}, num_warps=8, num_stages=3),
            triton.Config({"BM": 128, "BN": 256, "BK": 64, "GROUP_M": 8}, num_warps=8, num_stages=3),
            triton.Config({"BM": 128, "BN": 256, "BK": 64, "GROUP_M": 4}, num_warps=8, num_stages=3),
            triton.Config({"BM": 128, "BN": 64, "BK": 64, "GROUP_M": 8}, num_warps=4, num_stages=4),
            triton.Config({"BM": 64, "BN": 128, "BK": 64, "GROUP_M": 8}, num_warps=4, num_stages=4),
            triton.Config({"BM": 64, "BN": 64, "BK": 64, "GROUP_M": 8}, num_warps=4, num_stages=4),
            triton.Config({"BM": 128, "BN": 128, "BK": 128, "GROUP_M": 8}, num_warps=8, num_stages=3),
            # SM 7.5 Turing (64 KB SMEM) num_stages=2 configs
            triton.Config({"BM": 128, "BN": 128, "BK": 64, "GROUP_M": 4}, num_warps=4, num_stages=2),
            triton.Config({"BM": 64, "BN": 64, "BK": 64, "GROUP_M": 4}, num_warps=4, num_stages=2),
        ],
        key=["M_BUCKET", "N", "K", "ADJOINT", "HAS_RES", "HAS_GATE", "USE_F16_ACC"],
        prune_configs_by={"early_config_prune": prune_configs_for_sm},
    )
    @triton.jit
    def _fused_g128_fp8_matmul_kernel(
        A_ptr,
        B_ptr,
        SA_g128_ptr,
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
        sb_n,
        sb_k,
        ssa_g,
        sr_m,
        sr_n,
        sg_b,
        sg_t,
        sc_m,
        sc_n,
        ADJOINT: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        HAS_RES: tl.constexpr,
        HAS_GATE: tl.constexpr,
        USE_F16_ACC: tl.constexpr,
        EVEN_K: tl.constexpr,
        EVEN_N: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        GROUP_M: tl.constexpr,
    ):
        # Consumes A [M, K] FP8 with per-128-col scales SA_g128 [K//128, M] inside the K loop!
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
        rk = tl.max_contiguous(tl.multiple_of(tl.arange(0, BK), BK), BK)
        m_mask = rm < M
        n_mask = rn < N
        rm_s = tl.where(m_mask, rm, 0)

        a_ptrs = A_ptr + rm_s[:, None] * sa_m + rk[None, :]
        if ADJOINT:
            if EVEN_N:
                rn_s = tl.max_contiguous(tl.multiple_of(rn, BN), BN)
                b_ptrs = B_ptr + rk[:, None] * sb_k + rn_s[None, :]
            else:
                b_ptrs = B_ptr + rk[:, None] * sb_k + rn[None, :]
        else:
            rn_s = tl.where(n_mask, rn, 0)
            b_ptrs = B_ptr + rn_s[None, :] * sb_n + rk[:, None]

        acc_f32 = tl.zeros((BM, BN), dtype=tl.float32)
        if EVEN_K:
            for kb in range(0, K // BK):
                a = tl.load(a_ptrs)
                if ADJOINT and not EVEN_N:
                    b = tl.load(b_ptrs, mask=n_mask[None, :], other=0.0)
                else:
                    b = tl.load(b_ptrs)
                g_idx = (kb * BK) // 128
                sa_g = tl.load(SA_g128_ptr + g_idx * ssa_g + rm_s).to(tl.float32)
                if USE_F16_ACC:
                    dot = tl.dot(a, b, out_dtype=tl.float16).to(tl.float32)
                else:
                    dot = tl.dot(a, b, out_dtype=tl.float32)
                acc_f32 += dot * sa_g[:, None]
                a_ptrs += BK
                if ADJOINT:
                    b_ptrs += BK * sb_k
                else:
                    b_ptrs += BK
        else:
            for kb in range(0, tl.cdiv(K, BK)):
                k_mask = (kb * BK + rk) < K
                a = tl.load(a_ptrs, mask=k_mask[None, :], other=0.0)
                if ADJOINT:
                    b = tl.load(b_ptrs, mask=k_mask[:, None] & n_mask[None, :], other=0.0)
                else:
                    b = tl.load(b_ptrs, mask=k_mask[:, None], other=0.0)
                g_idx = (kb * BK) // 128
                sa_g = tl.load(SA_g128_ptr + g_idx * ssa_g + rm_s).to(tl.float32)
                if USE_F16_ACC:
                    dot = tl.dot(a, b, out_dtype=tl.float16).to(tl.float32)
                else:
                    dot = tl.dot(a, b, out_dtype=tl.float32)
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
            triton.Config({"BM": 128, "BK": 64, "GROUP_M": 8}, num_warps=8, num_stages=4),
            triton.Config({"BM": 128, "BK": 64, "GROUP_M": 4}, num_warps=8, num_stages=4),
            triton.Config({"BM": 128, "BK": 64, "GROUP_M": 8}, num_warps=8, num_stages=3),
            triton.Config({"BM": 128, "BK": 64, "GROUP_M": 4}, num_warps=8, num_stages=3),
            triton.Config({"BM": 128, "BK": 64, "GROUP_M": 8}, num_warps=4, num_stages=4),
            triton.Config({"BM": 64, "BK": 64, "GROUP_M": 8}, num_warps=4, num_stages=3),
            triton.Config({"BM": 64, "BK": 64, "GROUP_M": 4}, num_warps=4, num_stages=3),
            triton.Config({"BM": 64, "BK": 64, "GROUP_M": 8}, num_warps=4, num_stages=4),
            triton.Config({"BM": 128, "BK": 128, "GROUP_M": 8}, num_warps=8, num_stages=3),
            # SM 7.5 Turing (64 KB SMEM) num_stages=2 configs
            triton.Config({"BM": 128, "BK": 64, "GROUP_M": 4}, num_warps=4, num_stages=2),
            triton.Config({"BM": 64, "BK": 64, "GROUP_M": 4}, num_warps=4, num_stages=2),
        ],
        key=["M_BUCKET", "N", "K", "ADJOINT", "HAS_W_SCALE_NEXT", "USE_F16_ACC"],
        prune_configs_by={"early_config_prune": prune_configs_for_sm},
    )
    @triton.jit
    def _fused_cproj_bwd_gelu_bwd_g128_fp8_kernel(
        A_ptr,
        B_ptr,
        SA_ptr,
        SB_ptr,
        Fc_ptr,
        WS_next_ptr,
        Q_out_ptr,
        S_out_ptr,
        M,
        N,
        K,
        M_BUCKET,
        sa_m,
        sb_n,
        sb_k,
        sfc_m,
        sfc_n,
        sq_m,
        sq_n,
        ADJOINT: tl.constexpr,
        HAS_W_SCALE_NEXT: tl.constexpr,
        USE_F16_ACC: tl.constexpr,
        EVEN_K: tl.constexpr,
        EVEN_N: tl.constexpr,
        BM: tl.constexpr,
        BK: tl.constexpr,
        GROUP_M: tl.constexpr,
    ):
        BN: tl.constexpr = 128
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
        rk = tl.max_contiguous(tl.multiple_of(tl.arange(0, BK), BK), BK)
        m_mask = rm < M
        n_mask = rn < N
        rm_s = tl.where(m_mask, rm, 0)

        a_ptrs = A_ptr + rm_s[:, None] * sa_m + rk[None, :]
        if ADJOINT:
            if EVEN_N:
                rn_s = tl.max_contiguous(tl.multiple_of(rn, BN), BN)
                b_ptrs = B_ptr + rk[:, None] * sb_k + rn_s[None, :]
            else:
                b_ptrs = B_ptr + rk[:, None] * sb_k + rn[None, :]
        else:
            rn_s = tl.where(n_mask, rn, 0)
            b_ptrs = B_ptr + rn_s[None, :] * sb_n + rk[:, None]

        acc_f32 = tl.zeros((BM, BN), dtype=tl.float32)
        if EVEN_K:
            for _ in range(0, K // BK):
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
            for kb in range(0, tl.cdiv(K, BK)):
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

        sa = tl.load(SA_ptr + rm, mask=m_mask, other=0.0).to(tl.float32)[:, None]
        if ADJOINT:
            d_gelu = acc_f32 * sa
        else:
            sb = tl.load(SB_ptr + rn, mask=n_mask, other=0.0).to(tl.float32)[None, :]
            d_gelu = acc_f32 * (sa * sb)

        x = tl.load(
            Fc_ptr + rm[:, None].to(tl.int64) * sfc_m + rn[None, :].to(tl.int64) * sfc_n,
            mask=m_mask[:, None] & n_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        cdf = 0.5 * (1.0 + tl.math.erf(x * 0.7071067811865476))
        pdf = 0.3989422804014327 * tl.exp(-0.5 * x * x)
        dfc = d_gelu * (cdf + x * pdf)

        if HAS_W_SCALE_NEXT:
            ws = tl.load(WS_next_ptr + rn, mask=n_mask, other=1.0).to(tl.float32)
            dfc = dfc * ws[None, :]

        amax = tl.max(tl.where(n_mask[None, :], tl.abs(dfc), 0.0), axis=1)
        s_tile = tl.maximum(amax * (1.0 / 448.0), 1e-12)
        q_tile = tl.clamp(dfc / s_tile[:, None], -448.0, 448.0).to(tl.float8e4nv)

        tl.store(
            Q_out_ptr + rm[:, None].to(tl.int64) * sq_m + rn[None, :].to(tl.int64) * sq_n,
            q_tile,
            mask=m_mask[:, None] & n_mask[None, :],
        )
        tl.store(S_out_ptr + pid_n.to(tl.int64) * M + rm, s_tile, mask=m_mask)

    # -------------------------------------------------------------------------
    # 6. Zero-BF16-Roundtrip INT8 MLP Helpers & Universal Fixed-Scale INT8 fc_out
    # -------------------------------------------------------------------------
    @triton.autotune(
        configs=[
            triton.Config({"BM": 128, "BN": 128, "BK": 128, "GROUP_M": 8}, num_warps=8, num_stages=3),
            triton.Config({"BM": 128, "BN": 128, "BK": 128, "GROUP_M": 4}, num_warps=8, num_stages=3),
            triton.Config({"BM": 128, "BN": 128, "BK": 64, "GROUP_M": 8}, num_warps=4, num_stages=4),
            triton.Config({"BM": 128, "BN": 128, "BK": 64, "GROUP_M": 4}, num_warps=4, num_stages=4),
            triton.Config({"BM": 128, "BN": 128, "BK": 64, "GROUP_M": 8}, num_warps=4, num_stages=3),
            triton.Config({"BM": 128, "BN": 128, "BK": 64, "GROUP_M": 8}, num_warps=8, num_stages=3),
            triton.Config({"BM": 256, "BN": 128, "BK": 64, "GROUP_M": 8}, num_warps=8, num_stages=3),
            triton.Config({"BM": 256, "BN": 128, "BK": 64, "GROUP_M": 4}, num_warps=8, num_stages=3),
            triton.Config({"BM": 128, "BN": 256, "BK": 64, "GROUP_M": 8}, num_warps=8, num_stages=3),
            triton.Config({"BM": 128, "BN": 256, "BK": 64, "GROUP_M": 4}, num_warps=8, num_stages=3),
            triton.Config({"BM": 128, "BN": 64, "BK": 128, "GROUP_M": 8}, num_warps=4, num_stages=4),
            triton.Config({"BM": 64, "BN": 128, "BK": 128, "GROUP_M": 8}, num_warps=4, num_stages=4),
            triton.Config({"BM": 64, "BN": 128, "BK": 64, "GROUP_M": 8}, num_warps=4, num_stages=4),
            # SM 7.5 Turing (64 KB SMEM) num_stages=2 configs
            triton.Config({"BM": 128, "BN": 128, "BK": 64, "GROUP_M": 4}, num_warps=4, num_stages=2),
            triton.Config({"BM": 64, "BN": 64, "BK": 64, "GROUP_M": 4}, num_warps=4, num_stages=2),
        ],
        key=["M_BUCKET", "N", "K", "APPLY_GELU", "HAS_BIAS"],
        prune_configs_by={"early_config_prune": prune_configs_for_sm},
    )
    @triton.jit
    def _fused_int8_matmul_fp8_out_kernel(
        A_ptr,
        B_ptr,
        SA_ptr,
        SB_ptr,
        Bias_ptr,
        C_fp8_ptr,
        M,
        N,
        K,
        M_BUCKET,
        sa_m,
        sb_n,
        sc_m,
        sc_n,
        APPLY_GELU: tl.constexpr,
        HAS_BIAS: tl.constexpr,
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

        rm = pid_m * BM + tl.arange(0, BM)
        rn = pid_n * BN + tl.arange(0, BN)
        rk = tl.max_contiguous(tl.multiple_of(tl.arange(0, BK), BK), BK)
        m_mask = rm < M
        n_mask = rn < N
        rm_s = tl.where(m_mask, rm, 0)
        rn_s = tl.where(n_mask, rn, 0)

        a_ptrs = A_ptr + rm_s[:, None] * sa_m + rk[None, :]
        b_ptrs = B_ptr + rn_s[None, :] * sb_n + rk[:, None]

        acc = tl.zeros((BM, BN), dtype=tl.int32)
        if EVEN_K:
            for _ in range(0, K // BK):
                a = tl.load(a_ptrs)
                b = tl.load(b_ptrs)
                acc = tl.dot(a, b, acc=acc, out_dtype=tl.int32)
                a_ptrs += BK
                b_ptrs += BK
        else:
            for kb in range(0, tl.cdiv(K, BK)):
                k_mask = (kb * BK + rk) < K
                a = tl.load(a_ptrs, mask=k_mask[None, :], other=0)
                b = tl.load(b_ptrs, mask=k_mask[:, None], other=0)
                acc = tl.dot(a, b, acc=acc, out_dtype=tl.int32)
                a_ptrs += BK
                b_ptrs += BK

        sa = tl.load(SA_ptr + rm, mask=m_mask, other=0.0).to(tl.float32)[:, None]
        sb = tl.load(SB_ptr + rn, mask=n_mask, other=0.0).to(tl.float32)[None, :]
        y = acc.to(tl.float32) * (sa * sb)
        if HAS_BIAS:
            y = y + tl.load(Bias_ptr + rn, mask=n_mask, other=0.0).to(tl.float32)[None, :]
        if APPLY_GELU:
            y = 0.5 * y * (1.0 + tl.math.erf(y * 0.7071067811865476))

        out_f8 = tl.clamp(y, -448.0, 448.0).to(tl.float8e4nv)
        tl.store(
            C_fp8_ptr + rm[:, None].to(tl.int64) * sc_m + rn[None, :].to(tl.int64) * sc_n,
            out_f8,
            mask=m_mask[:, None] & n_mask[None, :],
        )

    @triton.jit
    def _fused_gelu_quant_from_fp8_kernel(
        x_ptr,
        q_ptr,
        s_ptr,
        stride_x,
        stride_q,
        C,
        APPLY_GELU: tl.constexpr,
        IS_FP8: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_C)
        mask = cols < C
        x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        if APPLY_GELU:
            y = 0.5 * x * (1.0 + tl.math.erf(x * 0.7071067811865476))
        else:
            y = x
        amax = tl.max(tl.where(mask, tl.abs(y), 0.0), axis=0)
        if IS_FP8:
            scale = tl.maximum(amax / 448.0, 1e-12)
            q = tl.clamp(y / scale, -448.0, 448.0).to(tl.float8e4nv)
        else:
            scale = tl.maximum(amax / 127.0, 1e-8)
            q = tl.clamp(libdevice.rint(y / scale), -127.0, 127.0).to(tl.int8)
        tl.store(q_ptr + row * stride_q + cols, q, mask=mask)
        tl.store(s_ptr + row, scale)

    @triton.jit
    def _fused_gelu_quant_save_int8_fixed_kernel(
        x_ptr,
        q_ptr,
        s_ptr,
        x_i8_ptr,
        stride_x,
        stride_q,
        stride_xi8,
        C,
        IS_FP8: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_C)
        mask = cols < C
        x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        # Exact power-of-2 1/16 fixed scale: clamp(-7.9375, 7.9375) * 16.0 -> [-127, 127]
        x_i8 = tl.clamp(libdevice.rint(tl.clamp(x, -7.9375, 7.9375) * 16.0), -127.0, 127.0).to(tl.int8)
        tl.store(x_i8_ptr + row * stride_xi8 + cols, x_i8, mask=mask)

        y = 0.5 * x * (1.0 + tl.math.erf(x * 0.7071067811865476))
        amax = tl.max(tl.where(mask, tl.abs(y), 0.0), axis=0)
        if IS_FP8:
            scale = tl.maximum(amax / 448.0, 1e-12)
            q = tl.clamp(y / scale, -448.0, 448.0).to(tl.float8e4nv)
        else:
            scale = tl.maximum(amax / 127.0, 1e-8)
            q = tl.clamp(libdevice.rint(y / scale), -127.0, 127.0).to(tl.int8)
        tl.store(q_ptr + row * stride_q + cols, q, mask=mask)
        tl.store(s_ptr + row, scale)

    @triton.jit
    def _fused_gelu_bwd_quant_from_int8_fixed_kernel(
        dy_ptr,
        x_i8_ptr,
        w_scale_ptr,
        q_ptr,
        s_ptr,
        stride_dy,
        stride_xi8,
        stride_q,
        C,
        IS_FP8: tl.constexpr,
        HAS_W_SCALE: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_C)
        mask = cols < C
        x = tl.load(x_i8_ptr + row * stride_xi8 + cols, mask=mask, other=0).to(tl.float32) * 0.0625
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
            q = tl.clamp(dx / scale, -448.0, 448.0).to(tl.float8e4nv)
        else:
            scale = tl.maximum(amax / 127.0, 1e-8)
            q = tl.clamp(libdevice.rint(dx / scale), -127.0, 127.0).to(tl.int8)
        tl.store(q_ptr + row * stride_q + cols, q, mask=mask)
        tl.store(s_ptr + row, scale)

    # -------------------------------------------------------------------------
    # 7. On-the-Fly Single-Buffer W4 -> INT8 & NVFP4 -> INT8 Unpack Kernels
    # -------------------------------------------------------------------------
    @triton.jit
    def _unpack_w4_signed_to_int8_1pass_kernel(
        qw_ptr,
        ws_ptr,
        row_sc_ptr,
        out_i8_ptr,
        N,
        sqw_n,
        sws_n,
        sws_g,
        sout_n,
        GROUP_SIZE: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        # 2D Grid: (cdiv(N, BLOCK_N), K // 128) -> 100% single-pass with cached row_scale!
        pid_n = tl.program_id(0)
        c = tl.program_id(1)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = rn < N
        rk64 = tl.arange(0, 64)

        inv_sc = 1.0 / tl.load(row_sc_ptr + rn, mask=n_mask, other=1e-8).to(tl.float32)
        bp = tl.load(
            qw_ptr + rn[:, None] * sqw_n + (c * 64 + rk64)[None, :],
            mask=n_mask[:, None],
            other=0,
        )
        lo = ((bp << 4) >> 4).to(tl.float32)
        hi = (bp >> 4).to(tl.float32)
        if GROUP_SIZE == 64:
            s_lo = tl.load(ws_ptr + rn * sws_n + (2 * c) * sws_g, mask=n_mask, other=0.0).to(tl.float32)
            s_hi = tl.load(ws_ptr + rn * sws_n + (2 * c + 1) * sws_g, mask=n_mask, other=0.0).to(tl.float32)
        else:
            s_lo = tl.load(ws_ptr + rn * sws_n + c * sws_g, mask=n_mask, other=0.0).to(tl.float32)
            s_hi = s_lo
        q_lo = tl.clamp(libdevice.rint(lo * (s_lo * inv_sc)[:, None]), -127.0, 127.0).to(tl.int8)
        q_hi = tl.clamp(libdevice.rint(hi * (s_hi * inv_sc)[:, None]), -127.0, 127.0).to(tl.int8)
        tl.store(
            out_i8_ptr + rn[:, None].to(tl.int64) * sout_n + (c * 128 + rk64)[None, :],
            q_lo,
            mask=n_mask[:, None],
        )
        tl.store(
            out_i8_ptr + rn[:, None].to(tl.int64) * sout_n + (c * 128 + 64 + rk64)[None, :],
            q_hi,
            mask=n_mask[:, None],
        )

    @triton.jit
    def _unpack_w4_signed_to_int8_kernel(
        qw_ptr,
        ws_ptr,
        out_i8_ptr,
        out_sc_ptr,
        N,
        K,
        sqw_n,
        sws_n,
        sws_g,
        sout_n,
        GROUP_SIZE: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        # Single-pass over qw_ptr: compute row_amax upper-bound = max_g(|ws[row, g]|) * 8.0
        # from the tiny ws_ptr scale vector, then unpack in 1 pass over qw_ptr!
        pid_n = tl.program_id(0)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = rn < N
        rk64 = tl.arange(0, 64)
        num_c = K // 128
        num_g = K // GROUP_SIZE

        ws_max = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for g in range(0, num_g):
            sg = tl.abs(tl.load(ws_ptr + rn * sws_n + g * sws_g, mask=n_mask, other=0.0).to(tl.float32))
            ws_max = tl.maximum(ws_max, sg)

        row_sc = tl.maximum(ws_max * (8.0 / 127.0), 1e-8)
        inv_sc = 1.0 / row_sc
        tl.store(out_sc_ptr + rn, row_sc, mask=n_mask)

        for c in range(0, num_c):
            bp = tl.load(
                qw_ptr + rn[:, None] * sqw_n + (c * 64 + rk64)[None, :],
                mask=n_mask[:, None],
                other=0,
            )
            lo = ((bp << 4) >> 4).to(tl.float32)
            hi = (bp >> 4).to(tl.float32)
            if GROUP_SIZE == 64:
                s_lo = tl.load(ws_ptr + rn * sws_n + (2 * c) * sws_g, mask=n_mask, other=0.0).to(tl.float32)
                s_hi = tl.load(ws_ptr + rn * sws_n + (2 * c + 1) * sws_g, mask=n_mask, other=0.0).to(tl.float32)
            else:
                s_lo = tl.load(ws_ptr + rn * sws_n + c * sws_g, mask=n_mask, other=0.0).to(tl.float32)
                s_hi = s_lo
            q_lo = tl.clamp(libdevice.rint(lo * (s_lo * inv_sc)[:, None]), -127.0, 127.0).to(tl.int8)
            q_hi = tl.clamp(libdevice.rint(hi * (s_hi * inv_sc)[:, None]), -127.0, 127.0).to(tl.int8)
            tl.store(
                out_i8_ptr + rn[:, None].to(tl.int64) * sout_n + (c * 128 + rk64)[None, :],
                q_lo,
                mask=n_mask[:, None],
            )
            tl.store(
                out_i8_ptr + rn[:, None].to(tl.int64) * sout_n + (c * 128 + 64 + rk64)[None, :],
                q_hi,
                mask=n_mask[:, None],
            )

    @triton.jit
    def _w4_signed_col_amax_kernel(
        qw_ptr,
        ws_ptr,
        amax_i32_ptr,
        N,
        sqw_n,
        sqw_k,
        sws_n,
        sws_g,
        GROUP_SIZE: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        # Grid: (cdiv(N, BLOCK_N), K // 128) -> computes exact column amax via non-negative fp32->i32 atomic_max
        pid_n = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1).to(tl.int64)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = rn < N
        rk64 = tl.arange(0, 64)

        bp = tl.load(
            qw_ptr + rn[:, None] * sqw_n + (pid_c * 64 + rk64)[None, :] * sqw_k,
            mask=n_mask[:, None],
            other=0,
        )
        lo = ((bp << 4) >> 4).to(tl.float32)
        hi = (bp >> 4).to(tl.float32)
        if GROUP_SIZE == 64:
            s_lo = tl.load(ws_ptr + rn * sws_n + (2 * pid_c) * sws_g, mask=n_mask, other=0.0).to(tl.float32)
            s_hi = tl.load(ws_ptr + rn * sws_n + (2 * pid_c + 1) * sws_g, mask=n_mask, other=0.0).to(tl.float32)
        else:
            s_lo = tl.load(ws_ptr + rn * sws_n + pid_c * sws_g, mask=n_mask, other=0.0).to(tl.float32)
            s_hi = s_lo

        max_lo = tl.max(tl.where(n_mask[:, None], tl.abs(lo * s_lo[:, None]), 0.0), axis=0)
        max_hi = tl.max(tl.where(n_mask[:, None], tl.abs(hi * s_hi[:, None]), 0.0), axis=0)
        tl.atomic_max(amax_i32_ptr + pid_c * 128 + rk64, max_lo.to(tl.int32, bitcast=True))
        tl.atomic_max(amax_i32_ptr + pid_c * 128 + 64 + rk64, max_hi.to(tl.int32, bitcast=True))

    @triton.jit
    def _unpack_w4_signed_to_int8_transposed_kernel(
        qw_ptr,
        ws_ptr,
        amax_i32_ptr,
        col_sc_ptr,
        out_t_i8_ptr,
        out_t_sc_ptr,
        N,
        sqw_n,
        sws_n,
        sws_g,
        sout_k,
        GROUP_SIZE: tl.constexpr,
        HAS_COL_SCALE: tl.constexpr,
        WRITE_SC: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        # Grid: (cdiv(N, BLOCK_N), K // 128) -> coalesced [64, BLOCK_N] transposed writes to [K, N]!
        pid_n = tl.program_id(0)
        pid_c = tl.program_id(1)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = rn < N
        rk64 = tl.arange(0, 64)

        if HAS_COL_SCALE:
            sc_lo = tl.load(col_sc_ptr + pid_c * 128 + rk64).to(tl.float32)
            sc_hi = tl.load(col_sc_ptr + pid_c * 128 + 64 + rk64).to(tl.float32)
        else:
            amax_lo = tl.load(amax_i32_ptr + pid_c * 128 + rk64).to(tl.float32, bitcast=True)
            amax_hi = tl.load(amax_i32_ptr + pid_c * 128 + 64 + rk64).to(tl.float32, bitcast=True)
            sc_lo = tl.maximum(amax_lo * (1.0 / 127.0), 1e-8)
            sc_hi = tl.maximum(amax_hi * (1.0 / 127.0), 1e-8)
        if WRITE_SC:
            if pid_n == 0:
                tl.store(out_t_sc_ptr + pid_c * 128 + rk64, sc_lo)
                tl.store(out_t_sc_ptr + pid_c * 128 + 64 + rk64, sc_hi)

        bp = tl.load(
            qw_ptr + rn[:, None] * sqw_n + (pid_c * 64 + rk64)[None, :],
            mask=n_mask[:, None],
            other=0,
        )
        lo = ((bp << 4) >> 4).to(tl.float32)
        hi = (bp >> 4).to(tl.float32)
        if GROUP_SIZE == 64:
            s_lo = tl.load(ws_ptr + rn * sws_n + (2 * pid_c) * sws_g, mask=n_mask, other=0.0).to(tl.float32)
            s_hi = tl.load(ws_ptr + rn * sws_n + (2 * pid_c + 1) * sws_g, mask=n_mask, other=0.0).to(tl.float32)
        else:
            s_lo = tl.load(ws_ptr + rn * sws_n + pid_c * sws_g, mask=n_mask, other=0.0).to(tl.float32)
            s_hi = s_lo

        w_lo_t = tl.trans(lo * s_lo[:, None])  # [64, BLOCK_N]
        w_hi_t = tl.trans(hi * s_hi[:, None])  # [64, BLOCK_N]
        q_lo_t = tl.clamp(libdevice.rint(w_lo_t * (1.0 / sc_lo)[:, None]), -127.0, 127.0).to(tl.int8)
        q_hi_t = tl.clamp(libdevice.rint(w_hi_t * (1.0 / sc_hi)[:, None]), -127.0, 127.0).to(tl.int8)

        tl.store(
            out_t_i8_ptr + (pid_c * 128 + rk64)[:, None].to(tl.int64) * sout_k + rn[None, :],
            q_lo_t,
            mask=n_mask[None, :],
        )
        tl.store(
            out_t_i8_ptr + (pid_c * 128 + 64 + rk64)[:, None].to(tl.int64) * sout_k + rn[None, :],
            q_hi_t,
            mask=n_mask[None, :],
        )

    @triton.jit
    def _decode_e2m1_nibble(nib):
        """Exact branchless register decode of 4-bit FP4 E2M1 nibble -> FP32."""
        nib32 = nib.to(tl.int32)
        mag = nib32 & 7
        sign = (nib32 & 8) << 28
        bits = tl.where(mag >= 2, (mag << 22) + 0x3F000000, tl.where(mag == 1, 0x3F000000, 0))
        return (bits | sign).to(tl.float32, bitcast=True)

    @triton.jit
    def _decode_e2m1_pair_f16_ptx(bp_u8, sb_f16):
        """Bit-exact PTX decode of packed NVFP4 byte (lo, hi) * sb_f16 -> (lo_f16, hi_f16) via prmt.b32 + mul.f16x2."""
        return tl.inline_asm_elementwise(
            asm="""
            {
                .reg .u32 bp, lm, hm, sel;
                .reg .b32 raw, s2, out;
                cvt.u32.u8 bp, $2;
                and.b32 lm, bp, 7;
                bfe.u32 hm, bp, 4, 3;
                shl.b32 lm, lm, 4;
                shl.b32 hm, hm, 12;
                or.b32 sel, lm, hm;
                prmt.b32 raw, 0x3E3C3800, 0x46444240, sel;
                and.b32 lm, bp, 8;
                and.b32 hm, bp, 128;
                shl.b32 lm, lm, 12;
                shl.b32 hm, hm, 24;
                lop3.b32 raw, raw, lm, hm, 0xFE;
                mov.b32 s2, {$3, $3};
                mul.f16x2 out, raw, s2;
                mov.b32 {$0, $1}, out;
            }
            """,
            constraints="=h,=h,r,h",
            args=[bp_u8, sb_f16],
            dtype=(tl.float16, tl.float16),
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def _decode_fp8_e4m3fn_to_f32(b_u8):
        """Bit-exact OCP FP8 E4M3FN uint8 -> float32 (for SM < 8.9 where Triton lacks fp8e4nv)."""
        u = b_u8.to(tl.int32)
        sign = (u & 0x80) << 24
        exp = (u >> 3) & 0x0F
        mant = u & 0x07
        normal_bits = sign | ((exp + 120) << 23) | (mant << 20)
        normal = normal_bits.to(tl.float32, bitcast=True)
        sub_mag = mant.to(tl.float32) * (1.0 / 512.0)
        sub = tl.where((u & 0x80) != 0, -sub_mag, sub_mag)
        return tl.where(exp == 0, sub, normal)

    @triton.jit
    def _decode_fp8_e4m3fn_to_f16(b_u8):
        """Bit-exact OCP FP8 E4M3FN uint8 -> float16 (for SM < 8.9 where Triton lacks fp8e4nv)."""
        u = b_u8.to(tl.int32)
        sign = (u & 0x80) << 8
        exp = (u >> 3) & 0x0F
        mant = u & 0x07
        normal_bits = (sign | ((exp + 8) << 10) | (mant << 7)).to(tl.int16)
        normal = normal_bits.to(tl.float16, bitcast=True)
        sub_mag = mant.to(tl.float16) * 0.001953125
        sub = tl.where((u & 0x80) != 0, -sub_mag, sub_mag)
        return tl.where(exp == 0, sub, normal)

    @triton.jit
    def _unpack_nvfp4_to_int8_1pass_kernel(
        wp_ptr,
        ws_ptr,
        gs_ptr,
        row_sc_ptr,
        out_i8_ptr,
        N,
        K,
        swp_n,
        sws_n,
        sout_n,
        HAS_GLOBAL_SCALE: tl.constexpr,
        WS_IS_U8: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        # 2D Grid: (cdiv(N, BLOCK_N), cdiv(K, 128)) -> single-pass with cached row_scale!
        pid_n = tl.program_id(0)
        c = tl.program_id(1)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = rn < N
        inv_gs = 1.0 / tl.load(gs_ptr).to(tl.float32) if HAS_GLOBAL_SCALE else 1.0
        inv_sc = 1.0 / tl.load(row_sc_ptr + rn, mask=n_mask, other=1e-8).to(tl.float32)

        rj64 = tl.arange(0, 64)
        j_off = c * 64 + rj64
        j_mask = j_off < (K // 2)
        g_off = j_off // 8
        g_mask = g_off < (K // 16)

        bp = tl.load(
            wp_ptr + rn[:, None] * swp_n + j_off[None, :],
            mask=n_mask[:, None] & j_mask[None, :],
            other=0,
        ).to(tl.int32)
        if WS_IS_U8:
            ws_raw = tl.load(
                ws_ptr + rn[:, None] * sws_n + g_off[None, :],
                mask=n_mask[:, None] & g_mask[None, :],
                other=0,
            )
            ws_f32 = _decode_fp8_e4m3fn_to_f32(ws_raw)
        else:
            ws_f32 = tl.load(
                ws_ptr + rn[:, None] * sws_n + g_off[None, :],
                mask=n_mask[:, None] & g_mask[None, :],
                other=0.0,
            ).to(tl.float32)
        sc = ws_f32 * (inv_gs * inv_sc[:, None])
        q_lo = tl.clamp(libdevice.rint(_decode_e2m1_nibble(bp & 0x0F) * sc), -127.0, 127.0).to(tl.int8)
        q_hi = tl.clamp(libdevice.rint(_decode_e2m1_nibble((bp >> 4) & 0x0F) * sc), -127.0, 127.0).to(tl.int8)
        q_inter = tl.reshape(tl.join(q_lo, q_hi), (BLOCK_N, 128))
        k_off = c * 128 + tl.arange(0, 128)
        tl.store(
            out_i8_ptr + rn[:, None].to(tl.int64) * sout_n + k_off[None, :],
            q_inter,
            mask=n_mask[:, None] & (k_off[None, :] < K),
        )

    @triton.jit
    def _unpack_nvfp4_to_int8_kernel(
        wp_ptr,
        ws_ptr,
        gs_ptr,
        out_i8_ptr,
        out_sc_ptr,
        N,
        K,
        swp_n,
        sws_n,
        sout_n,
        HAS_GLOBAL_SCALE: tl.constexpr,
        WS_IS_U8: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        # Single-pass over wp_ptr: compute row_amax upper-bound = max_g(|ws[row, g]|) * inv_gs * 6.0
        # from the small FP8 block-scale vector, then decode + quantize in 1 pass!
        pid_n = tl.program_id(0)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = rn < N
        inv_gs = 1.0 / tl.load(gs_ptr).to(tl.float32) if HAS_GLOBAL_SCALE else 1.0

        rj64 = tl.arange(0, 64)  # 64 packed bytes = 128 elements = 8 block-16 groups
        num_c = tl.cdiv(K, 128)
        half_k = K // 2
        num_g = K // 16

        # Tiny pass over ws_ptr only (1/8th the bytes of wp_ptr) to get exact upper-bound row_amax
        rg8 = tl.arange(0, 8)
        ws_max = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for c in range(0, num_c):
            g_off = c * 8 + rg8
            g_mask = g_off < num_g
            if WS_IS_U8:
                sg_raw = tl.load(
                    ws_ptr + rn[:, None] * sws_n + g_off[None, :],
                    mask=n_mask[:, None] & g_mask[None, :],
                    other=0,
                )
                sg = _decode_fp8_e4m3fn_to_f32(sg_raw)
            else:
                sg = tl.load(
                    ws_ptr + rn[:, None] * sws_n + g_off[None, :],
                    mask=n_mask[:, None] & g_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
            ws_max = tl.maximum(ws_max, tl.max(tl.abs(sg), axis=1))

        row_sc = tl.maximum(ws_max * (inv_gs * (6.0 / 127.0)), 1e-8)
        inv_sc = 1.0 / row_sc
        tl.store(out_sc_ptr + rn, row_sc, mask=n_mask)

        # Single pass over wp_ptr: decode + quantize + interleave coalesced [BLOCK_N, 128] stores
        rk128 = tl.arange(0, 128)
        for c in range(0, num_c):
            j_off = c * 64 + rj64
            j_mask = j_off < half_k
            g_off = j_off // 8
            g_mask = g_off < num_g
            bp = tl.load(
                wp_ptr + rn[:, None] * swp_n + j_off[None, :],
                mask=n_mask[:, None] & j_mask[None, :],
                other=0,
            ).to(tl.int32)
            if WS_IS_U8:
                ws_raw = tl.load(
                    ws_ptr + rn[:, None] * sws_n + g_off[None, :],
                    mask=n_mask[:, None] & g_mask[None, :],
                    other=0,
                )
                ws_f32 = _decode_fp8_e4m3fn_to_f32(ws_raw)
            else:
                ws_f32 = tl.load(
                    ws_ptr + rn[:, None] * sws_n + g_off[None, :],
                    mask=n_mask[:, None] & g_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
            sc = ws_f32 * (inv_gs * inv_sc[:, None])
            q_lo = tl.clamp(libdevice.rint(_decode_e2m1_nibble(bp & 0x0F) * sc), -127.0, 127.0).to(tl.int8)
            q_hi = tl.clamp(libdevice.rint(_decode_e2m1_nibble((bp >> 4) & 0x0F) * sc), -127.0, 127.0).to(tl.int8)
            q_inter = tl.reshape(tl.join(q_lo, q_hi), (BLOCK_N, 128))
            k_off = c * 128 + rk128
            tl.store(
                out_i8_ptr + rn[:, None].to(tl.int64) * sout_n + k_off[None, :],
                q_inter,
                mask=n_mask[:, None] & (k_off[None, :] < K),
            )

    @triton.jit
    def _nvfp4_col_amax_kernel(
        wp_ptr,
        ws_ptr,
        gs_ptr,
        amax_i32_ptr,
        N,
        K,
        swp_n,
        swp_k,
        sws_n,
        sws_g,
        HAS_GLOBAL_SCALE: tl.constexpr,
        WS_IS_U8: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        # Grid: (cdiv(N, BLOCK_N), cdiv(K, 64)) -> 32 bytes = 64 elements per tile
        pid_n = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1).to(tl.int64)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = rn < N
        inv_gs = 1.0 / tl.load(gs_ptr).to(tl.float32) if HAS_GLOBAL_SCALE else 1.0

        rj = pid_c * 32 + tl.arange(0, 32)
        j_mask = rj < (K // 2)
        g_off = rj // 8
        g_mask = g_off < (K // 16)

        bp = tl.load(
            wp_ptr + rn[:, None] * swp_n + rj[None, :] * swp_k,
            mask=n_mask[:, None] & j_mask[None, :],
            other=0,
        ).to(tl.int32)
        if WS_IS_U8:
            ws_raw = tl.load(
                ws_ptr + rn[:, None] * sws_n + g_off[None, :] * sws_g,
                mask=n_mask[:, None] & g_mask[None, :],
                other=0,
            )
            ws_f32 = _decode_fp8_e4m3fn_to_f32(ws_raw)
        else:
            ws_f32 = tl.load(
                ws_ptr + rn[:, None] * sws_n + g_off[None, :] * sws_g,
                mask=n_mask[:, None] & g_mask[None, :],
                other=0.0,
            ).to(tl.float32)
        sc = ws_f32 * inv_gs
        v_lo = tl.abs(_decode_e2m1_nibble(bp & 0x0F) * sc)
        v_hi = tl.abs(_decode_e2m1_nibble((bp >> 4) & 0x0F) * sc)
        max_lo = tl.max(tl.where(n_mask[:, None] & j_mask[None, :], v_lo, 0.0), axis=0)
        max_hi = tl.max(tl.where(n_mask[:, None] & j_mask[None, :], v_hi, 0.0), axis=0)
        k_lo = 2 * rj
        k_hi = 2 * rj + 1
        tl.atomic_max(amax_i32_ptr + k_lo, max_lo.to(tl.int32, bitcast=True), mask=k_lo < K)
        tl.atomic_max(amax_i32_ptr + k_hi, max_hi.to(tl.int32, bitcast=True), mask=k_hi < K)

    @triton.jit
    def _unpack_nvfp4_to_int8_transposed_kernel(
        wp_ptr,
        ws_ptr,
        gs_ptr,
        amax_i32_ptr,
        col_sc_ptr,
        out_t_i8_ptr,
        out_t_sc_ptr,
        N,
        K,
        swp_n,
        sws_n,
        sout_k,
        HAS_GLOBAL_SCALE: tl.constexpr,
        HAS_COL_SCALE: tl.constexpr,
        WRITE_SC: tl.constexpr,
        WS_IS_U8: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        # Grid: (cdiv(N, BLOCK_N), cdiv(K, 64)) -> coalesced [64, BLOCK_N] writes to [K, N]
        pid_n = tl.program_id(0)
        pid_c = tl.program_id(1)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = rn < N
        inv_gs = 1.0 / tl.load(gs_ptr).to(tl.float32) if HAS_GLOBAL_SCALE else 1.0

        rk = pid_c * 64 + tl.arange(0, 64)
        k_mask = rk < K
        if HAS_COL_SCALE:
            sc_k = tl.load(col_sc_ptr + rk, mask=k_mask, other=1e-8).to(tl.float32)
        else:
            amax_k = tl.load(amax_i32_ptr + rk, mask=k_mask, other=0).to(tl.float32, bitcast=True)
            sc_k = tl.maximum(amax_k * (1.0 / 127.0), 1e-8)
        if WRITE_SC:
            if pid_n == 0:
                tl.store(out_t_sc_ptr + rk, sc_k, mask=k_mask)

        rj = pid_c * 32 + tl.arange(0, 32)
        j_mask = rj < (K // 2)
        g_off = rj // 8
        g_mask = g_off < (K // 16)

        bp = tl.load(
            wp_ptr + rn[:, None] * swp_n + rj[None, :],
            mask=n_mask[:, None] & j_mask[None, :],
            other=0,
        ).to(tl.int32)
        if WS_IS_U8:
            ws_raw = tl.load(
                ws_ptr + rn[:, None] * sws_n + g_off[None, :],
                mask=n_mask[:, None] & g_mask[None, :],
                other=0,
            )
            ws_f32 = _decode_fp8_e4m3fn_to_f32(ws_raw)
        else:
            ws_f32 = tl.load(
                ws_ptr + rn[:, None] * sws_n + g_off[None, :],
                mask=n_mask[:, None] & g_mask[None, :],
                other=0.0,
            ).to(tl.float32)
        sc = ws_f32 * inv_gs
        v_lo = _decode_e2m1_nibble(bp & 0x0F) * sc
        v_hi = _decode_e2m1_nibble((bp >> 4) & 0x0F) * sc
        v_inter = tl.reshape(tl.join(v_lo, v_hi), (BLOCK_N, 64))  # [BLOCK_N, 64]
        v_t = tl.trans(v_inter)  # [64, BLOCK_N]
        q_t = tl.clamp(libdevice.rint(v_t * (1.0 / sc_k)[:, None]), -127.0, 127.0).to(tl.int8)
        tl.store(
            out_t_i8_ptr + rk[:, None].to(tl.int64) * sout_k + rn[None, :],
            q_t,
            mask=k_mask[:, None] & n_mask[None, :],
        )

    # -------------------------------------------------------------------------
    # 8. Non-Atomic L2-Resident Split-K GEMMs for Small M <= 256 (lopt126)
    # -------------------------------------------------------------------------
    @triton.jit
    def _splitk_reduce_ep_kernel(
        Partials_ptr,
        SA_ptr,
        SB_ptr,
        Bias_ptr,
        Res_ptr,
        Gate_ptr,
        C_ptr,
        M,
        N,
        T,
        H_out,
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
        HAS_SB: tl.constexpr,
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

        acc = tl.zeros((BM, BN), dtype=tl.float32)
        base_ptrs = Partials_ptr + rm[:, None] * sp_m + rn[None, :] * sp_n
        for s in tl.static_range(SPLIT_K):
            acc += tl.load(base_ptrs + s * sp_s, mask=mask, other=0.0).to(tl.float32)

        sa = tl.load(SA_ptr + rm, mask=m_mask, other=0.0).to(tl.float32)[:, None]
        if HAS_SB:
            sb = tl.load(SB_ptr + rn, mask=n_mask, other=0.0).to(tl.float32)[None, :]
            y = acc * (sa * sb)
        else:
            y = acc * sa
        if HAS_BIAS:
            bias = tl.load(Bias_ptr + rn, mask=n_mask, other=0.0).to(tl.float32)
            y = y + bias[None, :]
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

    @triton.autotune(
        configs=[
            # SPLIT_K = 1
            triton.Config({"BM": 64, "BN": 64, "BK": 64, "SPLIT_K": 1}, num_warps=4, num_stages=3),
            triton.Config({"BM": 64, "BN": 64, "BK": 128, "SPLIT_K": 1}, num_warps=4, num_stages=3),
            triton.Config({"BM": 64, "BN": 128, "BK": 64, "SPLIT_K": 1}, num_warps=4, num_stages=3),
            triton.Config({"BM": 64, "BN": 128, "BK": 128, "SPLIT_K": 1}, num_warps=4, num_stages=3),
            triton.Config({"BM": 128, "BN": 64, "BK": 64, "SPLIT_K": 1}, num_warps=4, num_stages=3),
            triton.Config({"BM": 128, "BN": 64, "BK": 128, "SPLIT_K": 1}, num_warps=4, num_stages=3),
            triton.Config({"BM": 128, "BN": 128, "BK": 64, "SPLIT_K": 1}, num_warps=4, num_stages=3),
            triton.Config({"BM": 128, "BN": 128, "BK": 128, "SPLIT_K": 1}, num_warps=8, num_stages=3),
            # SPLIT_K = 2
            triton.Config({"BM": 64, "BN": 64, "BK": 128, "SPLIT_K": 2}, num_warps=4, num_stages=3),
            triton.Config({"BM": 64, "BN": 128, "BK": 64, "SPLIT_K": 2}, num_warps=4, num_stages=3),
            triton.Config({"BM": 64, "BN": 128, "BK": 128, "SPLIT_K": 2}, num_warps=4, num_stages=3),
            triton.Config({"BM": 128, "BN": 64, "BK": 64, "SPLIT_K": 2}, num_warps=4, num_stages=3),
            triton.Config({"BM": 128, "BN": 64, "BK": 128, "SPLIT_K": 2}, num_warps=4, num_stages=3),
            triton.Config({"BM": 128, "BN": 128, "BK": 64, "SPLIT_K": 2}, num_warps=4, num_stages=3),
            triton.Config({"BM": 128, "BN": 128, "BK": 128, "SPLIT_K": 2}, num_warps=8, num_stages=3),
            # SPLIT_K = 4 (s=3 maximizes SM occupancy for small-M memory-bound Split-K!)
            triton.Config({"BM": 64, "BN": 64, "BK": 64, "SPLIT_K": 4}, num_warps=4, num_stages=3),
            triton.Config({"BM": 64, "BN": 64, "BK": 128, "SPLIT_K": 4}, num_warps=4, num_stages=3),
            triton.Config({"BM": 64, "BN": 128, "BK": 64, "SPLIT_K": 4}, num_warps=4, num_stages=3),
            triton.Config({"BM": 64, "BN": 128, "BK": 128, "SPLIT_K": 4}, num_warps=4, num_stages=3),
            triton.Config({"BM": 128, "BN": 64, "BK": 64, "SPLIT_K": 4}, num_warps=4, num_stages=3),
            triton.Config({"BM": 128, "BN": 64, "BK": 128, "SPLIT_K": 4}, num_warps=4, num_stages=3),
            triton.Config({"BM": 128, "BN": 128, "BK": 64, "SPLIT_K": 4}, num_warps=4, num_stages=3),
            # SPLIT_K = 8 (s=3 -> ~1.2 TB/s effective bandwidth on RTX 4090!)
            triton.Config({"BM": 64, "BN": 64, "BK": 64, "SPLIT_K": 8}, num_warps=4, num_stages=3),
            triton.Config({"BM": 64, "BN": 64, "BK": 128, "SPLIT_K": 8}, num_warps=4, num_stages=3),
            triton.Config({"BM": 64, "BN": 128, "BK": 64, "SPLIT_K": 8}, num_warps=4, num_stages=3),
            triton.Config({"BM": 128, "BN": 64, "BK": 64, "SPLIT_K": 8}, num_warps=4, num_stages=3),
            triton.Config({"BM": 128, "BN": 64, "BK": 128, "SPLIT_K": 8}, num_warps=4, num_stages=3),
            triton.Config({"BM": 64, "BN": 64, "BK": 64, "SPLIT_K": 8}, num_warps=4, num_stages=4),
            triton.Config({"BM": 128, "BN": 64, "BK": 64, "SPLIT_K": 8}, num_warps=4, num_stages=4),
            # SM 7.5 (Turing) num_stages=2 configs
            triton.Config({"BM": 64, "BN": 64, "BK": 64, "SPLIT_K": 1}, num_warps=4, num_stages=2),
            triton.Config({"BM": 64, "BN": 64, "BK": 64, "SPLIT_K": 4}, num_warps=4, num_stages=2),
            triton.Config({"BM": 64, "BN": 128, "BK": 64, "SPLIT_K": 4}, num_warps=4, num_stages=2),
        ],
        key=["M_BUCKET", "N", "K", "IS_FP8", "ADJOINT", "USE_F16_ACC"],
        prune_configs_by={"early_config_prune": prune_configs_for_sm},
    )
    @triton.jit
    def _splitk_l2_gemm_kernel(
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
        USE_F16_ACC: tl.constexpr,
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

        a_ptrs = A_ptr + rm_s[:, None] * sa_m + (k_base + rk)[None, :]
        if ADJOINT:
            if EVEN_N:
                rn_s = tl.max_contiguous(tl.multiple_of(rn, BN), BN)
                b_ptrs = B_ptr + (k_base + rk)[:, None] * sb_k + rn_s[None, :]
            else:
                b_ptrs = B_ptr + (k_base + rk)[:, None] * sb_k + rn[None, :]
        else:
            rn_s = tl.where(n_mask, rn, 0)
            b_ptrs = B_ptr + rn_s[None, :] * sb_n + (k_base + rk)[:, None]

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

        if SPLIT_K == 1:
            sa = tl.load(SA_ptr + rm, mask=m_mask, other=0.0).to(tl.float32)[:, None]
            if ADJOINT:
                y = acc_f32 * sa
            else:
                sb = tl.load(SB_ptr + rn, mask=n_mask, other=0.0).to(tl.float32)[None, :]
                y = acc_f32 * (sa * sb)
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
            tl.store(p_ptrs, acc_f32, mask=m_mask[:, None] & n_mask[None, :])

    @triton.autotune(
        configs=[
            triton.Config({"BM": 64, "BN": 64, "SPLIT_K": 1}, num_warps=4, num_stages=3),
            triton.Config({"BM": 64, "BN": 128, "SPLIT_K": 1}, num_warps=4, num_stages=3),
            triton.Config({"BM": 128, "BN": 64, "SPLIT_K": 1}, num_warps=4, num_stages=3),
            triton.Config({"BM": 128, "BN": 128, "SPLIT_K": 1}, num_warps=4, num_stages=3),
            triton.Config({"BM": 64, "BN": 64, "SPLIT_K": 2}, num_warps=4, num_stages=3),
            triton.Config({"BM": 64, "BN": 128, "SPLIT_K": 2}, num_warps=4, num_stages=3),
            triton.Config({"BM": 128, "BN": 64, "SPLIT_K": 2}, num_warps=4, num_stages=3),
            triton.Config({"BM": 64, "BN": 64, "SPLIT_K": 4}, num_warps=4, num_stages=3),
            triton.Config({"BM": 64, "BN": 128, "SPLIT_K": 4}, num_warps=4, num_stages=3),
            triton.Config({"BM": 128, "BN": 64, "SPLIT_K": 4}, num_warps=4, num_stages=3),
            triton.Config({"BM": 64, "BN": 64, "SPLIT_K": 8}, num_warps=4, num_stages=3),
            triton.Config({"BM": 64, "BN": 128, "SPLIT_K": 8}, num_warps=4, num_stages=3),
            triton.Config({"BM": 128, "BN": 64, "SPLIT_K": 8}, num_warps=4, num_stages=3),
            # SM 7.5 (Turing) num_stages=2 configs
            triton.Config({"BM": 64, "BN": 64, "SPLIT_K": 1}, num_warps=4, num_stages=2),
            triton.Config({"BM": 64, "BN": 64, "SPLIT_K": 4}, num_warps=4, num_stages=2),
            triton.Config({"BM": 64, "BN": 128, "SPLIT_K": 4}, num_warps=4, num_stages=2),
        ],
        key=["M_BUCKET", "N", "K", "GROUP_SIZE"],
        prune_configs_by={"early_config_prune": prune_configs_for_sm},
    )
    @triton.jit
    def _w4a8_coalesced_splitk_l2_kernel(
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
        HAS_BIAS: tl.constexpr,
        HAS_RES: tl.constexpr,
        HAS_GATE: tl.constexpr,
        OUT_BHTD: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        SPLIT_K: tl.constexpr,
    ):
        # Signed 2's-complement W4A8 with coalesced [num_g, N] scales & non-atomic L2 Split-K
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
            b_ptrs = B_packed_ptr + rn_s[None, :] * sb_n + (g_start * 64 + rk_half)[:, None]
            a_lo_ptrs = A_ptr + rm_s[:, None] * sa_m + (g_start * 128 + rk_half)[None, :]
            a_hi_ptrs = A_ptr + rm_s[:, None] * sa_m + (g_start * 128 + 64 + rk_half)[None, :]
            scale_mul = 2 if GROUP_SIZE == 64 else 1
            sb_ptrs = SB_ptr + (g_start * scale_mul) * sbs_g + rn_s * sbs_n

            for _ in range(g_start, g_end):
                bp = tl.load(b_ptrs)
                b_lo = (bp << 4) >> 4
                b_hi = bp >> 4
                a_lo = tl.load(a_lo_ptrs)
                a_hi = tl.load(a_hi_ptrs)
                if GROUP_SIZE == 64:
                    dot_lo = tl.dot(a_lo, b_lo, out_dtype=tl.int32)
                    sb_lo = tl.load(sb_ptrs).to(tl.float32)
                    acc_f32 += dot_lo.to(tl.float32) * sb_lo[None, :]
                    dot_hi = tl.dot(a_hi, b_hi, out_dtype=tl.int32)
                    sb_hi = tl.load(sb_ptrs + sbs_g).to(tl.float32)
                    acc_f32 += dot_hi.to(tl.float32) * sb_hi[None, :]
                    sb_ptrs += 2 * sbs_g
                else:
                    dot_g = tl.dot(a_lo, b_lo, out_dtype=tl.int32)
                    dot_g = tl.dot(a_hi, b_hi, acc=dot_g, out_dtype=tl.int32)
                    sb = tl.load(sb_ptrs).to(tl.float32)
                    acc_f32 += dot_g.to(tl.float32) * sb[None, :]
                    sb_ptrs += sbs_g
                b_ptrs += 64
                a_lo_ptrs += 128
                a_hi_ptrs += 128

        if SPLIT_K == 1:
            sa = tl.load(SA_ptr + rm, mask=m_mask, other=0.0).to(tl.float32)[:, None]
            y = acc_f32 * sa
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
            tl.store(p_ptrs, acc_f32, mask=m_mask[:, None] & n_mask[None, :])

    @triton.autotune(
        configs=[
            # SPLIT_K = 1
            triton.Config({"BM": 64, "BN": 64, "BK": 64, "SPLIT_K": 1}, num_warps=4, num_stages=3),
            triton.Config({"BM": 128, "BN": 64, "BK": 64, "SPLIT_K": 1}, num_warps=4, num_stages=3),
            triton.Config({"BM": 128, "BN": 128, "BK": 64, "SPLIT_K": 1}, num_warps=8, num_stages=3),
            # SPLIT_K = 2
            triton.Config({"BM": 64, "BN": 128, "BK": 64, "SPLIT_K": 2}, num_warps=4, num_stages=3),
            triton.Config({"BM": 128, "BN": 64, "BK": 64, "SPLIT_K": 2}, num_warps=4, num_stages=3),
            triton.Config({"BM": 128, "BN": 64, "BK": 128, "SPLIT_K": 2}, num_warps=4, num_stages=3),
            # SPLIT_K = 4
            triton.Config({"BM": 64, "BN": 64, "BK": 64, "SPLIT_K": 4}, num_warps=4, num_stages=3),
            triton.Config({"BM": 64, "BN": 128, "BK": 64, "SPLIT_K": 4}, num_warps=4, num_stages=3),
            triton.Config({"BM": 128, "BN": 64, "BK": 64, "SPLIT_K": 4}, num_warps=4, num_stages=3),
            triton.Config({"BM": 128, "BN": 128, "BK": 64, "SPLIT_K": 4}, num_warps=4, num_stages=3),
            triton.Config({"BM": 128, "BN": 128, "BK": 64, "SPLIT_K": 4}, num_warps=8, num_stages=3),
            triton.Config({"BM": 128, "BN": 64, "BK": 128, "SPLIT_K": 4}, num_warps=4, num_stages=3),
            # SPLIT_K = 8
            triton.Config({"BM": 64, "BN": 64, "BK": 64, "SPLIT_K": 8}, num_warps=4, num_stages=3),
            triton.Config({"BM": 64, "BN": 128, "BK": 64, "SPLIT_K": 8}, num_warps=4, num_stages=3),
            triton.Config({"BM": 128, "BN": 64, "BK": 64, "SPLIT_K": 8}, num_warps=4, num_stages=3),
            triton.Config({"BM": 128, "BN": 64, "BK": 64, "SPLIT_K": 8}, num_warps=8, num_stages=3),
            triton.Config({"BM": 128, "BN": 128, "BK": 64, "SPLIT_K": 8}, num_warps=4, num_stages=3),
            triton.Config({"BM": 128, "BN": 64, "BK": 128, "SPLIT_K": 8}, num_warps=4, num_stages=3),
            # SM 7.5 Turing num_stages=2 configs
            triton.Config({"BM": 64, "BN": 64, "BK": 64, "SPLIT_K": 4}, num_warps=4, num_stages=2),
            triton.Config({"BM": 64, "BN": 128, "BK": 64, "SPLIT_K": 4}, num_warps=4, num_stages=2),
        ],
        key=["M_BUCKET", "N", "K", "TRANS_SB"],
        prune_configs_by={"early_config_prune": _prune_nvfp4_configs},
    )
    @triton.jit
    def _nvfp4_fp8_splitk_l2_fwd_kernel(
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
        HAS_BIAS: tl.constexpr,
        HAS_RES: tl.constexpr,
        HAS_GATE: tl.constexpr,
        OUT_BHTD: tl.constexpr,
        EVEN_K: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        SPLIT_K: tl.constexpr,
    ):
        # Bit-exact NVFP4 -> FP16 Tensor Core via PTX prmt.b32 + mul.f16x2 & L2 Split-K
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

        acc_f32 = tl.zeros((BM, BN), dtype=tl.float32)
        if kb_start < kb_end:
            a_ptrs = A_ptr + rm_s[:, None].to(tl.int64) * sa_m + (kb_start * BK + rk)[None, :]
            bp_ptrs = Bp_ptr + rn_s[:, None].to(tl.int64) * sb_n + (kb_start * BK_HALF + rj)[None, :]
            if TRANS_SB:
                sb_ptrs = SB_ptr + (kb_start * NG + rg)[:, None].to(tl.int64) * sbs_g + rn_s[None, :] * sbs_n
            else:
                sb_ptrs = SB_ptr + rn_s[:, None].to(tl.int64) * sbs_n + (kb_start * NG + rg)[None, :] * sbs_g

            for _ in range(kb_start, kb_end):
                a_f16 = tl.load(a_ptrs).to(tl.float16)
                bp = tl.load(bp_ptrs)
                if WS_IS_U8:
                    sb_raw = tl.load(sb_ptrs)
                    sb_val = _decode_fp8_e4m3fn_to_f16(sb_raw)
                    sb = tl.trans(sb_val) if TRANS_SB else sb_val
                else:
                    if TRANS_SB:
                        sb = tl.trans(tl.load(sb_ptrs).to(tl.float16))
                    else:
                        sb = tl.load(sb_ptrs).to(tl.float16)
                sb_b = tl.reshape(tl.broadcast_to(sb[:, :, None], (BN, NG, 8)), (BN, BK_HALF))
                b_lo, b_hi = _decode_e2m1_pair_f16_ptx(bp, sb_b)
                b_f16 = tl.trans(tl.reshape(tl.join(b_lo, b_hi), (BN, BK)))
                acc_f32 = tl.dot(a_f16, b_f16, acc=acc_f32, out_dtype=tl.float32)
                a_ptrs += BK
                bp_ptrs += BK_HALF
                sb_ptrs += NG * sbs_g

        inv_gs = (1.0 / tl.load(GS_ptr).to(tl.float32)) if HAS_GLOBAL_SCALE else 1.0

        if SPLIT_K == 1:
            sa = tl.load(SA_ptr + rm, mask=m_mask, other=0.0).to(tl.float32)[:, None] * inv_gs
            y = acc_f32 * sa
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
            tl.store(p_ptrs, acc_f32 * inv_gs, mask=m_mask[:, None] & n_mask[None, :])

    @triton.autotune(
        configs=[
            # SPLIT_K = 1
            triton.Config({"BM": 64, "BN": 64, "BK": 64, "SPLIT_K": 1}, num_warps=4, num_stages=3),
            triton.Config({"BM": 128, "BN": 64, "BK": 64, "SPLIT_K": 1}, num_warps=4, num_stages=3),
            triton.Config({"BM": 128, "BN": 128, "BK": 64, "SPLIT_K": 1}, num_warps=8, num_stages=3),
            # SPLIT_K = 2
            triton.Config({"BM": 64, "BN": 128, "BK": 64, "SPLIT_K": 2}, num_warps=4, num_stages=3),
            triton.Config({"BM": 128, "BN": 64, "BK": 64, "SPLIT_K": 2}, num_warps=4, num_stages=3),
            triton.Config({"BM": 128, "BN": 64, "BK": 128, "SPLIT_K": 2}, num_warps=4, num_stages=3),
            # SPLIT_K = 4
            triton.Config({"BM": 64, "BN": 64, "BK": 64, "SPLIT_K": 4}, num_warps=4, num_stages=3),
            triton.Config({"BM": 64, "BN": 128, "BK": 64, "SPLIT_K": 4}, num_warps=4, num_stages=3),
            triton.Config({"BM": 128, "BN": 64, "BK": 64, "SPLIT_K": 4}, num_warps=4, num_stages=3),
            triton.Config({"BM": 128, "BN": 128, "BK": 64, "SPLIT_K": 4}, num_warps=4, num_stages=3),
            triton.Config({"BM": 128, "BN": 128, "BK": 64, "SPLIT_K": 4}, num_warps=8, num_stages=3),
            triton.Config({"BM": 128, "BN": 64, "BK": 128, "SPLIT_K": 4}, num_warps=4, num_stages=3),
            # SPLIT_K = 8
            triton.Config({"BM": 64, "BN": 64, "BK": 64, "SPLIT_K": 8}, num_warps=4, num_stages=3),
            triton.Config({"BM": 64, "BN": 128, "BK": 64, "SPLIT_K": 8}, num_warps=4, num_stages=3),
            triton.Config({"BM": 128, "BN": 64, "BK": 64, "SPLIT_K": 8}, num_warps=4, num_stages=3),
            triton.Config({"BM": 128, "BN": 64, "BK": 64, "SPLIT_K": 8}, num_warps=8, num_stages=3),
            triton.Config({"BM": 128, "BN": 128, "BK": 64, "SPLIT_K": 8}, num_warps=4, num_stages=3),
            triton.Config({"BM": 128, "BN": 64, "BK": 128, "SPLIT_K": 8}, num_warps=4, num_stages=3),
            # SM 7.5 Turing num_stages=2 configs
            triton.Config({"BM": 64, "BN": 64, "BK": 64, "SPLIT_K": 4}, num_warps=4, num_stages=2),
            triton.Config({"BM": 64, "BN": 128, "BK": 64, "SPLIT_K": 4}, num_warps=4, num_stages=2),
        ],
        key=["M_BUCKET", "N", "K"],
        prune_configs_by={"early_config_prune": _prune_nvfp4_configs},
    )
    @triton.jit
    def _nvfp4_fp8_splitk_l2_adj_kernel(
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
        HAS_BIAS: tl.constexpr,
        HAS_RES: tl.constexpr,
        HAS_GATE: tl.constexpr,
        OUT_BHTD: tl.constexpr,
        EVEN_K: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        SPLIT_K: tl.constexpr,
    ):
        # Zero-W^T adjoint NVFP4 -> FP16 Tensor Core GEMM via PTX prmt.b32 + mul.f16x2 (330 TFLOPS f16acc when SPLIT_K>=4!)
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

        F16_INNER: tl.constexpr = SPLIT_K >= 4
        if F16_INNER:
            acc = tl.zeros((BM, BN), dtype=tl.float16)
            s_a = tl.full((), 0.0078125, dtype=tl.float16)  # 1/128 -> |a| <= 1
            s_w = tl.full((), 0.015625, dtype=tl.float16)   # 1/64  -> |w| <= 42
        else:
            acc = tl.zeros((BM, BN), dtype=tl.float32)

        if kb_start < kb_end:
            a_ptrs = A_ptr + rm_s[:, None].to(tl.int64) * sa_m + (kb_start * BK + rk)[None, :]
            bp_ptrs = Bp_ptr + (kb_start * BK + rk)[:, None].to(tl.int64) * swp_k + rj[None, :]
            ws_ptrs = WS_ptr + (kb_start * BK + rk)[:, None].to(tl.int64) * sws_k + rg[None, :]

            for _ in range(kb_start, kb_end):
                a_f16 = tl.load(a_ptrs).to(tl.float16)
                if F16_INNER:
                    a_f16 = a_f16 * s_a
                bp = tl.load(bp_ptrs, mask=j_mask[None, :], other=0)
                if WS_IS_U8:
                    ws_raw = tl.load(ws_ptrs, mask=g_mask[None, :], other=0)
                    ws = _decode_fp8_e4m3fn_to_f16(ws_raw)
                else:
                    ws = tl.load(ws_ptrs, mask=g_mask[None, :], other=0.0).to(tl.float16)
                if F16_INNER:
                    ws = ws * s_w
                ws_b = tl.reshape(tl.broadcast_to(ws[:, :, None], (BK, NG, 8)), (BK, BN_HALF))
                b_lo, b_hi = _decode_e2m1_pair_f16_ptx(bp, ws_b)
                b_f16 = tl.reshape(tl.join(b_lo, b_hi), (BK, BN))
                if F16_INNER:
                    acc = tl.dot(a_f16, b_f16, acc=acc, out_dtype=tl.float16)
                else:
                    acc = tl.dot(a_f16, b_f16, acc=acc, out_dtype=tl.float32)
                a_ptrs += BK
                bp_ptrs += BK * swp_k
                ws_ptrs += BK * sws_k

        inv_gs = (1.0 / tl.load(GS_ptr).to(tl.float32)) if HAS_GLOBAL_SCALE else 1.0
        acc_f32 = (acc.to(tl.float32) * (8192.0 * inv_gs)) if F16_INNER else (acc * inv_gs)

        if SPLIT_K == 1:
            sa = tl.load(SA_ptr + rm, mask=m_mask, other=0.0).to(tl.float32)[:, None]
            y = acc_f32 * sa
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
            tl.store(p_ptrs, acc_f32, mask=m_mask[:, None] & n_mask[None, :])

    # -------------------------------------------------------------------------
    # 9. Fused Backward adaln_ln_bwd_add + mul_gate_quant
    # -------------------------------------------------------------------------
    @triton.jit
    def _fused_adaln_ln_bwd_add_mul_gate_quant_kernel(
        dy_ptr,
        x_ptr,
        mean_ptr,
        rstd_ptr,
        w_ptr,
        scale_ptr,
        dx_res_ptr,
        next_gate_ptr,
        next_ws_ptr,
        dx_out_ptr,
        q_next_ptr,
        s_next_ptr,
        stride_dy,
        stride_x,
        stride_res,
        stride_dx,
        stride_q,
        stride_sc_b,
        stride_sc_t,
        stride_ng_b,
        stride_ng_t,
        T,
        C,
        HAS_WEIGHT: tl.constexpr,
        HAS_ADALN: tl.constexpr,
        HAS_DX_RES: tl.constexpr,
        HAS_NEXT_GATE: tl.constexpr,
        HAS_NEXT_W_SCALE: tl.constexpr,
        IS_FP8: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_SIZE)
        mask = cols < C

        x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + row * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
        mean = tl.load(mean_ptr + row).to(tl.float32)
        rstd = tl.load(rstd_ptr + row).to(tl.float32)

        x_hat = tl.where(mask, (x - mean) * rstd, 0.0)
        u = dy
        b_idx = row // T
        t_idx = row % T
        if HAS_ADALN:
            sc = tl.load(
                scale_ptr + b_idx * stride_sc_b + t_idx * stride_sc_t + cols,
                mask=mask,
                other=0.0,
            ).to(tl.float32)
            u = u * (1.0 + sc)
        if HAS_WEIGHT:
            w = tl.load(w_ptr + cols, mask=mask, other=1.0).to(tl.float32)
            u = u * w
        u = tl.where(mask, u, 0.0)

        sum_u = tl.sum(u, axis=0)
        sum_ux = tl.sum(u * x_hat, axis=0)
        dx = rstd * (u - (sum_u + x_hat * sum_ux) / C)
        if HAS_DX_RES:
            dx_res = tl.load(dx_res_ptr + row * stride_res + cols, mask=mask, other=0.0).to(tl.float32)
            dx = dx + dx_res

        tl.store(dx_out_ptr + row * stride_dx + cols, dx.to(dx_out_ptr.type.element_ty), mask=mask)

        y = dx
        if HAS_NEXT_GATE:
            ng = tl.load(
                next_gate_ptr + b_idx * stride_ng_b + t_idx * stride_ng_t + cols,
                mask=mask,
                other=1.0,
            ).to(tl.float32)
            y = y * ng
        if HAS_NEXT_W_SCALE:
            ws = tl.load(next_ws_ptr + cols, mask=mask, other=1.0).to(tl.float32)
            y = y * ws

        amax = tl.max(tl.where(mask, tl.abs(y), 0.0), axis=0)
        if IS_FP8:
            row_scale = tl.maximum(amax / 448.0, 1e-12)
            q = tl.clamp(y / row_scale, -448.0, 448.0).to(tl.float8e4nv)
        else:
            row_scale = tl.maximum(amax / 127.0, 1e-8)
            q = tl.clamp(libdevice.rint(y / row_scale), -127.0, 127.0).to(tl.int8)
        tl.store(q_next_ptr + row * stride_q + cols, q, mask=mask)
        tl.store(s_next_ptr + row, row_scale)

    # -------------------------------------------------------------------------
    # 10. Fused Final LayerNorm + AdaLN (Forward & Backward)
    # -------------------------------------------------------------------------
    @triton.jit
    def _fused_ln_adaln_out_kernel(
        x_ptr,
        w_ptr,
        b_ptr,
        shift_ptr,
        scale_ptr,
        out_ptr,
        mean_ptr,
        rstd_ptr,
        stride_x,
        stride_out,
        stride_sh_b,
        stride_sh_t,
        stride_sc_b,
        stride_sc_t,
        T,
        C,
        eps,
        HAS_WEIGHT: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        HAS_SHIFT: tl.constexpr,
        HAS_SCALE: tl.constexpr,
        SAVE_STATS: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_SIZE)
        mask = cols < C

        x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        mean = tl.sum(x, axis=0) / C
        diff = tl.where(mask, x - mean, 0.0)
        var = tl.sum(diff * diff, axis=0) / C
        rstd = tl.math.rsqrt(var + eps)
        if SAVE_STATS:
            tl.store(mean_ptr + row, mean)
            tl.store(rstd_ptr + row, rstd)

        y = diff * rstd
        if HAS_WEIGHT:
            y = y * tl.load(w_ptr + cols, mask=mask, other=1.0).to(tl.float32)
        if HAS_BIAS:
            y = y + tl.load(b_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        b_idx = row // T
        t_idx = row % T
        if HAS_SCALE:
            sc = tl.load(
                scale_ptr + b_idx * stride_sc_b + t_idx * stride_sc_t + cols,
                mask=mask,
                other=0.0,
            ).to(tl.float32)
            y = y * (1.0 + sc)
        if HAS_SHIFT:
            sh = tl.load(
                shift_ptr + b_idx * stride_sh_b + t_idx * stride_sh_t + cols,
                mask=mask,
                other=0.0,
            ).to(tl.float32)
            y = y + sh
        tl.store(out_ptr + row * stride_out + cols, y.to(out_ptr.type.element_ty), mask=mask)

    @triton.jit
    def _fused_ln_adaln_out_bwd_kernel(
        dy_ptr,
        x_ptr,
        mean_ptr,
        rstd_ptr,
        w_ptr,
        scale_ptr,
        dx_ptr,
        stride_dy,
        stride_x,
        stride_dx,
        stride_sc_b,
        stride_sc_t,
        T,
        C,
        HAS_WEIGHT: tl.constexpr,
        HAS_SCALE: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_SIZE)
        mask = cols < C

        x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + row * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
        mean = tl.load(mean_ptr + row).to(tl.float32)
        rstd = tl.load(rstd_ptr + row).to(tl.float32)

        x_hat = tl.where(mask, (x - mean) * rstd, 0.0)
        u = dy
        if HAS_SCALE:
            b_idx = row // T
            t_idx = row % T
            sc = tl.load(
                scale_ptr + b_idx * stride_sc_b + t_idx * stride_sc_t + cols,
                mask=mask,
                other=0.0,
            ).to(tl.float32)
            u = u * (1.0 + sc)
        if HAS_WEIGHT:
            u = u * tl.load(w_ptr + cols, mask=mask, other=1.0).to(tl.float32)
        u = tl.where(mask, u, 0.0)

        sum_u = tl.sum(u, axis=0)
        sum_ux = tl.sum(u * x_hat, axis=0)
        dx = rstd * (u - (sum_u + x_hat * sum_ux) / C)
        tl.store(dx_ptr + row * stride_dx + cols, dx.to(dx_ptr.type.element_ty), mask=mask)

    # -------------------------------------------------------------------------
    # 11. Fused CUDA-Graph-Safe Adam Step + BF16/FP16 Cast
    # -------------------------------------------------------------------------
    @triton.jit
    def _inc_step_i32_kernel(step_ptr):
        s = tl.load(step_ptr)
        tl.store(step_ptr, s + 1)

    @triton.jit
    def _fused_adam_step_bf16_cast_kernel(
        z_f32_ptr,
        m_f32_ptr,
        v_f32_ptr,
        grad_ptr,
        z_out_ptr,
        step_ptr,
        N,
        lr,
        beta1,
        beta2,
        eps,
        HAS_Z_OUT: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < N

        step_f = tl.load(step_ptr).to(tl.float32)
        bc1 = 1.0 - libdevice.pow(beta1, step_f)
        bc2 = 1.0 - libdevice.pow(beta2, step_f)
        step_size = lr / bc1
        inv_sqrt_bc2 = 1.0 / tl.sqrt(bc2)

        z = tl.load(z_f32_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        m = tl.load(m_f32_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        v = tl.load(v_f32_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(grad_ptr + offs, mask=mask, other=0.0).to(tl.float32)

        m_new = beta1 * m + (1.0 - beta1) * g
        v_new = beta2 * v + (1.0 - beta2) * g * g
        denom = tl.sqrt(v_new) * inv_sqrt_bc2 + eps
        z_new = z - step_size * (m_new / denom)

        tl.store(m_f32_ptr + offs, m_new, mask=mask)
        tl.store(v_f32_ptr + offs, v_new, mask=mask)
        tl.store(z_f32_ptr + offs, z_new, mask=mask)
        if HAS_Z_OUT:
            tl.store(z_out_ptr + offs, z_new.to(z_out_ptr.type.element_ty), mask=mask)


# =============================================================================
# Public Dispatched Ops (with Exact PyTorch Reference Fallbacks)
# =============================================================================


def fused_c_attn_qk_rmsnorm(
    a_q: torch.Tensor,
    b_q: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    B: int,
    T: int,
    H: int,
    eps: float = 1e-6,
    *,
    quant: str = "int8",
    out_dtype: torch.dtype = torch.bfloat16,
    save_rstd: bool = True,
    use_f16_accum: bool = True,
    force_reference: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Fused ``c_attn`` quantized GEMM + exact FP32 QK-RMSNorm writing contiguous ``[B, H, T, D]`` Q, K, V."""
    is_fp8 = quant == "fp8"
    M = B * T
    K = a_q.shape[-1]
    N = b_q.shape[0]
    C = N // 3
    D = C // H
    assert N == 3 * H * D, f"Expected b_q.shape[0] == 3*H*D, got {N} for H={H}, D={D}"

    a_2d = a_q.reshape(M, K)
    sa_1d = a_scale.reshape(M)
    sb_1d = _expand_scale_1d(b_scale, N)

    if not _should_use_triton(a_2d, force_reference) or (D & (D - 1)) != 0 or D < 32 or D > 256 or K < 32:
        y = torch.matmul(a_2d.float(), b_q.t().float()) * (sa_1d.float().view(M, 1) * sb_1d.float().view(1, N))
        y = y.view(B, T, 3, H, D)
        qf = y[:, :, 0].transpose(1, 2).contiguous()
        kf = y[:, :, 1].transpose(1, 2).contiguous()
        vf = y[:, :, 2].transpose(1, 2).contiguous()
        q_rstd = torch.rsqrt((qf * qf).mean(dim=-1) + eps)
        k_rstd = torch.rsqrt((kf * kf).mean(dim=-1) + eps)
        q_out = (qf * q_rstd.unsqueeze(-1) * q_norm_w.float()).to(out_dtype)
        k_out = (kf * k_rstd.unsqueeze(-1) * k_norm_w.float()).to(out_dtype)
        v_out = vf.to(out_dtype)
        if save_rstd:
            return q_out, k_out, v_out, q_rstd, k_rstd
        return q_out, k_out, v_out, None, None

    a_c = a_2d if a_2d.is_contiguous() else a_2d.contiguous()
    b_c = b_q if b_q.is_contiguous() else b_q.contiguous()
    sa_c = sa_1d.contiguous()
    sb_c = sb_1d.contiguous()
    qw_c = q_norm_w.contiguous()
    kw_c = k_norm_w.contiguous()

    q_out = torch.empty((B, H, T, D), device=a_c.device, dtype=out_dtype)
    k_out = torch.empty((B, H, T, D), device=a_c.device, dtype=out_dtype)
    v_out = torch.empty((B, H, T, D), device=a_c.device, dtype=out_dtype)
    if save_rstd:
        q_rstd = torch.empty((B, H, T), device=a_c.device, dtype=torch.float32)
        k_rstd = torch.empty((B, H, T), device=a_c.device, dtype=torch.float32)
    else:
        q_rstd = sa_c
        k_rstd = sa_c

    m_bkt = _m_bucket(M)
    grid = lambda meta: (triton.cdiv(M, meta["BM"]) * (3 * H),)
    _fused_c_attn_qk_rmsnorm_kernel[grid](
        a_c,
        b_c,
        sa_c,
        sb_c,
        qw_c,
        kw_c,
        q_out,
        k_out,
        v_out,
        q_rstd,
        k_rstd,
        M,
        K,
        m_bkt,
        T,
        H,
        float(eps),
        a_c.stride(0),
        b_c.stride(0),
        q_out.stride(0),
        q_out.stride(1),
        q_out.stride(2),
        D=D,
        IS_FP8=is_fp8,
        USE_F16_ACC=(is_fp8 and use_f16_accum),
        SAVE_RSTD=save_rstd,
        EVEN_K=(K % 128 == 0) if not (is_fp8 and use_f16_accum) else (K % 64 == 0),
    )
    if save_rstd:
        return q_out, k_out, v_out, q_rstd, k_rstd
    return q_out, k_out, v_out, None, None


def fused_c_attn_sage_prep(
    a_q: torch.Tensor,
    b_q: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    B: int,
    T: int,
    H: int,
    eps: float = 1e-6,
    *,
    quant: str = "int8",
    v_fp8: bool = False,
    use_f16_accum: bool = True,
    force_reference: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Fused ``c_attn`` GEMM + SageAttention QKV prep (per-64-token INT8 Q/K + FP16 or FP8 V)."""
    is_fp8 = quant == "fp8"
    M = B * T
    K = a_q.shape[-1]
    N = b_q.shape[0]
    C = N // 3
    D = C // H
    BLK = 64
    n_blks = (T + BLK - 1) // BLK
    sm_scale_log2 = (D ** -0.5) * _LOG2E

    a_2d = a_q.reshape(M, K)
    sa_1d = a_scale.reshape(M)
    sb_1d = _expand_scale_1d(b_scale, N)

    if not _should_use_triton(a_2d, force_reference) or (D & (D - 1)) != 0 or D < 32 or D > 256 or K < 32:
        y = torch.matmul(a_2d.float(), b_q.t().float()) * (sa_1d.float().view(M, 1) * sb_1d.float().view(1, N))
        y = y.view(B, T, 3, H, D)
        qf = y[:, :, 0].transpose(1, 2).contiguous()
        kf = y[:, :, 1].transpose(1, 2).contiguous()
        vf = y[:, :, 2].transpose(1, 2).contiguous()
        q_rstd = torch.rsqrt((qf * qf).mean(dim=-1, keepdim=True) + eps)
        k_rstd = torch.rsqrt((kf * kf).mean(dim=-1, keepdim=True) + eps)
        q_norm = qf * q_rstd * q_norm_w.float() * sm_scale_log2
        k_norm = kf * k_rstd * k_norm_w.float()

        pad_t = n_blks * BLK - T
        q_pad = F.pad(q_norm, (0, 0, 0, pad_t)) if pad_t > 0 else q_norm
        k_pad = F.pad(k_norm, (0, 0, 0, pad_t)) if pad_t > 0 else k_norm
        q_s = (q_pad.view(B, H, n_blks, BLK, D).abs().amax(dim=(-2, -1)) / INT8_QMAX).clamp(min=INT8_MIN_SCALE)
        k_s = (k_pad.view(B, H, n_blks, BLK, D).abs().amax(dim=(-2, -1)) / INT8_QMAX).clamp(min=INT8_MIN_SCALE)
        q_i8 = torch.round(q_pad.view(B, H, n_blks, BLK, D) / q_s[..., None, None]).clamp(-127, 127).to(torch.int8)
        k_i8 = torch.round(k_pad.view(B, H, n_blks, BLK, D) / k_s[..., None, None]).clamp(-127, 127).to(torch.int8)
        q_i8 = q_i8.view(B, H, n_blks * BLK, D)[:, :, :T, :].contiguous()
        k_i8 = k_i8.view(B, H, n_blks * BLK, D)[:, :, :T, :].contiguous()
        if v_fp8:
            v_pad = F.pad(vf, (0, 0, 0, pad_t)) if pad_t > 0 else vf
            v_s = (v_pad.view(B, H, n_blks, BLK, D).abs().amax(dim=(-2, -1)) / 16.0).clamp(min=1e-8)
            v_out = (v_pad.view(B, H, n_blks, BLK, D) / v_s[..., None, None]).clamp(-16.0, 16.0).to(torch.float8_e4m3fn)
            v_out = v_out.view(B, H, n_blks * BLK, D)[:, :, :T, :].contiguous()
            return q_i8, q_s.contiguous(), k_i8, k_s.contiguous(), v_out, v_s.contiguous()
        return q_i8, q_s.contiguous(), k_i8, k_s.contiguous(), vf.to(torch.float16).contiguous(), None

    a_c = a_2d if a_2d.is_contiguous() else a_2d.contiguous()
    b_c = b_q if b_q.is_contiguous() else b_q.contiguous()
    sa_c = sa_1d.contiguous()
    sb_c = sb_1d.contiguous()
    qw_c = q_norm_w.contiguous()
    kw_c = k_norm_w.contiguous()

    q_i8 = torch.empty((B, H, T, D), device=a_c.device, dtype=torch.int8)
    k_i8 = torch.empty((B, H, T, D), device=a_c.device, dtype=torch.int8)
    q_s = torch.empty((B, H, n_blks), device=a_c.device, dtype=torch.float32)
    k_s = torch.empty((B, H, n_blks), device=a_c.device, dtype=torch.float32)
    if v_fp8:
        v_out = torch.empty((B, H, T, D), device=a_c.device, dtype=torch.float8_e4m3fn)
        v_s = torch.empty((B, H, n_blks), device=a_c.device, dtype=torch.float32)
    else:
        v_out = torch.empty((B, H, T, D), device=a_c.device, dtype=torch.float16)
        v_s = None

    m_bkt = _m_bucket(M)
    bm = 128 if (T % 128 == 0) else 64
    n_tiles_t = (T + bm - 1) // bm
    grid = (B * n_tiles_t * 3 * H,)
    _fused_c_attn_sage_prep_kernel[grid](
        a_c,
        b_c,
        sa_c,
        sb_c,
        qw_c,
        kw_c,
        q_i8,
        q_s,
        k_i8,
        k_s,
        v_out,
        v_s if v_s is not None else q_s,
        B,
        T,
        H,
        K,
        m_bkt,
        float(eps),
        float(sm_scale_log2),
        a_c.stride(0),
        b_c.stride(0),
        q_i8.stride(0),
        q_i8.stride(1),
        q_i8.stride(2),
        D=D,
        BM=bm,
        IS_FP8=is_fp8,
        V_FP8=v_fp8,
        USE_F16_ACC=(is_fp8 and use_f16_accum),
        EVEN_K=(K % 128 == 0) if not (is_fp8 and use_f16_accum) else (K % 64 == 0),
    )
    return q_i8, q_s, k_i8, k_s, v_out, v_s


def fused_sage_attention_v4(
    q_i8: torch.Tensor,
    q_s: torch.Tensor,
    k_i8: torch.Tensor,
    k_s: torch.Tensor,
    v: torch.Tensor,
    v_s: Optional[torch.Tensor] = None,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
    save_lse: bool = False,
    force_reference: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """SageAttention v4 supporting FP16 V (SM 7.5/8.6/8.9) and FP8 PV (SM 8.9+), arbitrary T, and optional LSE."""
    B, H, T, D = q_i8.shape
    BN = 64
    n_blks = (T + BN - 1) // BN
    v_fp8 = v_s is not None

    if not _should_use_triton(q_i8, force_reference) or D not in (64, 128):
        idx_blk = torch.arange(T, device=q_i8.device) // BN
        qf = q_i8.float() * q_s[:, :, idx_blk].unsqueeze(-1)
        kf = k_i8.float() * k_s[:, :, idx_blk].unsqueeze(-1)
        if v_fp8:
            assert v_s is not None
            vf = v.float() * v_s[:, :, idx_blk].unsqueeze(-1)
        else:
            vf = v.float()
        # q_s already includes (D**-0.5) * log2(e), so multiply by ln(2) to convert log2 -> ln
        logits = torch.matmul(qf, kf.transpose(-2, -1)) * _LN2
        lse = torch.logsumexp(logits, dim=-1)
        p = torch.softmax(logits, dim=-1)
        out = torch.matmul(p, vf).transpose(1, 2).contiguous().view(B, T, H * D).to(out_dtype)
        return (out, lse) if save_lse else out

    q_c = q_i8 if q_i8.is_contiguous() else q_i8.contiguous()
    k_c = k_i8 if k_i8.is_contiguous() else k_i8.contiguous()
    v_c = v if v.is_contiguous() else v.contiguous()
    qs_c = q_s.contiguous()
    ks_c = k_s.contiguous()
    vs_c = v_s.contiguous() if v_s is not None else ks_c

    out = torch.empty((B, T, H, D), device=q_c.device, dtype=out_dtype)
    lse = torch.empty((B, H, T), device=q_c.device, dtype=torch.float32) if save_lse else qs_c

    t_bkt = _m_bucket(T)
    even_t = (T % BN) == 0
    even_m = (T % 128) == 0
    grid = lambda meta: (triton.cdiv(T, meta["BM"]), B * H)
    _sage_attn_v4_fwd_kernel[grid](
        q_c,
        k_c,
        v_c,
        qs_c,
        ks_c,
        vs_c,
        out,
        lse,
        q_c.stride(0),
        q_c.stride(1),
        q_c.stride(2),
        v_c.stride(0),
        v_c.stride(1),
        v_c.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        T,
        t_bkt,
        H,
        D=D,
        BN=BN,
        V_FP8=v_fp8,
        EVEN_T=even_t,
        EVEN_M=even_m,
        SAVE_LSE=save_lse,
    )
    out_2d = out.view(B, T, H * D)
    return (out_2d, lse) if save_lse else out_2d


def fused_cfc_gelu_g128_fp8(
    a_fp8: torch.Tensor,
    b_fp8: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    *,
    save_fp8: bool = False,
    use_f16_accum: bool = True,
    force_reference: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Fused FP8 ``c_fc`` GEMM + exact FP32 GELU + per-128-col FP8 quant (and optional 1-byte FP8 ``fc_out``)."""
    M, K = a_fp8.shape
    N = b_fp8.shape[0]
    num_g = (N + 127) // 128
    sa_1d = a_scale.reshape(M)
    sb_1d = _expand_scale_1d(b_scale, N)

    if not _should_use_triton(a_fp8, force_reference) or K < 32 or N < 32:
        h = torch.matmul(a_fp8.float(), b_fp8.t().float()) * (sa_1d.float().view(M, 1) * sb_1d.float().view(1, N))
        fc_fp8 = h.clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn) if save_fp8 else None
        g = 0.5 * h * (1.0 + torch.erf(h * _INV_SQRT2))
        pad_n = num_g * 128 - N
        g_pad = F.pad(g, (0, pad_n)) if pad_n > 0 else g
        g_blk = g_pad.view(M, num_g, 128)
        s_g = (g_blk.abs().amax(dim=-1) / FP8_E4M3_MAX).clamp(min=FP8_MIN_SCALE)  # [M, num_g]
        q_g = (g_blk / s_g.unsqueeze(-1)).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
        q_g = q_g.view(M, num_g * 128)[:, :N].contiguous()
        return q_g, s_g.t().contiguous(), fc_fp8

    a_c = a_fp8 if a_fp8.is_contiguous() else a_fp8.contiguous()
    b_c = b_fp8 if b_fp8.is_contiguous() else b_fp8.contiguous()
    sa_c = sa_1d.contiguous()
    sb_c = sb_1d.contiguous()

    q_g = torch.empty((M, N), device=a_c.device, dtype=torch.float8_e4m3fn)
    s_g = torch.empty((num_g, M), device=a_c.device, dtype=torch.float32)
    fc_fp8 = torch.empty((M, N), device=a_c.device, dtype=torch.float8_e4m3fn) if save_fp8 else q_g

    m_bkt = _m_bucket(M)
    grid = lambda meta: (triton.cdiv(M, meta["BM"]) * num_g,)
    _fused_cfc_gelu_g128_fp8_kernel[grid](
        a_c,
        b_c,
        sa_c,
        sb_c,
        q_g,
        s_g,
        fc_fp8,
        M,
        N,
        K,
        m_bkt,
        a_c.stride(0),
        b_c.stride(0),
        q_g.stride(0),
        q_g.stride(1),
        fc_fp8.stride(0),
        fc_fp8.stride(1),
        SAVE_FP8=save_fp8,
        USE_F16_ACC=use_f16_accum,
        EVEN_K=(K % 64 == 0) if use_f16_accum else (K % 128 == 0),
    )
    return q_g, s_g, (fc_fp8 if save_fp8 else None)


def fused_g128_fp8_matmul(
    a_fp8: torch.Tensor,
    b_fp8: torch.Tensor,
    a_scale_g128: torch.Tensor,
    b_scale: torch.Tensor,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
    bias: Optional[torch.Tensor] = None,
    res: Optional[torch.Tensor] = None,
    gate: Optional[torch.Tensor] = None,
    seq_len: Optional[int] = None,
    use_f16_accum: bool = True,
    force_reference: bool = False,
) -> torch.Tensor:
    """Group-128 FP8 GEMM consuming ``a_scale_g128 [K//128, M]`` inside the K loop with optional res/gate."""
    M, K = a_fp8.shape
    N = b_fp8.shape[0]
    sb_1d = _expand_scale_1d(b_scale, N)
    T = _resolve_seq_len(M, gate, seq_len)

    if not _should_use_triton(a_fp8, force_reference) or K < 32 or N < 32:
        num_g = (K + 127) // 128
        pad_k = num_g * 128 - K
        af = a_fp8.float()
        if pad_k > 0:
            af = F.pad(af, (0, pad_k))
        af = (af.view(M, num_g, 128) * a_scale_g128.t().float().unsqueeze(-1)).view(M, num_g * 128)[:, :K]
        y = torch.matmul(af, b_fp8.t().float()) * sb_1d.float().view(1, N)
        if bias is not None:
            y = y + bias.float().view(1, N)
        if gate is not None:
            B = M // T
            y = y * gate.float().expand(B, T, N).reshape(M, N)
        if res is not None:
            y = res.float().reshape(M, N) + y
        return y.to(out_dtype)

    a_c = a_fp8 if a_fp8.is_contiguous() else a_fp8.contiguous()
    b_c = b_fp8 if b_fp8.is_contiguous() else b_fp8.contiguous()
    sa_c = a_scale_g128 if a_scale_g128.is_contiguous() else a_scale_g128.contiguous()
    sb_c = sb_1d.contiguous()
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
        B = M // T
        gate_c, sg_b, sg_t = _broadcast_adaln_strides(gate, B, T, N)
    else:
        gate_c, sg_b, sg_t = out, 0, 0

    m_bkt = _m_bucket(M)
    grid = lambda meta: (triton.cdiv(M, meta["BM"]) * triton.cdiv(N, meta["BN"]),)
    _fused_g128_fp8_matmul_kernel[grid](
        a_c,
        b_c,
        sa_c,
        sb_c,
        bias_ptr,
        res_2d,
        gate_c,
        out,
        M,
        N,
        K,
        m_bkt,
        T,
        a_c.stride(0),
        b_c.stride(0),
        b_c.stride(1),
        sa_c.stride(0),
        sr_m,
        sr_n,
        sg_b,
        sg_t,
        out.stride(0),
        out.stride(1),
        ADJOINT=False,
        HAS_BIAS=bias is not None,
        HAS_RES=res is not None,
        HAS_GATE=gate is not None,
        USE_F16_ACC=use_f16_accum,
        EVEN_K=(K % 64 == 0) if use_f16_accum else (K % 128 == 0),
        EVEN_N=(N % 256 == 0),
    )
    return out


def fused_cproj_bwd_gelu_bwd_g128_fp8(
    a_fp8: torch.Tensor,
    b_fp8: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: Optional[torch.Tensor],
    fc_out_fp8: torch.Tensor,
    *,
    w_scale_next: Optional[torch.Tensor] = None,
    adjoint: bool = False,
    use_f16_accum: bool = True,
    force_reference: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused ``mlp.c_proj`` backward FP8 GEMM + exact ``GELU'(fc_out)`` + optional ``w_scale_next`` + g128 FP8 quant."""
    M, K = a_fp8.shape
    if adjoint:
        K_b, N = b_fp8.shape
        assert K == K_b, f"Adjoint shape mismatch: a={a_fp8.shape}, b={b_fp8.shape}"
    else:
        N, K_b = b_fp8.shape
        assert K == K_b, f"Shape mismatch: a={a_fp8.shape}, b={b_fp8.shape}"
        assert b_scale is not None, "b_scale required when adjoint=False"
    num_g = (N + 127) // 128
    sa_1d = a_scale.reshape(M)
    fc_2d = fc_out_fp8.reshape(M, N)

    if not _should_use_triton(a_fp8, force_reference) or K < 32 or N < 32:
        if adjoint:
            d_gelu = torch.matmul(a_fp8.float(), b_fp8.float()) * sa_1d.float().view(M, 1)
        else:
            sb_1d = _expand_scale_1d(b_scale, N)  # type: ignore[arg-type]
            d_gelu = torch.matmul(a_fp8.float(), b_fp8.t().float()) * (sa_1d.float().view(M, 1) * sb_1d.float().view(1, N))
        x = fc_2d.float()
        cdf = 0.5 * (1.0 + torch.erf(x * _INV_SQRT2))
        pdf = _INV_SQRT_2PI * torch.exp(-0.5 * x * x)
        dfc = d_gelu * (cdf + x * pdf)
        if w_scale_next is not None:
            dfc = dfc * _expand_scale_1d(w_scale_next, N).float().view(1, N)
        pad_n = num_g * 128 - N
        dfc_pad = F.pad(dfc, (0, pad_n)) if pad_n > 0 else dfc
        dfc_blk = dfc_pad.view(M, num_g, 128)
        s_dfc = (dfc_blk.abs().amax(dim=-1) / FP8_E4M3_MAX).clamp(min=FP8_MIN_SCALE)
        q_dfc = (dfc_blk / s_dfc.unsqueeze(-1)).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
        q_dfc = q_dfc.view(M, num_g * 128)[:, :N].contiguous()
        return q_dfc, s_dfc.t().contiguous()

    a_c = a_fp8 if a_fp8.is_contiguous() else a_fp8.contiguous()
    b_c = b_fp8 if b_fp8.is_contiguous() else b_fp8.contiguous()
    fc_c = fc_2d if fc_2d.is_contiguous() else fc_2d.contiguous()
    sa_c = sa_1d.contiguous()
    sb_c = _expand_scale_1d(b_scale, N) if (not adjoint and b_scale is not None) else sa_c
    ws_c = _expand_scale_1d(w_scale_next, N) if w_scale_next is not None else sa_c

    q_dfc = torch.empty((M, N), device=a_c.device, dtype=torch.float8_e4m3fn)
    s_dfc = torch.empty((num_g, M), device=a_c.device, dtype=torch.float32)

    sb_n = b_c.stride(1) if adjoint else b_c.stride(0)
    sb_k = b_c.stride(0) if adjoint else b_c.stride(1)
    m_bkt = _m_bucket(M)
    grid = lambda meta: (triton.cdiv(M, meta["BM"]) * num_g,)
    _fused_cproj_bwd_gelu_bwd_g128_fp8_kernel[grid](
        a_c,
        b_c,
        sa_c,
        sb_c,
        fc_c,
        ws_c,
        q_dfc,
        s_dfc,
        M,
        N,
        K,
        m_bkt,
        a_c.stride(0),
        sb_n,
        sb_k,
        fc_c.stride(0),
        fc_c.stride(1),
        q_dfc.stride(0),
        q_dfc.stride(1),
        ADJOINT=adjoint,
        HAS_W_SCALE_NEXT=w_scale_next is not None,
        USE_F16_ACC=use_f16_accum,
        EVEN_K=(K % 64 == 0) if use_f16_accum else (K % 128 == 0),
        EVEN_N=(N % 128 == 0),
    )
    return q_dfc, s_dfc


def fused_g128_fp8_adjoint_matmul(
    a_fp8: torch.Tensor,
    w_fwd_fp8: torch.Tensor,
    a_scale_g128: torch.Tensor,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
    use_f16_accum: bool = True,
    force_reference: bool = False,
) -> torch.Tensor:
    """Zero-``W^T`` group-128 FP8 adjoint backward GEMM: ``a_fp8 @ w_fwd_fp8`` using ``a_scale_g128 [K//128, M]``."""
    M, K = a_fp8.shape
    K_w, N = w_fwd_fp8.shape
    assert K == K_w, f"Adjoint shape mismatch: a={a_fp8.shape}, w_fwd={w_fwd_fp8.shape}"

    if not _should_use_triton(a_fp8, force_reference) or K < 32 or N < 32:
        num_g = (K + 127) // 128
        pad_k = num_g * 128 - K
        af = a_fp8.float()
        if pad_k > 0:
            af = F.pad(af, (0, pad_k))
        af = (af.view(M, num_g, 128) * a_scale_g128.t().float().unsqueeze(-1)).view(M, num_g * 128)[:, :K]
        return torch.matmul(af, w_fwd_fp8.float()).to(out_dtype)

    a_c = a_fp8 if a_fp8.is_contiguous() else a_fp8.contiguous()
    w_c = w_fwd_fp8 if w_fwd_fp8.is_contiguous() else w_fwd_fp8.contiguous()
    sa_c = a_scale_g128 if a_scale_g128.is_contiguous() else a_scale_g128.contiguous()
    out = torch.empty((M, N), device=a_c.device, dtype=out_dtype)

    m_bkt = _m_bucket(M)
    grid = lambda meta: (triton.cdiv(M, meta["BM"]) * triton.cdiv(N, meta["BN"]),)
    _fused_g128_fp8_matmul_kernel[grid](
        a_c,
        w_c,
        sa_c,
        sa_c,
        out,
        out,
        out,
        out,
        M,
        N,
        K,
        m_bkt,
        max(M, 1),
        a_c.stride(0),
        w_c.stride(1),
        w_c.stride(0),
        sa_c.stride(0),
        0,
        0,
        0,
        0,
        out.stride(0),
        out.stride(1),
        ADJOINT=True,
        HAS_BIAS=False,
        HAS_RES=False,
        HAS_GATE=False,
        USE_F16_ACC=use_f16_accum,
        EVEN_K=(K % 64 == 0) if use_f16_accum else (K % 128 == 0),
        EVEN_N=(N % 256 == 0),
    )
    return out


def fused_int8_matmul_fp8_out(
    a_i8: torch.Tensor,
    b_i8: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    *,
    apply_gelu: bool = False,
    bias: Optional[torch.Tensor] = None,
    force_reference: bool = False,
) -> torch.Tensor:
    """INT8 GEMM writing 1-byte ``float8_e4m3fn`` directly (raw ``fc_out`` or ``GELU(h)``), zero BF16 roundtrip."""
    M, K = a_i8.shape
    N = b_i8.shape[0]
    sa_1d = a_scale.reshape(M)
    sb_1d = _expand_scale_1d(b_scale, N)

    if not _should_use_triton(a_i8, force_reference) or K < 32 or N < 32:
        y = torch.matmul(a_i8.float(), b_i8.t().float()) * (sa_1d.float().view(M, 1) * sb_1d.float().view(1, N))
        if bias is not None:
            y = y + bias.float().view(1, N)
        if apply_gelu:
            y = 0.5 * y * (1.0 + torch.erf(y * _INV_SQRT2))
        return y.clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)

    a_c = a_i8 if a_i8.is_contiguous() else a_i8.contiguous()
    b_c = b_i8 if b_i8.is_contiguous() else b_i8.contiguous()
    sa_c = sa_1d.contiguous()
    sb_c = sb_1d.contiguous()
    out = torch.empty((M, N), device=a_c.device, dtype=torch.float8_e4m3fn)
    bias_ptr = bias.contiguous() if bias is not None else sa_c

    m_bkt = _m_bucket(M)
    grid = lambda meta: (triton.cdiv(M, meta["BM"]) * triton.cdiv(N, meta["BN"]),)
    _fused_int8_matmul_fp8_out_kernel[grid](
        a_c,
        b_c,
        sa_c,
        sb_c,
        bias_ptr,
        out,
        M,
        N,
        K,
        m_bkt,
        a_c.stride(0),
        b_c.stride(0),
        out.stride(0),
        out.stride(1),
        APPLY_GELU=apply_gelu,
        HAS_BIAS=bias is not None,
        EVEN_K=(K % 128 == 0),
    )
    return out


def fused_gelu_quant_from_fp8(
    fc_out_fp8: torch.Tensor,
    *,
    quant: str = "int8",
    force_reference: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Read 1-byte ``fc_out_fp8`` (2x less HBM read than BF16), apply exact FP32 GELU, and rowwise quantize."""
    is_fp8 = quant == "fp8"
    q_dtype = torch.float8_e4m3fn if is_fp8 else torch.int8
    orig_shape = fc_out_fp8.shape
    C = orig_shape[-1]

    if not _should_use_triton(fc_out_fp8, force_reference) or C > 16384:
        x = fc_out_fp8.float()
        y = 0.5 * x * (1.0 + torch.erf(x * _INV_SQRT2))
        amax = y.abs().amax(dim=-1)
        if is_fp8:
            s = torch.clamp(amax / FP8_E4M3_MAX, min=FP8_MIN_SCALE)
            q = (y / s.unsqueeze(-1)).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(q_dtype)
        else:
            s = torch.clamp(amax / INT8_QMAX, min=INT8_MIN_SCALE)
            q = torch.round(y / s.unsqueeze(-1)).clamp(-INT8_QMAX, INT8_QMAX).to(q_dtype)
        return q, s

    x_2d = fc_out_fp8.reshape(-1, C)
    if x_2d.stride(-1) != 1:
        x_2d = x_2d.contiguous()
    M = x_2d.shape[0]
    q_out = torch.empty((M, C), device=x_2d.device, dtype=q_dtype)
    s_out = torch.empty((M,), device=x_2d.device, dtype=torch.float32)

    block_c = triton.next_power_of_2(C)
    num_warps = 4 if block_c <= 1024 else 8
    _fused_gelu_quant_from_fp8_kernel[(M,)](
        x_2d,
        q_out,
        s_out,
        x_2d.stride(0),
        q_out.stride(0),
        C,
        APPLY_GELU=True,
        IS_FP8=is_fp8,
        BLOCK_C=block_c,
        num_warps=num_warps,
    )
    return q_out.view(orig_shape), s_out.view(orig_shape[:-1])


def fused_fp8_to_int8_row_quant(
    x_fp8: torch.Tensor,
    *,
    force_reference: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Read 1-byte ``x_fp8`` (zero ``erf``, 2x less HBM read than BF16) and rowwise quantize to INT8."""
    orig_shape = x_fp8.shape
    C = orig_shape[-1]

    if not _should_use_triton(x_fp8, force_reference) or C > 16384:
        y = x_fp8.float()
        amax = y.abs().amax(dim=-1)
        s = torch.clamp(amax / INT8_QMAX, min=INT8_MIN_SCALE)
        q = torch.round(y / s.unsqueeze(-1)).clamp(-INT8_QMAX, INT8_QMAX).to(torch.int8)
        return q, s

    x_2d = x_fp8.reshape(-1, C)
    if x_2d.stride(-1) != 1:
        x_2d = x_2d.contiguous()
    M = x_2d.shape[0]
    q_out = torch.empty((M, C), device=x_2d.device, dtype=torch.int8)
    s_out = torch.empty((M,), device=x_2d.device, dtype=torch.float32)

    block_c = triton.next_power_of_2(C)
    num_warps = 4 if block_c <= 1024 else 8
    _fused_gelu_quant_from_fp8_kernel[(M,)](
        x_2d,
        q_out,
        s_out,
        x_2d.stride(0),
        q_out.stride(0),
        C,
        APPLY_GELU=False,
        IS_FP8=False,
        BLOCK_C=block_c,
        num_warps=num_warps,
    )
    return q_out.view(orig_shape), s_out.view(orig_shape[:-1])


def fused_gelu_quant_save_int8_fixed(
    fc_out: torch.Tensor,
    *,
    quant: str = "int8",
    force_reference: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-pass GELU + rowwise quant AND universal fixed-scale ``1/16`` INT8 save of ``fc_out`` (SM 7.5/8.6/8.9)."""
    is_fp8 = quant == "fp8"
    q_dtype = torch.float8_e4m3fn if is_fp8 else torch.int8
    orig_shape = fc_out.shape
    C = orig_shape[-1]

    if not _should_use_triton(fc_out, force_reference) or C > 16384:
        x = fc_out.float()
        x_i8 = torch.round(x.clamp(-7.9375, 7.9375) * 16.0).clamp(-127.0, 127.0).to(torch.int8)
        y = 0.5 * x * (1.0 + torch.erf(x * _INV_SQRT2))
        amax = y.abs().amax(dim=-1)
        if is_fp8:
            s = torch.clamp(amax / FP8_E4M3_MAX, min=FP8_MIN_SCALE)
            q = (y / s.unsqueeze(-1)).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(q_dtype)
        else:
            s = torch.clamp(amax / INT8_QMAX, min=INT8_MIN_SCALE)
            q = torch.round(y / s.unsqueeze(-1)).clamp(-INT8_QMAX, INT8_QMAX).to(q_dtype)
        return q, s, x_i8

    x_2d = fc_out.reshape(-1, C)
    if x_2d.stride(-1) != 1:
        x_2d = x_2d.contiguous()
    M = x_2d.shape[0]
    q_out = torch.empty((M, C), device=x_2d.device, dtype=q_dtype)
    s_out = torch.empty((M,), device=x_2d.device, dtype=torch.float32)
    x_i8_out = torch.empty((M, C), device=x_2d.device, dtype=torch.int8)

    block_c = triton.next_power_of_2(C)
    num_warps = 4 if block_c <= 1024 else 8
    _fused_gelu_quant_save_int8_fixed_kernel[(M,)](
        x_2d,
        q_out,
        s_out,
        x_i8_out,
        x_2d.stride(0),
        q_out.stride(0),
        x_i8_out.stride(0),
        C,
        IS_FP8=is_fp8,
        BLOCK_C=block_c,
        num_warps=num_warps,
    )
    return q_out.view(orig_shape), s_out.view(orig_shape[:-1]), x_i8_out.view(orig_shape)


def fused_gelu_bwd_quant_from_int8_fixed(
    dy: torch.Tensor,
    fc_out_i8: torch.Tensor,
    *,
    quant: str = "int8",
    w_scale: Optional[torch.Tensor] = None,
    force_reference: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass ``dy * GELU'(fc_out_i8 * 0.0625)`` + optional ``w_scale`` + rowwise INT8/FP8 quant."""
    is_fp8 = quant == "fp8"
    q_dtype = torch.float8_e4m3fn if is_fp8 else torch.int8
    orig_shape = fc_out_i8.shape
    C = orig_shape[-1]

    if not _should_use_triton(fc_out_i8, force_reference) or C > 16384:
        x = fc_out_i8.float() * 0.0625
        cdf = 0.5 * (1.0 + torch.erf(x * _INV_SQRT2))
        pdf = _INV_SQRT_2PI * torch.exp(-0.5 * x * x)
        dx = dy.float() * (cdf + x * pdf)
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

    dy_2d = dy.reshape(-1, C)
    xi8_2d = fc_out_i8.reshape(-1, C)
    if dy_2d.stride(-1) != 1:
        dy_2d = dy_2d.contiguous()
    if xi8_2d.stride(-1) != 1:
        xi8_2d = xi8_2d.contiguous()
    M = xi8_2d.shape[0]
    q_out = torch.empty((M, C), device=xi8_2d.device, dtype=q_dtype)
    s_out = torch.empty((M,), device=xi8_2d.device, dtype=torch.float32)
    ws_c = w_scale.contiguous() if w_scale is not None else dy_2d

    block_c = triton.next_power_of_2(C)
    num_warps = 4 if block_c <= 1024 else 8
    _fused_gelu_bwd_quant_from_int8_fixed_kernel[(M,)](
        dy_2d,
        xi8_2d,
        ws_c,
        q_out,
        s_out,
        dy_2d.stride(0),
        xi8_2d.stride(0),
        q_out.stride(0),
        C,
        IS_FP8=is_fp8,
        HAS_W_SCALE=w_scale is not None,
        BLOCK_C=block_c,
        num_warps=num_warps,
    )
    return q_out.view(orig_shape), s_out.view(orig_shape[:-1])


# -----------------------------------------------------------------------------
# 7. On-the-Fly Single-Buffer W4 -> INT8 & NVFP4 -> INT8 Unpack Wrappers
# -----------------------------------------------------------------------------


def _w4_scale_strides(weight_scale: torch.Tensor, N: int, num_g: int) -> tuple[torch.Tensor, int, int]:
    ws = weight_scale if weight_scale.is_contiguous() else weight_scale.contiguous()
    if ws.shape == (N, num_g):
        return ws, ws.stride(0), ws.stride(1)
    if ws.shape == (num_g, N):
        return ws, ws.stride(1), ws.stride(0)
    raise ValueError(f"Expected weight_scale shape ({N}, {num_g}) or ({num_g}, {N}), got {tuple(ws.shape)}")


def compute_w4_signed_col_scale(
    qweight: torch.Tensor,
    weight_scale: torch.Tensor,
    group_size: int = 128,
    *,
    force_reference: bool = False,
) -> torch.Tensor:
    """Compute exact per-column INT8 scale ``[K]`` FP32 for signed W4 weights (once, zero ``[N, K]`` FP32 alloc)."""
    if group_size not in (64, 128):
        raise ValueError(f"group_size must be 64 or 128, got {group_size}")
    N, half_k = qweight.shape
    K = half_k * 2
    if K % 128 != 0:
        raise ValueError(f"compute_w4_signed_col_scale requires K % 128 == 0, got K={K}")
    num_g = K // group_size

    if not _should_use_triton(qweight, force_reference):
        bp = qweight.view(torch.int8).view(N, K // 128, 64)
        lo = ((bp << 4) >> 4).to(torch.int8)
        hi = (bp >> 4).to(torch.int8)
        q = torch.cat([lo, hi], dim=-1).float().view(N, num_g, group_size)
        ws_ng = weight_scale if weight_scale.shape == (N, num_g) else weight_scale.t()
        w_fp = (q * ws_ng.float().unsqueeze(-1)).reshape(N, K)
        return (w_fp.abs().amax(dim=0) / INT8_QMAX).clamp(min=INT8_MIN_SCALE).contiguous()

    qw_c = qweight.view(torch.int8)
    if not qw_c.is_contiguous():
        qw_c = qw_c.contiguous()
    ws_c, sws_n, sws_g = _w4_scale_strides(weight_scale, N, num_g)
    amax_i32 = _get_w4_amax_scratch(qw_c.device, K)
    block_n = 64
    grid = (triton.cdiv(N, block_n), K // 128)
    _w4_signed_col_amax_kernel[grid](
        qw_c,
        ws_c,
        amax_i32,
        N,
        qw_c.stride(0),
        qw_c.stride(1),
        sws_n,
        sws_g,
        GROUP_SIZE=group_size,
        BLOCK_N=block_n,
        num_warps=4,
    )
    return (amax_i32.view(torch.float32) / INT8_QMAX).clamp(min=INT8_MIN_SCALE).clone().contiguous()


def unpack_w4_signed_to_int8(
    qweight: torch.Tensor,
    weight_scale: torch.Tensor,
    group_size: int = 128,
    *,
    row_scale: Optional[torch.Tensor] = None,
    out_i8: Optional[torch.Tensor] = None,
    out_scale: Optional[torch.Tensor] = None,
    force_reference: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass unpack signed 2's-complement W4 ``[N, K//2]`` -> per-row INT8 ``(w_i8 [N, K], w_sc [N])``."""
    if group_size not in (64, 128):
        raise ValueError(f"group_size must be 64 or 128, got {group_size}")
    N, half_k = qweight.shape
    K = half_k * 2
    if K % 128 != 0:
        raise ValueError(f"unpack_w4_signed_to_int8 requires K % 128 == 0, got K={K}")
    num_g = K // group_size

    if out_i8 is None or (out_scale is None and row_scale is None):
        buf_i8, buf_sc = get_w4_scratch(qweight.device, N, K)
        w_i8 = out_i8 if out_i8 is not None else buf_i8
        w_sc = out_scale if out_scale is not None else buf_sc
    else:
        w_i8 = out_i8
        w_sc = out_scale if out_scale is not None else row_scale  # type: ignore[assignment]

    if not _should_use_triton(qweight, force_reference):
        bp = qweight.view(torch.int8).view(N, K // 128, 64)
        lo = ((bp << 4) >> 4).to(torch.int8)
        hi = (bp >> 4).to(torch.int8)
        q = torch.cat([lo, hi], dim=-1).float().view(N, num_g, group_size)
        ws_ng = weight_scale if weight_scale.shape == (N, num_g) else weight_scale.t()
        w_fp = (q * ws_ng.float().unsqueeze(-1)).reshape(N, K)
        if row_scale is not None:
            sc = row_scale.float().clamp(min=INT8_MIN_SCALE)
        else:
            sc = (ws_ng.float().abs().amax(dim=1) * (8.0 / INT8_QMAX)).clamp(min=INT8_MIN_SCALE)
        qi = torch.round(w_fp / sc.unsqueeze(1)).clamp(-127, 127).to(torch.int8)
        w_i8.copy_(qi)
        if out_scale is not None:
            out_scale.copy_(sc)
            return w_i8, out_scale
        if row_scale is not None:
            return w_i8, row_scale
        w_sc.copy_(sc)
        return w_i8, w_sc

    qw_c = qweight.view(torch.int8)
    if not qw_c.is_contiguous():
        qw_c = qw_c.contiguous()
    ws_c, sws_n, sws_g = _w4_scale_strides(weight_scale, N, num_g)

    if row_scale is not None:
        rsc_c = row_scale if row_scale.is_contiguous() else row_scale.contiguous()
        block_n = 16
        grid_2d = (triton.cdiv(N, block_n), K // 128)
        _unpack_w4_signed_to_int8_1pass_kernel[grid_2d](
            qw_c,
            ws_c,
            rsc_c,
            w_i8,
            N,
            qw_c.stride(0),
            sws_n,
            sws_g,
            w_i8.stride(0),
            GROUP_SIZE=group_size,
            BLOCK_N=block_n,
            num_warps=4,
        )
        if out_scale is not None and out_scale is not rsc_c:
            out_scale.copy_(rsc_c)
            return w_i8, out_scale
        return w_i8, rsc_c

    block_n = 8
    grid = (triton.cdiv(N, block_n),)
    _unpack_w4_signed_to_int8_kernel[grid](
        qw_c,
        ws_c,
        w_i8,
        w_sc,
        N,
        K,
        qw_c.stride(0),
        sws_n,
        sws_g,
        w_i8.stride(0),
        GROUP_SIZE=group_size,
        BLOCK_N=block_n,
        num_warps=4,
    )
    return w_i8, w_sc


def unpack_w4_signed_to_int8_transposed(
    qweight: torch.Tensor,
    weight_scale: torch.Tensor,
    group_size: int = 128,
    *,
    col_scale: Optional[torch.Tensor] = None,
    out_i8: Optional[torch.Tensor] = None,
    out_scale: Optional[torch.Tensor] = None,
    force_reference: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Unpack + transpose signed W4 ``[N, K//2]`` -> per-row INT8 ``(w_t_i8 [K, N], w_t_sc [K])`` in scratch buffer."""
    if group_size not in (64, 128):
        raise ValueError(f"group_size must be 64 or 128, got {group_size}")
    N, half_k = qweight.shape
    K = half_k * 2
    if K % 128 != 0:
        raise ValueError(f"unpack_w4_signed_to_int8_transposed requires K % 128 == 0, got K={K}")
    num_g = K // group_size

    if out_i8 is None or (out_scale is None and col_scale is None):
        buf_i8, buf_sc = get_w4_scratch(qweight.device, K, N)
        w_t_i8 = out_i8 if out_i8 is not None else buf_i8
        w_t_sc = out_scale if out_scale is not None else buf_sc
    else:
        w_t_i8 = out_i8
        w_t_sc = out_scale if out_scale is not None else col_scale  # type: ignore[assignment]

    if not _should_use_triton(qweight, force_reference):
        bp = qweight.view(torch.int8).view(N, K // 128, 64)
        lo = ((bp << 4) >> 4).to(torch.int8)
        hi = (bp >> 4).to(torch.int8)
        q = torch.cat([lo, hi], dim=-1).float().view(N, num_g, group_size)
        ws_ng = weight_scale if weight_scale.shape == (N, num_g) else weight_scale.t()
        w_t = (q * ws_ng.float().unsqueeze(-1)).reshape(N, K).t().contiguous()
        if col_scale is not None:
            sc = col_scale.float().clamp(min=INT8_MIN_SCALE)
        else:
            sc = (w_t.abs().amax(dim=1) / INT8_QMAX).clamp(min=INT8_MIN_SCALE)
        qi = torch.round(w_t / sc.unsqueeze(1)).clamp(-127, 127).to(torch.int8)
        w_t_i8.copy_(qi)
        if out_scale is not None:
            out_scale.copy_(sc)
            return w_t_i8, out_scale
        if col_scale is not None:
            return w_t_i8, col_scale
        w_t_sc.copy_(sc)
        return w_t_i8, w_t_sc

    qw_c = qweight.view(torch.int8)
    if not qw_c.is_contiguous():
        qw_c = qw_c.contiguous()
    ws_c, sws_n, sws_g = _w4_scale_strides(weight_scale, N, num_g)

    block_n = 64
    grid = (triton.cdiv(N, block_n), K // 128)
    has_col_scale = col_scale is not None
    if has_col_scale:
        csc_c = col_scale if col_scale.is_contiguous() else col_scale.contiguous()  # type: ignore[union-attr]
        amax_i32 = csc_c
        write_sc = out_scale is not None and out_scale is not csc_c
        ret_sc = out_scale if out_scale is not None else csc_c
    else:
        amax_i32 = _get_w4_amax_scratch(qweight.device, K)
        csc_c = amax_i32
        write_sc = True
        ret_sc = w_t_sc
        _w4_signed_col_amax_kernel[grid](
            qw_c,
            ws_c,
            amax_i32,
            N,
            qw_c.stride(0),
            qw_c.stride(1),
            sws_n,
            sws_g,
            GROUP_SIZE=group_size,
            BLOCK_N=block_n,
            num_warps=4,
        )

    _unpack_w4_signed_to_int8_transposed_kernel[grid](
        qw_c,
        ws_c,
        amax_i32,
        csc_c,
        w_t_i8,
        ret_sc,
        N,
        qw_c.stride(0),
        sws_n,
        sws_g,
        w_t_i8.stride(0),
        GROUP_SIZE=group_size,
        HAS_COL_SCALE=has_col_scale,
        WRITE_SC=write_sc,
        BLOCK_N=block_n,
        num_warps=4,
    )
    return w_t_i8, ret_sc


def _ref_dequant_nvfp4(
    weight_packed: torch.Tensor,
    weight_scale_fp8: torch.Tensor,
    weight_global_scale: Optional[torch.Tensor | float],
) -> torch.Tensor:
    N, half_k = weight_packed.shape
    K = half_k * 2
    lut = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=weight_packed.device, dtype=torch.float32)
    bp = weight_packed.view(torch.uint8)
    lo = bp & 0x0F
    hi = (bp >> 4) & 0x0F
    nibs = torch.stack((lo, hi), dim=-1).reshape(N, K)
    vals = lut[(nibs & 0x07).long()] * torch.where((nibs & 0x08) != 0, -1.0, 1.0)
    sc = weight_scale_fp8.float()
    if weight_global_scale is not None:
        gs = weight_global_scale.float() if isinstance(weight_global_scale, torch.Tensor) else float(weight_global_scale)
        sc = sc / gs
    return (vals.view(N, K // 16, 16) * sc.view(N, K // 16, 1)).reshape(N, K)


def _prep_global_scale(
    weight_global_scale: Optional[torch.Tensor | float], device: torch.device
) -> tuple[bool, torch.Tensor]:
    with torch.inference_mode(False):
        if weight_global_scale is None:
            return False, torch.empty((1,), device=device, dtype=torch.float32)
        if isinstance(weight_global_scale, torch.Tensor):
            gs = weight_global_scale.reshape(1)
            if gs.device != device:
                gs = gs.to(device=device)
            return True, gs.contiguous()
        return True, torch.tensor([float(weight_global_scale)], device=device, dtype=torch.float32)


def _prep_nvfp4_scale(weight_scale_fp8: torch.Tensor) -> tuple[torch.Tensor, bool]:
    """Return ``(ws_tensor, ws_is_u8)``; views E4M3FN as ``uint8`` on SM < 8.9 where Triton lacks ``fp8e4nv``."""
    ws_c = weight_scale_fp8 if weight_scale_fp8.is_contiguous() else weight_scale_fp8.contiguous()
    if ws_c.dtype == torch.float8_e4m3fn and ws_c.is_cuda and _get_cc(ws_c.device) < (8, 9):
        return ws_c.view(torch.uint8), True
    return ws_c, False


def compute_nvfp4_col_scale(
    weight_packed: torch.Tensor,
    weight_scale_fp8: torch.Tensor,
    weight_global_scale: Optional[torch.Tensor | float] = None,
    *,
    force_reference: bool = False,
) -> torch.Tensor:
    """Compute exact per-column INT8 scale ``[K]`` FP32 for native NVFP4 weights (once, zero ``[N, K]`` FP32 alloc)."""
    N, half_k = weight_packed.shape
    K = half_k * 2
    assert K % 16 == 0, f"NVFP4 requires K % 16 == 0, got K={K}"

    if not _should_use_triton(weight_packed, force_reference):
        w_fp = _ref_dequant_nvfp4(weight_packed, weight_scale_fp8, weight_global_scale)
        return (w_fp.abs().amax(dim=0) / INT8_QMAX).clamp(min=INT8_MIN_SCALE).contiguous()

    wp_c = weight_packed.view(torch.uint8)
    if not wp_c.is_contiguous():
        wp_c = wp_c.contiguous()
    ws_c, ws_is_u8 = _prep_nvfp4_scale(weight_scale_fp8)
    has_gs, gs_t = _prep_global_scale(weight_global_scale, wp_c.device)
    amax_i32 = _get_w4_amax_scratch(wp_c.device, K)

    block_n = 64
    grid = (triton.cdiv(N, block_n), triton.cdiv(K, 64))
    _nvfp4_col_amax_kernel[grid](
        wp_c,
        ws_c,
        gs_t,
        amax_i32,
        N,
        K,
        wp_c.stride(0),
        wp_c.stride(1),
        ws_c.stride(0),
        ws_c.stride(1),
        HAS_GLOBAL_SCALE=has_gs,
        WS_IS_U8=ws_is_u8,
        BLOCK_N=block_n,
        num_warps=4,
    )
    return (amax_i32.view(torch.float32) / INT8_QMAX).clamp(min=INT8_MIN_SCALE).clone().contiguous()


def unpack_nvfp4_to_int8(
    weight_packed: torch.Tensor,
    weight_scale_fp8: torch.Tensor,
    weight_global_scale: Optional[torch.Tensor | float] = None,
    *,
    row_scale: Optional[torch.Tensor] = None,
    out_i8: Optional[torch.Tensor] = None,
    out_scale: Optional[torch.Tensor] = None,
    force_reference: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass unpack compressed-tensors NVFP4 (``uint8`` E2M1 + block-16 FP8 scales + global scale) -> INT8."""
    N, half_k = weight_packed.shape
    K = half_k * 2
    assert K % 16 == 0, f"NVFP4 requires K % 16 == 0, got K={K}"

    if out_i8 is None or (out_scale is None and row_scale is None):
        buf_i8, buf_sc = get_w4_scratch(weight_packed.device, N, K)
        w_i8 = out_i8 if out_i8 is not None else buf_i8
        w_sc = out_scale if out_scale is not None else buf_sc
    else:
        w_i8 = out_i8
        w_sc = out_scale if out_scale is not None else row_scale  # type: ignore[assignment]

    if not _should_use_triton(weight_packed, force_reference):
        w_fp = _ref_dequant_nvfp4(weight_packed, weight_scale_fp8, weight_global_scale)
        if row_scale is not None:
            sc = row_scale.float().clamp(min=INT8_MIN_SCALE)
        else:
            ws_max = weight_scale_fp8.float().abs().amax(dim=1)
            if weight_global_scale is not None:
                gs = (
                    weight_global_scale.float().reshape(1)
                    if isinstance(weight_global_scale, torch.Tensor)
                    else float(weight_global_scale)
                )
                ws_max = ws_max / gs
            sc = (ws_max * (6.0 / INT8_QMAX)).clamp(min=INT8_MIN_SCALE)
        qi = torch.round(w_fp / sc.unsqueeze(1)).clamp(-127, 127).to(torch.int8)
        w_i8.copy_(qi)
        if out_scale is not None:
            out_scale.copy_(sc)
            return w_i8, out_scale
        if row_scale is not None:
            return w_i8, row_scale
        w_sc.copy_(sc)
        return w_i8, w_sc

    wp_c = weight_packed.view(torch.uint8)
    if not wp_c.is_contiguous():
        wp_c = wp_c.contiguous()
    ws_c, ws_is_u8 = _prep_nvfp4_scale(weight_scale_fp8)
    has_gs, gs_t = _prep_global_scale(weight_global_scale, wp_c.device)

    if row_scale is not None:
        rsc_c = row_scale if row_scale.is_contiguous() else row_scale.contiguous()
        block_n = 16
        grid_2d = (triton.cdiv(N, block_n), triton.cdiv(K, 128))
        _unpack_nvfp4_to_int8_1pass_kernel[grid_2d](
            wp_c,
            ws_c,
            gs_t,
            rsc_c,
            w_i8,
            N,
            K,
            wp_c.stride(0),
            ws_c.stride(0),
            w_i8.stride(0),
            HAS_GLOBAL_SCALE=has_gs,
            WS_IS_U8=ws_is_u8,
            BLOCK_N=block_n,
            num_warps=4,
        )
        if out_scale is not None and out_scale is not rsc_c:
            out_scale.copy_(rsc_c)
            return w_i8, out_scale
        return w_i8, rsc_c

    block_n = 8
    grid = (triton.cdiv(N, block_n),)
    _unpack_nvfp4_to_int8_kernel[grid](
        wp_c,
        ws_c,
        gs_t,
        w_i8,
        w_sc,
        N,
        K,
        wp_c.stride(0),
        ws_c.stride(0),
        w_i8.stride(0),
        HAS_GLOBAL_SCALE=has_gs,
        WS_IS_U8=ws_is_u8,
        BLOCK_N=block_n,
        num_warps=4,
    )
    return w_i8, w_sc


def unpack_nvfp4_to_int8_transposed(
    weight_packed: torch.Tensor,
    weight_scale_fp8: torch.Tensor,
    weight_global_scale: Optional[torch.Tensor | float] = None,
    *,
    col_scale: Optional[torch.Tensor] = None,
    out_i8: Optional[torch.Tensor] = None,
    out_scale: Optional[torch.Tensor] = None,
    force_reference: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Unpack + transpose compressed-tensors NVFP4 -> per-row INT8 ``(w_t_i8 [K, N], w_t_sc [K])`` in scratch."""
    N, half_k = weight_packed.shape
    K = half_k * 2
    assert K % 16 == 0, f"NVFP4 requires K % 16 == 0, got K={K}"

    if out_i8 is None or (out_scale is None and col_scale is None):
        buf_i8, buf_sc = get_w4_scratch(weight_packed.device, K, N)
        w_t_i8 = out_i8 if out_i8 is not None else buf_i8
        w_t_sc = out_scale if out_scale is not None else buf_sc
    else:
        w_t_i8 = out_i8
        w_t_sc = out_scale if out_scale is not None else col_scale  # type: ignore[assignment]

    if not _should_use_triton(weight_packed, force_reference):
        w_t = _ref_dequant_nvfp4(weight_packed, weight_scale_fp8, weight_global_scale).t().contiguous()
        if col_scale is not None:
            sc = col_scale.float().clamp(min=INT8_MIN_SCALE)
        else:
            sc = (w_t.abs().amax(dim=1) / INT8_QMAX).clamp(min=INT8_MIN_SCALE)
        qi = torch.round(w_t / sc.unsqueeze(1)).clamp(-127, 127).to(torch.int8)
        w_t_i8.copy_(qi)
        if out_scale is not None:
            out_scale.copy_(sc)
            return w_t_i8, out_scale
        if col_scale is not None:
            return w_t_i8, col_scale
        w_t_sc.copy_(sc)
        return w_t_i8, w_t_sc

    wp_c = weight_packed.view(torch.uint8)
    if not wp_c.is_contiguous():
        wp_c = wp_c.contiguous()
    ws_c, ws_is_u8 = _prep_nvfp4_scale(weight_scale_fp8)
    has_gs, gs_t = _prep_global_scale(weight_global_scale, wp_c.device)

    block_n = 64
    grid = (triton.cdiv(N, block_n), triton.cdiv(K, 64))
    has_col_scale = col_scale is not None
    if has_col_scale:
        csc_c = col_scale if col_scale.is_contiguous() else col_scale.contiguous()  # type: ignore[union-attr]
        amax_i32 = csc_c
        write_sc = out_scale is not None and out_scale is not csc_c
        ret_sc = out_scale if out_scale is not None else csc_c
    else:
        amax_i32 = _get_w4_amax_scratch(wp_c.device, K)
        csc_c = amax_i32
        write_sc = True
        ret_sc = w_t_sc
        _nvfp4_col_amax_kernel[grid](
            wp_c,
            ws_c,
            gs_t,
            amax_i32,
            N,
            K,
            wp_c.stride(0),
            wp_c.stride(1),
            ws_c.stride(0),
            ws_c.stride(1),
            HAS_GLOBAL_SCALE=has_gs,
            WS_IS_U8=ws_is_u8,
            BLOCK_N=block_n,
            num_warps=4,
        )

    _unpack_nvfp4_to_int8_transposed_kernel[grid](
        wp_c,
        ws_c,
        gs_t,
        amax_i32,
        csc_c,
        w_t_i8,
        ret_sc,
        N,
        K,
        wp_c.stride(0),
        ws_c.stride(0),
        w_t_i8.stride(0),
        HAS_GLOBAL_SCALE=has_gs,
        HAS_COL_SCALE=has_col_scale,
        WRITE_SC=write_sc,
        WS_IS_U8=ws_is_u8,
        BLOCK_N=block_n,
        num_warps=4,
    )
    return w_t_i8, ret_sc


# -----------------------------------------------------------------------------
# 8. Non-Atomic L2-Resident Split-K GEMM Wrappers (Small M <= 256)
# -----------------------------------------------------------------------------


def _dispatch_splitk_l2_gemm(
    a_q: torch.Tensor,
    b_q: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: Optional[torch.Tensor],
    *,
    is_fp8: bool,
    adjoint: bool,
    use_f16_accum: bool,
    out_dtype: torch.dtype,
    bias: Optional[torch.Tensor],
    res: Optional[torch.Tensor],
    gate: Optional[torch.Tensor],
    seq_len: Optional[int],
    out_bhtd: Optional[tuple[int, int, int, int]],
    force_reference: bool,
) -> torch.Tensor:
    M, K = a_q.shape
    if adjoint:
        K_b, N = b_q.shape
        assert K == K_b, f"Adjoint shape mismatch: a={a_q.shape}, w={b_q.shape}"
    else:
        N, K_b = b_q.shape
        assert K == K_b, f"Shape mismatch: a={a_q.shape}, b={b_q.shape}"
        assert b_scale is not None
    sa_1d = a_scale.reshape(M)
    T = out_bhtd[2] if out_bhtd is not None else _resolve_seq_len(M, gate, seq_len)

    if not _should_use_triton(a_q, force_reference) or K < 32 or N < 32:
        if adjoint:
            y = torch.matmul(a_q.float(), b_q.float()) * sa_1d.float().view(M, 1)
        else:
            sb_1d = _expand_scale_1d(b_scale, N)  # type: ignore[arg-type]
            y = torch.matmul(a_q.float(), b_q.t().float()) * (sa_1d.float().view(M, 1) * sb_1d.float().view(1, N))
        if bias is not None:
            y = y + bias.float().view(1, N)
        if gate is not None:
            B = M // T
            y = y * gate.float().expand(B, T, N).reshape(M, N)
        if res is not None:
            y = res.float().reshape(M, N) + y
        y = y.to(out_dtype)
        if out_bhtd is not None:
            B, H, T_o, D_o = out_bhtd
            return y.view(B, T_o, H, D_o).transpose(1, 2).contiguous()
        return y

    a_c = a_q if a_q.is_contiguous() else a_q.contiguous()
    b_c = b_q if b_q.is_contiguous() else b_q.contiguous()
    sa_c = sa_1d.contiguous()
    sb_c = _expand_scale_1d(b_scale, N) if (not adjoint and b_scale is not None) else sa_c

    if out_bhtd is not None:
        B_o, H_o, T_o, D_o = out_bhtd
        out = torch.empty((B_o, H_o, T_o, D_o), device=a_c.device, dtype=out_dtype)
        sc_m, sc_n = 0, 0
        sc_b, sc_h, sc_t = out.stride(0), out.stride(1), out.stride(2)
    else:
        H_o, D_o = 1, 1
        out = torch.empty((M, N), device=a_c.device, dtype=out_dtype)
        sc_m, sc_n = out.stride(0), out.stride(1)
        sc_b, sc_h, sc_t = 0, 0, 0

    bias_ptr = bias.contiguous() if bias is not None else out
    if res is not None:
        res_2d = res.reshape(M, N)
        if res_2d.stride(-1) != 1:
            res_2d = res_2d.contiguous()
        sr_m, sr_n = res_2d.stride(0), res_2d.stride(1)
    else:
        res_2d, sr_m, sr_n = out, 0, 0
    if gate is not None:
        B_g = M // T
        gate_c, sg_b, sg_t = _broadcast_adaln_strides(gate, B_g, T, N)
    else:
        gate_c, sg_b, sg_t = out, 0, 0

    partials = _get_splitk_scratch(a_c.device, 8, M, N)
    sb_n = b_c.stride(1) if adjoint else b_c.stride(0)
    sb_k = b_c.stride(0) if adjoint else b_c.stride(1)
    m_bkt = _m_bucket(M)
    even_k = (K % 64 == 0) if (is_fp8 and use_f16_accum) else (K % 128 == 0)
    even_n = (N % 128 == 0)

    grid = lambda meta: (triton.cdiv(M, meta["BM"]) * triton.cdiv(N, meta["BN"]), meta["SPLIT_K"])
    _splitk_l2_gemm_kernel[grid](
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
        USE_F16_ACC=(is_fp8 and use_f16_accum),
        HAS_BIAS=bias is not None,
        HAS_RES=res is not None,
        HAS_GATE=gate is not None,
        OUT_BHTD=out_bhtd is not None,
        EVEN_K=even_k,
        EVEN_N=even_n,
    )

    best_sk = int(_splitk_l2_gemm_kernel.best_config.kwargs["SPLIT_K"])
    if best_sk > 1:
        bm_r, bn_r = 16, 128
        _splitk_reduce_ep_kernel[(triton.cdiv(M, bm_r), triton.cdiv(N, bn_r))](
            partials,
            sa_c,
            sb_c,
            bias_ptr,
            res_2d,
            gate_c,
            out,
            M,
            N,
            T,
            H_o,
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
            D_out=D_o,
            SPLIT_K=best_sk,
            HAS_SB=(not adjoint),
            HAS_BIAS=bias is not None,
            HAS_RES=res is not None,
            HAS_GATE=gate is not None,
            OUT_BHTD=out_bhtd is not None,
            BM=bm_r,
            BN=bn_r,
            num_warps=4,
        )
    return out


def fused_int8_splitk_l2_matmul(
    a_i8: torch.Tensor,
    b_i8: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
    bias: Optional[torch.Tensor] = None,
    res: Optional[torch.Tensor] = None,
    gate: Optional[torch.Tensor] = None,
    seq_len: Optional[int] = None,
    out_bhtd: Optional[tuple[int, int, int, int]] = None,
    force_reference: bool = False,
) -> torch.Tensor:
    """Non-atomic L2-resident Split-K INT8 GEMM for small ``M <= 256`` with fused bias/res/gate/bhtd epilogue."""
    return _dispatch_splitk_l2_gemm(
        a_i8,
        b_i8,
        a_scale,
        b_scale,
        is_fp8=False,
        adjoint=False,
        use_f16_accum=False,
        out_dtype=out_dtype,
        bias=bias,
        res=res,
        gate=gate,
        seq_len=seq_len,
        out_bhtd=out_bhtd,
        force_reference=force_reference,
    )


def fused_fp8_splitk_l2_matmul(
    a_fp8: torch.Tensor,
    b_fp8: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
    bias: Optional[torch.Tensor] = None,
    res: Optional[torch.Tensor] = None,
    gate: Optional[torch.Tensor] = None,
    seq_len: Optional[int] = None,
    out_bhtd: Optional[tuple[int, int, int, int]] = None,
    use_f16_accum: bool = False,
    force_reference: bool = False,
) -> torch.Tensor:
    """Non-atomic L2-resident Split-K FP8 GEMM for small ``M <= 256`` with fused bias/res/gate/bhtd epilogue."""
    return _dispatch_splitk_l2_gemm(
        a_fp8,
        b_fp8,
        a_scale,
        b_scale,
        is_fp8=True,
        adjoint=False,
        use_f16_accum=use_f16_accum,
        out_dtype=out_dtype,
        bias=bias,
        res=res,
        gate=gate,
        seq_len=seq_len,
        out_bhtd=out_bhtd,
        force_reference=force_reference,
    )


def fused_adjoint_int8_splitk_l2_matmul(
    a_i8: torch.Tensor,
    w_fwd_i8: torch.Tensor,
    a_scale: torch.Tensor,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
    bias: Optional[torch.Tensor] = None,
    res: Optional[torch.Tensor] = None,
    gate: Optional[torch.Tensor] = None,
    seq_len: Optional[int] = None,
    out_bhtd: Optional[tuple[int, int, int, int]] = None,
    force_reference: bool = False,
) -> torch.Tensor:
    """Non-atomic L2-resident Split-K zero-``W^T`` INT8 NN backward GEMM for small ``M <= 256``."""
    return _dispatch_splitk_l2_gemm(
        a_i8,
        w_fwd_i8,
        a_scale,
        None,
        is_fp8=False,
        adjoint=True,
        use_f16_accum=False,
        out_dtype=out_dtype,
        bias=bias,
        res=res,
        gate=gate,
        seq_len=seq_len,
        out_bhtd=out_bhtd,
        force_reference=force_reference,
    )


def fused_adjoint_fp8_splitk_l2_matmul(
    a_fp8: torch.Tensor,
    w_fwd_fp8: torch.Tensor,
    a_scale: torch.Tensor,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
    bias: Optional[torch.Tensor] = None,
    res: Optional[torch.Tensor] = None,
    gate: Optional[torch.Tensor] = None,
    seq_len: Optional[int] = None,
    out_bhtd: Optional[tuple[int, int, int, int]] = None,
    use_f16_accum: bool = False,
    force_reference: bool = False,
) -> torch.Tensor:
    """Non-atomic L2-resident Split-K zero-``W^T`` FP8 NN backward GEMM for small ``M <= 256``."""
    return _dispatch_splitk_l2_gemm(
        a_fp8,
        w_fwd_fp8,
        a_scale,
        None,
        is_fp8=True,
        adjoint=True,
        use_f16_accum=use_f16_accum,
        out_dtype=out_dtype,
        bias=bias,
        res=res,
        gate=gate,
        seq_len=seq_len,
        out_bhtd=out_bhtd,
        force_reference=force_reference,
    )


def fused_w4a8_coalesced_splitk_l2_matmul(
    a_i8: torch.Tensor,
    b_packed: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale_gn: torch.Tensor,
    *,
    group_size: int = 128,
    out_dtype: torch.dtype = torch.bfloat16,
    bias: Optional[torch.Tensor] = None,
    res: Optional[torch.Tensor] = None,
    gate: Optional[torch.Tensor] = None,
    seq_len: Optional[int] = None,
    out_bhtd: Optional[tuple[int, int, int, int]] = None,
    force_reference: bool = False,
) -> torch.Tensor:
    """Non-atomic L2-resident Split-K signed W4A8 GEMM consuming coalesced ``[num_g, N]`` scales."""
    if group_size not in (64, 128):
        raise ValueError(f"group_size must be 64 or 128, got {group_size}")
    M, K = a_i8.shape
    N = b_packed.shape[0]
    num_g = K // group_size
    sa_1d = a_scale.reshape(M)
    T = out_bhtd[2] if out_bhtd is not None else _resolve_seq_len(M, gate, seq_len)

    if not _should_use_triton(a_i8, force_reference) or K % 128 != 0 or N < 32:
        bp = b_packed.view(torch.int8).view(N, K // 128, 64)
        lo = ((bp << 4) >> 4).to(torch.int8)
        hi = (bp >> 4).to(torch.int8)
        q = torch.cat([lo, hi], dim=-1).float().view(N, num_g, group_size)
        ws_ng = b_scale_gn.t() if b_scale_gn.shape == (num_g, N) else b_scale_gn
        w = (q * ws_ng.float().unsqueeze(-1)).reshape(N, K)
        y = torch.matmul(a_i8.float() * sa_1d.float().view(M, 1), w.t())
        if bias is not None:
            y = y + bias.float().view(1, N)
        if gate is not None:
            B = M // T
            y = y * gate.float().expand(B, T, N).reshape(M, N)
        if res is not None:
            y = res.float().reshape(M, N) + y
        y = y.to(out_dtype)
        if out_bhtd is not None:
            B, H, T_o, D_o = out_bhtd
            return y.view(B, T_o, H, D_o).transpose(1, 2).contiguous()
        return y

    a_c = a_i8 if a_i8.is_contiguous() else a_i8.contiguous()
    b_c = b_packed.view(torch.int8)
    if not b_c.is_contiguous():
        b_c = b_c.contiguous()
    sa_c = sa_1d.contiguous()
    sb_c = b_scale_gn if b_scale_gn.is_contiguous() else b_scale_gn.contiguous()
    if sb_c.shape == (num_g, N):
        sbs_g, sbs_n = sb_c.stride(0), sb_c.stride(1)
    elif sb_c.shape == (N, num_g):
        sbs_n, sbs_g = sb_c.stride(0), sb_c.stride(1)
    else:
        raise ValueError(f"Expected b_scale_gn shape ({num_g}, {N}) or ({N}, {num_g}), got {tuple(sb_c.shape)}")

    if out_bhtd is not None:
        B_o, H_o, T_o, D_o = out_bhtd
        out = torch.empty((B_o, H_o, T_o, D_o), device=a_c.device, dtype=out_dtype)
        sc_m, sc_n = 0, 0
        sc_b, sc_h, sc_t = out.stride(0), out.stride(1), out.stride(2)
    else:
        H_o, D_o = 1, 1
        out = torch.empty((M, N), device=a_c.device, dtype=out_dtype)
        sc_m, sc_n = out.stride(0), out.stride(1)
        sc_b, sc_h, sc_t = 0, 0, 0

    bias_ptr = bias.contiguous() if bias is not None else out
    if res is not None:
        res_2d = res.reshape(M, N)
        if res_2d.stride(-1) != 1:
            res_2d = res_2d.contiguous()
        sr_m, sr_n = res_2d.stride(0), res_2d.stride(1)
    else:
        res_2d, sr_m, sr_n = out, 0, 0
    if gate is not None:
        B_g = M // T
        gate_c, sg_b, sg_t = _broadcast_adaln_strides(gate, B_g, T, N)
    else:
        gate_c, sg_b, sg_t = out, 0, 0

    partials = _get_splitk_scratch(a_c.device, 8, M, N)
    m_bkt = _m_bucket(M)
    grid = lambda meta: (triton.cdiv(M, meta["BM"]) * triton.cdiv(N, meta["BN"]), meta["SPLIT_K"])
    _w4a8_coalesced_splitk_l2_kernel[grid](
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
        HAS_BIAS=bias is not None,
        HAS_RES=res is not None,
        HAS_GATE=gate is not None,
        OUT_BHTD=out_bhtd is not None,
    )

    best_sk = int(_w4a8_coalesced_splitk_l2_kernel.best_config.kwargs["SPLIT_K"])
    if best_sk > 1:
        bm_r, bn_r = 16, 128
        _splitk_reduce_ep_kernel[(triton.cdiv(M, bm_r), triton.cdiv(N, bn_r))](
            partials,
            sa_c,
            sa_c,
            bias_ptr,
            res_2d,
            gate_c,
            out,
            M,
            N,
            T,
            H_o,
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
            D_out=D_o,
            SPLIT_K=best_sk,
            HAS_SB=False,
            HAS_BIAS=bias is not None,
            HAS_RES=res is not None,
            HAS_GATE=gate is not None,
            OUT_BHTD=out_bhtd is not None,
            BM=bm_r,
            BN=bn_r,
            num_warps=4,
        )
    return out


def fused_nvfp4_fp8_splitk_l2_matmul(
    a_q: torch.Tensor,
    b_packed: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    b_global_scale: Optional[torch.Tensor | float] = None,
    *,
    adjoint: bool = False,
    out_dtype: torch.dtype = torch.bfloat16,
    bias: Optional[torch.Tensor] = None,
    res: Optional[torch.Tensor] = None,
    gate: Optional[torch.Tensor] = None,
    seq_len: Optional[int] = None,
    out_bhtd: Optional[tuple[int, int, int, int]] = None,
    force_reference: bool = False,
) -> torch.Tensor:
    """Native NVFP4 Tensor-Core L2 Split-K GEMM (forward and zero-``W^T`` adjoint) with bit-exact FP16xFP16->FP32.

    Every E2M1 x E4M3FN NVFP4 weight product (5 significand bits, max ``6 * 448 = 2688``) and every
    INT8/FP8 activation is an exact subset of FP16 (11 significand bits, max ``65504``), so decoding
    directly to FP16 Tensor Cores with FP32 accumulation achieves ``cos = 1.000000`` parity against
    exact FP32 NVFP4 dequantization across all CUDA architectures (SM 7.5/8.6/8.9+) with zero
    scratch unpack and zero ``W^T`` VRAM.
    """
    M, K = a_q.shape
    if adjoint:
        K_b, half_n = b_packed.shape
        N = half_n * 2
        assert K == K_b, f"Adjoint NVFP4 shape mismatch: a={a_q.shape}, b_packed={b_packed.shape}"
        num_g = N // 16
        assert N % 16 == 0, f"NVFP4 requires output dim % 16 == 0, got N={N}"
    else:
        N, half_k = b_packed.shape
        assert K == half_k * 2, f"NVFP4 shape mismatch: a={a_q.shape}, b_packed={b_packed.shape}"
        num_g = K // 16
        assert K % 16 == 0, f"NVFP4 requires K % 16 == 0, got K={K}"

    sa_1d = a_scale.reshape(M)
    T = out_bhtd[2] if out_bhtd is not None else _resolve_seq_len(M, gate, seq_len)

    can_triton = (
        _should_use_triton(a_q, force_reference)
        and K >= 64
        and (K % 64 == 0)
        and N >= 32
    )
    if not can_triton:
        if adjoint:
            ws_ng = b_scale if b_scale.shape == (K, num_g) else b_scale.t().contiguous()
            w_fp = _ref_dequant_nvfp4(b_packed, ws_ng, b_global_scale)  # [K, N]
            y = torch.matmul(a_q.float() * sa_1d.float().view(M, 1), w_fp)
        else:
            ws_ng = b_scale if b_scale.shape == (N, num_g) else b_scale.t().contiguous()
            w_fp = _ref_dequant_nvfp4(b_packed, ws_ng, b_global_scale)  # [N, K]
            y = torch.matmul(a_q.float() * sa_1d.float().view(M, 1), w_fp.t())
        if bias is not None:
            y = y + bias.float().view(1, N)
        if gate is not None:
            B = M // T
            y = y * gate.float().expand(B, T, N).reshape(M, N)
        if res is not None:
            y = res.float().reshape(M, N) + y
        y = y.to(out_dtype)
        if out_bhtd is not None:
            B, H, T_o, D_o = out_bhtd
            return y.view(B, T_o, H, D_o).transpose(1, 2).contiguous()
        return y

    a_c = a_q if a_q.is_contiguous() else a_q.contiguous()
    bp_c = b_packed.view(torch.uint8)
    if not bp_c.is_contiguous():
        bp_c = bp_c.contiguous()
    sa_c = sa_1d.contiguous()
    sb_c = b_scale if b_scale.is_contiguous() else b_scale.contiguous()
    has_gs, gs_t = _prep_global_scale(b_global_scale, a_c.device)

    if out_bhtd is not None:
        B_o, H_o, T_o, D_o = out_bhtd
        out = torch.empty((B_o, H_o, T_o, D_o), device=a_c.device, dtype=out_dtype)
        sc_m, sc_n = 0, 0
        sc_b, sc_h, sc_t = out.stride(0), out.stride(1), out.stride(2)
    else:
        H_o, D_o = 1, 1
        out = torch.empty((M, N), device=a_c.device, dtype=out_dtype)
        sc_m, sc_n = out.stride(0), out.stride(1)
        sc_b, sc_h, sc_t = 0, 0, 0

    bias_ptr = bias.contiguous() if bias is not None else out
    if res is not None:
        res_2d = res.reshape(M, N)
        if res_2d.stride(-1) != 1:
            res_2d = res_2d.contiguous()
        sr_m, sr_n = res_2d.stride(0), res_2d.stride(1)
    else:
        res_2d, sr_m, sr_n = out, 0, 0
    if gate is not None:
        B_g = M // T
        gate_c, sg_b, sg_t = _broadcast_adaln_strides(gate, B_g, T, N)
    else:
        gate_c, sg_b, sg_t = out, 0, 0

    partials = _get_splitk_scratch(a_c.device, 8, M, N)
    m_bkt = _m_bucket(M)

    grid = lambda meta: (triton.cdiv(M, meta["BM"]) * triton.cdiv(N, meta["BN"]), meta["SPLIT_K"])
    if adjoint:
        if sb_c.shape != (K, num_g):
            sb_c = sb_c.t().contiguous()
        sb_c, ws_is_u8 = _prep_nvfp4_scale(sb_c)
        _nvfp4_fp8_splitk_l2_adj_kernel[grid](
            a_c,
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
            a_c.stride(0),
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
            HAS_BIAS=bias is not None,
            HAS_RES=res is not None,
            HAS_GATE=gate is not None,
            OUT_BHTD=out_bhtd is not None,
            EVEN_K=True,
        )
        best_sk = int(_nvfp4_fp8_splitk_l2_adj_kernel.best_config.kwargs["SPLIT_K"])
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
        _nvfp4_fp8_splitk_l2_fwd_kernel[grid](
            a_c,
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
            a_c.stride(0),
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
            HAS_BIAS=bias is not None,
            HAS_RES=res is not None,
            HAS_GATE=gate is not None,
            OUT_BHTD=out_bhtd is not None,
            EVEN_K=True,
        )
        best_sk = int(_nvfp4_fp8_splitk_l2_fwd_kernel.best_config.kwargs["SPLIT_K"])

    if best_sk > 1:
        bm_r, bn_r = 16, 128
        _splitk_reduce_ep_kernel[(triton.cdiv(M, bm_r), triton.cdiv(N, bn_r))](
            partials,
            sa_c,
            sa_c,
            bias_ptr,
            res_2d,
            gate_c,
            out,
            M,
            N,
            T,
            H_o,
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
            D_out=D_o,
            SPLIT_K=best_sk,
            HAS_SB=False,
            HAS_BIAS=bias is not None,
            HAS_RES=res is not None,
            HAS_GATE=gate is not None,
            OUT_BHTD=out_bhtd is not None,
            BM=bm_r,
            BN=bn_r,
            num_warps=4,
        )
    return out


# -----------------------------------------------------------------------------
# 9. Fused Backward adaln_ln_bwd_add + mul_gate_quant
# -----------------------------------------------------------------------------


def fused_adaln_ln_bwd_add_mul_gate_quant(
    dy: torch.Tensor,
    x: torch.Tensor,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    *,
    weight: Optional[torch.Tensor] = None,
    scale: Optional[torch.Tensor] = None,
    dx_res: Optional[torch.Tensor] = None,
    next_gate: Optional[torch.Tensor] = None,
    next_w_scale: Optional[torch.Tensor] = None,
    quant: str = "int8",
    force_reference: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-pass ``adaln_ln_bwd_add`` + ``dx_out * next_gate [* next_w_scale]`` + rowwise INT8/FP8 quant."""
    is_fp8 = quant == "fp8"
    q_dtype = torch.float8_e4m3fn if is_fp8 else torch.int8
    orig_shape = dy.shape
    C = orig_shape[-1]

    if not _should_use_triton(dy, force_reference) or C > 8192:
        xf = x.float()
        dyf = dy.float()
        mf = mean.float().view(*orig_shape[:-1], 1)
        rf = rstd.float().view(*orig_shape[:-1], 1)
        x_hat = (xf - mf) * rf
        u = dyf
        if scale is not None:
            u = u * (1.0 + scale.float())
        if weight is not None:
            u = u * weight.float()
        sum_u = u.sum(dim=-1, keepdim=True)
        sum_ux = (u * x_hat).sum(dim=-1, keepdim=True)
        dx = rf * (u - (sum_u + x_hat * sum_ux) / C)
        if dx_res is not None:
            dx = dx + dx_res.float()
        dx_out = dx.to(dy.dtype)

        y = dx
        if next_gate is not None:
            y = y * next_gate.float()
        if next_w_scale is not None:
            y = y * next_w_scale.float()
        amax = y.abs().amax(dim=-1)
        if is_fp8:
            s = torch.clamp(amax / FP8_E4M3_MAX, min=FP8_MIN_SCALE)
            q = (y / s.unsqueeze(-1)).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(q_dtype)
        else:
            s = torch.clamp(amax / INT8_QMAX, min=INT8_MIN_SCALE)
            q = torch.round(y / s.unsqueeze(-1)).clamp(-INT8_QMAX, INT8_QMAX).to(q_dtype)
        return dx_out, q, s

    if dy.ndim == 3:
        B, T, _ = orig_shape
    else:
        B, T = 1, dy.numel() // C
    M = B * T

    dy_2d = dy.reshape(M, C)
    x_2d = x.reshape(M, C)
    if dy_2d.stride(-1) != 1:
        dy_2d = dy_2d.contiguous()
    if x_2d.stride(-1) != 1:
        x_2d = x_2d.contiguous()
    mean_c = mean.reshape(M).contiguous()
    rstd_c = rstd.reshape(M).contiguous()

    dx_out = torch.empty((M, C), device=dy.device, dtype=dy.dtype)
    q_next = torch.empty((M, C), device=dy.device, dtype=q_dtype)
    s_next = torch.empty((M,), device=dy.device, dtype=torch.float32)

    w_c = weight.contiguous() if weight is not None else dy_2d
    if scale is not None:
        sc_c, ssc_b, ssc_t = _broadcast_adaln_strides(scale, B, T, C)
    else:
        sc_c, ssc_b, ssc_t = dy_2d, 0, 0
    if dx_res is not None:
        res_2d = dx_res.reshape(M, C)
        if res_2d.stride(-1) != 1:
            res_2d = res_2d.contiguous()
        sres = res_2d.stride(0)
    else:
        res_2d, sres = dy_2d, 0
    if next_gate is not None:
        ng_c, sng_b, sng_t = _broadcast_adaln_strides(next_gate, B, T, C)
    else:
        ng_c, sng_b, sng_t = dy_2d, 0, 0
    nws_c = next_w_scale.contiguous() if next_w_scale is not None else dy_2d

    block_size = triton.next_power_of_2(C)
    num_warps = 4 if block_size <= 1024 else (8 if block_size <= 4096 else 16)
    _fused_adaln_ln_bwd_add_mul_gate_quant_kernel[(M,)](
        dy_2d,
        x_2d,
        mean_c,
        rstd_c,
        w_c,
        sc_c,
        res_2d,
        ng_c,
        nws_c,
        dx_out,
        q_next,
        s_next,
        dy_2d.stride(0),
        x_2d.stride(0),
        sres,
        dx_out.stride(0),
        q_next.stride(0),
        ssc_b,
        ssc_t,
        sng_b,
        sng_t,
        T,
        C,
        HAS_WEIGHT=weight is not None,
        HAS_ADALN=scale is not None,
        HAS_DX_RES=dx_res is not None,
        HAS_NEXT_GATE=next_gate is not None,
        HAS_NEXT_W_SCALE=next_w_scale is not None,
        IS_FP8=is_fp8,
        BLOCK_SIZE=block_size,
        num_warps=num_warps,
    )
    return dx_out.view(orig_shape), q_next.view(orig_shape), s_next.view(orig_shape[:-1])


# -----------------------------------------------------------------------------
# 10. Fused Final LayerNorm + AdaLN (Forward & Backward)
# -----------------------------------------------------------------------------


def fused_ln_adaln_out(
    x: torch.Tensor,
    weight: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    shift: Optional[torch.Tensor] = None,
    scale: Optional[torch.Tensor] = None,
    eps: float = 1e-5,
    save_stats: bool = False,
    *,
    force_reference: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-pass LayerNorm + optional AdaLN modulation ``ln(x) * (1 + scale) + shift``."""
    orig_shape = x.shape
    C = orig_shape[-1]

    if not _should_use_triton(x, force_reference) or C > 8192:
        xf = x.float()
        mean = xf.mean(dim=-1)
        rstd = torch.rsqrt(((xf - mean.unsqueeze(-1)) ** 2).mean(dim=-1) + eps)
        y = (xf - mean.unsqueeze(-1)) * rstd.unsqueeze(-1)
        if weight is not None:
            y = y * weight.float()
        if bias is not None:
            y = y + bias.float()
        if scale is not None:
            y = y * (1.0 + scale.float())
        if shift is not None:
            y = y + shift.float()
        out = y.to(x.dtype)
        return (out, mean, rstd) if save_stats else out

    if x.ndim == 3:
        B, T, _ = orig_shape
    else:
        B, T = 1, x.numel() // C
    M = B * T
    x_2d = x.reshape(M, C)
    if x_2d.stride(-1) != 1:
        x_2d = x_2d.contiguous()

    out = torch.empty((M, C), device=x.device, dtype=x.dtype)
    mean = torch.empty((M,), device=x.device, dtype=torch.float32) if save_stats else out
    rstd = torch.empty((M,), device=x.device, dtype=torch.float32) if save_stats else out

    w_c = weight.contiguous() if weight is not None else x_2d
    b_c = bias.contiguous() if bias is not None else x_2d
    if shift is not None:
        sh_c, ssh_b, ssh_t = _broadcast_adaln_strides(shift, B, T, C)
    else:
        sh_c, ssh_b, ssh_t = x_2d, 0, 0
    if scale is not None:
        sc_c, ssc_b, ssc_t = _broadcast_adaln_strides(scale, B, T, C)
    else:
        sc_c, ssc_b, ssc_t = x_2d, 0, 0

    block_size = triton.next_power_of_2(C)
    num_warps = 4 if block_size <= 1024 else (8 if block_size <= 4096 else 16)
    _fused_ln_adaln_out_kernel[(M,)](
        x_2d,
        w_c,
        b_c,
        sh_c,
        sc_c,
        out,
        mean,
        rstd,
        x_2d.stride(0),
        out.stride(0),
        ssh_b,
        ssh_t,
        ssc_b,
        ssc_t,
        T,
        C,
        float(eps),
        HAS_WEIGHT=weight is not None,
        HAS_BIAS=bias is not None,
        HAS_SHIFT=shift is not None,
        HAS_SCALE=scale is not None,
        SAVE_STATS=save_stats,
        BLOCK_SIZE=block_size,
        num_warps=num_warps,
    )
    out_v = out.view(orig_shape)
    if save_stats:
        return out_v, mean.view(orig_shape[:-1]), rstd.view(orig_shape[:-1])
    return out_v


def fused_ln_adaln_out_bwd(
    dy: torch.Tensor,
    x: torch.Tensor,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    weight: Optional[torch.Tensor] = None,
    scale: Optional[torch.Tensor] = None,
    *,
    force_reference: bool = False,
) -> torch.Tensor:
    """Single-pass backward for ``fused_ln_adaln_out`` returning exact ``dx``."""
    orig_shape = dy.shape
    C = orig_shape[-1]

    if not _should_use_triton(dy, force_reference) or C > 8192:
        xf = x.float()
        dyf = dy.float()
        mf = mean.float().view(*orig_shape[:-1], 1)
        rf = rstd.float().view(*orig_shape[:-1], 1)
        x_hat = (xf - mf) * rf
        u = dyf
        if scale is not None:
            u = u * (1.0 + scale.float())
        if weight is not None:
            u = u * weight.float()
        sum_u = u.sum(dim=-1, keepdim=True)
        sum_ux = (u * x_hat).sum(dim=-1, keepdim=True)
        dx = rf * (u - (sum_u + x_hat * sum_ux) / C)
        return dx.to(dy.dtype)

    if dy.ndim == 3:
        B, T, _ = orig_shape
    else:
        B, T = 1, dy.numel() // C
    M = B * T
    dy_2d = dy.reshape(M, C)
    x_2d = x.reshape(M, C)
    if dy_2d.stride(-1) != 1:
        dy_2d = dy_2d.contiguous()
    if x_2d.stride(-1) != 1:
        x_2d = x_2d.contiguous()
    mean_c = mean.reshape(M).contiguous()
    rstd_c = rstd.reshape(M).contiguous()
    dx = torch.empty((M, C), device=dy.device, dtype=dy.dtype)

    w_c = weight.contiguous() if weight is not None else dy_2d
    if scale is not None:
        sc_c, ssc_b, ssc_t = _broadcast_adaln_strides(scale, B, T, C)
    else:
        sc_c, ssc_b, ssc_t = dy_2d, 0, 0

    block_size = triton.next_power_of_2(C)
    num_warps = 4 if block_size <= 1024 else (8 if block_size <= 4096 else 16)
    _fused_ln_adaln_out_bwd_kernel[(M,)](
        dy_2d,
        x_2d,
        mean_c,
        rstd_c,
        w_c,
        sc_c,
        dx,
        dy_2d.stride(0),
        x_2d.stride(0),
        dx.stride(0),
        ssc_b,
        ssc_t,
        T,
        C,
        HAS_WEIGHT=weight is not None,
        HAS_SCALE=scale is not None,
        BLOCK_SIZE=block_size,
        num_warps=num_warps,
    )
    return dx.view(orig_shape)


# -----------------------------------------------------------------------------
# 11. Fused CUDA-Graph-Capturable Adam Step + BF16/FP16 Cast
# -----------------------------------------------------------------------------


def fused_adam_step_bf16_cast(
    z_f32: torch.Tensor,
    m_f32: torch.Tensor,
    v_f32: torch.Tensor,
    grad_bf16: torch.Tensor,
    z_bf16_out: Optional[torch.Tensor],
    step_buf_i32: torch.Tensor,
    lr: float,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    *,
    force_reference: bool = False,
) -> None:
    """In-place bias-corrected Adam update + BF16/FP16 cast using GPU ``step_buf_i32`` (100% CUDA-Graph safe)."""
    N = z_f32.numel()
    if N == 0:
        return

    if not _should_use_triton(z_f32, force_reference):
        step_buf_i32.add_(1)
        step_f = step_buf_i32.float()
        g = grad_bf16.float()
        m_f32.mul_(beta1).add_(g, alpha=1.0 - beta1)
        v_f32.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
        bc1 = 1.0 - (beta1 ** step_f)
        bc2 = 1.0 - (beta2 ** step_f)
        step_size = lr / bc1
        denom = v_f32.sqrt() / bc2.sqrt() + eps
        z_f32.sub_(step_size * (m_f32 / denom))
        if z_bf16_out is not None:
            z_bf16_out.copy_(z_f32.to(z_bf16_out.dtype))
        return

    assert z_f32.is_contiguous() and m_f32.is_contiguous() and v_f32.is_contiguous(), (
        "z_f32, m_f32, v_f32 must be contiguous"
    )
    g_c = grad_bf16 if grad_bf16.is_contiguous() else grad_bf16.contiguous()
    has_out = z_bf16_out is not None
    if has_out:
        assert z_bf16_out is not None and z_bf16_out.is_contiguous(), "z_bf16_out must be contiguous"
        z_out_ptr = z_bf16_out
    else:
        z_out_ptr = z_f32

    # Increment step_buf_i32 in a dedicated 1-thread kernel first -> 100% race-free across CTAs & CUDA-Graph safe!
    _inc_step_i32_kernel[(1,)](step_buf_i32, num_warps=1)

    block_size = 1024
    grid = (triton.cdiv(N, block_size),)
    _fused_adam_step_bf16_cast_kernel[grid](
        z_f32,
        m_f32,
        v_f32,
        g_c,
        z_out_ptr,
        step_buf_i32,
        N,
        float(lr),
        float(beta1),
        float(beta2),
        float(eps),
        HAS_Z_OUT=has_out,
        BLOCK_SIZE=block_size,
        num_warps=4,
    )
