"""v5 High-Throughput MLP, GEMM & Lossless 4-Bit Unpack Kernels for Theta.

Implements the Round 5 (v5) MLP & GEMM kernel suite:
1. **Group-128 INT8 MLP Fusion (Fwd + Bwd + Adjoint)** — works on SM 8.0 / 8.6 / 8.9 / 9.0+ (and SM 7.5):
   - ``fused_cfc_gelu_g128_int8``: ``c_fc`` INT8 GEMM + optional 1-byte ``fc_out`` save (``"fp8"`` or
     universal ``"int8_fixed"`` with exact ``1/16`` scale) + exact-erf GELU + Group-128 INT8 quant.
   - ``fused_g128_int8_matmul``: Group-128 INT8 GEMM (both standard NT and zero-``W^T`` NN adjoint)
     using pipelined ``2x BK=64`` unpredicated ``cp.async`` steps per 128-element group (1 ``i2f`` + 1
     ``sa_g`` FMA per 128 K-elements) with fused bias / gate / residual / ``out_bhtd`` epilogue.
   - ``fused_cproj_bwd_gelu_bwd_g128_int8``: Fused ``mlp.c_proj`` backward GEMM (supporting both
     rowwise ``[M]`` and Group-128 ``[M, K//128]`` inputs, and both standard NT and zero-``W^T`` NN
     adjoint) + 1-byte ``fc_out`` load (``"fp8"`` or ``"int8_fixed"``) + exact ``GELU'(fc_out)`` +
     optional ``w_scale_next`` fold + Group-128 INT8 quant.
   - ``fused_row_to_g128_int8_quant``: Fast coalesced BF16/FP16/FP32 -> Group-128 INT8 quantizer with
     optional fused ``gate`` and ``w_scale`` multiplication (eliminates outlier-channel crushing in
     zero-``W^T`` adjoint backward, boosting ``grad_cos`` from ``~0.983`` to ``>0.9995``).
2. **SM 8.9 Ultra-Fast FP8 GEMM & MLP Kernels (``K_PROMOTE=128`` + cuBLASLt ``fast_accum``)**:
   - ``fused_fp8_cublaslt_matmul``: ``torch._scaled_mm(..., use_fast_accum=True)`` (up to ~530 TOPS)
     paired with a single-pass vectorized Triton epilogue for bias / gate / residual / ``out_bhtd``.
   - ``fused_fp8_kpromote128_matmul``: SM 8.9 FP8 GEMM (NT & zero-``W^T`` NN adjoint) accumulating
     ``2x BK=64`` steps in FP16 before promoting once to FP32 (overflow-proof with ``qmax=224.0``,
     ``128 * 224 * 1.75 = 50,176 < 65,504``), unpredicated ``cp.async`` & 32-bit K-loop indexing.
   - ``fused_g128_fp8_matmul_v5``: Group-128 FP8 GEMM (NT & NN adjoint) with ``K_PROMOTE=128`` hoisting
     ``sa_g`` load+mul to once per 128 K-elements (~450 TOPS vs v4's ~300 TOPS).
   - ``fused_cfc_gelu_g128_fp8_v5`` & ``fused_cproj_bwd_gelu_bwd_g128_fp8_v5``: Fused FP8 MLP forward
     and backward with ``K_PROMOTE=128`` inner loops and overflow-proof ``qmax=224.0`` g128 outputs.
3. **Exact 4-Bit Row Scale & NVFP4 -> FP8 1-Pass Scratch Unpack (SM 8.9 Lossless 4-Bit)**:
   - ``compute_w4_signed_row_scale`` & ``compute_nvfp4_row_scale``: Exact per-row scales (zero ``[N, K]``
     FP32 allocation), fixing v4's loose upper-bound scale waste.
   - ``unpack_nvfp4_to_fp8`` & ``unpack_nvfp4_to_fp8_transposed``: 1-pass NVFP4 E2M1 + block-16 E4M3FN
     unpack directly into shared ``_W4_SCRATCH`` as ``float8_e4m3fn`` (zero extra VRAM, near-zero error
     on outlier weights, pairs directly with ``torch._scaled_mm(..., use_fast_accum=True)``).
"""

from __future__ import annotations

from typing import Any, Optional

import torch
import torch.nn.functional as F

from .fast_ops import _INV_SQRT_2PI, _m_bucket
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
from .v4_ops import (
    _W4_SCRATCH,
    _get_cc,
    _get_w4_amax_scratch,
    _max_smem,
    _prep_global_scale,
    _prep_nvfp4_scale,
    _ref_dequant_nvfp4,
    _resolve_seq_len,
    _w4_scale_strides,
    get_w4_scratch,
)

if _TRITON_AVAILABLE:
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice
    from .v4_ops import (
        _decode_e2m1_nibble,
        _decode_fp8_e4m3fn_to_f32,
        _nvfp4_col_amax_kernel,
    )


__all__ = [
    # 1. Group-128 INT8 MLP Fusion (Fwd + Bwd + Adjoint)
    "fused_cfc_gelu_g128_int8",
    "fused_g128_int8_matmul",
    "fused_cproj_bwd_gelu_bwd_g128_int8",
    "fused_row_to_g128_int8_quant",
    # 2. SM89 Ultra-Fast FP8 GEMM & MLP Kernels
    "fused_fp8_cublaslt_matmul",
    "fused_fp8_kpromote128_matmul",
    "fused_g128_fp8_matmul_v5",
    "fused_cfc_gelu_g128_fp8_v5",
    "fused_cproj_bwd_gelu_bwd_g128_fp8_v5",
    # 3. Exact 4-Bit Row Scale & NVFP4 -> FP8 1-Pass Scratch Unpack
    "get_w4_fp8_scratch",
    "compute_w4_signed_row_scale",
    "compute_nvfp4_row_scale",
    "unpack_nvfp4_to_fp8",
    "unpack_nvfp4_to_fp8_transposed",
]


FP8_KP128_QMAX: float = 224.0


# =============================================================================
# Helpers: SMEM Pruning, Scale Layout Normalization & Shared FP8 Scratch Pool
# =============================================================================


def _expand_scale_1d(scale: torch.Tensor, length: int) -> torch.Tensor:
    s = scale.reshape(-1)
    if s.numel() == 1 and length > 1:
        return s.expand(length).contiguous()
    return s.contiguous()


def _alloc_g128_scale(lead_shape: tuple[int, ...], num_g: int, device: torch.device) -> torch.Tensor:
    """Allocate ``(*lead_shape, num_g)`` FP32 scale tensor with coalesced stride-1 along the flattened M axis.

    For 2D ``lead_shape=(M,)``, returns ``torch.empty((num_g, M)).t()`` with shape ``(M, num_g)``
    and stride ``(1, M)`` so both producer stores and GEMM K-loop loads across ``M`` are 100% coalesced.
    For 3D ``lead_shape=(B, T)``, returns shape ``(B, T, num_g)`` whose ``.reshape(M, num_g)`` is a
    zero-copy view with stride ``(1, M)``.
    """
    base = torch.empty((num_g, *lead_shape), device=device, dtype=torch.float32)
    perm = tuple(range(1, len(lead_shape) + 1)) + (0,)
    return base.permute(perm)


def _normalize_g128_scale(s_g: torch.Tensor, M: int, num_g: int) -> tuple[torch.Tensor, int, int]:
    """Normalize a Group-128 scale tensor into ``(tensor_2d, stride_m, stride_g)``.

    Accepts ``(*lead, num_g)`` (row-major or coalesced column-major) as well as v4's ``(num_g, M)``.
    """
    if s_g.ndim > 2:
        if s_g.shape[-1] == num_g and s_g.numel() == M * num_g:
            s2 = s_g.reshape(M, num_g)
            return s2, s2.stride(0), s2.stride(1)
        raise ValueError(f"Expected g128 scale shape (*, {num_g}) for M={M}, got {tuple(s_g.shape)}")
    if s_g.ndim != 2:
        raise ValueError(f"Expected 2D g128 scale tensor for (M={M}, num_g={num_g}), got shape {tuple(s_g.shape)}")
    if s_g.shape == (M, num_g):
        return s_g, s_g.stride(0), s_g.stride(1)
    if s_g.shape == (num_g, M):
        st = s_g.t()
        return st, st.stride(0), st.stride(1)
    raise ValueError(f"Expected g128 scale shape ({M}, {num_g}) or ({num_g}, {M}), got {tuple(s_g.shape)}")


def get_w4_fp8_scratch(device: torch.device, N: int, K: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return reusable per-device ``(buf_fp8 [N, K], buf_sc [N])`` backed by v4's ``_W4_SCRATCH`` (zero extra VRAM)."""
    buf_i8, buf_sc = get_w4_scratch(device, N, K)
    return buf_i8.view(torch.float8_e4m3fn), buf_sc


def _prune_v5_configs(configs: list[Any], named_args: dict[str, Any], **kwargs: Any) -> list[Any]:
    """Prune v5 GEMM autotune configs by SM generation, SMEM budget, and EVEN_K divisibility."""
    dev: Optional[torch.device] = None
    for v in named_args.values():
        if isinstance(v, torch.Tensor) and v.is_cuda:
            dev = v.device
            break
    cc = _get_cc(dev)
    max_smem = _max_smem(dev)
    even_k = bool(kwargs.get("EVEN_K", named_args.get("EVEN_K", False)))
    k_val = named_args.get("K", None)

    def _est_smem(cfg: Any) -> int:
        ckw = cfg.kwargs
        stages = int(getattr(cfg, "num_stages", 2))
        eff_stages = max(stages - 1, 1) if cc >= (8, 0) else stages
        bm = int(ckw.get("BM", kwargs.get("BM", 128)))
        bn = int(ckw.get("BN", kwargs.get("BN", 128)))
        bk = int(ckw.get("BK", kwargs.get("BK", 64)))
        return eff_stages * (bm + bn) * bk + 4096

    valid: list[Any] = []
    for cfg in configs:
        bk = int(cfg.kwargs.get("BK", kwargs.get("BK", 64)))
        if even_k and isinstance(k_val, int) and (k_val % bk != 0):
            continue
        valid.append(cfg)
    if not valid:
        valid = list(configs)

    fitted: list[Any] = []
    for cfg in valid:
        stages = int(getattr(cfg, "num_stages", 2))
        if cc < (8, 0) and stages > 2:
            continue
        if _est_smem(cfg) <= max_smem:
            fitted.append(cfg)

    if fitted:
        if cc >= (8, 0):
            ampere_plus = [c for c in fitted if int(getattr(c, "num_stages", 2)) >= 3]
            if ampere_plus:
                return ampere_plus
        return fitted

    return [min(valid, key=lambda c: (_est_smem(c), int(getattr(c, "num_stages", 2))))]


def _fp8_triton_supported(t: torch.Tensor) -> bool:
    return t.is_cuda and _get_cc(t.device) >= (8, 9)


# =============================================================================
# Triton Kernels
# =============================================================================

if _TRITON_AVAILABLE:

    # -------------------------------------------------------------------------
    # Shared Config Lists
    # -------------------------------------------------------------------------
    _V5_BN128_INT8_CONFIGS = [
        triton.Config({"BM": 128, "BK": 128, "GROUP_M": 8}, num_warps=8, num_stages=3),
        triton.Config({"BM": 128, "BK": 64, "GROUP_M": 8}, num_warps=4, num_stages=4),
        triton.Config({"BM": 128, "BK": 64, "GROUP_M": 8}, num_warps=8, num_stages=3),
        triton.Config({"BM": 256, "BK": 64, "GROUP_M": 8}, num_warps=8, num_stages=3),
        triton.Config({"BM": 64, "BK": 128, "GROUP_M": 8}, num_warps=4, num_stages=4),
        triton.Config({"BM": 64, "BK": 64, "GROUP_M": 8}, num_warps=4, num_stages=4),
        # SM 7.5 Turing fallback
        triton.Config({"BM": 128, "BK": 64, "GROUP_M": 4}, num_warps=4, num_stages=2),
        triton.Config({"BM": 64, "BK": 64, "GROUP_M": 4}, num_warps=4, num_stages=2),
    ]

    _V5_G128_INT8_MATMUL_CONFIGS = [
        triton.Config({"BM": 128, "BN": 256, "BK": 64, "GROUP_M": 8}, num_warps=8, num_stages=3),
        triton.Config({"BM": 256, "BN": 128, "BK": 64, "GROUP_M": 8}, num_warps=8, num_stages=3),
        triton.Config({"BM": 128, "BN": 128, "BK": 64, "GROUP_M": 8}, num_warps=8, num_stages=3),
        triton.Config({"BM": 128, "BN": 128, "BK": 64, "GROUP_M": 8}, num_warps=4, num_stages=4),
        triton.Config({"BM": 128, "BN": 128, "BK": 128, "GROUP_M": 8}, num_warps=8, num_stages=3),
        triton.Config({"BM": 128, "BN": 64, "BK": 128, "GROUP_M": 8}, num_warps=4, num_stages=3),
        triton.Config({"BM": 64, "BN": 128, "BK": 128, "GROUP_M": 8}, num_warps=4, num_stages=3),
        triton.Config({"BM": 64, "BN": 128, "BK": 64, "GROUP_M": 8}, num_warps=4, num_stages=4),
        # SM 7.5 Turing fallback
        triton.Config({"BM": 128, "BN": 128, "BK": 64, "GROUP_M": 4}, num_warps=4, num_stages=2),
        triton.Config({"BM": 64, "BN": 64, "BK": 64, "GROUP_M": 4}, num_warps=4, num_stages=2),
    ]

    _V5_BN128_INT8_BWD_CONFIGS = [
        triton.Config({"BM": 128, "BK": 128, "GROUP_M": 8}, num_warps=8, num_stages=3),
        triton.Config({"BM": 128, "BK": 128, "GROUP_M": 4}, num_warps=8, num_stages=3),
        triton.Config({"BM": 64, "BK": 128, "GROUP_M": 8}, num_warps=4, num_stages=3),
        triton.Config({"BM": 128, "BK": 64, "GROUP_M": 8}, num_warps=8, num_stages=3),
        triton.Config({"BM": 128, "BK": 64, "GROUP_M": 8}, num_warps=4, num_stages=4),
        triton.Config({"BM": 256, "BK": 64, "GROUP_M": 8}, num_warps=8, num_stages=3),
        triton.Config({"BM": 64, "BK": 64, "GROUP_M": 8}, num_warps=4, num_stages=4),
        # SM 7.5 Turing fallback
        triton.Config({"BM": 128, "BK": 64, "GROUP_M": 4}, num_warps=4, num_stages=2),
        triton.Config({"BM": 64, "BK": 64, "GROUP_M": 4}, num_warps=4, num_stages=2),
    ]

    _V5_BK64X2_MATMUL_CONFIGS = [
        triton.Config({"BM": 128, "BN": 256, "GROUP_M": 8}, num_warps=8, num_stages=3),
        triton.Config({"BM": 128, "BN": 256, "GROUP_M": 8}, num_warps=8, num_stages=4),
        triton.Config({"BM": 256, "BN": 128, "GROUP_M": 8}, num_warps=8, num_stages=3),
        triton.Config({"BM": 256, "BN": 128, "GROUP_M": 8}, num_warps=8, num_stages=4),
        triton.Config({"BM": 128, "BN": 128, "GROUP_M": 8}, num_warps=8, num_stages=3),
        triton.Config({"BM": 128, "BN": 128, "GROUP_M": 8}, num_warps=4, num_stages=4),
        triton.Config({"BM": 128, "BN": 64, "GROUP_M": 8}, num_warps=4, num_stages=4),
        triton.Config({"BM": 64, "BN": 128, "GROUP_M": 8}, num_warps=4, num_stages=4),
        # SM 7.5 Turing fallback
        triton.Config({"BM": 128, "BN": 128, "GROUP_M": 4}, num_warps=4, num_stages=2),
        triton.Config({"BM": 64, "BN": 64, "GROUP_M": 4}, num_warps=4, num_stages=2),
    ]

    _V5_BN128_BK64X2_CONFIGS = [
        triton.Config({"BM": 256, "GROUP_M": 8}, num_warps=8, num_stages=3),
        triton.Config({"BM": 256, "GROUP_M": 8}, num_warps=8, num_stages=4),
        triton.Config({"BM": 128, "GROUP_M": 8}, num_warps=8, num_stages=3),
        triton.Config({"BM": 128, "GROUP_M": 8}, num_warps=4, num_stages=4),
        triton.Config({"BM": 128, "GROUP_M": 8}, num_warps=8, num_stages=4),
        triton.Config({"BM": 64, "GROUP_M": 8}, num_warps=4, num_stages=4),
        # SM 7.5 Turing fallback
        triton.Config({"BM": 128, "GROUP_M": 4}, num_warps=4, num_stages=2),
        triton.Config({"BM": 64, "GROUP_M": 4}, num_warps=4, num_stages=2),
    ]

    # -------------------------------------------------------------------------
    # 1A. Fused c_fc INT8 GEMM + Exact GELU + Group-128 INT8 Quant (+ 1-Byte fc_out)
    # -------------------------------------------------------------------------
    @triton.autotune(
        configs=_V5_BN128_INT8_CONFIGS,
        key=["M_BUCKET", "N", "K"],
        prune_configs_by={"early_config_prune": _prune_v5_configs},
    )
    @triton.jit
    def _fused_cfc_gelu_g128_int8_kernel(
        A_ptr,
        B_ptr,
        SA_ptr,
        SB_ptr,
        Bias_ptr,
        Q_out_ptr,
        S_out_ptr,
        Fc_saved_ptr,
        M,
        N,
        K,
        M_BUCKET,
        sa_m,
        sb_n,
        sq_m,
        sq_n,
        ss_m,
        ss_g,
        sfc_m,
        sfc_n,
        HAS_BIAS: tl.constexpr,
        SAVE_FC_KIND: tl.constexpr,  # 0=none, 1=fp8, 2=int8_fixed (scale 1/16)
        EVEN_K: tl.constexpr,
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
        rn_s = tl.where(n_mask, rn, 0)

        a_ptrs = A_ptr + (rm_s[:, None] * sa_m + rk[None, :])
        b_ptrs = B_ptr + (rn_s[None, :] * sb_n + rk[:, None])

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
        h = acc.to(tl.float32) * (sa * sb)
        if HAS_BIAS:
            h = h + tl.load(Bias_ptr + rn, mask=n_mask, other=0.0).to(tl.float32)[None, :]

        if SAVE_FC_KIND == 1:
            h_f8 = tl.clamp(h, -448.0, 448.0).to(tl.float8e4nv)
            tl.store(
                Fc_saved_ptr + rm[:, None].to(tl.int64) * sfc_m + rn[None, :].to(tl.int64) * sfc_n,
                h_f8,
                mask=m_mask[:, None] & n_mask[None, :],
            )
        elif SAVE_FC_KIND == 2:
            h_i8 = tl.clamp(libdevice.rint(tl.clamp(h, -7.9375, 7.9375) * 16.0), -127.0, 127.0).to(tl.int8)
            tl.store(
                Fc_saved_ptr + rm[:, None].to(tl.int64) * sfc_m + rn[None, :].to(tl.int64) * sfc_n,
                h_i8,
                mask=m_mask[:, None] & n_mask[None, :],
            )

        g = 0.5 * h * (1.0 + tl.math.erf(h * 0.7071067811865476))
        amax = tl.max(tl.where(n_mask[None, :], tl.abs(g), 0.0), axis=1)
        s_tile = tl.maximum(amax * (1.0 / 127.0), 1e-8)
        inv_s = 1.0 / s_tile
        q_tile = tl.clamp(libdevice.rint(g * inv_s[:, None]), -127.0, 127.0).to(tl.int8)

        tl.store(
            Q_out_ptr + rm[:, None].to(tl.int64) * sq_m + rn[None, :].to(tl.int64) * sq_n,
            q_tile,
            mask=m_mask[:, None] & n_mask[None, :],
        )
        tl.store(S_out_ptr + rm.to(tl.int64) * ss_m + pid_n.to(tl.int64) * ss_g, s_tile, mask=m_mask)

    # -------------------------------------------------------------------------
    # 1B. Group-128 INT8 GEMM (NT & Zero-W^T NN Adjoint, BK=64x2 or BK=128 per Group)
    # -------------------------------------------------------------------------
    @triton.autotune(
        configs=_V5_G128_INT8_MATMUL_CONFIGS,
        key=["M_BUCKET", "N", "K", "ADJOINT"],
        prune_configs_by={"early_config_prune": _prune_v5_configs},
    )
    @triton.jit
    def _fused_g128_int8_matmul_kernel(
        A_ptr,
        B_ptr,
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
        sb_n,
        sb_k,
        ssa_m,
        ssa_g,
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
        ADJOINT: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        HAS_RES: tl.constexpr,
        HAS_GATE: tl.constexpr,
        OUT_BHTD: tl.constexpr,
        EVEN_K: tl.constexpr,
        EVEN_N: tl.constexpr,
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

        a_ptrs = A_ptr + (rm_s[:, None] * sa_m + rk[None, :])
        if ADJOINT:
            if EVEN_N:
                rn_s = tl.max_contiguous(tl.multiple_of(rn, BN), BN)
                b_ptrs = B_ptr + (rk[:, None] * sb_k + rn_s[None, :])
            else:
                b_ptrs = B_ptr + (rk[:, None] * sb_k + rn[None, :])
        else:
            rn_s = tl.where(n_mask, rn, 0)
            b_ptrs = B_ptr + (rn_s[None, :] * sb_n + rk[:, None])

        sa_base = SA_ptr + rm_s * ssa_m
        acc_f32 = tl.zeros((BM, BN), dtype=tl.float32)

        if BK == 128:
            if EVEN_K:
                for g in range(0, K // 128):
                    a = tl.load(a_ptrs)
                    if ADJOINT and not EVEN_N:
                        b = tl.load(b_ptrs, mask=n_mask[None, :], other=0)
                    else:
                        b = tl.load(b_ptrs)
                    dot = tl.dot(a, b, out_dtype=tl.int32)
                    sa_g = tl.load(sa_base + g * ssa_g).to(tl.float32)
                    acc_f32 += dot.to(tl.float32) * sa_g[:, None]
                    a_ptrs += 128
                    if ADJOINT:
                        b_ptrs += 128 * sb_k
                    else:
                        b_ptrs += 128
            else:
                for g in range(0, tl.cdiv(K, 128)):
                    k_mask = (g * 128 + rk) < K
                    a = tl.load(a_ptrs, mask=k_mask[None, :], other=0)
                    if ADJOINT:
                        b = tl.load(b_ptrs, mask=k_mask[:, None] & n_mask[None, :], other=0)
                    else:
                        b = tl.load(b_ptrs, mask=k_mask[:, None], other=0)
                    dot = tl.dot(a, b, out_dtype=tl.int32)
                    sa_g = tl.load(sa_base + g * ssa_g).to(tl.float32)
                    acc_f32 += dot.to(tl.float32) * sa_g[:, None]
                    a_ptrs += 128
                    if ADJOINT:
                        b_ptrs += 128 * sb_k
                    else:
                        b_ptrs += 128
        else:
            if EVEN_K:
                for g in range(0, K // 128):
                    a0 = tl.load(a_ptrs)
                    if ADJOINT and not EVEN_N:
                        b0 = tl.load(b_ptrs, mask=n_mask[None, :], other=0)
                    else:
                        b0 = tl.load(b_ptrs)
                    dot = tl.dot(a0, b0, out_dtype=tl.int32)
                    a_ptrs += 64
                    if ADJOINT:
                        b_ptrs += 64 * sb_k
                    else:
                        b_ptrs += 64

                    a1 = tl.load(a_ptrs)
                    if ADJOINT and not EVEN_N:
                        b1 = tl.load(b_ptrs, mask=n_mask[None, :], other=0)
                    else:
                        b1 = tl.load(b_ptrs)
                    dot = tl.dot(a1, b1, acc=dot, out_dtype=tl.int32)
                    sa_g = tl.load(sa_base + g * ssa_g).to(tl.float32)
                    acc_f32 += dot.to(tl.float32) * sa_g[:, None]
                    a_ptrs += 64
                    if ADJOINT:
                        b_ptrs += 64 * sb_k
                    else:
                        b_ptrs += 64
            else:
                for g in range(0, tl.cdiv(K, 128)):
                    k0_mask = (g * 128 + rk) < K
                    a0 = tl.load(a_ptrs, mask=k0_mask[None, :], other=0)
                    if ADJOINT:
                        b0 = tl.load(b_ptrs, mask=k0_mask[:, None] & n_mask[None, :], other=0)
                    else:
                        b0 = tl.load(b_ptrs, mask=k0_mask[:, None], other=0)
                    dot = tl.dot(a0, b0, out_dtype=tl.int32)
                    a_ptrs += 64
                    if ADJOINT:
                        b_ptrs += 64 * sb_k
                    else:
                        b_ptrs += 64

                    k1_mask = (g * 128 + 64 + rk) < K
                    a1 = tl.load(a_ptrs, mask=k1_mask[None, :], other=0)
                    if ADJOINT:
                        b1 = tl.load(b_ptrs, mask=k1_mask[:, None] & n_mask[None, :], other=0)
                    else:
                        b1 = tl.load(b_ptrs, mask=k1_mask[:, None], other=0)
                    dot = tl.dot(a1, b1, acc=dot, out_dtype=tl.int32)
                    sa_g = tl.load(sa_base + g * ssa_g).to(tl.float32)
                    acc_f32 += dot.to(tl.float32) * sa_g[:, None]
                    a_ptrs += 64
                    if ADJOINT:
                        b_ptrs += 64 * sb_k
                    else:
                        b_ptrs += 64

        if ADJOINT:
            y = acc_f32
        else:
            sb = tl.load(SB_ptr + rn, mask=n_mask, other=0.0).to(tl.float32)[None, :]
            y = acc_f32 * sb
        if HAS_BIAS:
            y = y + tl.load(Bias_ptr + rn, mask=n_mask, other=0.0).to(tl.float32)[None, :]
        if HAS_GATE:
            b_idx = (rm // T).to(tl.int64)
            t_idx = (rm % T).to(tl.int64)
            gate = tl.load(
                Gate_ptr + b_idx[:, None] * sg_b + t_idx[:, None] * sg_t + rn[None, :].to(tl.int64),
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

    # -------------------------------------------------------------------------
    # 1C. Fused mlp.c_proj Backward INT8 GEMM + Exact GELU' + Group-128 INT8 Quant
    #     Supports BOTH Rowwise (G128_IN=False) and Group-128 (G128_IN=True) inputs,
    #     BOTH Standard NT and Zero-W^T NN Adjoint, and BOTH fp8 & int8_fixed fc_out!
    # -------------------------------------------------------------------------
    @triton.autotune(
        configs=_V5_BN128_INT8_BWD_CONFIGS,
        key=["M_BUCKET", "N", "K", "ADJOINT", "G128_IN"],
        prune_configs_by={"early_config_prune": _prune_v5_configs},
    )
    @triton.jit
    def _fused_cproj_bwd_gelu_bwd_g128_int8_kernel(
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
        ssa_m,
        ssa_g,
        sfc_m,
        sfc_n,
        sq_m,
        sq_n,
        ss_m,
        ss_g,
        ADJOINT: tl.constexpr,
        G128_IN: tl.constexpr,
        FC_OUT_KIND: tl.constexpr,  # 0=fp8 (or float/bf16), 1=int8_fixed (scale 1/16)
        HAS_W_SCALE_NEXT: tl.constexpr,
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

        a_ptrs = A_ptr + (rm_s[:, None] * sa_m + rk[None, :])
        if ADJOINT:
            if EVEN_N:
                rn_s = tl.max_contiguous(tl.multiple_of(rn, BN), BN)
                b_ptrs = B_ptr + (rk[:, None] * sb_k + rn_s[None, :])
            else:
                b_ptrs = B_ptr + (rk[:, None] * sb_k + rn[None, :])
        else:
            rn_s = tl.where(n_mask, rn, 0)
            b_ptrs = B_ptr + (rn_s[None, :] * sb_n + rk[:, None])

        if G128_IN:
            sa_base = SA_ptr + rm_s * ssa_m
            acc_f32 = tl.zeros((BM, BN), dtype=tl.float32)
            if BK == 128:
                if EVEN_K:
                    for g in range(0, K // 128):
                        a = tl.load(a_ptrs)
                        if ADJOINT and not EVEN_N:
                            b = tl.load(b_ptrs, mask=n_mask[None, :], other=0)
                        else:
                            b = tl.load(b_ptrs)
                        dot = tl.dot(a, b, out_dtype=tl.int32)
                        sa_g = tl.load(sa_base + g * ssa_g).to(tl.float32)
                        acc_f32 += dot.to(tl.float32) * sa_g[:, None]
                        a_ptrs += 128
                        if ADJOINT:
                            b_ptrs += 128 * sb_k
                        else:
                            b_ptrs += 128
                else:
                    for g in range(0, tl.cdiv(K, 128)):
                        k_mask = (g * 128 + rk) < K
                        a = tl.load(a_ptrs, mask=k_mask[None, :], other=0)
                        if ADJOINT:
                            b = tl.load(b_ptrs, mask=k_mask[:, None] & n_mask[None, :], other=0)
                        else:
                            b = tl.load(b_ptrs, mask=k_mask[:, None], other=0)
                        dot = tl.dot(a, b, out_dtype=tl.int32)
                        sa_g = tl.load(sa_base + g * ssa_g).to(tl.float32)
                        acc_f32 += dot.to(tl.float32) * sa_g[:, None]
                        a_ptrs += 128
                        if ADJOINT:
                            b_ptrs += 128 * sb_k
                        else:
                            b_ptrs += 128
            else:
                if EVEN_K:
                    for g in range(0, K // 128):
                        a0 = tl.load(a_ptrs)
                        if ADJOINT and not EVEN_N:
                            b0 = tl.load(b_ptrs, mask=n_mask[None, :], other=0)
                        else:
                            b0 = tl.load(b_ptrs)
                        dot = tl.dot(a0, b0, out_dtype=tl.int32)
                        a_ptrs += 64
                        if ADJOINT:
                            b_ptrs += 64 * sb_k
                        else:
                            b_ptrs += 64

                        a1 = tl.load(a_ptrs)
                        if ADJOINT and not EVEN_N:
                            b1 = tl.load(b_ptrs, mask=n_mask[None, :], other=0)
                        else:
                            b1 = tl.load(b_ptrs)
                        dot = tl.dot(a1, b1, acc=dot, out_dtype=tl.int32)
                        sa_g = tl.load(sa_base + g * ssa_g).to(tl.float32)
                        acc_f32 += dot.to(tl.float32) * sa_g[:, None]
                        a_ptrs += 64
                        if ADJOINT:
                            b_ptrs += 64 * sb_k
                        else:
                            b_ptrs += 64
                else:
                    for g in range(0, tl.cdiv(K, 128)):
                        k0_mask = (g * 128 + rk) < K
                        a0 = tl.load(a_ptrs, mask=k0_mask[None, :], other=0)
                        if ADJOINT:
                            b0 = tl.load(b_ptrs, mask=k0_mask[:, None] & n_mask[None, :], other=0)
                        else:
                            b0 = tl.load(b_ptrs, mask=k0_mask[:, None], other=0)
                        dot = tl.dot(a0, b0, out_dtype=tl.int32)
                        a_ptrs += 64
                        if ADJOINT:
                            b_ptrs += 64 * sb_k
                        else:
                            b_ptrs += 64

                        k1_mask = (g * 128 + 64 + rk) < K
                        a1 = tl.load(a_ptrs, mask=k1_mask[None, :], other=0)
                        if ADJOINT:
                            b1 = tl.load(b_ptrs, mask=k1_mask[:, None] & n_mask[None, :], other=0)
                        else:
                            b1 = tl.load(b_ptrs, mask=k1_mask[:, None], other=0)
                        dot = tl.dot(a1, b1, acc=dot, out_dtype=tl.int32)
                        sa_g = tl.load(sa_base + g * ssa_g).to(tl.float32)
                        acc_f32 += dot.to(tl.float32) * sa_g[:, None]
                        a_ptrs += 64
                        if ADJOINT:
                            b_ptrs += 64 * sb_k
                        else:
                            b_ptrs += 64
            if ADJOINT:
                d_gelu = acc_f32
            else:
                sb = tl.load(SB_ptr + rn, mask=n_mask, other=0.0).to(tl.float32)[None, :]
                d_gelu = acc_f32 * sb
        else:
            acc_i32 = tl.zeros((BM, BN), dtype=tl.int32)
            if EVEN_K:
                for _ in range(0, K // BK):
                    a = tl.load(a_ptrs)
                    if ADJOINT and not EVEN_N:
                        b = tl.load(b_ptrs, mask=n_mask[None, :], other=0)
                    else:
                        b = tl.load(b_ptrs)
                    acc_i32 = tl.dot(a, b, acc=acc_i32, out_dtype=tl.int32)
                    a_ptrs += BK
                    if ADJOINT:
                        b_ptrs += BK * sb_k
                    else:
                        b_ptrs += BK
            else:
                for kb in range(0, tl.cdiv(K, BK)):
                    k_mask = (kb * BK + rk) < K
                    a = tl.load(a_ptrs, mask=k_mask[None, :], other=0)
                    if ADJOINT:
                        b = tl.load(b_ptrs, mask=k_mask[:, None] & n_mask[None, :], other=0)
                    else:
                        b = tl.load(b_ptrs, mask=k_mask[:, None], other=0)
                    acc_i32 = tl.dot(a, b, acc=acc_i32, out_dtype=tl.int32)
                    a_ptrs += BK
                    if ADJOINT:
                        b_ptrs += BK * sb_k
                    else:
                        b_ptrs += BK
            sa = tl.load(SA_ptr + rm, mask=m_mask, other=0.0).to(tl.float32)[:, None]
            if ADJOINT:
                d_gelu = acc_i32.to(tl.float32) * sa
            else:
                sb = tl.load(SB_ptr + rn, mask=n_mask, other=0.0).to(tl.float32)[None, :]
                d_gelu = acc_i32.to(tl.float32) * (sa * sb)

        if FC_OUT_KIND == 1:
            x = (
                tl.load(
                    Fc_ptr + rm[:, None].to(tl.int64) * sfc_m + rn[None, :].to(tl.int64) * sfc_n,
                    mask=m_mask[:, None] & n_mask[None, :],
                    other=0,
                ).to(tl.float32)
                * 0.0625
            )
        else:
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
        s_tile = tl.maximum(amax * (1.0 / 127.0), 1e-8)
        inv_s = 1.0 / s_tile
        q_tile = tl.clamp(libdevice.rint(dfc * inv_s[:, None]), -127.0, 127.0).to(tl.int8)

        tl.store(
            Q_out_ptr + rm[:, None].to(tl.int64) * sq_m + rn[None, :].to(tl.int64) * sq_n,
            q_tile,
            mask=m_mask[:, None] & n_mask[None, :],
        )
        tl.store(S_out_ptr + rm.to(tl.int64) * ss_m + pid_n.to(tl.int64) * ss_g, s_tile, mask=m_mask)

    # -------------------------------------------------------------------------
    # 1D. Fast Coalesced BF16/FP16/FP32 -> Group-128 INT8 Quant (+ gate, w_scale)
    # -------------------------------------------------------------------------
    @triton.jit
    def _fused_row_to_g128_int8_quant_kernel(
        X_ptr,
        Gate_ptr,
        WS_ptr,
        Q_ptr,
        S_ptr,
        M,
        K,
        T,
        sx_m,
        sg_b,
        sg_t,
        sq_m,
        ss_m,
        ss_g,
        HAS_GATE: tl.constexpr,
        HAS_W_SCALE: tl.constexpr,
        BM: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_g = tl.program_id(1)
        rm = pid_m * BM + tl.arange(0, BM)
        rk = pid_g * 128 + tl.arange(0, 128)
        m_mask = rm < M
        k_mask = rk < K
        mask = m_mask[:, None] & k_mask[None, :]

        y = tl.load(X_ptr + rm[:, None].to(tl.int64) * sx_m + rk[None, :], mask=mask, other=0.0).to(tl.float32)
        if HAS_GATE:
            b_idx = (rm // T).to(tl.int64)
            t_idx = (rm % T).to(tl.int64)
            g = tl.load(
                Gate_ptr + b_idx[:, None] * sg_b + t_idx[:, None] * sg_t + rk[None, :].to(tl.int64),
                mask=mask,
                other=1.0,
            ).to(tl.float32)
            y = y * g
        if HAS_W_SCALE:
            ws = tl.load(WS_ptr + rk, mask=k_mask, other=1.0).to(tl.float32)
            y = y * ws[None, :]

        amax = tl.max(tl.where(k_mask[None, :], tl.abs(y), 0.0), axis=1)
        s_tile = tl.maximum(amax * (1.0 / 127.0), 1e-8)
        inv_s = 1.0 / s_tile
        q_tile = tl.clamp(libdevice.rint(y * inv_s[:, None]), -127.0, 127.0).to(tl.int8)

        tl.store(Q_ptr + rm[:, None].to(tl.int64) * sq_m + rk[None, :], q_tile, mask=mask)
        tl.store(S_ptr + rm.to(tl.int64) * ss_m + pid_g.to(tl.int64) * ss_g, s_tile, mask=m_mask)

    # -------------------------------------------------------------------------
    # 2A. Fast Vectorized Bias + Gate + Residual + BHTD Epilogue (for cuBLASLt FP8)
    # -------------------------------------------------------------------------
    @triton.jit
    def _fused_epilogue_res_gate_bhtd_kernel(
        Y_ptr,
        Bias_ptr,
        Res_ptr,
        Gate_ptr,
        Out_ptr,
        M,
        N,
        T,
        sy_m,
        sr_m,
        sr_n,
        sg_b,
        sg_t,
        so_m,
        so_n,
        so_b,
        so_h,
        so_t,
        D_out: tl.constexpr,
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

        y = tl.load(Y_ptr + rm[:, None] * sy_m + rn[None, :], mask=mask, other=0.0).to(tl.float32)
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
            r = tl.load(Res_ptr + rm[:, None] * sr_m + rn[None, :] * sr_n, mask=mask, other=0.0).to(tl.float32)
            y = r + y

        if OUT_BHTD:
            b_idx = rm // T
            t_idx = rm % T
            h_idx = rn // D_out
            d_idx = rn % D_out
            o_ptrs = Out_ptr + b_idx[:, None] * so_b + h_idx[None, :] * so_h + t_idx[:, None] * so_t + d_idx[None, :]
            tl.store(o_ptrs, y.to(Out_ptr.type.element_ty), mask=mask)
        else:
            tl.store(Out_ptr + rm[:, None] * so_m + rn[None, :] * so_n, y.to(Out_ptr.type.element_ty), mask=mask)

    # -------------------------------------------------------------------------
    # 2B. SM89 FP8 K_PROMOTE=128 GEMM (Rowwise & Group-128, NT & Zero-W^T Adjoint)
    # -------------------------------------------------------------------------
    @triton.autotune(
        configs=_V5_BK64X2_MATMUL_CONFIGS,
        key=["M_BUCKET", "N", "K", "ADJOINT", "G128_IN", "USE_F16_ACC"],
        prune_configs_by={"early_config_prune": _prune_v5_configs},
    )
    @triton.jit
    def _fused_fp8_kp128_matmul_kernel(
        A_ptr,
        B_ptr,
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
        sb_n,
        sb_k,
        ssa_m,
        ssa_g,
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
        ADJOINT: tl.constexpr,
        G128_IN: tl.constexpr,
        USE_F16_ACC: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        HAS_RES: tl.constexpr,
        HAS_GATE: tl.constexpr,
        OUT_BHTD: tl.constexpr,
        EVEN_K: tl.constexpr,
        EVEN_N: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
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
        rk = tl.max_contiguous(tl.multiple_of(tl.arange(0, 64), 64), 64)
        m_mask = rm < M
        n_mask = rn < N
        rm_s = tl.where(m_mask, rm, 0)

        a_ptrs = A_ptr + (rm_s[:, None] * sa_m + rk[None, :])
        if ADJOINT:
            if EVEN_N:
                rn_s = tl.max_contiguous(tl.multiple_of(rn, BN), BN)
                b_ptrs = B_ptr + (rk[:, None] * sb_k + rn_s[None, :])
            else:
                b_ptrs = B_ptr + (rk[:, None] * sb_k + rn[None, :])
        else:
            rn_s = tl.where(n_mask, rn, 0)
            b_ptrs = B_ptr + (rn_s[None, :] * sb_n + rk[:, None])

        sa_base = SA_ptr + rm_s * ssa_m
        acc_f32 = tl.zeros((BM, BN), dtype=tl.float32)

        if EVEN_K:
            for g in range(0, K // 128):
                a0 = tl.load(a_ptrs)
                if ADJOINT and not EVEN_N:
                    b0 = tl.load(b_ptrs, mask=n_mask[None, :], other=0.0)
                else:
                    b0 = tl.load(b_ptrs)
                if USE_F16_ACC:
                    dot_f16 = tl.dot(a0, b0, out_dtype=tl.float16)
                elif G128_IN:
                    dot_f32 = tl.dot(a0, b0, out_dtype=tl.float32)
                else:
                    acc_f32 = tl.dot(a0, b0, acc=acc_f32, out_dtype=tl.float32)
                a_ptrs += 64
                if ADJOINT:
                    b_ptrs += 64 * sb_k
                else:
                    b_ptrs += 64

                a1 = tl.load(a_ptrs)
                if ADJOINT and not EVEN_N:
                    b1 = tl.load(b_ptrs, mask=n_mask[None, :], other=0.0)
                else:
                    b1 = tl.load(b_ptrs)
                if USE_F16_ACC:
                    dot_f16 = tl.dot(a1, b1, acc=dot_f16, out_dtype=tl.float16)
                    if G128_IN:
                        sa_g = tl.load(sa_base + g * ssa_g).to(tl.float32)
                        acc_f32 += dot_f16.to(tl.float32) * sa_g[:, None]
                    else:
                        acc_f32 += dot_f16.to(tl.float32)
                elif G128_IN:
                    dot_f32 = tl.dot(a1, b1, acc=dot_f32, out_dtype=tl.float32)
                    sa_g = tl.load(sa_base + g * ssa_g).to(tl.float32)
                    acc_f32 += dot_f32 * sa_g[:, None]
                else:
                    acc_f32 = tl.dot(a1, b1, acc=acc_f32, out_dtype=tl.float32)
                a_ptrs += 64
                if ADJOINT:
                    b_ptrs += 64 * sb_k
                else:
                    b_ptrs += 64
        else:
            for g in range(0, tl.cdiv(K, 128)):
                k0_mask = (g * 128 + rk) < K
                a0 = tl.load(a_ptrs, mask=k0_mask[None, :], other=0.0)
                if ADJOINT:
                    b0 = tl.load(b_ptrs, mask=k0_mask[:, None] & n_mask[None, :], other=0.0)
                else:
                    b0 = tl.load(b_ptrs, mask=k0_mask[:, None], other=0.0)
                if USE_F16_ACC:
                    dot_f16 = tl.dot(a0, b0, out_dtype=tl.float16)
                elif G128_IN:
                    dot_f32 = tl.dot(a0, b0, out_dtype=tl.float32)
                else:
                    acc_f32 = tl.dot(a0, b0, acc=acc_f32, out_dtype=tl.float32)
                a_ptrs += 64
                if ADJOINT:
                    b_ptrs += 64 * sb_k
                else:
                    b_ptrs += 64

                k1_mask = (g * 128 + 64 + rk) < K
                a1 = tl.load(a_ptrs, mask=k1_mask[None, :], other=0.0)
                if ADJOINT:
                    b1 = tl.load(b_ptrs, mask=k1_mask[:, None] & n_mask[None, :], other=0.0)
                else:
                    b1 = tl.load(b_ptrs, mask=k1_mask[:, None], other=0.0)
                if USE_F16_ACC:
                    dot_f16 = tl.dot(a1, b1, acc=dot_f16, out_dtype=tl.float16)
                    if G128_IN:
                        sa_g = tl.load(sa_base + g * ssa_g).to(tl.float32)
                        acc_f32 += dot_f16.to(tl.float32) * sa_g[:, None]
                    else:
                        acc_f32 += dot_f16.to(tl.float32)
                elif G128_IN:
                    dot_f32 = tl.dot(a1, b1, acc=dot_f32, out_dtype=tl.float32)
                    sa_g = tl.load(sa_base + g * ssa_g).to(tl.float32)
                    acc_f32 += dot_f32 * sa_g[:, None]
                else:
                    acc_f32 = tl.dot(a1, b1, acc=acc_f32, out_dtype=tl.float32)
                a_ptrs += 64
                if ADJOINT:
                    b_ptrs += 64 * sb_k
                else:
                    b_ptrs += 64

        if G128_IN:
            if ADJOINT:
                y = acc_f32
            else:
                sb = tl.load(SB_ptr + rn, mask=n_mask, other=0.0).to(tl.float32)[None, :]
                y = acc_f32 * sb
        else:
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
            gate = tl.load(
                Gate_ptr + b_idx[:, None] * sg_b + t_idx[:, None] * sg_t + rn[None, :].to(tl.int64),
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

    # -------------------------------------------------------------------------
    # 2C. Fused FP8 c_fc + Exact GELU + Group-128 FP8 Quant (K_PROMOTE=128, qmax=224)
    # -------------------------------------------------------------------------
    @triton.autotune(
        configs=_V5_BN128_BK64X2_CONFIGS,
        key=["M_BUCKET", "N", "K", "USE_F16_ACC"],
        prune_configs_by={"early_config_prune": _prune_v5_configs},
    )
    @triton.jit
    def _fused_cfc_gelu_g128_fp8_v5_kernel(
        A_ptr,
        B_ptr,
        SA_ptr,
        SB_ptr,
        Bias_ptr,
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
        ss_m,
        ss_g,
        sfc_m,
        sfc_n,
        QMAX: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        SAVE_FP8: tl.constexpr,
        USE_F16_ACC: tl.constexpr,
        EVEN_K: tl.constexpr,
        BM: tl.constexpr,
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
        rk = tl.max_contiguous(tl.multiple_of(tl.arange(0, 64), 64), 64)
        m_mask = rm < M
        n_mask = rn < N
        rm_s = tl.where(m_mask, rm, 0)
        rn_s = tl.where(n_mask, rn, 0)

        a_ptrs = A_ptr + (rm_s[:, None] * sa_m + rk[None, :])
        b_ptrs = B_ptr + (rn_s[None, :] * sb_n + rk[:, None])

        acc_f32 = tl.zeros((BM, BN), dtype=tl.float32)
        if EVEN_K:
            for _ in range(0, K // 128):
                a0 = tl.load(a_ptrs)
                b0 = tl.load(b_ptrs)
                if USE_F16_ACC:
                    dot_f16 = tl.dot(a0, b0, out_dtype=tl.float16)
                else:
                    acc_f32 = tl.dot(a0, b0, acc=acc_f32, out_dtype=tl.float32)
                a_ptrs += 64
                b_ptrs += 64

                a1 = tl.load(a_ptrs)
                b1 = tl.load(b_ptrs)
                if USE_F16_ACC:
                    dot_f16 = tl.dot(a1, b1, acc=dot_f16, out_dtype=tl.float16)
                    acc_f32 += dot_f16.to(tl.float32)
                else:
                    acc_f32 = tl.dot(a1, b1, acc=acc_f32, out_dtype=tl.float32)
                a_ptrs += 64
                b_ptrs += 64
        else:
            for g in range(0, tl.cdiv(K, 128)):
                k0_mask = (g * 128 + rk) < K
                a0 = tl.load(a_ptrs, mask=k0_mask[None, :], other=0.0)
                b0 = tl.load(b_ptrs, mask=k0_mask[:, None], other=0.0)
                if USE_F16_ACC:
                    dot_f16 = tl.dot(a0, b0, out_dtype=tl.float16)
                else:
                    acc_f32 = tl.dot(a0, b0, acc=acc_f32, out_dtype=tl.float32)
                a_ptrs += 64
                b_ptrs += 64

                k1_mask = (g * 128 + 64 + rk) < K
                a1 = tl.load(a_ptrs, mask=k1_mask[None, :], other=0.0)
                b1 = tl.load(b_ptrs, mask=k1_mask[:, None], other=0.0)
                if USE_F16_ACC:
                    dot_f16 = tl.dot(a1, b1, acc=dot_f16, out_dtype=tl.float16)
                    acc_f32 += dot_f16.to(tl.float32)
                else:
                    acc_f32 = tl.dot(a1, b1, acc=acc_f32, out_dtype=tl.float32)
                a_ptrs += 64
                b_ptrs += 64

        sa = tl.load(SA_ptr + rm, mask=m_mask, other=0.0).to(tl.float32)[:, None]
        sb = tl.load(SB_ptr + rn, mask=n_mask, other=0.0).to(tl.float32)[None, :]
        h = acc_f32 * (sa * sb)
        if HAS_BIAS:
            h = h + tl.load(Bias_ptr + rn, mask=n_mask, other=0.0).to(tl.float32)[None, :]

        if SAVE_FP8:
            h_f8 = tl.clamp(h, -448.0, 448.0).to(tl.float8e4nv)
            tl.store(
                Fc_fp8_ptr + rm[:, None].to(tl.int64) * sfc_m + rn[None, :].to(tl.int64) * sfc_n,
                h_f8,
                mask=m_mask[:, None] & n_mask[None, :],
            )

        g = 0.5 * h * (1.0 + tl.math.erf(h * 0.7071067811865476))
        amax = tl.max(tl.where(n_mask[None, :], tl.abs(g), 0.0), axis=1)
        s_tile = tl.maximum(amax * (1.0 / QMAX), 1e-12)
        q_tile = tl.clamp(g / s_tile[:, None], -QMAX, QMAX).to(tl.float8e4nv)

        tl.store(
            Q_out_ptr + rm[:, None].to(tl.int64) * sq_m + rn[None, :].to(tl.int64) * sq_n,
            q_tile,
            mask=m_mask[:, None] & n_mask[None, :],
        )
        tl.store(S_out_ptr + rm.to(tl.int64) * ss_m + pid_n.to(tl.int64) * ss_g, s_tile, mask=m_mask)

    # -------------------------------------------------------------------------
    # 2D. Fused FP8 mlp.c_proj Bwd + Exact GELU' + Group-128 FP8 Quant (K_PROMOTE=128)
    # -------------------------------------------------------------------------
    @triton.autotune(
        configs=_V5_BN128_BK64X2_CONFIGS,
        key=["M_BUCKET", "N", "K", "ADJOINT", "G128_IN", "USE_F16_ACC"],
        prune_configs_by={"early_config_prune": _prune_v5_configs},
    )
    @triton.jit
    def _fused_cproj_bwd_gelu_bwd_g128_fp8_v5_kernel(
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
        ssa_m,
        ssa_g,
        sfc_m,
        sfc_n,
        sq_m,
        sq_n,
        ss_m,
        ss_g,
        QMAX: tl.constexpr,
        ADJOINT: tl.constexpr,
        G128_IN: tl.constexpr,
        HAS_W_SCALE_NEXT: tl.constexpr,
        USE_F16_ACC: tl.constexpr,
        EVEN_K: tl.constexpr,
        EVEN_N: tl.constexpr,
        BM: tl.constexpr,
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
        rk = tl.max_contiguous(tl.multiple_of(tl.arange(0, 64), 64), 64)
        m_mask = rm < M
        n_mask = rn < N
        rm_s = tl.where(m_mask, rm, 0)

        a_ptrs = A_ptr + (rm_s[:, None] * sa_m + rk[None, :])
        if ADJOINT:
            if EVEN_N:
                rn_s = tl.max_contiguous(tl.multiple_of(rn, BN), BN)
                b_ptrs = B_ptr + (rk[:, None] * sb_k + rn_s[None, :])
            else:
                b_ptrs = B_ptr + (rk[:, None] * sb_k + rn[None, :])
        else:
            rn_s = tl.where(n_mask, rn, 0)
            b_ptrs = B_ptr + (rn_s[None, :] * sb_n + rk[:, None])

        sa_base = SA_ptr + rm_s * ssa_m
        acc_f32 = tl.zeros((BM, BN), dtype=tl.float32)

        if EVEN_K:
            for g in range(0, K // 128):
                a0 = tl.load(a_ptrs)
                if ADJOINT and not EVEN_N:
                    b0 = tl.load(b_ptrs, mask=n_mask[None, :], other=0.0)
                else:
                    b0 = tl.load(b_ptrs)
                if USE_F16_ACC:
                    dot_f16 = tl.dot(a0, b0, out_dtype=tl.float16)
                elif G128_IN:
                    dot_f32 = tl.dot(a0, b0, out_dtype=tl.float32)
                else:
                    acc_f32 = tl.dot(a0, b0, acc=acc_f32, out_dtype=tl.float32)
                a_ptrs += 64
                if ADJOINT:
                    b_ptrs += 64 * sb_k
                else:
                    b_ptrs += 64

                a1 = tl.load(a_ptrs)
                if ADJOINT and not EVEN_N:
                    b1 = tl.load(b_ptrs, mask=n_mask[None, :], other=0.0)
                else:
                    b1 = tl.load(b_ptrs)
                if USE_F16_ACC:
                    dot_f16 = tl.dot(a1, b1, acc=dot_f16, out_dtype=tl.float16)
                    if G128_IN:
                        sa_g = tl.load(sa_base + g * ssa_g).to(tl.float32)
                        acc_f32 += dot_f16.to(tl.float32) * sa_g[:, None]
                    else:
                        acc_f32 += dot_f16.to(tl.float32)
                elif G128_IN:
                    dot_f32 = tl.dot(a1, b1, acc=dot_f32, out_dtype=tl.float32)
                    sa_g = tl.load(sa_base + g * ssa_g).to(tl.float32)
                    acc_f32 += dot_f32 * sa_g[:, None]
                else:
                    acc_f32 = tl.dot(a1, b1, acc=acc_f32, out_dtype=tl.float32)
                a_ptrs += 64
                if ADJOINT:
                    b_ptrs += 64 * sb_k
                else:
                    b_ptrs += 64
        else:
            for g in range(0, tl.cdiv(K, 128)):
                k0_mask = (g * 128 + rk) < K
                a0 = tl.load(a_ptrs, mask=k0_mask[None, :], other=0.0)
                if ADJOINT:
                    b0 = tl.load(b_ptrs, mask=k0_mask[:, None] & n_mask[None, :], other=0.0)
                else:
                    b0 = tl.load(b_ptrs, mask=k0_mask[:, None], other=0.0)
                if USE_F16_ACC:
                    dot_f16 = tl.dot(a0, b0, out_dtype=tl.float16)
                elif G128_IN:
                    dot_f32 = tl.dot(a0, b0, out_dtype=tl.float32)
                else:
                    acc_f32 = tl.dot(a0, b0, acc=acc_f32, out_dtype=tl.float32)
                a_ptrs += 64
                if ADJOINT:
                    b_ptrs += 64 * sb_k
                else:
                    b_ptrs += 64

                k1_mask = (g * 128 + 64 + rk) < K
                a1 = tl.load(a_ptrs, mask=k1_mask[None, :], other=0.0)
                if ADJOINT:
                    b1 = tl.load(b_ptrs, mask=k1_mask[:, None] & n_mask[None, :], other=0.0)
                else:
                    b1 = tl.load(b_ptrs, mask=k1_mask[:, None], other=0.0)
                if USE_F16_ACC:
                    dot_f16 = tl.dot(a1, b1, acc=dot_f16, out_dtype=tl.float16)
                    if G128_IN:
                        sa_g = tl.load(sa_base + g * ssa_g).to(tl.float32)
                        acc_f32 += dot_f16.to(tl.float32) * sa_g[:, None]
                    else:
                        acc_f32 += dot_f16.to(tl.float32)
                elif G128_IN:
                    dot_f32 = tl.dot(a1, b1, acc=dot_f32, out_dtype=tl.float32)
                    sa_g = tl.load(sa_base + g * ssa_g).to(tl.float32)
                    acc_f32 += dot_f32 * sa_g[:, None]
                else:
                    acc_f32 = tl.dot(a1, b1, acc=acc_f32, out_dtype=tl.float32)
                a_ptrs += 64
                if ADJOINT:
                    b_ptrs += 64 * sb_k
                else:
                    b_ptrs += 64

        if G128_IN:
            if ADJOINT:
                d_gelu = acc_f32
            else:
                sb = tl.load(SB_ptr + rn, mask=n_mask, other=0.0).to(tl.float32)[None, :]
                d_gelu = acc_f32 * sb
        else:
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
        s_tile = tl.maximum(amax * (1.0 / QMAX), 1e-12)
        q_tile = tl.clamp(dfc / s_tile[:, None], -QMAX, QMAX).to(tl.float8e4nv)

        tl.store(
            Q_out_ptr + rm[:, None].to(tl.int64) * sq_m + rn[None, :].to(tl.int64) * sq_n,
            q_tile,
            mask=m_mask[:, None] & n_mask[None, :],
        )
        tl.store(S_out_ptr + rm.to(tl.int64) * ss_m + pid_n.to(tl.int64) * ss_g, s_tile, mask=m_mask)

    # -------------------------------------------------------------------------
    # 3A. Exact Per-Row Scale Kernels for Signed W4 and Native NVFP4
    # -------------------------------------------------------------------------
    @triton.jit
    def _w4_signed_row_scale_kernel(
        qw_ptr,
        ws_ptr,
        out_sc_ptr,
        N,
        K,
        sqw_n,
        sws_n,
        sws_g,
        INV_QMAX: tl.constexpr,
        MIN_SCALE: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = rn < N
        rk64 = tl.arange(0, 64)
        num_c = K // 128

        row_max = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for c in range(0, num_c):
            bp = tl.load(
                qw_ptr + rn[:, None] * sqw_n + (c * 64 + rk64)[None, :],
                mask=n_mask[:, None],
                other=0,
            )
            lo = tl.abs(((bp << 4) >> 4).to(tl.float32))
            hi = tl.abs((bp >> 4).to(tl.float32))
            if GROUP_SIZE == 64:
                s_lo = tl.abs(tl.load(ws_ptr + rn * sws_n + (2 * c) * sws_g, mask=n_mask, other=0.0).to(tl.float32))
                s_hi = tl.abs(tl.load(ws_ptr + rn * sws_n + (2 * c + 1) * sws_g, mask=n_mask, other=0.0).to(tl.float32))
            else:
                s_lo = tl.abs(tl.load(ws_ptr + rn * sws_n + c * sws_g, mask=n_mask, other=0.0).to(tl.float32))
                s_hi = s_lo
            m_lo = tl.max(lo, axis=1) * s_lo
            m_hi = tl.max(hi, axis=1) * s_hi
            row_max = tl.maximum(row_max, tl.maximum(m_lo, m_hi))

        row_sc = tl.maximum(row_max * INV_QMAX, MIN_SCALE)
        tl.store(out_sc_ptr + rn, row_sc, mask=n_mask)

    @triton.jit
    def _nvfp4_row_scale_kernel(
        wp_ptr,
        ws_ptr,
        gs_ptr,
        out_sc_ptr,
        N,
        K,
        swp_n,
        sws_n,
        INV_QMAX: tl.constexpr,
        MIN_SCALE: tl.constexpr,
        HAS_GLOBAL_SCALE: tl.constexpr,
        WS_IS_U8: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = rn < N
        inv_gs = 1.0 / tl.load(gs_ptr).to(tl.float32) if HAS_GLOBAL_SCALE else 1.0

        rj64 = tl.arange(0, 64)
        num_c = tl.cdiv(K, 128)
        half_k = K // 2
        num_g = K // 16

        row_max = tl.zeros((BLOCK_N,), dtype=tl.float32)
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
            sc = tl.abs(ws_f32 * inv_gs)
            a_lo = tl.abs(_decode_e2m1_nibble(bp & 0x0F)) * sc
            a_hi = tl.abs(_decode_e2m1_nibble((bp >> 4) & 0x0F)) * sc
            m_c = tl.max(tl.where(j_mask[None, :], tl.maximum(a_lo, a_hi), 0.0), axis=1)
            row_max = tl.maximum(row_max, m_c)

        row_sc = tl.maximum(row_max * INV_QMAX, MIN_SCALE)
        tl.store(out_sc_ptr + rn, row_sc, mask=n_mask)

    # -------------------------------------------------------------------------
    # 3B. 1-Pass NVFP4 -> FP8 E4M3FN Unpack Kernels (Forward & Transposed)
    # -------------------------------------------------------------------------
    @triton.jit
    def _unpack_nvfp4_to_fp8_1pass_kernel(
        wp_ptr,
        ws_ptr,
        gs_ptr,
        row_sc_ptr,
        out_fp8_ptr,
        N,
        K,
        swp_n,
        sws_n,
        sout_n,
        QMAX: tl.constexpr,
        HAS_GLOBAL_SCALE: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        # 2D Grid: (cdiv(N, BLOCK_N), cdiv(K, 128)) -> single-pass coalesced FP8 scratch write!
        pid_n = tl.program_id(0)
        c = tl.program_id(1)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = rn < N
        inv_gs = 1.0 / tl.load(gs_ptr).to(tl.float32) if HAS_GLOBAL_SCALE else 1.0
        inv_sc = 1.0 / tl.load(row_sc_ptr + rn, mask=n_mask, other=1e-12).to(tl.float32)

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
        ws_f32 = tl.load(
            ws_ptr + rn[:, None] * sws_n + g_off[None, :],
            mask=n_mask[:, None] & g_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        sc = ws_f32 * (inv_gs * inv_sc[:, None])
        q_lo = tl.clamp(_decode_e2m1_nibble(bp & 0x0F) * sc, -QMAX, QMAX).to(tl.float8e4nv)
        q_hi = tl.clamp(_decode_e2m1_nibble((bp >> 4) & 0x0F) * sc, -QMAX, QMAX).to(tl.float8e4nv)
        q_inter = tl.reshape(tl.join(q_lo, q_hi), (BLOCK_N, 128))
        k_off = c * 128 + tl.arange(0, 128)
        tl.store(
            out_fp8_ptr + rn[:, None].to(tl.int64) * sout_n + k_off[None, :],
            q_inter,
            mask=n_mask[:, None] & (k_off[None, :] < K),
        )

    @triton.jit
    def _unpack_nvfp4_to_fp8_kernel(
        wp_ptr,
        ws_ptr,
        gs_ptr,
        out_fp8_ptr,
        out_sc_ptr,
        N,
        K,
        swp_n,
        sws_n,
        sout_n,
        QMAX: tl.constexpr,
        HAS_GLOBAL_SCALE: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        # Single-pass over wp_ptr: tiny scan of ws_ptr -> row_sc, then decode directly to FP8!
        pid_n = tl.program_id(0)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = rn < N
        inv_gs = 1.0 / tl.load(gs_ptr).to(tl.float32) if HAS_GLOBAL_SCALE else 1.0

        rj64 = tl.arange(0, 64)
        num_c = tl.cdiv(K, 128)
        half_k = K // 2
        num_g = K // 16

        rg8 = tl.arange(0, 8)
        ws_max = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for c in range(0, num_c):
            g_off = c * 8 + rg8
            g_mask = g_off < num_g
            sg = tl.load(
                ws_ptr + rn[:, None] * sws_n + g_off[None, :],
                mask=n_mask[:, None] & g_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            ws_max = tl.maximum(ws_max, tl.max(tl.abs(sg), axis=1))

        row_sc = tl.maximum(ws_max * (inv_gs * (6.0 / QMAX)), 1e-12)
        inv_sc = 1.0 / row_sc
        tl.store(out_sc_ptr + rn, row_sc, mask=n_mask)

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
            ws_f32 = tl.load(
                ws_ptr + rn[:, None] * sws_n + g_off[None, :],
                mask=n_mask[:, None] & g_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            sc = ws_f32 * (inv_gs * inv_sc[:, None])
            q_lo = tl.clamp(_decode_e2m1_nibble(bp & 0x0F) * sc, -QMAX, QMAX).to(tl.float8e4nv)
            q_hi = tl.clamp(_decode_e2m1_nibble((bp >> 4) & 0x0F) * sc, -QMAX, QMAX).to(tl.float8e4nv)
            q_inter = tl.reshape(tl.join(q_lo, q_hi), (BLOCK_N, 128))
            k_off = c * 128 + rk128
            tl.store(
                out_fp8_ptr + rn[:, None].to(tl.int64) * sout_n + k_off[None, :],
                q_inter,
                mask=n_mask[:, None] & (k_off[None, :] < K),
            )

    @triton.jit
    def _unpack_nvfp4_to_fp8_transposed_kernel(
        wp_ptr,
        ws_ptr,
        gs_ptr,
        amax_i32_ptr,
        col_sc_ptr,
        out_t_fp8_ptr,
        out_t_sc_ptr,
        N,
        K,
        swp_n,
        sws_n,
        sout_k,
        QMAX: tl.constexpr,
        HAS_GLOBAL_SCALE: tl.constexpr,
        HAS_COL_SCALE: tl.constexpr,
        WRITE_SC: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        # Grid: (cdiv(N, BLOCK_N), cdiv(K, 64)) -> coalesced [64, BLOCK_N] FP8 writes to [K, N]!
        pid_n = tl.program_id(0)
        pid_c = tl.program_id(1)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = rn < N
        inv_gs = 1.0 / tl.load(gs_ptr).to(tl.float32) if HAS_GLOBAL_SCALE else 1.0

        rk = pid_c * 64 + tl.arange(0, 64)
        k_mask = rk < K
        if HAS_COL_SCALE:
            sc_k = tl.load(col_sc_ptr + rk, mask=k_mask, other=1e-12).to(tl.float32)
        else:
            amax_k = tl.load(amax_i32_ptr + rk, mask=k_mask, other=0).to(tl.float32, bitcast=True)
            sc_k = tl.maximum(amax_k * (1.0 / QMAX), 1e-12)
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
        ws_f32 = tl.load(
            ws_ptr + rn[:, None] * sws_n + g_off[None, :],
            mask=n_mask[:, None] & g_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        sc = ws_f32 * inv_gs
        v_lo = _decode_e2m1_nibble(bp & 0x0F) * sc
        v_hi = _decode_e2m1_nibble((bp >> 4) & 0x0F) * sc
        v_inter = tl.reshape(tl.join(v_lo, v_hi), (BLOCK_N, 64))
        v_t = tl.trans(v_inter)  # [64, BLOCK_N]
        q_t = tl.clamp(v_t * (1.0 / sc_k)[:, None], -QMAX, QMAX).to(tl.float8e4nv)
        tl.store(
            out_t_fp8_ptr + rk[:, None].to(tl.int64) * sout_k + rn[None, :],
            q_t,
            mask=k_mask[:, None] & n_mask[None, :],
        )


# =============================================================================
# Public Python Wrappers: Section 1 — Group-128 INT8 MLP Fusion
# =============================================================================


def fused_cfc_gelu_g128_int8(
    q_in: torch.Tensor,
    w_i8: torch.Tensor,
    s_in: torch.Tensor,
    w_scale: torch.Tensor,
    *,
    bias: Optional[torch.Tensor] = None,
    save_fc_kind: Optional[str] = None,
    force_reference: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Fused INT8 ``c_fc`` GEMM + optional 1-byte ``fc_out`` save + exact-erf GELU + Group-128 INT8 quant.

    Args:
        q_in: ``[..., K]`` ``int8`` pre-quantized activations.
        w_i8: ``[N, K]`` ``int8`` weights.
        s_in: ``[...]`` ``float32`` per-row activation scales.
        w_scale: ``[N]`` (or scalar) ``float32`` per-output-channel weight scales.
        bias: Optional ``[N]`` bias.
        save_fc_kind: ``None`` | ``"fp8"`` (``float8_e4m3fn``) | ``"int8_fixed"`` (``int8`` with scale ``1/16``).
        force_reference: Use pure PyTorch reference path.

    Returns:
        ``(q_g [..., N] int8, s_g [..., cdiv(N, 128)] fp32, fc_out_saved | None)``.
    """
    if save_fc_kind not in (None, "fp8", "int8_fixed"):
        raise ValueError(f"Unsupported save_fc_kind={save_fc_kind!r}; expected None, 'fp8', or 'int8_fixed'")
    orig_shape = q_in.shape
    lead_shape = orig_shape[:-1]
    K = orig_shape[-1]
    M = q_in.numel() // K
    N = w_i8.shape[0]
    assert w_i8.shape[1] == K, f"Shape mismatch: q_in={q_in.shape}, w_i8={w_i8.shape}"
    num_g = (N + 127) // 128
    sa_1d = s_in.reshape(M)
    sb_1d = _expand_scale_1d(w_scale, N)

    need_fp8_triton = save_fc_kind == "fp8"
    use_triton = (
        _should_use_triton(q_in, force_reference)
        and K >= 32
        and N >= 32
        and (not need_fp8_triton or _fp8_triton_supported(q_in))
    )

    if not use_triton:
        x_2d = q_in.reshape(M, K)
        h = torch.matmul(x_2d.float(), w_i8.t().float()) * (sa_1d.float().view(M, 1) * sb_1d.float().view(1, N))
        if bias is not None:
            h = h + bias.float().view(1, N)
        fc_saved: Optional[torch.Tensor] = None
        if save_fc_kind == "fp8":
            fc_saved = h.clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn).view(*lead_shape, N)
        elif save_fc_kind == "int8_fixed":
            fc_saved = torch.round(h.clamp(-7.9375, 7.9375) * 16.0).clamp(-127.0, 127.0).to(torch.int8).view(*lead_shape, N)
        g = 0.5 * h * (1.0 + torch.erf(h * _INV_SQRT2))
        pad_n = num_g * 128 - N
        g_pad = F.pad(g, (0, pad_n)) if pad_n > 0 else g
        g_blk = g_pad.view(M, num_g, 128)
        s_g_rm = (g_blk.abs().amax(dim=-1) / INT8_QMAX).clamp(min=INT8_MIN_SCALE)
        q_g = torch.round(g_blk / s_g_rm.unsqueeze(-1)).clamp(-INT8_QMAX, INT8_QMAX).to(torch.int8)
        q_g = q_g.view(M, num_g * 128)[:, :N].contiguous().view(*lead_shape, N)
        s_g = _alloc_g128_scale(lead_shape, num_g, q_in.device)
        s_g.copy_(s_g_rm.view(*lead_shape, num_g))
        return q_g, s_g, fc_saved

    a_c = q_in.reshape(M, K)
    if not a_c.is_contiguous():
        a_c = a_c.contiguous()
    b_c = w_i8 if w_i8.is_contiguous() else w_i8.contiguous()
    sa_c = sa_1d.contiguous()
    sb_c = sb_1d.contiguous()
    bias_c = bias.contiguous() if bias is not None else sa_c

    q_g_2d = torch.empty((M, N), device=a_c.device, dtype=torch.int8)
    s_g = _alloc_g128_scale(lead_shape, num_g, a_c.device)
    s_g_2d = s_g.reshape(M, num_g)

    save_kind_code = 0
    if save_fc_kind == "fp8":
        save_kind_code = 1
        fc_2d = torch.empty((M, N), device=a_c.device, dtype=torch.float8_e4m3fn)
    elif save_fc_kind == "int8_fixed":
        save_kind_code = 2
        fc_2d = torch.empty((M, N), device=a_c.device, dtype=torch.int8)
    else:
        fc_2d = q_g_2d

    m_bkt = _m_bucket(M)
    grid = lambda meta: (triton.cdiv(M, meta["BM"]) * num_g,)
    _fused_cfc_gelu_g128_int8_kernel[grid](
        a_c,
        b_c,
        sa_c,
        sb_c,
        bias_c,
        q_g_2d,
        s_g_2d,
        fc_2d,
        M,
        N,
        K,
        m_bkt,
        a_c.stride(0),
        b_c.stride(0),
        q_g_2d.stride(0),
        q_g_2d.stride(1),
        s_g_2d.stride(0),
        s_g_2d.stride(1),
        fc_2d.stride(0),
        fc_2d.stride(1),
        HAS_BIAS=bias is not None,
        SAVE_FC_KIND=save_kind_code,
        EVEN_K=(K % 128 == 0),
    )
    out_q = q_g_2d.view(*lead_shape, N)
    out_fc = fc_2d.view(*lead_shape, N) if save_kind_code != 0 else None
    return out_q, s_g, out_fc


def fused_g128_int8_matmul(
    q_g: torch.Tensor,
    w_i8: torch.Tensor,
    s_g: torch.Tensor,
    w_scale: Optional[torch.Tensor] = None,
    *,
    bias: Optional[torch.Tensor] = None,
    res: Optional[torch.Tensor] = None,
    gate: Optional[torch.Tensor] = None,
    seq_len: Optional[int] = None,
    out_dtype: torch.dtype = torch.bfloat16,
    out_bhtd: Optional[tuple[int, int, int, int]] = None,
    adjoint: bool = False,
    force_reference: bool = False,
) -> torch.Tensor:
    """Group-128 INT8 GEMM consuming ``(q_g [..., K], s_g [..., K//128])`` with NT or zero-``W^T`` NN adjoint.

    Uses pipelined ``2x BK=64`` unpredicated ``cp.async`` steps per 128-element group (1 ``i2f`` + 1 ``sa_g``
    FMA per 128 K-elements) and optional fused bias, gate, residual, and ``[B, H, T, D]`` output epilogue.
    """
    orig_shape = q_g.shape
    lead_shape = orig_shape[:-1]
    K = orig_shape[-1]
    M = q_g.numel() // K
    if adjoint:
        K_w, N = w_i8.shape
        assert K == K_w, f"Adjoint shape mismatch: q_g={q_g.shape}, w_i8={w_i8.shape}"
    else:
        N, K_w = w_i8.shape
        assert K == K_w, f"Shape mismatch: q_g={q_g.shape}, w_i8={w_i8.shape}"
        assert w_scale is not None, "w_scale is required when adjoint=False"
    num_g = (K + 127) // 128
    sa_2d, ssa_m, ssa_g = _normalize_g128_scale(s_g, M, num_g)
    T = out_bhtd[2] if out_bhtd is not None else _resolve_seq_len(M, gate, seq_len)

    if not _should_use_triton(q_g, force_reference) or K < 32 or N < 32:
        af = q_g.reshape(M, K).float()
        pad_k = num_g * 128 - K
        if pad_k > 0:
            af = F.pad(af, (0, pad_k))
        af = (af.view(M, num_g, 128) * sa_2d.float().unsqueeze(-1)).view(M, num_g * 128)[:, :K]
        if adjoint:
            y = torch.matmul(af, w_i8.float())
        else:
            sb_1d = _expand_scale_1d(w_scale, N)  # type: ignore[arg-type]
            y = torch.matmul(af, w_i8.t().float()) * sb_1d.float().view(1, N)
        if bias is not None:
            y = y + bias.float().view(1, N)
        if gate is not None:
            B = M // T
            y = y * gate.float().expand(B, T, N).reshape(M, N)
        if res is not None:
            y = res.float().reshape(M, N) + y
        y = y.to(out_dtype)
        if out_bhtd is not None:
            B_o, H_o, T_o, D_o = out_bhtd
            return y.view(B_o, T_o, H_o, D_o).transpose(1, 2).contiguous()
        return y.view(*lead_shape, N)

    a_c = q_g.reshape(M, K)
    if not a_c.is_contiguous():
        a_c = a_c.contiguous()
    b_c = w_i8 if w_i8.is_contiguous() else w_i8.contiguous()
    sb_c = _expand_scale_1d(w_scale, N) if (not adjoint and w_scale is not None) else sa_2d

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

    sb_n = b_c.stride(1) if adjoint else b_c.stride(0)
    sb_k = b_c.stride(0) if adjoint else b_c.stride(1)
    m_bkt = _m_bucket(M)
    grid = lambda meta: (triton.cdiv(M, meta["BM"]) * triton.cdiv(N, meta["BN"]),)
    _fused_g128_int8_matmul_kernel[grid](
        a_c,
        b_c,
        sa_2d,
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
        sb_n,
        sb_k,
        ssa_m,
        ssa_g,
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
        ADJOINT=adjoint,
        HAS_BIAS=bias is not None,
        HAS_RES=res is not None,
        HAS_GATE=gate is not None,
        OUT_BHTD=out_bhtd is not None,
        EVEN_K=(K % 128 == 0),
        EVEN_N=(N % 256 == 0),
    )
    if out_bhtd is not None:
        return out
    return out.view(*lead_shape, N)


def fused_cproj_bwd_gelu_bwd_g128_int8(
    q_dm: torch.Tensor,
    w_i8_or_wt: torch.Tensor,
    s_dm: torch.Tensor,
    w_scale: Optional[torch.Tensor],
    fc_out_saved: torch.Tensor,
    *,
    fc_out_kind: str = "fp8",
    w_scale_next: Optional[torch.Tensor] = None,
    adjoint: bool = False,
    force_reference: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused ``mlp.c_proj`` bwd INT8 GEMM + 1-byte ``fc_out`` exact ``GELU'`` + Group-128 INT8 quant.

    Accepts EITHER rowwise ``s_dm [M]`` OR Group-128 ``s_dm [M, K//128]`` so zero-``W^T`` backward can
    keep Group-128 precision end-to-end across both ``mlp.c_proj`` and ``c_fc``!
    """
    if fc_out_kind not in ("fp8", "int8_fixed"):
        raise ValueError(f"Unsupported fc_out_kind={fc_out_kind!r}; expected 'fp8' or 'int8_fixed'")
    orig_shape = q_dm.shape
    lead_shape = orig_shape[:-1]
    K = orig_shape[-1]
    M = q_dm.numel() // K
    if adjoint:
        K_w, N = w_i8_or_wt.shape
        assert K == K_w, f"Adjoint shape mismatch: q_dm={q_dm.shape}, w={w_i8_or_wt.shape}"
    else:
        N, K_w = w_i8_or_wt.shape
        assert K == K_w, f"Shape mismatch: q_dm={q_dm.shape}, w_t={w_i8_or_wt.shape}"
        assert w_scale is not None, "w_scale is required when adjoint=False"

    num_gk = (K + 127) // 128
    num_gn = (N + 127) // 128
    g128_in = s_dm.numel() == M * num_gk and (s_dm.ndim >= 2 and (num_gk > 1 or s_dm.shape[-1] == 1))
    if g128_in:
        sa_2d, ssa_m, ssa_g = _normalize_g128_scale(s_dm, M, num_gk)
    else:
        sa_1d = s_dm.reshape(M).contiguous()
        sa_2d, ssa_m, ssa_g = sa_1d, 1, 0

    fc_2d = fc_out_saved.reshape(M, N)
    fc_is_fp8 = fc_out_saved.dtype == torch.float8_e4m3fn
    use_triton = (
        _should_use_triton(q_dm, force_reference)
        and K >= 32
        and N >= 32
        and (not fc_is_fp8 or _fp8_triton_supported(q_dm))
    )

    if not use_triton:
        af = q_dm.reshape(M, K).float()
        if g128_in:
            pad_k = num_gk * 128 - K
            if pad_k > 0:
                af = F.pad(af, (0, pad_k))
            af = (af.view(M, num_gk, 128) * sa_2d.float().unsqueeze(-1)).view(M, num_gk * 128)[:, :K]
            if adjoint:
                d_gelu = torch.matmul(af, w_i8_or_wt.float())
            else:
                sb_1d = _expand_scale_1d(w_scale, N)  # type: ignore[arg-type]
                d_gelu = torch.matmul(af, w_i8_or_wt.t().float()) * sb_1d.float().view(1, N)
        else:
            if adjoint:
                d_gelu = torch.matmul(af, w_i8_or_wt.float()) * sa_2d.float().view(M, 1)
            else:
                sb_1d = _expand_scale_1d(w_scale, N)  # type: ignore[arg-type]
                d_gelu = torch.matmul(af, w_i8_or_wt.t().float()) * (
                    sa_2d.float().view(M, 1) * sb_1d.float().view(1, N)
                )
        x = fc_2d.float() * (0.0625 if fc_out_kind == "int8_fixed" else 1.0)
        cdf = 0.5 * (1.0 + torch.erf(x * _INV_SQRT2))
        pdf = _INV_SQRT_2PI * torch.exp(-0.5 * x * x)
        dfc = d_gelu * (cdf + x * pdf)
        if w_scale_next is not None:
            dfc = dfc * _expand_scale_1d(w_scale_next, N).float().view(1, N)
        pad_n = num_gn * 128 - N
        dfc_pad = F.pad(dfc, (0, pad_n)) if pad_n > 0 else dfc
        dfc_blk = dfc_pad.view(M, num_gn, 128)
        s_rm = (dfc_blk.abs().amax(dim=-1) / INT8_QMAX).clamp(min=INT8_MIN_SCALE)
        q_dfc = torch.round(dfc_blk / s_rm.unsqueeze(-1)).clamp(-INT8_QMAX, INT8_QMAX).to(torch.int8)
        q_dfc = q_dfc.view(M, num_gn * 128)[:, :N].contiguous().view(*lead_shape, N)
        s_dfc = _alloc_g128_scale(lead_shape, num_gn, q_dm.device)
        s_dfc.copy_(s_rm.view(*lead_shape, num_gn))
        return q_dfc, s_dfc

    a_c = q_dm.reshape(M, K)
    if not a_c.is_contiguous():
        a_c = a_c.contiguous()
    b_c = w_i8_or_wt if w_i8_or_wt.is_contiguous() else w_i8_or_wt.contiguous()
    fc_c = fc_2d if fc_2d.is_contiguous() else fc_2d.contiguous()
    sb_c = _expand_scale_1d(w_scale, N) if (not adjoint and w_scale is not None) else sa_2d
    ws_c = _expand_scale_1d(w_scale_next, N) if w_scale_next is not None else sa_2d

    q_dfc_2d = torch.empty((M, N), device=a_c.device, dtype=torch.int8)
    s_dfc = _alloc_g128_scale(lead_shape, num_gn, a_c.device)
    s_dfc_2d = s_dfc.reshape(M, num_gn)

    sb_n = b_c.stride(1) if adjoint else b_c.stride(0)
    sb_k = b_c.stride(0) if adjoint else b_c.stride(1)
    m_bkt = _m_bucket(M)
    even_k = (K % 128 == 0)
    grid = lambda meta: (triton.cdiv(M, meta["BM"]) * num_gn,)
    _fused_cproj_bwd_gelu_bwd_g128_int8_kernel[grid](
        a_c,
        b_c,
        sa_2d,
        sb_c,
        fc_c,
        ws_c,
        q_dfc_2d,
        s_dfc_2d,
        M,
        N,
        K,
        m_bkt,
        a_c.stride(0),
        sb_n,
        sb_k,
        ssa_m,
        ssa_g,
        fc_c.stride(0),
        fc_c.stride(1),
        q_dfc_2d.stride(0),
        q_dfc_2d.stride(1),
        s_dfc_2d.stride(0),
        s_dfc_2d.stride(1),
        ADJOINT=adjoint,
        G128_IN=g128_in,
        FC_OUT_KIND=1 if fc_out_kind == "int8_fixed" else 0,
        HAS_W_SCALE_NEXT=w_scale_next is not None,
        EVEN_K=even_k,
        EVEN_N=(N % 128 == 0),
    )
    return q_dfc_2d.view(*lead_shape, N), s_dfc


def fused_row_to_g128_int8_quant(
    x: torch.Tensor,
    *,
    gate: Optional[torch.Tensor] = None,
    w_scale: Optional[torch.Tensor] = None,
    seq_len: Optional[int] = None,
    force_reference: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``x * (optional gate) * (optional w_scale)`` into Group-128 INT8 ``(q_g [..., K], s_g [..., cdiv(K, 128)])``."""
    orig_shape = x.shape
    lead_shape = orig_shape[:-1]
    K = orig_shape[-1]
    M = x.numel() // K
    num_g = (K + 127) // 128
    T = _resolve_seq_len(M, gate, seq_len)

    if not _should_use_triton(x, force_reference):
        y = x.reshape(M, K).float()
        if gate is not None:
            B = M // T
            y = y * gate.float().expand(B, T, K).reshape(M, K)
        if w_scale is not None:
            y = y * _expand_scale_1d(w_scale, K).float().view(1, K)
        pad_k = num_g * 128 - K
        y_pad = F.pad(y, (0, pad_k)) if pad_k > 0 else y
        y_blk = y_pad.view(M, num_g, 128)
        s_rm = (y_blk.abs().amax(dim=-1) / INT8_QMAX).clamp(min=INT8_MIN_SCALE)
        q_g = torch.round(y_blk / s_rm.unsqueeze(-1)).clamp(-INT8_QMAX, INT8_QMAX).to(torch.int8)
        q_g = q_g.view(M, num_g * 128)[:, :K].contiguous().view(*orig_shape)
        s_g = _alloc_g128_scale(lead_shape, num_g, x.device)
        s_g.copy_(s_rm.view(*lead_shape, num_g))
        return q_g, s_g

    x_2d = x.reshape(M, K)
    if x_2d.stride(-1) != 1:
        x_2d = x_2d.contiguous()
    q_2d = torch.empty((M, K), device=x_2d.device, dtype=torch.int8)
    s_g = _alloc_g128_scale(lead_shape, num_g, x_2d.device)
    s_2d = s_g.reshape(M, num_g)

    if gate is not None:
        B_g = M // T
        gate_c, sg_b, sg_t = _broadcast_adaln_strides(gate, B_g, T, K)
    else:
        gate_c, sg_b, sg_t = x_2d, 0, 0
    ws_c = _expand_scale_1d(w_scale, K) if w_scale is not None else x_2d

    bm = 16
    grid = (triton.cdiv(M, bm), num_g)
    _fused_row_to_g128_int8_quant_kernel[grid](
        x_2d,
        gate_c,
        ws_c,
        q_2d,
        s_2d,
        M,
        K,
        T,
        x_2d.stride(0),
        sg_b,
        sg_t,
        q_2d.stride(0),
        s_2d.stride(0),
        s_2d.stride(1),
        HAS_GATE=gate is not None,
        HAS_W_SCALE=w_scale is not None,
        BM=bm,
        num_warps=4,
    )
    return q_2d.view(*orig_shape), s_g


# =============================================================================
# Public Python Wrappers: Section 2 — SM89 Ultra-Fast FP8 GEMM & MLP Kernels
# =============================================================================


def fused_fp8_cublaslt_matmul(
    q_a: torch.Tensor,
    w_fp8: torch.Tensor,
    s_a: torch.Tensor,
    w_scale: torch.Tensor,
    *,
    bias: Optional[torch.Tensor] = None,
    res: Optional[torch.Tensor] = None,
    gate: Optional[torch.Tensor] = None,
    seq_len: Optional[int] = None,
    out_dtype: torch.dtype = torch.bfloat16,
    out_bhtd: Optional[tuple[int, int, int, int]] = None,
    use_fast_accum: bool = True,
    force_reference: bool = False,
) -> torch.Tensor:
    """cuBLASLt ``torch._scaled_mm(..., use_fast_accum=True)`` FP8 GEMM + single-pass Triton epilogue.

    Compatible with BOTH ``448.0`` and ``1.75`` (``SM89_F16ACC_WEIGHT_MAX``) FP8 weight scales.
    """
    orig_shape = q_a.shape
    lead_shape = orig_shape[:-1]
    K = orig_shape[-1]
    M = q_a.numel() // K
    N, K_w = w_fp8.shape
    assert K == K_w, f"Shape mismatch: q_a={q_a.shape}, w_fp8={w_fp8.shape}"
    T = out_bhtd[2] if out_bhtd is not None else _resolve_seq_len(M, gate, seq_len)

    if force_reference or (not q_a.is_cuda) or (K % 16) != 0 or (N % 16) != 0 or _get_cc(q_a.device) < (8, 9):
        sa_1d = s_a.reshape(M)
        sb_1d = _expand_scale_1d(w_scale, N)
        y = torch.matmul(q_a.reshape(M, K).float(), w_fp8.t().float()) * (
            sa_1d.float().view(M, 1) * sb_1d.float().view(1, N)
        )
        if bias is not None:
            y = y + bias.float().view(1, N)
        if gate is not None:
            B = M // T
            y = y * gate.float().expand(B, T, N).reshape(M, N)
        if res is not None:
            y = res.float().reshape(M, N) + y
        y = y.to(out_dtype)
        if out_bhtd is not None:
            B_o, H_o, T_o, D_o = out_bhtd
            return y.view(B_o, T_o, H_o, D_o).transpose(1, 2).contiguous()
        return y.view(*lead_shape, N)

    a_c = q_a.reshape(M, K)
    if not a_c.is_contiguous():
        a_c = a_c.contiguous()
    b_c = w_fp8 if w_fp8.is_contiguous() else w_fp8.contiguous()
    sa_col = s_a.float().reshape(M, 1).contiguous()
    sb_row = _expand_scale_1d(w_scale, N).float().reshape(1, N).contiguous()

    mm_out_dtype = out_dtype if out_dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
    need_epilogue = (res is not None) or (gate is not None) or (out_bhtd is not None)
    fuse_bias_in_mm = (bias is not None) and (out_dtype in (torch.bfloat16, torch.float16) or not need_epilogue)
    mm_bias = bias.to(mm_out_dtype).contiguous() if fuse_bias_in_mm and bias is not None else None

    y = torch._scaled_mm(
        a_c,
        b_c.t(),
        scale_a=sa_col,
        scale_b=sb_row,
        bias=mm_bias,
        out_dtype=mm_out_dtype,
        use_fast_accum=use_fast_accum,
    )

    if not need_epilogue:
        if y.dtype != out_dtype:
            y = y.to(out_dtype)
        return y.view(*lead_shape, N)

    if not _TRITON_AVAILABLE:
        yf = y.float()
        if bias is not None and not fuse_bias_in_mm:
            yf = yf + bias.float().view(1, N)
        if gate is not None:
            B = M // T
            yf = yf * gate.float().expand(B, T, N).reshape(M, N)
        if res is not None:
            yf = res.float().reshape(M, N) + yf
        yf = yf.to(out_dtype)
        if out_bhtd is not None:
            B_o, H_o, T_o, D_o = out_bhtd
            return yf.view(B_o, T_o, H_o, D_o).transpose(1, 2).contiguous()
        return yf.view(*lead_shape, N)

    if out_bhtd is not None:
        B_o, H_o, T_o, D_o = out_bhtd
        out = torch.empty((B_o, H_o, T_o, D_o), device=y.device, dtype=out_dtype)
        so_m, so_n = 0, 0
        so_b, so_h, so_t = out.stride(0), out.stride(1), out.stride(2)
    else:
        D_o = 1
        out = y if (y.dtype == out_dtype) else torch.empty((M, N), device=y.device, dtype=out_dtype)
        so_m, so_n = out.stride(0), out.stride(1)
        so_b, so_h, so_t = 0, 0, 0

    ep_bias = (bias is not None) and (not fuse_bias_in_mm)
    bias_ptr = bias.contiguous() if ep_bias and bias is not None else out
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

    bm, bn = 32, 128
    _fused_epilogue_res_gate_bhtd_kernel[(triton.cdiv(M, bm), triton.cdiv(N, bn))](
        y,
        bias_ptr,
        res_2d,
        gate_c,
        out,
        M,
        N,
        T,
        y.stride(0),
        sr_m,
        sr_n,
        sg_b,
        sg_t,
        so_m,
        so_n,
        so_b,
        so_h,
        so_t,
        D_out=D_o,
        HAS_BIAS=ep_bias,
        HAS_RES=res is not None,
        HAS_GATE=gate is not None,
        OUT_BHTD=out_bhtd is not None,
        BM=bm,
        BN=bn,
        num_warps=4,
    )
    if out_bhtd is not None:
        return out
    return out.view(*lead_shape, N)


def _dispatch_fp8_kp128_matmul(
    a_fp8: torch.Tensor,
    w_fp8: torch.Tensor,
    a_scale: torch.Tensor,
    w_scale: Optional[torch.Tensor],
    *,
    g128_in: bool,
    adjoint: bool,
    bias: Optional[torch.Tensor],
    res: Optional[torch.Tensor],
    gate: Optional[torch.Tensor],
    seq_len: Optional[int],
    out_dtype: torch.dtype,
    out_bhtd: Optional[tuple[int, int, int, int]],
    use_f16_accum: bool,
    force_reference: bool,
) -> torch.Tensor:
    orig_shape = a_fp8.shape
    lead_shape = orig_shape[:-1]
    K = orig_shape[-1]
    M = a_fp8.numel() // K
    if adjoint:
        K_w, N = w_fp8.shape
        assert K == K_w, f"Adjoint shape mismatch: a={a_fp8.shape}, w={w_fp8.shape}"
    else:
        N, K_w = w_fp8.shape
        assert K == K_w, f"Shape mismatch: a={a_fp8.shape}, w={w_fp8.shape}"
        assert w_scale is not None, "w_scale is required when adjoint=False"
    num_g = (K + 127) // 128
    T = out_bhtd[2] if out_bhtd is not None else _resolve_seq_len(M, gate, seq_len)

    if g128_in:
        sa_2d, ssa_m, ssa_g = _normalize_g128_scale(a_scale, M, num_g)
    else:
        sa_2d, ssa_m, ssa_g = a_scale.reshape(M).contiguous(), 1, 0

    use_triton = _should_use_triton(a_fp8, force_reference) and _fp8_triton_supported(a_fp8) and K >= 32 and N >= 32
    if not use_triton:
        af = a_fp8.reshape(M, K).float()
        if g128_in:
            pad_k = num_g * 128 - K
            if pad_k > 0:
                af = F.pad(af, (0, pad_k))
            af = (af.view(M, num_g, 128) * sa_2d.float().unsqueeze(-1)).view(M, num_g * 128)[:, :K]
            if adjoint:
                y = torch.matmul(af, w_fp8.float())
            else:
                sb_1d = _expand_scale_1d(w_scale, N)  # type: ignore[arg-type]
                y = torch.matmul(af, w_fp8.t().float()) * sb_1d.float().view(1, N)
        else:
            if adjoint:
                y = torch.matmul(af, w_fp8.float()) * sa_2d.float().view(M, 1)
            else:
                sb_1d = _expand_scale_1d(w_scale, N)  # type: ignore[arg-type]
                y = torch.matmul(af, w_fp8.t().float()) * (sa_2d.float().view(M, 1) * sb_1d.float().view(1, N))
        if bias is not None:
            y = y + bias.float().view(1, N)
        if gate is not None:
            B = M // T
            y = y * gate.float().expand(B, T, N).reshape(M, N)
        if res is not None:
            y = res.float().reshape(M, N) + y
        y = y.to(out_dtype)
        if out_bhtd is not None:
            B_o, H_o, T_o, D_o = out_bhtd
            return y.view(B_o, T_o, H_o, D_o).transpose(1, 2).contiguous()
        return y.view(*lead_shape, N)

    a_c = a_fp8.reshape(M, K)
    if not a_c.is_contiguous():
        a_c = a_c.contiguous()
    b_c = w_fp8 if w_fp8.is_contiguous() else w_fp8.contiguous()
    sb_c = _expand_scale_1d(w_scale, N) if (not adjoint and w_scale is not None) else sa_2d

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

    sb_n = b_c.stride(1) if adjoint else b_c.stride(0)
    sb_k = b_c.stride(0) if adjoint else b_c.stride(1)
    m_bkt = _m_bucket(M)
    grid = lambda meta: (triton.cdiv(M, meta["BM"]) * triton.cdiv(N, meta["BN"]),)
    _fused_fp8_kp128_matmul_kernel[grid](
        a_c,
        b_c,
        sa_2d,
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
        sb_n,
        sb_k,
        ssa_m,
        ssa_g,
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
        ADJOINT=adjoint,
        G128_IN=g128_in,
        USE_F16_ACC=use_f16_accum,
        HAS_BIAS=bias is not None,
        HAS_RES=res is not None,
        HAS_GATE=gate is not None,
        OUT_BHTD=out_bhtd is not None,
        EVEN_K=(K % 128 == 0),
        EVEN_N=(N % 256 == 0),
    )
    if out_bhtd is not None:
        return out
    return out.view(*lead_shape, N)


def fused_fp8_kpromote128_matmul(
    q_a: torch.Tensor,
    w_fp8: torch.Tensor,
    s_a: torch.Tensor,
    w_scale: Optional[torch.Tensor] = None,
    *,
    bias: Optional[torch.Tensor] = None,
    res: Optional[torch.Tensor] = None,
    gate: Optional[torch.Tensor] = None,
    seq_len: Optional[int] = None,
    out_dtype: torch.dtype = torch.bfloat16,
    out_bhtd: Optional[tuple[int, int, int, int]] = None,
    adjoint: bool = False,
    use_f16_accum: bool = True,
    force_reference: bool = False,
) -> torch.Tensor:
    """SM 8.9 rowwise FP8 GEMM (NT or zero-``W^T`` NN adjoint) with ``K_PROMOTE=128`` FP16->FP32 accumulation."""
    return _dispatch_fp8_kp128_matmul(
        q_a,
        w_fp8,
        s_a,
        w_scale,
        g128_in=False,
        adjoint=adjoint,
        bias=bias,
        res=res,
        gate=gate,
        seq_len=seq_len,
        out_dtype=out_dtype,
        out_bhtd=out_bhtd,
        use_f16_accum=use_f16_accum,
        force_reference=force_reference,
    )


def fused_g128_fp8_matmul_v5(
    q_g: torch.Tensor,
    w_fp8: torch.Tensor,
    s_g: torch.Tensor,
    w_scale: Optional[torch.Tensor] = None,
    *,
    bias: Optional[torch.Tensor] = None,
    res: Optional[torch.Tensor] = None,
    gate: Optional[torch.Tensor] = None,
    seq_len: Optional[int] = None,
    out_dtype: torch.dtype = torch.bfloat16,
    out_bhtd: Optional[tuple[int, int, int, int]] = None,
    adjoint: bool = False,
    use_f16_accum: bool = True,
    force_reference: bool = False,
) -> torch.Tensor:
    """v5 Group-128 FP8 GEMM (NT or zero-``W^T`` NN adjoint) with ``K_PROMOTE=128`` hoisting ``sa_g`` once/128 K."""
    return _dispatch_fp8_kp128_matmul(
        q_g,
        w_fp8,
        s_g,
        w_scale,
        g128_in=True,
        adjoint=adjoint,
        bias=bias,
        res=res,
        gate=gate,
        seq_len=seq_len,
        out_dtype=out_dtype,
        out_bhtd=out_bhtd,
        use_f16_accum=use_f16_accum,
        force_reference=force_reference,
    )


def fused_cfc_gelu_g128_fp8_v5(
    q_in: torch.Tensor,
    w_fp8: torch.Tensor,
    s_in: torch.Tensor,
    w_scale: torch.Tensor,
    *,
    bias: Optional[torch.Tensor] = None,
    save_fp8: bool = False,
    qmax: float = FP8_KP128_QMAX,
    use_f16_accum: bool = True,
    force_reference: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """v5 Fused FP8 ``c_fc`` GEMM (``K_PROMOTE=128``) + exact GELU + Group-128 FP8 quant (``qmax=224.0``)."""
    orig_shape = q_in.shape
    lead_shape = orig_shape[:-1]
    K = orig_shape[-1]
    M = q_in.numel() // K
    N, K_w = w_fp8.shape
    assert K == K_w, f"Shape mismatch: q_in={q_in.shape}, w_fp8={w_fp8.shape}"
    num_g = (N + 127) // 128
    sa_1d = s_in.reshape(M)
    sb_1d = _expand_scale_1d(w_scale, N)

    use_triton = _should_use_triton(q_in, force_reference) and _fp8_triton_supported(q_in) and K >= 32 and N >= 32
    if not use_triton:
        h = torch.matmul(q_in.reshape(M, K).float(), w_fp8.t().float()) * (
            sa_1d.float().view(M, 1) * sb_1d.float().view(1, N)
        )
        if bias is not None:
            h = h + bias.float().view(1, N)
        fc_fp8 = h.clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn).view(*lead_shape, N) if save_fp8 else None
        g = 0.5 * h * (1.0 + torch.erf(h * _INV_SQRT2))
        pad_n = num_g * 128 - N
        g_pad = F.pad(g, (0, pad_n)) if pad_n > 0 else g
        g_blk = g_pad.view(M, num_g, 128)
        s_rm = (g_blk.abs().amax(dim=-1) / qmax).clamp(min=FP8_MIN_SCALE)
        q_g = (g_blk / s_rm.unsqueeze(-1)).clamp(-qmax, qmax).to(torch.float8_e4m3fn)
        q_g = q_g.view(M, num_g * 128)[:, :N].contiguous().view(*lead_shape, N)
        s_g = _alloc_g128_scale(lead_shape, num_g, q_in.device)
        s_g.copy_(s_rm.view(*lead_shape, num_g))
        return q_g, s_g, fc_fp8

    a_c = q_in.reshape(M, K)
    if not a_c.is_contiguous():
        a_c = a_c.contiguous()
    b_c = w_fp8 if w_fp8.is_contiguous() else w_fp8.contiguous()
    sa_c = sa_1d.contiguous()
    sb_c = sb_1d.contiguous()
    bias_c = bias.contiguous() if bias is not None else sa_c

    q_g_2d = torch.empty((M, N), device=a_c.device, dtype=torch.float8_e4m3fn)
    s_g = _alloc_g128_scale(lead_shape, num_g, a_c.device)
    s_g_2d = s_g.reshape(M, num_g)
    fc_2d = torch.empty((M, N), device=a_c.device, dtype=torch.float8_e4m3fn) if save_fp8 else q_g_2d

    m_bkt = _m_bucket(M)
    grid = lambda meta: (triton.cdiv(M, meta["BM"]) * num_g,)
    _fused_cfc_gelu_g128_fp8_v5_kernel[grid](
        a_c,
        b_c,
        sa_c,
        sb_c,
        bias_c,
        q_g_2d,
        s_g_2d,
        fc_2d,
        M,
        N,
        K,
        m_bkt,
        a_c.stride(0),
        b_c.stride(0),
        q_g_2d.stride(0),
        q_g_2d.stride(1),
        s_g_2d.stride(0),
        s_g_2d.stride(1),
        fc_2d.stride(0),
        fc_2d.stride(1),
        QMAX=float(qmax),
        HAS_BIAS=bias is not None,
        SAVE_FP8=save_fp8,
        USE_F16_ACC=use_f16_accum,
        EVEN_K=(K % 128 == 0),
    )
    return q_g_2d.view(*lead_shape, N), s_g, (fc_2d.view(*lead_shape, N) if save_fp8 else None)


def fused_cproj_bwd_gelu_bwd_g128_fp8_v5(
    q_dm: torch.Tensor,
    w_fp8_or_wt: torch.Tensor,
    s_dm: torch.Tensor,
    w_scale: Optional[torch.Tensor],
    fc_out_fp8: torch.Tensor,
    *,
    w_scale_next: Optional[torch.Tensor] = None,
    adjoint: bool = False,
    qmax: float = FP8_KP128_QMAX,
    use_f16_accum: bool = True,
    force_reference: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """v5 Fused FP8 ``mlp.c_proj`` bwd (``K_PROMOTE=128``) + exact ``GELU'`` + Group-128 FP8 quant (``qmax=224.0``)."""
    orig_shape = q_dm.shape
    lead_shape = orig_shape[:-1]
    K = orig_shape[-1]
    M = q_dm.numel() // K
    if adjoint:
        K_w, N = w_fp8_or_wt.shape
        assert K == K_w, f"Adjoint shape mismatch: q_dm={q_dm.shape}, w={w_fp8_or_wt.shape}"
    else:
        N, K_w = w_fp8_or_wt.shape
        assert K == K_w, f"Shape mismatch: q_dm={q_dm.shape}, w_t={w_fp8_or_wt.shape}"
        assert w_scale is not None, "w_scale is required when adjoint=False"

    num_gk = (K + 127) // 128
    num_gn = (N + 127) // 128
    g128_in = s_dm.numel() == M * num_gk and (s_dm.ndim >= 2 and (num_gk > 1 or s_dm.shape[-1] == 1))
    if g128_in:
        sa_2d, ssa_m, ssa_g = _normalize_g128_scale(s_dm, M, num_gk)
    else:
        sa_2d, ssa_m, ssa_g = s_dm.reshape(M).contiguous(), 1, 0

    fc_2d = fc_out_fp8.reshape(M, N)
    use_triton = _should_use_triton(q_dm, force_reference) and _fp8_triton_supported(q_dm) and K >= 32 and N >= 32
    if not use_triton:
        af = q_dm.reshape(M, K).float()
        if g128_in:
            pad_k = num_gk * 128 - K
            if pad_k > 0:
                af = F.pad(af, (0, pad_k))
            af = (af.view(M, num_gk, 128) * sa_2d.float().unsqueeze(-1)).view(M, num_gk * 128)[:, :K]
            if adjoint:
                d_gelu = torch.matmul(af, w_fp8_or_wt.float())
            else:
                sb_1d = _expand_scale_1d(w_scale, N)  # type: ignore[arg-type]
                d_gelu = torch.matmul(af, w_fp8_or_wt.t().float()) * sb_1d.float().view(1, N)
        else:
            if adjoint:
                d_gelu = torch.matmul(af, w_fp8_or_wt.float()) * sa_2d.float().view(M, 1)
            else:
                sb_1d = _expand_scale_1d(w_scale, N)  # type: ignore[arg-type]
                d_gelu = torch.matmul(af, w_fp8_or_wt.t().float()) * (
                    sa_2d.float().view(M, 1) * sb_1d.float().view(1, N)
                )
        x = fc_2d.float()
        cdf = 0.5 * (1.0 + torch.erf(x * _INV_SQRT2))
        pdf = _INV_SQRT_2PI * torch.exp(-0.5 * x * x)
        dfc = d_gelu * (cdf + x * pdf)
        if w_scale_next is not None:
            dfc = dfc * _expand_scale_1d(w_scale_next, N).float().view(1, N)
        pad_n = num_gn * 128 - N
        dfc_pad = F.pad(dfc, (0, pad_n)) if pad_n > 0 else dfc
        dfc_blk = dfc_pad.view(M, num_gn, 128)
        s_rm = (dfc_blk.abs().amax(dim=-1) / qmax).clamp(min=FP8_MIN_SCALE)
        q_dfc = (dfc_blk / s_rm.unsqueeze(-1)).clamp(-qmax, qmax).to(torch.float8_e4m3fn)
        q_dfc = q_dfc.view(M, num_gn * 128)[:, :N].contiguous().view(*lead_shape, N)
        s_dfc = _alloc_g128_scale(lead_shape, num_gn, q_dm.device)
        s_dfc.copy_(s_rm.view(*lead_shape, num_gn))
        return q_dfc, s_dfc

    a_c = q_dm.reshape(M, K)
    if not a_c.is_contiguous():
        a_c = a_c.contiguous()
    b_c = w_fp8_or_wt if w_fp8_or_wt.is_contiguous() else w_fp8_or_wt.contiguous()
    fc_c = fc_2d if fc_2d.is_contiguous() else fc_2d.contiguous()
    sb_c = _expand_scale_1d(w_scale, N) if (not adjoint and w_scale is not None) else sa_2d
    ws_c = _expand_scale_1d(w_scale_next, N) if w_scale_next is not None else sa_2d

    q_dfc_2d = torch.empty((M, N), device=a_c.device, dtype=torch.float8_e4m3fn)
    s_dfc = _alloc_g128_scale(lead_shape, num_gn, a_c.device)
    s_dfc_2d = s_dfc.reshape(M, num_gn)

    sb_n = b_c.stride(1) if adjoint else b_c.stride(0)
    sb_k = b_c.stride(0) if adjoint else b_c.stride(1)
    m_bkt = _m_bucket(M)
    grid = lambda meta: (triton.cdiv(M, meta["BM"]) * num_gn,)
    _fused_cproj_bwd_gelu_bwd_g128_fp8_v5_kernel[grid](
        a_c,
        b_c,
        sa_2d,
        sb_c,
        fc_c,
        ws_c,
        q_dfc_2d,
        s_dfc_2d,
        M,
        N,
        K,
        m_bkt,
        a_c.stride(0),
        sb_n,
        sb_k,
        ssa_m,
        ssa_g,
        fc_c.stride(0),
        fc_c.stride(1),
        q_dfc_2d.stride(0),
        q_dfc_2d.stride(1),
        s_dfc_2d.stride(0),
        s_dfc_2d.stride(1),
        QMAX=float(qmax),
        ADJOINT=adjoint,
        G128_IN=g128_in,
        HAS_W_SCALE_NEXT=w_scale_next is not None,
        USE_F16_ACC=use_f16_accum,
        EVEN_K=(K % 128 == 0),
        EVEN_N=(N % 128 == 0),
    )
    return q_dfc_2d.view(*lead_shape, N), s_dfc


# =============================================================================
# Public Python Wrappers: Section 3 — Exact 4-Bit Row Scale & NVFP4 -> FP8 Unpack
# =============================================================================


def compute_w4_signed_row_scale(
    weight_packed: torch.Tensor,
    weight_scale: torch.Tensor,
    group_size: int = 128,
    *,
    qmax: float = INT8_QMAX,
    force_reference: bool = False,
) -> torch.Tensor:
    """Compute exact per-row INT8/FP8 scale ``[N]`` FP32 for signed W4 weights (zero ``[N, K]`` FP32 alloc)."""
    if group_size not in (64, 128):
        raise ValueError(f"group_size must be 64 or 128, got {group_size}")
    N, half_k = weight_packed.shape
    K = half_k * 2
    if K % 128 != 0:
        raise ValueError(f"compute_w4_signed_row_scale requires K % 128 == 0, got K={K}")
    num_g = K // group_size
    min_scale = FP8_MIN_SCALE if qmax > INT8_QMAX else INT8_MIN_SCALE

    if not _should_use_triton(weight_packed, force_reference):
        bp = weight_packed.view(torch.int8).view(N, K // 128, 64)
        lo = ((bp << 4) >> 4).to(torch.int8)
        hi = (bp >> 4).to(torch.int8)
        q = torch.cat([lo, hi], dim=-1).float().view(N, num_g, group_size)
        ws_ng = weight_scale if weight_scale.shape == (N, num_g) else weight_scale.t()
        w_fp = (q * ws_ng.float().unsqueeze(-1)).reshape(N, K)
        return (w_fp.abs().amax(dim=1) / float(qmax)).clamp(min=min_scale).contiguous()

    qw_c = weight_packed.view(torch.int8)
    if not qw_c.is_contiguous():
        qw_c = qw_c.contiguous()
    ws_c, sws_n, sws_g = _w4_scale_strides(weight_scale, N, num_g)
    out_sc = torch.empty((N,), device=qw_c.device, dtype=torch.float32)

    block_n = 8
    _w4_signed_row_scale_kernel[(triton.cdiv(N, block_n),)](
        qw_c,
        ws_c,
        out_sc,
        N,
        K,
        qw_c.stride(0),
        sws_n,
        sws_g,
        INV_QMAX=1.0 / float(qmax),
        MIN_SCALE=float(min_scale),
        GROUP_SIZE=group_size,
        BLOCK_N=block_n,
        num_warps=4,
    )
    return out_sc


def compute_nvfp4_row_scale(
    weight_packed: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_global_scale: Optional[torch.Tensor | float] = None,
    *,
    qmax: float = INT8_QMAX,
    force_reference: bool = False,
) -> torch.Tensor:
    """Compute exact per-row INT8/FP8 scale ``[N]`` FP32 for native NVFP4 weights (zero ``[N, K]`` FP32 alloc)."""
    N, half_k = weight_packed.shape
    K = half_k * 2
    assert K % 16 == 0, f"NVFP4 requires K % 16 == 0, got K={K}"
    min_scale = FP8_MIN_SCALE if qmax > INT8_QMAX else INT8_MIN_SCALE

    if not _should_use_triton(weight_packed, force_reference):
        w_fp = _ref_dequant_nvfp4(weight_packed, weight_scale, weight_global_scale)
        return (w_fp.abs().amax(dim=1) / float(qmax)).clamp(min=min_scale).contiguous()

    wp_c = weight_packed.view(torch.uint8)
    if not wp_c.is_contiguous():
        wp_c = wp_c.contiguous()
    ws_c, ws_is_u8 = _prep_nvfp4_scale(weight_scale)
    has_gs, gs_t = _prep_global_scale(weight_global_scale, wp_c.device)
    out_sc = torch.empty((N,), device=wp_c.device, dtype=torch.float32)

    block_n = 8
    _nvfp4_row_scale_kernel[(triton.cdiv(N, block_n),)](
        wp_c,
        ws_c,
        gs_t,
        out_sc,
        N,
        K,
        wp_c.stride(0),
        ws_c.stride(0),
        INV_QMAX=1.0 / float(qmax),
        MIN_SCALE=float(min_scale),
        HAS_GLOBAL_SCALE=has_gs,
        WS_IS_U8=ws_is_u8,
        BLOCK_N=block_n,
        num_warps=4,
    )
    return out_sc


def unpack_nvfp4_to_fp8(
    weight_packed: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_global_scale: Optional[torch.Tensor | float] = None,
    *,
    row_scale: Optional[torch.Tensor] = None,
    qmax: float = FP8_E4M3_MAX,
    out_fp8: Optional[torch.Tensor] = None,
    out_scale: Optional[torch.Tensor] = None,
    force_reference: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """1-pass unpack native NVFP4 -> ``float8_e4m3fn`` ``(w_fp8 [N, K], w_sc [N])`` into shared ``_W4_SCRATCH``."""
    N, half_k = weight_packed.shape
    K = half_k * 2
    assert K % 16 == 0, f"NVFP4 requires K % 16 == 0, got K={K}"

    if out_fp8 is None or (out_scale is None and row_scale is None):
        buf_fp8, buf_sc = get_w4_fp8_scratch(weight_packed.device, N, K)
        w_fp8 = out_fp8 if out_fp8 is not None else buf_fp8
        w_sc = out_scale if out_scale is not None else buf_sc
    else:
        w_fp8 = out_fp8
        w_sc = out_scale if out_scale is not None else row_scale  # type: ignore[assignment]

    use_triton = _should_use_triton(weight_packed, force_reference) and _fp8_triton_supported(weight_packed)
    if not use_triton:
        w_fp = _ref_dequant_nvfp4(weight_packed, weight_scale, weight_global_scale)
        if row_scale is not None:
            sc = row_scale.float().clamp(min=FP8_MIN_SCALE)
        else:
            ws_max = weight_scale.float().abs().amax(dim=1)
            if weight_global_scale is not None:
                gs = (
                    weight_global_scale.float().reshape(1)
                    if isinstance(weight_global_scale, torch.Tensor)
                    else float(weight_global_scale)
                )
                ws_max = ws_max / gs
            sc = (ws_max * (6.0 / float(qmax))).clamp(min=FP8_MIN_SCALE)
        qf = (w_fp / sc.unsqueeze(1)).clamp(-float(qmax), float(qmax)).to(torch.float8_e4m3fn)
        w_fp8.copy_(qf)
        if out_scale is not None:
            out_scale.copy_(sc)
            return w_fp8, out_scale
        if row_scale is not None:
            return w_fp8, row_scale
        w_sc.copy_(sc)
        return w_fp8, w_sc

    wp_c = weight_packed.view(torch.uint8)
    if not wp_c.is_contiguous():
        wp_c = wp_c.contiguous()
    ws_c = weight_scale if weight_scale.is_contiguous() else weight_scale.contiguous()
    has_gs, gs_t = _prep_global_scale(weight_global_scale, wp_c.device)

    if row_scale is not None:
        rsc_c = row_scale if row_scale.is_contiguous() else row_scale.contiguous()
        block_n = 16
        grid_2d = (triton.cdiv(N, block_n), triton.cdiv(K, 128))
        _unpack_nvfp4_to_fp8_1pass_kernel[grid_2d](
            wp_c,
            ws_c,
            gs_t,
            rsc_c,
            w_fp8,
            N,
            K,
            wp_c.stride(0),
            ws_c.stride(0),
            w_fp8.stride(0),
            QMAX=float(qmax),
            HAS_GLOBAL_SCALE=has_gs,
            BLOCK_N=block_n,
            num_warps=4,
        )
        if out_scale is not None and out_scale is not rsc_c:
            out_scale.copy_(rsc_c)
            return w_fp8, out_scale
        return w_fp8, rsc_c

    block_n = 8
    _unpack_nvfp4_to_fp8_kernel[(triton.cdiv(N, block_n),)](
        wp_c,
        ws_c,
        gs_t,
        w_fp8,
        w_sc,
        N,
        K,
        wp_c.stride(0),
        ws_c.stride(0),
        w_fp8.stride(0),
        QMAX=float(qmax),
        HAS_GLOBAL_SCALE=has_gs,
        BLOCK_N=block_n,
        num_warps=4,
    )
    return w_fp8, w_sc


def unpack_nvfp4_to_fp8_transposed(
    weight_packed: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_global_scale: Optional[torch.Tensor | float] = None,
    *,
    col_scale: Optional[torch.Tensor] = None,
    qmax: float = FP8_E4M3_MAX,
    out_fp8: Optional[torch.Tensor] = None,
    out_scale: Optional[torch.Tensor] = None,
    force_reference: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Unpack + transpose native NVFP4 -> ``float8_e4m3fn`` ``(w_t_fp8 [K, N], w_t_sc [K])`` in shared ``_W4_SCRATCH``."""
    N, half_k = weight_packed.shape
    K = half_k * 2
    assert K % 16 == 0, f"NVFP4 requires K % 16 == 0, got K={K}"

    if out_fp8 is None or (out_scale is None and col_scale is None):
        buf_fp8, buf_sc = get_w4_fp8_scratch(weight_packed.device, K, N)
        w_t_fp8 = out_fp8 if out_fp8 is not None else buf_fp8
        w_t_sc = out_scale if out_scale is not None else buf_sc
    else:
        w_t_fp8 = out_fp8
        w_t_sc = out_scale if out_scale is not None else col_scale  # type: ignore[assignment]

    use_triton = _should_use_triton(weight_packed, force_reference) and _fp8_triton_supported(weight_packed)
    if not use_triton:
        w_t = _ref_dequant_nvfp4(weight_packed, weight_scale, weight_global_scale).t().contiguous()
        if col_scale is not None:
            sc = col_scale.float().clamp(min=FP8_MIN_SCALE)
        else:
            sc = (w_t.abs().amax(dim=1) / float(qmax)).clamp(min=FP8_MIN_SCALE)
        qf = (w_t / sc.unsqueeze(1)).clamp(-float(qmax), float(qmax)).to(torch.float8_e4m3fn)
        w_t_fp8.copy_(qf)
        if out_scale is not None:
            out_scale.copy_(sc)
            return w_t_fp8, out_scale
        if col_scale is not None:
            return w_t_fp8, col_scale
        w_t_sc.copy_(sc)
        return w_t_fp8, w_t_sc

    wp_c = weight_packed.view(torch.uint8)
    if not wp_c.is_contiguous():
        wp_c = wp_c.contiguous()
    ws_c = weight_scale if weight_scale.is_contiguous() else weight_scale.contiguous()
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
            WS_IS_U8=False,
            BLOCK_N=block_n,
            num_warps=4,
        )

    _unpack_nvfp4_to_fp8_transposed_kernel[grid](
        wp_c,
        ws_c,
        gs_t,
        amax_i32,
        csc_c,
        w_t_fp8,
        ret_sc,
        N,
        K,
        wp_c.stride(0),
        ws_c.stride(0),
        w_t_fp8.stride(0),
        QMAX=float(qmax),
        HAS_GLOBAL_SCALE=has_gs,
        HAS_COL_SCALE=has_col_scale,
        WRITE_SC=write_sc,
        BLOCK_N=block_n,
        num_warps=4,
    )
    return w_t_fp8, ret_sc
