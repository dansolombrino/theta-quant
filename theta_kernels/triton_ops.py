"""Fused Triton kernels and exact PyTorch reference fallbacks for Theta Transformer blocks.

All public functions automatically dispatch to Triton on CUDA tensors (when ``triton`` is
available and ``force_reference=False``) and fall back to mathematically identical pure-PyTorch
implementations on CPU or when ``force_reference=True``.

Every kernel matches ``wsl-theta==1.0.2`` (``theta/model/gpt_transformer.py``) math:
- Encoder ``Block``: ``nn.LayerNorm(d_model, bias=False)`` (``eps=1e-5``, weight-only affine).
- Decoder ``Block``: plain ``LayerNorm(d_model, elementwise_affine=False, eps=1e-6)`` modulated
  by DiT adaLN-Zero: ``ln(x) * (1 + scale) + shift``.
- ``SelfAttention``: FP32 ``RMSNorm`` (``eps=1e-6``, ``head_dim=128``) on ``Q`` and ``K``.
- ``MLP``: exact ``nn.GELU()`` (``0.5 * x * (1 + erf(x / sqrt(2)))``).
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    _TRITON_AVAILABLE = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    libdevice = None  # type: ignore[assignment]
    _TRITON_AVAILABLE = False

INT8_QMAX: float = 127.0
INT8_MIN_SCALE: float = 1e-8
FP8_E4M3_MAX: float = 448.0
FP8_MIN_SCALE: float = 1e-12
_INV_SQRT2: float = 0.7071067811865476


def is_triton_available() -> bool:
    """Return True if Triton is importable."""
    return _TRITON_AVAILABLE


def _should_use_triton(x: torch.Tensor, force_reference: bool = False) -> bool:
    return (not force_reference) and _TRITON_AVAILABLE and x.is_cuda


def _broadcast_adaln_strides(
    param: torch.Tensor, batch_size: int, seq_len: int, hidden: int
) -> tuple[torch.Tensor, int, int]:
    """Normalize an AdaLN modulation tensor to contiguous-last-dim and return (tensor, stride_b, stride_t).

    Theta's ``AdaLNHead`` emits tensors of shape ``[B, 1, C]`` (global conditioning) or
    ``[B, T, C]`` (per-token conditioning); ``[1, 1, C]``, ``[B, C]``, or ``[C]`` are also supported.
    """
    if param.ndim == 1:
        p = param.contiguous().view(1, 1, hidden)
    elif param.ndim == 2:
        if param.shape[0] == batch_size and param.shape[1] == hidden:
            p = param.contiguous().view(batch_size, 1, hidden)
        elif param.shape[0] == 1 and param.shape[1] == hidden:
            p = param.contiguous().view(1, 1, hidden)
        elif batch_size == 1 and param.shape[0] == seq_len and param.shape[1] == hidden:
            p = param.contiguous().view(1, seq_len, hidden)
        else:
            raise ValueError(
                f"Incompatible 2D AdaLN shape {tuple(param.shape)} for (B={batch_size}, T={seq_len}, C={hidden})"
            )
    elif param.ndim == 3:
        p = param if param.stride(-1) == 1 else param.contiguous()
    else:
        raise ValueError(f"Expected 1D/2D/3D AdaLN tensor, got shape {tuple(param.shape)}")

    if p.shape[-1] != hidden:
        raise ValueError(f"AdaLN last dim {p.shape[-1]} != hidden {hidden}")
    if p.shape[0] not in (1, batch_size) or p.shape[1] not in (1, seq_len):
        raise ValueError(
            f"AdaLN shape {tuple(p.shape)} not broadcastable to ({batch_size}, {seq_len}, {hidden})"
        )

    stride_b = 0 if p.shape[0] == 1 else p.stride(0)
    stride_t = 0 if p.shape[1] == 1 else p.stride(1)
    return p, stride_b, stride_t


# =============================================================================
# Triton Kernels (defined only when Triton is installed)
# =============================================================================

if _TRITON_AVAILABLE:

    @triton.jit
    def _fused_ln_adaln_quant_int8_kernel(
        x_ptr,
        w_ptr,
        b_ptr,
        shift_ptr,
        scale_ptr,
        out_q_ptr,
        out_scale_ptr,
        stride_x_row,
        stride_out_row,
        stride_shift_b,
        stride_shift_t,
        stride_scale_b,
        stride_scale_t,
        T,
        C,
        eps,
        HAS_WEIGHT: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        HAS_ADALN: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_SIZE)
        mask = cols < C

        x_off = row * stride_x_row + cols
        x = tl.load(x_ptr + x_off, mask=mask, other=0.0).to(tl.float32)

        mean = tl.sum(x, axis=0) / C
        diff = tl.where(mask, x - mean, 0.0)
        var = tl.sum(diff * diff, axis=0) / C
        rstd = tl.math.rsqrt(var + eps)
        y = diff * rstd

        if HAS_WEIGHT:
            w = tl.load(w_ptr + cols, mask=mask, other=1.0).to(tl.float32)
            y = y * w
        if HAS_BIAS:
            bias = tl.load(b_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            y = y + bias
        if HAS_ADALN:
            b_idx = row // T
            t_idx = row % T
            sh = tl.load(
                shift_ptr + b_idx * stride_shift_b + t_idx * stride_shift_t + cols,
                mask=mask,
                other=0.0,
            ).to(tl.float32)
            sc = tl.load(
                scale_ptr + b_idx * stride_scale_b + t_idx * stride_scale_t + cols,
                mask=mask,
                other=0.0,
            ).to(tl.float32)
            y = y * (1.0 + sc) + sh

        abs_y = tl.where(mask, tl.abs(y), 0.0)
        amax = tl.max(abs_y, axis=0)
        row_scale = tl.maximum(amax / 127.0, 1e-8)
        q = tl.clamp(libdevice.rint(y / row_scale), -127.0, 127.0).to(tl.int8)

        tl.store(out_q_ptr + row * stride_out_row + cols, q, mask=mask)
        tl.store(out_scale_ptr + row, row_scale)

    @triton.jit
    def _fused_ln_adaln_quant_int8_tiled_kernel(
        x_ptr,
        w_ptr,
        b_ptr,
        shift_ptr,
        scale_ptr,
        out_q_ptr,
        out_scale_ptr,
        stride_x_row,
        stride_out_row,
        stride_shift_b,
        stride_shift_t,
        stride_scale_b,
        stride_scale_t,
        T,
        C,
        eps,
        HAS_WEIGHT: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        HAS_ADALN: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        b_idx = row // T
        t_idx = row % T
        row_x_ptr = x_ptr + row * stride_x_row
        row_out_ptr = out_q_ptr + row * stride_out_row

        # Pass 1: mean and sum-of-squares (Welford/two-pass over tiles in L1/L2)
        sum_x = 0.0
        for off in range(0, C, BLOCK_SIZE):
            cols = off + tl.arange(0, BLOCK_SIZE)
            mask = cols < C
            x = tl.load(row_x_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            sum_x += tl.sum(x, axis=0)
        mean = sum_x / C

        sum_sq = 0.0
        for off in range(0, C, BLOCK_SIZE):
            cols = off + tl.arange(0, BLOCK_SIZE)
            mask = cols < C
            x = tl.load(row_x_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            diff = tl.where(mask, x - mean, 0.0)
            sum_sq += tl.sum(diff * diff, axis=0)
        rstd = tl.math.rsqrt(sum_sq / C + eps)

        # Pass 2: compute amax after affine/AdaLN
        amax = 0.0
        for off in range(0, C, BLOCK_SIZE):
            cols = off + tl.arange(0, BLOCK_SIZE)
            mask = cols < C
            x = tl.load(row_x_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            y = (x - mean) * rstd
            if HAS_WEIGHT:
                w = tl.load(w_ptr + cols, mask=mask, other=1.0).to(tl.float32)
                y = y * w
            if HAS_BIAS:
                bias = tl.load(b_ptr + cols, mask=mask, other=0.0).to(tl.float32)
                y = y + bias
            if HAS_ADALN:
                sh = tl.load(
                    shift_ptr + b_idx * stride_shift_b + t_idx * stride_shift_t + cols,
                    mask=mask,
                    other=0.0,
                ).to(tl.float32)
                sc = tl.load(
                    scale_ptr + b_idx * stride_scale_b + t_idx * stride_scale_t + cols,
                    mask=mask,
                    other=0.0,
                ).to(tl.float32)
                y = y * (1.0 + sc) + sh
            amax = tl.maximum(amax, tl.max(tl.where(mask, tl.abs(y), 0.0), axis=0))

        row_scale = tl.maximum(amax / 127.0, 1e-8)
        inv_scale = 1.0 / row_scale
        tl.store(out_scale_ptr + row, row_scale)

        # Pass 3: quantize and store INT8
        for off in range(0, C, BLOCK_SIZE):
            cols = off + tl.arange(0, BLOCK_SIZE)
            mask = cols < C
            x = tl.load(row_x_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            y = (x - mean) * rstd
            if HAS_WEIGHT:
                w = tl.load(w_ptr + cols, mask=mask, other=1.0).to(tl.float32)
                y = y * w
            if HAS_BIAS:
                bias = tl.load(b_ptr + cols, mask=mask, other=0.0).to(tl.float32)
                y = y + bias
            if HAS_ADALN:
                sh = tl.load(
                    shift_ptr + b_idx * stride_shift_b + t_idx * stride_shift_t + cols,
                    mask=mask,
                    other=0.0,
                ).to(tl.float32)
                sc = tl.load(
                    scale_ptr + b_idx * stride_scale_b + t_idx * stride_scale_t + cols,
                    mask=mask,
                    other=0.0,
                ).to(tl.float32)
                y = y * (1.0 + sc) + sh
            q = tl.clamp(libdevice.rint(y * inv_scale), -127.0, 127.0).to(tl.int8)
            tl.store(row_out_ptr + cols, q, mask=mask)

    @triton.jit
    def _fused_gelu_quant_int8_single_kernel(
        x_ptr,
        out_q_ptr,
        out_scale_ptr,
        stride_x_row,
        stride_out_row,
        C,
        BLOCK_SIZE: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_SIZE)
        mask = cols < C

        x = tl.load(x_ptr + row * stride_x_row + cols, mask=mask, other=0.0).to(tl.float32)
        y = 0.5 * x * (1.0 + tl.math.erf(x * 0.7071067811865476))

        abs_y = tl.where(mask, tl.abs(y), 0.0)
        amax = tl.max(abs_y, axis=0)
        row_scale = tl.maximum(amax / 127.0, 1e-8)
        q = tl.clamp(libdevice.rint(y / row_scale), -127.0, 127.0).to(tl.int8)

        tl.store(out_q_ptr + row * stride_out_row + cols, q, mask=mask)
        tl.store(out_scale_ptr + row, row_scale)

    @triton.jit
    def _fused_gelu_quant_int8_tiled_kernel(
        x_ptr,
        out_q_ptr,
        out_scale_ptr,
        stride_x_row,
        stride_out_row,
        C,
        BLOCK_SIZE: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        row_x_ptr = x_ptr + row * stride_x_row
        row_out_ptr = out_q_ptr + row * stride_out_row

        amax = 0.0
        for off in range(0, C, BLOCK_SIZE):
            cols = off + tl.arange(0, BLOCK_SIZE)
            mask = cols < C
            x = tl.load(row_x_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            y = 0.5 * x * (1.0 + tl.math.erf(x * 0.7071067811865476))
            amax = tl.maximum(amax, tl.max(tl.where(mask, tl.abs(y), 0.0), axis=0))

        row_scale = tl.maximum(amax / 127.0, 1e-8)
        inv_scale = 1.0 / row_scale
        tl.store(out_scale_ptr + row, row_scale)

        for off in range(0, C, BLOCK_SIZE):
            cols = off + tl.arange(0, BLOCK_SIZE)
            mask = cols < C
            x = tl.load(row_x_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            y = 0.5 * x * (1.0 + tl.math.erf(x * 0.7071067811865476))
            q = tl.clamp(libdevice.rint(y * inv_scale), -127.0, 127.0).to(tl.int8)
            tl.store(row_out_ptr + cols, q, mask=mask)

    @triton.jit
    def _fused_row_quant_int8_single_kernel(
        x_ptr,
        out_q_ptr,
        out_scale_ptr,
        stride_x_row,
        stride_out_row,
        C,
        BLOCK_SIZE: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_SIZE)
        mask = cols < C

        x = tl.load(x_ptr + row * stride_x_row + cols, mask=mask, other=0.0).to(tl.float32)
        amax = tl.max(tl.where(mask, tl.abs(x), 0.0), axis=0)
        row_scale = tl.maximum(amax / 127.0, 1e-8)
        q = tl.clamp(libdevice.rint(x / row_scale), -127.0, 127.0).to(tl.int8)

        tl.store(out_q_ptr + row * stride_out_row + cols, q, mask=mask)
        tl.store(out_scale_ptr + row, row_scale)

    @triton.jit
    def _fused_row_quant_int8_tiled_kernel(
        x_ptr,
        out_q_ptr,
        out_scale_ptr,
        stride_x_row,
        stride_out_row,
        C,
        BLOCK_SIZE: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        row_x_ptr = x_ptr + row * stride_x_row
        row_out_ptr = out_q_ptr + row * stride_out_row

        amax = 0.0
        for off in range(0, C, BLOCK_SIZE):
            cols = off + tl.arange(0, BLOCK_SIZE)
            mask = cols < C
            x = tl.load(row_x_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            amax = tl.maximum(amax, tl.max(tl.where(mask, tl.abs(x), 0.0), axis=0))

        row_scale = tl.maximum(amax / 127.0, 1e-8)
        inv_scale = 1.0 / row_scale
        tl.store(out_scale_ptr + row, row_scale)

        for off in range(0, C, BLOCK_SIZE):
            cols = off + tl.arange(0, BLOCK_SIZE)
            mask = cols < C
            x = tl.load(row_x_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            q = tl.clamp(libdevice.rint(x * inv_scale), -127.0, 127.0).to(tl.int8)
            tl.store(row_out_ptr + cols, q, mask=mask)

    @triton.jit
    def _fused_row_quant_fp8_single_kernel(
        x_ptr,
        out_q_ptr,
        out_scale_ptr,
        stride_x_row,
        stride_out_row,
        C,
        BLOCK_SIZE: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_SIZE)
        mask = cols < C

        x = tl.load(x_ptr + row * stride_x_row + cols, mask=mask, other=0.0).to(tl.float32)
        amax = tl.max(tl.where(mask, tl.abs(x), 0.0), axis=0)
        row_scale = tl.maximum(amax / 448.0, 1e-12)
        q = tl.clamp(x / row_scale, -448.0, 448.0).to(tl.float8e4nv)

        tl.store(out_q_ptr + row * stride_out_row + cols, q, mask=mask)
        tl.store(out_scale_ptr + row, row_scale)

    @triton.jit
    def _fused_row_quant_fp8_tiled_kernel(
        x_ptr,
        out_q_ptr,
        out_scale_ptr,
        stride_x_row,
        stride_out_row,
        C,
        BLOCK_SIZE: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        row_x_ptr = x_ptr + row * stride_x_row
        row_out_ptr = out_q_ptr + row * stride_out_row

        amax = 0.0
        for off in range(0, C, BLOCK_SIZE):
            cols = off + tl.arange(0, BLOCK_SIZE)
            mask = cols < C
            x = tl.load(row_x_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            amax = tl.maximum(amax, tl.max(tl.where(mask, tl.abs(x), 0.0), axis=0))

        row_scale = tl.maximum(amax / 448.0, 1e-12)
        inv_scale = 1.0 / row_scale
        tl.store(out_scale_ptr + row, row_scale)

        for off in range(0, C, BLOCK_SIZE):
            cols = off + tl.arange(0, BLOCK_SIZE)
            mask = cols < C
            x = tl.load(row_x_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            q = tl.clamp(x * inv_scale, -448.0, 448.0).to(tl.float8e4nv)
            tl.store(row_out_ptr + cols, q, mask=mask)

    @triton.jit
    def _fused_block128_quant_fp8_kernel(
        x_ptr,
        out_q_ptr,
        out_scale_ptr,
        stride_x_row,
        stride_out_row,
        stride_scale_row,
        K,
        BLOCK_K: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        k_blk = tl.program_id(1).to(tl.int64)
        cols = k_blk * BLOCK_K + tl.arange(0, BLOCK_K)
        mask = cols < K

        x = tl.load(x_ptr + row * stride_x_row + cols, mask=mask, other=0.0).to(tl.float32)
        amax = tl.max(tl.where(mask, tl.abs(x), 0.0), axis=0)
        scale = tl.maximum(amax / 448.0, 1e-12)
        q = tl.clamp(x / scale, -448.0, 448.0).to(tl.float8e4nv)

        tl.store(out_q_ptr + row * stride_out_row + cols, q, mask=mask)
        tl.store(out_scale_ptr + row * stride_scale_row + k_blk, scale)

    @triton.jit
    def _fp8_dequantize_block_kernel(
        w_ptr,
        s_ptr,
        out_ptr,
        N,
        K,
        stride_wn,
        stride_wk,
        stride_sn,
        stride_sk,
        stride_on,
        stride_ok,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_n = tl.program_id(0).to(tl.int64)
        pid_k = tl.program_id(1).to(tl.int64)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
        mask = (offs_n[:, None] < N) & (offs_k[None, :] < K)

        w = tl.load(
            w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        scale = tl.load(s_ptr + pid_n * stride_sn + pid_k * stride_sk).to(tl.float32)
        out = (w * scale).to(out_ptr.dtype.element_ty)
        tl.store(
            out_ptr + offs_n[:, None] * stride_on + offs_k[None, :] * stride_ok,
            out,
            mask=mask,
        )

    @triton.jit
    def _w8a8_block128_fp8_matmul_kernel(
        a_ptr,
        b_ptr,
        c_ptr,
        a_scale_ptr,
        b_scale_ptr,
        bias_ptr,
        M,
        N,
        K,
        stride_am,
        stride_ak,
        stride_bn,
        stride_bk,
        stride_cm,
        stride_cn,
        stride_asm,
        stride_ask,
        stride_bsn,
        stride_bsk,
        HAS_BIAS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GROUP_M: tl.constexpr,
    ):
        # Grouped ordering for L2 cache reuse across M/N tiles.
        pid = tl.program_id(0)
        num_pid_m = tl.cdiv(M, BLOCK_M)
        num_pid_n = tl.cdiv(N, BLOCK_N)
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + (pid % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

        offs_m = pid_m.to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n.to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        mask_m = offs_m < M
        mask_n = offs_n < N

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        num_k_blocks = tl.cdiv(K, BLOCK_K)
        # Weight scale block index along N (BLOCK_N divides 128)
        n_scale_idx = (pid_n * BLOCK_N) // 128

        for kb in range(0, num_k_blocks):
            k_cols = kb * BLOCK_K + offs_k
            mask_k = k_cols < K
            a = tl.load(
                a_ptr + offs_m[:, None] * stride_am + k_cols[None, :] * stride_ak,
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            )
            # Load b transposed as [BLOCK_K, BLOCK_N] from [N, K] row-major weight
            b = tl.load(
                b_ptr + offs_n[None, :] * stride_bn + k_cols[:, None] * stride_bk,
                mask=mask_n[None, :] & mask_k[:, None],
                other=0.0,
            )
            a_s = tl.load(
                a_scale_ptr + offs_m * stride_asm + kb * stride_ask,
                mask=mask_m,
                other=0.0,
            ).to(tl.float32)
            b_s = tl.load(
                b_scale_ptr + n_scale_idx * stride_bsn + kb * stride_bsk
            ).to(tl.float32)

            acc += tl.dot(a, b, out_dtype=tl.float32) * (a_s[:, None] * b_s)

        if HAS_BIAS:
            bias = tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
            acc = acc + bias[None, :]

        out = acc.to(c_ptr.dtype.element_ty)
        tl.store(
            c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn,
            out,
            mask=mask_m[:, None] & mask_n[None, :],
        )

    @triton.jit
    def _fused_int32_dequant_epilogue_kernel(
        acc_ptr,
        scale_a_ptr,
        scale_b_ptr,
        bias_ptr,
        out_ptr,
        M,
        N,
        stride_acc_m,
        stride_acc_n,
        stride_out_m,
        stride_out_n,
        HAS_BIAS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        pid_n = tl.program_id(1).to(tl.int64)
        offs_m = pid_m.to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n.to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_m = offs_m < M
        mask_n = offs_n < N
        mask = mask_m[:, None] & mask_n[None, :]

        acc = tl.load(
            acc_ptr + offs_m[:, None] * stride_acc_m + offs_n[None, :] * stride_acc_n,
            mask=mask,
            other=0,
        ).to(tl.float32)
        sa = tl.load(scale_a_ptr + offs_m, mask=mask_m, other=0.0).to(tl.float32)
        sb = tl.load(scale_b_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        y = acc * (sa[:, None] * sb[None, :])
        if HAS_BIAS:
            bias = tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
            y = y + bias[None, :]
        tl.store(
            out_ptr + offs_m[:, None] * stride_out_m + offs_n[None, :] * stride_out_n,
            y.to(out_ptr.dtype.element_ty),
            mask=mask,
        )

    @triton.jit
    def _fused_qk_rmsnorm_fwd_kernel(
        q_ptr,
        k_ptr,
        qw_ptr,
        kw_ptr,
        q_out_ptr,
        k_out_ptr,
        q_rstd_ptr,
        k_rstd_ptr,
        sq_b,
        sq_h,
        sq_t,
        sk_b,
        sk_h,
        sk_t,
        H,
        T,
        D,
        eps,
        SAVE_RSTD: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row_id = tl.program_id(0).to(tl.int64)
        is_k = tl.program_id(1)

        t = row_id % T
        bh = row_id // T
        h = bh % H
        b = bh // H

        cols = tl.arange(0, BLOCK_D)
        mask = cols < D

        if is_k == 0:
            x_ptr = q_ptr + b * sq_b + h * sq_h + t * sq_t + cols
            w_ptr = qw_ptr + cols
            out_ptr = q_out_ptr + row_id * D + cols
            rstd_ptr = q_rstd_ptr + row_id
        else:
            x_ptr = k_ptr + b * sk_b + h * sk_h + t * sk_t + cols
            w_ptr = kw_ptr + cols
            out_ptr = k_out_ptr + row_id * D + cols
            rstd_ptr = k_rstd_ptr + row_id

        x = tl.load(x_ptr, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr, mask=mask, other=1.0).to(tl.float32)
        ms = tl.sum(x * x, axis=0) / D
        rstd = tl.math.rsqrt(ms + eps)
        y = (x * rstd * w).to(out_ptr.dtype.element_ty)

        tl.store(out_ptr, y, mask=mask)
        if SAVE_RSTD:
            tl.store(rstd_ptr, rstd)

    @triton.jit
    def _fused_qk_rmsnorm_bwd_dx_kernel(
        dq_out_ptr,
        dk_out_ptr,
        q_ptr,
        k_ptr,
        qw_ptr,
        kw_ptr,
        q_rstd_ptr,
        k_rstd_ptr,
        dq_ptr,
        dk_ptr,
        sq_b,
        sq_h,
        sq_t,
        sk_b,
        sk_h,
        sk_t,
        sdqo_b,
        sdqo_h,
        sdqo_t,
        sdko_b,
        sdko_h,
        sdko_t,
        H,
        T,
        D,
        BLOCK_D: tl.constexpr,
    ):
        row_id = tl.program_id(0).to(tl.int64)
        is_k = tl.program_id(1)

        t = row_id % T
        bh = row_id // T
        h = bh % H
        b = bh // H

        cols = tl.arange(0, BLOCK_D)
        mask = cols < D

        if is_k == 0:
            x = tl.load(q_ptr + b * sq_b + h * sq_h + t * sq_t + cols, mask=mask, other=0.0).to(tl.float32)
            dy = tl.load(dq_out_ptr + b * sdqo_b + h * sdqo_h + t * sdqo_t + cols, mask=mask, other=0.0).to(tl.float32)
            w = tl.load(qw_ptr + cols, mask=mask, other=1.0).to(tl.float32)
            rstd = tl.load(q_rstd_ptr + row_id).to(tl.float32)
            dx_ptr = dq_ptr + row_id * D + cols
        else:
            x = tl.load(k_ptr + b * sk_b + h * sk_h + t * sk_t + cols, mask=mask, other=0.0).to(tl.float32)
            dy = tl.load(dk_out_ptr + b * sdko_b + h * sdko_h + t * sdko_t + cols, mask=mask, other=0.0).to(tl.float32)
            w = tl.load(kw_ptr + cols, mask=mask, other=1.0).to(tl.float32)
            rstd = tl.load(k_rstd_ptr + row_id).to(tl.float32)
            dx_ptr = dk_ptr + row_id * D + cols

        u = dy * w
        dot = tl.sum(tl.where(mask, u * x, 0.0), axis=0)
        dx = rstd * (u - (rstd * rstd / D) * dot * x)
        tl.store(dx_ptr, dx.to(dx_ptr.dtype.element_ty), mask=mask)


# =============================================================================
# Pure-PyTorch Exact Reference Implementations
# =============================================================================


def _ref_row_quant_int8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    x32 = x.float()
    amax = x32.abs().amax(dim=-1)
    row_scale = torch.clamp(amax / INT8_QMAX, min=INT8_MIN_SCALE)
    q = torch.round(x32 / row_scale.unsqueeze(-1)).clamp(-INT8_QMAX, INT8_QMAX).to(torch.int8)
    return q, row_scale


def _ref_row_quant_fp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    x32 = x.float()
    amax = x32.abs().amax(dim=-1)
    row_scale = torch.clamp(amax / FP8_E4M3_MAX, min=FP8_MIN_SCALE)
    q = (x32 / row_scale.unsqueeze(-1)).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    return q, row_scale


def _ref_block128_quant_fp8(x: torch.Tensor, block_k: int = 128) -> tuple[torch.Tensor, torch.Tensor]:
    orig_shape = x.shape
    K = orig_shape[-1]
    x2d = x.reshape(-1, K).float()
    M = x2d.shape[0]
    num_k = (K + block_k - 1) // block_k
    pad_k = num_k * block_k - K
    if pad_k > 0:
        x_padded = F.pad(x2d, (0, pad_k))
    else:
        x_padded = x2d
    x_blk = x_padded.view(M, num_k, block_k)
    amax = x_blk.abs().amax(dim=-1)
    scales = torch.clamp(amax / FP8_E4M3_MAX, min=FP8_MIN_SCALE)
    q_blk = (x_blk / scales.unsqueeze(-1)).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    q = q_blk.view(M, num_k * block_k)[:, :K].contiguous().view(orig_shape)
    return q, scales.view(*orig_shape[:-1], num_k)


def _ref_fp8_dequantize_block_128(
    weight_fp8: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    block_size: tuple[int, int] = (128, 128),
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    N, K = weight_fp8.shape
    bn, bk = block_size
    s = weight_scale_inv.float()
    s_exp = s.repeat_interleave(bn, dim=0)[:N].repeat_interleave(bk, dim=1)[:, :K]
    return (weight_fp8.float() * s_exp).to(out_dtype)


def _ref_layernorm_quant_int8(
    x: torch.Tensor,
    weight: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    eps: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor]:
    x32 = x.float()
    mean = x32.mean(dim=-1, keepdim=True)
    diff = x32 - mean
    var = (diff * diff).mean(dim=-1, keepdim=True)
    y = diff * torch.rsqrt(var + eps)
    if weight is not None:
        y = y * weight.float()
    if bias is not None:
        y = y + bias.float()
    return _ref_row_quant_int8(y)


def _ref_adaln_layernorm_quant_int8(
    x: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    weight: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    x32 = x.float()
    mean = x32.mean(dim=-1, keepdim=True)
    diff = x32 - mean
    var = (diff * diff).mean(dim=-1, keepdim=True)
    y = diff * torch.rsqrt(var + eps)
    if weight is not None:
        y = y * weight.float()
    if bias is not None:
        y = y + bias.float()
    y = y * (1.0 + scale.float()) + shift.float()
    return _ref_row_quant_int8(y)


def _ref_gelu_quant_int8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    x32 = x.float()
    y = 0.5 * x32 * (1.0 + torch.erf(x32 * _INV_SQRT2))
    return _ref_row_quant_int8(y)


def _ref_int32_dequant_epilogue(
    acc_int32: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    y = acc_int32.float() * (scale_a.float().view(-1, 1) * scale_b.float().view(1, -1))
    if bias is not None:
        y = y + bias.float().view(1, -1)
    return y.to(out_dtype)


def _ref_qk_rmsnorm(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    q32 = q.float()
    k32 = k.float()
    q_rstd = torch.rsqrt(q32.pow(2).mean(dim=-1, keepdim=True) + eps)
    k_rstd = torch.rsqrt(k32.pow(2).mean(dim=-1, keepdim=True) + eps)
    q_out = (q32 * q_rstd * q_weight.float()).to(q.dtype)
    k_out = (k32 * k_rstd * k_weight.float()).to(k.dtype)
    return q_out, k_out


# =============================================================================
# Public Dispatched Ops
# =============================================================================


def fused_layernorm_quant_int8(
    x: torch.Tensor,
    weight: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    eps: float = 1e-5,
    *,
    force_reference: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused LayerNorm + dynamic per-row symmetric INT8 quantization in a single HBM pass.

    Args:
        x: Input tensor of shape ``(..., C)``.
        weight: Optional affine scale of shape ``(C,)``.
        bias: Optional affine bias of shape ``(C,)``.
        eps: LayerNorm epsilon (``1e-5`` for Theta encoder blocks, ``1e-6`` for decoder blocks).
        force_reference: If True, execute the pure-PyTorch reference path even on CUDA.

    Returns:
        ``(q_x, row_scale)`` where ``q_x`` has shape ``x.shape`` (``torch.int8``) and
        ``row_scale`` has shape ``x.shape[:-1]`` (``torch.float32``).
    """
    if not _should_use_triton(x, force_reference):
        return _ref_layernorm_quant_int8(x, weight=weight, bias=bias, eps=eps)

    orig_shape = x.shape
    C = orig_shape[-1]
    x_2d = x.reshape(-1, C)
    if x_2d.stride(-1) != 1:
        x_2d = x_2d.contiguous()
    M = x_2d.shape[0]

    q_out = torch.empty((M, C), device=x.device, dtype=torch.int8)
    s_out = torch.empty((M,), device=x.device, dtype=torch.float32)

    dummy = x_2d
    w_ptr = weight.contiguous() if weight is not None else dummy
    b_ptr = bias.contiguous() if bias is not None else dummy

    if C <= 8192:
        block_size = triton.next_power_of_2(C)
        num_warps = 4 if block_size <= 1024 else (8 if block_size <= 4096 else 16)
        _fused_ln_adaln_quant_int8_kernel[(M,)](
            x_2d,
            w_ptr,
            b_ptr,
            dummy,
            dummy,
            q_out,
            s_out,
            x_2d.stride(0),
            q_out.stride(0),
            0,
            0,
            0,
            0,
            1,
            C,
            eps,
            HAS_WEIGHT=weight is not None,
            HAS_BIAS=bias is not None,
            HAS_ADALN=False,
            BLOCK_SIZE=block_size,
            num_warps=num_warps,
        )
    else:
        _fused_ln_adaln_quant_int8_tiled_kernel[(M,)](
            x_2d,
            w_ptr,
            b_ptr,
            dummy,
            dummy,
            q_out,
            s_out,
            x_2d.stride(0),
            q_out.stride(0),
            0,
            0,
            0,
            0,
            1,
            C,
            eps,
            HAS_WEIGHT=weight is not None,
            HAS_BIAS=bias is not None,
            HAS_ADALN=False,
            BLOCK_SIZE=2048,
            num_warps=8,
        )

    return q_out.view(orig_shape), s_out.view(orig_shape[:-1])


def fused_adaln_layernorm_quant_int8(
    x: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    weight: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
    *,
    force_reference: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused LayerNorm + DiT AdaLN-Zero ``ln(x) * (1 + scale) + shift`` + per-row INT8 quant.

    Supports both global ``[B, 1, C]`` and per-token ``[B, T, C]`` modulation tensors via
    zero-copy stride broadcasting.
    """
    if not _should_use_triton(x, force_reference):
        return _ref_adaln_layernorm_quant_int8(
            x, shift=shift, scale=scale, weight=weight, bias=bias, eps=eps
        )

    orig_shape = x.shape
    C = orig_shape[-1]
    if x.ndim == 2:
        B, T = 1, orig_shape[0]
    elif x.ndim == 3:
        B, T = orig_shape[0], orig_shape[1]
    else:
        B = int(math.prod(orig_shape[:-2]))
        T = orig_shape[-2]

    x_2d = x.reshape(B * T, C)
    if x_2d.stride(-1) != 1:
        x_2d = x_2d.contiguous()
    M = B * T

    shift_t, s_sh_b, s_sh_t = _broadcast_adaln_strides(shift, B, T, C)
    scale_t, s_sc_b, s_sc_t = _broadcast_adaln_strides(scale, B, T, C)

    q_out = torch.empty((M, C), device=x.device, dtype=torch.int8)
    s_out = torch.empty((M,), device=x.device, dtype=torch.float32)

    dummy = x_2d
    w_ptr = weight.contiguous() if weight is not None else dummy
    b_ptr = bias.contiguous() if bias is not None else dummy

    if C <= 8192:
        block_size = triton.next_power_of_2(C)
        num_warps = 4 if block_size <= 1024 else (8 if block_size <= 4096 else 16)
        _fused_ln_adaln_quant_int8_kernel[(M,)](
            x_2d,
            w_ptr,
            b_ptr,
            shift_t,
            scale_t,
            q_out,
            s_out,
            x_2d.stride(0),
            q_out.stride(0),
            s_sh_b,
            s_sh_t,
            s_sc_b,
            s_sc_t,
            T,
            C,
            eps,
            HAS_WEIGHT=weight is not None,
            HAS_BIAS=bias is not None,
            HAS_ADALN=True,
            BLOCK_SIZE=block_size,
            num_warps=num_warps,
        )
    else:
        _fused_ln_adaln_quant_int8_tiled_kernel[(M,)](
            x_2d,
            w_ptr,
            b_ptr,
            shift_t,
            scale_t,
            q_out,
            s_out,
            x_2d.stride(0),
            q_out.stride(0),
            s_sh_b,
            s_sh_t,
            s_sc_b,
            s_sc_t,
            T,
            C,
            eps,
            HAS_WEIGHT=weight is not None,
            HAS_BIAS=bias is not None,
            HAS_ADALN=True,
            BLOCK_SIZE=2048,
            num_warps=8,
        )

    return q_out.view(orig_shape), s_out.view(orig_shape[:-1])


def fused_gelu_quant_int8(
    x: torch.Tensor,
    *,
    force_reference: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused exact ``GELU(x)`` (``erf``) + dynamic per-row INT8 quantization.

    Eliminates materializing the ``[B, 2048, 4 * d_model]`` BF16 activation tensor in HBM
    before ``mlp.c_proj``.
    """
    if not _should_use_triton(x, force_reference):
        return _ref_gelu_quant_int8(x)

    orig_shape = x.shape
    C = orig_shape[-1]
    x_2d = x.reshape(-1, C)
    if x_2d.stride(-1) != 1:
        x_2d = x_2d.contiguous()
    M = x_2d.shape[0]

    q_out = torch.empty((M, C), device=x.device, dtype=torch.int8)
    s_out = torch.empty((M,), device=x.device, dtype=torch.float32)

    if C <= 4096:
        block_size = triton.next_power_of_2(C)
        num_warps = 4 if block_size <= 1024 else 8
        _fused_gelu_quant_int8_single_kernel[(M,)](
            x_2d,
            q_out,
            s_out,
            x_2d.stride(0),
            q_out.stride(0),
            C,
            BLOCK_SIZE=block_size,
            num_warps=num_warps,
        )
    else:
        _fused_gelu_quant_int8_tiled_kernel[(M,)](
            x_2d,
            q_out,
            s_out,
            x_2d.stride(0),
            q_out.stride(0),
            C,
            BLOCK_SIZE=2048,
            num_warps=8,
        )

    return q_out.view(orig_shape), s_out.view(orig_shape[:-1])


def fused_row_quant_int8(
    x: torch.Tensor,
    *,
    force_reference: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fast single-pass dynamic per-row symmetric INT8 (``[-127, 127]``) quantization."""
    if not _should_use_triton(x, force_reference):
        return _ref_row_quant_int8(x)

    orig_shape = x.shape
    C = orig_shape[-1]
    x_2d = x.reshape(-1, C)
    if x_2d.stride(-1) != 1:
        x_2d = x_2d.contiguous()
    M = x_2d.shape[0]

    q_out = torch.empty((M, C), device=x.device, dtype=torch.int8)
    s_out = torch.empty((M,), device=x.device, dtype=torch.float32)

    if C <= 8192:
        block_size = triton.next_power_of_2(C)
        num_warps = 4 if block_size <= 1024 else (8 if block_size <= 4096 else 16)
        _fused_row_quant_int8_single_kernel[(M,)](
            x_2d,
            q_out,
            s_out,
            x_2d.stride(0),
            q_out.stride(0),
            C,
            BLOCK_SIZE=block_size,
            num_warps=num_warps,
        )
    else:
        _fused_row_quant_int8_tiled_kernel[(M,)](
            x_2d,
            q_out,
            s_out,
            x_2d.stride(0),
            q_out.stride(0),
            C,
            BLOCK_SIZE=2048,
            num_warps=8,
        )

    return q_out.view(orig_shape), s_out.view(orig_shape[:-1])


def fused_row_quant_fp8(
    x: torch.Tensor,
    *,
    force_reference: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fast single-pass dynamic per-row FP8 (``float8_e4m3fn``, ``max=448.0``) quantization."""
    if not _should_use_triton(x, force_reference):
        return _ref_row_quant_fp8(x)

    orig_shape = x.shape
    C = orig_shape[-1]
    x_2d = x.reshape(-1, C)
    if x_2d.stride(-1) != 1:
        x_2d = x_2d.contiguous()
    M = x_2d.shape[0]

    q_out = torch.empty((M, C), device=x.device, dtype=torch.float8_e4m3fn)
    s_out = torch.empty((M,), device=x.device, dtype=torch.float32)

    if C <= 8192:
        block_size = triton.next_power_of_2(C)
        num_warps = 4 if block_size <= 1024 else (8 if block_size <= 4096 else 16)
        _fused_row_quant_fp8_single_kernel[(M,)](
            x_2d,
            q_out,
            s_out,
            x_2d.stride(0),
            q_out.stride(0),
            C,
            BLOCK_SIZE=block_size,
            num_warps=num_warps,
        )
    else:
        _fused_row_quant_fp8_tiled_kernel[(M,)](
            x_2d,
            q_out,
            s_out,
            x_2d.stride(0),
            q_out.stride(0),
            C,
            BLOCK_SIZE=2048,
            num_warps=8,
        )

    return q_out.view(orig_shape), s_out.view(orig_shape[:-1])


def fused_block128_quant_fp8(
    x: torch.Tensor,
    block_k: int = 128,
    *,
    force_reference: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dynamic per-row, per-128-column FP8 (``float8_e4m3fn``) activation quantization."""
    if not _should_use_triton(x, force_reference) or (block_k & (block_k - 1)) != 0:
        return _ref_block128_quant_fp8(x, block_k=block_k)

    orig_shape = x.shape
    K = orig_shape[-1]
    x_2d = x.reshape(-1, K)
    if x_2d.stride(-1) != 1:
        x_2d = x_2d.contiguous()
    M = x_2d.shape[0]
    num_k = (K + block_k - 1) // block_k

    q_out = torch.empty((M, K), device=x.device, dtype=torch.float8_e4m3fn)
    s_out = torch.empty((M, num_k), device=x.device, dtype=torch.float32)

    _fused_block128_quant_fp8_kernel[(M, num_k)](
        x_2d,
        q_out,
        s_out,
        x_2d.stride(0),
        q_out.stride(0),
        s_out.stride(0),
        K,
        BLOCK_K=block_k,
        num_warps=4,
    )
    return q_out.view(orig_shape), s_out.view(*orig_shape[:-1], num_k)


def fp8_dequantize_block_128(
    weight_fp8: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    block_size: tuple[int, int] = (128, 128),
    out_dtype: torch.dtype = torch.bfloat16,
    *,
    force_reference: bool = False,
) -> torch.Tensor:
    """Dequantize a block-scaled FP8 weight ``[N, K]`` with ``weight_scale_inv`` ``[N/bn, K/bk]``."""
    bn, bk = block_size
    if (
        not _should_use_triton(weight_fp8, force_reference)
        or (bn & (bn - 1)) != 0
        or (bk & (bk - 1)) != 0
    ):
        return _ref_fp8_dequantize_block_128(
            weight_fp8, weight_scale_inv, block_size=block_size, out_dtype=out_dtype
        )

    N, K = weight_fp8.shape
    w = weight_fp8.contiguous()
    s = weight_scale_inv.contiguous()
    out = torch.empty((N, K), device=w.device, dtype=out_dtype)

    grid = (triton.cdiv(N, bn), triton.cdiv(K, bk))
    _fp8_dequantize_block_kernel[grid](
        w,
        s,
        out,
        N,
        K,
        w.stride(0),
        w.stride(1),
        s.stride(0),
        s.stride(1),
        out.stride(0),
        out.stride(1),
        BLOCK_N=bn,
        BLOCK_K=bk,
        num_warps=4,
    )
    return out


def w8a8_block128_fp8_matmul(
    a_fp8: torch.Tensor,
    a_scale: torch.Tensor,
    b_fp8: torch.Tensor,
    b_scale_inv: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    out_dtype: torch.dtype = torch.bfloat16,
    *,
    force_reference: bool = False,
) -> torch.Tensor:
    """Block-128x128 FP8 GEMM ``a_fp8 @ b_fp8.T + bias`` with per-block scaling.

    Args:
        a_fp8: ``[M, K]`` ``float8_e4m3fn`` activations.
        a_scale: ``[M, ceil(K/128)]`` ``float32`` per-row-per-128-K scales.
        b_fp8: ``[N, K]`` ``float8_e4m3fn`` weights.
        b_scale_inv: ``[ceil(N/128), ceil(K/128)]`` ``float32`` per-128x128 weight scales.
    """
    M, K = a_fp8.shape
    N = b_fp8.shape[0]
    if not _should_use_triton(a_fp8, force_reference):
        # Exact reference: expand block scales and multiply in FP32
        num_k = a_scale.shape[1]
        a_s_exp = a_scale.float().repeat_interleave(128, dim=1)[:, :K]
        a_hat = a_fp8.float() * a_s_exp
        b_hat = _ref_fp8_dequantize_block_128(
            b_fp8, b_scale_inv, block_size=(128, 128), out_dtype=torch.float32
        )
        y = F.linear(a_hat, b_hat, bias.float() if bias is not None else None)
        return y.to(out_dtype)

    a_c = a_fp8.contiguous()
    b_c = b_fp8.contiguous()
    as_c = a_scale.contiguous()
    bs_c = b_scale_inv.contiguous()
    out = torch.empty((M, N), device=a_c.device, dtype=out_dtype)

    BLOCK_M = 64
    BLOCK_N = 64
    BLOCK_K = 128
    grid = (triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N),)
    bias_ptr = bias.contiguous() if bias is not None else out

    _w8a8_block128_fp8_matmul_kernel[grid](
        a_c,
        b_c,
        out,
        as_c,
        bs_c,
        bias_ptr,
        M,
        N,
        K,
        a_c.stride(0),
        a_c.stride(1),
        b_c.stride(0),
        b_c.stride(1),
        out.stride(0),
        out.stride(1),
        as_c.stride(0),
        as_c.stride(1),
        bs_c.stride(0),
        bs_c.stride(1),
        HAS_BIAS=bias is not None,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
        GROUP_M=8,
        num_warps=4,
        num_stages=3,
    )
    return out


def fused_int32_dequant_epilogue(
    acc_int32: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    out_dtype: torch.dtype = torch.bfloat16,
    *,
    force_reference: bool = False,
) -> torch.Tensor:
    """Fused INT32 GEMM epilogue: ``(acc * scale_a[:, None] * scale_b[None, :] + bias).to(out_dtype)``.

    Eliminates intermediate ``[M, N]`` FP32 allocations after ``torch._int_mm``.
    """
    if not _should_use_triton(acc_int32, force_reference):
        return _ref_int32_dequant_epilogue(
            acc_int32, scale_a, scale_b, bias=bias, out_dtype=out_dtype
        )

    M, N = acc_int32.shape
    acc_c = acc_int32.contiguous()
    sa_c = scale_a.reshape(M).contiguous()
    sb_c = scale_b.reshape(N).contiguous()
    out = torch.empty((M, N), device=acc_c.device, dtype=out_dtype)
    bias_ptr = bias.contiguous() if bias is not None else out

    BLOCK_M = 32
    BLOCK_N = 128
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
    _fused_int32_dequant_epilogue_kernel[grid](
        acc_c,
        sa_c,
        sb_c,
        bias_ptr,
        out,
        M,
        N,
        acc_c.stride(0),
        acc_c.stride(1),
        out.stride(0),
        out.stride(1),
        HAS_BIAS=bias is not None,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        num_warps=4,
    )
    return out


class _FusedQKRMSNormFn(torch.autograd.Function):
    """Autograd-enabled fused QK-RMSNorm matching Theta's FP32 ``RMSNorm``."""

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        eps: float,
        force_reference: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if q.ndim != 4 or k.ndim != 4 or q.shape != k.shape:
            raise ValueError(f"Expected 4D [B, H, T, D] q and k of equal shape, got {q.shape} and {k.shape}")
        B, H, T, D = q.shape
        use_triton = _should_use_triton(q, force_reference) and D <= 1024
        needs_grad = q.requires_grad or k.requires_grad or q_weight.requires_grad or k_weight.requires_grad

        if not use_triton:
            q32 = q.float()
            k32 = k.float()
            q_rstd = torch.rsqrt(q32.pow(2).mean(dim=-1, keepdim=True) + eps)
            k_rstd = torch.rsqrt(k32.pow(2).mean(dim=-1, keepdim=True) + eps)
            q_out = (q32 * q_rstd * q_weight.float()).to(q.dtype)
            k_out = (k32 * k_rstd * k_weight.float()).to(k.dtype)
            if needs_grad:
                ctx.save_for_backward(q, k, q_weight, k_weight, q_rstd.squeeze(-1), k_rstd.squeeze(-1))
                ctx.eps = eps
                ctx.force_reference = True
            return q_out, k_out

        q_in = q if q.stride(-1) == 1 else q.contiguous()
        k_in = k if k.stride(-1) == 1 else k.contiguous()
        qw_c = q_weight.contiguous()
        kw_c = k_weight.contiguous()

        q_out = torch.empty((B, H, T, D), device=q.device, dtype=q.dtype)
        k_out = torch.empty((B, H, T, D), device=k.device, dtype=k.dtype)
        if needs_grad:
            q_rstd = torch.empty((B, H, T), device=q.device, dtype=torch.float32)
            k_rstd = torch.empty((B, H, T), device=k.device, dtype=torch.float32)
        else:
            q_rstd = q_out
            k_rstd = k_out

        block_d = triton.next_power_of_2(D)
        grid = (B * H * T, 2)
        _fused_qk_rmsnorm_fwd_kernel[grid](
            q_in,
            k_in,
            qw_c,
            kw_c,
            q_out,
            k_out,
            q_rstd,
            k_rstd,
            q_in.stride(0),
            q_in.stride(1),
            q_in.stride(2),
            k_in.stride(0),
            k_in.stride(1),
            k_in.stride(2),
            H,
            T,
            D,
            eps,
            SAVE_RSTD=needs_grad,
            BLOCK_D=block_d,
            num_warps=4 if block_d <= 256 else 8,
        )

        if needs_grad:
            ctx.save_for_backward(q_in, k_in, qw_c, kw_c, q_rstd, k_rstd)
            ctx.eps = eps
            ctx.force_reference = False
        return q_out, k_out

    @staticmethod
    def backward(ctx, dq_out: torch.Tensor, dk_out: torch.Tensor):
        q, k, q_weight, k_weight, q_rstd, k_rstd = ctx.saved_tensors
        B, H, T, D = q.shape
        use_triton = (not ctx.force_reference) and _TRITON_AVAILABLE and q.is_cuda and D <= 1024

        dq = dk = dqw = dkw = None
        if not use_triton:
            if ctx.needs_input_grad[0] or ctx.needs_input_grad[2]:
                q32 = q.float()
                dy32 = dq_out.float()
                r = q_rstd.unsqueeze(-1)
                if ctx.needs_input_grad[0]:
                    u = dy32 * q_weight.float()
                    dot = (u * q32).sum(dim=-1, keepdim=True)
                    dq = (r * (u - (r * r / D) * dot * q32)).to(q.dtype)
                if ctx.needs_input_grad[2]:
                    dqw = (dy32 * q32 * r).sum(dim=(0, 1, 2)).to(q_weight.dtype)
            if ctx.needs_input_grad[1] or ctx.needs_input_grad[3]:
                k32 = k.float()
                dy32 = dk_out.float()
                r = k_rstd.unsqueeze(-1)
                if ctx.needs_input_grad[1]:
                    u = dy32 * k_weight.float()
                    dot = (u * k32).sum(dim=-1, keepdim=True)
                    dk = (r * (u - (r * r / D) * dot * k32)).to(k.dtype)
                if ctx.needs_input_grad[3]:
                    dkw = (dy32 * k32 * r).sum(dim=(0, 1, 2)).to(k_weight.dtype)
            return dq, dk, dqw, dkw, None, None

        if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
            dqo_in = dq_out if dq_out.stride(-1) == 1 else dq_out.contiguous()
            dko_in = dk_out if dk_out.stride(-1) == 1 else dk_out.contiguous()
            dq = torch.empty((B, H, T, D), device=q.device, dtype=q.dtype)
            dk = torch.empty((B, H, T, D), device=k.device, dtype=k.dtype)
            block_d = triton.next_power_of_2(D)
            _fused_qk_rmsnorm_bwd_dx_kernel[(B * H * T, 2)](
                dqo_in,
                dko_in,
                q,
                k,
                q_weight,
                k_weight,
                q_rstd,
                k_rstd,
                dq,
                dk,
                q.stride(0),
                q.stride(1),
                q.stride(2),
                k.stride(0),
                k.stride(1),
                k.stride(2),
                dqo_in.stride(0),
                dqo_in.stride(1),
                dqo_in.stride(2),
                dko_in.stride(0),
                dko_in.stride(1),
                dko_in.stride(2),
                H,
                T,
                D,
                BLOCK_D=block_d,
                num_warps=4 if block_d <= 256 else 8,
            )

        if ctx.needs_input_grad[2]:
            dqw = (dq_out.float() * q.float() * q_rstd.unsqueeze(-1)).sum(dim=(0, 1, 2)).to(q_weight.dtype)
        if ctx.needs_input_grad[3]:
            dkw = (dk_out.float() * k.float() * k_rstd.unsqueeze(-1)).sum(dim=(0, 1, 2)).to(k_weight.dtype)

        return dq, dk, dqw, dkw, None, None


def fused_qk_rmsnorm(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps: float = 1e-6,
    *,
    force_reference: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused FP32 QK-RMSNorm on ``[B, H, T, D]`` ``Q`` and ``K`` (with full autograd support).

    Handles non-contiguous ``Q``/``K`` slices directly from ``c_attn(x).split().view().transpose(1, 2)``
    and writes contiguous ``[B, H, T, D]`` tensors ready for ``F.scaled_dot_product_attention``.
    """
    return _FusedQKRMSNormFn.apply(q, k, q_weight, k_weight, eps, force_reference)
