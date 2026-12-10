"""Fast Tensor-Core INT8 (W8A8) and FP8 (W8A8) linear layers with full autograd backward.

Designed for Theta's compute-bound core Transformer blocks (``c_attn``, ``c_proj``, ``c_fc``,
``mlp.c_proj`` at ``M = B * 2048`` tokens):
- ``FastInt8W8A8Linear``: ``torch._int_mm`` (cuBLASLt INT8 Tensor Cores) + fused Triton
  INT32 dequantize epilogue, accepting either raw activations or pre-quantized ``(q_x, s_x)``
  directly from fused LayerNorm/AdaLN/GELU kernels, with ``backward_mode in ("bf16", "int8")``.
- ``FastFp8W8A8Linear``: ``torch._scaled_mm`` (per-channel/per-tensor FP8 Tensor Cores) and
  block-128x128 Triton FP8 GEMM (for ``FineGrainedFP8`` checkpoints), with
  ``backward_mode in ("bf16", "fp8")``.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .triton_ops import (
    FP8_E4M3_MAX,
    FP8_MIN_SCALE,
    INT8_MIN_SCALE,
    INT8_QMAX,
    fp8_dequantize_block_128,
    fused_block128_quant_fp8,
    fused_int32_dequant_epilogue,
    fused_row_quant_fp8,
    fused_row_quant_int8,
    w8a8_block128_fp8_matmul,
)


def _safe_int_mm(a_int8: torch.Tensor, b_int8_t: torch.Tensor) -> torch.Tensor:
    """Execute ``a_int8 @ b_int8_t`` -> ``int32`` via ``torch._int_mm`` with alignment guards.

    On CUDA, cuBLASLt ``torch._int_mm`` requires ``M > 16`` and ``K % 8 == 0`` and ``N % 8 == 0``.
    Theta workloads always satisfy ``M = B * 2048`` and ``K, N % 128 == 0``; tiny unit tests
    with ``M <= 16`` are padded transparently.
    """
    M, K = a_int8.shape
    _, N = b_int8_t.shape
    if (K % 8) != 0 or (N % 8) != 0:
        return torch.matmul(a_int8.to(torch.int32), b_int8_t.to(torch.int32))
    if a_int8.is_cuda and M <= 16:
        pad_m = 32 - M
        a_pad = F.pad(a_int8, (0, 0, 0, pad_m))
        return torch._int_mm(a_pad, b_int8_t)[:M]
    return torch._int_mm(a_int8, b_int8_t)


def _scaled_mm_rowwise(
    a_fp8: torch.Tensor,
    b_fp8_t: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    bias: Optional[torch.Tensor],
    out_dtype: torch.dtype,
    use_fast_accum: bool = True,
) -> torch.Tensor:
    """Rowwise FP8 GEMM using ``torch._scaled_mm`` on CUDA and exact FP8 math on CPU."""
    M, K = a_fp8.shape
    _, N = b_fp8_t.shape

    if not a_fp8.is_cuda or (K % 16) != 0 or (N % 16) != 0:
        a_hat = a_fp8.float() * scale_a.float().view(M, 1)
        b_hat = b_fp8_t.float() * scale_b.float().view(1, N)
        y = torch.matmul(a_hat, b_hat)
        if bias is not None:
            y = y + bias.float().view(1, N)
        return y.to(out_dtype)

    sa = scale_a.float().reshape(M, 1).contiguous()
    if scale_b.numel() == 1:
        sb = scale_b.float().reshape(1, 1).expand(1, N).contiguous()
    else:
        sb = scale_b.float().reshape(1, N).contiguous()

    # cuBLASLt rowwise FP8 _scaled_mm requires bfloat16/float16 out_dtype on SM 8.9/9.0.
    mm_out_dtype = out_dtype if out_dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
    mm_bias = bias.to(mm_out_dtype).contiguous() if bias is not None else None

    out = torch._scaled_mm(
        a_fp8.contiguous(),
        b_fp8_t,
        scale_a=sa,
        scale_b=sb,
        bias=mm_bias,
        out_dtype=mm_out_dtype,
        use_fast_accum=use_fast_accum,
    )
    if out.dtype != out_dtype:
        out = out.to(out_dtype)
    return out


class _Int8W8A8LinearFn(torch.autograd.Function):
    """Autograd function for ``FastInt8W8A8Linear`` supporting exact BF16 or fast INT8 backward."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        bias: Optional[torch.Tensor],
        module: "FastInt8W8A8Linear",
    ) -> torch.Tensor:
        orig_shape = x.shape
        K = orig_shape[-1]
        out_dtype = x.dtype
        x_2d = x.reshape(-1, K)
        if x_2d.stride(-1) != 1:
            x_2d = x_2d.contiguous()

        x_i8, x_scale = fused_row_quant_int8(x_2d)
        acc = _safe_int_mm(x_i8, module.weight_int8.t())
        out_2d = fused_int32_dequant_epilogue(
            acc,
            x_scale,
            module.weight_scale,
            bias=bias,
            out_dtype=out_dtype,
        )

        ctx.module = module
        ctx.orig_shape = orig_shape
        ctx.has_bias = bias is not None
        ctx.bias_dtype = bias.dtype if bias is not None else None
        return out_2d.view(*orig_shape[:-1], module.out_features)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        module: FastInt8W8A8Linear = ctx.module
        orig_shape = ctx.orig_shape
        grad_dtype = grad_output.dtype
        dy_2d = grad_output.reshape(-1, module.out_features)
        if dy_2d.stride(-1) != 1:
            dy_2d = dy_2d.contiguous()

        dx = None
        if ctx.needs_input_grad[0]:
            if module.backward_mode == "int8":
                w_i8_t, w_scale_t = module._get_transposed_int8()
                dy_i8, dy_scale = fused_row_quant_int8(dy_2d)
                acc = _safe_int_mm(dy_i8, w_i8_t.t())
                dx_2d = fused_int32_dequant_epilogue(
                    acc,
                    dy_scale,
                    w_scale_t,
                    bias=None,
                    out_dtype=grad_dtype,
                )
            else:
                # Exact BF16/FP32 dequantized dX = dY @ W
                w_dequant = module.dequantize_weight(dtype=grad_dtype)
                dx_2d = torch.matmul(dy_2d, w_dequant)
            dx = dx_2d.view(orig_shape)

        dbias = None
        if ctx.has_bias and ctx.needs_input_grad[1]:
            dbias = dy_2d.sum(dim=0).to(ctx.bias_dtype)

        return dx, dbias, None


class FastInt8W8A8Linear(nn.Module):
    """Dynamic-activation INT8 W8A8 Tensor-Core Linear with full autograd backward.

    Stores per-output-channel symmetric INT8 weights (``weight_int8: [N, K] int8``,
    ``weight_scale: [N] fp32``). Lazily caches a re-quantized contiguous transpose
    ``(weight_int8_t: [K, N], weight_scale_t: [K])`` when ``backward_mode == "int8"``.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        backward_mode: str = "bf16",
    ) -> None:
        super().__init__()
        if backward_mode not in ("bf16", "int8"):
            raise ValueError(f"Unsupported backward_mode {backward_mode!r}; expected 'bf16' or 'int8'")
        self.in_features = in_features
        self.out_features = out_features
        self.backward_mode = backward_mode

        self.register_buffer(
            "weight_int8",
            torch.zeros((out_features, in_features), dtype=torch.int8),
        )
        self.register_buffer(
            "weight_scale",
            torch.ones((out_features,), dtype=torch.float32),
        )
        if bias:
            self.bias = nn.Parameter(torch.zeros((out_features,), dtype=torch.bfloat16))
        else:
            self.register_parameter("bias", None)

        # Lazily populated cache for INT8 backward (not persisted in state_dict)
        self._cached_weight_int8_t: Optional[torch.Tensor] = None
        self._cached_weight_scale_t: Optional[torch.Tensor] = None

    def _apply(self, fn):
        """Preserve int8/fp32 buffer dtypes across ``.to(dtype)`` while moving devices cleanly."""
        prev_device = self.weight_int8.device
        for key, buf in self._buffers.items():
            if buf is None:
                continue
            orig_dtype = buf.dtype
            new_buf = fn(buf)
            if new_buf.dtype != orig_dtype:
                new_buf = buf.to(device=new_buf.device, dtype=orig_dtype)
            self._buffers[key] = new_buf

        for key, param in self._parameters.items():
            if param is not None:
                with torch.no_grad():
                    param_applied = fn(param)
                if param_applied is not param:
                    self._parameters[key] = nn.Parameter(param_applied, requires_grad=param.requires_grad)

        if self.weight_int8.device != prev_device:
            self.invalidate_transpose_cache()
        return self

    def invalidate_transpose_cache(self) -> None:
        self._cached_weight_int8_t = None
        self._cached_weight_scale_t = None

    def dequantize_weight(self, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        """Dequantize ``[N, K]`` weight matrix to ``dtype``."""
        return (self.weight_int8.float() * self.weight_scale.unsqueeze(1)).to(dtype)

    def _get_transposed_int8(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Lazily build and cache per-input-channel INT8 ``W^T`` ``[K, N]`` for INT8 backward."""
        if (
            self._cached_weight_int8_t is not None
            and self._cached_weight_scale_t is not None
            and self._cached_weight_int8_t.device == self.weight_int8.device
        ):
            return self._cached_weight_int8_t, self._cached_weight_scale_t

        with torch.no_grad():
            w_t = (self.weight_int8.float() * self.weight_scale.unsqueeze(1)).t().contiguous()
            w_i8_t, w_scale_t = fused_row_quant_int8(w_t)
            self._cached_weight_int8_t = w_i8_t.contiguous()
            self._cached_weight_scale_t = w_scale_t.contiguous()
        return self._cached_weight_int8_t, self._cached_weight_scale_t

    def forward_prequant(
        self,
        x_int8: torch.Tensor,
        x_scale: torch.Tensor,
        out_dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        """Inference fast-path consuming pre-quantized ``(x_int8, x_scale)`` from fused LN/AdaLN/GELU."""
        orig_shape = x_int8.shape
        x_2d = x_int8.reshape(-1, self.in_features)
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()
        acc = _safe_int_mm(x_2d, self.weight_int8.t())
        out_2d = fused_int32_dequant_epilogue(
            acc,
            x_scale.reshape(-1),
            self.weight_scale,
            bias=self.bias,
            out_dtype=out_dtype,
        )
        return out_2d.view(*orig_shape[:-1], self.out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not torch.is_grad_enabled() or (
            not x.requires_grad and (self.bias is None or not self.bias.requires_grad)
        ):
            orig_shape = x.shape
            x_2d = x.reshape(-1, self.in_features)
            if x_2d.stride(-1) != 1:
                x_2d = x_2d.contiguous()
            x_i8, x_scale = fused_row_quant_int8(x_2d)
            acc = _safe_int_mm(x_i8, self.weight_int8.t())
            out_2d = fused_int32_dequant_epilogue(
                acc,
                x_scale,
                self.weight_scale,
                bias=self.bias,
                out_dtype=x.dtype,
            )
            return out_2d.view(*orig_shape[:-1], self.out_features)
        return _Int8W8A8LinearFn.apply(x, self.bias, self)

    @classmethod
    def from_module(
        cls,
        module: nn.Module,
        backward_mode: str = "bf16",
    ) -> "FastInt8W8A8Linear":
        """Convert an existing ``nn.Linear``, TorchAO INT8, CompressedTensors INT8, or ``FastInt8W8A8Linear``."""
        if isinstance(module, cls):
            module.backward_mode = backward_mode
            return module

        in_features = int(module.in_features)
        out_features = int(module.out_features)
        bias = getattr(module, "bias", None)
        layer = cls(
            in_features=in_features,
            out_features=out_features,
            bias=bias is not None,
            backward_mode=backward_mode,
        )

        with torch.no_grad():
            w = module.weight
            # Case 1: TorchAO Int8Tensor (or AffineQuantizedTensor with qdata + scale)
            if hasattr(w, "qdata") and hasattr(w, "scale") and w.qdata.dtype == torch.int8:
                q_w = w.qdata.detach().to(torch.int8).contiguous()
                s_w = w.scale.detach().to(torch.float32).reshape(-1)
                if s_w.numel() == 1:
                    s_w = s_w.expand(out_features).contiguous()
                elif s_w.numel() != out_features:
                    # Groupwise/blockwise fallback: dequantize and re-quantize per-channel
                    w_fp = w.dequantize().float()
                    q_w, s_w = _quantize_weight_per_channel_int8(w_fp)
                layer.weight_int8 = q_w
                layer.weight_scale = s_w.contiguous()
            # Case 2: CompressedTensors / raw int8 weight + weight_scale attribute
            elif isinstance(w, torch.Tensor) and w.dtype == torch.int8:
                q_w = w.detach().contiguous()
                raw_scale = getattr(module, "weight_scale", None)
                if raw_scale is None:
                    raw_scale = getattr(module, "weight_scale_inv", None)
                if raw_scale is None:
                    s_w = torch.ones((out_features,), device=q_w.device, dtype=torch.float32)
                else:
                    s_w = raw_scale.detach().to(device=q_w.device, dtype=torch.float32).reshape(-1)
                    if s_w.numel() == 1:
                        s_w = s_w.expand(out_features).contiguous()
                layer.weight_int8 = q_w
                layer.weight_scale = s_w.contiguous()
            # Case 3: Plain float/bf16/fp16 nn.Linear (or dequantizable wrapper)
            else:
                w_fp = w.dequantize().float() if hasattr(w, "dequantize") else w.detach().float()
                q_w, s_w = _quantize_weight_per_channel_int8(w_fp)
                layer.weight_int8 = q_w
                layer.weight_scale = s_w

            if bias is not None and layer.bias is not None:
                layer.bias.data = bias.detach().clone()

        return layer

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, backward_mode={self.backward_mode!r}"
        )


def _quantize_weight_per_channel_int8(w_fp32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    amax = w_fp32.abs().amax(dim=1)
    scale = torch.clamp(amax / INT8_QMAX, min=INT8_MIN_SCALE).contiguous()
    q = torch.round(w_fp32 / scale.unsqueeze(1)).clamp(-INT8_QMAX, INT8_QMAX).to(torch.int8).contiguous()
    return q, scale


def _quantize_weight_per_channel_fp8(w_fp32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    amax = w_fp32.abs().amax(dim=1)
    scale = torch.clamp(amax / FP8_E4M3_MAX, min=FP8_MIN_SCALE).contiguous()
    q = (w_fp32 / scale.unsqueeze(1)).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn).contiguous()
    return q, scale


class _Fp8W8A8LinearFn(torch.autograd.Function):
    """Autograd function for ``FastFp8W8A8Linear`` supporting exact BF16 or fast FP8 backward."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        bias: Optional[torch.Tensor],
        module: "FastFp8W8A8Linear",
    ) -> torch.Tensor:
        orig_shape = x.shape
        out_2d = module._forward_2d(x.reshape(-1, module.in_features), out_dtype=x.dtype)
        ctx.module = module
        ctx.orig_shape = orig_shape
        ctx.has_bias = bias is not None
        ctx.bias_dtype = bias.dtype if bias is not None else None
        return out_2d.view(*orig_shape[:-1], module.out_features)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        module: FastFp8W8A8Linear = ctx.module
        orig_shape = ctx.orig_shape
        grad_dtype = grad_output.dtype
        dy_2d = grad_output.reshape(-1, module.out_features)
        if dy_2d.stride(-1) != 1:
            dy_2d = dy_2d.contiguous()

        dx = None
        if ctx.needs_input_grad[0]:
            if module.backward_mode == "fp8":
                w_fp8_t, w_scale_t = module._get_transposed_fp8()
                dy_fp8, dy_scale = fused_row_quant_fp8(dy_2d)
                dx_2d = _scaled_mm_rowwise(
                    dy_fp8,
                    w_fp8_t.t(),
                    scale_a=dy_scale,
                    scale_b=w_scale_t,
                    bias=None,
                    out_dtype=grad_dtype,
                    use_fast_accum=module.use_fast_accum,
                )
            else:
                w_dequant = module.dequantize_weight(dtype=grad_dtype)
                dx_2d = torch.matmul(dy_2d, w_dequant)
            dx = dx_2d.view(orig_shape)

        dbias = None
        if ctx.has_bias and ctx.needs_input_grad[1]:
            dbias = dy_2d.sum(dim=0).to(ctx.bias_dtype)

        return dx, dbias, None


class FastFp8W8A8Linear(nn.Module):
    """Dynamic-activation FP8 (``float8_e4m3fn``) W8A8 Linear with full autograd backward.

    Supports both:
    - Per-channel / per-tensor FP8 weights via cuBLASLt ``torch._scaled_mm`` (Ada / Hopper / Blackwell).
    - Block-128x128 FP8 weights (``FineGrainedFP8`` / ``FP8Linear``) via Triton block-FP8 GEMM.

    Supports ``backward_mode="bf16"`` (exact dequantized ``dY @ W``) and ``backward_mode="fp8"``
    (quantized ``dY_fp8 @ W_fp8`` via ``torch._scaled_mm``).
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        block_size: Optional[tuple[int, int]] = None,
        backward_mode: str = "bf16",
        use_fast_accum: bool = True,
    ) -> None:
        super().__init__()
        if backward_mode not in ("bf16", "fp8"):
            raise ValueError(f"Unsupported backward_mode {backward_mode!r}; expected 'bf16' or 'fp8'")
        self.in_features = in_features
        self.out_features = out_features
        self.block_size = tuple(block_size) if block_size is not None else None
        self.backward_mode = backward_mode
        self.use_fast_accum = use_fast_accum

        self.register_buffer(
            "weight_fp8",
            torch.zeros((out_features, in_features), dtype=torch.float8_e4m3fn),
        )
        if self.block_size is None:
            scale_shape: tuple[int, ...] = (out_features,)
        else:
            bn, bk = self.block_size
            scale_shape = (
                (out_features + bn - 1) // bn,
                (in_features + bk - 1) // bk,
            )
        self.register_buffer(
            "weight_scale",
            torch.ones(scale_shape, dtype=torch.float32),
        )
        if bias:
            self.bias = nn.Parameter(torch.zeros((out_features,), dtype=torch.bfloat16))
        else:
            self.register_parameter("bias", None)

        self._cached_weight_fp8_t: Optional[torch.Tensor] = None
        self._cached_weight_scale_t: Optional[torch.Tensor] = None

    def _apply(self, fn):
        """Preserve float8_e4m3fn / fp32 buffer dtypes across ``.to(dtype)`` while moving devices."""
        prev_device = self.weight_fp8.device
        for key, buf in self._buffers.items():
            if buf is None:
                continue
            orig_dtype = buf.dtype
            new_buf = fn(buf)
            if new_buf.dtype != orig_dtype:
                new_buf = buf.to(device=new_buf.device, dtype=orig_dtype)
            self._buffers[key] = new_buf

        for key, param in self._parameters.items():
            if param is not None:
                with torch.no_grad():
                    param_applied = fn(param)
                if param_applied is not param:
                    self._parameters[key] = nn.Parameter(param_applied, requires_grad=param.requires_grad)

        if self.weight_fp8.device != prev_device:
            self.invalidate_transpose_cache()
        return self

    def invalidate_transpose_cache(self) -> None:
        self._cached_weight_fp8_t = None
        self._cached_weight_scale_t = None

    def dequantize_weight(self, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        """Dequantize ``[N, K]`` FP8 weight matrix to ``dtype``."""
        if self.block_size is not None:
            return fp8_dequantize_block_128(
                self.weight_fp8,
                self.weight_scale,
                block_size=self.block_size,
                out_dtype=dtype,
            )
        if self.weight_scale.ndim == 0 or self.weight_scale.numel() == 1:
            return (self.weight_fp8.float() * self.weight_scale.float()).to(dtype)
        return (self.weight_fp8.float() * self.weight_scale.float().unsqueeze(1)).to(dtype)

    def _get_transposed_fp8(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Lazily build and cache per-input-channel FP8 ``W^T`` ``[K, N]`` for FP8 backward."""
        if (
            self._cached_weight_fp8_t is not None
            and self._cached_weight_scale_t is not None
            and self._cached_weight_fp8_t.device == self.weight_fp8.device
        ):
            return self._cached_weight_fp8_t, self._cached_weight_scale_t

        with torch.no_grad():
            w_t = self.dequantize_weight(dtype=torch.float32).t().contiguous()
            w_fp8_t, w_scale_t = fused_row_quant_fp8(w_t)
            self._cached_weight_fp8_t = w_fp8_t.contiguous()
            self._cached_weight_scale_t = w_scale_t.contiguous()
        return self._cached_weight_fp8_t, self._cached_weight_scale_t

    def _forward_2d(self, x_2d: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
        if x_2d.stride(-1) != 1:
            x_2d = x_2d.contiguous()

        if self.block_size is not None and self.block_size == (128, 128):
            x_fp8, x_scale = fused_block128_quant_fp8(x_2d, block_k=128)
            return w8a8_block128_fp8_matmul(
                x_fp8,
                x_scale,
                self.weight_fp8,
                self.weight_scale,
                bias=self.bias,
                out_dtype=out_dtype,
            )

        if self.block_size is not None:
            # Non-128 block size fallback: dequantize and matmul
            w_dq = self.dequantize_weight(dtype=out_dtype)
            return F.linear(x_2d.to(out_dtype), w_dq, self.bias.to(out_dtype) if self.bias is not None else None)

        x_fp8, x_scale = fused_row_quant_fp8(x_2d)
        return _scaled_mm_rowwise(
            x_fp8,
            self.weight_fp8.t(),
            scale_a=x_scale,
            scale_b=self.weight_scale,
            bias=self.bias,
            out_dtype=out_dtype,
            use_fast_accum=self.use_fast_accum,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not torch.is_grad_enabled() or (
            not x.requires_grad and (self.bias is None or not self.bias.requires_grad)
        ):
            orig_shape = x.shape
            out_2d = self._forward_2d(x.reshape(-1, self.in_features), out_dtype=x.dtype)
            return out_2d.view(*orig_shape[:-1], self.out_features)
        return _Fp8W8A8LinearFn.apply(x, self.bias, self)

    @classmethod
    def from_module(
        cls,
        module: nn.Module,
        backward_mode: str = "bf16",
        use_fast_accum: bool = True,
        repack_per_channel: bool = False,
    ) -> "FastFp8W8A8Linear":
        """Convert ``FP8Linear`` (FineGrainedFP8), TorchAO ``Float8Tensor``, CompressedTensors FP8, or ``nn.Linear``."""
        if isinstance(module, cls):
            module.backward_mode = backward_mode
            module.use_fast_accum = use_fast_accum
            return module

        in_features = int(module.in_features)
        out_features = int(module.out_features)
        bias = getattr(module, "bias", None)

        with torch.no_grad():
            w = module.weight
            # Case 1: FineGrainedFP8 (transformers FP8Linear) or raw float8 weight with weight_scale_inv / weight_scale
            if isinstance(w, torch.Tensor) and w.dtype == torch.float8_e4m3fn:
                raw_scale = getattr(module, "weight_scale_inv", None)
                if raw_scale is None:
                    raw_scale = getattr(module, "weight_scale", None)
                mod_block = getattr(module, "block_size", None)
                if mod_block is not None:
                    mod_block = (int(mod_block[0]), int(mod_block[1]))

                if mod_block is not None and raw_scale is not None and raw_scale.ndim == 2:
                    if repack_per_channel:
                        w_fp32 = fp8_dequantize_block_128(
                            w.detach(), raw_scale.detach().float(), block_size=mod_block, out_dtype=torch.float32
                        )
                        q_w, s_w = _quantize_weight_per_channel_fp8(w_fp32)
                        block_size = None
                    else:
                        q_w = w.detach().contiguous()
                        s_w = raw_scale.detach().to(torch.float32).contiguous()
                        block_size = mod_block
                else:
                    q_w = w.detach().contiguous()
                    if raw_scale is None:
                        s_w = torch.ones((out_features,), device=q_w.device, dtype=torch.float32)
                    else:
                        s_w = raw_scale.detach().to(device=q_w.device, dtype=torch.float32).reshape(-1)
                        if s_w.numel() == 1:
                            s_w = s_w.expand(out_features).contiguous()
                    block_size = None

            # Case 2: TorchAO Float8Tensor (qdata + scale)
            elif hasattr(w, "qdata") and hasattr(w, "scale") and w.qdata.dtype == torch.float8_e4m3fn:
                q_w = w.qdata.detach().contiguous()
                s_w = w.scale.detach().to(torch.float32)
                if s_w.ndim == 2 and s_w.shape[0] == out_features and s_w.shape[1] == 1:
                    s_w = s_w.reshape(out_features).contiguous()
                    block_size = None
                elif s_w.numel() == 1:
                    s_w = s_w.reshape(1).expand(out_features).contiguous()
                    block_size = None
                elif s_w.ndim == 1 and s_w.shape[0] == out_features:
                    s_w = s_w.contiguous()
                    block_size = None
                else:
                    w_fp32 = w.dequantize().float()
                    q_w, s_w = _quantize_weight_per_channel_fp8(w_fp32)
                    block_size = None

            # Case 3: Plain float/bf16/fp16 nn.Linear
            else:
                w_fp32 = w.dequantize().float() if hasattr(w, "dequantize") else w.detach().float()
                q_w, s_w = _quantize_weight_per_channel_fp8(w_fp32)
                block_size = None

            layer = cls(
                in_features=in_features,
                out_features=out_features,
                bias=bias is not None,
                block_size=block_size,
                backward_mode=backward_mode,
                use_fast_accum=use_fast_accum,
            )
            layer.weight_fp8 = q_w
            layer.weight_scale = s_w
            if bias is not None and layer.bias is not None:
                layer.bias.data = bias.detach().clone()

        return layer

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, block_size={self.block_size}, "
            f"backward_mode={self.backward_mode!r}, use_fast_accum={self.use_fast_accum}"
        )
