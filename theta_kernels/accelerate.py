"""Drop-in acceleration for Hugging Face / Weight Space Labs Theta pipelines and models.

Replaces core Transformer ``Block``s inside ``ThetaAutoEncoder.encoder`` and
``ThetaAutoEncoder.decoder`` with ``AcceleratedBlock`` using:
- Fused LayerNorm / AdaLN-Zero + dynamic INT8 quantization before ``c_attn`` and ``c_fc``
- Fused FP32 QK-RMSNorm (with autograd backward) before bidirectional SDPA
- Fused exact GELU + dynamic INT8 quantization before ``mlp.c_proj``
- ``FastInt8W8A8Linear`` (``torch._int_mm``) or ``FastFp8W8A8Linear`` (``torch._scaled_mm`` /
  block-128x128 Triton FP8 GEMM) with full autograd backward for ``refine()`` and latent opt
- Optional ``torch.compile`` on the fixed-shape ``[B, 2048, d_model]`` encoder/decoder stacks

Non-core modules (AdaLN heads, positional embeddings, I/O projections, LAPE/description signal
modules, sampler) are never quantized, preserving 100% ``WeightSpacePipeline`` API parity.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .linear import FastFp8W8A8Linear, FastInt8W8A8Linear
from .triton_ops import (
    fused_adaln_layernorm_quant_int8,
    fused_gelu_quant_int8,
    fused_layernorm_quant_int8,
    fused_qk_rmsnorm,
)


@dataclass
class KernelConfig:
    """Configuration for ``accelerate_theta``."""

    mode: str = "auto"  # "auto" | "int8" | "fp8" | "bf16"
    backward_mode: str = "bf16"  # "bf16" | "int8" | "fp8"
    fuse_ops: bool = True
    compile_mode: Optional[str] = None
    fp8_use_fast_accum: bool = True
    fp8_repack_per_channel: bool = False
    compute_dtype: Optional[str] = "auto"  # "auto" | "fp16" | "bf16" | None


def _detect_linear_mode(linear: nn.Module) -> str:
    if isinstance(linear, FastInt8W8A8Linear):
        return "int8"
    if isinstance(linear, FastFp8W8A8Linear):
        return "fp8"
    w = getattr(linear, "weight", None)
    if w is not None:
        if hasattr(w, "qdata"):
            qdtype = w.qdata.dtype
            if qdtype == torch.int8:
                return "int8"
            if qdtype == torch.float8_e4m3fn:
                return "fp8"
        if isinstance(w, torch.Tensor):
            if w.dtype == torch.int8:
                return "int8"
            if w.dtype == torch.float8_e4m3fn:
                return "fp8"
    return "bf16"


def _convert_core_linear(linear: nn.Module, cfg: KernelConfig, resolved_mode: str) -> nn.Module:
    if resolved_mode == "int8":
        if cfg.backward_mode not in ("bf16", "int8"):
            raise ValueError(
                f"Invalid backward_mode={cfg.backward_mode!r} for INT8 mode (expected 'bf16' or 'int8')."
            )
        return FastInt8W8A8Linear.from_module(linear, backward_mode=cfg.backward_mode)
    if resolved_mode == "fp8":
        if cfg.backward_mode not in ("bf16", "fp8"):
            raise ValueError(
                f"Invalid backward_mode={cfg.backward_mode!r} for FP8 mode (expected 'bf16' or 'fp8')."
            )
        return FastFp8W8A8Linear.from_module(
            linear,
            backward_mode=cfg.backward_mode,
            use_fast_accum=cfg.fp8_use_fast_accum,
            repack_per_channel=cfg.fp8_repack_per_channel,
        )
    if resolved_mode == "bf16":
        return linear
    raise ValueError(f"Unsupported mode {resolved_mode!r}; expected 'auto', 'int8', 'fp8', or 'bf16'.")


class AcceleratedSelfAttention(nn.Module):
    """Drop-in replacement for Theta's ``SelfAttention`` with fused QK-RMSNorm and Tensor-Core linears."""

    def __init__(
        self,
        attn: nn.Module,
        cfg: KernelConfig,
        resolved_mode: str,
    ) -> None:
        super().__init__()
        self.c_attn = _convert_core_linear(attn.c_attn, cfg, resolved_mode)
        self.c_proj = _convert_core_linear(attn.c_proj, cfg, resolved_mode)
        self.q_norm = attn.q_norm
        self.k_norm = attn.k_norm
        self.n_head = int(attn.n_head)
        self.n_embd = int(attn.n_embd)
        self.fuse_ops = cfg.fuse_ops

    def _attend(self, qkv: torch.Tensor, B: int, T: int, C: int) -> torch.Tensor:
        hs = C // self.n_head
        q, k, v = qkv.split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, hs).transpose(1, 2)
        q = q.view(B, T, self.n_head, hs).transpose(1, 2)
        v = v.view(B, T, self.n_head, hs).transpose(1, 2)

        if self.fuse_ops:
            eps = float(getattr(self.q_norm, "eps", 1e-6))
            q, k = fused_qk_rmsnorm(q, k, self.q_norm.weight, self.k_norm.weight, eps=eps)
        else:
            q, k = self.q_norm(q), self.k_norm(k)

        y = F.scaled_dot_product_attention(q, k, v)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.c_proj(y)

    def forward_prequant(
        self,
        x_int8: torch.Tensor,
        x_scale: torch.Tensor,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        assert isinstance(self.c_attn, FastInt8W8A8Linear)
        B, T, C = x_int8.shape
        qkv = self.c_attn.forward_prequant(x_int8, x_scale, out_dtype=out_dtype)
        return self._attend(qkv, B, T, C)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.c_attn(x)
        return self._attend(qkv, B, T, C)


class AcceleratedMLP(nn.Module):
    """Drop-in replacement for Theta's ``MLP`` with fused GELU->INT8 quant and Tensor-Core linears."""

    def __init__(
        self,
        mlp: nn.Module,
        cfg: KernelConfig,
        resolved_mode: str,
    ) -> None:
        super().__init__()
        self.c_fc = _convert_core_linear(mlp.c_fc, cfg, resolved_mode)
        self.gelu = mlp.gelu
        self.c_proj = _convert_core_linear(mlp.c_proj, cfg, resolved_mode)
        self.fuse_ops = cfg.fuse_ops

    def _gelu_and_proj(self, h: torch.Tensor) -> torch.Tensor:
        if (
            self.fuse_ops
            and isinstance(self.c_proj, FastInt8W8A8Linear)
            and not (torch.is_grad_enabled() and h.requires_grad)
        ):
            q_h, s_h = fused_gelu_quant_int8(h)
            return self.c_proj.forward_prequant(q_h, s_h, out_dtype=h.dtype)
        return self.c_proj(self.gelu(h))

    def forward_prequant(
        self,
        x_int8: torch.Tensor,
        x_scale: torch.Tensor,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        assert isinstance(self.c_fc, FastInt8W8A8Linear)
        h = self.c_fc.forward_prequant(x_int8, x_scale, out_dtype=out_dtype)
        return self._gelu_and_proj(h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.c_fc(x)
        return self._gelu_and_proj(h)


class AcceleratedBlock(nn.Module):
    """Drop-in replacement for Theta's ``Block`` (both encoder and AdaLN-Zero decoder).

    In inference mode with INT8 core linears and ``fuse_ops=True``, fuses:
    - ``ln_1`` (+ ``adaln``) + INT8 row quantization -> ``attn.c_attn.forward_prequant``
    - ``q_norm`` + ``k_norm`` -> ``fused_qk_rmsnorm``
    - ``ln_2`` (+ ``adaln``) + INT8 row quantization -> ``mlp.c_fc.forward_prequant``
    - ``gelu`` + INT8 row quantization -> ``mlp.c_proj.forward_prequant``

    When autograd is active (e.g., ``refine()`` or latent optimization), preserves full
    differentiability through LayerNorm, AdaLN, GELU, ``fused_qk_rmsnorm``, and the custom
    ``FastInt8W8A8Linear`` / ``FastFp8W8A8Linear`` autograd backward passes.
    """

    def __init__(
        self,
        block: nn.Module,
        cfg: KernelConfig,
        resolved_mode: str,
    ) -> None:
        super().__init__()
        self.ln_1 = block.ln_1
        self.attn = AcceleratedSelfAttention(block.attn, cfg, resolved_mode)
        self.ln_2 = block.ln_2
        self.mlp = AcceleratedMLP(block.mlp, cfg, resolved_mode)
        self.adaln = block.adaln
        self.fuse_ops = cfg.fuse_ops

    def _can_use_prequant_int8(self, x: torch.Tensor, condition: Optional[torch.Tensor]) -> bool:
        if not self.fuse_ops:
            return False
        if not (
            isinstance(self.attn.c_attn, FastInt8W8A8Linear)
            and isinstance(self.mlp.c_fc, FastInt8W8A8Linear)
        ):
            return False
        if torch.is_grad_enabled():
            if x.requires_grad:
                return False
            if condition is not None and condition.requires_grad:
                return False
        return True

    def forward(
        self,
        x: torch.Tensor,
        condition: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        use_prequant = self._can_use_prequant_int8(x, condition)

        if condition is None:
            if use_prequant:
                q_h, s_h = fused_layernorm_quant_int8(
                    x,
                    weight=self.ln_1.weight,
                    bias=self.ln_1.bias,
                    eps=float(self.ln_1.eps),
                )
                x = x + self.attn.forward_prequant(q_h, s_h, out_dtype=x.dtype)
                q_h, s_h = fused_layernorm_quant_int8(
                    x,
                    weight=self.ln_2.weight,
                    bias=self.ln_2.bias,
                    eps=float(self.ln_2.eps),
                )
                return x + self.mlp.forward_prequant(q_h, s_h, out_dtype=x.dtype)

            x = x + self.attn(self.ln_1(x))
            return x + self.mlp(self.ln_2(x))

        assert self.adaln is not None
        shift_1, scale_1, gate_1, shift_2, scale_2, gate_2 = self.adaln(condition)

        if use_prequant:
            q_h, s_h = fused_adaln_layernorm_quant_int8(
                x,
                shift=shift_1,
                scale=scale_1,
                weight=self.ln_1.weight,
                bias=self.ln_1.bias,
                eps=float(self.ln_1.eps),
            )
            x = x + gate_1 * self.attn.forward_prequant(q_h, s_h, out_dtype=x.dtype)
            q_h, s_h = fused_adaln_layernorm_quant_int8(
                x,
                shift=shift_2,
                scale=scale_2,
                weight=self.ln_2.weight,
                bias=self.ln_2.bias,
                eps=float(self.ln_2.eps),
            )
            return x + gate_2 * self.mlp.forward_prequant(q_h, s_h, out_dtype=x.dtype)

        h = self.ln_1(x) * (1 + scale_1) + shift_1
        x = x + gate_1 * self.attn(h)
        h = self.ln_2(x) * (1 + scale_2) + shift_2
        return x + gate_2 * self.mlp(h)


def _extract_autoencoder(target: Any) -> nn.Module:
    """Resolve ``WeightSpacePipeline``, ``ThetaModel``, or ``ThetaAutoEncoder`` to ``ThetaAutoEncoder``."""
    obj = target
    if hasattr(obj, "model") and isinstance(obj.model, nn.Module):
        obj = obj.model
    if hasattr(obj, "autoencoder") and isinstance(obj.autoencoder, nn.Module):
        obj = obj.autoencoder
    if not (hasattr(obj, "encoder") and hasattr(obj, "decoder")):
        raise TypeError(
            f"Expected WeightSpacePipeline, ThetaModel, or ThetaAutoEncoder, got {type(target).__name__}"
        )
    return obj


def _get_gpt_stack(theta_transformer: nn.Module) -> tuple[str, nn.Module]:
    """Return ``(attr_name, gpt_transformer)`` for ``ThetaTransformer`` (``transformer`` or ``backbone``)."""
    for attr in ("transformer", "backbone"):
        sub = getattr(theta_transformer, attr, None)
        if isinstance(sub, nn.Module) and hasattr(sub, "transformer") and isinstance(sub.transformer, nn.ModuleList):
            return attr, sub
    raise AttributeError(
        f"Could not locate GPTTransformer stack (.transformer or .backbone) on {type(theta_transformer).__name__}"
    )


def _infer_model_mode(autoencoder: nn.Module) -> str:
    for side in (autoencoder.encoder, autoencoder.decoder):
        _, gpt = _get_gpt_stack(side)
        if len(gpt.transformer) > 0:
            blk = gpt.transformer[0]
            if hasattr(blk, "attn") and hasattr(blk.attn, "c_attn"):
                detected = _detect_linear_mode(blk.attn.c_attn)
                if detected != "bf16":
                    return detected
    return "bf16"


def _resolve_turing_compute_dtype(autoencoder: nn.Module, compute_dtype: Optional[str]) -> Optional[torch.dtype]:
    """Resolve optional compute/epilogue dtype cast (auto-promotes BF16 -> FP16 on Turing SM < 8.0).

    Turing GPUs (SM 7.5, e.g. RTX 2080 Ti / T4) lack native BF16 Tensor Cores and fall back to
    software BF16 GEMMs and O(T^2) MATH SDPA. Casting the autoencoder's non-core compute/epilogue
    dtype to FP16 unlocks native FP16 HMMA Tensor Cores, Cutlass Memory-Efficient SDPA, and
    105+ TOPS INT8 IMMA Tensor Cores while preserving INT8/FP32 weight buffers.
    """
    if compute_dtype is None:
        return None
    if compute_dtype == "fp16":
        return torch.float16
    if compute_dtype == "bf16":
        return torch.bfloat16
    if compute_dtype != "auto":
        raise ValueError(
            f"Unsupported compute_dtype={compute_dtype!r}; expected 'auto', 'fp16', 'bf16', or None."
        )
    try:
        param = next(autoencoder.parameters())
    except StopIteration:
        return None
    if param.device.type == "cuda" and torch.cuda.is_available():
        cc = torch.cuda.get_device_capability(param.device)
        out_layer = getattr(getattr(autoencoder, "encoder", None), "output_layer", None)
        cur_dtype = out_layer.weight.dtype if (out_layer is not None and hasattr(out_layer, "weight")) else param.dtype
        if cc < (8, 0) and cur_dtype == torch.bfloat16:
            return torch.float16
    return None


def accelerate_theta(
    pipeline: Any,
    mode: str = "auto",
    backward_mode: str = "bf16",
    fuse_ops: bool = True,
    compile_mode: Optional[str] = None,
    *,
    fp8_repack_per_channel: bool = False,
    compute_dtype: Optional[str] = "auto",
    config: Optional[KernelConfig] = None,
) -> Any:
    """Accelerate a Theta ``WeightSpacePipeline`` or ``ThetaModel`` in-place with fused kernels.

    Args:
        pipeline: Loaded ``WeightSpacePipeline``, ``ThetaModel``, or ``ThetaAutoEncoder``.
        mode: Core linear kernel backend: ``"auto"`` (detect from loaded checkpoint),
            ``"int8"`` (``FastInt8W8A8Linear``), ``"fp8"`` (``FastFp8W8A8Linear``),
            or ``"bf16"`` (keep existing linears, apply QK-RMSNorm fusion and optional compile).
        backward_mode: Autograd backward path for quantized linears:
            ``"bf16"`` (exact dequantized ``dY @ W``, default) or ``"int8"`` / ``"fp8"``
            for quantized Tensor-Core backward during ``refine()`` and latent optimization.
        fuse_ops: Enable fused LayerNorm/AdaLN->INT8, GELU->INT8, and QK-RMSNorm kernels.
        compile_mode: Optional ``torch.compile`` mode (e.g. ``"default"``, ``"reduce-overhead"``,
            ``"max-autotune-no-cudagraphs"``) applied to the fixed-shape encoder/decoder stacks.
        compute_dtype: Non-core compute/epilogue dtype: ``"auto"`` (automatically promotes
            ``bfloat16`` to ``float16`` on Turing SM < 8.0 GPUs such as RTX 2080 Ti / T4,
            leaving Ampere/Ada/Hopper/Blackwell unchanged), ``"fp16"``, ``"bf16"``, or ``None``.
        config: Optional ``KernelConfig`` instance (overrides individual keyword arguments).

    Returns:
        The same ``pipeline`` (or ``ThetaModel``) instance with accelerated Transformer blocks.
    """
    cfg = (
        config
        if config is not None
        else KernelConfig(
            mode=mode,
            backward_mode=backward_mode,
            fuse_ops=fuse_ops,
            compile_mode=compile_mode,
            fp8_repack_per_channel=fp8_repack_per_channel,
            compute_dtype=compute_dtype,
        )
    )
    autoencoder = _extract_autoencoder(pipeline)
    resolved_mode = _infer_model_mode(autoencoder) if cfg.mode == "auto" else cfg.mode
    if resolved_mode not in ("int8", "fp8", "bf16"):
        raise ValueError(f"Unsupported mode {resolved_mode!r}; expected 'auto', 'int8', 'fp8', or 'bf16'.")

    resolved_cfg = KernelConfig(
        mode=resolved_mode,
        backward_mode=cfg.backward_mode,
        fuse_ops=cfg.fuse_ops,
        compile_mode=cfg.compile_mode,
        fp8_use_fast_accum=cfg.fp8_use_fast_accum,
        fp8_repack_per_channel=cfg.fp8_repack_per_channel,
        compute_dtype=cfg.compute_dtype,
    )

    for side in (autoencoder.encoder, autoencoder.decoder):
        attr_name, gpt = _get_gpt_stack(side)
        new_blocks = nn.ModuleList(
            [AcceleratedBlock(blk, resolved_cfg, resolved_mode) for blk in gpt.transformer]
        )
        gpt.transformer = new_blocks

    target_dtype = _resolve_turing_compute_dtype(autoencoder, resolved_cfg.compute_dtype)
    if target_dtype is not None:
        autoencoder.to(dtype=target_dtype)

    if resolved_cfg.compile_mode is not None:
        for side in (autoencoder.encoder, autoencoder.decoder):
            attr_name, gpt = _get_gpt_stack(side)
            compiled = torch.compile(gpt, mode=resolved_cfg.compile_mode)
            setattr(side, attr_name, compiled)

    setattr(pipeline, "_theta_kernel_config", resolved_cfg)
    return pipeline
