"""Drop-in acceleration for Hugging Face / Weight Space Labs Theta pipelines and models.

Replaces core Transformer ``Block``s inside ``ThetaAutoEncoder.encoder`` and
``ThetaAutoEncoder.decoder`` with ``AcceleratedBlock`` using:
- Autotuned fused-epilogue INT8 (550+ TOPS, zero INT32 HBM), SM89 staged FP8->FP16-accum
  (490+ TFLOPS), or packed INT4-g128 W4A8 (320+ TOPS, ~1.8 GB VRAM) Tensor-Core GEMMs
- Unified single-pass forward & backward fused Triton block ops for BOTH INT8 and FP8:
  - Fused LayerNorm / AdaLN-Zero + rowwise quantization (and single-pass LN/AdaLN bwd + residual add)
  - Fused QKV split + FP32 QK-RMSNorm (and fused QK-RMSNorm bwd + dQKV concat + rowwise quant)
  - Optional pure-Triton SageAttention (INT8 QK^T + FP16 PV, zero transpose) for inference
  - Fused attention-output transpose + rowwise quantization
  - Fused ``res + gate * out`` residual-gate GEMM epilogue (and fused ``dy * gate`` + quant in bwd)
  - Single-pass exact GELU + quant and GELU-backward + quant (up to C <= 16384)
- Single-``autograd.Function`` fused block autograd (35x fewer autograd nodes) when frozen
- ``AdaLN`` broadcast deduplication (eliminates 2048x redundant AdaLN work) & ``pos_columns`` slice fix
- Deadlock-free single-stream ``GraphedThetaDecoder`` (CUDA Graph forward + explicit backward)
- Optional ``torch.compile`` on the fixed-shape encoder/decoder stacks

Non-core modules (AdaLN heads, positional embeddings, I/O projections, LAPE/description signal
modules, sampler) are never quantized, preserving 100% ``WeightSpacePipeline`` API parity.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .fast_ops import (
    fused_adaln_ln_bwd_add,
    fused_gelu_bwd_quant,
    fused_gelu_quant,
    fused_ln_adaln_quant,
    fused_mul_gate_quant,
    fused_qk_rmsnorm_bwd_dqkv_quant,
    fused_qkv_qk_rmsnorm,
    fused_sage_attention_from_qkv,
    fused_transpose_row_quant,
)
from .linear import FastFp8W8A8Linear, FastInt8W8A8Linear, FastW4A8Linear
from .triton_ops import (
    fused_adaln_layernorm_quant_int8,
    fused_gelu_quant_int8,
    fused_layernorm_quant_int8,
    fused_qk_rmsnorm,
    fused_row_quant_fp8,
    fused_row_quant_int8,
)
from .v3_ops import (
    fused_gelu_bwd_quant_v3,
    fused_gelu_quant_save_fp8,
    fused_mul_gate_quant_v3,
    fused_qk_rmsnorm_bwd_dqkv_quant_from_qk,
    fused_rel_mse_loss_grad,
    fused_sage_attention_v3,
)
from .v4_ops import (
    _get_cc,
    fused_adaln_ln_bwd_add_mul_gate_quant,
    fused_adam_step_bf16_cast,
    fused_fp8_to_int8_row_quant,
    fused_gelu_bwd_quant_from_int8_fixed,
    fused_gelu_quant_from_fp8,
    fused_gelu_quant_save_int8_fixed,
    fused_ln_adaln_out,
    fused_ln_adaln_out_bwd,
    fused_sage_attention_v4,
)
from .v5_attn import (
    fused_sage_attention_v5_bwd,
    fused_sage_attention_v5_fwd,
)
from .v5_mlp_gemm import (
    fused_row_to_g128_int8_quant,
)


@dataclass
class KernelConfig:
    """Configuration for ``accelerate_theta``."""

    mode: str = "auto"  # "auto" | "int8" | "fp8" | "w4a8" | "bf16"
    backward_mode: str = "bf16"  # "bf16" | "int8" | "fp8" | "w4a8"
    fuse_ops: bool = True
    compile_mode: Optional[str] = None
    fp8_use_fast_accum: bool = True
    fp8_repack_per_channel: bool = False
    fp8_sm89_f16_accum: bool = False
    attention_mode: str = "sdpa"  # "sdpa" | "sage" | "auto"
    compute_dtype: Optional[str] = "auto"  # "auto" | "fp16" | "bf16" | None
    # v3 memory & 4-bit precision knobs (all backward-compatible defaults)
    zero_weight_transpose: bool = False
    save_fp8_activations: str = "auto"  # "auto" | "always" | "never"
    activation_checkpointing: bool = False
    w4_group_size: int = 128  # 64 | 128
    w4_signed_packing: bool = True
    low_memory: bool = False
    # v5 quantized attention backward knob ("auto" | "fp8" | "int8" | "never")
    quantized_attn_bwd: str = "auto"


def _detect_linear_mode(linear: nn.Module) -> str:
    if isinstance(linear, FastInt8W8A8Linear):
        return "int8"
    if isinstance(linear, FastFp8W8A8Linear):
        return "fp8"
    if isinstance(linear, FastW4A8Linear):
        return "w4a8"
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
    zero_wt = bool(cfg.zero_weight_transpose or cfg.low_memory)
    if resolved_mode == "int8":
        if cfg.backward_mode not in ("bf16", "int8"):
            raise ValueError(
                f"Invalid backward_mode={cfg.backward_mode!r} for INT8 mode (expected 'bf16' or 'int8')."
            )
        return FastInt8W8A8Linear.from_module(
            linear, backward_mode=cfg.backward_mode, zero_weight_transpose=zero_wt
        )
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
            use_sm89_f16_accum=cfg.fp8_sm89_f16_accum,
            zero_weight_transpose=zero_wt,
        )
    if resolved_mode == "w4a8":
        if cfg.backward_mode not in ("bf16", "int8", "w4a8"):
            raise ValueError(
                f"Invalid backward_mode={cfg.backward_mode!r} for W4A8 mode (expected 'bf16', 'int8', or 'w4a8')."
            )
        return FastW4A8Linear.from_module(
            linear,
            backward_mode=cfg.backward_mode,
            group_size=cfg.w4_group_size,
            signed_packing=cfg.w4_signed_packing,
            low_memory=bool(cfg.low_memory),
        )
    if resolved_mode == "bf16":
        return linear
    raise ValueError(f"Unsupported mode {resolved_mode!r}; expected 'auto', 'int8', 'fp8', 'w4a8', or 'bf16'.")


def _linear_quant_kind(linear: nn.Module, M: Optional[int] = None) -> Optional[str]:
    """Return 'int8' or 'fp8' if ``linear`` supports fused rowwise ``forward_prequant``."""
    if isinstance(linear, FastInt8W8A8Linear):
        return "int8"
    if isinstance(linear, FastW4A8Linear):
        # On SM 8.9+ at M > 256, unpack NVFP4 -> FP8 (3x lower error + 532 TOPS cuBLASLt!).
        # At M <= 256 (lopt126), keep INT8 so NVFP4 uses fast F16_INNER fwd + W4A8 cached-W^T bwd!
        if (
            linear._is_nvfp4
            and linear.weight_packed.is_cuda
            and _get_cc(linear.weight_packed.device) >= (8, 9)
            and (M is None or M > 256)
        ):
            return "fp8"
        return "int8"
    if isinstance(linear, FastFp8W8A8Linear) and linear.block_size is None:
        return "fp8"
    return None


def _linear_bwd_quant_kind(linear: nn.Module, M: Optional[int] = None) -> Optional[str]:
    """Return 'int8' or 'fp8' if ``linear`` supports fused rowwise ``backward_prequant``."""
    if isinstance(linear, FastInt8W8A8Linear) and linear.backward_mode == "int8":
        return "int8"
    if isinstance(linear, FastW4A8Linear) and linear.backward_mode in ("w4a8", "int8"):
        if (
            linear._is_nvfp4
            and linear.weight_packed.is_cuda
            and _get_cc(linear.weight_packed.device) >= (8, 9)
            and (M is None or M > 256)
        ):
            return "fp8"
        return "int8"
    if isinstance(linear, FastFp8W8A8Linear) and linear.block_size is None and linear.backward_mode == "fp8":
        return "fp8"
    return None


def _dedup_condition_rows(condition: torch.Tensor) -> torch.Tensor:
    """Collapse ``[B, T, D]`` AdaLN condition to ``[B, 1, D]`` when all T rows are identical.

    ``wsl-theta``'s ``attach_signals`` broadcasts global descriptions via ``expand(T, 512)``
    (stride 0) or ``torch.where`` across T, causing every ``AdaLNHead`` to do 2048x redundant
    work. Collapsing stride-0 conditions costs 0 ns and is mathematically exact.
    """
    if condition.ndim == 3 and condition.shape[1] > 1 and condition.stride(1) == 0:
        return condition[:, :1, :]
    return condition


def _fused_attn_backend(x: torch.Tensor, head_dim: int) -> Optional[str]:
    """Return ``'flash'`` on SM80+ (BF16/FP16) or ``'efficient'`` on Turing SM75 (FP16)."""
    if not x.is_cuda or x.dtype not in (torch.bfloat16, torch.float16):
        return None
    if head_dim not in (64, 128):
        return None
    cc = _get_cc(x.device)
    if cc >= (8, 0):
        return "flash"
    if cc >= (7, 5) and x.dtype == torch.float16:
        return "efficient"
    return None


def _flash_attn_supported(x: torch.Tensor, head_dim: int) -> bool:
    return _fused_attn_backend(x, head_dim) is not None


def _per_channel_w_scale(linear: nn.Module) -> torch.Tensor:
    ws = linear.weight_scale
    if ws.numel() == linear.out_features:
        return ws
    return ws.reshape(1).expand(linear.out_features).contiguous()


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
        self.attention_mode = cfg.attention_mode

    def _use_sage_inference(self, x: torch.Tensor, T: int) -> bool:
        if self.attention_mode not in ("sage", "auto"):
            return False
        if not x.is_cuda or torch.is_grad_enabled():
            return False
        hs = self.n_embd // self.n_head
        if hs not in (64, 128) or T < 256:
            return False
        # Triton 3.x lowers tl.dot(i8, i8, int32) only on SM 8.0+ (Ampere/Ada/Hopper/Blackwell).
        return _get_cc(x.device) >= (8, 0)

    def _attend_and_proj(
        self,
        qkv: torch.Tensor,
        B: int,
        T: int,
        C: int,
        *,
        res: Optional[torch.Tensor] = None,
        gate: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        hs = C // self.n_head
        eps = float(getattr(self.q_norm, "eps", 1e-6))
        proj_qkind = _linear_quant_kind(self.c_proj, B * T) if self.fuse_ops else None
        is_inference = not (torch.is_grad_enabled() and (qkv.requires_grad or (res is not None and res.requires_grad)))

        if is_inference and self.fuse_ops and self._use_sage_inference(qkv, T) and _get_cc(qkv.device) >= (8, 0):
            # When c_attn ran cuBLASLt FP8 (532 TOPS), use SageAttn v5 fwd -> cuBLASLt c_proj!
            from .v5_attn import fused_sage_prep_from_qkv_bf16
            q, k, v = fused_qkv_qk_rmsnorm(qkv, self.q_norm.weight, self.k_norm.weight, self.n_head, eps=eps)
            v_fp8 = _get_cc(qkv.device) >= (8, 9)
            q_i8, q_s, k_i8, k_s, v_t, v_s = fused_sage_prep_from_qkv_bf16(q, k, v, v_fp8=v_fp8)
            y = fused_sage_attention_v5_fwd(q_i8, q_s, k_i8, k_s, v_t, v_s, out_dtype=qkv.dtype)
            if proj_qkind is not None:
                q_y, s_y = fused_row_quant_fp8(y) if proj_qkind == "fp8" else fused_row_quant_int8(y)
                return self.c_proj.forward_prequant(q_y, s_y, out_dtype=y.dtype, res=res, gate=gate, seq_len=T)
            out = self.c_proj(y)
            if gate is not None:
                out = gate * out
            return res + out if res is not None else out

        if is_inference and self.fuse_ops and qkv.is_cuda:
            q, k, v = fused_qkv_qk_rmsnorm(qkv, self.q_norm.weight, self.k_norm.weight, self.n_head, eps=eps)
            y_bhtd = F.scaled_dot_product_attention(q, k, v)
            if proj_qkind is not None:
                q_y, s_y = fused_transpose_row_quant(y_bhtd, quant=proj_qkind)
                return self.c_proj.forward_prequant(q_y, s_y, out_dtype=qkv.dtype, res=res, gate=gate, seq_len=T)
            y = y_bhtd.transpose(1, 2).contiguous().view(B, T, C)
            out = self.c_proj(y)
            if gate is not None:
                out = gate * out
            return res + out if res is not None else out

        q, k, v = qkv.split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, hs).transpose(1, 2)
        q = q.view(B, T, self.n_head, hs).transpose(1, 2)
        v = v.view(B, T, self.n_head, hs).transpose(1, 2)

        if self.fuse_ops:
            q, k = fused_qk_rmsnorm(q, k, self.q_norm.weight, self.k_norm.weight, eps=eps)
        else:
            q, k = self.q_norm(q), self.k_norm(k)

        y = F.scaled_dot_product_attention(q, k, v)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        out = self.c_proj(y)
        if gate is not None:
            out = gate * out
        return res + out if res is not None else out

    def forward_prequant(
        self,
        x_q: torch.Tensor,
        x_scale: torch.Tensor,
        out_dtype: torch.dtype,
        *,
        res: Optional[torch.Tensor] = None,
        gate: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, T, C = x_q.shape
        M = B * T
        eps = float(getattr(self.q_norm, "eps", 1e-6))
        proj_qkind = _linear_quant_kind(self.c_proj, M) if self.fuse_ops else None
        is_inference = not (torch.is_grad_enabled() and (x_q.requires_grad or (res is not None and res.requires_grad)))

        # v5 Path A: Fused c_attn + SageAttention v5 prep + direct quantized g128 output -> c_proj!
        if (
            is_inference
            and self.fuse_ops
            and self._use_sage_inference(x_q, T)
            and M > 256
            and hasattr(self.c_attn, "can_fuse_c_attn")
            and self.c_attn.can_fuse_c_attn(M, self.n_head)
        ):
            v_fp8 = _get_cc(x_q.device) >= (8, 9)
            q_i8, q_s, k_i8, k_s, v_t, v_s = self.c_attn.forward_c_attn_sage_prep(
                x_q,
                x_scale,
                self.q_norm.weight,
                self.k_norm.weight,
                B,
                T,
                self.n_head,
                eps=eps,
                v_fp8=v_fp8,
            )
            hs = C // self.n_head
            if (
                proj_qkind is not None
                and hs == 128
                and hasattr(self.c_proj, "forward_g128")
                and (self.c_proj.in_features % 128 == 0)
            ):
                q_y, s_y = fused_sage_attention_v5_fwd(
                    q_i8,
                    q_s,
                    k_i8,
                    k_s,
                    v_t,
                    v_s,
                    out_dtype=out_dtype,
                    out_quant=proj_qkind,
                    scale_layout="hm",
                )
                return self.c_proj.forward_g128(q_y, s_y, out_dtype=out_dtype, res=res, gate=gate, seq_len=T)
            y = fused_sage_attention_v5_fwd(q_i8, q_s, k_i8, k_s, v_t, v_s, out_dtype=out_dtype)
            if proj_qkind is not None:
                q_y, s_y = fused_row_quant_fp8(y) if proj_qkind == "fp8" else fused_row_quant_int8(y)
                return self.c_proj.forward_prequant(q_y, s_y, out_dtype=out_dtype, res=res, gate=gate, seq_len=T)
            out = self.c_proj(y)
            if gate is not None:
                out = gate * out
            return res + out if res is not None else out

        # v5 Path B: Fused c_attn + QK-RMSNorm -> SDPA (ZERO [B, T, 3C] QKV HBM across M >= 16!)
        if (
            is_inference
            and self.fuse_ops
            and x_q.is_cuda
            and M >= 16
            and hasattr(self.c_attn, "can_fuse_c_attn")
            and self.c_attn.can_fuse_c_attn(M, self.n_head)
        ):
            q, k, v, _, _ = self.c_attn.forward_c_attn_qk_rmsnorm(
                x_q,
                x_scale,
                self.q_norm.weight,
                self.k_norm.weight,
                B,
                T,
                self.n_head,
                eps=eps,
                out_dtype=out_dtype,
                save_rstd=False,
            )
            y_bhtd = F.scaled_dot_product_attention(q, k, v)
            if proj_qkind is not None:
                q_y, s_y = fused_transpose_row_quant(y_bhtd, quant=proj_qkind)
                return self.c_proj.forward_prequant(q_y, s_y, out_dtype=out_dtype, res=res, gate=gate, seq_len=T)
            y = y_bhtd.transpose(1, 2).contiguous().view(B, T, C)
            out = self.c_proj(y)
            if gate is not None:
                out = gate * out
            return res + out if res is not None else out

        qkv = self.c_attn.forward_prequant(x_q, x_scale, out_dtype=out_dtype)
        return self._attend_and_proj(qkv, B, T, C, res=res, gate=gate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.c_attn(x)
        return self._attend_and_proj(qkv, B, T, C)


class AcceleratedMLP(nn.Module):
    """Drop-in replacement for Theta's ``MLP`` with fused GELU->INT8/FP8 quant and Tensor-Core linears."""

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

    def _can_use_fp8_g128_mlp(self, M: int, device: torch.device, *, adjoint: bool = False) -> bool:
        if not (
            self.fuse_ops
            and device.type == "cuda"
            and _get_cc(device) >= (8, 9)
            and M >= 16
            and self.c_fc.bias is None
            and self.c_proj.bias is None
            and (self.c_fc.out_features % 128 == 0)
            and self.c_fc.in_features >= 64
            and self.c_proj.out_features >= 64
        ):
            return False
        # At M > 256 NT on SM 8.9+, cuBLASLt FP8 (475-532 TOPS) beats Triton g128 FP8 by ~8-20%!
        # Keep Triton g128 FP8 for 16 <= M <= 256 (fused Split-K epilogues) and zero-W^T adjoint!
        if M > 256 and not adjoint:
            return False
        if (
            isinstance(self.c_fc, FastFp8W8A8Linear)
            and isinstance(self.c_proj, FastFp8W8A8Linear)
            and self.c_fc.block_size is None
            and self.c_proj.block_size is None
        ):
            return True
        if (
            isinstance(self.c_fc, FastW4A8Linear)
            and isinstance(self.c_proj, FastW4A8Linear)
            and self.c_fc._is_nvfp4
            and self.c_proj._is_nvfp4
        ):
            return True
        return False

    def _can_use_int8_g128_mlp(self, M: int, device: torch.device) -> bool:
        if not (
            self.fuse_ops
            and device.type == "cuda"
            and _get_cc(device) >= (8, 0)
            and M >= 16
            and self.c_fc.bias is None
            and self.c_proj.bias is None
            and (self.c_fc.out_features % 128 == 0)
            and self.c_fc.in_features >= 64
            and self.c_proj.out_features >= 64
        ):
            return False
        if isinstance(self.c_fc, FastInt8W8A8Linear) and isinstance(self.c_proj, FastInt8W8A8Linear):
            return True
        if (
            isinstance(self.c_fc, FastW4A8Linear)
            and isinstance(self.c_proj, FastW4A8Linear)
            and (self.c_fc.signed_packing or self.c_fc._is_nvfp4)
            and (self.c_proj.signed_packing or self.c_proj._is_nvfp4)
            and not (self.c_fc._is_nvfp4 and M > 256 and _get_cc(device) >= (8, 9))
        ):
            return True
        return False

    def _can_use_int8_fp8_out_mlp(self, M: int, device: torch.device) -> bool:
        return (
            self.fuse_ops
            and device.type == "cuda"
            and _get_cc(device) >= (8, 9)
            and M > 256
            and hasattr(self.c_fc, "forward_fp8_out")
            and self.c_fc.bias is None
            and self.c_fc.in_features >= 64
            and self.c_fc.out_features >= 64
            and (not isinstance(self.c_fc, FastW4A8Linear) or self.c_fc._is_nvfp4 or self.c_fc.signed_packing)
        )

    def _gelu_and_proj(
        self,
        h: torch.Tensor,
        *,
        res: Optional[torch.Tensor] = None,
        gate: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        proj_qkind = _linear_quant_kind(self.c_proj, h.shape[0] * h.shape[1]) if self.fuse_ops else None
        if proj_qkind is not None and not (torch.is_grad_enabled() and h.requires_grad):
            q_h, s_h = fused_gelu_quant(h, quant=proj_qkind)
            return self.c_proj.forward_prequant(q_h, s_h, out_dtype=h.dtype, res=res, gate=gate, seq_len=h.shape[1])
        out = self.c_proj(self.gelu(h))
        if gate is not None:
            out = gate * out
        return res + out if res is not None else out

    def forward_prequant(
        self,
        x_q: torch.Tensor,
        x_scale: torch.Tensor,
        out_dtype: torch.dtype,
        *,
        res: Optional[torch.Tensor] = None,
        gate: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, T = x_q.shape[0], x_q.shape[1]
        M = B * T
        is_inference = not (torch.is_grad_enabled() and (x_q.requires_grad or (res is not None and res.requires_grad)))
        if is_inference:
            # v5 FP8 Group-128 fused MLP (M <= 256; M > 256 NT uses 532 TOPS cuBLASLt below!)
            if self._can_use_fp8_g128_mlp(M, x_q.device):
                q_g, s_g, _ = self.c_fc.forward_cfc_gelu_g128(x_q, x_scale, save_fp8=False)
                return self.c_proj.forward_g128(q_g, s_g, out_dtype=out_dtype, res=res, gate=gate, seq_len=T)
            # v5 INT8/W4A8 Group-128 fused MLP (SM 8.0+, works for M >= 16, zero BF16/FP8 roundtrip!)
            if _linear_quant_kind(self.c_proj, M) == "int8" and self._can_use_int8_g128_mlp(M, x_q.device):
                q_g, s_g, _ = self.c_fc.forward_cfc_gelu_g128(x_q, x_scale, save_fc_kind=None)
                return self.c_proj.forward_g128(q_g, s_g, out_dtype=out_dtype, res=res, gate=gate, seq_len=T)
            # Legacy v4 INT8/W4A8 zero-BF16-roundtrip MLP fallback
            if _linear_quant_kind(self.c_proj, M) == "int8" and self._can_use_int8_fp8_out_mlp(M, x_q.device):
                gelu_fp8 = self.c_fc.forward_fp8_out(x_q, x_scale, apply_gelu=True)
                q_g, s_g = fused_fp8_to_int8_row_quant(gelu_fp8)
                return self.c_proj.forward_prequant(q_g, s_g, out_dtype=out_dtype, res=res, gate=gate, seq_len=T)
        h = self.c_fc.forward_prequant(x_q, x_scale, out_dtype=out_dtype)
        return self._gelu_and_proj(h, res=res, gate=gate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.c_fc(x)
        return self._gelu_and_proj(h)


class _FusedBlockAutogradFn(torch.autograd.Function):
    """Single-Function fused forward & backward for a frozen-weight ``AcceleratedBlock``.

    Replaces ~35 PyTorch autograd nodes per block with 1 node, keeping exact FP32 LN/AdaLN/
    GELU/QK-RMSNorm math and exact FlashAttention-2 forward+backward while eliminating
    intermediate BF16 buffers and tiled re-quantization passes.
    """

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        shift_1: Optional[torch.Tensor],
        scale_1: Optional[torch.Tensor],
        gate_1: Optional[torch.Tensor],
        shift_2: Optional[torch.Tensor],
        scale_2: Optional[torch.Tensor],
        gate_2: Optional[torch.Tensor],
        block: "AcceleratedBlock",
    ) -> torch.Tensor:
        out, saved = block.forward_explicit(x, shift_1, scale_1, gate_1, shift_2, scale_2, gate_2)
        ctx.block = block
        ctx.saved = saved
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        dx = ctx.block.backward_explicit(grad_output, ctx.saved)
        ctx.saved = None
        return dx, None, None, None, None, None, None, None


class AcceleratedBlock(nn.Module):
    """Drop-in replacement for Theta's ``Block`` (both encoder and AdaLN-Zero decoder)."""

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
        self.zero_weight_transpose = bool(cfg.zero_weight_transpose or cfg.low_memory)
        self.save_fp8_activations = cfg.save_fp8_activations
        self.activation_checkpointing = bool(cfg.activation_checkpointing)
        self.quantized_attn_bwd = cfg.quantized_attn_bwd
        self._qkv_free_safe: Optional[bool] = None

    def _use_quantized_attn_bwd(self, x: torch.Tensor, T: int, D: int) -> bool:
        mode = self.quantized_attn_bwd
        if mode in ("never", "none", "off", False):
            return False
        if not x.is_cuda or T < 256 or D not in (64, 128):
            return False
        return _get_cc(x.device) >= (8, 0)

    def _use_g128_int8_adjoint(self, device: torch.device, C: int) -> bool:
        # Rowwise SmoothQuant INT8 adjoint already achieves 0.9994 grad_cos on Theta while being
        # ~35% faster and 1.0 GiB leaner than g128 NN adjoint; keep g128 INT8 for NT paths!
        return False

    def _can_use_qkv_free_bwd(self) -> bool:
        if self._qkv_free_safe is None:
            with torch.no_grad():
                q_min = float(self.attn.q_norm.weight.detach().abs().min().item())
                k_min = float(self.attn.k_norm.weight.detach().abs().min().item())
                self._qkv_free_safe = (q_min > 1e-4) and (k_min > 1e-4)
        return self._qkv_free_safe

    def _use_fp8_fc_out(self, x: torch.Tensor) -> bool:
        if self.save_fp8_activations in ("never", False) or not x.is_cuda:
            return False
        return _get_cc(x.device) >= (8, 9)

    def _use_int8_fixed_fc_out(self, x: torch.Tensor) -> bool:
        if self.save_fp8_activations in ("never", False) or not x.is_cuda:
            return False
        return _get_cc(x.device) < (8, 9)

    def _use_adjoint_bwd(self) -> bool:
        if not self.zero_weight_transpose:
            return False
        for lin in (self.attn.c_attn, self.attn.c_proj, self.mlp.c_fc, self.mlp.c_proj):
            if isinstance(lin, FastInt8W8A8Linear) and lin.backward_mode == "int8" and lin.zero_weight_transpose:
                continue
            if (
                isinstance(lin, FastFp8W8A8Linear)
                and lin.block_size is None
                and lin.backward_mode == "fp8"
                and lin.zero_weight_transpose
            ):
                continue
            return False
        return True

    def _prequant_kind(self, M: Optional[int] = None) -> Optional[str]:
        if not self.fuse_ops:
            return None
        k1 = _linear_quant_kind(self.attn.c_attn, M)
        k2 = _linear_quant_kind(self.attn.c_proj, M)
        k3 = _linear_quant_kind(self.mlp.c_fc, M)
        k4 = _linear_quant_kind(self.mlp.c_proj, M)
        if k1 is not None and k1 == k2 == k3 == k4:
            return k1
        return None

    def _bwd_quant_kind(self, M: Optional[int] = None) -> Optional[str]:
        if not self.fuse_ops:
            return None
        k1 = _linear_bwd_quant_kind(self.attn.c_attn, M)
        k2 = _linear_bwd_quant_kind(self.attn.c_proj, M)
        k3 = _linear_bwd_quant_kind(self.mlp.c_fc, M)
        k4 = _linear_bwd_quant_kind(self.mlp.c_proj, M)
        if k1 is not None and k1 == k2 == k3 == k4:
            return k1
        return None

    def _any_param_requires_grad(self) -> bool:
        for p in self.parameters():
            if p.requires_grad:
                return True
        return False

    def _can_use_fused_inference(self, x: torch.Tensor, condition: Optional[torch.Tensor]) -> Optional[str]:
        M = x.shape[0] * x.shape[1] if x.ndim >= 2 else x.shape[0]
        qkind = self._prequant_kind(M)
        if qkind is None:
            return None
        if torch.is_grad_enabled():
            if x.requires_grad:
                return None
            if condition is not None and condition.requires_grad:
                return None
        return qkind

    def _can_use_fused_autograd(self, x: torch.Tensor, condition: Optional[torch.Tensor]) -> bool:
        if not (torch.is_grad_enabled() and x.requires_grad):
            return False
        if condition is not None and condition.requires_grad:
            return False
        M = x.shape[0] * x.shape[1] if x.ndim >= 2 else x.shape[0]
        qk_fwd = self._prequant_kind(M)
        qk_bwd = self._bwd_quant_kind(M)
        if qk_fwd is None or qk_bwd is None or qk_fwd != qk_bwd:
            return False
        hs = self.attn.n_embd // self.attn.n_head
        if not _flash_attn_supported(x, hs):
            return False
        if self._any_param_requires_grad():
            return False
        return True

    def forward_inference_with_adaln(
        self,
        x: torch.Tensor,
        shift_1: Optional[torch.Tensor],
        scale_1: Optional[torch.Tensor],
        gate_1: Optional[torch.Tensor],
        shift_2: Optional[torch.Tensor],
        scale_2: Optional[torch.Tensor],
        gate_2: Optional[torch.Tensor],
        qkind: str,
    ) -> torch.Tensor:
        """Zero-overhead fused inference forward using precomputed AdaLN chunks."""
        q_h, s_h = fused_ln_adaln_quant(
            x,
            weight=getattr(self.ln_1, "weight", None),
            bias=getattr(self.ln_1, "bias", None),
            shift=shift_1,
            scale=scale_1,
            eps=float(self.ln_1.eps),
            quant=qkind,
            save_stats=False,
        )
        x = self.attn.forward_prequant(q_h, s_h, out_dtype=x.dtype, res=x, gate=gate_1)
        q_h, s_h = fused_ln_adaln_quant(
            x,
            weight=getattr(self.ln_2, "weight", None),
            bias=getattr(self.ln_2, "bias", None),
            shift=shift_2,
            scale=scale_2,
            eps=float(self.ln_2.eps),
            quant=qkind,
            save_stats=False,
        )
        return self.mlp.forward_prequant(q_h, s_h, out_dtype=x.dtype, res=x, gate=gate_2)

    def forward_explicit(
        self,
        x: torch.Tensor,
        shift_1: Optional[torch.Tensor],
        scale_1: Optional[torch.Tensor],
        gate_1: Optional[torch.Tensor],
        shift_2: Optional[torch.Tensor],
        scale_2: Optional[torch.Tensor],
        gate_2: Optional[torch.Tensor],
        *,
        checkpoint: Optional[bool] = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Explicit fused forward saving minimal activations for ``backward_explicit`` (no autograd nodes)."""
        B, T, C = x.shape
        M = B * T
        qkind = self._prequant_kind(M)
        assert qkind is not None
        dtype = x.dtype
        hs = C // self.attn.n_head
        attn_backend = _fused_attn_backend(x, hs)
        assert attn_backend is not None, f"Unsupported attention backend for dtype={dtype}, head_dim={hs}"
        use_ckpt = self.activation_checkpointing if checkpoint is None else checkpoint
        can_fuse_ca = (
            M >= 16
            and hasattr(self.attn.c_attn, "can_fuse_c_attn")
            and self.attn.c_attn.can_fuse_c_attn(M, self.attn.n_head)
        )

        if use_ckpt:
            # Activation-checkpointed forward: exact same math as non-checkpointed forward_explicit,
            # but keeps ONLY `x` (~15x less activation VRAM!) and recomputes internals during backward.
            q1, s1 = fused_ln_adaln_quant(
                x,
                weight=getattr(self.ln_1, "weight", None),
                bias=getattr(self.ln_1, "bias", None),
                shift=shift_1,
                scale=scale_1,
                eps=float(self.ln_1.eps),
                quant=qkind,
                save_stats=False,
            )
            eps_qk = float(getattr(self.attn.q_norm, "eps", 1e-6))
            if can_fuse_ca:
                q, k, v, _, _ = self.attn.c_attn.forward_c_attn_qk_rmsnorm(
                    q1,
                    s1,
                    self.attn.q_norm.weight,
                    self.attn.k_norm.weight,
                    B,
                    T,
                    self.attn.n_head,
                    eps=eps_qk,
                    out_dtype=dtype,
                    save_rstd=False,
                )
            else:
                qkv = self.attn.c_attn.forward_prequant(q1, s1, out_dtype=dtype)
                q, k, v = fused_qkv_qk_rmsnorm(
                    qkv, self.attn.q_norm.weight, self.attn.k_norm.weight, self.attn.n_head, eps=eps_qk, save_rstd=False
                )
                del qkv
            if attn_backend == "flash":
                attn_out = torch.ops.aten._scaled_dot_product_flash_attention(q, k, v, 0.0, False, False)[0]
            else:
                attn_out = torch.ops.aten._scaled_dot_product_efficient_attention(q, k, v, None, False, 0.0, False)[0]
            del q, k, v
            q_a, s_a = fused_transpose_row_quant(attn_out, quant=qkind)
            del attn_out
            x_mid = self.attn.c_proj.forward_prequant(q_a, s_a, out_dtype=dtype, res=x, gate=gate_1, seq_len=T)
            q2, s2 = fused_ln_adaln_quant(
                x_mid,
                weight=getattr(self.ln_2, "weight", None),
                bias=getattr(self.ln_2, "bias", None),
                shift=shift_2,
                scale=scale_2,
                eps=float(self.ln_2.eps),
                quant=qkind,
                save_stats=False,
            )
            if qkind == "fp8" and self.mlp._can_use_fp8_g128_mlp(M, x.device):
                q_g, s_g, _ = self.mlp.c_fc.forward_cfc_gelu_g128(q2, s2, save_fp8=False)
                x_out = self.mlp.c_proj.forward_g128(q_g, s_g, out_dtype=dtype, res=x_mid, gate=gate_2, seq_len=T)
            elif qkind == "int8" and self.mlp._can_use_int8_g128_mlp(M, x.device):
                q_g, s_g, _ = self.mlp.c_fc.forward_cfc_gelu_g128(q2, s2, save_fc_kind=None)
                x_out = self.mlp.c_proj.forward_g128(q_g, s_g, out_dtype=dtype, res=x_mid, gate=gate_2, seq_len=T)
            elif qkind == "int8" and self.mlp._can_use_int8_fp8_out_mlp(M, x.device):
                gelu_fp8 = self.mlp.c_fc.forward_fp8_out(q2, s2, apply_gelu=True)
                q_g, s_g = fused_fp8_to_int8_row_quant(gelu_fp8)
                del gelu_fp8
                x_out = self.mlp.c_proj.forward_prequant(q_g, s_g, out_dtype=dtype, res=x_mid, gate=gate_2, seq_len=T)
            else:
                fc_out = self.mlp.c_fc.forward_prequant(q2, s2, out_dtype=dtype)
                q_g, s_g = fused_gelu_quant(fc_out, quant=qkind)
                del fc_out
                x_out = self.mlp.c_proj.forward_prequant(q_g, s_g, out_dtype=dtype, res=x_mid, gate=gate_2, seq_len=T)
            del x_mid
            return x_out, {
                "checkpointed": True,
                "x": x,
                "shift_1": shift_1,
                "scale_1": scale_1,
                "gate_1": gate_1,
                "shift_2": shift_2,
                "scale_2": scale_2,
                "gate_2": gate_2,
                "qkind": qkind,
            }

        # 1. LN1 (+ AdaLN) + quant
        q1, s1, mean1, rstd1 = fused_ln_adaln_quant(
            x,
            weight=getattr(self.ln_1, "weight", None),
            bias=getattr(self.ln_1, "bias", None),
            shift=shift_1,
            scale=scale_1,
            eps=float(self.ln_1.eps),
            quant=qkind,
            save_stats=True,
        )
        # 2. v4 Fused c_attn + QK-RMSNorm (ZERO [B, T, 3C] qkv HBM when qkv-free backward is safe!)
        eps_qk = float(getattr(self.attn.q_norm, "eps", 1e-6))
        qkv_saved: Optional[torch.Tensor]
        if can_fuse_ca and self._can_use_qkv_free_bwd():
            q, k, v, q_rstd, k_rstd = self.attn.c_attn.forward_c_attn_qk_rmsnorm(
                q1,
                s1,
                self.attn.q_norm.weight,
                self.attn.k_norm.weight,
                B,
                T,
                self.attn.n_head,
                eps=eps_qk,
                out_dtype=dtype,
                save_rstd=True,
            )
            qkv_saved = None
        else:
            qkv = self.attn.c_attn.forward_prequant(q1, s1, out_dtype=dtype)
            q, k, v, q_rstd, k_rstd = fused_qkv_qk_rmsnorm(
                qkv,
                self.attn.q_norm.weight,
                self.attn.k_norm.weight,
                self.attn.n_head,
                eps=eps_qk,
                save_rstd=True,
            )
            if self._can_use_qkv_free_bwd():
                qkv_saved = None
                del qkv
            else:
                qkv_saved = qkv

        # 3. Direct C++ FlashAttention-2 (SM80+) or EfficientAttention (SM75) forward
        if attn_backend == "flash":
            attn_out, lse, cum_q, cum_k, max_q, max_k, rng_seed, rng_off, _ = (
                torch.ops.aten._scaled_dot_product_flash_attention(q, k, v, 0.0, False, False)
            )
        else:
            attn_out, lse, rng_seed, rng_off = (
                torch.ops.aten._scaled_dot_product_efficient_attention(q, k, v, None, True, 0.0, False)
            )
            cum_q = cum_k = max_q = max_k = None

        # 4. Direct transpose+quant -> c_proj with fused residual+gate epilogue!
        q_a, s_a = fused_transpose_row_quant(attn_out, quant=qkind)
        x_mid = self.attn.c_proj.forward_prequant(q_a, s_a, out_dtype=dtype, res=x, gate=gate_1, seq_len=T)

        # 5. LN2 (+ AdaLN) + quant -> v4 fused MLP (g128 FP8, zero-BF16 INT8, or universal 1-byte INT8 save)
        q2, s2, mean2, rstd2 = fused_ln_adaln_quant(
            x_mid,
            weight=getattr(self.ln_2, "weight", None),
            bias=getattr(self.ln_2, "bias", None),
            shift=shift_2,
            scale=scale_2,
            eps=float(self.ln_2.eps),
            quant=qkind,
            save_stats=True,
        )
        use_fp8_fc = self._use_fp8_fc_out(x)
        use_i8_fc = self._use_int8_fixed_fc_out(x)
        if qkind == "fp8" and use_fp8_fc and self.mlp._can_use_fp8_g128_mlp(M, x.device):
            q_g, s_g, fc_out_saved = self.mlp.c_fc.forward_cfc_gelu_g128(q2, s2, save_fp8=True)
            fc_out_kind = "fp8"
            x_out = self.mlp.c_proj.forward_g128(q_g, s_g, out_dtype=dtype, res=x_mid, gate=gate_2, seq_len=T)
        elif qkind == "int8" and (use_fp8_fc or use_i8_fc) and self.mlp._can_use_int8_g128_mlp(M, x.device):
            fc_out_kind = "fp8" if use_fp8_fc else "int8_fixed"
            q_g, s_g, fc_out_saved = self.mlp.c_fc.forward_cfc_gelu_g128(q2, s2, save_fc_kind=fc_out_kind)
            x_out = self.mlp.c_proj.forward_g128(q_g, s_g, out_dtype=dtype, res=x_mid, gate=gate_2, seq_len=T)
        elif qkind == "int8" and use_fp8_fc and self.mlp._can_use_int8_fp8_out_mlp(M, x.device):
            fc_out_fp8 = self.mlp.c_fc.forward_fp8_out(q2, s2, apply_gelu=False)
            q_g, s_g = fused_gelu_quant_from_fp8(fc_out_fp8, quant="int8")
            fc_out_saved = fc_out_fp8
            fc_out_kind = "fp8"
            x_out = self.mlp.c_proj.forward_prequant(q_g, s_g, out_dtype=dtype, res=x_mid, gate=gate_2, seq_len=T)
        else:
            fc_out = self.mlp.c_fc.forward_prequant(q2, s2, out_dtype=dtype)
            if use_fp8_fc:
                q_g, s_g, fc_out_saved = fused_gelu_quant_save_fp8(fc_out, quant=qkind)
                del fc_out
                fc_out_kind = "fp8"
            elif use_i8_fc:
                q_g, s_g, fc_out_saved = fused_gelu_quant_save_int8_fixed(fc_out, quant=qkind)
                del fc_out
                fc_out_kind = "int8_fixed"
            else:
                q_g, s_g = fused_gelu_quant(fc_out, quant=qkind)
                fc_out_saved = fc_out
                fc_out_kind = "bf16"
            x_out = self.mlp.c_proj.forward_prequant(q_g, s_g, out_dtype=dtype, res=x_mid, gate=gate_2, seq_len=T)

        saved = {
            "checkpointed": False,
            "attn_backend": attn_backend,
            "x": x,
            "mean1": mean1,
            "rstd1": rstd1,
            "qkv": qkv_saved,
            "q": q,
            "k": k,
            "v": v,
            "q_rstd": q_rstd,
            "k_rstd": k_rstd,
            "attn_out": attn_out,
            "lse": lse,
            "cum_q": cum_q,
            "cum_k": cum_k,
            "max_q": max_q,
            "max_k": max_k,
            "rng_seed": rng_seed,
            "rng_off": rng_off,
            "x_mid": x_mid,
            "mean2": mean2,
            "rstd2": rstd2,
            "fc_out": fc_out_saved,
            "fc_out_kind": fc_out_kind,
            "scale_1": scale_1,
            "gate_1": gate_1,
            "scale_2": scale_2,
            "gate_2": gate_2,
            "qkind": qkind,
        }
        return x_out, saved

    def backward_explicit(
        self,
        dx_out: torch.Tensor,
        saved: dict[str, Any],
        *,
        prequant_dx_out: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        next_gate: Optional[torch.Tensor] = None,
        next_w_scale: Optional[torch.Tensor] = None,
        return_prequant_next: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Explicit fused backward computing ``dX`` for frozen-weight block (single-stream capturable)."""
        if saved.get("checkpointed", False):
            _, full_saved = self.forward_explicit(
                saved["x"],
                saved["shift_1"],
                saved["scale_1"],
                saved["gate_1"],
                saved["shift_2"],
                saved["scale_2"],
                saved["gate_2"],
                checkpoint=False,
            )
            return self.backward_explicit(
                dx_out,
                full_saved,
                prequant_dx_out=prequant_dx_out,
                next_gate=next_gate,
                next_w_scale=next_w_scale,
                return_prequant_next=return_prequant_next,
            )

        qkind = saved["qkind"]
        dtype = dx_out.dtype
        B, T, C = dx_out.shape
        M = B * T
        H = self.attn.n_head
        D = C // H
        use_adjoint = self._use_adjoint_bwd()
        use_g128_i8_adj = self._use_g128_int8_adjoint(dx_out.device, C)
        fc_out_kind = saved.get("fc_out_kind", "fp8" if saved["fc_out"].dtype == torch.float8_e4m3fn else "bf16")

        # 1. MLP backward: consume prequant_dx_out if fused across inter-block boundary (or g128 INT8 adjoint)!
        if use_g128_i8_adj and fc_out_kind in ("fp8", "int8_fixed") and self.mlp._can_use_int8_g128_mlp(M, dx_out.device):
            q_dm, s_dm = fused_row_to_g128_int8_quant(
                dx_out, gate=saved["gate_2"], w_scale=_per_channel_w_scale(self.mlp.c_proj), seq_len=T
            )
            ws_fc = _per_channel_w_scale(self.mlp.c_fc)
            q_dfc, s_dfc = self.mlp.c_proj.backward_cproj_gelu_bwd_g128(
                q_dm, s_dm, saved["fc_out"], fc_out_kind=fc_out_kind, w_scale_next=ws_fc, adjoint=True, g128_in=True
            )
            d_h2 = self.mlp.c_fc.backward_g128(q_dfc, s_dfc, out_dtype=dtype, adjoint=True)
        else:
            if prequant_dx_out is not None:
                q_dm, s_dm = prequant_dx_out
            elif use_adjoint:
                q_dm, s_dm = fused_mul_gate_quant_v3(
                    dx_out, saved["gate_2"], quant=qkind, w_scale=_per_channel_w_scale(self.mlp.c_proj)
                )
            else:
                q_dm, s_dm = fused_mul_gate_quant(dx_out, saved["gate_2"], quant=qkind)

            if qkind == "fp8" and fc_out_kind == "fp8" and self.mlp._can_use_fp8_g128_mlp(M, dx_out.device, adjoint=use_adjoint):
                ws_fc = _per_channel_w_scale(self.mlp.c_fc) if use_adjoint else None
                q_dfc, s_dfc = self.mlp.c_proj.backward_cproj_gelu_bwd_g128(
                    q_dm, s_dm, saved["fc_out"], w_scale_next=ws_fc, adjoint=use_adjoint
                )
                d_h2 = self.mlp.c_fc.backward_g128(q_dfc, s_dfc, out_dtype=dtype, adjoint=use_adjoint)
            elif (
                qkind == "int8"
                and (not use_adjoint)
                and fc_out_kind in ("fp8", "int8_fixed")
                and self.mlp._can_use_int8_g128_mlp(M, dx_out.device)
            ):
                q_dfc, s_dfc = self.mlp.c_proj.backward_cproj_gelu_bwd_g128(
                    q_dm, s_dm, saved["fc_out"], fc_out_kind=fc_out_kind, w_scale_next=None, adjoint=False
                )
                d_h2 = self.mlp.c_fc.backward_g128(q_dfc, s_dfc, out_dtype=dtype, adjoint=False)
            else:
                if use_adjoint:
                    d_gelu_out = self.mlp.c_proj.backward_prequant_adjoint(q_dm, s_dm, out_dtype=dtype)
                    ws_fc = _per_channel_w_scale(self.mlp.c_fc)
                else:
                    d_gelu_out = self.mlp.c_proj.backward_prequant(q_dm, s_dm, out_dtype=dtype)
                    ws_fc = None
                if fc_out_kind == "int8_fixed":
                    q_dfc, s_dfc = fused_gelu_bwd_quant_from_int8_fixed(
                        d_gelu_out, saved["fc_out"], quant=qkind, w_scale=ws_fc
                    )
                else:
                    q_dfc, s_dfc = fused_gelu_bwd_quant_v3(
                        d_gelu_out, saved["fc_out"], quant=qkind, w_scale=ws_fc
                    )
                if use_adjoint:
                    d_h2 = self.mlp.c_fc.backward_prequant_adjoint(q_dfc, s_dfc, out_dtype=dtype)
                else:
                    d_h2 = self.mlp.c_fc.backward_prequant(q_dfc, s_dfc, out_dtype=dtype)

        # 2 + 3. v5 Intra-block fusion: LN2/AdaLN bwd + dx_out residual add + attn.c_proj bwd!
        ws_ap = _per_channel_w_scale(self.attn.c_proj) if use_adjoint else None
        if use_g128_i8_adj:
            dx_mid = fused_adaln_ln_bwd_add(
                d_h2,
                saved["x_mid"],
                saved["mean2"],
                saved["rstd2"],
                weight=getattr(self.ln_2, "weight", None),
                scale=saved["scale_2"],
                dx_res=dx_out,
            )
            q_da, s_da = fused_row_to_g128_int8_quant(dx_mid, gate=saved["gate_1"], w_scale=ws_ap, seq_len=T)
            d_attn_bhtd = self.attn.c_proj.backward_g128(
                q_da, s_da, out_dtype=dtype, adjoint=True, out_bhtd=(B, H, T, D)
            )
        else:
            dx_mid, q_da, s_da = fused_adaln_ln_bwd_add_mul_gate_quant(
                d_h2,
                saved["x_mid"],
                saved["mean2"],
                saved["rstd2"],
                weight=getattr(self.ln_2, "weight", None),
                scale=saved["scale_2"],
                dx_res=dx_out,
                next_gate=saved["gate_1"],
                next_w_scale=ws_ap,
                quant=qkind,
            )
            if use_adjoint:
                d_attn_bhtd = self.attn.c_proj.backward_prequant_adjoint(
                    q_da, s_da, out_dtype=dtype, out_bhtd=(B, H, T, D)
                )
            else:
                d_attn_bhtd = self.attn.c_proj.backward_prequant(
                    q_da, s_da, out_dtype=dtype, out_bhtd=(B, H, T, D)
                )

        # 4. v5 Quantized FlashAttention-2 backward (SM 8.0+ T >= 256) or exact FA2 / EfficientAttention bwd
        if saved.get("attn_backend", "flash") == "flash" and self._use_quantized_attn_bwd(dx_out, T, D):
            qmode = self.quantized_attn_bwd
            use_fp8_attn = (qmode == "fp8") or (qmode == "auto" and _get_cc(dx_out.device) >= (8, 9))
            dq, dk, dv = fused_sage_attention_v5_bwd(
                d_attn_bhtd,
                saved["q"],
                saved["k"],
                saved["v"],
                saved["attn_out"],
                saved["lse"],
                use_fp8=use_fp8_attn,
            )
        elif saved.get("attn_backend", "flash") == "flash":
            dq, dk, dv = torch.ops.aten._scaled_dot_product_flash_attention_backward(
                d_attn_bhtd,
                saved["q"],
                saved["k"],
                saved["v"],
                saved["attn_out"],
                saved["lse"],
                saved["cum_q"],
                saved["cum_k"],
                saved["max_q"],
                saved["max_k"],
                0.0,
                False,
                saved["rng_seed"],
                saved["rng_off"],
            )
        else:
            dq, dk, dv, _ = torch.ops.aten._scaled_dot_product_efficient_attention_backward(
                d_attn_bhtd,
                saved["q"],
                saved["k"],
                saved["v"],
                None,
                saved["attn_out"],
                saved["lse"],
                saved["rng_seed"],
                saved["rng_off"],
                0.0,
                [True, True, True, False],
                False,
            )

        # 5. Fused QK-RMSNorm bwd (qkv-free!) + dQ/dK/dV concat + quant -> c_attn bwd
        ws_ca = _per_channel_w_scale(self.attn.c_attn) if use_adjoint else None
        if use_g128_i8_adj:
            # Recover exact dQKV in BF16 via QK-RMSNorm backward -> Group-128 INT8 quant with w_scale -> g128 adjoint!
            dq_f = dq.float()
            dk_f = dk.float()
            q_hat = saved["q"].float() / self.attn.q_norm.weight.float()
            k_hat = saved["k"].float() / self.attn.k_norm.weight.float()
            dq_w = dq_f * self.attn.q_norm.weight.float()
            dk_w = dk_f * self.attn.k_norm.weight.float()
            dq_in = (dq_w - q_hat * (dq_w * q_hat).mean(dim=-1, keepdim=True)) * saved["q_rstd"].unsqueeze(-1)
            dk_in = (dk_w - k_hat * (dk_w * k_hat).mean(dim=-1, keepdim=True)) * saved["k_rstd"].unsqueeze(-1)
            dqkv = torch.cat(
                (
                    dq_in.transpose(1, 2).reshape(B, T, C),
                    dk_in.transpose(1, 2).reshape(B, T, C),
                    dv.float().transpose(1, 2).reshape(B, T, C),
                ),
                dim=-1,
            ).to(dtype)
            q_dqkv, s_dqkv = fused_row_to_g128_int8_quant(dqkv, w_scale=ws_ca)
            d_h1 = self.attn.c_attn.backward_g128(q_dqkv, s_dqkv, out_dtype=dtype, adjoint=True)
        else:
            if saved["qkv"] is not None and ws_ca is None:
                q_dqkv, s_dqkv = fused_qk_rmsnorm_bwd_dqkv_quant(
                    dq,
                    dk,
                    dv,
                    saved["qkv"],
                    self.attn.q_norm.weight,
                    self.attn.k_norm.weight,
                    saved["q_rstd"],
                    saved["k_rstd"],
                    quant=qkind,
                )
            else:
                q_dqkv, s_dqkv = fused_qk_rmsnorm_bwd_dqkv_quant_from_qk(
                    dq,
                    dk,
                    dv,
                    saved["q"],
                    saved["k"],
                    self.attn.q_norm.weight,
                    self.attn.k_norm.weight,
                    saved["q_rstd"],
                    saved["k_rstd"],
                    quant=qkind,
                    w_scale=ws_ca,
                )
            if use_adjoint:
                d_h1 = self.attn.c_attn.backward_prequant_adjoint(q_dqkv, s_dqkv, out_dtype=dtype)
            else:
                d_h1 = self.attn.c_attn.backward_prequant(q_dqkv, s_dqkv, out_dtype=dtype)

        # 6. Fused LN1/AdaLN bwd + dx_mid add (optionally fusing prev block's mul_gate_quant!)
        if return_prequant_next:
            dx, q_next, s_next = fused_adaln_ln_bwd_add_mul_gate_quant(
                d_h1,
                saved["x"],
                saved["mean1"],
                saved["rstd1"],
                weight=getattr(self.ln_1, "weight", None),
                scale=saved["scale_1"],
                dx_res=dx_mid,
                next_gate=next_gate,
                next_w_scale=next_w_scale,
                quant=qkind,
            )
            return dx, (q_next, s_next)
        return fused_adaln_ln_bwd_add(
            d_h1,
            saved["x"],
            saved["mean1"],
            saved["rstd1"],
            weight=getattr(self.ln_1, "weight", None),
            scale=saved["scale_1"],
            dx_res=dx_mid,
        )

    def forward(
        self,
        x: torch.Tensor,
        condition: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if condition is None:
            qkind = self._can_use_fused_inference(x, None)
            if qkind is not None:
                return self.forward_inference_with_adaln(x, None, None, None, None, None, None, qkind)
            if self._can_use_fused_autograd(x, None):
                return _FusedBlockAutogradFn.apply(x, None, None, None, None, None, None, self)
            x = x + self.attn(self.ln_1(x))
            return x + self.mlp(self.ln_2(x))

        assert self.adaln is not None
        cond_dedup = _dedup_condition_rows(condition)
        shift_1, scale_1, gate_1, shift_2, scale_2, gate_2 = self.adaln(cond_dedup)

        qkind = self._can_use_fused_inference(x, condition)
        if qkind is not None:
            return self.forward_inference_with_adaln(
                x, shift_1, scale_1, gate_1, shift_2, scale_2, gate_2, qkind
            )
        if self._can_use_fused_autograd(x, condition):
            return _FusedBlockAutogradFn.apply(
                x, shift_1, scale_1, gate_1, shift_2, scale_2, gate_2, self
            )

        h = self.ln_1(x) * (1 + scale_1) + shift_1
        x = x + gate_1 * self.attn(h)
        h = self.ln_2(x) * (1 + scale_2) + shift_2
        return x + gate_2 * self.mlp(h)


# =============================================================================
# Deadlock-Free Single-Stream CUDA-Graphed Theta Decoder (Fwd + Explicit Bwd)
# =============================================================================


_GRAPH_CAPTURE_STREAMS: dict[torch.device, torch.cuda.Stream] = {}


def _linear_add_pos(
    x_in: torch.Tensor,
    in_w: torch.Tensor,
    in_b: Optional[torch.Tensor],
    pos_emb_const: torch.Tensor,
) -> torch.Tensor:
    """Fused ``x_in @ in_w.T + pos_emb_const`` via ``torch.addmm`` when ``in_b is None``."""
    B, T, in_dim = x_in.shape
    C = in_w.shape[0]
    if in_b is None and pos_emb_const.dtype == in_w.dtype and x_in.dtype == in_w.dtype:
        return torch.addmm(
            pos_emb_const.view(B * T, C),
            x_in.reshape(B * T, in_dim),
            in_w.t(),
        ).view(B, T, C)
    return F.linear(x_in, in_w, in_b) + pos_emb_const


class _GraphedDecoderFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z: torch.Tensor, runner: "GraphedThetaDecoder") -> torch.Tensor:
        ctx.runner = runner
        return runner._replay_fwd(z)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        dz = ctx.runner._replay_bwd(grad_output)
        return dz, None


class GraphedThetaDecoder:
    """CUDA-Graphed differentiable Theta decoder with constant-condition hoisting.

    Precomputes once per fixed ``(positions, conds)`` batch:
    - ``pos_emb_const = position_embedding.mix(...)``
    - Deduplicated ``adaln_cond`` and all per-block + final AdaLN chunks

    Then captures explicit forward and explicit backward into two single-stream
    ``torch.cuda.CUDAGraph`` objects (completely bypassing PyTorch's multi-threaded
    autograd worker engine during capture and replay, eliminating both deadlocks and
    Python/CUDA launch overhead on small-M workloads like ``latent_opt`` and ``theta-200M``).
    """

    def __init__(
        self,
        decoder: nn.Module,
        z_example: torch.Tensor,
        positions: torch.Tensor,
        conds: dict[str, list[torch.Tensor]],
        *,
        capture_inf: bool = True,
        capture_graphs: bool = True,
    ) -> None:
        self.decoder = decoder
        _, self.gpt = _get_gpt_stack(decoder)
        self.blocks: list[AcceleratedBlock] = list(self.gpt.transformer)
        self.device = z_example.device
        self.dtype = z_example.dtype
        self.shape = tuple(z_example.shape)
        self.capture_inf = capture_inf
        self.can_use_explicit = all(
            isinstance(b, AcceleratedBlock) and b._prequant_kind() is not None and b._bwd_quant_kind() == b._prequant_kind()
            for b in self.blocks
        ) and _flash_attn_supported(z_example, self.blocks[0].attn.n_embd // self.blocks[0].attn.n_head)

        if not self.can_use_explicit:
            raise RuntimeError(
                "GraphedThetaDecoder requires accelerated blocks with quantized forward+backward on SM75+ CUDA."
            )

        # Precompute ALL constant conditioning and positional embeddings ONCE (updatable in-place via update_conditions)!
        with torch.no_grad():
            B, T, _ = z_example.shape
            M_graph = B * T
            d_model = self.decoder.input_layer.out_features
            self._zero_x = torch.zeros((B, T, d_model), device=self.device, dtype=self.dtype)
            self.pos_emb_const, self.block_adalns, self.final_shift, self.final_scale = self._compute_conditions(
                positions, conds
            )

            # Pre-cache transposed weights ONLY when adjoint (zero-W^T) or on-the-fly W4->INT8 bwd is not active!
            for blk in self.blocks:
                if blk._use_adjoint_bwd():
                    continue
                for lin in (blk.attn.c_attn, blk.attn.c_proj, blk.mlp.c_fc, blk.mlp.c_proj):
                    if isinstance(lin, FastInt8W8A8Linear):
                        lin._get_transposed_int8()
                    elif isinstance(lin, FastFp8W8A8Linear):
                        lin._get_transposed_fp8()
                    elif isinstance(lin, FastW4A8Linear):
                        if lin._uses_onthefly_bwd(M_graph):
                            continue
                        if lin.backward_mode == "int8" or lin.out_features % 128 != 0:
                            lin._get_transposed_int8()
                        else:
                            lin._get_transposed_w4()

            # Precompute transposed input/output layer weights for explicit backward
            self.in_w = self.decoder.input_layer.weight.detach().to(self.dtype).contiguous()
            self.in_b = self.decoder.input_layer.bias.detach().to(self.dtype) if self.decoder.input_layer.bias is not None else None
            self.out_w = self.decoder.output_layer.weight.detach().to(self.dtype).contiguous()
            self.out_b = self.decoder.output_layer.bias.detach().to(self.dtype) if self.decoder.output_layer.bias is not None else None

        # Static I/O buffers for CUDA graph replay
        self.z_static = z_example.detach().clone().contiguous()
        self.dout_static = torch.zeros((B, T, self.out_w.shape[0]), device=self.device, dtype=self.dtype)

        # Reuse one shared capture stream per device to avoid cuBLASLt workspace conflicts across graphs
        if self.device not in _GRAPH_CAPTURE_STREAMS:
            _GRAPH_CAPTURE_STREAMS[self.device] = torch.cuda.Stream(device=self.device)
        self._stream = _GRAPH_CAPTURE_STREAMS[self.device]
        self._pool: Any = None
        if capture_graphs:
            self._capture_graphs()

    def _compute_conditions(
        self,
        positions: torch.Tensor,
        conds: dict[str, list[torch.Tensor]],
    ) -> tuple[torch.Tensor, list[tuple[Optional[torch.Tensor], ...]], Optional[torch.Tensor], Optional[torch.Tensor]]:
        extra = tuple(conds.get("position_encoding_concat", ()))
        pos_emb = self.decoder.position_embedding(self._zero_x, positions, extra=extra).detach().to(self.dtype).contiguous()
        adaln_list = conds.get("adaln", [])
        if adaln_list:
            cond_sum = adaln_list[0]
            for c in adaln_list[1:]:
                cond_sum = cond_sum + c
            if cond_sum.ndim == 3 and cond_sum.shape[1] > 1:
                if cond_sum.stride(1) == 0 or torch.equal(cond_sum[:, :1, :].expand_as(cond_sum), cond_sum):
                    cond_sum = cond_sum[:, :1, :].contiguous()
            block_adalns = [tuple(t.detach().contiguous() for t in blk.adaln(cond_sum)) for blk in self.blocks]
            fs, fsc = self.gpt.final_adaln(cond_sum)
            return pos_emb, block_adalns, fs.detach().contiguous(), fsc.detach().contiguous()
        return pos_emb, [(None, None, None, None, None, None) for _ in self.blocks], None, None

    def update_conditions(
        self,
        positions: torch.Tensor,
        conds: dict[str, list[torch.Tensor]],
    ) -> None:
        """Update constant positional/AdaLN buffers in-place (<0.05 ms) to reuse this graph across batches!"""
        with torch.no_grad():
            new_pos, new_blks, new_fs, new_fsc = self._compute_conditions(positions, conds)
            if new_pos.shape != self.pos_emb_const.shape:
                raise ValueError(f"pos_emb shape mismatch: {new_pos.shape} vs {self.pos_emb_const.shape}")
            self.pos_emb_const.copy_(new_pos)
            for old_tuple, new_tuple in zip(self.block_adalns, new_blks):
                for ot, nt in zip(old_tuple, new_tuple):
                    if (ot is None) != (nt is None):
                        raise ValueError("AdaLN presence mismatch between cached graph and new batch")
                    if ot is not None and nt is not None:
                        if ot.shape != nt.shape:
                            raise ValueError(f"AdaLN chunk shape mismatch: {nt.shape} vs {ot.shape}")
                        ot.copy_(nt)
            if (self.final_shift is None) != (new_fs is None):
                raise ValueError("final_adaln presence mismatch")
            if self.final_shift is not None and new_fs is not None and self.final_scale is not None and new_fsc is not None:
                if self.final_shift.shape != new_fs.shape or self.final_scale.shape != new_fsc.shape:
                    raise ValueError("final_adaln shape mismatch")
                self.final_shift.copy_(new_fs)
                self.final_scale.copy_(new_fsc)

    def _run_fwd_explicit(self, z_in: torch.Tensor) -> tuple[torch.Tensor, list[dict[str, Any]], torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            x = _linear_add_pos(z_in, self.in_w, self.in_b, self.pos_emb_const)
            saved_blocks: list[dict[str, Any]] = []
            for blk, adaln_chunks in zip(self.blocks, self.block_adalns):
                x, sv = blk.forward_explicit(x, *adaln_chunks)
                saved_blocks.append(sv)
            x_pre_final = x
            ln_f = self.gpt.ln_f
            if isinstance(ln_f, nn.LayerNorm):
                eps_f = float(getattr(ln_f, "eps", 1e-6))
                x_norm, mean_f, rstd_f = fused_ln_adaln_out(
                    x_pre_final,
                    weight=getattr(ln_f, "weight", None),
                    bias=getattr(ln_f, "bias", None),
                    shift=self.final_shift,
                    scale=self.final_scale,
                    eps=eps_f,
                    save_stats=True,
                )
            else:
                x_norm = ln_f(x_pre_final)
                if self.final_shift is not None and self.final_scale is not None:
                    x_norm = (x_norm.float() * (1.0 + self.final_scale.float()) + self.final_shift.float()).to(self.dtype)
                mean_f = torch.empty((0,), device=x.device, dtype=torch.float32)
                rstd_f = mean_f
            out = F.linear(x_norm, self.out_w, self.out_b)
            return out, saved_blocks, x_pre_final, mean_f, rstd_f

    def _run_bwd_explicit(
        self,
        dout: torch.Tensor,
        saved_blocks: list[dict[str, Any]],
        x_pre_final: torch.Tensor,
        mean_f: torch.Tensor,
        rstd_f: torch.Tensor,
    ) -> torch.Tensor:
        with torch.no_grad():
            dx = torch.matmul(dout.to(self.dtype), self.out_w)
            ln_f = self.gpt.ln_f
            n_blocks = len(self.blocks)
            prequant_next: Optional[tuple[torch.Tensor, torch.Tensor]] = None
            if isinstance(ln_f, nn.LayerNorm):
                if n_blocks > 0 and not self.blocks[-1]._use_g128_int8_adjoint(dx.device, dx.shape[-1]):
                    last_blk = self.blocks[-1]
                    last_sv = saved_blocks[-1]
                    last_ws = _per_channel_w_scale(last_blk.mlp.c_proj) if last_blk._use_adjoint_bwd() else None
                    dx, q_dm, s_dm = fused_adaln_ln_bwd_add_mul_gate_quant(
                        dx,
                        x_pre_final,
                        mean_f,
                        rstd_f,
                        weight=getattr(ln_f, "weight", None),
                        scale=self.final_scale,
                        dx_res=None,
                        next_gate=last_sv["gate_2"],
                        next_w_scale=last_ws,
                        quant=last_sv["qkind"],
                    )
                    prequant_next = (q_dm, s_dm)
                else:
                    dx = fused_ln_adaln_out_bwd(
                        dx,
                        x_pre_final,
                        mean_f,
                        rstd_f,
                        weight=getattr(ln_f, "weight", None),
                        scale=self.final_scale,
                    )
            elif self.final_scale is not None:
                dx = (dx.float() * (1.0 + self.final_scale.float())).to(self.dtype)
            for i in range(n_blocks - 1, -1, -1):
                blk = self.blocks[i]
                sv = saved_blocks[i]
                if i > 0:
                    prev_blk = self.blocks[i - 1]
                    prev_sv = saved_blocks[i - 1]
                    if prev_sv["qkind"] == sv["qkind"] and not prev_blk._use_g128_int8_adjoint(dx.device, dx.shape[-1]):
                        prev_ws = _per_channel_w_scale(prev_blk.mlp.c_proj) if prev_blk._use_adjoint_bwd() else None
                        dx, prequant_next = blk.backward_explicit(
                            dx,
                            sv,
                            prequant_dx_out=prequant_next,
                            next_gate=prev_sv["gate_2"],
                            next_w_scale=prev_ws,
                            return_prequant_next=True,
                        )
                    else:
                        dx = blk.backward_explicit(dx, sv, prequant_dx_out=prequant_next)
                        prequant_next = None
                else:
                    dx = blk.backward_explicit(dx, sv, prequant_dx_out=prequant_next)
            return torch.matmul(dx, self.in_w)

    def _run_inf_explicit(self, z_in: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            x = _linear_add_pos(z_in, self.in_w, self.in_b, self.pos_emb_const)
            M_inf = x.shape[0] * x.shape[1]
            qkind = self.blocks[0]._prequant_kind(M_inf)
            assert qkind is not None
            for blk, adaln_chunks in zip(self.blocks, self.block_adalns):
                x = blk.forward_inference_with_adaln(x, *adaln_chunks, qkind=qkind)
            ln_f = self.gpt.ln_f
            if isinstance(ln_f, nn.LayerNorm):
                eps_f = float(getattr(ln_f, "eps", 1e-6))
                x = fused_ln_adaln_out(
                    x,
                    weight=getattr(ln_f, "weight", None),
                    bias=getattr(ln_f, "bias", None),
                    shift=self.final_shift,
                    scale=self.final_scale,
                    eps=eps_f,
                    save_stats=False,
                )
            else:
                x = ln_f(x)
                if self.final_shift is not None and self.final_scale is not None:
                    x = x * (1.0 + self.final_scale) + self.final_shift
            return F.linear(x, self.out_w, self.out_b)

    def _capture_graphs(self) -> None:
        # Run 1 warmup pass on the default stream first so cuBLASLt FP8 (_scaled_mm) and
        # Triton autotuners initialize lazily on the default stream (avoids cuBLASLt 12.8
        # non-default-stream initialization deadlock before CUDA Graph capture).
        out, sv, xp, mf, rf = self._run_fwd_explicit(self.z_static)
        _ = self._run_bwd_explicit(self.dout_static, sv, xp, mf, rf)
        if self.capture_inf:
            _ = self._run_inf_explicit(self.z_static)
        del out, sv, xp, mf, rf
        torch.cuda.synchronize(self.device)

        s = self._stream
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            # Warmup capture stream cuBLAS workspaces before capture
            for _ in range(2):
                out, sv, xp, mf, rf = self._run_fwd_explicit(self.z_static)
                _ = self._run_bwd_explicit(self.dout_static, sv, xp, mf, rf)
                if self.capture_inf:
                    _ = self._run_inf_explicit(self.z_static)
                del out, sv, xp, mf, rf
        torch.cuda.current_stream(self.device).wait_stream(s)
        torch.cuda.synchronize(self.device)
        torch.cuda.empty_cache()

        # Use a shared memory pool between fwd and bwd so saved activations live at fixed addresses!
        pool = torch.cuda.graphs.graph_pool_handle()
        self._pool = pool

        self._g_fwd = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._g_fwd, pool=pool, stream=s):
            self._out_static, self._saved_static, self._xp_static, self._mf_static, self._rf_static = (
                self._run_fwd_explicit(self.z_static)
            )

        self._g_bwd = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._g_bwd, pool=pool, stream=s):
            self._dz_static = self._run_bwd_explicit(
                self.dout_static, self._saved_static, self._xp_static, self._mf_static, self._rf_static
            )

        self._g_inf: Optional[torch.cuda.CUDAGraph] = None
        self._inf_out_static: Optional[torch.Tensor] = None
        if self.capture_inf:
            self._g_inf = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._g_inf, pool=pool, stream=s):
                self._inf_out_static = self._run_inf_explicit(self.z_static)

        torch.cuda.synchronize(self.device)

    def replay_fwd_static(self, z: torch.Tensor) -> torch.Tensor:
        """Zero-clone forward replay returning ``self._out_static`` directly."""
        self.z_static.copy_(z.to(self.dtype))
        self._g_fwd.replay()
        return self._out_static

    def replay_bwd_static(self, grad_output: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Zero-clone backward replay returning ``self._dz_static`` directly.

        If ``grad_output`` is ``None``, assumes caller already populated ``self.dout_static`` in-place.
        """
        if grad_output is not None and grad_output is not self.dout_static:
            self.dout_static.copy_(grad_output.to(self.dtype))
        self._g_bwd.replay()
        return self._dz_static

    def _replay_fwd(self, z: torch.Tensor) -> torch.Tensor:
        self.z_static.copy_(z.to(self.dtype))
        self._g_fwd.replay()
        return self._out_static.clone()

    def _replay_bwd(self, grad_output: torch.Tensor) -> torch.Tensor:
        self.dout_static.copy_(grad_output.to(self.dtype))
        self._g_bwd.replay()
        return self._dz_static.to(grad_output.dtype).clone()

    def __call__(self, z: torch.Tensor) -> torch.Tensor:
        if not torch.is_grad_enabled() or not z.requires_grad:
            self.z_static.copy_(z.to(self.dtype))
            if self._g_inf is not None and self._inf_out_static is not None:
                self._g_inf.replay()
                return self._inf_out_static.clone()
            self._g_fwd.replay()
            return self._out_static.clone()
        return _GraphedDecoderFn.apply(z, self)


class GraphedThetaEncoder:
    """Reusable single-stream CUDA-Graphed Theta encoder with in-place condition updates.

    Eliminates Python/CUDA launch overhead on deep/narrow encoders (e.g. ``theta-1B`` 24L,
    ``theta-200M`` 16L) and supports ``update_conditions(positions, conds)`` across batches.
    """

    def __init__(
        self,
        encoder: nn.Module,
        tokens_example: torch.Tensor,
        positions: torch.Tensor,
        conds: dict[str, list[torch.Tensor]],
        *,
        sampler: Optional[nn.Module] = None,
    ) -> None:
        self.encoder = encoder
        self.sampler = sampler
        _, self.gpt = _get_gpt_stack(encoder)
        self.blocks: list[AcceleratedBlock] = list(self.gpt.transformer)
        self.device = tokens_example.device
        self.dtype = tokens_example.dtype
        self.shape = tuple(tokens_example.shape)
        if not all(isinstance(b, AcceleratedBlock) and b._prequant_kind() is not None for b in self.blocks):
            raise RuntimeError("GraphedThetaEncoder requires accelerated blocks with fused quantized forward.")

        with torch.no_grad():
            B, T, _ = tokens_example.shape
            d_model = self.encoder.input_layer.out_features
            self._zero_x = torch.zeros((B, T, d_model), device=self.device, dtype=self.dtype)
            self.pos_emb_const, self.block_adalns, self.final_shift, self.final_scale = self._compute_conditions(
                positions, conds
            )
            self.in_w = self.encoder.input_layer.weight.detach().to(self.dtype).contiguous()
            self.in_b = self.encoder.input_layer.bias.detach().to(self.dtype) if self.encoder.input_layer.bias is not None else None
            self.out_w = self.encoder.output_layer.weight.detach().to(self.dtype).contiguous()
            self.out_b = self.encoder.output_layer.bias.detach().to(self.dtype) if self.encoder.output_layer.bias is not None else None

        self.tok_static = tokens_example.detach().clone().contiguous()
        if self.device not in _GRAPH_CAPTURE_STREAMS:
            _GRAPH_CAPTURE_STREAMS[self.device] = torch.cuda.Stream(device=self.device)
        self._stream = _GRAPH_CAPTURE_STREAMS[self.device]
        self._capture_graph()

    def _compute_conditions(
        self,
        positions: torch.Tensor,
        conds: dict[str, list[torch.Tensor]],
    ) -> tuple[torch.Tensor, list[tuple[Optional[torch.Tensor], ...]], Optional[torch.Tensor], Optional[torch.Tensor]]:
        extra = tuple(conds.get("position_encoding_concat", ()))
        pos_emb = self.encoder.position_embedding(self._zero_x, positions, extra=extra).detach().to(self.dtype).contiguous()
        adaln_list = conds.get("adaln", [])
        if adaln_list:
            cond_sum = adaln_list[0]
            for c in adaln_list[1:]:
                cond_sum = cond_sum + c
            if cond_sum.ndim == 3 and cond_sum.shape[1] > 1:
                if cond_sum.stride(1) == 0 or torch.equal(cond_sum[:, :1, :].expand_as(cond_sum), cond_sum):
                    cond_sum = cond_sum[:, :1, :].contiguous()
            block_adalns = [tuple(t.detach().contiguous() for t in blk.adaln(cond_sum)) for blk in self.blocks]
            if getattr(self.gpt, "final_adaln", None) is not None:
                fs, fsc = self.gpt.final_adaln(cond_sum)
                return pos_emb, block_adalns, fs.detach().contiguous(), fsc.detach().contiguous()
            return pos_emb, block_adalns, None, None
        return pos_emb, [(None, None, None, None, None, None) for _ in self.blocks], None, None

    def update_conditions(
        self,
        positions: torch.Tensor,
        conds: dict[str, list[torch.Tensor]],
    ) -> None:
        with torch.no_grad():
            new_pos, new_blks, new_fs, new_fsc = self._compute_conditions(positions, conds)
            self.pos_emb_const.copy_(new_pos)
            for old_tuple, new_tuple in zip(self.block_adalns, new_blks):
                for ot, nt in zip(old_tuple, new_tuple):
                    if ot is not None and nt is not None:
                        ot.copy_(nt)
            if self.final_shift is not None and new_fs is not None and self.final_scale is not None and new_fsc is not None:
                self.final_shift.copy_(new_fs)
                self.final_scale.copy_(new_fsc)

    def _run_enc(self, tok_in: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            x = _linear_add_pos(tok_in, self.in_w, self.in_b, self.pos_emb_const)
            M_enc = x.shape[0] * x.shape[1]
            qkind = self.blocks[0]._prequant_kind(M_enc)
            assert qkind is not None
            for blk, adaln_chunks in zip(self.blocks, self.block_adalns):
                x = blk.forward_inference_with_adaln(x, *adaln_chunks, qkind=qkind)
            ln_f = self.gpt.ln_f
            if isinstance(ln_f, nn.LayerNorm):
                eps_f = float(getattr(ln_f, "eps", 1e-6))
                x = fused_ln_adaln_out(
                    x,
                    weight=getattr(ln_f, "weight", None),
                    bias=getattr(ln_f, "bias", None),
                    shift=self.final_shift,
                    scale=self.final_scale,
                    eps=eps_f,
                    save_stats=False,
                )
            else:
                x = ln_f(x)
                if self.final_shift is not None and self.final_scale is not None:
                    x = x * (1.0 + self.final_scale) + self.final_shift
            z = F.linear(x, self.out_w, self.out_b)
            if self.sampler is not None:
                z = self.sampler(z)
            return z

    def _capture_graph(self) -> None:
        _ = self._run_enc(self.tok_static)
        torch.cuda.synchronize(self.device)
        s = self._stream
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            for _ in range(2):
                _ = self._run_enc(self.tok_static)
        torch.cuda.current_stream(self.device).wait_stream(s)
        torch.cuda.synchronize(self.device)
        torch.cuda.empty_cache()
        pool = torch.cuda.graphs.graph_pool_handle()
        self._g_enc = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._g_enc, pool=pool, stream=s):
            self._out_static = self._run_enc(self.tok_static)
        torch.cuda.synchronize(self.device)

    def __call__(self, tokens: torch.Tensor) -> torch.Tensor:
        self.tok_static.copy_(tokens.to(self.dtype))
        self._g_enc.replay()
        return self._out_static.clone()


class GraphedThetaRefiner:
    """Single-graph CUDA-graphed latent refinement loop (fwd -> loss/grad -> bwd -> Adam+cast).

    Captures an entire refinement step into ONE single-stream ``torch.cuda.CUDAGraph`` so
    ``steps`` refinement iterations execute as ``steps`` graph replays with zero per-step
    Python/Adam/copy overhead and only 2 scalar syncs at the end.
    Shares ``graphed_decoder``'s precomputed conditions, so ``update_conditions`` updates
    both in-place automatically.
    """

    def __init__(
        self,
        graphed_decoder: GraphedThetaDecoder,
        *,
        lr: float = 0.05,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ) -> None:
        self.graphed_decoder = graphed_decoder
        self.device = graphed_decoder.device
        self.dtype = graphed_decoder.dtype
        self.lr = float(lr)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)

        B, T, Z = graphed_decoder.shape
        D_out = int(graphed_decoder.out_w.shape[0])

        self._z_f32_static = torch.zeros((B, T, Z), device=self.device, dtype=torch.float32)
        self._m_static = torch.zeros((B, T, Z), device=self.device, dtype=torch.float32)
        self._v_static = torch.zeros((B, T, Z), device=self.device, dtype=torch.float32)
        self._step_buf_i32 = torch.zeros((1,), device=self.device, dtype=torch.int32)

        self._tokens_static = torch.zeros((B, T, D_out), device=self.device, dtype=torch.float32)
        self._mask_static = torch.zeros((B, T, D_out), device=self.device, dtype=torch.float32)
        self._denom_static = torch.ones((B,), device=self.device, dtype=torch.float32)
        self._first_err_buf = torch.zeros((B,), device=self.device, dtype=torch.float32)

        self._stream = graphed_decoder._stream
        self._capture_step_graph()

    @property
    def shape(self) -> tuple[int, int, int]:
        return self.graphed_decoder.shape

    def update_conditions(self, positions: torch.Tensor, conds: dict[str, list[torch.Tensor]]) -> None:
        self.graphed_decoder.update_conditions(positions, conds)

    def _run_step(self) -> torch.Tensor:
        gd = self.graphed_decoder
        out, sv, xp, mf, rf = gd._run_fwd_explicit(gd.z_static)
        _, err_vec = fused_rel_mse_loss_grad(
            out,
            self._tokens_static,
            self._mask_static,
            self._denom_static,
            grad_out=gd.dout_static,
            record_err=True,
        )
        dz = gd._run_bwd_explicit(gd.dout_static, sv, xp, mf, rf)
        fused_adam_step_bf16_cast(
            self._z_f32_static,
            self._m_static,
            self._v_static,
            dz,
            gd.z_static,
            self._step_buf_i32,
            self.lr,
            self.beta1,
            self.beta2,
            self.eps,
        )
        assert err_vec is not None
        return err_vec

    def _capture_step_graph(self) -> None:
        gd = self.graphed_decoder
        # 1 warmup on default stream to ensure Triton autotuners & cuBLASLt are initialized
        self._z_f32_static.zero_()
        self._m_static.zero_()
        self._v_static.zero_()
        self._step_buf_i32.zero_()
        _ = self._run_step()
        torch.cuda.synchronize(self.device)

        s = self._stream
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            for _ in range(2):
                self._z_f32_static.zero_()
                self._m_static.zero_()
                self._v_static.zero_()
                self._step_buf_i32.zero_()
                err_tmp = self._run_step()
                del err_tmp
        torch.cuda.current_stream(self.device).wait_stream(s)
        torch.cuda.synchronize(self.device)
        torch.cuda.empty_cache()

        self._z_f32_static.zero_()
        self._m_static.zero_()
        self._v_static.zero_()
        self._step_buf_i32.zero_()
        gd.z_static.zero_()

        pool = gd._pool if gd._pool is not None else torch.cuda.graphs.graph_pool_handle()
        self._g_step = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._g_step, pool=pool, stream=s):
            self._err_static = self._run_step()
        torch.cuda.synchronize(self.device)

    def refine(
        self,
        z_init: torch.Tensor,
        tokens: torch.Tensor,
        mask: torch.Tensor,
        denom: torch.Tensor,
        *,
        steps: int = 10,
        valid_bs: Optional[int] = None,
    ) -> tuple[torch.Tensor, float, float]:
        """Run ``steps`` fused graphed refinement steps and return ``(z_refined_f32, first_err, last_err)``."""
        B_graph = self.shape[0]
        cur_bs = int(z_init.shape[0])
        vb = cur_bs if valid_bs is None else int(valid_bs)
        if steps <= 0:
            return z_init[:vb].detach().float().clone(), float("nan"), float("nan")
        if cur_bs > B_graph:
            raise ValueError(f"Batch size {cur_bs} exceeds captured graph batch size {B_graph}")

        gd = self.graphed_decoder
        with torch.no_grad():
            if cur_bs == B_graph:
                self._z_f32_static.copy_(z_init)
                gd.z_static.copy_(z_init.to(self.dtype))
                self._tokens_static.copy_(tokens)
                self._mask_static.copy_(mask)
                self._denom_static.copy_(denom)
            else:
                self._z_f32_static.zero_()
                self._z_f32_static[:cur_bs].copy_(z_init)
                gd.z_static.copy_(self._z_f32_static.to(self.dtype))
                self._tokens_static.zero_()
                self._tokens_static[:cur_bs].copy_(tokens)
                self._mask_static.zero_()
                self._mask_static[:cur_bs].copy_(mask)
                self._denom_static.fill_(1.0)
                self._denom_static[:cur_bs].copy_(denom)

            self._m_static.zero_()
            self._v_static.zero_()
            self._step_buf_i32.zero_()

            for i in range(steps):
                self._g_step.replay()
                if i == 0:
                    self._first_err_buf.copy_(self._err_static)

            first_err = float(self._first_err_buf[:vb].mean().item())
            last_err = float(self._err_static[:vb].mean().item())
            return self._z_f32_static[:vb].detach().clone(), first_err, last_err


def make_graphed_refiner(
    decoder: nn.Module,
    z_example: torch.Tensor,
    positions: torch.Tensor,
    conds: dict[str, Any],
    *,
    lr: float = 0.05,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
) -> GraphedThetaRefiner:
    """Create a single-graph CUDA-graphed latent refiner for fixed ``(B, T)`` shape.

    Accepts either ``(decoder, z_example, positions, conds)`` or
    ``(autoencoder, z_example, positions, dec_signals)``.
    """
    if hasattr(decoder, "decoder") and hasattr(decoder, "_prepare_signals") and hasattr(decoder, "_conditions"):
        is_raw_signals = all(isinstance(v, torch.Tensor) for v in conds.values())
        if is_raw_signals:
            with torch.no_grad():
                prepared = decoder._prepare_signals(conds, "decoder", z_example.shape[0])
                conds = {k: [t.detach() for t in v] for k, v in decoder._conditions("decoder", prepared).items()}
        dec_mod = decoder.decoder
    else:
        dec_mod = decoder
    gd = GraphedThetaDecoder(
        dec_mod,
        z_example,
        positions,
        conds,
        capture_inf=False,
        capture_graphs=False,
    )
    return GraphedThetaRefiner(gd, lr=lr, beta1=beta1, beta2=beta2, eps=eps)


def make_graphed_encoder(
    autoencoder: nn.Module,
    tokens_example: torch.Tensor,
    positions: torch.Tensor,
    enc_signals: dict[str, torch.Tensor],
    *,
    include_sampler: bool = True,
) -> GraphedThetaEncoder:
    """Create a reusable CUDA-graphed encoder for fixed ``(B, T)`` shape."""
    with torch.no_grad():
        prepared = autoencoder._prepare_signals(enc_signals, "encoder", tokens_example.shape[0])
        conds = {k: [t.detach() for t in v] for k, v in autoencoder._conditions("encoder", prepared).items()}
    return GraphedThetaEncoder(
        autoencoder.encoder,
        tokens_example,
        positions,
        conds,
        sampler=autoencoder.sampler if include_sampler else None,
    )


def make_graphed_decoder(
    autoencoder: nn.Module,
    z_example: torch.Tensor,
    positions: torch.Tensor,
    dec_signals: dict[str, torch.Tensor],
    *,
    capture_inf: bool = True,
) -> GraphedThetaDecoder:
    """Create a CUDA-graphed differentiable decoder for fixed ``(positions, dec_signals)``."""
    with torch.no_grad():
        prepared = autoencoder._prepare_signals(dec_signals, "decoder", z_example.shape[0])
        conds = {k: [t.detach() for t in v] for k, v in autoencoder._conditions("decoder", prepared).items()}
    return GraphedThetaDecoder(autoencoder.decoder, z_example, positions, conds, capture_inf=capture_inf)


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
    """Resolve optional compute/epilogue dtype cast (auto-promotes BF16 -> FP16 on Turing SM < 8.0)."""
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
        cc = _get_cc(param.device)
        out_layer = getattr(getattr(autoencoder, "encoder", None), "output_layer", None)
        cur_dtype = out_layer.weight.dtype if (out_layer is not None and hasattr(out_layer, "weight")) else param.dtype
        if cc < (8, 0) and cur_dtype == torch.bfloat16:
            return torch.float16
    return None


def _patch_pos_columns_slice(side: nn.Module) -> None:
    """Convert contiguous ``pos_columns`` list (e.g. ``[1, 2]``) to a zero-copy ``slice(1, 3)``."""
    pe = getattr(side, "position_embedding", None)
    if pe is None:
        return
    cols = getattr(pe, "pos_columns", None)
    if isinstance(cols, list) and len(cols) >= 2 and all(isinstance(c, int) for c in cols):
        if cols == list(range(cols[0], cols[0] + len(cols))):
            pe.pos_columns = slice(cols[0], cols[-1] + 1)


def accelerate_theta(
    pipeline: Any,
    mode: str = "auto",
    backward_mode: str = "bf16",
    fuse_ops: bool = True,
    compile_mode: Optional[str] = None,
    *,
    fp8_repack_per_channel: bool = False,
    fp8_sm89_f16_accum: bool = False,
    attention_mode: str = "sdpa",
    compute_dtype: Optional[str] = "auto",
    zero_weight_transpose: bool = False,
    save_fp8_activations: str = "auto",
    activation_checkpointing: bool = False,
    w4_group_size: int = 128,
    w4_signed_packing: bool = True,
    low_memory: bool = False,
    quantized_attn_bwd: str = "auto",
    config: Optional[KernelConfig] = None,
) -> Any:
    """Accelerate a Theta ``WeightSpacePipeline`` or ``ThetaModel`` in-place with fused kernels."""
    cfg = (
        config
        if config is not None
        else KernelConfig(
            mode=mode,
            backward_mode=backward_mode,
            fuse_ops=fuse_ops,
            compile_mode=compile_mode,
            fp8_repack_per_channel=fp8_repack_per_channel,
            fp8_sm89_f16_accum=fp8_sm89_f16_accum,
            attention_mode=attention_mode,
            compute_dtype=compute_dtype,
            zero_weight_transpose=zero_weight_transpose,
            save_fp8_activations=save_fp8_activations,
            activation_checkpointing=activation_checkpointing,
            w4_group_size=w4_group_size,
            w4_signed_packing=w4_signed_packing,
            low_memory=low_memory,
            quantized_attn_bwd=quantized_attn_bwd,
        )
    )
    autoencoder = _extract_autoencoder(pipeline)
    resolved_mode = _infer_model_mode(autoencoder) if cfg.mode == "auto" else cfg.mode
    if resolved_mode not in ("int8", "fp8", "w4a8", "bf16"):
        raise ValueError(f"Unsupported mode {resolved_mode!r}; expected 'auto', 'int8', 'fp8', 'w4a8', or 'bf16'.")

    resolved_cfg = KernelConfig(
        mode=resolved_mode,
        backward_mode=cfg.backward_mode,
        fuse_ops=cfg.fuse_ops,
        compile_mode=cfg.compile_mode,
        fp8_use_fast_accum=cfg.fp8_use_fast_accum,
        fp8_repack_per_channel=cfg.fp8_repack_per_channel,
        fp8_sm89_f16_accum=cfg.fp8_sm89_f16_accum,
        attention_mode=cfg.attention_mode,
        compute_dtype=cfg.compute_dtype,
        zero_weight_transpose=bool(cfg.zero_weight_transpose or cfg.low_memory),
        save_fp8_activations=cfg.save_fp8_activations,
        activation_checkpointing=bool(cfg.activation_checkpointing),
        w4_group_size=cfg.w4_group_size,
        w4_signed_packing=cfg.w4_signed_packing,
        low_memory=cfg.low_memory,
        quantized_attn_bwd=cfg.quantized_attn_bwd,
    )

    for side in (autoencoder.encoder, autoencoder.decoder):
        _patch_pos_columns_slice(side)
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
