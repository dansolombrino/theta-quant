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

from .fast_ops import (
    SM89_F16ACC_WEIGHT_MAX,
    fused_block128_fp8_f16acc_matmul,
    fused_fp8_matmul,
    fused_int8_matmul,
    fused_w4a8_int4_g128_matmul,
    pack_int4_g128_for_w4a8,
    unpack_int4_g128_for_w4a8,
)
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
from .v3_ops import (
    fused_fp8_adjoint_matmul,
    fused_fp8_splitk_matmul,
    fused_gate_res_epilogue,
    fused_int32_dequant_res_gate_epilogue,
    fused_int8_adjoint_matmul,
    fused_matmul_bhtd,
    fused_mul_gate_quant_v3,
    fused_w4a8_signed_matmul,
    pack_int4_signed_for_w4a8,
    unpack_int4_signed_for_w4a8,
)
from .v4_ops import (
    _get_cc,
    _ref_dequant_nvfp4,
    compute_nvfp4_col_scale,
    compute_w4_signed_col_scale,
    fused_adjoint_fp8_splitk_l2_matmul,
    fused_adjoint_int8_splitk_l2_matmul,
    fused_c_attn_qk_rmsnorm,
    fused_c_attn_sage_prep,
    fused_cfc_gelu_g128_fp8,
    fused_cproj_bwd_gelu_bwd_g128_fp8,
    fused_fp8_splitk_l2_matmul,
    fused_g128_fp8_adjoint_matmul,
    fused_g128_fp8_matmul,
    fused_int8_matmul_fp8_out,
    fused_int8_splitk_l2_matmul,
    fused_nvfp4_fp8_splitk_l2_matmul,
    fused_w4a8_coalesced_splitk_l2_matmul,
    unpack_nvfp4_to_int8,
    unpack_nvfp4_to_int8_transposed,
    unpack_w4_signed_to_int8,
    unpack_w4_signed_to_int8_transposed,
)
from .v5_mlp_gemm import (
    compute_nvfp4_row_scale,
    compute_w4_signed_row_scale,
    fused_cfc_gelu_g128_fp8_v5,
    fused_cfc_gelu_g128_int8,
    fused_cproj_bwd_gelu_bwd_g128_fp8_v5,
    fused_cproj_bwd_gelu_bwd_g128_int8,
    fused_fp8_cublaslt_matmul,
    fused_fp8_kpromote128_matmul,
    fused_g128_fp8_matmul_v5,
    fused_g128_int8_matmul,
    unpack_nvfp4_to_fp8,
    unpack_nvfp4_to_fp8_transposed,
)
from .v5_smallm import (
    fused_fp8_splitk_v5,
    fused_int8_splitk_v5,
    fused_nvfp4_f16_splitk_v5,
    fused_w4a8_splitk_v5,
)


def _is_sm89(device: torch.device) -> bool:
    return device.type == "cuda" and _get_cc(device) == (8, 9)


def _is_sm89_plus(device: torch.device) -> bool:
    return device.type == "cuda" and _get_cc(device) >= (8, 9)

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
        out_2d = module._mm_int8(x_i8, x_scale, module.weight_int8, module.weight_scale, bias=bias, out_dtype=out_dtype)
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
                if module.zero_weight_transpose:
                    dy_i8, dy_scale = fused_mul_gate_quant_v3(
                        dy_2d, None, quant="int8", w_scale=module.weight_scale
                    )
                    dx_2d = module.backward_prequant_adjoint(dy_i8, dy_scale, out_dtype=grad_dtype)
                else:
                    dy_i8, dy_scale = fused_row_quant_int8(dy_2d)
                    dx_2d = module.backward_prequant(dy_i8, dy_scale, out_dtype=grad_dtype)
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
        zero_weight_transpose: bool = False,
    ) -> None:
        super().__init__()
        if backward_mode not in ("bf16", "int8"):
            raise ValueError(f"Unsupported backward_mode {backward_mode!r}; expected 'bf16' or 'int8'")
        self.in_features = in_features
        self.out_features = out_features
        self.backward_mode = backward_mode
        self.zero_weight_transpose = zero_weight_transpose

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

        with torch.inference_mode(False), torch.no_grad():
            w_t = (self.weight_int8.float() * self.weight_scale.unsqueeze(1)).t().contiguous()
            w_i8_t, w_scale_t = fused_row_quant_int8(w_t)
            self._cached_weight_int8_t = w_i8_t.contiguous()
            self._cached_weight_scale_t = w_scale_t.contiguous()
        return self._cached_weight_int8_t, self._cached_weight_scale_t

    def _mm_int8(
        self,
        x_i8: torch.Tensor,
        x_scale: torch.Tensor,
        w_i8: torch.Tensor,
        w_scale: torch.Tensor,
        *,
        bias: Optional[torch.Tensor] = None,
        out_dtype: torch.dtype = torch.bfloat16,
        res: Optional[torch.Tensor] = None,
        gate: Optional[torch.Tensor] = None,
        seq_len: int = 0,
        out_bhtd: Optional[tuple[int, int, int, int]] = None,
    ) -> torch.Tensor:
        """Dispatch L2-resident Split-K INT8 on small M (<=256) and fused Triton INT8 GEMM on large M."""
        M, K = x_i8.shape
        N = w_i8.shape[0]
        if x_i8.is_cuda and _get_cc(x_i8.device) >= (8, 0) and K >= 64 and N >= 64 and M >= 16:
            if M <= 256:
                return fused_int8_splitk_v5(
                    x_i8,
                    w_i8,
                    x_scale.reshape(-1),
                    w_scale,
                    bias=bias,
                    out_dtype=out_dtype,
                    res=res,
                    gate=gate,
                    seq_len=seq_len if seq_len > 0 else None,
                    out_bhtd=out_bhtd,
                )
            if out_bhtd is not None and bias is None and res is None and gate is None:
                return fused_matmul_bhtd(
                    x_i8,
                    w_i8,
                    x_scale.reshape(-1),
                    w_scale,
                    out_bhtd,
                    is_fp8=False,
                    out_dtype=out_dtype,
                )
            out = fused_int8_matmul(
                x_i8,
                w_i8,
                x_scale.reshape(-1),
                w_scale,
                bias=bias,
                out_dtype=out_dtype,
                res=res,
                gate=gate,
                seq_len=seq_len,
            )
            if out_bhtd is not None:
                B, H, T, D = out_bhtd
                return out.view(B, T, H, D).transpose(1, 2).contiguous()
            return out
        acc = _safe_int_mm(x_i8, w_i8.t())
        out = fused_int32_dequant_res_gate_epilogue(
            acc,
            x_scale.reshape(-1),
            w_scale,
            bias=bias,
            out_dtype=out_dtype,
            res=res,
            gate=gate,
            seq_len=seq_len,
        )
        if out_bhtd is not None:
            B, H, T, D = out_bhtd
            return out.view(B, T, H, D).transpose(1, 2).contiguous()
        return out

    def can_fuse_c_attn(self, M: int, H: int) -> bool:
        """Return True when fused ``c_attn`` + QK-RMSNorm / Sage prep is beneficial and supported."""
        if self.bias is not None or M < 16 or self.in_features < 64:
            return False
        if self.weight_int8.is_cuda and _get_cc(self.weight_int8.device) < (8, 0):
            return False
        if self.out_features % (3 * H) != 0:
            return False
        D = self.out_features // (3 * H)
        return D in (64, 128)

    def forward_c_attn_qk_rmsnorm(
        self,
        q_in: torch.Tensor,
        s_in: torch.Tensor,
        q_norm_w: torch.Tensor,
        k_norm_w: torch.Tensor,
        B: int,
        T: int,
        H: int,
        eps: float = 1e-6,
        *,
        out_dtype: torch.dtype = torch.bfloat16,
        save_rstd: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Fused ``c_attn`` INT8 GEMM + exact FP32 QK-RMSNorm writing contiguous ``[B, H, T, D]`` Q, K, V."""
        M = B * T
        if self.bias is None and q_in.is_cuda and _get_cc(q_in.device) >= (8, 0) and self.in_features >= 64:
            if 16 <= M <= 256:
                x_2d = q_in.reshape(M, self.in_features)
                if not x_2d.is_contiguous():
                    x_2d = x_2d.contiguous()
                return fused_int8_splitk_v5(
                    x_2d,
                    self.weight_int8,
                    s_in.reshape(-1),
                    self.weight_scale,
                    epilogue="c_attn_qk",
                    out_dtype=out_dtype,
                    q_norm_w=q_norm_w,
                    k_norm_w=k_norm_w,
                    B=B,
                    H=H,
                    eps=eps,
                    save_rstd=save_rstd,
                )
            if M > 256:
                return fused_c_attn_qk_rmsnorm(
                    q_in,
                    self.weight_int8,
                    s_in,
                    self.weight_scale,
                    q_norm_w,
                    k_norm_w,
                    B,
                    T,
                    H,
                    eps=eps,
                    quant="int8",
                    out_dtype=out_dtype,
                    save_rstd=save_rstd,
                )
        from .fast_ops import fused_qkv_qk_rmsnorm

        qkv = self.forward_prequant(q_in, s_in, out_dtype=out_dtype)
        res = fused_qkv_qk_rmsnorm(qkv, q_norm_w, k_norm_w, H, eps=eps, save_rstd=save_rstd)
        if save_rstd:
            return res  # type: ignore[return-value]
        q, k, v = res
        return q, k, v, None, None

    def forward_c_attn_sage_prep(
        self,
        q_in: torch.Tensor,
        s_in: torch.Tensor,
        q_norm_w: torch.Tensor,
        k_norm_w: torch.Tensor,
        B: int,
        T: int,
        H: int,
        eps: float = 1e-6,
        *,
        v_fp8: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Fused ``c_attn`` INT8 GEMM + SageAttention QKV prep (per-64-token INT8 Q/K + FP16/FP8 V)."""
        assert self.bias is None, "forward_c_attn_sage_prep requires bias=None"
        return fused_c_attn_sage_prep(
            q_in,
            self.weight_int8,
            s_in,
            self.weight_scale,
            q_norm_w,
            k_norm_w,
            B,
            T,
            H,
            eps=eps,
            quant="int8",
            v_fp8=v_fp8,
        )

    def forward_fp8_out(
        self,
        q_in: torch.Tensor,
        s_in: torch.Tensor,
        *,
        apply_gelu: bool = False,
    ) -> torch.Tensor:
        """INT8 GEMM writing 1-byte ``float8_e4m3fn`` directly (zero BF16 roundtrip on SM 8.9+)."""
        orig_shape = q_in.shape
        x_2d = q_in.reshape(-1, self.in_features)
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()
        out_2d = fused_int8_matmul_fp8_out(
            x_2d,
            self.weight_int8,
            s_in.reshape(-1),
            self.weight_scale,
            apply_gelu=apply_gelu,
            bias=self.bias,
        )
        return out_2d.view(*orig_shape[:-1], self.out_features)

    def forward_prequant(
        self,
        x_int8: torch.Tensor,
        x_scale: torch.Tensor,
        out_dtype: torch.dtype = torch.bfloat16,
        *,
        res: Optional[torch.Tensor] = None,
        gate: Optional[torch.Tensor] = None,
        seq_len: int = 0,
    ) -> torch.Tensor:
        """Fast-path consuming pre-quantized ``(x_int8, x_scale)`` with optional fused residual+gate."""
        orig_shape = x_int8.shape
        x_2d = x_int8.reshape(-1, self.in_features)
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()
        out_2d = self._mm_int8(
            x_2d,
            x_scale,
            self.weight_int8,
            self.weight_scale,
            bias=self.bias,
            out_dtype=out_dtype,
            res=res,
            gate=gate,
            seq_len=seq_len,
        )
        return out_2d.view(*orig_shape[:-1], self.out_features)

    def backward_prequant(
        self,
        dy_int8: torch.Tensor,
        dy_scale: torch.Tensor,
        out_dtype: torch.dtype = torch.bfloat16,
        *,
        out_bhtd: Optional[tuple[int, int, int, int]] = None,
    ) -> torch.Tensor:
        """Quantized backward ``dX = dY @ W`` consuming pre-quantized ``(dy_int8, dy_scale)``."""
        orig_shape = dy_int8.shape
        dy_2d = dy_int8.reshape(-1, self.out_features)
        if not dy_2d.is_contiguous():
            dy_2d = dy_2d.contiguous()
        w_i8_t, w_scale_t = self._get_transposed_int8()
        dx = self._mm_int8(
            dy_2d,
            dy_scale,
            w_i8_t,
            w_scale_t,
            bias=None,
            out_dtype=out_dtype,
            out_bhtd=out_bhtd,
        )
        if out_bhtd is not None:
            return dx
        return dx.view(*orig_shape[:-1], self.in_features)

    def forward_cfc_gelu_g128(
        self,
        q_in: torch.Tensor,
        s_in: torch.Tensor,
        *,
        save_fc_kind: Optional[str] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Fused INT8 ``c_fc`` GEMM + exact FP32 GELU + group-128 INT8 quant (+ optional 1-byte ``fc_out``)."""
        orig_shape = q_in.shape
        x_2d = q_in.reshape(-1, self.in_features)
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()
        M = x_2d.shape[0]
        if x_2d.is_cuda and _get_cc(x_2d.device) >= (8, 0) and 16 <= M <= 256 and self.in_features >= 64:
            q_g, s_g, fc_saved = fused_int8_splitk_v5(
                x_2d,
                self.weight_int8,
                s_in.reshape(-1),
                self.weight_scale,
                bias=self.bias,
                epilogue="cfc_gelu_g128",
                save_fc=save_fc_kind,
                out_quant="int8",
            )
        else:
            q_g, s_g, fc_saved = fused_cfc_gelu_g128_int8(
                x_2d,
                self.weight_int8,
                s_in.reshape(-1),
                self.weight_scale,
                bias=self.bias,
                save_fc_kind=save_fc_kind,
            )
        out_shape = (*orig_shape[:-1], self.out_features)
        return q_g.view(out_shape), s_g, (fc_saved.view(out_shape) if fc_saved is not None else None)

    def forward_g128(
        self,
        q_in: torch.Tensor,
        s_in_g128: torch.Tensor,
        *,
        out_dtype: torch.dtype = torch.bfloat16,
        res: Optional[torch.Tensor] = None,
        gate: Optional[torch.Tensor] = None,
        seq_len: int = 0,
    ) -> torch.Tensor:
        """Group-128 INT8 GEMM consuming ``(q_in, s_in_g128)`` with optional fused res+gate."""
        orig_shape = q_in.shape
        x_2d = q_in.reshape(-1, self.in_features)
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()
        M = x_2d.shape[0]
        if x_2d.is_cuda and _get_cc(x_2d.device) >= (8, 0) and 16 <= M <= 256 and self.in_features >= 128:
            out_2d = fused_int8_splitk_v5(
                x_2d,
                self.weight_int8,
                s_in_g128,
                self.weight_scale,
                g128_in=True,
                bias=self.bias,
                out_dtype=out_dtype,
                res=res,
                gate=gate,
                seq_len=seq_len if seq_len > 0 else None,
            )
        else:
            out_2d = fused_g128_int8_matmul(
                x_2d,
                self.weight_int8,
                s_in_g128,
                self.weight_scale,
                bias=self.bias,
                res=res,
                gate=gate,
                seq_len=seq_len if seq_len > 0 else None,
                out_dtype=out_dtype,
                adjoint=False,
            )
        return out_2d.view(*orig_shape[:-1], self.out_features)

    def backward_cproj_gelu_bwd_g128(
        self,
        q_in: torch.Tensor,
        s_in: torch.Tensor,
        fc_out_saved: torch.Tensor,
        *,
        fc_out_kind: str = "fp8",
        w_scale_next: Optional[torch.Tensor] = None,
        adjoint: bool = False,
        g128_in: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fused ``mlp.c_proj`` INT8 backward + ``GELU'(fc_out)`` + group-128 INT8 quant."""
        orig_shape = q_in.shape
        dy_2d = q_in.reshape(-1, self.out_features)
        if not dy_2d.is_contiguous():
            dy_2d = dy_2d.contiguous()
        M = dy_2d.shape[0]
        if adjoint:
            b_i8 = self.weight_int8
            b_scale: Optional[torch.Tensor] = None
        else:
            b_i8, b_scale = self._get_transposed_int8()
        if dy_2d.is_cuda and _get_cc(dy_2d.device) >= (8, 0) and 16 <= M <= 256 and self.out_features >= 64:
            q_dfc, s_dfc = fused_int8_splitk_v5(
                dy_2d,
                b_i8,
                s_in if g128_in else s_in.reshape(-1),
                b_scale,
                adjoint=adjoint,
                g128_in=g128_in,
                epilogue="cproj_bwd_gelu_g128",
                out_quant="int8",
                fc_saved=fc_out_saved,
                fc_is_int8_fixed=(fc_out_kind == "int8_fixed"),
                w_scale_next=w_scale_next,
            )
        else:
            q_dfc, s_dfc = fused_cproj_bwd_gelu_bwd_g128_int8(
                dy_2d,
                b_i8,
                s_in if g128_in else s_in.reshape(-1),
                b_scale,
                fc_out_saved,
                fc_out_kind=fc_out_kind,
                w_scale_next=w_scale_next,
                adjoint=adjoint,
            )
        return q_dfc.view(*orig_shape[:-1], self.in_features), s_dfc

    def backward_g128(
        self,
        q_in: torch.Tensor,
        s_in_g128: torch.Tensor,
        *,
        out_dtype: torch.dtype = torch.bfloat16,
        adjoint: bool = False,
        out_bhtd: Optional[tuple[int, int, int, int]] = None,
    ) -> torch.Tensor:
        """Group-128 INT8 backward GEMM (either cached ``W^T`` NT or zero-``W^T`` NN adjoint)."""
        orig_shape = q_in.shape
        dy_2d = q_in.reshape(-1, self.out_features)
        if not dy_2d.is_contiguous():
            dy_2d = dy_2d.contiguous()
        M = dy_2d.shape[0]
        if adjoint:
            b_i8 = self.weight_int8
            b_scale: Optional[torch.Tensor] = None
        else:
            b_i8, b_scale = self._get_transposed_int8()
        if dy_2d.is_cuda and _get_cc(dy_2d.device) >= (8, 0) and 16 <= M <= 256 and self.out_features >= 128:
            dx = fused_int8_splitk_v5(
                dy_2d,
                b_i8,
                s_in_g128,
                b_scale,
                adjoint=adjoint,
                g128_in=True,
                out_dtype=out_dtype,
                out_bhtd=out_bhtd,
            )
        else:
            dx = fused_g128_int8_matmul(
                dy_2d,
                b_i8,
                s_in_g128,
                b_scale,
                out_dtype=out_dtype,
                out_bhtd=out_bhtd,
                adjoint=adjoint,
            )
        if out_bhtd is not None:
            return dx
        return dx.view(*orig_shape[:-1], self.in_features)

    def backward_prequant_adjoint(
        self,
        dy_tilde_int8: torch.Tensor,
        dy_tilde_scale: torch.Tensor,
        out_dtype: torch.dtype = torch.bfloat16,
        *,
        out_bhtd: Optional[tuple[int, int, int, int]] = None,
    ) -> torch.Tensor:
        """Zero-``W^T`` backward consuming ``dy_tilde = quant(dY * weight_scale)`` directly against ``weight_int8``."""
        orig_shape = dy_tilde_int8.shape
        dy_2d = dy_tilde_int8.reshape(-1, self.out_features)
        if not dy_2d.is_contiguous():
            dy_2d = dy_2d.contiguous()
        M = dy_2d.shape[0]
        if dy_2d.is_cuda and _get_cc(dy_2d.device) < (8, 0):
            # SM 7.5 Turing guard: Triton 3.x does not lower tl.dot(i8, i8); use cuBLASLt _int_mm
            w_col = self.weight_int8.t().contiguous().t()
            acc = _safe_int_mm(dy_2d, w_col)
            ones_n = torch.ones((self.in_features,), device=dy_2d.device, dtype=torch.float32)
            dx = fused_int32_dequant_epilogue(acc, dy_tilde_scale.reshape(-1), ones_n, bias=None, out_dtype=out_dtype)
            if out_bhtd is not None:
                B, H, T, D = out_bhtd
                return dx.view(B, T, H, D).transpose(1, 2).contiguous()
            return dx.view(*orig_shape[:-1], self.in_features)
        if (
            dy_2d.is_cuda
            and _get_cc(dy_2d.device) >= (8, 0)
            and 16 <= M <= 256
            and self.out_features >= 64
            and self.in_features >= 64
        ):
            dx = fused_int8_splitk_v5(
                dy_2d,
                self.weight_int8,
                dy_tilde_scale.reshape(-1),
                adjoint=True,
                out_dtype=out_dtype,
                out_bhtd=out_bhtd,
            )
        else:
            dx = fused_int8_adjoint_matmul(
                dy_2d,
                self.weight_int8,
                dy_tilde_scale.reshape(-1),
                out_dtype=out_dtype,
                out_bhtd=out_bhtd,
            )
        if out_bhtd is not None:
            return dx
        return dx.view(*orig_shape[:-1], self.in_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not torch.is_grad_enabled() or (
            not x.requires_grad and (self.bias is None or not self.bias.requires_grad)
        ):
            orig_shape = x.shape
            x_2d = x.reshape(-1, self.in_features)
            if x_2d.stride(-1) != 1:
                x_2d = x_2d.contiguous()
            x_i8, x_scale = fused_row_quant_int8(x_2d)
            out_2d = self._mm_int8(x_i8, x_scale, self.weight_int8, self.weight_scale, bias=self.bias, out_dtype=x.dtype)
            return out_2d.view(*orig_shape[:-1], self.out_features)
        return _Int8W8A8LinearFn.apply(x, self.bias, self)
    @classmethod
    def from_module(
        cls,
        module: nn.Module,
        backward_mode: str = "bf16",
        zero_weight_transpose: bool = False,
    ) -> "FastInt8W8A8Linear":
        """Convert an existing ``nn.Linear``, TorchAO INT8, CompressedTensors INT8, or ``FastInt8W8A8Linear``."""
        if isinstance(module, cls):
            module.backward_mode = backward_mode
            module.zero_weight_transpose = zero_weight_transpose
            if zero_weight_transpose:
                module.invalidate_transpose_cache()
            return module

        in_features = int(module.in_features)
        out_features = int(module.out_features)
        bias = getattr(module, "bias", None)
        layer = cls(
            in_features=in_features,
            out_features=out_features,
            bias=bias is not None,
            backward_mode=backward_mode,
            zero_weight_transpose=zero_weight_transpose,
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


def _quantize_weight_per_channel_fp8(
    w_fp32: torch.Tensor, qmax: float = FP8_E4M3_MAX
) -> tuple[torch.Tensor, torch.Tensor]:
    amax = w_fp32.abs().amax(dim=1)
    scale = torch.clamp(amax / qmax, min=FP8_MIN_SCALE).contiguous()
    q = (w_fp32 / scale.unsqueeze(1)).clamp(-qmax, qmax).to(torch.float8_e4m3fn).contiguous()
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
                if module.zero_weight_transpose and module.block_size is None:
                    w_s = (
                        module.weight_scale
                        if module.weight_scale.numel() == module.out_features
                        else module.weight_scale.reshape(1).expand(module.out_features).contiguous()
                    )
                    dy_fp8, dy_scale = fused_mul_gate_quant_v3(
                        dy_2d, None, quant="fp8", w_scale=w_s
                    )
                    dx_2d = module.backward_prequant_adjoint(dy_fp8, dy_scale, out_dtype=grad_dtype)
                else:
                    dy_fp8, dy_scale = fused_row_quant_fp8(dy_2d)
                    dx_2d = module.backward_prequant(dy_fp8, dy_scale, out_dtype=grad_dtype)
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
        use_sm89_f16_accum: bool = False,
        zero_weight_transpose: bool = False,
    ) -> None:
        super().__init__()
        if backward_mode not in ("bf16", "fp8"):
            raise ValueError(f"Unsupported backward_mode {backward_mode!r}; expected 'bf16' or 'fp8'")
        self.in_features = in_features
        self.out_features = out_features
        self.block_size = tuple(block_size) if block_size is not None else None
        self.backward_mode = backward_mode
        self.use_fast_accum = use_fast_accum
        self.use_sm89_f16_accum = use_sm89_f16_accum
        self.zero_weight_transpose = zero_weight_transpose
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

        with torch.inference_mode(False), torch.no_grad():
            w_t = self.dequantize_weight(dtype=torch.float32).t().contiguous()
            qmax = SM89_F16ACC_WEIGHT_MAX if self.use_sm89_f16_accum else FP8_E4M3_MAX
            w_fp8_t, w_scale_t = _quantize_weight_per_channel_fp8(w_t, qmax=qmax)
            self._cached_weight_fp8_t = w_fp8_t.contiguous()
            self._cached_weight_scale_t = w_scale_t.contiguous()
        return self._cached_weight_fp8_t, self._cached_weight_scale_t

    def _use_f16_acc(self, device: torch.device) -> bool:
        return bool(self.use_sm89_f16_accum and _is_sm89(device))

    def _mm_fp8_rowwise(
        self,
        x_fp8: torch.Tensor,
        x_scale: torch.Tensor,
        w_fp8: torch.Tensor,
        w_scale: torch.Tensor,
        *,
        bias: Optional[torch.Tensor] = None,
        out_dtype: torch.dtype = torch.bfloat16,
        res: Optional[torch.Tensor] = None,
        gate: Optional[torch.Tensor] = None,
        seq_len: int = 0,
        out_bhtd: Optional[tuple[int, int, int, int]] = None,
    ) -> torch.Tensor:
        M, K = x_fp8.shape
        N = w_fp8.shape[0]
        use_f16 = self._use_f16_acc(x_fp8.device)
        if x_fp8.is_cuda and M >= 16 and K >= 64 and N >= 64:
            if M <= 256:
                return fused_fp8_splitk_v5(
                    x_fp8,
                    w_fp8,
                    x_scale.reshape(-1),
                    w_scale,
                    bias=bias,
                    out_dtype=out_dtype,
                    res=res,
                    gate=gate,
                    seq_len=seq_len if seq_len > 0 else None,
                    out_bhtd=out_bhtd,
                    use_f16_accum=False,
                )
            if use_f16 or self.use_fast_accum:
                return fused_fp8_cublaslt_matmul(
                    x_fp8,
                    w_fp8,
                    x_scale.reshape(-1),
                    w_scale,
                    bias=bias,
                    res=res,
                    gate=gate,
                    seq_len=seq_len if seq_len > 0 else None,
                    out_dtype=out_dtype,
                    out_bhtd=out_bhtd,
                    use_fast_accum=self.use_fast_accum,
                )
        out = _scaled_mm_rowwise(
            x_fp8,
            w_fp8.t(),
            scale_a=x_scale.reshape(-1),
            scale_b=w_scale,
            bias=bias,
            out_dtype=out_dtype,
            use_fast_accum=self.use_fast_accum,
        )
        if res is not None or gate is not None:
            out = fused_gate_res_epilogue(
                out, res=res, gate=gate, seq_len=seq_len, out_dtype=out_dtype
            )
        if out_bhtd is not None:
            B, H, T, D = out_bhtd
            return out.view(B, T, H, D).transpose(1, 2).contiguous()
        return out

    def can_fuse_c_attn(self, M: int, H: int) -> bool:
        """Return True when fused FP8 ``c_attn`` + QK-RMSNorm / Sage prep is beneficial and supported."""
        if self.block_size is not None or self.bias is not None or M < 16 or self.in_features < 64:
            return False
        if self.out_features % (3 * H) != 0:
            return False
        D = self.out_features // (3 * H)
        if D not in (64, 128):
            return False
        # At M > 256 on SM 8.9+, cuBLASLt _scaled_mm (475-532 TOPS) + fused_qkv_qk_rmsnorm beats
        # Triton BK=64 FP8 c_attn by ~25%; keep fused Split-K c_attn for 16 <= M <= 256!
        if M > 256 and self.weight_fp8.is_cuda and _is_sm89_plus(self.weight_fp8.device) and self.use_fast_accum:
            return False
        return True

    def forward_c_attn_qk_rmsnorm(
        self,
        q_in: torch.Tensor,
        s_in: torch.Tensor,
        q_norm_w: torch.Tensor,
        k_norm_w: torch.Tensor,
        B: int,
        T: int,
        H: int,
        eps: float = 1e-6,
        *,
        out_dtype: torch.dtype = torch.bfloat16,
        save_rstd: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Fused ``c_attn`` FP8 GEMM + exact FP32 QK-RMSNorm writing contiguous ``[B, H, T, D]`` Q, K, V."""
        assert self.block_size is None, "forward_c_attn_qk_rmsnorm requires per-channel FP8 weights"
        M = B * T
        if self.bias is None and q_in.is_cuda and self.in_features >= 64:
            if 16 <= M <= 256:
                x_2d = q_in.reshape(M, self.in_features)
                if not x_2d.is_contiguous():
                    x_2d = x_2d.contiguous()
                return fused_fp8_splitk_v5(
                    x_2d,
                    self.weight_fp8,
                    s_in.reshape(-1),
                    self.weight_scale,
                    use_f16_accum=False,
                    epilogue="c_attn_qk",
                    out_dtype=out_dtype,
                    q_norm_w=q_norm_w,
                    k_norm_w=k_norm_w,
                    B=B,
                    H=H,
                    eps=eps,
                    save_rstd=save_rstd,
                )
            if M > 256:
                return fused_c_attn_qk_rmsnorm(
                    q_in,
                    self.weight_fp8,
                    s_in,
                    self.weight_scale,
                    q_norm_w,
                    k_norm_w,
                    B,
                    T,
                    H,
                    eps=eps,
                    quant="fp8",
                    out_dtype=out_dtype,
                    save_rstd=save_rstd,
                    use_f16_accum=self._use_f16_acc(q_in.device),
                )
        from .fast_ops import fused_qkv_qk_rmsnorm

        qkv = self.forward_prequant(q_in, s_in, out_dtype=out_dtype)
        res = fused_qkv_qk_rmsnorm(qkv, q_norm_w, k_norm_w, H, eps=eps, save_rstd=save_rstd)
        if save_rstd:
            return res  # type: ignore[return-value]
        q, k, v = res
        return q, k, v, None, None

    def forward_c_attn_sage_prep(
        self,
        q_in: torch.Tensor,
        s_in: torch.Tensor,
        q_norm_w: torch.Tensor,
        k_norm_w: torch.Tensor,
        B: int,
        T: int,
        H: int,
        eps: float = 1e-6,
        *,
        v_fp8: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Fused ``c_attn`` FP8 GEMM + SageAttention QKV prep (per-64-token INT8 Q/K + FP16/FP8 V)."""
        assert self.block_size is None and self.bias is None, (
            "forward_c_attn_sage_prep requires per-channel FP8 weights and bias=None"
        )
        return fused_c_attn_sage_prep(
            q_in,
            self.weight_fp8,
            s_in,
            self.weight_scale,
            q_norm_w,
            k_norm_w,
            B,
            T,
            H,
            eps=eps,
            quant="fp8",
            v_fp8=v_fp8,
            use_f16_accum=self._use_f16_acc(q_in.device),
        )

    def forward_cfc_gelu_g128(
        self,
        q_in: torch.Tensor,
        s_in: torch.Tensor,
        *,
        save_fp8: bool = False,
        save_fc_kind: Optional[str] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Fused FP8 ``c_fc`` GEMM + exact FP32 GELU + group-128 FP8 quant (+ optional 1-byte FP8 ``fc_out``)."""
        assert self.block_size is None and self.bias is None, (
            "forward_cfc_gelu_g128 requires per-channel FP8 weights and bias=None"
        )
        orig_shape = q_in.shape
        x_2d = q_in.reshape(-1, self.in_features)
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()
        M = x_2d.shape[0]
        do_save_fp8 = save_fp8 or (save_fc_kind == "fp8")
        if x_2d.is_cuda and 16 <= M <= 256 and self.in_features >= 64:
            q_g, s_g, fc_fp8 = fused_fp8_splitk_v5(
                x_2d,
                self.weight_fp8,
                s_in.reshape(-1),
                self.weight_scale,
                use_f16_accum=False,
                epilogue="cfc_gelu_g128",
                save_fc="fp8" if do_save_fp8 else None,
                out_quant="fp8",
            )
        else:
            q_g, s_g, fc_fp8 = fused_cfc_gelu_g128_fp8_v5(
                x_2d,
                self.weight_fp8,
                s_in.reshape(-1),
                self.weight_scale,
                save_fp8=do_save_fp8,
                use_f16_accum=self._use_f16_acc(x_2d.device),
            )
        out_shape = (*orig_shape[:-1], self.out_features)
        return q_g.view(out_shape), s_g, (fc_fp8.view(out_shape) if fc_fp8 is not None else None)

    def forward_g128(
        self,
        q_in: torch.Tensor,
        s_in_g128: torch.Tensor,
        *,
        out_dtype: torch.dtype = torch.bfloat16,
        res: Optional[torch.Tensor] = None,
        gate: Optional[torch.Tensor] = None,
        seq_len: int = 0,
    ) -> torch.Tensor:
        """Group-128 FP8 GEMM consuming ``s_in_g128`` with optional fused res+gate."""
        assert self.block_size is None, "forward_g128 requires per-channel FP8 weights"
        orig_shape = q_in.shape
        x_2d = q_in.reshape(-1, self.in_features)
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()
        M = x_2d.shape[0]
        if x_2d.is_cuda and 16 <= M <= 256 and self.in_features >= 128:
            out_2d = fused_fp8_splitk_v5(
                x_2d,
                self.weight_fp8,
                s_in_g128,
                self.weight_scale,
                g128_in=True,
                use_f16_accum=False,
                bias=self.bias,
                out_dtype=out_dtype,
                res=res,
                gate=gate,
                seq_len=seq_len if seq_len > 0 else None,
            )
        else:
            out_2d = fused_g128_fp8_matmul_v5(
                x_2d,
                self.weight_fp8,
                s_in_g128,
                self.weight_scale,
                out_dtype=out_dtype,
                bias=self.bias,
                res=res,
                gate=gate,
                seq_len=seq_len if seq_len > 0 else None,
                adjoint=False,
                use_f16_accum=self._use_f16_acc(x_2d.device),
            )
        return out_2d.view(*orig_shape[:-1], self.out_features)

    def backward_cproj_gelu_bwd_g128(
        self,
        q_in: torch.Tensor,
        s_in: torch.Tensor,
        fc_out_fp8: torch.Tensor,
        *,
        w_scale_next: Optional[torch.Tensor] = None,
        adjoint: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fused ``mlp.c_proj`` backward FP8 GEMM + ``GELU'(fc_out_fp8)`` + group-128 FP8 quant."""
        assert self.block_size is None, "backward_cproj_gelu_bwd_g128 requires per-channel FP8 weights"
        orig_shape = q_in.shape
        dy_2d = q_in.reshape(-1, self.out_features)
        if not dy_2d.is_contiguous():
            dy_2d = dy_2d.contiguous()
        M = dy_2d.shape[0]
        if adjoint:
            b_fp8 = self.weight_fp8
            b_scale: Optional[torch.Tensor] = None
        else:
            b_fp8, b_scale = self._get_transposed_fp8()
        if dy_2d.is_cuda and 16 <= M <= 256 and self.out_features >= 64:
            q_dfc, s_dfc = fused_fp8_splitk_v5(
                dy_2d,
                b_fp8,
                s_in.reshape(-1),
                b_scale,
                adjoint=adjoint,
                use_f16_accum=False,
                epilogue="cproj_bwd_gelu_g128",
                out_quant="fp8",
                fc_saved=fc_out_fp8,
                w_scale_next=w_scale_next,
            )
        elif not adjoint:
            q_dfc, s_dfc = fused_cproj_bwd_gelu_bwd_g128_fp8_v5(
                dy_2d,
                b_fp8,
                s_in.reshape(-1),
                b_scale,
                fc_out_fp8,
                w_scale_next=w_scale_next,
                adjoint=False,
                use_f16_accum=self._use_f16_acc(dy_2d.device),
            )
        else:
            q_dfc, s_dfc = fused_cproj_bwd_gelu_bwd_g128_fp8(
                dy_2d,
                b_fp8,
                s_in.reshape(-1),
                b_scale,
                fc_out_fp8,
                w_scale_next=w_scale_next,
                adjoint=True,
                use_f16_accum=self._use_f16_acc(dy_2d.device),
            )
        return q_dfc.view(*orig_shape[:-1], self.in_features), s_dfc

    def backward_g128(
        self,
        q_in: torch.Tensor,
        s_in_g128: torch.Tensor,
        *,
        out_dtype: torch.dtype = torch.bfloat16,
        adjoint: bool = False,
        out_bhtd: Optional[tuple[int, int, int, int]] = None,
    ) -> torch.Tensor:
        """Group-128 FP8 backward GEMM (either standard cached ``W^T`` or zero-``W^T`` adjoint)."""
        assert self.block_size is None, "backward_g128 requires per-channel FP8 weights"
        orig_shape = q_in.shape
        dy_2d = q_in.reshape(-1, self.out_features)
        if not dy_2d.is_contiguous():
            dy_2d = dy_2d.contiguous()
        M = dy_2d.shape[0]
        use_f16 = self._use_f16_acc(dy_2d.device)
        if adjoint:
            b_fp8 = self.weight_fp8
            b_scale: Optional[torch.Tensor] = None
        else:
            b_fp8, b_scale = self._get_transposed_fp8()
        if dy_2d.is_cuda and 16 <= M <= 256 and self.out_features >= 128:
            dx_2d = fused_fp8_splitk_v5(
                dy_2d,
                b_fp8,
                s_in_g128,
                b_scale,
                adjoint=adjoint,
                g128_in=True,
                use_f16_accum=False,
                out_dtype=out_dtype,
                out_bhtd=out_bhtd,
            )
        else:
            dx_2d = fused_g128_fp8_matmul_v5(
                dy_2d,
                b_fp8,
                s_in_g128,
                b_scale,
                out_dtype=out_dtype,
                out_bhtd=out_bhtd,
                adjoint=adjoint,
                use_f16_accum=use_f16,
            )
        if out_bhtd is not None:
            return dx_2d
        return dx_2d.view(*orig_shape[:-1], self.in_features)

    def forward_prequant(
        self,
        x_fp8: torch.Tensor,
        x_scale: torch.Tensor,
        out_dtype: torch.dtype = torch.bfloat16,
        *,
        res: Optional[torch.Tensor] = None,
        gate: Optional[torch.Tensor] = None,
        seq_len: int = 0,
    ) -> torch.Tensor:
        """Fast-path consuming pre-quantized rowwise ``(x_fp8, x_scale)`` with optional fused res+gate."""
        assert self.block_size is None, "forward_prequant requires per-channel FP8 weights"
        orig_shape = x_fp8.shape
        x_2d = x_fp8.reshape(-1, self.in_features)
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()
        out_2d = self._mm_fp8_rowwise(
            x_2d,
            x_scale,
            self.weight_fp8,
            self.weight_scale,
            bias=self.bias,
            out_dtype=out_dtype,
            res=res,
            gate=gate,
            seq_len=seq_len,
        )
        return out_2d.view(*orig_shape[:-1], self.out_features)

    def backward_prequant(
        self,
        dy_fp8: torch.Tensor,
        dy_scale: torch.Tensor,
        out_dtype: torch.dtype = torch.bfloat16,
        *,
        out_bhtd: Optional[tuple[int, int, int, int]] = None,
    ) -> torch.Tensor:
        """Quantized FP8 backward ``dX = dY @ W`` consuming pre-quantized ``(dy_fp8, dy_scale)``."""
        orig_shape = dy_fp8.shape
        dy_2d = dy_fp8.reshape(-1, self.out_features)
        if not dy_2d.is_contiguous():
            dy_2d = dy_2d.contiguous()
        w_fp8_t, w_scale_t = self._get_transposed_fp8()
        dx = self._mm_fp8_rowwise(
            dy_2d,
            dy_scale,
            w_fp8_t,
            w_scale_t,
            bias=None,
            out_dtype=out_dtype,
            out_bhtd=out_bhtd,
        )
        if out_bhtd is not None:
            return dx
        return dx.view(*orig_shape[:-1], self.in_features)

    def backward_prequant_adjoint(
        self,
        dy_tilde_fp8: torch.Tensor,
        dy_tilde_scale: torch.Tensor,
        out_dtype: torch.dtype = torch.bfloat16,
        *,
        out_bhtd: Optional[tuple[int, int, int, int]] = None,
    ) -> torch.Tensor:
        """Zero-``W^T`` FP8 backward consuming ``dy_tilde = quant(dY * weight_scale)`` directly against ``weight_fp8``."""
        assert self.block_size is None, "backward_prequant_adjoint requires per-channel FP8 weights"
        orig_shape = dy_tilde_fp8.shape
        dy_2d = dy_tilde_fp8.reshape(-1, self.out_features)
        if not dy_2d.is_contiguous():
            dy_2d = dy_2d.contiguous()
        M = dy_2d.shape[0]
        use_f16 = self._use_f16_acc(dy_2d.device)
        if dy_2d.is_cuda and 16 <= M <= 256 and self.out_features >= 64 and self.in_features >= 64:
            dx = fused_fp8_splitk_v5(
                dy_2d,
                self.weight_fp8,
                dy_tilde_scale.reshape(-1),
                adjoint=True,
                use_f16_accum=False,
                out_dtype=out_dtype,
                out_bhtd=out_bhtd,
            )
        elif dy_2d.is_cuda and use_f16 and self.out_features >= 128 and self.in_features >= 64:
            dx = fused_fp8_kpromote128_matmul(
                dy_2d,
                self.weight_fp8,
                dy_tilde_scale.reshape(-1),
                adjoint=True,
                use_f16_accum=True,
                out_dtype=out_dtype,
                out_bhtd=out_bhtd,
            )
        else:
            dx = fused_fp8_adjoint_matmul(
                dy_2d,
                self.weight_fp8,
                dy_tilde_scale.reshape(-1),
                out_dtype=out_dtype,
                use_f16_accum=use_f16,
                out_bhtd=out_bhtd,
            )
        if out_bhtd is not None:
            return dx
        return dx.view(*orig_shape[:-1], self.in_features)

    def _forward_2d(self, x_2d: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
        if x_2d.stride(-1) != 1:
            x_2d = x_2d.contiguous()

        if self.block_size is not None and self.block_size == (128, 128):
            x_fp8, x_scale = fused_block128_quant_fp8(x_2d, block_k=128)
            if self.use_sm89_f16_accum and _is_sm89(x_2d.device):
                return fused_block128_fp8_f16acc_matmul(
                    x_fp8,
                    x_scale,
                    self.weight_fp8,
                    self.weight_scale,
                    bias=self.bias,
                    out_dtype=out_dtype,
                )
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
        return self._mm_fp8_rowwise(
            x_fp8,
            x_scale,
            self.weight_fp8,
            self.weight_scale,
            bias=self.bias,
            out_dtype=out_dtype,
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
        use_sm89_f16_accum: bool = False,
        zero_weight_transpose: bool = False,
    ) -> "FastFp8W8A8Linear":
        """Convert ``FP8Linear`` (FineGrainedFP8), TorchAO ``Float8Tensor``, CompressedTensors FP8, or ``nn.Linear``."""
        if isinstance(module, cls):
            needs_repack = (repack_per_channel and module.block_size is not None) or (
                bool(use_sm89_f16_accum) != bool(module.use_sm89_f16_accum)
            )
            if not needs_repack:
                module.backward_mode = backward_mode
                module.use_fast_accum = use_fast_accum
                module.zero_weight_transpose = zero_weight_transpose
                if zero_weight_transpose:
                    module.invalidate_transpose_cache()
                return module
            with torch.no_grad():
                w_fp32 = module.dequantize_weight(dtype=torch.float32)
                qmax = SM89_F16ACC_WEIGHT_MAX if use_sm89_f16_accum else FP8_E4M3_MAX
                q_w, s_w = _quantize_weight_per_channel_fp8(w_fp32, qmax=qmax)
                module.weight_fp8 = q_w
                module.weight_scale = s_w
                module.block_size = None
                module.use_sm89_f16_accum = use_sm89_f16_accum
                module.backward_mode = backward_mode
                module.use_fast_accum = use_fast_accum
                module.zero_weight_transpose = zero_weight_transpose
                module.invalidate_transpose_cache()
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

                qmax = SM89_F16ACC_WEIGHT_MAX if use_sm89_f16_accum else FP8_E4M3_MAX
                if mod_block is not None and raw_scale is not None and raw_scale.ndim == 2:
                    if repack_per_channel:
                        w_fp32 = fp8_dequantize_block_128(
                            w.detach(), raw_scale.detach().float(), block_size=mod_block, out_dtype=torch.float32
                        )
                        q_w, s_w = _quantize_weight_per_channel_fp8(w_fp32, qmax=qmax)
                        block_size = None
                    else:
                        if use_sm89_f16_accum:
                            shift = FP8_E4M3_MAX / SM89_F16ACC_WEIGHT_MAX
                            q_w = (w.detach().float() / shift).to(torch.float8_e4m3fn).contiguous()
                            s_w = (raw_scale.detach().to(torch.float32) * shift).contiguous()
                        else:
                            q_w = w.detach().contiguous()
                            s_w = raw_scale.detach().to(torch.float32).contiguous()
                        block_size = mod_block
                else:
                    if use_sm89_f16_accum:
                        shift = FP8_E4M3_MAX / SM89_F16ACC_WEIGHT_MAX
                        q_w = (w.detach().float() / shift).to(torch.float8_e4m3fn).contiguous()
                        if raw_scale is None:
                            s_w = torch.full((out_features,), shift, device=q_w.device, dtype=torch.float32)
                        else:
                            s_w = raw_scale.detach().to(device=q_w.device, dtype=torch.float32).reshape(-1) * shift
                            if s_w.numel() == 1:
                                s_w = s_w.expand(out_features).contiguous()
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
                qmax = SM89_F16ACC_WEIGHT_MAX if use_sm89_f16_accum else FP8_E4M3_MAX
                w_fp32 = w.dequantize().float()
                q_w, s_w = _quantize_weight_per_channel_fp8(w_fp32, qmax=qmax)
                block_size = None

            # Case 3: Plain float/bf16/fp16 nn.Linear
            else:
                qmax = SM89_F16ACC_WEIGHT_MAX if use_sm89_f16_accum else FP8_E4M3_MAX
                w_fp32 = w.dequantize().float() if hasattr(w, "dequantize") else w.detach().float()
                q_w, s_w = _quantize_weight_per_channel_fp8(w_fp32, qmax=qmax)
                block_size = None

            layer = cls(
                in_features=in_features,
                out_features=out_features,
                bias=bias is not None,
                block_size=block_size,
                backward_mode=backward_mode,
                use_fast_accum=use_fast_accum,
                use_sm89_f16_accum=use_sm89_f16_accum,
                zero_weight_transpose=zero_weight_transpose,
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


class _W4A8LinearFn(torch.autograd.Function):
    """Autograd function for ``FastW4A8Linear`` supporting exact BF16, INT8, or W4A8 backward."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, bias: Optional[torch.Tensor], module: "FastW4A8Linear") -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, module.in_features)
        if x_2d.stride(-1) != 1:
            x_2d = x_2d.contiguous()
        x_i8, x_scale = fused_row_quant_int8(x_2d)
        out_2d = module._mm_w4(x_i8, x_scale, module.weight_packed, module.weight_scale, bias=bias, out_dtype=x.dtype)
        ctx.module = module
        ctx.orig_shape = orig_shape
        ctx.has_bias = bias is not None
        ctx.bias_dtype = bias.dtype if bias is not None else None
        return out_2d.view(*orig_shape[:-1], module.out_features)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        module: FastW4A8Linear = ctx.module
        orig_shape = ctx.orig_shape
        grad_dtype = grad_output.dtype
        dy_2d = grad_output.reshape(-1, module.out_features)
        if dy_2d.stride(-1) != 1:
            dy_2d = dy_2d.contiguous()

        dx = None
        if ctx.needs_input_grad[0]:
            if module.backward_mode in ("w4a8", "int8"):
                dy_i8, dy_scale = fused_row_quant_int8(dy_2d)
                dx_2d = module.backward_prequant(dy_i8, dy_scale, out_dtype=grad_dtype)
            else:
                w_dq = module.dequantize_weight(dtype=grad_dtype)
                dx_2d = torch.matmul(dy_2d, w_dq)
            dx = dx_2d.view(orig_shape)

        dbias = None
        if ctx.has_bias and ctx.needs_input_grad[1]:
            dbias = dy_2d.sum(dim=0).to(ctx.bias_dtype)
        return dx, dbias, None


class FastW4A8Linear(nn.Module):
    """Packed INT4 (group-128 or v3/v4 signed group-64/128) or native NVFP4 x dynamic INT8 Linear."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        backward_mode: str = "bf16",
        group_size: int = 128,
        signed_packing: bool = False,
        low_memory: bool = False,
        is_nvfp4: bool = False,
    ) -> None:
        super().__init__()
        if backward_mode not in ("bf16", "int8", "w4a8"):
            raise ValueError(f"Unsupported backward_mode {backward_mode!r}; expected 'bf16', 'int8', or 'w4a8'")
        if not is_nvfp4 and group_size not in (64, 128):
            raise ValueError(f"FastW4A8Linear requires group_size in (64, 128), got {group_size}")
        if is_nvfp4:
            if in_features % 16 != 0:
                raise ValueError(f"NVFP4 FastW4A8Linear requires in_features % 16 == 0, got {in_features}")
        elif in_features % 128 != 0:
            raise ValueError(f"FastW4A8Linear requires in_features % 128 == 0, got {in_features}")
        self.in_features = in_features
        self.out_features = out_features
        self.backward_mode = backward_mode
        self.group_size = 16 if is_nvfp4 else group_size
        self.signed_packing = False if is_nvfp4 else (signed_packing or (group_size == 64))
        self.low_memory = bool(low_memory)
        self._is_nvfp4 = bool(is_nvfp4)

        if self._is_nvfp4:
            self.register_buffer("weight_packed", torch.zeros((out_features, in_features // 2), dtype=torch.uint8))
            self.register_buffer(
                "weight_scale", torch.ones((out_features, in_features // 16), dtype=torch.float8_e4m3fn)
            )
            self.register_buffer("weight_global_scale", torch.ones((1,), dtype=torch.float32))
        else:
            if self.signed_packing:
                self.register_buffer("weight_packed", torch.zeros((out_features, in_features // 2), dtype=torch.int8))
            else:
                self.register_buffer(
                    "weight_packed", torch.full((out_features, in_features // 2), 0x88, dtype=torch.uint8)
                )
            self.register_buffer(
                "weight_scale", torch.ones((out_features, in_features // self.group_size), dtype=torch.float32)
            )
            self.register_buffer("weight_global_scale", None)

        if bias:
            self.bias = nn.Parameter(torch.zeros((out_features,), dtype=torch.bfloat16))
        else:
            self.register_parameter("bias", None)

        self._weight_scale_gn: Optional[torch.Tensor] = None
        self._cached_row_scale: Optional[torch.Tensor] = None
        self._cached_col_scale: Optional[torch.Tensor] = None
        self._cached_w_t_packed: Optional[torch.Tensor] = None
        self._cached_w_t_scale: Optional[torch.Tensor] = None
        self._cached_w_t_scale_gn: Optional[torch.Tensor] = None
        self._cached_w_t_i8: Optional[torch.Tensor] = None
        self._cached_w_t_i8_scale: Optional[torch.Tensor] = None
        self._cached_fp8_row_scale_448: Optional[torch.Tensor] = None
        self._cached_fp8_row_scale_175: Optional[torch.Tensor] = None
        self._cached_fp8_col_scale_448: Optional[torch.Tensor] = None
        self._cached_fp8_col_scale_175: Optional[torch.Tensor] = None

    def _get_weight_scale_gn(self) -> torch.Tensor:
        """Lazily cache coalesced ``[num_g, N]`` weight scales (~1.5 MB total across 3B)."""
        if self._weight_scale_gn is None or self._weight_scale_gn.device != self.weight_scale.device:
            with torch.inference_mode(False), torch.no_grad():
                self._weight_scale_gn = self.weight_scale.t().contiguous()
        return self._weight_scale_gn

    def _get_cached_row_scale(self) -> torch.Tensor:
        """Lazily cache exact frozen per-row INT8 unpack scale ``[N]`` FP32 once on device."""
        if self._cached_row_scale is not None and self._cached_row_scale.device == self.weight_packed.device:
            return self._cached_row_scale
        with torch.inference_mode(False), torch.no_grad():
            if self._is_nvfp4:
                sc = compute_nvfp4_row_scale(self.weight_packed, self.weight_scale, self.weight_global_scale)
            elif self.signed_packing:
                sc = compute_w4_signed_row_scale(self.weight_packed, self.weight_scale, group_size=self.group_size)
            else:
                ws_max = self.weight_scale.float().abs().amax(dim=1)
                sc = (ws_max * (8.0 / INT8_QMAX)).clamp(min=INT8_MIN_SCALE).contiguous()
            self._cached_row_scale = sc
        return self._cached_row_scale

    def _get_cached_fp8_row_scale(self, qmax: float = FP8_E4M3_MAX) -> torch.Tensor:
        """Lazily cache exact frozen per-row FP8 unpack scale ``[N]`` FP32 for NVFP4 on SM 8.9+."""
        use_175 = qmax < 10.0
        cached = self._cached_fp8_row_scale_175 if use_175 else self._cached_fp8_row_scale_448
        if cached is not None and cached.device == self.weight_packed.device:
            return cached
        with torch.inference_mode(False), torch.no_grad():
            # Reuse exact row amax from INT8 row scale: amax = sc_i8 * INT8_QMAX
            sc_i8 = self._get_cached_row_scale()
            sc = (sc_i8 * (INT8_QMAX / float(qmax))).clamp(min=FP8_MIN_SCALE).contiguous()
            if use_175:
                self._cached_fp8_row_scale_175 = sc
            else:
                self._cached_fp8_row_scale_448 = sc
        return sc

    def _get_cached_fp8_col_scale(self, qmax: float = FP8_E4M3_MAX) -> torch.Tensor:
        """Lazily cache exact frozen per-column FP8 unpack scale ``[K]`` FP32 for NVFP4 on SM 8.9+."""
        use_175 = qmax < 10.0
        cached = self._cached_fp8_col_scale_175 if use_175 else self._cached_fp8_col_scale_448
        if cached is not None and cached.device == self.weight_packed.device:
            return cached
        with torch.inference_mode(False), torch.no_grad():
            sc_i8 = self._get_cached_col_scale()
            sc = (sc_i8 * (INT8_QMAX / float(qmax))).clamp(min=FP8_MIN_SCALE).contiguous()
            if use_175:
                self._cached_fp8_col_scale_175 = sc
            else:
                self._cached_fp8_col_scale_448 = sc
        return sc

    def _unpack_to_fp8_scratch(self, qmax: float = FP8_E4M3_MAX) -> tuple[torch.Tensor, torch.Tensor]:
        row_scale = self._get_cached_fp8_row_scale(qmax=qmax)
        return unpack_nvfp4_to_fp8(
            self.weight_packed, self.weight_scale, self.weight_global_scale, row_scale=row_scale, qmax=qmax
        )

    def _unpack_to_fp8_transposed_scratch(self, qmax: float = FP8_E4M3_MAX) -> tuple[torch.Tensor, torch.Tensor]:
        col_scale = self._get_cached_fp8_col_scale(qmax=qmax)
        return unpack_nvfp4_to_fp8_transposed(
            self.weight_packed, self.weight_scale, self.weight_global_scale, col_scale=col_scale, qmax=qmax
        )

    def _get_cached_col_scale(self) -> torch.Tensor:
        """Lazily cache exact frozen per-column INT8 unpack scale ``[K]`` FP32 once on device."""
        if self._cached_col_scale is not None and self._cached_col_scale.device == self.weight_packed.device:
            return self._cached_col_scale
        with torch.inference_mode(False), torch.no_grad():
            if self._is_nvfp4:
                sc = compute_nvfp4_col_scale(self.weight_packed, self.weight_scale, self.weight_global_scale)
            else:
                sc = compute_w4_signed_col_scale(self.weight_packed, self.weight_scale, group_size=self.group_size)
            self._cached_col_scale = sc
        return self._cached_col_scale

    def _uses_onthefly_bwd(self, M: int) -> bool:
        """Return True when backward unpacks transposed W4->INT8 into the shared 38 MB scratch buffer."""
        if self._is_nvfp4:
            return True
        if not self.signed_packing:
            return False
        return (M > 256) or self.low_memory

    def _unpack_to_int8_scratch(self) -> tuple[torch.Tensor, torch.Tensor]:
        row_scale = self._get_cached_row_scale()
        if self._is_nvfp4:
            return unpack_nvfp4_to_int8(
                self.weight_packed, self.weight_scale, self.weight_global_scale, row_scale=row_scale
            )
        return unpack_w4_signed_to_int8(
            self.weight_packed, self.weight_scale, group_size=self.group_size, row_scale=row_scale
        )

    def _unpack_to_int8_transposed_scratch(self) -> tuple[torch.Tensor, torch.Tensor]:
        col_scale = self._get_cached_col_scale()
        if self._is_nvfp4:
            return unpack_nvfp4_to_int8_transposed(
                self.weight_packed, self.weight_scale, self.weight_global_scale, col_scale=col_scale
            )
        return unpack_w4_signed_to_int8_transposed(
            self.weight_packed, self.weight_scale, group_size=self.group_size, col_scale=col_scale
        )

    def can_fuse_c_attn(self, M: int, H: int) -> bool:
        """Return True when on-the-fly W4->INT8/FP8 unpack or Split-K fused ``c_attn`` is supported."""
        if self.bias is not None or M < 16 or self.in_features < 64:
            return False
        if not (self._is_nvfp4 or self.signed_packing):
            return False
        if self.weight_packed.is_cuda and _get_cc(self.weight_packed.device) < (8, 0):
            return False
        if self.out_features % (3 * H) != 0:
            return False
        D = self.out_features // (3 * H)
        if D not in (64, 128):
            return False
        # At M > 256 on SM 8.9+, NVFP4->FP8 unpack + cuBLASLt _scaled_mm beats Triton FP8 c_attn!
        if self._is_nvfp4 and M > 256 and self.weight_packed.is_cuda and _get_cc(self.weight_packed.device) >= (8, 9):
            return False
        return True

    def forward_c_attn_qk_rmsnorm(
        self,
        q_in: torch.Tensor,
        s_in: torch.Tensor,
        q_norm_w: torch.Tensor,
        k_norm_w: torch.Tensor,
        B: int,
        T: int,
        H: int,
        eps: float = 1e-6,
        *,
        out_dtype: torch.dtype = torch.bfloat16,
        save_rstd: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """On-the-fly W4/NVFP4 fused ``c_attn`` QK-RMSNorm (zero ``qkv`` HBM across all M >= 16)."""
        M = B * T
        if self.can_fuse_c_attn(M, H) and q_in.is_cuda:
            if 16 <= M <= 256:
                x_2d = q_in.reshape(M, self.in_features)
                if not x_2d.is_contiguous():
                    x_2d = x_2d.contiguous()
                if self._is_nvfp4:
                    return fused_nvfp4_f16_splitk_v5(
                        x_2d,
                        self.weight_packed,
                        self._get_weight_scale_gn(),
                        self.weight_global_scale,
                        a_scale=s_in.reshape(-1),
                        adjoint=False,
                        epilogue="c_attn_qk",
                        out_dtype=out_dtype,
                        q_norm_w=q_norm_w,
                        k_norm_w=k_norm_w,
                        B=B,
                        H=H,
                        eps=eps,
                        save_rstd=save_rstd,
                    )
                return fused_w4a8_splitk_v5(
                    x_2d,
                    self.weight_packed,
                    s_in.reshape(-1),
                    self._get_weight_scale_gn(),
                    group_size=self.group_size,
                    epilogue="c_attn_qk",
                    out_dtype=out_dtype,
                    q_norm_w=q_norm_w,
                    k_norm_w=k_norm_w,
                    B=B,
                    H=H,
                    eps=eps,
                    save_rstd=save_rstd,
                )
            if self._is_nvfp4 and q_in.dtype == torch.float8_e4m3fn:
                use_f16 = _is_sm89(q_in.device)
                qmax = SM89_F16ACC_WEIGHT_MAX if use_f16 else FP8_E4M3_MAX
                w_fp8, w_sc = self._unpack_to_fp8_scratch(qmax=qmax)
                return fused_c_attn_qk_rmsnorm(
                    q_in,
                    w_fp8,
                    s_in,
                    w_sc,
                    q_norm_w,
                    k_norm_w,
                    B,
                    T,
                    H,
                    eps=eps,
                    quant="fp8",
                    out_dtype=out_dtype,
                    save_rstd=save_rstd,
                    use_f16_accum=use_f16,
                )
            w_i8, w_sc = self._unpack_to_int8_scratch()
            return fused_c_attn_qk_rmsnorm(
                q_in,
                w_i8,
                s_in,
                w_sc,
                q_norm_w,
                k_norm_w,
                B,
                T,
                H,
                eps=eps,
                quant="int8",
                out_dtype=out_dtype,
                save_rstd=save_rstd,
            )
        from .fast_ops import fused_qkv_qk_rmsnorm

        qkv = self.forward_prequant(q_in, s_in, out_dtype=out_dtype)
        res = fused_qkv_qk_rmsnorm(qkv, q_norm_w, k_norm_w, H, eps=eps, save_rstd=save_rstd)
        if save_rstd:
            return res  # type: ignore[return-value]
        q, k, v = res
        return q, k, v, None, None

    def forward_c_attn_sage_prep(
        self,
        q_in: torch.Tensor,
        s_in: torch.Tensor,
        q_norm_w: torch.Tensor,
        k_norm_w: torch.Tensor,
        B: int,
        T: int,
        H: int,
        eps: float = 1e-6,
        *,
        v_fp8: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """On-the-fly W4/NVFP4 scratch unpack + fused ``c_attn`` SageAttention prep."""
        assert self.bias is None and (self._is_nvfp4 or self.signed_packing)
        if self._is_nvfp4 and q_in.dtype == torch.float8_e4m3fn:
            use_f16 = _is_sm89(q_in.device)
            qmax = SM89_F16ACC_WEIGHT_MAX if use_f16 else FP8_E4M3_MAX
            w_fp8, w_sc = self._unpack_to_fp8_scratch(qmax=qmax)
            return fused_c_attn_sage_prep(
                q_in,
                w_fp8,
                s_in,
                w_sc,
                q_norm_w,
                k_norm_w,
                B,
                T,
                H,
                eps=eps,
                quant="fp8",
                v_fp8=v_fp8,
                use_f16_accum=use_f16,
            )
        w_i8, w_sc = self._unpack_to_int8_scratch()
        return fused_c_attn_sage_prep(
            q_in,
            w_i8,
            s_in,
            w_sc,
            q_norm_w,
            k_norm_w,
            B,
            T,
            H,
            eps=eps,
            quant="int8",
            v_fp8=v_fp8,
        )

    def forward_cfc_gelu_g128(
        self,
        q_in: torch.Tensor,
        s_in: torch.Tensor,
        *,
        save_fp8: bool = False,
        save_fc_kind: Optional[str] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Fused W4/NVFP4 ``c_fc`` + exact GELU + group-128 quant (+ optional 1-byte ``fc_out``)."""
        orig_shape = q_in.shape
        x_2d = q_in.reshape(-1, self.in_features)
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()
        M = x_2d.shape[0]
        is_fp8_act = x_2d.dtype == torch.float8_e4m3fn
        fc_kind = "fp8" if save_fp8 else save_fc_kind
        if x_2d.is_cuda and _get_cc(x_2d.device) >= (8, 0) and 16 <= M <= 256 and self.in_features >= 64:
            if self._is_nvfp4:
                q_g, s_g, fc_saved = fused_nvfp4_f16_splitk_v5(
                    x_2d,
                    self.weight_packed,
                    self._get_weight_scale_gn(),
                    self.weight_global_scale,
                    a_scale=s_in.reshape(-1),
                    adjoint=False,
                    epilogue="cfc_gelu_g128",
                    save_fc=fc_kind,
                    out_quant="fp8" if is_fp8_act else "int8",
                )
            else:
                q_g, s_g, fc_saved = fused_w4a8_splitk_v5(
                    x_2d,
                    self.weight_packed,
                    s_in.reshape(-1),
                    self._get_weight_scale_gn(),
                    group_size=self.group_size,
                    epilogue="cfc_gelu_g128",
                    save_fc=fc_kind,
                    out_quant="int8",
                )
        elif self._is_nvfp4 and is_fp8_act:
            use_f16 = _is_sm89(x_2d.device)
            qmax = SM89_F16ACC_WEIGHT_MAX if use_f16 else FP8_E4M3_MAX
            w_fp8, w_sc = self._unpack_to_fp8_scratch(qmax=qmax)
            q_g, s_g, fc_saved = fused_cfc_gelu_g128_fp8_v5(
                x_2d,
                w_fp8,
                s_in.reshape(-1),
                w_sc,
                bias=self.bias,
                save_fp8=(fc_kind == "fp8"),
                use_f16_accum=use_f16,
            )
        else:
            w_i8, w_sc = self._unpack_to_int8_scratch()
            q_g, s_g, fc_saved = fused_cfc_gelu_g128_int8(
                x_2d,
                w_i8,
                s_in.reshape(-1),
                w_sc,
                bias=self.bias,
                save_fc_kind=fc_kind,
            )
        out_shape = (*orig_shape[:-1], self.out_features)
        return q_g.view(out_shape), s_g, (fc_saved.view(out_shape) if fc_saved is not None else None)

    def forward_g128(
        self,
        q_in: torch.Tensor,
        s_in_g128: torch.Tensor,
        *,
        out_dtype: torch.dtype = torch.bfloat16,
        res: Optional[torch.Tensor] = None,
        gate: Optional[torch.Tensor] = None,
        seq_len: int = 0,
    ) -> torch.Tensor:
        """Group-128 W4/NVFP4 forward GEMM with optional fused res+gate."""
        orig_shape = q_in.shape
        x_2d = q_in.reshape(-1, self.in_features)
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()
        M = x_2d.shape[0]
        is_fp8_act = x_2d.dtype == torch.float8_e4m3fn
        if x_2d.is_cuda and _get_cc(x_2d.device) >= (8, 0) and 16 <= M <= 256 and self.in_features >= 128:
            if self._is_nvfp4:
                # Dequantize g128 activation to BF16 once (tiny M<=256 -> ~3 us) for direct-FP16 NVFP4 Split-K
                num_g = self.in_features // 128
                s_mg = s_in_g128.t().contiguous() if s_in_g128.shape == (num_g, M) else s_in_g128.reshape(M, num_g)
                x_bf16 = (x_2d.float().view(M, num_g, 128) * s_mg.float().unsqueeze(-1)).view(M, self.in_features).to(out_dtype)
                out_2d = fused_nvfp4_f16_splitk_v5(
                    x_bf16,
                    self.weight_packed,
                    self._get_weight_scale_gn(),
                    self.weight_global_scale,
                    a_scale=None,
                    adjoint=False,
                    bias=self.bias,
                    out_dtype=out_dtype,
                    res=res,
                    gate=gate,
                    seq_len=seq_len if seq_len > 0 else None,
                )
            else:
                out_2d = fused_w4a8_splitk_v5(
                    x_2d,
                    self.weight_packed,
                    s_in_g128,
                    self._get_weight_scale_gn(),
                    group_size=self.group_size,
                    g128_in=True,
                    bias=self.bias,
                    out_dtype=out_dtype,
                    res=res,
                    gate=gate,
                    seq_len=seq_len if seq_len > 0 else None,
                )
        elif self._is_nvfp4 and is_fp8_act:
            use_f16 = _is_sm89(x_2d.device)
            qmax = SM89_F16ACC_WEIGHT_MAX if use_f16 else FP8_E4M3_MAX
            w_fp8, w_sc = self._unpack_to_fp8_scratch(qmax=qmax)
            out_2d = fused_g128_fp8_matmul_v5(
                x_2d,
                w_fp8,
                s_in_g128,
                w_sc,
                bias=self.bias,
                res=res,
                gate=gate,
                seq_len=seq_len if seq_len > 0 else None,
                out_dtype=out_dtype,
                adjoint=False,
                use_f16_accum=use_f16,
            )
        else:
            w_i8, w_sc = self._unpack_to_int8_scratch()
            out_2d = fused_g128_int8_matmul(
                x_2d,
                w_i8,
                s_in_g128,
                w_sc,
                bias=self.bias,
                res=res,
                gate=gate,
                seq_len=seq_len if seq_len > 0 else None,
                out_dtype=out_dtype,
                adjoint=False,
            )
        return out_2d.view(*orig_shape[:-1], self.out_features)

    def backward_cproj_gelu_bwd_g128(
        self,
        q_in: torch.Tensor,
        s_in: torch.Tensor,
        fc_out_saved: torch.Tensor,
        *,
        fc_out_kind: str = "fp8",
        w_scale_next: Optional[torch.Tensor] = None,
        adjoint: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fused W4/NVFP4 ``mlp.c_proj`` backward + ``GELU'(fc_out)`` + group-128 quant."""
        orig_shape = q_in.shape
        dy_2d = q_in.reshape(-1, self.out_features)
        if not dy_2d.is_contiguous():
            dy_2d = dy_2d.contiguous()
        M = dy_2d.shape[0]
        is_fp8_act = dy_2d.dtype == torch.float8_e4m3fn
        if dy_2d.is_cuda and _get_cc(dy_2d.device) >= (8, 0) and 16 <= M <= 256 and self.out_features >= 64:
            if self._is_nvfp4:
                if (not self.low_memory) and (not is_fp8_act) and (self.out_features % 128 == 0):
                    p_t, _ = self._get_transposed_w4()
                    s_t_gn = self._get_transposed_w4_scale_gn()
                    q_dfc, s_dfc = fused_w4a8_splitk_v5(
                        dy_2d,
                        p_t,
                        s_in.reshape(-1),
                        s_t_gn,
                        group_size=128,
                        epilogue="cproj_bwd_gelu_g128",
                        out_quant="int8",
                        fc_saved=fc_out_saved,
                        fc_is_int8_fixed=(fc_out_kind == "int8_fixed"),
                        w_scale_next=w_scale_next,
                    )
                else:
                    q_dfc, s_dfc = fused_nvfp4_f16_splitk_v5(
                        dy_2d,
                        self.weight_packed,
                        self.weight_scale,
                        self.weight_global_scale,
                        a_scale=s_in.reshape(-1),
                        adjoint=True,
                        epilogue="cproj_bwd_gelu_g128",
                        out_quant="fp8" if is_fp8_act else "int8",
                        fc_saved=fc_out_saved,
                        fc_is_int8_fixed=(fc_out_kind == "int8_fixed"),
                        w_scale_next=w_scale_next,
                    )
            else:
                if not self.low_memory:
                    p_t, _ = self._get_transposed_w4()
                    s_t_gn = self._get_transposed_w4_scale_gn()
                    q_dfc, s_dfc = fused_w4a8_splitk_v5(
                        dy_2d,
                        p_t,
                        s_in.reshape(-1),
                        s_t_gn,
                        group_size=self.group_size,
                        epilogue="cproj_bwd_gelu_g128",
                        out_quant="int8",
                        fc_saved=fc_out_saved,
                        fc_is_int8_fixed=(fc_out_kind == "int8_fixed"),
                        w_scale_next=w_scale_next,
                    )
                else:
                    w_t_i8, w_t_sc = self._unpack_to_int8_transposed_scratch()
                    q_dfc, s_dfc = fused_int8_splitk_v5(
                        dy_2d,
                        w_t_i8,
                        s_in.reshape(-1),
                        w_t_sc,
                        epilogue="cproj_bwd_gelu_g128",
                        out_quant="int8",
                        fc_saved=fc_out_saved,
                        fc_is_int8_fixed=(fc_out_kind == "int8_fixed"),
                        w_scale_next=w_scale_next,
                    )
        elif self._is_nvfp4 and is_fp8_act:
            use_f16 = _is_sm89(dy_2d.device)
            qmax = SM89_F16ACC_WEIGHT_MAX if use_f16 else FP8_E4M3_MAX
            w_t_fp8, w_t_sc = self._unpack_to_fp8_transposed_scratch(qmax=qmax)
            q_dfc, s_dfc = fused_cproj_bwd_gelu_bwd_g128_fp8_v5(
                dy_2d,
                w_t_fp8,
                s_in.reshape(-1),
                w_t_sc,
                fc_out_saved,
                w_scale_next=w_scale_next,
                adjoint=False,
                use_f16_accum=use_f16,
            )
        else:
            w_t_i8, w_t_sc = self._unpack_to_int8_transposed_scratch()
            q_dfc, s_dfc = fused_cproj_bwd_gelu_bwd_g128_int8(
                dy_2d,
                w_t_i8,
                s_in.reshape(-1),
                w_t_sc,
                fc_out_saved,
                fc_out_kind=fc_out_kind,
                w_scale_next=w_scale_next,
                adjoint=False,
            )
        return q_dfc.view(*orig_shape[:-1], self.in_features), s_dfc

    def backward_g128(
        self,
        q_in: torch.Tensor,
        s_in_g128: torch.Tensor,
        *,
        out_dtype: torch.dtype = torch.bfloat16,
        adjoint: bool = False,
        out_bhtd: Optional[tuple[int, int, int, int]] = None,
    ) -> torch.Tensor:
        """Group-128 W4/NVFP4 backward GEMM."""
        orig_shape = q_in.shape
        dy_2d = q_in.reshape(-1, self.out_features)
        if not dy_2d.is_contiguous():
            dy_2d = dy_2d.contiguous()
        M = dy_2d.shape[0]
        is_fp8_act = dy_2d.dtype == torch.float8_e4m3fn
        if dy_2d.is_cuda and _get_cc(dy_2d.device) >= (8, 0) and 16 <= M <= 256 and self.out_features >= 128:
            if self._is_nvfp4:
                if (not self.low_memory) and (not is_fp8_act) and (self.out_features % 128 == 0):
                    p_t, _ = self._get_transposed_w4()
                    s_t_gn = self._get_transposed_w4_scale_gn()
                    dx = fused_w4a8_splitk_v5(
                        dy_2d, p_t, s_in_g128, s_t_gn, group_size=128, g128_in=True, out_dtype=out_dtype, out_bhtd=out_bhtd
                    )
                else:
                    num_g = self.out_features // 128
                    s_mg = s_in_g128.t().contiguous() if s_in_g128.shape == (num_g, M) else s_in_g128.reshape(M, num_g)
                    dy_bf16 = (dy_2d.float().view(M, num_g, 128) * s_mg.float().unsqueeze(-1)).view(M, self.out_features).to(out_dtype)
                    dx = fused_nvfp4_f16_splitk_v5(
                        dy_bf16,
                        self.weight_packed,
                        self.weight_scale,
                        self.weight_global_scale,
                        a_scale=None,
                        adjoint=True,
                        out_dtype=out_dtype,
                        out_bhtd=out_bhtd,
                    )
            elif not self.low_memory:
                p_t, _ = self._get_transposed_w4()
                s_t_gn = self._get_transposed_w4_scale_gn()
                dx = fused_w4a8_splitk_v5(
                    dy_2d, p_t, s_in_g128, s_t_gn, group_size=self.group_size, g128_in=True, out_dtype=out_dtype, out_bhtd=out_bhtd
                )
            else:
                w_t_i8, w_t_sc = self._unpack_to_int8_transposed_scratch()
                dx = fused_int8_splitk_v5(
                    dy_2d, w_t_i8, s_in_g128, w_t_sc, g128_in=True, out_dtype=out_dtype, out_bhtd=out_bhtd
                )
        elif self._is_nvfp4 and is_fp8_act:
            use_f16 = _is_sm89(dy_2d.device)
            qmax = SM89_F16ACC_WEIGHT_MAX if use_f16 else FP8_E4M3_MAX
            w_t_fp8, w_t_sc = self._unpack_to_fp8_transposed_scratch(qmax=qmax)
            dx = fused_g128_fp8_matmul_v5(
                dy_2d, w_t_fp8, s_in_g128, w_t_sc, out_dtype=out_dtype, out_bhtd=out_bhtd, adjoint=False, use_f16_accum=use_f16
            )
        else:
            w_t_i8, w_t_sc = self._unpack_to_int8_transposed_scratch()
            dx = fused_g128_int8_matmul(
                dy_2d, w_t_i8, s_in_g128, w_t_sc, out_dtype=out_dtype, out_bhtd=out_bhtd, adjoint=False
            )
        if out_bhtd is not None:
            return dx
        return dx.view(*orig_shape[:-1], self.in_features)

    def forward_fp8_out(
        self,
        q_in: torch.Tensor,
        s_in: torch.Tensor,
        *,
        apply_gelu: bool = False,
    ) -> torch.Tensor:
        """On-the-fly W4->INT8 scratch unpack + INT8 GEMM writing 1-byte ``float8_e4m3fn`` directly."""
        assert self._is_nvfp4 or self.signed_packing
        orig_shape = q_in.shape
        x_2d = q_in.reshape(-1, self.in_features)
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()
        w_i8, w_sc = self._unpack_to_int8_scratch()
        out_2d = fused_int8_matmul_fp8_out(
            x_2d,
            w_i8,
            s_in.reshape(-1),
            w_sc,
            apply_gelu=apply_gelu,
            bias=self.bias,
        )
        return out_2d.view(*orig_shape[:-1], self.out_features)

    def _mm_w4(
        self,
        x_i8: torch.Tensor,
        x_scale: torch.Tensor,
        w_packed: torch.Tensor,
        w_scale: torch.Tensor,
        *,
        bias: Optional[torch.Tensor] = None,
        out_dtype: torch.dtype = torch.bfloat16,
        res: Optional[torch.Tensor] = None,
        gate: Optional[torch.Tensor] = None,
        seq_len: int = 0,
    ) -> torch.Tensor:
        M, K = x_i8.shape
        N = w_packed.shape[0]
        if self._is_nvfp4 and w_packed is self.weight_packed:
            if (
                x_i8.is_cuda
                and 16 <= M <= 256
                and K >= 64
                and (K % 64 == 0)
                and N >= 64
            ):
                return fused_nvfp4_f16_splitk_v5(
                    x_i8,
                    self.weight_packed,
                    self._get_weight_scale_gn(),
                    self.weight_global_scale,
                    a_scale=x_scale.reshape(-1),
                    adjoint=False,
                    bias=bias,
                    out_dtype=out_dtype,
                    res=res,
                    gate=gate,
                    seq_len=seq_len if seq_len > 0 else None,
                )
            if x_i8.dtype == torch.float8_e4m3fn and x_i8.is_cuda and _get_cc(x_i8.device) >= (8, 9):
                w_fp8, w_sc = self._unpack_to_fp8_scratch(qmax=FP8_E4M3_MAX)
                return fused_fp8_cublaslt_matmul(
                    x_i8,
                    w_fp8,
                    x_scale.reshape(-1),
                    w_sc,
                    bias=bias,
                    res=res,
                    gate=gate,
                    seq_len=seq_len if seq_len > 0 else None,
                    out_dtype=out_dtype,
                    use_fast_accum=True,
                )
            w_i8, w_sc = self._unpack_to_int8_scratch()
            if x_i8.is_cuda and _get_cc(x_i8.device) < (8, 0):
                acc = _safe_int_mm(x_i8, w_i8.t())
                return fused_int32_dequant_res_gate_epilogue(
                    acc, x_scale.reshape(-1), w_sc, bias=bias, out_dtype=out_dtype,
                    res=res, gate=gate, seq_len=seq_len,
                )
            if x_i8.is_cuda and 16 <= M <= 256 and K >= 64 and N >= 64:
                return fused_int8_splitk_v5(
                    x_i8,
                    w_i8,
                    x_scale.reshape(-1),
                    w_sc,
                    bias=bias,
                    out_dtype=out_dtype,
                    res=res,
                    gate=gate,
                    seq_len=seq_len if seq_len > 0 else None,
                )
            return fused_int8_matmul(
                x_i8,
                w_i8,
                x_scale.reshape(-1),
                w_sc,
                bias=bias,
                out_dtype=out_dtype,
                res=res,
                gate=gate,
                seq_len=seq_len,
            )
        if self.signed_packing:
            if w_packed is self.weight_packed and x_i8.is_cuda and K % 128 == 0:
                if _get_cc(x_i8.device) < (8, 0):
                    w_i8, w_sc = self._unpack_to_int8_scratch()
                    acc = _safe_int_mm(x_i8, w_i8.t())
                    return fused_int32_dequant_res_gate_epilogue(
                        acc, x_scale.reshape(-1), w_sc, bias=bias, out_dtype=out_dtype,
                        res=res, gate=gate, seq_len=seq_len,
                    )
                if M > 256 and K >= 128 and N >= 64:
                    w_i8, w_sc = self._unpack_to_int8_scratch()
                    return fused_int8_matmul(
                        x_i8,
                        w_i8,
                        x_scale.reshape(-1),
                        w_sc,
                        bias=bias,
                        out_dtype=out_dtype,
                        res=res,
                        gate=gate,
                        seq_len=seq_len,
                    )
                if 16 <= M <= 256 and K >= 128 and N >= 32:
                    return fused_w4a8_splitk_v5(
                        x_i8,
                        self.weight_packed,
                        x_scale.reshape(-1),
                        self._get_weight_scale_gn(),
                        group_size=self.group_size,
                        bias=bias,
                        out_dtype=out_dtype,
                        res=res,
                        gate=gate,
                        seq_len=seq_len if seq_len > 0 else None,
                    )
            return fused_w4a8_signed_matmul(
                x_i8,
                w_packed,
                x_scale.reshape(-1),
                w_scale,
                bias=bias,
                out_dtype=out_dtype,
                group_size=self.group_size,
                res=res,
                gate=gate,
                seq_len=seq_len,
            )
        return fused_w4a8_int4_g128_matmul(
            x_i8,
            w_packed,
            x_scale.reshape(-1),
            w_scale,
            bias=bias,
            out_dtype=out_dtype,
            res=res,
            gate=gate,
            seq_len=seq_len,
        )

    def _apply(self, fn):
        prev_device = self.weight_packed.device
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
        if self.weight_packed.device != prev_device:
            self.invalidate_transpose_cache()
        return self

    def invalidate_transpose_cache(self) -> None:
        self._weight_scale_gn = None
        self._cached_row_scale = None
        self._cached_col_scale = None
        self._cached_w_t_packed = None
        self._cached_w_t_scale = None
        self._cached_w_t_scale_gn = None
        self._cached_w_t_i8 = None
        self._cached_w_t_i8_scale = None
        self._cached_fp8_row_scale_448 = None
        self._cached_fp8_row_scale_175 = None
        self._cached_fp8_col_scale_448 = None
        self._cached_fp8_col_scale_175 = None

    def dequantize_weight(self, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        if self._is_nvfp4:
            return _ref_dequant_nvfp4(self.weight_packed, self.weight_scale, self.weight_global_scale).to(dtype)
        if self.signed_packing:
            return unpack_int4_signed_for_w4a8(
                self.weight_packed, self.weight_scale, group_size=self.group_size, out_dtype=dtype
            )
        return unpack_int4_g128_for_w4a8(self.weight_packed, self.weight_scale, out_dtype=dtype)

    def _get_transposed_w4(self) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            self._cached_w_t_packed is not None
            and self._cached_w_t_scale is not None
            and self._cached_w_t_packed.device == self.weight_packed.device
        ):
            return self._cached_w_t_packed, self._cached_w_t_scale
        with torch.inference_mode(False), torch.no_grad():
            w_t = self.dequantize_weight(dtype=torch.float32).t().contiguous()
            if self._is_nvfp4:
                p_t, s_t = pack_int4_signed_for_w4a8(w_t, group_size=128)
            elif self.signed_packing:
                p_t, s_t = pack_int4_signed_for_w4a8(w_t, group_size=self.group_size)
            else:
                p_t, s_t = pack_int4_g128_for_w4a8(w_t)
            self._cached_w_t_packed = p_t
            self._cached_w_t_scale = s_t
            self._cached_w_t_scale_gn = s_t.t().contiguous()
        return self._cached_w_t_packed, self._cached_w_t_scale

    def _get_transposed_w4_scale_gn(self) -> torch.Tensor:
        self._get_transposed_w4()
        assert self._cached_w_t_scale_gn is not None
        return self._cached_w_t_scale_gn

    def _get_transposed_int8(self) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            self._cached_w_t_i8 is not None
            and self._cached_w_t_i8_scale is not None
            and self._cached_w_t_i8.device == self.weight_packed.device
        ):
            return self._cached_w_t_i8, self._cached_w_t_i8_scale
        with torch.inference_mode(False), torch.no_grad():
            w_t = self.dequantize_weight(dtype=torch.float32).t().contiguous()
            q_t, s_t = fused_row_quant_int8(w_t)
            self._cached_w_t_i8 = q_t.contiguous()
            self._cached_w_t_i8_scale = s_t.contiguous()
        return self._cached_w_t_i8, self._cached_w_t_i8_scale

    def forward_prequant(
        self,
        x_int8: torch.Tensor,
        x_scale: torch.Tensor,
        out_dtype: torch.dtype = torch.bfloat16,
        *,
        res: Optional[torch.Tensor] = None,
        gate: Optional[torch.Tensor] = None,
        seq_len: int = 0,
    ) -> torch.Tensor:
        orig_shape = x_int8.shape
        x_2d = x_int8.reshape(-1, self.in_features)
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()
        out_2d = self._mm_w4(
            x_2d,
            x_scale,
            self.weight_packed,
            self.weight_scale,
            bias=self.bias,
            out_dtype=out_dtype,
            res=res,
            gate=gate,
            seq_len=seq_len,
        )
        return out_2d.view(*orig_shape[:-1], self.out_features)

    def backward_prequant(
        self,
        dy_int8: torch.Tensor,
        dy_scale: torch.Tensor,
        out_dtype: torch.dtype = torch.bfloat16,
        *,
        out_bhtd: Optional[tuple[int, int, int, int]] = None,
    ) -> torch.Tensor:
        orig_shape = dy_int8.shape
        dy_2d = dy_int8.reshape(-1, self.out_features)
        if not dy_2d.is_contiguous():
            dy_2d = dy_2d.contiguous()
        M = dy_2d.shape[0]

        if self._is_nvfp4 and (
            dy_2d.is_cuda
            and 16 <= M <= 256
            and self.out_features >= 64
            and (self.out_features % 64 == 0)
            and self.in_features >= 64
            and (self.in_features % 16 == 0)
        ):
            if (not self.low_memory) and (dy_2d.dtype == torch.int8) and (self.out_features % 128 == 0) and _get_cc(dy_2d.device) >= (8, 0):
                p_t, _ = self._get_transposed_w4()
                s_t_gn = self._get_transposed_w4_scale_gn()
                dx = fused_w4a8_splitk_v5(
                    dy_2d,
                    p_t,
                    dy_scale.reshape(-1),
                    s_t_gn,
                    group_size=128,
                    out_dtype=out_dtype,
                    out_bhtd=out_bhtd,
                )
                return dx if out_bhtd is not None else dx.view(*orig_shape[:-1], self.in_features)
            dx = fused_nvfp4_f16_splitk_v5(
                dy_2d,
                self.weight_packed,
                self.weight_scale,
                self.weight_global_scale,
                a_scale=dy_scale.reshape(-1),
                adjoint=True,
                out_dtype=out_dtype,
                out_bhtd=out_bhtd,
            )
            return dx if out_bhtd is not None else dx.view(*orig_shape[:-1], self.in_features)

        if self._is_nvfp4 and dy_2d.dtype == torch.float8_e4m3fn and dy_2d.is_cuda and _get_cc(dy_2d.device) >= (8, 9):
            w_t_fp8, w_t_sc = self._unpack_to_fp8_transposed_scratch(qmax=FP8_E4M3_MAX)
            dx = fused_fp8_cublaslt_matmul(
                dy_2d,
                w_t_fp8,
                dy_scale.reshape(-1),
                w_t_sc,
                out_dtype=out_dtype,
                out_bhtd=out_bhtd,
                use_fast_accum=True,
            )
            return dx if out_bhtd is not None else dx.view(*orig_shape[:-1], self.in_features)

        if self._uses_onthefly_bwd(M):
            w_t_i8, w_t_sc = self._unpack_to_int8_transposed_scratch()
            if dy_2d.is_cuda and _get_cc(dy_2d.device) < (8, 0):
                acc = _safe_int_mm(dy_2d, w_t_i8.t())
                dx_2d = fused_int32_dequant_epilogue(acc, dy_scale.reshape(-1), w_t_sc, bias=None, out_dtype=out_dtype)
                if out_bhtd is not None:
                    B, H, T, D = out_bhtd
                    return dx_2d.view(B, T, H, D).transpose(1, 2).contiguous()
                return dx_2d.view(*orig_shape[:-1], self.in_features)
            if dy_2d.is_cuda and 16 <= M <= 256 and self.out_features >= 64 and self.in_features >= 64:
                dx = fused_int8_splitk_v5(
                    dy_2d,
                    w_t_i8,
                    dy_scale.reshape(-1),
                    w_t_sc,
                    out_dtype=out_dtype,
                    out_bhtd=out_bhtd,
                )
                return dx if out_bhtd is not None else dx.view(*orig_shape[:-1], self.in_features)
            if out_bhtd is not None and dy_2d.is_cuda and M > 256 and self.out_features >= 64 and self.in_features >= 64:
                return fused_matmul_bhtd(
                    dy_2d, w_t_i8, dy_scale.reshape(-1), w_t_sc, out_bhtd, is_fp8=False, out_dtype=out_dtype
                )
            dx_2d = fused_int8_matmul(dy_2d, w_t_i8, dy_scale.reshape(-1), w_t_sc, bias=None, out_dtype=out_dtype)
            if out_bhtd is not None:
                B, H, T, D = out_bhtd
                return dx_2d.view(B, T, H, D).transpose(1, 2).contiguous()
            return dx_2d.view(*orig_shape[:-1], self.in_features)

        if self.backward_mode == "int8" or self.out_features % 128 != 0 or (dy_2d.is_cuda and _get_cc(dy_2d.device) < (8, 0)):
            w_i8_t, w_s_t = self._get_transposed_int8()
            if dy_2d.is_cuda and _get_cc(dy_2d.device) < (8, 0):
                acc = _safe_int_mm(dy_2d, w_i8_t.t())
                dx_2d = fused_int32_dequant_epilogue(acc, dy_scale.reshape(-1), w_s_t, bias=None, out_dtype=out_dtype)
                if out_bhtd is not None:
                    B, H, T, D = out_bhtd
                    return dx_2d.view(B, T, H, D).transpose(1, 2).contiguous()
                return dx_2d.view(*orig_shape[:-1], self.in_features)
            if dy_2d.is_cuda and 16 <= M <= 256 and self.out_features >= 64 and self.in_features >= 64:
                dx = fused_int8_splitk_v5(
                    dy_2d,
                    w_i8_t,
                    dy_scale.reshape(-1),
                    w_s_t,
                    out_dtype=out_dtype,
                    out_bhtd=out_bhtd,
                )
                return dx if out_bhtd is not None else dx.view(*orig_shape[:-1], self.in_features)
            if out_bhtd is not None and dy_2d.is_cuda and M > 256 and self.out_features >= 64 and self.in_features >= 64:
                return fused_matmul_bhtd(
                    dy_2d, w_i8_t, dy_scale.reshape(-1), w_s_t, out_bhtd, is_fp8=False, out_dtype=out_dtype
                )
            dx_2d = fused_int8_matmul(dy_2d, w_i8_t, dy_scale.reshape(-1), w_s_t, bias=None, out_dtype=out_dtype)
        else:
            p_t, s_t = self._get_transposed_w4()
            if (
                self.signed_packing
                and dy_2d.is_cuda
                and 16 <= M <= 256
                and self.out_features >= 128
                and self.in_features >= 32
            ):
                s_t_gn = self._get_transposed_w4_scale_gn()
                dx = fused_w4a8_splitk_v5(
                    dy_2d,
                    p_t,
                    dy_scale.reshape(-1),
                    s_t_gn,
                    group_size=self.group_size,
                    out_dtype=out_dtype,
                    out_bhtd=out_bhtd,
                )
                return dx if out_bhtd is not None else dx.view(*orig_shape[:-1], self.in_features)
            dx_2d = self._mm_w4(dy_2d, dy_scale, p_t, s_t, bias=None, out_dtype=out_dtype)
        if out_bhtd is not None:
            B, H, T, D = out_bhtd
            return dx_2d.view(B, T, H, D).transpose(1, 2).contiguous()
        return dx_2d.view(*orig_shape[:-1], self.in_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not torch.is_grad_enabled() or (
            not x.requires_grad and (self.bias is None or not self.bias.requires_grad)
        ):
            orig_shape = x.shape
            x_2d = x.reshape(-1, self.in_features)
            if x_2d.stride(-1) != 1:
                x_2d = x_2d.contiguous()
            x_i8, x_scale = fused_row_quant_int8(x_2d)
            return self.forward_prequant(x_i8, x_scale, out_dtype=x.dtype).view(*orig_shape[:-1], self.out_features)
        return _W4A8LinearFn.apply(x, self.bias, self)

    @classmethod
    def from_nvfp4(
        cls,
        weight_packed: torch.Tensor,
        weight_scale: torch.Tensor,
        weight_global_scale: Optional[torch.Tensor | float] = None,
        bias: Optional[torch.Tensor] = None,
        backward_mode: str = "bf16",
        low_memory: bool = False,
    ) -> "FastW4A8Linear":
        """Construct a native NVFP4 ``FastW4A8Linear`` (zero duplicate weight VRAM, on-the-fly INT8 unpack)."""
        out_features, half_k = weight_packed.shape
        in_features = half_k * 2
        layer = cls(
            in_features=in_features,
            out_features=out_features,
            bias=bias is not None,
            backward_mode=backward_mode,
            low_memory=low_memory,
            is_nvfp4=True,
        )
        with torch.no_grad():
            layer.weight_packed = weight_packed.detach().view(torch.uint8).contiguous()
            layer.weight_scale = weight_scale.detach().to(torch.float8_e4m3fn).contiguous()
            if weight_global_scale is None:
                layer.weight_global_scale = None
            elif isinstance(weight_global_scale, torch.Tensor):
                layer.weight_global_scale = weight_global_scale.detach().to(
                    device=layer.weight_packed.device, dtype=torch.float32
                ).reshape(1).contiguous()
            else:
                layer.weight_global_scale = torch.tensor(
                    [float(weight_global_scale)], device=layer.weight_packed.device, dtype=torch.float32
                )
            if bias is not None and layer.bias is not None:
                layer.bias.data = bias.detach().clone()
        return layer

    @classmethod
    def from_module(
        cls,
        module: nn.Module,
        backward_mode: str = "bf16",
        *,
        group_size: int = 128,
        signed_packing: bool = False,
        low_memory: bool = False,
    ) -> "FastW4A8Linear":
        if isinstance(module, cls):
            if module._is_nvfp4:
                module.backward_mode = backward_mode
                module.low_memory = bool(low_memory)
                return module
            use_signed = signed_packing or (group_size == 64)
            if module.group_size == group_size and module.signed_packing == use_signed:
                module.backward_mode = backward_mode
                module.low_memory = bool(low_memory)
                return module

        # Native compressed-tensors NVFP4 CompressedLinear detection (zero re-quantization loss!)
        if (
            not isinstance(module, cls)
            and hasattr(module, "weight_packed")
            and hasattr(module, "weight_scale")
            and isinstance(module.weight_packed, torch.Tensor)
            and isinstance(module.weight_scale, torch.Tensor)
            and module.weight_packed.dtype == torch.uint8
            and module.weight_scale.dtype == torch.float8_e4m3fn
        ):
            return cls.from_nvfp4(
                module.weight_packed,
                module.weight_scale,
                getattr(module, "weight_global_scale", None),
                bias=getattr(module, "bias", None),
                backward_mode=backward_mode,
                low_memory=low_memory,
            )

        use_signed = signed_packing or (group_size == 64)
        in_features = int(module.in_features)
        out_features = int(module.out_features)
        bias = getattr(module, "bias", None)
        layer = cls(
            in_features=in_features,
            out_features=out_features,
            bias=bias is not None,
            backward_mode=backward_mode,
            group_size=group_size,
            signed_packing=use_signed,
            low_memory=low_memory,
        )
        with torch.no_grad():
            if isinstance(module, cls):
                w_fp32 = module.dequantize_weight(dtype=torch.float32)
            else:
                w = module.weight
                w_fp32 = w.dequantize().float() if hasattr(w, "dequantize") else w.detach().float()
            if use_signed:
                packed, scales = pack_int4_signed_for_w4a8(w_fp32, group_size=group_size)
            else:
                packed, scales = pack_int4_g128_for_w4a8(w_fp32)
            layer.weight_packed = packed
            layer.weight_scale = scales
            if bias is not None and layer.bias is not None:
                layer.bias.data = bias.detach().clone()
        return layer

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, backward_mode={self.backward_mode!r}, "
            f"group_size={self.group_size}, signed_packing={self.signed_packing}, "
            f"is_nvfp4={self._is_nvfp4}, low_memory={self.low_memory}"
        )


def _is_nvfp4_compressed_checkpoint(repo_id: str | object, kwargs: dict) -> bool:
    """Return True if ``repo_id`` is a compressed-tensors NVFP4 checkpoint."""
    import json
    from pathlib import Path

    local_dir = Path(str(repo_id))
    cfg_path: Optional[Path] = None
    if local_dir.is_dir():
        for rel in ("model/config.json", "config.json"):
            cand = local_dir / rel
            if cand.is_file():
                cfg_path = cand
                break
    else:
        try:
            from huggingface_hub import hf_hub_download

            dl_kw = {
                k: kwargs[k]
                for k in ("revision", "cache_dir", "local_files_only", "token")
                if k in kwargs
            }
            for rel in ("model/config.json", "config.json"):
                try:
                    cfg_path = Path(hf_hub_download(str(repo_id), rel, **dl_kw))
                    break
                except Exception:
                    continue
        except Exception:
            return False

    if cfg_path is None or not cfg_path.is_file():
        return False
    try:
        cfg = json.loads(cfg_path.read_text())
    except Exception:
        return False
    qcfg = cfg.get("quantization_config")
    if not isinstance(qcfg, dict):
        return False
    return (
        qcfg.get("quant_method") == "compressed-tensors"
        and "nvfp4" in str(qcfg.get("format", "")).lower()
    )


def _wrap_native_nvfp4_linears(module: nn.Module) -> int:
    """Replace compressed-tensors NVFP4 linears in-place with zero-copy ``FastW4A8Linear.from_nvfp4``."""
    count = 0
    for name, child in list(module.named_children()):
        if (
            not isinstance(child, FastW4A8Linear)
            and hasattr(child, "weight_packed")
            and hasattr(child, "weight_scale")
            and isinstance(child.weight_packed, torch.Tensor)
            and isinstance(child.weight_scale, torch.Tensor)
            and child.weight_packed.dtype == torch.uint8
            and child.weight_scale.dtype == torch.float8_e4m3fn
        ):
            setattr(
                module,
                name,
                FastW4A8Linear.from_nvfp4(
                    child.weight_packed,
                    child.weight_scale,
                    getattr(child, "weight_global_scale", None),
                    bias=getattr(child, "bias", None),
                    backward_mode="w4a8",
                ),
            )
            count += 1
        else:
            count += _wrap_native_nvfp4_linears(child)
    return count


def load_theta_pipeline(
    repo_id: str | object,
    *,
    device: Optional[str | torch.device] = "cuda",
    native_nvfp4: bool = True,
    **kwargs,
):
    """Load a ``WeightSpacePipeline`` fast, preserving native compressed NVFP4 tensors (~1.5s vs ~50s CPU dequant).

    When ``native_nvfp4=True`` and ``repo_id`` is a ``compressed-tensors`` NVFP4 checkpoint
    (e.g. ``dansolombrino/theta-3B-nvfp4``), overrides ``dequantize=False`` so ``weight_packed (uint8)``,
    ``weight_scale (float8_e4m3fn)``, and ``weight_global_scale (float32)`` are loaded directly
    without CPU BF16 dequantization and wrapped zero-copy into ``FastW4A8Linear.from_nvfp4`` so
    both direct execution and ``accelerate_theta(..., mode="auto")`` work out of the box.
    """
    from theta import WeightSpacePipeline

    load_kw = dict(kwargs)
    use_native_nvfp4 = (
        native_nvfp4
        and "quantization_config" not in load_kw
        and _is_nvfp4_compressed_checkpoint(repo_id, load_kw)
    )
    if use_native_nvfp4:
        from transformers import CompressedTensorsConfig

        try:
            load_kw["quantization_config"] = CompressedTensorsConfig(dequantize=False)
        except TypeError:
            load_kw["quantization_config"] = CompressedTensorsConfig(run_compressed=True)

    pipe = WeightSpacePipeline.from_pretrained(repo_id, **load_kw)
    if device is not None:
        pipe = pipe.to(device)
    if use_native_nvfp4 and hasattr(pipe, "model") and isinstance(pipe.model, nn.Module):
        _wrap_native_nvfp4_linears(pipe.model)
    return pipe
