"""Companion fused Triton/Tensor-Core kernel package for Weight Space Labs Theta models."""

from .accelerate import (
    AcceleratedBlock,
    AcceleratedMLP,
    AcceleratedSelfAttention,
    KernelConfig,
    accelerate_theta,
)
from .bench import (
    ALL_BENCH_VARIANTS,
    ALL_WORKLOADS,
    BenchmarkResult,
    benchmark_kernels,
    format_markdown_table,
)
from .linear import FastFp8W8A8Linear, FastInt8W8A8Linear
from .triton_ops import (
    fp8_dequantize_block_128,
    fused_adaln_layernorm_quant_int8,
    fused_block128_quant_fp8,
    fused_gelu_quant_int8,
    fused_int32_dequant_epilogue,
    fused_layernorm_quant_int8,
    fused_qk_rmsnorm,
    fused_row_quant_fp8,
    fused_row_quant_int8,
    is_triton_available,
    w8a8_block128_fp8_matmul,
)

__all__ = [
    "accelerate_theta",
    "KernelConfig",
    "benchmark_kernels",
    "BenchmarkResult",
    "ALL_BENCH_VARIANTS",
    "ALL_WORKLOADS",
    "format_markdown_table",
    "AcceleratedBlock",
    "AcceleratedSelfAttention",
    "AcceleratedMLP",
    "FastInt8W8A8Linear",
    "FastFp8W8A8Linear",
    "fused_layernorm_quant_int8",
    "fused_adaln_layernorm_quant_int8",
    "fused_gelu_quant_int8",
    "fused_row_quant_int8",
    "fused_row_quant_fp8",
    "fused_block128_quant_fp8",
    "fp8_dequantize_block_128",
    "w8a8_block128_fp8_matmul",
    "fused_int32_dequant_epilogue",
    "fused_qk_rmsnorm",
    "is_triton_available",
]
