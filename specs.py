"""Shared architectural specs, naming conventions, and eval-exclusion contracts for Theta quantization releases."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch.nn as nn

OFFICIAL_BACKBONES: dict[str, str] = {
    "theta-3B": "weightspacelabs/theta-3B",
    "theta-1B": "weightspacelabs/theta-1B",
    "theta-200M": "weightspacelabs/theta-200M",
}

DEFAULT_HF_NAMESPACE = "dansolombrino"

# Strictly held-out evaluation network identifiers that MUST NEVER appear in any calibration set.
EVAL_EXCLUSION_PATTERNS: tuple[str, ...] = (
    "weightspacelabs/eval-zoo-resnet18-cifar10",
    "weightspacelabs/eval-zoo-resnet18-cifar100",
    "weightspacelabs/eval-zoo-vit-cifar10",
    "weightspacelabs/eval-zoo-gpt2-lm1b",
    "vit_small_patch16_224.augreg_in1k",
    "WinKawaks/vit-small-patch16-224",
    "torchvision:resnet18",
    "torchvision:resnet50",
    "smallcnn-cifar10",
)

# Release variants (production 2026 HF standards, all drop-in WeightSpacePipeline compatible).
RELEASE_VARIANTS: tuple[str, ...] = (
    "bf16",
    "fp8",
    "int8-w8a8",
    "w4a16-autoround",
    "nvfp4",
)


@dataclass(frozen=True)
class QuantScopeAudit:
    total_params: int
    quantized_params: int
    quantized_fraction: float
    quantized_modules: tuple[str, ...]
    ignored_linears: tuple[str, ...]
    category_params: dict[str, int]


def classify_theta_linear(name: str) -> str:
    """Classify an ``nn.Linear`` module path inside ``ThetaModel``."""
    parts = name.split(".")
    if "transformer" in parts and ("attn" in parts or "mlp" in parts):
        return "transformer_block_core"
    if "adaln" in parts or "final_adaln" in parts:
        return "decoder_adaln"
    return "non_transformer_linear"


def is_core_transformer_linear(name: str) -> bool:
    """Return True iff ``name`` is a core encoder/decoder Transformer block attention/MLP linear."""
    return classify_theta_linear(name) == "transformer_block_core"


def audit_theta_quant_scope(model: nn.Module) -> QuantScopeAudit:
    """Inspect ``ThetaModel`` and return exact quantized vs ignored linear names and param shares."""
    total_params = sum(p.numel() for p in model.parameters())
    quantized: list[str] = []
    ignored: list[str] = []
    category_params = {
        "transformer_block_core_weights": 0,
        "decoder_adaln_weights": 0,
        "non_transformer_linear_weights": 0,
        "linear_biases": 0,
        "non_linear_params": 0,
    }
    seen_param_ids: set[int] = set()
    quantized_params = 0

    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            w_n = mod.weight.numel()
            seen_param_ids.add(id(mod.weight))
            cat = classify_theta_linear(name)
            category_params[f"{cat}_weights"] += w_n
            if mod.bias is not None:
                category_params["linear_biases"] += mod.bias.numel()
                seen_param_ids.add(id(mod.bias))
            if cat == "transformer_block_core":
                quantized.append(name)
                quantized_params += w_n
            else:
                ignored.append(name)

    for p in model.parameters():
        if id(p) not in seen_param_ids:
            category_params["non_linear_params"] += p.numel()

    return QuantScopeAudit(
        total_params=total_params,
        quantized_params=quantized_params,
        quantized_fraction=(quantized_params / total_params) if total_params else 0.0,
        quantized_modules=tuple(quantized),
        ignored_linears=tuple(ignored),
        category_params=category_params,
    )


def get_modules_to_not_convert(model: nn.Module) -> list[str]:
    """Return exact full dotted names of every non-core ``nn.Linear`` in ``ThetaModel``.

    Passed to ``FineGrainedFP8Config(modules_to_not_convert=...)``,
    ``CompressedTensorsConfig(ignore=...)``, ``TorchAoConfig``, etc., so that
    Decoder AdaLN heads, positional mix, LAPE/description/I/O projections, and sampler
    stay in full/half precision while 97%+ of parameters (core Transformer blocks) are quantized.
    """
    return list(audit_theta_quant_scope(model).ignored_linears)


def hf_repo_id(backbone_name: str, variant: str, namespace: str = DEFAULT_HF_NAMESPACE) -> str:
    """Canonical Hugging Face repository ID for a released quantized Theta checkpoint."""
    if backbone_name not in OFFICIAL_BACKBONES:
        raise ValueError(f"Unknown backbone {backbone_name!r}; expected one of {tuple(OFFICIAL_BACKBONES)}")
    if variant not in RELEASE_VARIANTS:
        raise ValueError(f"Unknown variant {variant!r}; expected one of {RELEASE_VARIANTS}")
    return f"{namespace}/{backbone_name}-{variant}"


def check_no_eval_leakage(source_ids: Iterable[str]) -> None:
    """Raise ValueError if any calibration source overlaps with the held-out eval suite."""
    forbidden = {p.lower() for p in EVAL_EXCLUSION_PATTERNS}
    for sid in source_ids:
        low = sid.lower()
        for pat in forbidden:
            if pat in low:
                raise ValueError(
                    f"Calibration source {sid!r} matches held-out eval pattern {pat!r} — aborting to prevent leakage."
                )
