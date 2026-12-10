"""Production leak-free Weight-Space Calibration Corpus for Theta PTQ.

Builds, verifies, persists, and batches tokenized Theta weight windows across
diverse real open-weight neural networks (Vision Transformers, Language/Seq2Seq
Transformers, Vision CNNs) and deterministic small synthetic networks, strictly
disjoint from every held-out evaluation network in ``specs.EVAL_EXCLUSION_PATTERNS``.

CLI usage (from ``hf_release/``):
    CUDA_VISIBLE_DEVICES="" python -m calibration.corpus \
        --output artifacts/calibration_windows.pt --max-windows 128
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Sequence

import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download, snapshot_download
from safetensors.torch import load_file as load_safetensors_file
from theta import LAPEStore, ThetaConfig, ThetaModel, WeightSpacePipeline
from theta.lape import layer_string
from theta.pipeline_weight_space import PIPELINE_CONFIG
from theta.prompt import prepare_description
from theta.windowing import Window

try:
    from hf_release.specs import (
        EVAL_EXCLUSION_PATTERNS,
        OFFICIAL_BACKBONES,
        check_no_eval_leakage,
    )
except ImportError:
    from specs import (
        EVAL_EXCLUSION_PATTERNS,
        OFFICIAL_BACKBONES,
        check_no_eval_leakage,
    )

CORPUS_FORMAT_VERSION = "theta-calibration-v1"
WINDOW_SIZE = int(PIPELINE_CONFIG["window_config"]["window_size"])  # 2048
TOKEN_SIZE = 256
SIGNAL_DIM = int(PIPELINE_CONFIG["signal_dims"]["lape"])  # 512
DESCRIPTION_DIM = int(PIPELINE_CONFIG["signal_dims"]["description"])  # 512
DEFAULT_LATENT_DIM = 128

_HF_RELEASE_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CALIBRATION_OUTPUT = _HF_RELEASE_ROOT / "artifacts" / "calibration_windows.pt"
DEFAULT_MANIFEST_OUTPUT = _HF_RELEASE_ROOT / "artifacts" / "manifest.json"


@dataclass(frozen=True)
class CalibrationSource:
    """Descriptor for one leak-free calibration network."""

    source_id: str
    family: str
    loader: str  # "hf_checkpoint" | "torchvision" | "synthetic"
    spec: str
    description: str = ""
    allow_lape_fallback: bool = False


# Curated, diverse catalog strictly disjoint from EVAL_EXCLUSION_PATTERNS.
# Every pretrained source listed here has been verified to have 0 missing LAPE
# keys against the official weightspacelabs/theta-3B LAPEStore.
CALIBRATION_CATALOG: tuple[CalibrationSource, ...] = (
    # --- Vision Transformers & Multimodal (all cached locally in HF hub) ---
    CalibrationSource(
        source_id="google/vit-base-patch16-224",
        family="vision_transformer",
        loader="hf_checkpoint",
        spec="google/vit-base-patch16-224",
        description="ViT-Base/16 ImageNet-21k->1k",
    ),
    CalibrationSource(
        source_id="WinKawaks/vit-tiny-patch16-224",
        family="vision_transformer",
        loader="hf_checkpoint",
        spec="WinKawaks/vit-tiny-patch16-224",
        description="ViT-Tiny/16 (strictly distinct from held-out vit-small)",
    ),
    CalibrationSource(
        source_id="facebook/vit-mae-base",
        family="vision_transformer",
        loader="hf_checkpoint",
        spec="facebook/vit-mae-base",
        description="MAE self-supervised ViT-Base encoder-decoder",
    ),
    CalibrationSource(
        source_id="facebook/deit-tiny-patch16-224",
        family="vision_transformer",
        loader="hf_checkpoint",
        spec="facebook/deit-tiny-patch16-224",
        description="DeiT-Tiny/16 distilled vision transformer",
    ),
    CalibrationSource(
        source_id="openai/clip-vit-base-patch32",
        family="vision_transformer",
        loader="hf_checkpoint",
        spec="openai/clip-vit-base-patch32",
        description="CLIP ViT-B/32 multimodal vision+text transformer",
    ),
    CalibrationSource(
        source_id="openai/clip-vit-base-patch16",
        family="vision_transformer",
        loader="hf_checkpoint",
        spec="openai/clip-vit-base-patch16",
        description="CLIP ViT-B/16 multimodal vision+text transformer",
    ),
    CalibrationSource(
        source_id="timm/vit_tiny_patch16_224.augreg_in21k_ft_in1k",
        family="vision_transformer",
        loader="hf_checkpoint",
        spec="timm/vit_tiny_patch16_224.augreg_in21k_ft_in1k",
        description="timm ViT-Tiny/16 AugReg",
    ),
    CalibrationSource(
        source_id="timm/swin_base_patch4_window7_224.ms_in22k_ft_in1k",
        family="vision_transformer",
        loader="hf_checkpoint",
        spec="timm/swin_base_patch4_window7_224.ms_in22k_ft_in1k",
        description="Swin-Base hierarchical shifted-window transformer",
    ),
    # --- Language & Sequence Transformers (encoder, decoder, seq2seq) ---
    CalibrationSource(
        source_id="sentence-transformers/all-MiniLM-L6-v2",
        family="language_transformer",
        loader="hf_checkpoint",
        spec="sentence-transformers/all-MiniLM-L6-v2",
        description="MiniLM-L6 6-layer bidirectional sentence encoder",
    ),
    CalibrationSource(
        source_id="google-bert/bert-base-uncased",
        family="language_transformer",
        loader="hf_checkpoint",
        spec="google-bert/bert-base-uncased",
        description="BERT-Base 12-layer bidirectional transformer",
    ),
    CalibrationSource(
        source_id="facebookai/roberta-base",
        family="language_transformer",
        loader="hf_checkpoint",
        spec="facebookai/roberta-base",
        description="RoBERTa-Base 12-layer bidirectional transformer",
    ),
    CalibrationSource(
        source_id="google-t5/t5-small",
        family="language_transformer",
        loader="hf_checkpoint",
        spec="google-t5/t5-small",
        description="T5-Small encoder-decoder seq2seq transformer",
    ),
    CalibrationSource(
        source_id="HuggingFaceTB/SmolLM2-135M",
        family="language_transformer",
        loader="hf_checkpoint",
        spec="HuggingFaceTB/SmolLM2-135M",
        description="SmolLM2-135M causal decoder LLM (RMSNorm/GQA/SwiGLU)",
    ),
    CalibrationSource(
        source_id="google-t5/t5-base",
        family="language_transformer",
        loader="hf_checkpoint",
        spec="google-t5/t5-base",
        description="T5-Base 12L encoder-decoder seq2seq transformer",
    ),
    # --- Vision CNNs (torchvision pretrained; strictly excluding resnet18 & resnet50) ---
    CalibrationSource(
        source_id="torchvision:resnet34",
        family="vision_cnn",
        loader="torchvision",
        spec="resnet34",
        description="ResNet-34 ImageNet-1k CNN",
    ),
    CalibrationSource(
        source_id="torchvision:densenet121",
        family="vision_cnn",
        loader="torchvision",
        spec="densenet121",
        description="DenseNet-121 ImageNet-1k CNN",
    ),
    CalibrationSource(
        source_id="torchvision:efficientnet_b0",
        family="vision_cnn",
        loader="torchvision",
        spec="efficientnet_b0",
        description="EfficientNet-B0 MBConv + SE CNN",
    ),
    CalibrationSource(
        source_id="torchvision:mobilenet_v2",
        family="vision_cnn",
        loader="torchvision",
        spec="mobilenet_v2",
        description="MobileNetV2 depthwise-separable CNN",
    ),
    CalibrationSource(
        source_id="torchvision:resnext50_32x4d",
        family="vision_cnn",
        loader="torchvision",
        spec="resnext50_32x4d",
        description="ResNeXt-50 32x4d grouped convolution CNN",
    ),
    CalibrationSource(
        source_id="torchvision:densenet169",
        family="vision_cnn",
        loader="torchvision",
        spec="densenet169",
        description="DenseNet-169 ImageNet-1k CNN",
    ),
    # --- Diverse Small Synthetic MLPs / ConvNets / Tiny Transformer (short/padded regimes) ---
    CalibrationSource(
        source_id="synthetic:mlp-gelu-ln-s0",
        family="synthetic_small",
        loader="synthetic",
        spec="mlp-gelu-ln-s0",
        description="3-layer MLP with LayerNorm + GELU (Kaiming/Xavier init)",
        allow_lape_fallback=True,
    ),
    CalibrationSource(
        source_id="synthetic:mlp-silu-rmsnorm-s1",
        family="synthetic_small",
        loader="synthetic",
        spec="mlp-silu-rmsnorm-s1",
        description="4-layer wide MLP with RMSNorm + SiLU (Xavier init)",
        allow_lape_fallback=True,
    ),
    CalibrationSource(
        source_id="synthetic:mlp-residual-s2",
        family="synthetic_small",
        loader="synthetic",
        spec="mlp-residual-s2",
        description="Residual MLP stack with LayerNorm + GELU",
        allow_lape_fallback=True,
    ),
    CalibrationSource(
        source_id="synthetic:convnet-bn-relu-s3",
        family="synthetic_small",
        loader="synthetic",
        spec="convnet-bn-relu-s3",
        description="4-stage ConvNet with BatchNorm2d + ReLU (Kaiming init)",
        allow_lape_fallback=True,
    ),
    CalibrationSource(
        source_id="synthetic:convnet-gn-silu-s4",
        family="synthetic_small",
        loader="synthetic",
        spec="convnet-gn-silu-s4",
        description="Depthwise-separable ConvNet with GroupNorm + SiLU",
        allow_lape_fallback=True,
    ),
    CalibrationSource(
        source_id="synthetic:tiny-transformer-s5",
        family="synthetic_small",
        loader="synthetic",
        spec="tiny-transformer-s5",
        description="Tiny 2-layer Pre-LN Transformer encoder",
        allow_lape_fallback=True,
    ),
)

# Enforce leak-free invariant at import time on the default catalog.
check_no_eval_leakage([src.source_id for src in CALIBRATION_CATALOG])


def get_default_catalog() -> tuple[CalibrationSource, ...]:
    """Return the verified leak-free default calibration catalog."""
    check_no_eval_leakage([src.source_id for src in CALIBRATION_CATALOG])
    return CALIBRATION_CATALOG


# ---------------------------------------------------------------------------
# Synthetic small architectures (short / padded window coverage)
# ---------------------------------------------------------------------------


class _ResidualMLPBlock(nn.Module):
    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(self.act(self.fc1(self.norm(x))))


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight


class _TinyTransformerBlock(nn.Module):
    def __init__(self, d_model: int, nhead: int, mlp_dim: int) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp_fc1 = nn.Linear(d_model, mlp_dim)
        self.mlp_fc2 = nn.Linear(mlp_dim, d_model)
        self.nhead = nhead

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ln1(x)
        qkv = self.qkv(h)
        q, _, _ = qkv.chunk(3, dim=-1)
        x = x + self.proj(q)
        h = self.ln2(x)
        return x + self.mlp_fc2(torch.nn.functional.gelu(self.mlp_fc1(h)))


def _init_module_weights(module: nn.Module, *, seed: int, scheme: str) -> None:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for m in module.modules():
            if isinstance(m, (nn.Linear, nn.Conv2d)):
                if scheme == "kaiming":
                    fan_in = m.weight.shape[1] * (
                        m.weight.shape[2] * m.weight.shape[3] if m.weight.ndim == 4 else 1
                    )
                    std = math.sqrt(2.0 / max(1, fan_in))
                    m.weight.normal_(0.0, std, generator=gen)
                else:
                    fan_in = m.weight.shape[1] * (
                        m.weight.shape[2] * m.weight.shape[3] if m.weight.ndim == 4 else 1
                    )
                    fan_out = m.weight.shape[0] * (
                        m.weight.shape[2] * m.weight.shape[3] if m.weight.ndim == 4 else 1
                    )
                    std = math.sqrt(2.0 / max(1, fan_in + fan_out))
                    m.weight.normal_(0.0, std, generator=gen)
                if m.bias is not None:
                    m.bias.uniform_(-0.05, 0.05, generator=gen)
            elif isinstance(m, (nn.BatchNorm2d, nn.LayerNorm, nn.GroupNorm, _RMSNorm)):
                if getattr(m, "weight", None) is not None:
                    m.weight.normal_(1.0, 0.05, generator=gen)
                if getattr(m, "bias", None) is not None:
                    m.bias.normal_(0.0, 0.02, generator=gen)
                if isinstance(m, nn.BatchNorm2d):
                    if m.running_mean is not None:
                        m.running_mean.normal_(0.0, 0.1, generator=gen)
                    if m.running_var is not None:
                        m.running_var.uniform_(0.5, 1.5, generator=gen)


def build_synthetic_model(spec: str) -> nn.Module:
    """Deterministically construct a small initialized neural network by spec name."""
    if spec == "mlp-gelu-ln-s0":
        model = nn.Sequential(
            nn.Linear(128, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Linear(384, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Linear(384, 64),
        )
        _init_module_weights(model, seed=1000, scheme="kaiming")
        return model

    if spec == "mlp-silu-rmsnorm-s1":
        model = nn.Sequential(
            nn.Linear(256, 512),
            _RMSNorm(512),
            nn.SiLU(),
            nn.Linear(512, 512),
            _RMSNorm(512),
            nn.SiLU(),
            nn.Linear(512, 256),
            _RMSNorm(256),
            nn.SiLU(),
            nn.Linear(256, 32),
        )
        _init_module_weights(model, seed=1001, scheme="xavier")
        return model

    if spec == "mlp-residual-s2":
        model = nn.Sequential(
            nn.Linear(192, 256),
            _ResidualMLPBlock(256, 512),
            _ResidualMLPBlock(256, 512),
            nn.LayerNorm(256),
            nn.Linear(256, 48),
        )
        _init_module_weights(model, seed=1002, scheme="xavier")
        return model

    if spec == "convnet-bn-relu-s3":
        model = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, 20),
        )
        _init_module_weights(model, seed=1003, scheme="kaiming")
        return model

    if spec == "convnet-gn-silu-s4":
        model = nn.Sequential(
            nn.Conv2d(3, 48, kernel_size=3, padding=1),
            nn.GroupNorm(8, 48),
            nn.SiLU(),
            nn.Conv2d(48, 48, kernel_size=3, padding=1, groups=48),
            nn.Conv2d(48, 96, kernel_size=1),
            nn.GroupNorm(8, 96),
            nn.SiLU(),
            nn.Conv2d(96, 96, kernel_size=3, stride=2, padding=1, groups=96),
            nn.Conv2d(96, 160, kernel_size=1),
            nn.GroupNorm(16, 160),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(160, 32),
        )
        _init_module_weights(model, seed=1004, scheme="kaiming")
        return model

    if spec == "tiny-transformer-s5":
        model = nn.Sequential(
            nn.Linear(128, 192),
            _TinyTransformerBlock(192, nhead=4, mlp_dim=512),
            _TinyTransformerBlock(192, nhead=4, mlp_dim=512),
            nn.LayerNorm(192),
            nn.Linear(192, 64),
        )
        _init_module_weights(model, seed=1005, scheme="xavier")
        return model

    raise ValueError(f"Unknown synthetic calibration spec: {spec!r}")


# ---------------------------------------------------------------------------
# LAPE resolution & WeightSpacePipeline.prepare_state integration
# ---------------------------------------------------------------------------


def load_lape_store(
    backbone_repo: str = OFFICIAL_BACKBONES["theta-3B"],
    *,
    local_files_only: bool = True,
) -> LAPEStore:
    """Load the official bundled LAPEStore from a Theta checkpoint repo."""
    try:
        index_path = Path(
            hf_hub_download(
                repo_id=backbone_repo,
                filename="preprocessing/lape_index.json",
                local_files_only=local_files_only,
            )
        )
        hf_hub_download(
            repo_id=backbone_repo,
            filename="preprocessing/lape.safetensors",
            local_files_only=local_files_only,
        )
    except Exception:
        if not local_files_only:
            raise
        index_path = Path(
            hf_hub_download(
                repo_id=backbone_repo,
                filename="preprocessing/lape_index.json",
                local_files_only=False,
            )
        )
        hf_hub_download(
            repo_id=backbone_repo,
            filename="preprocessing/lape.safetensors",
            local_files_only=False,
        )
    return LAPEStore(index_path.parent)


def _make_lightweight_pipeline(lape_store: LAPEStore | None) -> WeightSpacePipeline:
    """Instantiate a minimal CPU WeightSpacePipeline purely for ``prepare_state``."""
    tiny_model = ThetaModel(ThetaConfig(d_model=128, num_layers=1)).eval()
    return WeightSpacePipeline(
        model=tiny_model,
        lape_store=lape_store,
        **PIPELINE_CONFIG,
    )


def _deterministic_unit_vector(key: str, dim: int) -> torch.Tensor:
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    seed = int.from_bytes(digest[:8], "little") & 0x7FFF_FFFF_FFFF_FFFF
    gen = torch.Generator(device="cpu").manual_seed(seed)
    vec = torch.randn(dim, generator=gen, dtype=torch.float32)
    return vec / vec.norm().clamp_min(1e-8)


class _RoleLAPEIndex:
    """Maps fallback layer keys to genuine in-distribution LAPEStore embeddings by role."""

    _ROLE_CANDIDATES: dict[str, tuple[str, ...]] = {
        "conv_weight": (
            "name: conv1.weight, shape: (64, 3, 7, 7)",
            "name: layer1.0.conv1.weight, shape: (64, 64, 3, 3)",
        ),
        "conv_bias": (
            "name: features.0.bias, shape: (64,)",
            "name: conv1.bias, shape: (64,)",
        ),
        "norm_weight": (
            "name: bn1.weight, shape: (64,)",
            "name: vit.layernorm.weight, shape: (768,)",
        ),
        "norm_bias": (
            "name: bn1.bias, shape: (64,)",
            "name: vit.layernorm.bias, shape: (768,)",
        ),
        "norm_stat": (
            "name: bn1.running_mean, shape: (64,)",
            "name: bn1.running_var, shape: (64,)",
        ),
        "linear_weight": (
            "name: fc.weight, shape: (1000, 512)",
            "name: classifier.weight, shape: (1000, 1024)",
        ),
        "linear_bias": (
            "name: fc.bias, shape: (1000,)",
            "name: classifier.bias, shape: (1000,)",
        ),
        "attn_weight": (
            "name: vit.encoder.layer.0.attention.attention.query.weight, shape: (768, 768)",
            "name: bert.encoder.layer.0.attention.self.query.weight, shape: (768, 768)",
        ),
    }

    def __init__(self, store: LAPEStore | None) -> None:
        self.store = store
        self._role_vectors: dict[str, torch.Tensor] = {}
        if store is not None:
            for role, candidates in self._ROLE_CANDIDATES.items():
                found = store.lookup(list(candidates))
                for cand in candidates:
                    if cand in found:
                        self._role_vectors[role] = found[cand].float()
                        break
            if not self._role_vectors and len(store.index) > 0:
                self._role_vectors["default"] = store.embeddings[0].float()

    def fallback_vector(self, key: str, tensor: torch.Tensor) -> torch.Tensor:
        low = key.lower()
        if "running_mean" in low or "running_var" in low:
            role = "norm_stat"
        elif any(tok in low for tok in ("qkv", "attn", "query", "key", "value")):
            role = "attn_weight" if tensor.ndim >= 2 else "linear_bias"
        elif any(tok in low for tok in ("norm", "bn", "ln", "gn")):
            role = "norm_bias" if low.endswith(".bias") else "norm_weight"
        elif tensor.ndim >= 3 or "conv" in low:
            role = "conv_bias" if low.endswith(".bias") else "conv_weight"
        else:
            role = "linear_bias" if low.endswith(".bias") else "linear_weight"

        if role in self._role_vectors:
            return self._role_vectors[role]
        if self._role_vectors:
            return next(iter(self._role_vectors.values()))
        return _deterministic_unit_vector(layer_string(key, tuple(tensor.shape)), SIGNAL_DIM)


def _resolve_lape_overrides(
    state_dict: dict[str, torch.Tensor],
    lape_store: LAPEStore | None,
    *,
    allow_lape_fallback: bool,
    role_index: _RoleLAPEIndex | None = None,
) -> tuple[dict[str, torch.Tensor] | None, int]:
    """Build explicit ``lape`` overrides only for keys absent from ``lape_store``."""
    float_items = [
        (k, v)
        for k, v in state_dict.items()
        if torch.is_tensor(v) and v.is_floating_point() and v.numel() > 0
    ]
    if lape_store is not None:
        strings = [layer_string(k, tuple(v.shape)) for k, v in float_items]
        present = set(lape_store.lookup(strings).keys())
        missing_items = [
            (k, v)
            for (k, v), s in zip(float_items, strings, strict=True)
            if s not in present
        ]
    else:
        missing_items = float_items

    if not missing_items:
        return None, 0

    if not allow_lape_fallback:
        first_k, first_v = missing_items[0]
        raise ValueError(
            f"Missing LAPE embedding for {layer_string(first_k, tuple(first_v.shape))!r} "
            f"({len(missing_items)} missing total) and allow_lape_fallback=False."
        )

    ridx = role_index if role_index is not None else _RoleLAPEIndex(lape_store)
    overrides = {k: ridx.fallback_vector(k, v) for k, v in missing_items}
    return overrides, len(missing_items)


def prepare_state_dict_windows(
    state_dict: dict[str, torch.Tensor],
    *,
    source_id: str,
    lape_store: LAPEStore | None = None,
    allow_lape_fallback: bool = False,
    description: torch.Tensor | None = None,
    pipeline: WeightSpacePipeline | None = None,
    role_index: _RoleLAPEIndex | None = None,
) -> tuple[list[Window], int]:
    """Tokenize a state dict into Theta windows via ``WeightSpacePipeline.prepare_state``.

    Always validates ``source_id`` against ``specs.check_no_eval_leakage`` before
    tokenization. Returns ``(windows, lape_fallback_count)``.
    """
    check_no_eval_leakage([source_id])
    cpu_state_dict = {
        k: v.detach().cpu().contiguous()
        for k, v in state_dict.items()
        if torch.is_tensor(v) and v.is_floating_point() and v.numel() > 0
    }
    if not cpu_state_dict:
        raise ValueError(f"Source {source_id!r} produced an empty floating-point state_dict.")

    pipe = pipeline if pipeline is not None else _make_lightweight_pipeline(lape_store)
    effective_store = pipe.lape_resolver.store if pipeline is not None else lape_store
    lape_overrides, fallback_count = _resolve_lape_overrides(
        cpu_state_dict,
        effective_store,
        allow_lape_fallback=allow_lape_fallback,
        role_index=role_index,
    )
    windows = pipe.prepare_state(
        cpu_state_dict,
        lape=lape_overrides,
        description=description,
    )
    return windows, fallback_count


# ---------------------------------------------------------------------------
# Source state-dict loaders (CPU-only)
# ---------------------------------------------------------------------------


def _load_hf_checkpoint_state_dict(
    repo_id: str, *, local_files_only: bool = False
) -> dict[str, torch.Tensor]:
    """Load raw tensor state dict from a Hugging Face model repo on CPU."""
    try:
        snap = Path(snapshot_download(repo_id, local_files_only=True))
    except Exception:
        if local_files_only:
            raise
        snap = Path(
            snapshot_download(
                repo_id,
                local_files_only=False,
                allow_patterns=[
                    "*.safetensors",
                    "pytorch_model*.bin",
                    "*.json",
                ],
            )
        )

    st_files = sorted(snap.glob("*.safetensors"))
    if st_files:
        state_dict: dict[str, torch.Tensor] = {}
        for sf in st_files:
            state_dict.update(load_safetensors_file(str(sf), device="cpu"))
        return state_dict

    bin_files = sorted(snap.glob("pytorch_model*.bin"))
    if not bin_files:
        bin_files = sorted(snap.glob("*.bin"))
    if not bin_files and not local_files_only:
        # Local snapshot may only have tokenizer/config files (e.g. gpt2); fetch weights.
        snap = Path(
            snapshot_download(
                repo_id,
                local_files_only=False,
                allow_patterns=["*.safetensors", "pytorch_model*.bin"],
            )
        )
        st_files = sorted(snap.glob("*.safetensors"))
        if st_files:
            state_dict = {}
            for sf in st_files:
                state_dict.update(load_safetensors_file(str(sf), device="cpu"))
            return state_dict
        bin_files = sorted(snap.glob("pytorch_model*.bin"))

    if bin_files:
        state_dict = {}
        for bf in bin_files:
            loaded = torch.load(bf, map_location="cpu", weights_only=True)
            if isinstance(loaded, dict):
                if "state_dict" in loaded and isinstance(loaded["state_dict"], dict):
                    loaded = loaded["state_dict"]
                for k, v in loaded.items():
                    if torch.is_tensor(v):
                        state_dict[k] = v
        if state_dict:
            return state_dict

    raise FileNotFoundError(
        f"No .safetensors or .bin weight files found in HF snapshot for {repo_id!r} ({snap})."
    )


def _load_torchvision_state_dict(model_name: str) -> dict[str, torch.Tensor]:
    """Load pretrained torchvision model state dict on CPU."""
    import torchvision.models as tvm

    if model_name in {"resnet18", "resnet50"}:
        raise ValueError(
            f"Refusing to load held-out eval network torchvision:{model_name}."
        )
    builder = getattr(tvm, model_name, None)
    if builder is None:
        raise ValueError(f"Unknown torchvision model: {model_name!r}")
    model = builder(weights="DEFAULT")
    return {k: v.detach().cpu() for k, v in model.state_dict().items()}


def load_source_state_dict(
    source: CalibrationSource, *, local_files_only: bool = False
) -> dict[str, torch.Tensor]:
    """Load CPU state dict for a CalibrationSource after verifying zero eval leakage."""
    check_no_eval_leakage([source.source_id])
    if source.loader == "hf_checkpoint":
        return _load_hf_checkpoint_state_dict(
            source.spec, local_files_only=local_files_only
        )
    if source.loader == "torchvision":
        return _load_torchvision_state_dict(source.spec)
    if source.loader == "synthetic":
        model = build_synthetic_model(source.spec)
        return {k: v.detach().cpu() for k, v in model.state_dict().items()}
    raise ValueError(f"Unknown loader {source.loader!r} for source {source.source_id!r}")


def _state_dict_fingerprint(state_dict: dict[str, torch.Tensor]) -> str:
    """Fast deterministic SHA-256 fingerprint of a state dict's keys, shapes, and sampled values."""
    h = hashlib.sha256()
    for key in sorted(state_dict.keys()):
        t = state_dict[key]
        if not (torch.is_tensor(t) and t.is_floating_point() and t.numel() > 0):
            continue
        h.update(key.encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("utf-8"))
        flat = t.detach().cpu().float().reshape(-1)
        # Sample up to 64 evenly spaced elements so hashing large models stays <50ms on CPU.
        if flat.numel() <= 64:
            sample = flat
        else:
            idx = (
                torch.linspace(0, flat.numel() - 1, steps=64, dtype=torch.float64)
                .long()
                .clamp(max=flat.numel() - 1)
            )
            sample = flat[idx]
        h.update(sample.numpy().tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Corpus containers, building, persistence, and verification
# ---------------------------------------------------------------------------


@dataclass
class CalibrationCorpus:
    """In-memory calibration corpus with Theta Windows, per-window metadata, and manifest."""

    windows: list[Window]
    metadata: list[dict[str, Any]]
    manifest: dict[str, Any]

    def __len__(self) -> int:
        return len(self.windows)


@dataclass
class CalibrationBatch:
    """One mini-batch of tokenized Theta windows for encoder or decoder calibration."""

    tokens: torch.Tensor
    mask: torch.Tensor
    pos: torch.Tensor
    signals: dict[str, torch.Tensor]
    latents: torch.Tensor | None = None
    window_indices: list[int] = field(default_factory=list)
    source_ids: list[str] = field(default_factory=list)
    families: list[str] = field(default_factory=list)

    @property
    def batch_size(self) -> int:
        return int(self.tokens.shape[0])

    def to(
        self,
        device: torch.device | str,
        dtype: torch.dtype | None = None,
    ) -> "CalibrationBatch":
        """Move tensors to ``device`` (and optionally cast floating tensors to ``dtype``)."""
        tok = self.tokens.to(device=device, dtype=dtype if dtype is not None else self.tokens.dtype)
        msk = self.mask.to(device=device)
        pos = self.pos.to(device=device)
        sigs = {
            k: v.to(device=device, dtype=dtype if dtype is not None else v.dtype)
            for k, v in self.signals.items()
        }
        lat = (
            None
            if self.latents is None
            else self.latents.to(
                device=device, dtype=dtype if dtype is not None else self.latents.dtype
            )
        )
        return CalibrationBatch(
            tokens=tok,
            mask=msk,
            pos=pos,
            signals=sigs,
            latents=lat,
            window_indices=list(self.window_indices),
            source_ids=list(self.source_ids),
            families=list(self.families),
        )

    def as_encoder_kwargs(self) -> dict[str, Any]:
        """Return kwargs directly accepted by ``ThetaModel.encode(...)``."""
        bs = self.batch_size
        return {
            "tokens": [self.tokens[i] for i in range(bs)],
            "positions": [self.pos[i] for i in range(bs)],
            "signals": [
                {name: tensor[i] for name, tensor in self.signals.items()}
                for i in range(bs)
            ],
            "batch_size": bs,
        }

    def as_decoder_kwargs(self) -> dict[str, Any]:
        """Return kwargs directly accepted by ``ThetaModel.decode(...)``."""
        if self.latents is None:
            raise ValueError(
                "CalibrationBatch.latents is None; use iter_decoder_batches(...) for decoder calls."
            )
        return {
            "latents": self.latents,
            "positions": self.pos,
            "signals": dict(self.signals),
            "batch_size": self.batch_size,
        }


def _select_stratified_indices(num_available: int, quota: int) -> list[int]:
    """Select ``min(num_available, quota)`` evenly spaced indices across [0, num_available-1]."""
    if quota <= 0 or num_available <= 0:
        return []
    if num_available <= quota:
        return list(range(num_available))
    if quota == 1:
        return [0]
    raw = [round(i * (num_available - 1) / (quota - 1)) for i in range(quota)]
    # Guarantee uniqueness while preserving order.
    dedup: list[int] = []
    seen: set[int] = set()
    for idx in raw:
        if idx not in seen:
            dedup.append(idx)
            seen.add(idx)
    cursor = 0
    while len(dedup) < quota:
        if cursor not in seen:
            dedup.append(cursor)
            seen.add(cursor)
        cursor += 1
    return sorted(dedup)


def _compute_source_quotas(
    sources: Sequence[CalibrationSource],
    *,
    total_windows: int,
    max_windows_per_model: int,
) -> dict[str, int]:
    """Allocate a balanced per-source window budget across architecture families."""
    if total_windows <= 0:
        raise ValueError(f"total_windows must be positive, got {total_windows}")
    if max_windows_per_model <= 0:
        raise ValueError(
            f"max_windows_per_model must be positive, got {max_windows_per_model}"
        )

    by_family: dict[str, list[CalibrationSource]] = {}
    for src in sources:
        by_family.setdefault(src.family, []).append(src)

    families = list(by_family.keys())
    if not families:
        raise ValueError("Calibration sources list is empty.")

    # Synthetic small models typically yield 1-2 windows each; reserve a proportional
    # share for them when real families are also present, then balance real families evenly.
    family_budgets: dict[str, int] = {}
    if "synthetic_small" in by_family and len(families) > 1:
        synth_cap = min(
            len(by_family["synthetic_small"]) * min(2, max_windows_per_model),
            max(len(by_family["synthetic_small"]), total_windows // 10),
        )
        synth_budget = min(synth_cap, total_windows)
        family_budgets["synthetic_small"] = synth_budget
        remaining = total_windows - synth_budget
        other_families = [f for f in families if f != "synthetic_small"]
        base, rem = divmod(remaining, len(other_families))
        for idx, fam in enumerate(other_families):
            family_budgets[fam] = base + (1 if idx < rem else 0)
    else:
        base, rem = divmod(total_windows, len(families))
        for idx, fam in enumerate(families):
            family_budgets[fam] = base + (1 if idx < rem else 0)

    quotas: dict[str, int] = {}
    for fam, fam_sources in by_family.items():
        budget = family_budgets[fam]
        base, rem = divmod(budget, len(fam_sources))
        for idx, src in enumerate(fam_sources):
            quotas[src.source_id] = min(
                max_windows_per_model, base + (1 if idx < rem else 0)
            )
    return quotas


def build_calibration_corpus(
    sources: Sequence[CalibrationSource] | None = None,
    *,
    total_windows: int = 128,
    max_windows_per_model: int = 16,
    conditioned_description_fraction: float = 0.25,
    seed: int = 42,
    lape_store: LAPEStore | None = None,
    backbone_repo: str = OFFICIAL_BACKBONES["theta-3B"],
    local_files_only: bool = False,
    strict_sources: bool = False,
    show_progress: bool = True,
) -> CalibrationCorpus:
    """Build a balanced, leak-free Theta calibration corpus on CPU.

    Args:
        sources: CalibrationSource sequence (defaults to ``CALIBRATION_CATALOG``).
        total_windows: Target maximum number of Theta windows across all sources.
        max_windows_per_model: Maximum windows drawn from any single source model.
        conditioned_description_fraction: Fraction of windows receiving a deterministic
            unit-norm Gaussian description vector (remaining windows receive zeros so
            both unconditional null-signal and conditioned AdaLN paths are calibrated).
        seed: Deterministic RNG seed for description conditioning.
        lape_store: Optional pre-loaded ``LAPEStore``; loads the official store from
            ``backbone_repo`` if omitted.
        backbone_repo: Official Theta repo ID hosting ``preprocessing/lape*``.
        local_files_only: If True, never hit the network for HF model snapshots.
        strict_sources: If True, re-raise any per-source loading failure instead of skipping.
        show_progress: Print ``progress <done>/<total> <label>`` lines during extraction.
    """
    if not (0.0 <= conditioned_description_fraction <= 1.0):
        raise ValueError(
            "conditioned_description_fraction must be in [0.0, 1.0], "
            f"got {conditioned_description_fraction}"
        )

    catalog = list(get_default_catalog() if sources is None else sources)
    check_no_eval_leakage([src.source_id for src in catalog])

    store = (
        lape_store
        if lape_store is not None
        else load_lape_store(backbone_repo, local_files_only=True)
    )
    pipeline = _make_lightweight_pipeline(store)
    role_index = _RoleLAPEIndex(store)

    quotas = _compute_source_quotas(
        catalog,
        total_windows=total_windows,
        max_windows_per_model=max_windows_per_model,
    )

    all_windows: list[Window] = []
    all_metadata: list[dict[str, Any]] = []
    source_records: list[dict[str, Any]] = []
    skipped_sources: list[dict[str, str]] = []

    # First pass: load and tokenize each source, keeping full window lists for overflow top-up
    # only as needed (bounded by max_windows_per_model) so we stay memory-efficient on CPU.
    overflow_pool: list[tuple[CalibrationSource, list[tuple[int, Window, int, int]]]] = []
    total_sources = len(catalog)

    for idx, src in enumerate(catalog, start=1):
        check_no_eval_leakage([src.source_id])
        quota = quotas.get(src.source_id, 0)
        if quota <= 0:
            if show_progress:
                print(f"progress {idx}/{total_sources} skipped(quota=0) {src.source_id}", flush=True)
            continue

        try:
            state_dict = load_source_state_dict(src, local_files_only=local_files_only)
            fp_sha256 = _state_dict_fingerprint(state_dict)
            n_params = sum(
                int(v.numel())
                for v in state_dict.values()
                if torch.is_tensor(v) and v.is_floating_point()
            )
            windows, fallback_count = prepare_state_dict_windows(
                state_dict,
                source_id=src.source_id,
                allow_lape_fallback=src.allow_lape_fallback,
                pipeline=pipeline,
                role_index=role_index,
            )
        except Exception as exc:
            if strict_sources:
                raise
            skipped_sources.append({"source_id": src.source_id, "reason": str(exc)})
            if show_progress:
                print(
                    f"progress {idx}/{total_sources} skipped(error) {src.source_id}: {exc}",
                    flush=True,
                )
            continue

        total_model_windows = len(windows)
        chosen_indices = _select_stratified_indices(total_model_windows, quota)
        chosen_set = set(chosen_indices)

        for w_idx in chosen_indices:
            win = windows[w_idx]
            valid_frac = float(win.mask.any(dim=-1).float().mean().item())
            all_windows.append(win)
            all_metadata.append(
                {
                    "source_id": src.source_id,
                    "family": src.family,
                    "loader": src.loader,
                    "window_index_in_model": int(w_idx),
                    "total_model_windows": int(total_model_windows),
                    "valid_token_fraction": round(valid_frac, 6),
                    "has_description": False,
                    "lape_fallback_count": int(fallback_count),
                }
            )

        # Save up to (max_windows_per_model - len(chosen)) extra windows for exact total_windows top-up
        # in case some sources had fewer windows than their quota or were skipped.
        extra_cap = max(0, max_windows_per_model - len(chosen_indices))
        if extra_cap > 0 and total_model_windows > len(chosen_indices):
            remaining_indices = [i for i in range(total_model_windows) if i not in chosen_set]
            extra_pick = _select_stratified_indices(len(remaining_indices), extra_cap)
            extras = [
                (remaining_indices[j], windows[remaining_indices[j]], total_model_windows, fallback_count)
                for j in extra_pick
            ]
            if extras:
                overflow_pool.append((src, extras))

        source_records.append(
            {
                "source_id": src.source_id,
                "family": src.family,
                "loader": src.loader,
                "spec": src.spec,
                "description": src.description,
                "num_float_params": n_params,
                "total_model_windows": total_model_windows,
                "selected_windows": len(chosen_indices),
                "state_dict_sha256": fp_sha256,
                "lape_fallback_keys": fallback_count,
            }
        )

        if show_progress:
            print(
                f"progress {idx}/{total_sources} {src.source_id} "
                f"({len(chosen_indices)}/{total_model_windows} windows)",
                flush=True,
            )

    # Top up round-robin from overflow pool if we are below total_windows.
    if len(all_windows) < total_windows and overflow_pool:
        record_by_id = {r["source_id"]: r for r in source_records}
        cursors = [0] * len(overflow_pool)
        made_progress = True
        while len(all_windows) < total_windows and made_progress:
            made_progress = False
            for pool_i, (src, extras) in enumerate(overflow_pool):
                if len(all_windows) >= total_windows:
                    break
                cur = cursors[pool_i]
                if cur < len(extras):
                    w_idx, win, total_model_windows, fallback_count = extras[cur]
                    cursors[pool_i] += 1
                    valid_frac = float(win.mask.any(dim=-1).float().mean().item())
                    all_windows.append(win)
                    all_metadata.append(
                        {
                            "source_id": src.source_id,
                            "family": src.family,
                            "loader": src.loader,
                            "window_index_in_model": int(w_idx),
                            "total_model_windows": int(total_model_windows),
                            "valid_token_fraction": round(valid_frac, 6),
                            "has_description": False,
                            "lape_fallback_count": int(fallback_count),
                        }
                    )
                    record_by_id[src.source_id]["selected_windows"] += 1
                    made_progress = True

    # Trim if somehow over budget.
    if len(all_windows) > total_windows:
        all_windows = all_windows[:total_windows]
        all_metadata = all_metadata[:total_windows]

    if not all_windows:
        raise RuntimeError(
            "Failed to collect any calibration windows. "
            f"Skipped sources: {skipped_sources}"
        )

    # Assign deterministic unit-norm Gaussian description vectors to a balanced fraction
    # of windows so Decoder AdaLN conditioning paths are calibrated alongside null paths.
    n_win = len(all_windows)
    n_conditioned = int(round(n_win * conditioned_description_fraction))
    if conditioned_description_fraction > 0.0 and n_conditioned == 0 and n_win > 0:
        n_conditioned = 1
    conditioned_indices = set(_select_stratified_indices(n_win, n_conditioned))

    for global_i, win in enumerate(all_windows):
        if global_i in conditioned_indices:
            desc_key = f"theta-calib-desc:{seed}:{global_i}:{all_metadata[global_i]['source_id']}"
            raw_desc = _deterministic_unit_vector(desc_key, DESCRIPTION_DIM)
            norm_desc = prepare_description(raw_desc, DESCRIPTION_DIM)
            win.signals["description"] = norm_desc.expand(win.pos.shape[0], -1)
            all_metadata[global_i]["has_description"] = True
        else:
            zero_desc = torch.zeros(DESCRIPTION_DIM, dtype=torch.float32)
            win.signals["description"] = zero_desc.expand(win.pos.shape[0], -1)
            all_metadata[global_i]["has_description"] = False

    family_counts = dict(sorted(Counter(m["family"] for m in all_metadata).items()))
    used_source_ids = [r["source_id"] for r in source_records]
    check_no_eval_leakage(used_source_ids)

    manifest: dict[str, Any] = {
        "format_version": CORPUS_FORMAT_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "window_size": WINDOW_SIZE,
        "token_size": TOKEN_SIZE,
        "signal_dims": {"lape": SIGNAL_DIM, "description": DESCRIPTION_DIM},
        "total_windows": len(all_windows),
        "conditioned_description_windows": sum(1 for m in all_metadata if m["has_description"]),
        "unconditional_description_windows": sum(1 for m in all_metadata if not m["has_description"]),
        "conditioned_description_fraction_target": conditioned_description_fraction,
        "max_windows_per_model": max_windows_per_model,
        "family_window_counts": family_counts,
        "num_sources": len(source_records),
        "sources": source_records,
        "skipped_sources": skipped_sources,
        "leakage_check": {
            "passed": True,
            "checked_source_count": len(used_source_ids),
            "eval_exclusion_patterns": list(EVAL_EXCLUSION_PATTERNS),
        },
    }

    return CalibrationCorpus(
        windows=all_windows,
        metadata=all_metadata,
        manifest=manifest,
    )


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def save_calibration_corpus(
    corpus: CalibrationCorpus,
    output_path: str | Path = DEFAULT_CALIBRATION_OUTPUT,
    manifest_path: str | Path | None = None,
) -> tuple[Path, Path]:
    """Persist a CalibrationCorpus to ``.pt`` + companion ``manifest.json`` atomically."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    man = Path(manifest_path) if manifest_path is not None else out.with_name("manifest.json")
    man.parent.mkdir(parents=True, exist_ok=True)

    # Validate zero eval leakage before writing anything to disk.
    check_no_eval_leakage([m["source_id"] for m in corpus.metadata])

    tokens = torch.stack([w.tokens.detach().cpu().to(torch.float32) for w in corpus.windows], dim=0)
    mask = torch.stack([w.mask.detach().cpu().to(torch.bool) for w in corpus.windows], dim=0)
    pos = torch.stack([w.pos.detach().cpu().to(torch.int32) for w in corpus.windows], dim=0)
    lape = torch.stack(
        [w.signals["lape"].detach().cpu().to(torch.float16) for w in corpus.windows], dim=0
    )
    # Description is constant across the 2048 tokens of a window; store [N, 512] float32
    # and re-expand to [2048, 512] on load (bit-identical to theta.prompt.attach_signals).
    description_vectors = torch.stack(
        [w.signals["description"][0].detach().cpu().to(torch.float32) for w in corpus.windows],
        dim=0,
    )

    payload = {
        "format_version": CORPUS_FORMAT_VERSION,
        "tokens": tokens,
        "mask": mask,
        "pos": pos,
        "lape": lape,
        "description_vectors": description_vectors,
        "metadata_json": json.dumps(corpus.metadata),
    }

    tmp_out = out.with_suffix(out.suffix + ".tmp")
    torch.save(payload, tmp_out)
    os.replace(tmp_out, out)

    file_sha256 = _sha256_file(out)
    manifest = dict(corpus.manifest)
    manifest["corpus_file"] = out.name
    manifest["corpus_sha256"] = file_sha256
    manifest["corpus_size_bytes"] = out.stat().st_size
    manifest["tensor_shapes"] = {
        "tokens": list(tokens.shape),
        "mask": list(mask.shape),
        "pos": list(pos.shape),
        "lape": list(lape.shape),
        "description_vectors": list(description_vectors.shape),
    }
    manifest["tensor_dtypes"] = {
        "tokens": str(tokens.dtype),
        "mask": str(mask.dtype),
        "pos": str(pos.dtype),
        "lape": str(lape.dtype),
        "description_vectors": str(description_vectors.dtype),
    }
    corpus.manifest = manifest

    tmp_man = man.with_suffix(man.suffix + ".tmp")
    tmp_man.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_man, man)

    return out, man


def verify_manifest(
    corpus_path: str | Path,
    manifest_path: str | Path | None = None,
) -> dict[str, Any]:
    """Verify corpus SHA-256 checksum, manifest schema, and eval-exclusion compliance."""
    cpath = Path(corpus_path)
    mpath = Path(manifest_path) if manifest_path is not None else cpath.with_name("manifest.json")
    if not cpath.is_file():
        raise FileNotFoundError(f"Calibration corpus not found: {cpath}")
    if not mpath.is_file():
        raise FileNotFoundError(f"Calibration manifest not found: {mpath}")

    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    if manifest.get("format_version") != CORPUS_FORMAT_VERSION:
        raise ValueError(
            f"Unsupported manifest format_version: {manifest.get('format_version')!r}"
        )

    expected_sha = manifest.get("corpus_sha256")
    actual_sha = _sha256_file(cpath)
    if expected_sha != actual_sha:
        raise ValueError(
            f"Corpus SHA-256 mismatch for {cpath}: expected {expected_sha}, got {actual_sha}"
        )

    source_ids = [s["source_id"] for s in manifest.get("sources", [])]
    check_no_eval_leakage(source_ids)

    leakage = manifest.get("leakage_check", {})
    if not leakage.get("passed", False):
        raise ValueError("Manifest leakage_check.passed is not True.")

    family_sum = sum(manifest.get("family_window_counts", {}).values())
    if family_sum != manifest.get("total_windows"):
        raise ValueError(
            f"Manifest family_window_counts sum ({family_sum}) != total_windows ({manifest.get('total_windows')})"
        )

    return manifest


def load_calibration_corpus(
    path: str | Path = DEFAULT_CALIBRATION_OUTPUT,
    max_windows: int | None = None,
    *,
    verify: bool = False,
    manifest_path: str | Path | None = None,
) -> CalibrationCorpus:
    """Load a persisted calibration corpus into a ``CalibrationCorpus``."""
    cpath = Path(path)
    mpath = Path(manifest_path) if manifest_path is not None else cpath.with_name("manifest.json")

    manifest: dict[str, Any] = {}
    if verify:
        manifest = verify_manifest(cpath, mpath)
    elif mpath.is_file():
        manifest = json.loads(mpath.read_text(encoding="utf-8"))

    payload = torch.load(cpath, map_location="cpu", weights_only=True)
    if payload.get("format_version") != CORPUS_FORMAT_VERSION:
        raise ValueError(
            f"Unsupported corpus format_version: {payload.get('format_version')!r}"
        )

    tokens = payload["tokens"]
    mask = payload["mask"]
    pos = payload["pos"]
    lape = payload["lape"]
    desc_vecs = payload["description_vectors"]
    metadata: list[dict[str, Any]] = json.loads(payload["metadata_json"])

    n_total = int(tokens.shape[0])
    n_keep = n_total if max_windows is None else min(n_total, max(0, int(max_windows)))
    if max_windows is not None and max_windows <= 0:
        raise ValueError(f"max_windows must be positive or None, got {max_windows}")

    metadata = metadata[:n_keep]
    check_no_eval_leakage([m["source_id"] for m in metadata])

    windows: list[Window] = []
    for i in range(n_keep):
        w_pos = pos[i]
        windows.append(
            Window(
                tokens=tokens[i],
                mask=mask[i],
                pos=w_pos,
                signals={
                    "lape": lape[i],
                    "description": desc_vecs[i].expand(w_pos.shape[0], -1),
                },
            )
        )

    return CalibrationCorpus(windows=windows, metadata=metadata, manifest=manifest)


def load_calibration_windows(
    path: str | Path = DEFAULT_CALIBRATION_OUTPUT,
    max_windows: int | None = None,
    *,
    verify: bool = False,
    manifest_path: str | Path | None = None,
) -> list[Window]:
    """Load saved calibration windows as a ``list[theta.windowing.Window]``."""
    return load_calibration_corpus(
        path,
        max_windows=max_windows,
        verify=verify,
        manifest_path=manifest_path,
    ).windows


# ---------------------------------------------------------------------------
# Encoder & Decoder calibration batch iterators
# ---------------------------------------------------------------------------


def _unpack_windows_and_meta(
    windows_or_corpus: CalibrationCorpus | Sequence[Window],
) -> tuple[list[Window], list[dict[str, Any]]]:
    if isinstance(windows_or_corpus, CalibrationCorpus):
        return list(windows_or_corpus.windows), list(windows_or_corpus.metadata)
    windows = list(windows_or_corpus)
    meta = [
        {"source_id": "unknown", "family": "unknown"}
        for _ in range(len(windows))
    ]
    return windows, meta


def _ordered_indices(
    n_total: int,
    *,
    max_windows: int | None,
    shuffle: bool,
    seed: int,
) -> list[int]:
    if max_windows is not None and max_windows <= 0:
        raise ValueError(f"max_windows must be positive or None, got {max_windows}")
    if shuffle:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        indices = torch.randperm(n_total, generator=gen).tolist()
    else:
        indices = list(range(n_total))
    if max_windows is not None:
        indices = indices[:max_windows]
    return indices


def iter_encoder_batches(
    windows_or_corpus: CalibrationCorpus | Sequence[Window],
    *,
    batch_size: int = 4,
    max_windows: int | None = None,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
    shuffle: bool = False,
    seed: int = 42,
) -> Iterator[CalibrationBatch]:
    """Yield ``CalibrationBatch`` objects formatted for Theta encoder calibration."""
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")

    windows, meta = _unpack_windows_and_meta(windows_or_corpus)
    indices = _ordered_indices(
        len(windows), max_windows=max_windows, shuffle=shuffle, seed=seed
    )

    for start in range(0, len(indices), batch_size):
        chunk = indices[start : start + batch_size]
        batch_windows = [windows[i] for i in chunk]
        batch = CalibrationBatch(
            tokens=torch.stack([w.tokens for w in batch_windows], dim=0),
            mask=torch.stack([w.mask for w in batch_windows], dim=0),
            pos=torch.stack([w.pos for w in batch_windows], dim=0),
            signals={
                "lape": torch.stack([w.signals["lape"] for w in batch_windows], dim=0),
                "description": torch.stack(
                    [w.signals["description"].clone() for w in batch_windows], dim=0
                ),
            },
            latents=None,
            window_indices=list(chunk),
            source_ids=[str(meta[i].get("source_id", "unknown")) for i in chunk],
            families=[str(meta[i].get("family", "unknown")) for i in chunk],
        )
        if device is not None or dtype is not None:
            batch = batch.to(device=device if device is not None else "cpu", dtype=dtype)
        yield batch


def iter_decoder_batches(
    windows_or_corpus: CalibrationCorpus | Sequence[Window],
    *,
    latents: torch.Tensor | Sequence[torch.Tensor] | None = None,
    latent_dim: int = DEFAULT_LATENT_DIM,
    prior_seed: int = 42,
    batch_size: int = 4,
    max_windows: int | None = None,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
    shuffle: bool = False,
    seed: int = 42,
) -> Iterator[CalibrationBatch]:
    """Yield ``CalibrationBatch`` objects formatted for Theta decoder calibration.

    Args:
        windows_or_corpus: ``CalibrationCorpus`` or ``Sequence[Window]``.
        latents: Optional pre-encoded FP32 teacher latents from ``ThetaModel.encode``
            (either a ``Tensor`` of shape ``(N, 2048, latent_dim)`` or a sequence of
            ``N`` tensors of shape ``(2048, latent_dim)``). When ``None``, samples
            deterministic standard-normal prior latents ``N(0, I)`` for quick tests.
        latent_dim: Latent channel dimension when sampling from the prior (default 128).
        prior_seed: Deterministic seed used only when ``latents is None``.
        batch_size: Mini-batch size.
        max_windows: Optional cap on total windows yielded.
        device: Optional target device.
        dtype: Optional target floating dtype for ``tokens``, ``latents``, and ``signals``.
        shuffle: Whether to shuffle window order deterministically.
        seed: Deterministic seed for shuffling.
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")

    windows, meta = _unpack_windows_and_meta(windows_or_corpus)
    n_total = len(windows)

    stacked_latents: torch.Tensor
    if latents is None:
        gen = torch.Generator(device="cpu").manual_seed(prior_seed)
        seq_len = windows[0].tokens.shape[0] if windows else WINDOW_SIZE
        stacked_latents = torch.randn(
            (n_total, seq_len, latent_dim), generator=gen, dtype=torch.float32
        )
    elif torch.is_tensor(latents):
        stacked_latents = latents
    else:
        stacked_latents = torch.stack(list(latents), dim=0)

    if stacked_latents.ndim != 3 or stacked_latents.shape[0] != n_total:
        raise ValueError(
            f"latents must have shape ({n_total}, {WINDOW_SIZE}, {latent_dim}), "
            f"got {tuple(stacked_latents.shape)}"
        )

    indices = _ordered_indices(
        n_total, max_windows=max_windows, shuffle=shuffle, seed=seed
    )

    for start in range(0, len(indices), batch_size):
        chunk = indices[start : start + batch_size]
        batch_windows = [windows[i] for i in chunk]
        batch_latents = torch.stack([stacked_latents[i] for i in chunk], dim=0)
        batch = CalibrationBatch(
            tokens=torch.stack([w.tokens for w in batch_windows], dim=0),
            mask=torch.stack([w.mask for w in batch_windows], dim=0),
            pos=torch.stack([w.pos for w in batch_windows], dim=0),
            signals={
                "lape": torch.stack([w.signals["lape"] for w in batch_windows], dim=0),
                "description": torch.stack(
                    [w.signals["description"].clone() for w in batch_windows], dim=0
                ),
            },
            latents=batch_latents,
            window_indices=list(chunk),
            source_ids=[str(meta[i].get("source_id", "unknown")) for i in chunk],
            families=[str(meta[i].get("family", "unknown")) for i in chunk],
        )
        if device is not None or dtype is not None:
            batch = batch.to(device=device if device is not None else "cpu", dtype=dtype)
        yield batch


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build or verify the leak-free Theta Weight-Space Calibration Corpus (CPU-only)."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_CALIBRATION_OUTPUT,
        help=f"Output .pt path (default: {DEFAULT_CALIBRATION_OUTPUT})",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Output manifest.json path (default: sibling manifest.json next to --output)",
    )
    parser.add_argument(
        "--max-windows",
        type=int,
        default=128,
        help="Total target Theta windows across all calibration sources (default: 128)",
    )
    parser.add_argument(
        "--max-windows-per-model",
        type=int,
        default=16,
        help="Maximum windows extracted per source model (default: 16)",
    )
    parser.add_argument(
        "--conditioned-fraction",
        type=float,
        default=0.25,
        help="Fraction of windows with synthetic unit-norm description signals (default: 0.25)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic seed (default: 42)",
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Do not download HF checkpoints that are not already in the local HF cache.",
    )
    parser.add_argument(
        "--synthetic-only",
        action="store_true",
        help="Build a fast synthetic-only corpus (useful for smoke tests).",
    )
    parser.add_argument(
        "--strict-sources",
        action="store_true",
        help="Fail immediately if any catalog source cannot be loaded.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Only verify an existing --output and --manifest on disk.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.verify_only:
        manifest = verify_manifest(args.output, args.manifest)
        print(
            f"Verified {args.output}: {manifest['total_windows']} windows across "
            f"{manifest['num_sources']} sources, families={manifest['family_window_counts']}, "
            f"sha256={manifest['corpus_sha256'][:16]}..."
        )
        return 0

    sources = list(get_default_catalog())
    if args.synthetic_only:
        sources = [s for s in sources if s.family == "synthetic_small"]

    corpus = build_calibration_corpus(
        sources=sources,
        total_windows=args.max_windows,
        max_windows_per_model=args.max_windows_per_model,
        conditioned_description_fraction=args.conditioned_fraction,
        seed=args.seed,
        local_files_only=args.local_files_only,
        strict_sources=args.strict_sources,
        show_progress=True,
    )
    out_path, manifest_path = save_calibration_corpus(
        corpus,
        output_path=args.output,
        manifest_path=args.manifest,
    )
    verified = verify_manifest(out_path, manifest_path)
    print(
        f"Saved calibration corpus to {out_path} ({verified['corpus_size_bytes'] / (1024 ** 2):.1f} MiB) "
        f"and manifest to {manifest_path}"
    )
    print(
        f"Windows: {verified['total_windows']} | Families: {verified['family_window_counts']} | "
        f"Conditioned desc: {verified['conditioned_description_windows']} | "
        f"Leakage check passed: {verified['leakage_check']['passed']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
