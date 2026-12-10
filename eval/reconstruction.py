"""Official 7-network reconstruction, refinement, and embedding-preservation suite for Theta.

Reproduces Weight Space Labs' official Blog §5.2–§5.3, ``notebooks/refine.ipynb``, and
``notebooks/embed.ipynb`` directly against any ``WeightSpacePipeline`` loaded with
unmodified ``WeightSpacePipeline.from_pretrained(...)`` (optionally accelerated with
``theta_kernels``).

Evaluated networks (strictly held out from all quantization calibration):
1. ``resnet18_cifar10``  — unseen ``weightspacelabs/eval-zoo-resnet18-cifar10`` (model_00/epoch_025)
2. ``resnet18_cifar100`` — unseen ``weightspacelabs/eval-zoo-resnet18-cifar100`` (model_00/epoch_060)
3. ``vit_s_cifar10``     — unseen ``weightspacelabs/eval-zoo-vit-cifar10`` (model_00/epoch_100)
4. ``resnet18_imagenet`` — ``torchvision.models.resnet18(weights="IMAGENET1K_V1")``
5. ``resnet50_imagenet`` — ``torchvision.models.resnet50(weights="IMAGENET1K_V1")``
6. ``vit_s_imagenet``    — ``WinKawaks/vit-small-patch16-224`` (mapped bijectively to
                           canonical ``vit.encoder.layer.*`` LAPE keys on transformers>=5)
7. ``gpt2_lm1b``         — unseen ``weightspacelabs/eval-zoo-gpt2-lm1b`` (model_00/step_10000)
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import re
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Note: keep USE_HUB_KERNELS unset globally so transformers' FineGrainedFP8 can load
# kernels-community/finegrained-fp8 on SM89+ GPUs; ViT eval sets use_kernels=False locally.

import numpy as np
import pyarrow.parquet as pq
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file, save_file
from theta import EncodedModel, WeightSpacePipeline
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import ResNet18_Weights, ResNet50_Weights, resnet18, resnet50
from transformers import AutoTokenizer, GPT2Config, GPT2LMHeadModel, ViTForImageClassification

EVAL_NETWORK_NAMES: tuple[str, ...] = (
    "resnet18_cifar10",
    "resnet18_cifar100",
    "vit_s_cifar10",
    "resnet18_imagenet",
    "resnet50_imagenet",
    "vit_s_imagenet",
    "gpt2_lm1b",
)

VISION_NETWORK_NAMES: tuple[str, ...] = EVAL_NETWORK_NAMES[:6]

# Published official FP32 reference numbers from Weight Space Labs' Theta release
# (https://weightspacelabs.ai/theta/ and weightspacelabs/theta-{3B,1B,200M} READMEs).
OFFICIAL_BLOG_RESULTS: dict[str, dict[str, Any]] = {
    "original": {
        "resnet18_cifar10": 86.3,
        "resnet18_cifar100": 69.6,
        "vit_s_cifar10": 85.1,
        "resnet18_imagenet": 69.7,
        "resnet50_imagenet": 76.3,
        "vit_s_imagenet": 79.4,
        "vision_avg": 77.7,
        "gpt2_lm1b": 4.75,
    },
    "theta-3B": {
        "step0": {
            "resnet18_cifar10": 83.0,
            "resnet18_cifar100": 60.3,
            "vit_s_cifar10": 73.3,
            "resnet18_imagenet": 52.3,
            "resnet50_imagenet": 60.4,
            "vit_s_imagenet": 0.8,
            "vision_avg": 55.0,
            "gpt2_lm1b": 6.49,
        },
        "refined": {
            "resnet18_cifar10": 84.4,
            "resnet18_cifar100": 65.4,
            "vit_s_cifar10": 81.8,
            "resnet18_imagenet": 62.4,
            "resnet50_imagenet": 67.4,
            "vit_s_imagenet": 30.6,
            "vision_avg": 65.3,
            "gpt2_lm1b": 5.75,
        },
    },
    "theta-1B": {
        "step0": {
            "resnet18_cifar10": 82.0,
            "resnet18_cifar100": 58.2,
            "vit_s_cifar10": 64.1,
            "resnet18_imagenet": 45.8,
            "resnet50_imagenet": 35.8,
            "vit_s_imagenet": 0.3,
            "vision_avg": 47.7,
            "gpt2_lm1b": 7.55,
        },
        "refined": {
            "resnet18_cifar10": 82.7,
            "resnet18_cifar100": 65.9,
            "vit_s_cifar10": 74.7,
            "resnet18_imagenet": 54.1,
            "resnet50_imagenet": 52.7,
            "vit_s_imagenet": 0.6,
            "vision_avg": 55.1,
            "gpt2_lm1b": 6.21,
        },
    },
    "theta-200M": {
        "step0": {
            "resnet18_cifar10": 79.0,
            "resnet18_cifar100": 59.1,
            "vit_s_cifar10": 39.2,
            "resnet18_imagenet": 34.0,
            "resnet50_imagenet": 16.2,
            "vit_s_imagenet": 0.1,
            "vision_avg": 37.9,
            "gpt2_lm1b": 7.69,
        },
        "refined": {
            "resnet18_cifar10": 80.6,
            "resnet18_cifar100": 63.2,
            "vit_s_cifar10": 60.9,
            "resnet18_imagenet": 42.6,
            "resnet50_imagenet": 19.9,
            "vit_s_imagenet": 0.1,
            "vision_avg": 44.6,
            "gpt2_lm1b": 6.28,
        },
    },
}

# Exact transformers>=5 <-> transformers 4.x (Theta LAPEStore) ViT key mapping.
_V5_TO_V4_LAYER_RE = re.compile(r"^vit\.layers\.(\d+)\.(.+)$")
_V4_TO_V5_LAYER_RE = re.compile(r"^vit\.encoder\.layer\.(\d+)\.(.+)$")

_V5_SUBKEY_TO_V4: dict[str, str] = {
    "attention.q_proj.weight": "attention.attention.query.weight",
    "attention.q_proj.bias": "attention.attention.query.bias",
    "attention.k_proj.weight": "attention.attention.key.weight",
    "attention.k_proj.bias": "attention.attention.key.bias",
    "attention.v_proj.weight": "attention.attention.value.weight",
    "attention.v_proj.bias": "attention.attention.value.bias",
    "attention.o_proj.weight": "attention.output.dense.weight",
    "attention.o_proj.bias": "attention.output.dense.bias",
    "mlp.fc1.weight": "intermediate.dense.weight",
    "mlp.fc1.bias": "intermediate.dense.bias",
    "mlp.fc2.weight": "output.dense.weight",
    "mlp.fc2.bias": "output.dense.bias",
    "layernorm_before.weight": "layernorm_before.weight",
    "layernorm_before.bias": "layernorm_before.bias",
    "layernorm_after.weight": "layernorm_after.weight",
    "layernorm_after.bias": "layernorm_after.bias",
}
_V4_SUBKEY_TO_V5: dict[str, str] = {v: k for k, v in _V5_SUBKEY_TO_V4.items()}

# Canonical transformers 4.x ViTLayer parameter registration order (matches Theta training).
_V4_LAYER_KEY_ORDER: tuple[str, ...] = (
    "attention.attention.query.weight",
    "attention.attention.query.bias",
    "attention.attention.key.weight",
    "attention.attention.key.bias",
    "attention.attention.value.weight",
    "attention.attention.value.bias",
    "attention.output.dense.weight",
    "attention.output.dense.bias",
    "intermediate.dense.weight",
    "intermediate.dense.bias",
    "output.dense.weight",
    "output.dense.bias",
    "layernorm_before.weight",
    "layernorm_before.bias",
    "layernorm_after.weight",
    "layernorm_after.bias",
)


def to_theta_vit_key(key: str) -> str:
    """Map a Hugging Face ``ViTForImageClassification`` key to Theta's ``vit.encoder.layer.*`` key.

    Idempotent on keys that already use the ``transformers 4.x`` naming convention.
    """
    match = _V5_TO_V4_LAYER_RE.match(key)
    if match is None:
        return key
    layer_idx, suffix = match.groups()
    mapped = _V5_SUBKEY_TO_V4.get(suffix)
    if mapped is None:
        return key
    return f"vit.encoder.layer.{layer_idx}.{mapped}"


def from_theta_vit_key(key: str) -> str:
    """Map a Theta ``vit.encoder.layer.*`` key back to ``transformers >= 5`` ``vit.layers.*`` key."""
    match = _V4_TO_V5_LAYER_RE.match(key)
    if match is None:
        return key
    layer_idx, suffix = match.groups()
    mapped = _V4_SUBKEY_TO_V5.get(suffix)
    if mapped is None:
        return key
    return f"vit.layers.{layer_idx}.{mapped}"


def _canonical_vit_order_key(theta_key: str) -> tuple[int, int, int, str]:
    """Sort key matching ``transformers 4.x`` ``ViTForImageClassification.state_dict()`` order."""
    if theta_key == "vit.embeddings.cls_token":
        return (0, 0, 0, theta_key)
    if theta_key == "vit.embeddings.position_embeddings":
        return (0, 0, 1, theta_key)
    if theta_key == "vit.embeddings.patch_embeddings.projection.weight":
        return (0, 0, 2, theta_key)
    if theta_key == "vit.embeddings.patch_embeddings.projection.bias":
        return (0, 0, 3, theta_key)
    match = _V4_TO_V5_LAYER_RE.match(theta_key)
    if match is not None:
        layer_idx = int(match.group(1))
        suffix = match.group(2)
        sub_idx = _V4_LAYER_KEY_ORDER.index(suffix) if suffix in _V4_LAYER_KEY_ORDER else 99
        return (1, layer_idx, sub_idx, theta_key)
    if theta_key == "vit.layernorm.weight":
        return (2, 0, 0, theta_key)
    if theta_key == "vit.layernorm.bias":
        return (2, 0, 1, theta_key)
    if theta_key == "classifier.weight":
        return (3, 0, 0, theta_key)
    if theta_key == "classifier.bias":
        return (3, 0, 1, theta_key)
    return (4, 0, 0, theta_key)


class ThetaStateDictAdapter(nn.Module):
    """Thin ``nn.Module`` adapter exposing canonical Theta LAPE keys for ``WeightSpacePipeline.encode``.

    Used for ``WinKawaks/vit-small-patch16-224`` under ``transformers >= 5.0``, where
    ``ViTForImageClassification`` renames ``vit.encoder.layer.*`` to ``vit.layers.*`` while
    Theta's bundled ``LAPEStore`` indexes ``vit.encoder.layer.*`` (200/200 hits vs 8/200).
    """

    def __init__(self, wrapped: nn.Module, key_to_theta: Any = None) -> None:
        super().__init__()
        self._wrapped = wrapped
        self._key_to_theta = key_to_theta or (lambda k: k)
        raw_sd = wrapped.state_dict()
        theta_to_orig: dict[str, str] = {}
        mapped_items: list[tuple[str, torch.Tensor]] = []
        for orig_k, tensor in raw_sd.items():
            theta_k = self._key_to_theta(orig_k)
            theta_to_orig[theta_k] = orig_k
            mapped_items.append((theta_k, tensor))
        if key_to_theta is to_theta_vit_key:
            mapped_items.sort(key=lambda kv: _canonical_vit_order_key(kv[0]))
        self._theta_to_orig = theta_to_orig
        self._canonical_keys = [k for k, _ in mapped_items]

    def state_dict(self, *args: Any, **kwargs: Any) -> OrderedDict[str, torch.Tensor]:  # type: ignore[override]
        raw_sd = self._wrapped.state_dict()
        return OrderedDict(
            (theta_k, raw_sd[self._theta_to_orig[theta_k]]) for theta_k in self._canonical_keys
        )

    def to_wrapped_state_dict(self, theta_sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {self._theta_to_orig[k]: v for k, v in theta_sd.items() if k in self._theta_to_orig}


@dataclass(frozen=True)
class EvalNetworkSpec:
    name: str
    display_name: str
    task_type: str  # "classification" or "lm"
    metric_name: str  # "top1_acc" or "nll_nats"
    has_batchnorm: bool
    dataset_name: str
    unseen: bool


EVAL_NETWORK_SPECS: dict[str, EvalNetworkSpec] = {
    "resnet18_cifar10": EvalNetworkSpec(
        name="resnet18_cifar10",
        display_name="ResNet-18, CIFAR-10 (unseen)",
        task_type="classification",
        metric_name="top1_acc",
        has_batchnorm=True,
        dataset_name="cifar10",
        unseen=True,
    ),
    "resnet18_cifar100": EvalNetworkSpec(
        name="resnet18_cifar100",
        display_name="ResNet-18, CIFAR-100 (unseen)",
        task_type="classification",
        metric_name="top1_acc",
        has_batchnorm=True,
        dataset_name="cifar100",
        unseen=True,
    ),
    "vit_s_cifar10": EvalNetworkSpec(
        name="vit_s_cifar10",
        display_name="ViT-S, CIFAR-10 (unseen)",
        task_type="classification",
        metric_name="top1_acc",
        has_batchnorm=False,
        dataset_name="cifar10",
        unseen=True,
    ),
    "resnet18_imagenet": EvalNetworkSpec(
        name="resnet18_imagenet",
        display_name="ResNet-18, ImageNet",
        task_type="classification",
        metric_name="top1_acc",
        has_batchnorm=True,
        dataset_name="imagenet1k",
        unseen=False,
    ),
    "resnet50_imagenet": EvalNetworkSpec(
        name="resnet50_imagenet",
        display_name="ResNet-50, ImageNet",
        task_type="classification",
        metric_name="top1_acc",
        has_batchnorm=True,
        dataset_name="imagenet1k",
        unseen=False,
    ),
    "vit_s_imagenet": EvalNetworkSpec(
        name="vit_s_imagenet",
        display_name="ViT-S, ImageNet",
        task_type="classification",
        metric_name="top1_acc",
        has_batchnorm=False,
        dataset_name="imagenet1k_vit",
        unseen=False,
    ),
    "gpt2_lm1b": EvalNetworkSpec(
        name="gpt2_lm1b",
        display_name="GPT-2 (6L×128), LM1B (unseen)",
        task_type="lm",
        metric_name="nll_nats",
        has_batchnorm=False,
        dataset_name="lm1b",
        unseen=True,
    ),
}


def _hf_download_cached_first(
    repo_id: str,
    filename: str,
    *,
    repo_type: str | None = None,
    revision: str | None = None,
) -> Path:
    """Resolve a Hugging Face Hub file from local cache first, falling back to Hub download."""
    try:
        return Path(
            hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                repo_type=repo_type,
                revision=revision,
                local_files_only=True,
            )
        )
    except Exception:
        return Path(
            hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                repo_type=repo_type,
                revision=revision,
                local_files_only=False,
            )
        )


def _make_cifar_resnet18(num_classes: int) -> nn.Module:
    """Exact CIFAR ResNet-18 architecture from ``weightspacelabs/eval-zoo-resnet18-cifar*/model.py``."""
    model = resnet18(weights=None, num_classes=num_classes)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    return model


def _make_eval_gpt2() -> GPT2LMHeadModel:
    """Exact 6L×128 GPT-2 architecture from ``weightspacelabs/eval-zoo-gpt2-lm1b``."""
    cfg = GPT2Config(
        vocab_size=50257,
        n_positions=1024,
        n_embd=128,
        n_layer=6,
        n_head=4,
        tie_word_embeddings=True,
    )
    return GPT2LMHeadModel(cfg)


def load_eval_network(name: str) -> tuple[nn.Module, ThetaStateDictAdapter | None]:
    """Load one of the 7 official evaluation networks on CPU in ``eval()`` mode.

    Returns ``(model, adapter)``, where ``adapter`` is a ``ThetaStateDictAdapter`` when
    canonical Theta LAPE key remapping is needed (currently ``vit_s_imagenet`` on
    ``transformers >= 5``), or ``None`` when ``model`` can be passed directly to
    ``WeightSpacePipeline.encode(model)``.
    """
    if name == "resnet18_cifar10":
        model = _make_cifar_resnet18(num_classes=10)
        ckpt = _hf_download_cached_first(
            "weightspacelabs/eval-zoo-resnet18-cifar10",
            "models/model_00/epoch_025.safetensors",
            repo_type="dataset",
        )
        model.load_state_dict(load_file(str(ckpt)), strict=True)
        return model.eval(), None

    if name == "resnet18_cifar100":
        model = _make_cifar_resnet18(num_classes=100)
        ckpt = _hf_download_cached_first(
            "weightspacelabs/eval-zoo-resnet18-cifar100",
            "models/model_00/epoch_060.safetensors",
            repo_type="dataset",
        )
        model.load_state_dict(load_file(str(ckpt)), strict=True)
        return model.eval(), None

    if name == "vit_s_cifar10":
        model = timm.create_model(
            "vit_small_patch16_224",
            img_size=32,
            patch_size=4,
            num_classes=10,
            drop_rate=0.0,
            drop_path_rate=0.1,
        )
        ckpt = _hf_download_cached_first(
            "weightspacelabs/eval-zoo-vit-cifar10",
            "models/model_00/epoch_100.safetensors",
            repo_type="dataset",
        )
        model.load_state_dict(load_file(str(ckpt)), strict=True)
        return model.eval(), None

    if name == "resnet18_imagenet":
        model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        return model.eval(), None

    if name == "resnet50_imagenet":
        model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
        return model.eval(), None

    if name == "vit_s_imagenet":
        try:
            model = ViTForImageClassification.from_pretrained(
                "WinKawaks/vit-small-patch16-224",
                local_files_only=True,
                use_kernels=False,
            )
        except Exception:
            model = ViTForImageClassification.from_pretrained(
                "WinKawaks/vit-small-patch16-224",
                use_kernels=False,
            )
        model = model.eval()
        adapter = ThetaStateDictAdapter(model, key_to_theta=to_theta_vit_key)
        return model, adapter

    if name == "gpt2_lm1b":
        model = _make_eval_gpt2()
        ckpt = _hf_download_cached_first(
            "weightspacelabs/eval-zoo-gpt2-lm1b",
            "models/model_00/step_10000.safetensors",
            repo_type="dataset",
        )
        sd = {k: v.float() for k, v in load_file(str(ckpt)).items()}
        model.load_state_dict(sd, strict=False)
        model.tie_weights()
        return model.eval(), None

    raise ValueError(f"Unknown eval network {name!r}; expected one of {EVAL_NETWORK_NAMES}")


class _HFImageDataset(Dataset):
    def __init__(
        self,
        hf_ds: Any,
        image_col: str,
        label_col: str,
        transform: Any,
        indices: list[int] | None = None,
    ) -> None:
        self.hf_ds = hf_ds
        self.image_col = image_col
        self.label_col = label_col
        self.transform = transform
        self.indices = indices

    def __len__(self) -> int:
        return len(self.indices) if self.indices is not None else len(self.hf_ds)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        real_idx = self.indices[idx] if self.indices is not None else idx
        row = self.hf_ds[real_idx]
        img = row[self.image_col].convert("RGB")
        return self.transform(img), int(row[self.label_col])


def _get_vision_transforms(dataset_name: str) -> Any:
    if dataset_name == "cifar10":
        return transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
            ]
        )
    if dataset_name == "cifar100":
        return transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
            ]
        )
    if dataset_name == "imagenet1k":
        return transforms.Compose(
            [
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
            ]
        )
    if dataset_name == "imagenet1k_vit":
        # Matches WinKawaks/vit-small-patch16-224 preprocessor_config.json (79.4% official top-1).
        return transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
            ]
        )
    raise ValueError(f"Unknown vision dataset {dataset_name!r}")


def _build_vision_loaders(
    dataset_name: str,
    *,
    eval_batch_size: int = 256,
    bn_samples: int = 512,
    seed: int = 0,
    max_imagenet_samples: int | None = None,
    num_workers: int = 4,
    cache: dict[str, Any] | None = None,
) -> tuple[DataLoader, DataLoader | None]:
    """Build deterministic test and optional unlabeled BN-recalibration loaders from HF cache."""
    tf = _get_vision_transforms(dataset_name)
    cache = cache if cache is not None else {}

    def _get_hf(repo: str, split: str) -> Any:
        key = (repo, split)
        if key not in cache:
            cache[key] = load_dataset(repo, split=split)
        return cache[key]

    if dataset_name == "cifar10":
        test_hf = _get_hf("uoft-cs/cifar10", "test")
        train_hf = _get_hf("uoft-cs/cifar10", "train")
        img_col, lbl_col = "img", "label"
        needs_bn = True
    elif dataset_name == "cifar100":
        test_hf = _get_hf("uoft-cs/cifar100", "test")
        train_hf = _get_hf("uoft-cs/cifar100", "train")
        img_col, lbl_col = "img", "fine_label"
        needs_bn = True
    elif dataset_name in ("imagenet1k", "imagenet1k_vit"):
        test_hf = _get_hf("ILSVRC/imagenet-1k", "validation")
        train_hf = _get_hf("ILSVRC/imagenet-1k", "train") if dataset_name == "imagenet1k" else None
        img_col, lbl_col = "image", "label"
        needs_bn = dataset_name == "imagenet1k"
    else:
        raise ValueError(f"Unsupported vision dataset {dataset_name!r}")

    test_indices: list[int] | None = None
    if dataset_name in ("imagenet1k", "imagenet1k_vit") and max_imagenet_samples is not None:
        rng = np.random.default_rng(seed)
        n = min(max_imagenet_samples, len(test_hf))
        test_indices = sorted(rng.choice(len(test_hf), size=n, replace=False).tolist())

    test_ds = _HFImageDataset(test_hf, img_col, lbl_col, tf, indices=test_indices)
    test_loader = DataLoader(
        test_ds,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
    )

    bn_loader: DataLoader | None = None
    if needs_bn and train_hf is not None and bn_samples > 0:
        rng = np.random.default_rng(seed)
        n_bn = min(bn_samples, len(train_hf))
        bn_indices = rng.choice(len(train_hf), size=n_bn, replace=False).tolist()
        bn_ds = _HFImageDataset(train_hf, img_col, lbl_col, tf, indices=bn_indices)
        bn_loader = DataLoader(
            bn_ds,
            batch_size=min(128, n_bn),
            shuffle=False,
            num_workers=num_workers,
            pin_memory=False,
        )

    return test_loader, bn_loader


def _load_lm1b_test_blocks(
    *,
    block_size: int = 1024,
    max_blocks: int | None = 256,
) -> torch.Tensor:
    """Load and tokenize LM1B test split from cached parquet into contiguous 1024-token blocks."""
    parquet_path = _hf_download_cached_first(
        "billion-word-benchmark/lm1b",
        "plain_text/test/0000.parquet",
        repo_type="dataset",
        revision="refs/convert/parquet",
    )
    table = pq.read_table(str(parquet_path), columns=["text"])
    texts = table["text"].to_pylist()
    try:
        tokenizer = AutoTokenizer.from_pretrained("gpt2", local_files_only=True)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained("gpt2")

    target_tokens = (max_blocks * block_size) if max_blocks is not None else None
    token_buf: list[int] = []
    chunk_size = 1000
    for start in range(0, len(texts), chunk_size):
        batch_texts = texts[start : start + chunk_size]
        encoded = tokenizer(batch_texts, add_special_tokens=False, truncation=False)["input_ids"]
        for ids in encoded:
            token_buf.extend(ids)
        if target_tokens is not None and len(token_buf) >= target_tokens:
            break

    n_blocks = len(token_buf) // block_size
    if max_blocks is not None:
        n_blocks = min(n_blocks, max_blocks)
    arr = np.asarray(token_buf[: n_blocks * block_size], dtype=np.int64).reshape(n_blocks, block_size)
    return torch.from_numpy(arr)


@torch.no_grad()
def recalibrate_batchnorm(model: nn.Module, bn_loader: DataLoader, device: torch.device) -> None:
    """Exact cumulative-average BatchNorm recalibration on unlabeled training batches."""
    bn_layers = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    if not bn_layers:
        return
    model.to(device).eval()
    saved_momenta: list[float | None] = []
    for bn in bn_layers:
        saved_momenta.append(bn.momentum)
        bn.reset_running_stats()
        bn.momentum = None  # cumulative moving average
        bn.train()
    for images, _ in bn_loader:
        model(images.to(device, non_blocking=False))
    for bn, mom in zip(bn_layers, saved_momenta, strict=True):
        bn.momentum = mom
        bn.eval()
    model.eval()


@torch.no_grad()
def evaluate_classification_top1(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    """Return top-1 classification accuracy in percent."""
    model.to(device).eval()
    correct = 0
    total = 0
    for images, labels in loader:
        images = images.to(device, non_blocking=False)
        labels = labels.to(device, non_blocking=False)
        out = model(images)
        logits = out.logits if hasattr(out, "logits") else out
        correct += int((logits.argmax(dim=-1) == labels).sum().item())
        total += int(labels.numel())
    return 100.0 * correct / max(total, 1)


@torch.no_grad()
def evaluate_lm_nll(
    model: nn.Module,
    blocks: torch.Tensor,
    device: torch.device,
    *,
    batch_size: int = 8,
) -> float:
    """Return mean next-token cross-entropy loss (NLL in nats) over 1024-token blocks."""
    model.to(device).eval()
    total_loss = 0.0
    total_tokens = 0
    for start in range(0, blocks.shape[0], batch_size):
        batch = blocks[start : start + batch_size].to(device)
        logits = model(input_ids=batch).logits
        shift_logits = logits[:, :-1, :].contiguous().float()
        shift_labels = batch[:, 1:].contiguous()
        loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            reduction="sum",
        )
        total_loss += float(loss.item())
        total_tokens += int(shift_labels.numel())
    return total_loss / max(total_tokens, 1)


def compute_weight_metrics(
    orig_sd: dict[str, torch.Tensor],
    recon_sd: dict[str, torch.Tensor],
) -> dict[str, float]:
    """Compute global weight R² and relative L2 reconstruction error over floating tensors."""
    sum_sq_err = 0.0
    sum_sq_orig = 0.0
    sum_orig = 0.0
    n_elems = 0
    for k, orig in orig_sd.items():
        if not (torch.is_tensor(orig) and orig.is_floating_point() and orig.numel()):
            continue
        rec = recon_sd[k].detach().float().cpu()
        o = orig.detach().float().cpu()
        diff = rec - o
        sum_sq_err += float((diff * diff).sum().item())
        sum_sq_orig += float((o * o).sum().item())
        sum_orig += float(o.sum().item())
        n_elems += int(o.numel())
    mean_orig = sum_orig / max(n_elems, 1)
    # Var(orig) * N = sum(o^2) - N * mean^2
    ss_tot = max(sum_sq_orig - n_elems * (mean_orig * mean_orig), 1e-12)
    r2 = 1.0 - (sum_sq_err / ss_tot)
    rel_l2 = math.sqrt(sum_sq_err) / max(math.sqrt(sum_sq_orig), 1e-12)
    return {
        "weight_r2": float(r2),
        "weight_rel_l2": float(rel_l2),
        "num_float_params": int(n_elems),
    }


def compute_pooled_embedding(
    encoded: EncodedModel,
    windows: list[Any],
) -> tuple[torch.Tensor, int]:
    """Compute the official 128-d pooled model embedding (matching ``notebooks/embed.ipynb``)."""
    valid_masks = [window.mask.any(dim=-1) for window in windows]
    chunks = [
        z[keep.to(z.device)].float().cpu()
        for z, keep in zip(encoded.latents, valid_masks, strict=True)
    ]
    cat = torch.cat(chunks, dim=0)
    return cat.mean(dim=0), int(cat.shape[0])


def compute_embedding_preservation(
    embedding: torch.Tensor,
    reference_embedding: torch.Tensor,
) -> dict[str, float]:
    """Compare a 128-d pooled model embedding against its FP32 reference."""
    e = embedding.detach().float().view(-1)
    r = reference_embedding.detach().float().view(-1)
    cos = float(F.cosine_similarity(e.unsqueeze(0), r.unsqueeze(0)).item())
    rel_l2 = float((e - r).norm().item() / max(r.norm().item(), 1e-12))
    return {
        "embedding_cosine_sim_128d": cos,
        "embedding_rel_l2_vs_fp32": rel_l2,
    }


def _set_stage_devices(pipeline: WeightSpacePipeline, stage: str, device: torch.device) -> None:
    """Optionally offload encoder to CPU during decode/refine (and vice versa) for 12-24 GB GPUs."""
    ae = pipeline.model.autoencoder
    cpu = torch.device("cpu")
    if stage == "encode":
        ae.decoder.to(cpu)
        if "decoder" in ae.signal_modules:
            ae.signal_modules["decoder"].to(cpu)
        ae.encoder.to(device)
        if "encoder" in ae.signal_modules:
            ae.signal_modules["encoder"].to(device)
        if ae.sampler is not None:
            ae.sampler.to(device)
        ae.conditioning_dropout.to(device)
    elif stage == "decode":
        # Offload encoder's heavy transformer + position_embedding (>99.8% of encoder params)
        # while keeping encoder.input_layer (~3 MB, first param of autoencoder) on ``device``
        # so upstream ``ThetaAutoEncoder.batch_decode``'s ``next(self.parameters()).device``
        # resolves to ``device`` cleanly without modifying wsl-theta.
        ae.encoder.to(cpu)
        if hasattr(ae.encoder, "input_layer"):
            ae.encoder.input_layer.to(device)
        if "encoder" in ae.signal_modules:
            ae.signal_modules["encoder"].to(cpu)
        if ae.sampler is not None:
            ae.sampler.to(cpu)
        ae.decoder.to(device)
        if "decoder" in ae.signal_modules:
            ae.signal_modules["decoder"].to(device)
        ae.conditioning_dropout.to(device)
    if device.type == "cuda":
        torch.cuda.empty_cache()


def refine_latents(
    pipeline: WeightSpacePipeline,
    encoded: EncodedModel,
    windows: list[Any],
    *,
    device: torch.device,
    refine_steps: int = 10,
    refine_lr: float = 0.05,
    batch_size: int = 8,
) -> tuple[EncodedModel, float, float]:
    """Run Weight Space Labs' official ``refine.ipynb`` latent refinement through the frozen decoder."""
    if refine_steps <= 0:
        return encoded, float("nan"), float("nan")

    pipeline.model.requires_grad_(False)
    use_amp = bool(pipeline.config.get("use_amp", False))
    amp_dtype = getattr(torch, pipeline.config.get("amp_dtype", "bfloat16"))

    refined_latents: list[torch.Tensor] = []
    start_errors: list[float] = []
    end_errors: list[float] = []

    for start in range(0, len(windows), batch_size):
        batch = windows[start : start + batch_size]
        tokens = torch.stack([w.tokens for w in batch]).float()
        mask = torch.stack([w.mask for w in batch])
        positions = torch.stack([w.pos for w in batch])
        signals = {
            sig_name: torch.stack([w.signals[sig_name] for w in batch])
            for sig_name in batch[0].signals
        }
        denom = ((tokens ** 2) * mask).sum((1, 2)).clamp_min(1e-12)

        z = (
            torch.stack([lat.float() for lat in encoded.latents[start : start + batch_size]])
            .to(device)
            .requires_grad_(True)
        )
        optimizer = torch.optim.Adam([z], lr=refine_lr)

        first_err = 0.0
        last_err = 0.0
        for step_idx in range(refine_steps):
            with torch.autocast(device.type, enabled=use_amp, dtype=amp_dtype):
                decoded_tokens = pipeline.model.decode(
                    z, positions, batch_size=len(batch), signals=signals
                )
            decoded_f32 = decoded_tokens.float()
            errors = ((decoded_f32 - tokens) ** 2 * mask).sum((1, 2)) / denom
            loss = errors.sum()
            err_val = float(errors.mean().item())
            if step_idx == 0:
                first_err = err_val
            last_err = err_val
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

        start_errors.append(first_err)
        end_errors.append(last_err)
        refined_latents.extend(z.detach().cpu().unbind(0))

    return (
        EncodedModel(latents=refined_latents, state_dict=encoded.state_dict),
        float(np.mean(start_errors)),
        float(np.mean(end_errors)),
    )


def _maybe_apply_theta_kernels(pipeline: WeightSpacePipeline, use_theta_kernels: bool) -> bool:
    """Optionally accelerate ``pipeline`` in-place with ``theta_kernels.accelerate_theta``."""
    if not use_theta_kernels:
        return False
    import importlib

    for mod_name in ("theta_kernels", "theta_kernels.accelerate", "hf_release.theta_kernels.accelerate"):
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        for fn_name in ("accelerate_theta", "patch_pipeline", "accelerate_pipeline"):
            fn = getattr(mod, fn_name, None)
            if callable(fn):
                fn(pipeline)
                return True
    raise RuntimeError(
        "theta_kernels was requested via use_theta_kernels=True, but accelerate_theta "
        "could not be imported from theta_kernels."
    )


def evaluate_reconstruction_suite(
    pipeline: WeightSpacePipeline,
    *,
    device: str | torch.device = "cuda",
    networks: tuple[str, ...] = EVAL_NETWORK_NAMES,
    batch_size: int = 8,
    refine_batch_size: int = 8,
    refine_steps: int = 10,
    refine_lr: float = 0.05,
    bn_recalib_samples: int = 512,
    eval_batch_size: int = 256,
    max_imagenet_samples: int | None = None,
    max_lm1b_blocks: int | None = 256,
    offload_encoder: bool = False,
    use_theta_kernels: bool = False,
    reference_embeddings_path: str | Path | None = None,
    save_embeddings_path: str | Path | None = None,
    seed: int = 0,
    checkpoint_id: str = "",
    backbone: str = "",
    variant: str = "",
) -> dict[str, Any]:
    """Run the 7-network official reconstruction, 10-step refinement, and embedding-preservation eval."""
    dev = torch.device(device)
    t_suite_start = time.perf_counter()

    if not offload_encoder:
        pipeline.to(dev)
    pipeline.model.eval()
    pipeline.model.requires_grad_(False)
    kernels_applied = _maybe_apply_theta_kernels(pipeline, use_theta_kernels)

    ref_embeddings: dict[str, torch.Tensor] = {}
    if reference_embeddings_path is not None and Path(reference_embeddings_path).is_file():
        ref_embeddings = load_file(str(reference_embeddings_path))

    collected_embeddings: dict[str, torch.Tensor] = {}
    hf_ds_cache: dict[str, Any] = {}
    lm1b_blocks: torch.Tensor | None = None
    per_network: dict[str, dict[str, Any]] = {}
    suite_peak_vram_gib = 0.0

    total_nets = len(networks)
    for idx, net_name in enumerate(networks, start=1):
        spec = EVAL_NETWORK_SPECS[net_name]
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)

        model, adapter = load_eval_network(net_name)
        encode_target: nn.Module = adapter if adapter is not None else model
        orig_theta_sd = {k: v.detach().cpu().clone() for k, v in encode_target.state_dict().items()}

        # Build dataset loaders once per dataset
        t_eval_s = 0.0
        if spec.task_type == "classification":
            test_loader, bn_loader = _build_vision_loaders(
                spec.dataset_name,
                eval_batch_size=eval_batch_size,
                bn_samples=bn_recalib_samples if spec.has_batchnorm else 0,
                seed=seed,
                max_imagenet_samples=max_imagenet_samples,
                cache=hf_ds_cache,
            )
            t0 = time.perf_counter()
            orig_metric = evaluate_classification_top1(model, test_loader, dev)
            t_eval_s += time.perf_counter() - t0
            model.cpu()
        else:
            if lm1b_blocks is None:
                lm1b_blocks = _load_lm1b_test_blocks(max_blocks=max_lm1b_blocks)
            bn_loader = None
            t0 = time.perf_counter()
            orig_metric = evaluate_lm_nll(model, lm1b_blocks, dev)
            t_eval_s += time.perf_counter() - t0
            model.cpu()

        # 1. Encode
        if offload_encoder:
            _set_stage_devices(pipeline, "encode", dev)
        t0 = time.perf_counter()
        encoded = pipeline.encode(encode_target, batch_size=batch_size)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        encode_time_s = time.perf_counter() - t0

        windows = pipeline.prepare_state(encoded.state_dict)
        pooled_emb, num_valid_tokens = compute_pooled_embedding(encoded, windows)
        collected_embeddings[net_name] = pooled_emb

        # 2. Step-0 Decode
        if offload_encoder:
            _set_stage_devices(pipeline, "decode", dev)
        t0 = time.perf_counter()
        decoded_step0 = pipeline.decode(encoded, batch_size=batch_size)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        decode_step0_time_s = time.perf_counter() - t0

        step0_w_metrics = compute_weight_metrics(orig_theta_sd, decoded_step0.state_dict)

        def _eval_reconstructed(recon_theta_sd: dict[str, torch.Tensor]) -> float:
            nonlocal t_eval_s
            recon_model = copy.deepcopy(model)
            load_sd = (
                adapter.to_wrapped_state_dict(recon_theta_sd)
                if adapter is not None
                else recon_theta_sd
            )
            recon_model.load_state_dict(load_sd, strict=True)
            t_e = time.perf_counter()
            if spec.task_type == "classification":
                if spec.has_batchnorm and bn_loader is not None:
                    recalibrate_batchnorm(recon_model, bn_loader, dev)
                val = evaluate_classification_top1(recon_model, test_loader, dev)
            else:
                val = evaluate_lm_nll(recon_model, lm1b_blocks, dev)
            t_eval_s += time.perf_counter() - t_e
            del recon_model
            return val

        step0_metric = _eval_reconstructed(decoded_step0.state_dict)

        # 3. Latent Refinement + Refined Decode
        t0 = time.perf_counter()
        refined_encoded, refine_loss_start, refine_loss_end = refine_latents(
            pipeline,
            encoded,
            windows,
            device=dev,
            refine_steps=refine_steps,
            refine_lr=refine_lr,
            batch_size=refine_batch_size,
        )
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        refine_time_s = time.perf_counter() - t0

        t0 = time.perf_counter()
        decoded_refined = pipeline.decode(refined_encoded, batch_size=batch_size)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        decode_refined_time_s = time.perf_counter() - t0

        refined_w_metrics = compute_weight_metrics(orig_theta_sd, decoded_refined.state_dict)
        refined_metric = _eval_reconstructed(decoded_refined.state_dict)

        net_peak_vram_gib = (
            float(torch.cuda.max_memory_allocated(dev) / (1024 ** 3))
            if dev.type == "cuda"
            else 0.0
        )
        suite_peak_vram_gib = max(suite_peak_vram_gib, net_peak_vram_gib)

        net_result: dict[str, Any] = {
            "display_name": spec.display_name,
            "task_type": spec.task_type,
            "metric_name": spec.metric_name,
            "unseen": spec.unseen,
            "num_windows": len(windows),
            "num_valid_tokens": num_valid_tokens,
            "num_float_params": step0_w_metrics["num_float_params"],
            "original_metric": round(orig_metric, 4),
            "step0_metric": round(step0_metric, 4),
            "refined_metric": round(refined_metric, 4),
            "step0_weight_r2": round(step0_w_metrics["weight_r2"], 6),
            "step0_weight_rel_l2": round(step0_w_metrics["weight_rel_l2"], 6),
            "refined_weight_r2": round(refined_w_metrics["weight_r2"], 6),
            "refined_weight_rel_l2": round(refined_w_metrics["weight_rel_l2"], 6),
            "refine_loss_start": round(refine_loss_start, 6) if not math.isnan(refine_loss_start) else None,
            "refine_loss_end": round(refine_loss_end, 6) if not math.isnan(refine_loss_end) else None,
            "encode_time_s": round(encode_time_s, 3),
            "decode_step0_time_s": round(decode_step0_time_s, 3),
            "refine_time_s": round(refine_time_s, 3),
            "decode_refined_time_s": round(decode_refined_time_s, 3),
            "eval_time_s": round(t_eval_s, 3),
            "peak_vram_gib": round(net_peak_vram_gib, 3),
        }
        if net_name in ref_embeddings:
            emb_metrics = compute_embedding_preservation(pooled_emb, ref_embeddings[net_name])
            net_result["embedding_cosine_sim_128d"] = round(emb_metrics["embedding_cosine_sim_128d"], 6)
            net_result["embedding_rel_l2_vs_fp32"] = round(emb_metrics["embedding_rel_l2_vs_fp32"], 6)

        per_network[net_name] = net_result
        print(f"progress {idx}/{total_nets} {net_name}", flush=True)

        del model, adapter, encoded, decoded_step0, refined_encoded, decoded_refined, windows
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    if save_embeddings_path is not None:
        out_emb = Path(save_embeddings_path)
        out_emb.parent.mkdir(parents=True, exist_ok=True)
        save_file({k: v.contiguous().float() for k, v in collected_embeddings.items()}, str(out_emb))

    vision_present = [n for n in VISION_NETWORK_NAMES if n in per_network]
    cos_vals = [
        per_network[n]["embedding_cosine_sim_128d"]
        for n in networks
        if "embedding_cosine_sim_128d" in per_network[n]
    ]
    summary: dict[str, Any] = {
        "vision_networks_evaluated": len(vision_present),
        "vision_avg_original_top1": (
            round(float(np.mean([per_network[n]["original_metric"] for n in vision_present])), 4)
            if vision_present
            else None
        ),
        "vision_avg_step0_top1": (
            round(float(np.mean([per_network[n]["step0_metric"] for n in vision_present])), 4)
            if vision_present
            else None
        ),
        "vision_avg_refined_top1": (
            round(float(np.mean([per_network[n]["refined_metric"] for n in vision_present])), 4)
            if vision_present
            else None
        ),
        "gpt2_lm1b_original_nll": (
            per_network["gpt2_lm1b"]["original_metric"] if "gpt2_lm1b" in per_network else None
        ),
        "gpt2_lm1b_step0_nll": (
            per_network["gpt2_lm1b"]["step0_metric"] if "gpt2_lm1b" in per_network else None
        ),
        "gpt2_lm1b_refined_nll": (
            per_network["gpt2_lm1b"]["refined_metric"] if "gpt2_lm1b" in per_network else None
        ),
        "mean_embedding_cosine_sim_128d": (
            round(float(np.mean(cos_vals)), 6) if cos_vals else None
        ),
        "min_embedding_cosine_sim_128d": (
            round(float(np.min(cos_vals)), 6) if cos_vals else None
        ),
        "peak_vram_gib": round(suite_peak_vram_gib, 3),
        "total_wall_time_s": round(time.perf_counter() - t_suite_start, 2),
    }

    import theta
    import transformers

    return {
        "schema_version": "theta-hf-eval-v1",
        "metadata": {
            "checkpoint": checkpoint_id,
            "backbone": backbone,
            "variant": variant,
            "device": str(dev),
            "gpu_name": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
            "theta_version": getattr(theta, "__version__", "unknown"),
            "use_theta_kernels": kernels_applied,
            "offload_encoder": offload_encoder,
            "batch_size": batch_size,
            "refine_batch_size": refine_batch_size,
            "refine_steps": refine_steps,
            "refine_lr": refine_lr,
            "bn_recalib_samples": bn_recalib_samples,
            "max_imagenet_samples": max_imagenet_samples,
            "max_lm1b_blocks": max_lm1b_blocks,
            "seed": seed,
        },
        "summary": summary,
        "networks": per_network,
    }


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run the official 7-network Theta reconstruction & refinement evaluation."
    )
    p.add_argument("--checkpoint", required=True, help="Local path or HF Hub repo ID for WeightSpacePipeline.")
    p.add_argument("--out", required=True, help="Output path for structured JSON results (result.json).")
    p.add_argument("--backbone", default="", help="Backbone label (e.g. theta-3B, theta-1B, theta-200M).")
    p.add_argument("--variant", default="", help="Variant label (e.g. fp8, int8-w8a8, w4a16-autoround, nvfp4, bf16).")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--networks", nargs="+", default=list(EVAL_NETWORK_NAMES), choices=list(EVAL_NETWORK_NAMES))
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--refine-batch-size", type=int, default=8)
    p.add_argument("--refine-steps", type=int, default=10)
    p.add_argument("--refine-lr", type=float, default=0.05)
    p.add_argument("--bn-samples", type=int, default=512)
    p.add_argument("--eval-batch-size", type=int, default=256)
    p.add_argument("--max-imagenet-samples", type=int, default=None)
    p.add_argument("--max-lm1b-blocks", type=int, default=256)
    p.add_argument("--offload-encoder", action="store_true")
    p.add_argument("--use-amp", action="store_true")
    p.add_argument("--amp-dtype", default="bfloat16", choices=("bfloat16", "float16"))
    p.add_argument("--torch-dtype", default=None, choices=("float32", "bfloat16", "float16"))
    p.add_argument("--use-theta-kernels", action="store_true")
    p.add_argument("--reference-embeddings", default=None, help="Path to FP32 reference embeddings .safetensors.")
    p.add_argument("--save-embeddings", default=None, help="Path to save 128-d pooled embeddings .safetensors.")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    load_kwargs: dict[str, Any] = {"use_amp": args.use_amp, "amp_dtype": args.amp_dtype}
    if args.torch_dtype is not None:
        load_kwargs["torch_dtype"] = getattr(torch, args.torch_dtype)
    pipeline = WeightSpacePipeline.from_pretrained(args.checkpoint, **load_kwargs)
    result = evaluate_reconstruction_suite(
        pipeline,
        device=args.device,
        networks=tuple(args.networks),
        batch_size=args.batch_size,
        refine_batch_size=args.refine_batch_size,
        refine_steps=args.refine_steps,
        refine_lr=args.refine_lr,
        bn_recalib_samples=args.bn_samples,
        eval_batch_size=args.eval_batch_size,
        max_imagenet_samples=args.max_imagenet_samples,
        max_lm1b_blocks=args.max_lm1b_blocks,
        offload_encoder=args.offload_encoder,
        use_theta_kernels=args.use_theta_kernels,
        reference_embeddings_path=args.reference_embeddings,
        save_embeddings_path=args.save_embeddings,
        seed=args.seed,
        checkpoint_id=args.checkpoint,
        backbone=args.backbone,
        variant=args.variant,
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
