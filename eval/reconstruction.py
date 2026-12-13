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
6. ``vit_s_imagenet``    — ``timm.create_model("vit_small_patch16_224.augreg_in1k", pretrained=True)``
                           (exact ``notebooks/refine.ipynb`` checkpoint, 152/152 direct LAPE hits)
7. ``gpt2_lm1b``         — unseen ``weightspacelabs/eval-zoo-gpt2-lm1b`` (model_00/step_10000;
                           76 unique tensors / 7.75M params with tied ``lm_head.weight`` deduplicated)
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
from theta import DecodedModel, EncodedModel, WeightSpacePipeline
from theta.windowing import Window, to_state_dict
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

    Supports:
    - Key remapping (e.g. ``WinKawaks/vit-small-patch16-224`` under ``transformers >= 5.0``).
    - Tied-weight deduplication via ``drop_keys`` + ``tie_map`` (e.g. ``GPT2LMHeadModel``, where
      ``lm_head.weight`` aliases ``transformer.wte.weight`` and must not be encoded twice).
    """

    def __init__(
        self,
        wrapped: nn.Module,
        key_to_theta: Any = None,
        *,
        drop_keys: tuple[str, ...] = (),
        tie_map: dict[str, str] | None = None,
    ) -> None:
        super().__init__()
        self._wrapped = wrapped
        self._key_to_theta = key_to_theta or (lambda k: k)
        self._drop_keys = frozenset(drop_keys)
        self._tie_map = dict(tie_map) if tie_map else {}
        raw_sd = wrapped.state_dict()
        theta_to_orig: dict[str, str] = {}
        mapped_items: list[tuple[str, torch.Tensor]] = []
        for orig_k, tensor in raw_sd.items():
            if orig_k in self._drop_keys:
                continue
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
        out = {self._theta_to_orig[k]: v for k, v in theta_sd.items() if k in self._theta_to_orig}
        for dst_key, src_key in self._tie_map.items():
            if src_key in out:
                out[dst_key] = out[src_key]
        return out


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
        # Exact Weight Space Labs notebooks/refine.ipynb checkpoint (152/152 direct LAPE hits,
        # 79.4% original top-1 -> ~30.6% after 10-step theta-3B refinement).
        model = timm.create_model("vit_small_patch16_224.augreg_in1k", pretrained=True).eval()
        return model, None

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
        model = model.eval()
        # Deduplicate tied lm_head.weight so Theta encodes the exact 76 unique tensors (7.75M params)
        # stored in eval-zoo-gpt2-lm1b rather than encoding the embedding table twice (14.19M params).
        adapter = ThetaStateDictAdapter(
            model,
            drop_keys=("lm_head.weight",),
            tie_map={"lm_head.weight": "transformer.wte.weight"},
        )
        return model, adapter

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
        # Exact timm transform for vit_small_patch16_224.augreg_in1k (matches notebooks/refine.ipynb).
        vit_meta = timm.create_model("vit_small_patch16_224.augreg_in1k", pretrained=False)
        return timm.data.create_transform(**timm.data.resolve_data_config(vit_meta.pretrained_cfg))
    raise ValueError(f"Unknown vision dataset {dataset_name!r}")


def _vision_transform_key(dataset_name: str) -> tuple[Any, ...]:
    """Canonical key identifying the exact preprocessing transform for loader reuse."""
    if dataset_name == "cifar10":
        return ("cifar10", "to_tensor", (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
    if dataset_name == "cifar100":
        return ("cifar100", "to_tensor", (0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
    if dataset_name == "imagenet1k":
        return ("imagenet1k", "resize256_crop224", (0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    if dataset_name == "imagenet1k_vit":
        return ("imagenet1k_vit", "timm_augreg_in1k_224")
    raise ValueError(f"Unknown vision dataset {dataset_name!r}")


def _shutdown_loader_cache(loader_cache: dict[Any, Any]) -> None:
    """Cleanly shut down persistent DataLoader worker pools cached across a suite run."""
    for loader in loader_cache.values():
        it = getattr(loader, "_iterator", None)
        if it is not None:
            shutdown = getattr(it, "_shutdown_workers", None)
            if callable(shutdown):
                try:
                    shutdown()
                except Exception:
                    pass
            try:
                loader._iterator = None
            except Exception:
                pass
    loader_cache.clear()


def _build_vision_loaders(
    dataset_name: str,
    *,
    eval_batch_size: int = 256,
    bn_samples: int = 512,
    seed: int = 0,
    max_imagenet_samples: int | None = None,
    num_workers: int | None = None,
    device: str | torch.device | None = None,
    cache: dict[Any, Any] | None = None,
    loader_cache: dict[Any, Any] | None = None,
) -> tuple[DataLoader, DataLoader | None]:
    """Build deterministic test and optional unlabeled BN-recalibration loaders from HF cache."""
    tf = _get_vision_transforms(dataset_name)
    tf_key = _vision_transform_key(dataset_name)
    cache = cache if cache is not None else {}

    is_cuda = device is not None and torch.device(device).type == "cuda"
    if num_workers is None:
        base_workers = min(8, os.cpu_count() or 4) if is_cuda else 0
    else:
        base_workers = int(num_workers)

    def _make_loader(ds: Dataset, bs: int) -> DataLoader:
        eff_workers = (
            min(base_workers, max(1, math.ceil(len(ds) / max(bs, 1))))
            if base_workers > 0
            else 0
        )
        kwargs: dict[str, Any] = {
            "batch_size": bs,
            "shuffle": False,
            "num_workers": eff_workers,
            "pin_memory": False,
        }
        if eff_workers > 0:
            kwargs["persistent_workers"] = True
            kwargs["prefetch_factor"] = 2
        return DataLoader(ds, **kwargs)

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

    test_key = (
        "test_loader",
        dataset_name,
        tf_key,
        eval_batch_size,
        max_imagenet_samples,
        seed,
        is_cuda,
        base_workers,
    )
    if loader_cache is not None and test_key in loader_cache:
        test_loader = loader_cache[test_key]
    else:
        test_indices: list[int] | None = None
        if dataset_name in ("imagenet1k", "imagenet1k_vit") and max_imagenet_samples is not None:
            rng = np.random.default_rng(seed)
            n = min(max_imagenet_samples, len(test_hf))
            test_indices = sorted(rng.choice(len(test_hf), size=n, replace=False).tolist())
        test_ds = _HFImageDataset(test_hf, img_col, lbl_col, tf, indices=test_indices)
        test_loader = _make_loader(test_ds, eval_batch_size)
        if loader_cache is not None:
            loader_cache[test_key] = test_loader

    bn_loader: DataLoader | None = None
    if needs_bn and train_hf is not None and bn_samples > 0:
        bn_key = (
            "bn_loader",
            dataset_name,
            tf_key,
            bn_samples,
            seed,
            is_cuda,
            base_workers,
        )
        if loader_cache is not None and bn_key in loader_cache:
            bn_loader = loader_cache[bn_key]
        else:
            rng = np.random.default_rng(seed)
            n_bn = min(bn_samples, len(train_hf))
            bn_indices = rng.choice(len(train_hf), size=n_bn, replace=False).tolist()
            bn_ds = _HFImageDataset(train_hf, img_col, lbl_col, tf, indices=bn_indices)
            bn_loader = _make_loader(bn_ds, min(128, n_bn))
            if loader_cache is not None:
                loader_cache[bn_key] = bn_loader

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
    non_blocking = device.type == "cuda"
    for images, _ in bn_loader:
        model(images.to(device, non_blocking=non_blocking))
    for bn, mom in zip(bn_layers, saved_momenta, strict=True):
        bn.momentum = mom
        bn.eval()
    model.eval()


@torch.no_grad()
def evaluate_classification_top1(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    """Return top-1 classification accuracy in percent."""
    model.to(device).eval()
    non_blocking = device.type == "cuda"
    correct_t = torch.zeros((), dtype=torch.long, device=device)
    total = 0
    for images, labels in loader:
        images = images.to(device, non_blocking=non_blocking)
        labels = labels.to(device, non_blocking=non_blocking)
        out = model(images)
        logits = out.logits if hasattr(out, "logits") else out
        correct_t += (logits.argmax(dim=-1) == labels).sum()
        total += int(labels.numel())
    return 100.0 * int(correct_t.item()) / max(total, 1)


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
    non_blocking = device.type == "cuda"
    total_loss_t = torch.zeros((), dtype=torch.float64, device=device)
    total_tokens = 0
    for start in range(0, blocks.shape[0], batch_size):
        batch = blocks[start : start + batch_size].to(device, non_blocking=non_blocking)
        logits = model(input_ids=batch).logits
        shift_logits = logits[:, :-1, :].contiguous().float()
        shift_labels = batch[:, 1:].contiguous()
        loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            reduction="sum",
        )
        total_loss_t += loss.to(torch.float64)
        total_tokens += int(shift_labels.numel())
    return float(total_loss_t.item()) / max(total_tokens, 1)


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


def _prepare_side_conditions(
    autoencoder: nn.Module,
    signals: dict[str, torch.Tensor],
    side: str,
    bs: int,
    dtype: torch.dtype,
) -> dict[str, list[torch.Tensor]]:
    """Precompute constant encoder/decoder conditioning tensors with AdaLN broadcast deduplication."""
    with torch.no_grad():
        sig_names = (
            set(autoencoder._signal_names(side))
            if hasattr(autoencoder, "_signal_names")
            else set(signals.keys())
        )
        side_signals = {k: v.to(dtype=dtype) for k, v in signals.items() if k in sig_names}
        prepared = autoencoder._prepare_signals(side_signals, side, bs)
        conds: dict[str, list[torch.Tensor]] = {}
        for k, v in autoencoder._conditions(side, prepared).items():
            if k == "adaln":
                deduped = []
                for t in v:
                    td = t.detach()
                    if td.ndim == 3 and td.shape[1] > 1 and (
                        td.stride(1) == 0 or torch.equal(td[:, :1, :].expand_as(td), td)
                    ):
                        td = td[:, :1, :].contiguous()
                    deduped.append(td)
                conds[k] = deduped
            else:
                conds[k] = [t.detach() for t in v]
        return conds


def _encode_windows_fast(
    pipeline: WeightSpacePipeline,
    windows: list[Any],
    state_dict: dict[str, torch.Tensor],
    *,
    device: torch.device,
    batch_size: int = 8,
    use_cuda_graph: bool = True,
    graph_cache: dict[Any, Any] | None = None,
) -> EncodedModel:
    """Encode pre-prepared ``windows`` using suite-cached ``GraphedThetaEncoder`` with eager fallback."""
    if not windows:
        return EncodedModel(latents=[], state_dict=state_dict)

    autoencoder = getattr(pipeline.model, "autoencoder", None)
    try:
        from theta_kernels.accelerate import GraphedThetaEncoder
    except Exception:
        GraphedThetaEncoder = None  # type: ignore[assignment]

    if (
        autoencoder is not None
        and device.type == "cuda"
        and use_cuda_graph
        and GraphedThetaEncoder is not None
    ):
        owns_cache = graph_cache is None
        active_cache: dict[Any, Any] = {} if graph_cache is None else graph_cache
        enc_dtype = (
            autoencoder.encoder.output_layer.weight.dtype
            if hasattr(autoencoder.encoder, "output_layer")
            else getattr(torch, pipeline.config.get("amp_dtype", "bfloat16"))
        )
        num_full_batches = len(windows) // max(batch_size, 1)
        latents: list[torch.Tensor] = []
        graphed_ok = True

        with torch.inference_mode():
            for start in range(0, len(windows), batch_size):
                batch = windows[start : start + batch_size]
                cur_bs = len(batch)
                seq_len = int(batch[0].tokens.shape[0])
                full_key = ("encoder", batch_size, seq_len)
                pad_to_full = (
                    0 < cur_bs < batch_size
                    and (full_key in active_cache or num_full_batches >= 1 or not owns_cache)
                )
                eff_batch = (
                    list(batch) + [batch[-1]] * (batch_size - cur_bs)
                    if pad_to_full
                    else batch
                )
                eff_bs = len(eff_batch)
                enc_key = ("encoder", eff_bs, seq_len)

                tok_b = torch.stack([w.tokens.to(dtype=enc_dtype) for w in eff_batch]).to(device)
                pos_b = torch.stack([w.pos for w in eff_batch]).to(device)
                sig_b = {
                    sig_name: torch.stack([w.signals[sig_name] for w in eff_batch]).to(
                        device=device, dtype=enc_dtype
                    )
                    for sig_name in eff_batch[0].signals
                }
                conds = _prepare_side_conditions(autoencoder, sig_b, "encoder", eff_bs, enc_dtype)

                runner = active_cache.get(enc_key)
                ephemeral = False
                if runner is not None:
                    try:
                        runner.update_conditions(pos_b, conds)
                    except Exception:
                        runner = None
                if runner is None:
                    try:
                        runner = GraphedThetaEncoder(
                            autoencoder.encoder,
                            tok_b,
                            pos_b,
                            conds,
                            sampler=autoencoder.sampler,
                        )
                        if eff_bs == batch_size:
                            active_cache[enc_key] = runner
                        else:
                            ephemeral = True
                    except Exception:
                        runner = None
                if runner is None:
                    graphed_ok = False
                    break

                z_b = runner(tok_b)
                latents.extend(z_b[:cur_bs].detach().cpu().unbind(0))
                if ephemeral:
                    del runner

        if owns_cache and active_cache:
            active_cache.clear()
            torch.cuda.empty_cache()
        if graphed_ok:
            return EncodedModel(latents=latents, state_dict=state_dict)

    use_amp = bool(pipeline.config.get("use_amp", False))
    amp_dtype = getattr(torch, pipeline.config.get("amp_dtype", "bfloat16"))
    with torch.inference_mode():
        with torch.autocast(device.type, enabled=use_amp, dtype=amp_dtype):
            latents = pipeline.model.encode(
                [w.tokens for w in windows],
                [w.pos for w in windows],
                signals=[w.signals for w in windows],
                batch_size=batch_size,
            )
    return EncodedModel(latents=latents, state_dict=state_dict)


def _decode_windows_fast(
    pipeline: WeightSpacePipeline,
    encoded: EncodedModel,
    windows: list[Any],
    *,
    device: torch.device,
    batch_size: int = 8,
    use_cuda_graph: bool = True,
    graph_cache: dict[Any, Any] | None = None,
) -> DecodedModel:
    """Decode ``encoded`` using pre-prepared ``windows`` and suite-cached ``GraphedThetaDecoder``."""
    if not windows:
        return DecodedModel(state_dict=dict(encoded.state_dict))

    autoencoder = getattr(pipeline.model, "autoencoder", None)
    try:
        from theta_kernels.accelerate import GraphedThetaDecoder
    except Exception:
        GraphedThetaDecoder = None  # type: ignore[assignment]

    if (
        autoencoder is not None
        and device.type == "cuda"
        and use_cuda_graph
        and GraphedThetaDecoder is not None
    ):
        owns_cache = graph_cache is None
        active_cache: dict[Any, Any] = {} if graph_cache is None else graph_cache
        dec_dtype = (
            autoencoder.decoder.output_layer.weight.dtype
            if hasattr(autoencoder.decoder, "output_layer")
            else getattr(torch, pipeline.config.get("amp_dtype", "bfloat16"))
        )
        num_full_batches = len(windows) // max(batch_size, 1)
        decoded_chunks: list[torch.Tensor] = []
        graphed_ok = True

        with torch.no_grad():
            for start in range(0, len(windows), batch_size):
                batch = windows[start : start + batch_size]
                cur_bs = len(batch)
                lat_slice = list(encoded.latents[start : start + cur_bs])
                seq_len = int(lat_slice[0].shape[0])
                full_key = (batch_size, seq_len)
                pad_to_full = (
                    0 < cur_bs < batch_size
                    and (full_key in active_cache or num_full_batches >= 1 or not owns_cache)
                )
                if pad_to_full:
                    pad_n = batch_size - cur_bs
                    eff_batch = list(batch) + [batch[-1]] * pad_n
                    eff_lats = lat_slice + [lat_slice[-1]] * pad_n
                else:
                    eff_batch = batch
                    eff_lats = lat_slice
                eff_bs = len(eff_batch)
                dec_key = (eff_bs, seq_len)

                z_b = torch.stack([lat.to(dtype=dec_dtype) for lat in eff_lats]).to(device)
                pos_b = torch.stack([w.pos for w in eff_batch]).to(device)
                sig_b = {
                    sig_name: torch.stack([w.signals[sig_name] for w in eff_batch]).to(
                        device=device, dtype=dec_dtype
                    )
                    for sig_name in eff_batch[0].signals
                }
                conds = _prepare_side_conditions(autoencoder, sig_b, "decoder", eff_bs, dec_dtype)

                runner = active_cache.get(dec_key)
                ephemeral = False
                if runner is not None:
                    try:
                        runner.update_conditions(pos_b, conds)
                    except Exception:
                        runner = None
                if runner is None:
                    try:
                        runner = GraphedThetaDecoder(
                            autoencoder.decoder,
                            z_b,
                            pos_b,
                            conds,
                            capture_inf=True,
                        )
                        if eff_bs == batch_size:
                            active_cache[dec_key] = runner
                        else:
                            ephemeral = True
                    except Exception:
                        runner = None
                if runner is None:
                    graphed_ok = False
                    break

                out_b = runner(z_b)
                decoded_chunks.append(out_b[:cur_bs].detach().cpu())
                if ephemeral:
                    del runner

        if owns_cache and active_cache:
            active_cache.clear()
            torch.cuda.empty_cache()
        if graphed_ok:
            decoded = torch.cat(decoded_chunks, dim=0)
            return DecodedModel(
                state_dict=to_state_dict(
                    [
                        Window(tokens=val, mask=w.mask, pos=w.pos)
                        for val, w in zip(decoded, windows, strict=True)
                    ],
                    encoded.state_dict,
                    pipeline.tokenizer,
                )
            )

    use_amp = bool(pipeline.config.get("use_amp", False))
    amp_dtype = getattr(torch, pipeline.config.get("amp_dtype", "bfloat16"))
    with torch.inference_mode():
        with torch.autocast(device.type, enabled=use_amp, dtype=amp_dtype):
            decoded = pipeline.model.decode(
                torch.stack(encoded.latents),
                torch.stack([w.pos for w in windows]),
                signals={
                    name: torch.stack([w.signals[name] for w in windows])
                    for name in windows[0].signals
                },
                batch_size=batch_size,
            )
    return DecodedModel(
        state_dict=to_state_dict(
            [
                Window(tokens=val, mask=w.mask, pos=w.pos)
                for val, w in zip(decoded, windows, strict=True)
            ],
            encoded.state_dict,
            pipeline.tokenizer,
        )
    )


def refine_latents(
    pipeline: WeightSpacePipeline,
    encoded: EncodedModel,
    windows: list[Any],
    *,
    device: torch.device,
    refine_steps: int = 10,
    refine_lr: float = 0.05,
    batch_size: int = 8,
    use_cuda_graph: bool = True,
    graph_cache: dict[Any, Any] | None = None,
) -> tuple[EncodedModel, float, float]:
    """Run Weight Space Labs' official ``refine.ipynb`` latent refinement through the frozen decoder.

    Keeps tokens, masks, positions, signals, loss, and optimizer entirely on ``device``
    (eliminating ``batch_decode``'s per-step GPU->CPU->GPU bounce and redundant AdaLN/pos_emb
    recomputation) while preserving identical float32 relative-L2 loss math.

    v4 upgrades:
    - Full-step ``GraphedThetaRefiner`` (when available) cached across batches & networks,
      with fallback to ``GraphedThetaDecoder`` + ``fused_rel_mse_loss_grad`` and eager decode.
    - Bit-exact remainder-batch padding (``cur_bs < batch_size`` with ``mask[cur_bs:] = 0``)
      to reuse the already-captured ``batch_size`` CUDA Graph with zero remainder autotuning.
    """
    if refine_steps <= 0:
        return encoded, float("nan"), float("nan")

    pipeline.model.requires_grad_(False)
    use_amp = bool(pipeline.config.get("use_amp", False))
    amp_dtype = getattr(torch, pipeline.config.get("amp_dtype", "bfloat16"))
    autoencoder = getattr(pipeline.model, "autoencoder", None)
    dec_dtype = (
        autoencoder.decoder.output_layer.weight.dtype
        if autoencoder is not None and hasattr(autoencoder.decoder, "output_layer")
        else amp_dtype
    )

    refined_latents: list[torch.Tensor] = []
    start_errors: list[float] = []
    end_errors: list[float] = []

    # Cache CUDA-graphed decoder & refiner per (B, T) shape across batches (and optionally across networks!)
    try:
        from theta_kernels.accelerate import GraphedThetaDecoder
        from theta_kernels.v3_ops import fused_rel_mse_loss_grad
    except Exception:
        GraphedThetaDecoder = None  # type: ignore[assignment]
        fused_rel_mse_loss_grad = None  # type: ignore[assignment]

    try:
        from theta_kernels.accelerate import GraphedThetaRefiner
    except Exception:
        GraphedThetaRefiner = None  # type: ignore[assignment]

    owns_cache = graph_cache is None
    active_cache: dict[Any, Any] = {} if graph_cache is None else graph_cache
    num_full_batches = len(windows) // max(batch_size, 1)

    for start in range(0, len(windows), batch_size):
        batch = windows[start : start + batch_size]
        cur_bs = len(batch)
        lat_slice = [lat.float() for lat in encoded.latents[start : start + cur_bs]]
        seq_len = int(lat_slice[0].shape[0])

        full_shape_key = (batch_size, seq_len)
        pad_to_full = (
            use_cuda_graph
            and device.type == "cuda"
            and autoencoder is not None
            and GraphedThetaDecoder is not None
            and refine_steps >= 2
            and 0 < cur_bs < batch_size
            and (full_shape_key in active_cache or num_full_batches >= 1 or not owns_cache)
        )

        tokens_unpadded = torch.stack([w.tokens for w in batch]).float()
        mask_unpadded = torch.stack([w.mask for w in batch])
        denom_unpadded = ((tokens_unpadded ** 2) * mask_unpadded).sum((1, 2)).clamp_min(1e-12)

        if pad_to_full:
            pad_n = batch_size - cur_bs
            eff_batch = list(batch) + [batch[-1]] * pad_n
            eff_lats = lat_slice + [lat_slice[-1]] * pad_n
            tokens_cpu = torch.cat(
                [tokens_unpadded, tokens_unpadded[-1:].expand(pad_n, -1, -1)], dim=0
            )
            mask_cpu = torch.cat(
                [mask_unpadded, torch.zeros((pad_n, *mask_unpadded.shape[1:]), dtype=mask_unpadded.dtype)],
                dim=0,
            )
            denom_cpu = torch.cat(
                [denom_unpadded, torch.ones((pad_n,), dtype=denom_unpadded.dtype)],
                dim=0,
            )
        else:
            eff_batch = batch
            eff_lats = lat_slice
            tokens_cpu = tokens_unpadded
            mask_cpu = mask_unpadded
            denom_cpu = denom_unpadded

        eff_bs = len(eff_batch)
        tokens = tokens_cpu.to(device)
        mask = mask_cpu.to(device)
        denom = denom_cpu.to(device)
        positions = torch.stack([w.pos for w in eff_batch]).to(device)
        signals = {
            sig_name: torch.stack([w.signals[sig_name] for w in eff_batch]).to(device)
            for sig_name in eff_batch[0].signals
        }
        z_init = torch.stack(eff_lats).to(device)

        # Precompute constant decoder conditions once per batch (exact; positions & signals are frozen)
        direct_decoder = None
        graphed_runner = None
        graphed_refiner = None
        ephemeral_graph = False
        ephemeral_refiner = False
        if autoencoder is not None:
            conds = _prepare_side_conditions(autoencoder, signals, "decoder", eff_bs, dec_dtype)
            shape_key = (eff_bs, seq_len)
            refiner_key = ("refiner", eff_bs, seq_len, float(refine_lr))
            allow_graph = (
                use_cuda_graph
                and device.type == "cuda"
                and GraphedThetaDecoder is not None
                and refine_steps >= 2
                and (
                    shape_key in active_cache
                    or refiner_key in active_cache
                    or (eff_bs == batch_size and (num_full_batches >= 1 or not owns_cache))
                    or (refine_steps >= 8 and len(windows) <= batch_size)
                )
            )
            if allow_graph:
                # 1. Try cached GraphedThetaRefiner first
                if GraphedThetaRefiner is not None and refiner_key in active_cache:
                    cached_ref = active_cache[refiner_key]
                    try:
                        cached_ref.update_conditions(positions, conds)
                        graphed_refiner = cached_ref
                    except Exception:
                        graphed_refiner = None

                # 2. Otherwise acquire/update GraphedThetaDecoder and optionally wrap with GraphedThetaRefiner
                if graphed_refiner is None:
                    cached_dec = active_cache.get(shape_key)
                    if cached_dec is not None:
                        try:
                            cached_dec.update_conditions(positions, conds)
                            graphed_runner = cached_dec
                        except Exception:
                            graphed_runner = None
                    if graphed_runner is None:
                        try:
                            want_refiner = GraphedThetaRefiner is not None
                            graphed_runner = GraphedThetaDecoder(
                                autoencoder.decoder,
                                z_init.detach().to(dec_dtype),
                                positions,
                                conds,
                                capture_inf=(not owns_cache),
                                capture_graphs=(not want_refiner),
                            )
                            if eff_bs == batch_size:
                                active_cache[shape_key] = graphed_runner
                            else:
                                ephemeral_graph = True
                        except Exception:
                            graphed_runner = None

                    if graphed_runner is not None and GraphedThetaRefiner is not None:
                        try:
                            graphed_refiner = GraphedThetaRefiner(graphed_runner, lr=refine_lr)
                            if eff_bs == batch_size:
                                active_cache[refiner_key] = graphed_refiner
                            else:
                                ephemeral_refiner = True
                        except Exception:
                            graphed_refiner = None
                            if getattr(graphed_runner, "_g_fwd", None) is None:
                                try:
                                    graphed_runner._capture_graphs()
                                except Exception:
                                    graphed_runner = None

            if graphed_refiner is None and graphed_runner is None:
                # Unpad before falling back to eager direct decoder so we never waste compute on pad rows
                if pad_to_full:
                    tokens = tokens[:cur_bs]
                    mask = mask[:cur_bs]
                    denom = denom[:cur_bs]
                    positions = positions[:cur_bs]
                    signals = {k: v[:cur_bs] for k, v in signals.items()}
                    z_init = z_init[:cur_bs]
                    conds = _prepare_side_conditions(autoencoder, signals, "decoder", cur_bs, dec_dtype)
                direct_decoder = (autoencoder.decoder, conds)

        first_err_t: torch.Tensor | None = None
        last_err_t: torch.Tensor | None = None
        first_err = 0.0
        last_err = 0.0
        refined_batch_latents: list[torch.Tensor] | None = None

        if graphed_refiner is not None:
            try:
                z_ref, f_err, l_err = graphed_refiner.refine(
                    z_init,
                    tokens,
                    mask,
                    denom,
                    steps=refine_steps,
                    valid_bs=cur_bs,
                )
                first_err = float(f_err.item()) if torch.is_tensor(f_err) else float(f_err)
                last_err = float(l_err.item()) if torch.is_tensor(l_err) else float(l_err)
                refined_batch_latents = list(z_ref[:cur_bs].detach().cpu().unbind(0))
            except Exception:
                # Graceful fallback to GraphedThetaDecoder or eager path
                graphed_refiner = None
                if graphed_runner is None:
                    graphed_runner = active_cache.get((eff_bs, seq_len))
                    if graphed_runner is not None:
                        try:
                            graphed_runner.update_conditions(positions, conds)
                        except Exception:
                            graphed_runner = None
                if graphed_runner is None and autoencoder is not None:
                    if pad_to_full:
                        tokens = tokens[:cur_bs]
                        mask = mask[:cur_bs]
                        denom = denom[:cur_bs]
                        positions = positions[:cur_bs]
                        signals = {k: v[:cur_bs] for k, v in signals.items()}
                        z_init = z_init[:cur_bs]
                        conds = _prepare_side_conditions(autoencoder, signals, "decoder", cur_bs, dec_dtype)
                    direct_decoder = (autoencoder.decoder, conds)

        if refined_batch_latents is None:
            z = z_init.detach().clone().requires_grad_(True)
            optimizer = torch.optim.Adam([z], lr=refine_lr, fused=(device.type == "cuda"))

            if graphed_runner is not None and fused_rel_mse_loss_grad is not None:
                # Zero-clone, zero-FP32-temp, zero-sync fused graphed refinement loop!
                z_grad_buf = torch.empty_like(z)
                z.grad = z_grad_buf
                for step_idx in range(refine_steps):
                    decoded_static = graphed_runner.replay_fwd_static(z)
                    rec_err = (step_idx == 0) or (step_idx == refine_steps - 1)
                    _, err_vec = fused_rel_mse_loss_grad(
                        decoded_static,
                        tokens,
                        mask,
                        denom,
                        grad_out=graphed_runner.dout_static,
                        record_err=rec_err,
                    )
                    if step_idx == 0 and err_vec is not None:
                        first_err_t = err_vec
                    if step_idx == refine_steps - 1 and err_vec is not None:
                        last_err_t = err_vec
                    dz_static = graphed_runner.replay_bwd_static()
                    z_grad_buf.copy_(dz_static)
                    optimizer.step()
                first_err = float(first_err_t[:cur_bs].mean().item()) if first_err_t is not None else 0.0
                last_err = float(last_err_t[:cur_bs].mean().item()) if last_err_t is not None else 0.0
            else:
                for step_idx in range(refine_steps):
                    if graphed_runner is not None:
                        decoded_tokens = graphed_runner(z.to(dec_dtype))
                    elif direct_decoder is not None:
                        dec_mod, dec_conds = direct_decoder
                        with torch.autocast(device.type, enabled=use_amp, dtype=amp_dtype):
                            decoded_tokens = dec_mod(z.to(dec_dtype), positions, dec_conds)
                    else:
                        with torch.autocast(device.type, enabled=use_amp, dtype=amp_dtype):
                            decoded_tokens = pipeline.model.decode(
                                z,
                                positions.cpu(),
                                batch_size=z.shape[0],
                                signals={k: v.cpu() for k, v in signals.items()},
                            ).to(device)

                    decoded_f32 = decoded_tokens.float()
                    errors = ((decoded_f32 - tokens) ** 2 * mask).sum((1, 2)) / denom
                    loss = errors.sum()
                    if step_idx == 0:
                        first_err_t = errors[:cur_bs].detach().mean()
                    if step_idx == refine_steps - 1:
                        last_err_t = errors[:cur_bs].detach().mean()
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
                first_err = float(first_err_t.item()) if first_err_t is not None else 0.0
                last_err = float(last_err_t.item()) if last_err_t is not None else 0.0

            refined_batch_latents = list(z[:cur_bs].detach().cpu().unbind(0))

        if ephemeral_refiner and graphed_refiner is not None:
            del graphed_refiner
        if ephemeral_graph and graphed_runner is not None:
            del graphed_runner
        start_errors.append(first_err)
        end_errors.append(last_err)
        refined_latents.extend(refined_batch_latents)

    if owns_cache and active_cache:
        active_cache.clear()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return (
        EncodedModel(latents=refined_latents, state_dict=encoded.state_dict),
        float(np.mean(start_errors)),
        float(np.mean(end_errors)),
    )


def _maybe_apply_theta_kernels(
    pipeline: WeightSpacePipeline,
    use_theta_kernels: bool,
    *,
    kernel_mode: str = "auto",
    backward_mode: str = "auto",
    fp8_repack_per_channel: bool = True,
    fp8_sm89_f16_accum: bool = True,
    attention_mode: str = "auto",
    zero_weight_transpose: bool = False,
    save_fp8_activations: str = "auto",
    activation_checkpointing: bool = False,
    w4_group_size: int = 128,
    low_memory: bool = False,
) -> bool:
    """Optionally accelerate ``pipeline`` in-place with ``theta_kernels.accelerate_theta``."""
    if not use_theta_kernels:
        return False
    import importlib

    for mod_name in ("theta_kernels", "theta_kernels.accelerate", "hf_release.theta_kernels.accelerate"):
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        fn = getattr(mod, "accelerate_theta", None)
        if callable(fn):
            # Resolve "auto" backward_mode to match the model's quantized format
            resolved_bwd = backward_mode
            if resolved_bwd == "auto":
                infer_fn = getattr(mod, "_infer_model_mode", None)
                extract_fn = getattr(mod, "_extract_autoencoder", None)
                if not (callable(infer_fn) and callable(extract_fn)):
                    for acc_mod_name in ("theta_kernels.accelerate", "hf_release.theta_kernels.accelerate"):
                        try:
                            acc_mod = importlib.import_module(acc_mod_name)
                        except ImportError:
                            continue
                        infer_fn = getattr(acc_mod, "_infer_model_mode", None)
                        extract_fn = getattr(acc_mod, "_extract_autoencoder", None)
                        if callable(infer_fn) and callable(extract_fn):
                            break
                if kernel_mode != "auto":
                    inferred = kernel_mode
                elif callable(infer_fn) and callable(extract_fn):
                    inferred = infer_fn(extract_fn(pipeline))
                else:
                    inferred = "bf16"
                resolved_bwd = inferred if inferred in ("int8", "fp8", "w4a8") else "bf16"
            fn(
                pipeline,
                mode=kernel_mode,
                backward_mode=resolved_bwd,
                fuse_ops=True,
                fp8_repack_per_channel=fp8_repack_per_channel,
                fp8_sm89_f16_accum=fp8_sm89_f16_accum,
                attention_mode=attention_mode,
                zero_weight_transpose=zero_weight_transpose,
                save_fp8_activations=save_fp8_activations,
                activation_checkpointing=activation_checkpointing,
                w4_group_size=w4_group_size,
                low_memory=low_memory,
            )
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
    kernel_mode: str = "auto",
    backward_mode: str = "auto",
    fp8_repack_per_channel: bool = True,
    fp8_sm89_f16_accum: bool = True,
    attention_mode: str = "auto",
    use_cuda_graph: bool = True,
    zero_weight_transpose: bool = False,
    save_fp8_activations: str = "auto",
    activation_checkpointing: bool = False,
    w4_group_size: int = 128,
    low_memory: bool = False,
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
    kernels_applied = _maybe_apply_theta_kernels(
        pipeline,
        use_theta_kernels,
        kernel_mode=kernel_mode,
        backward_mode=backward_mode,
        fp8_repack_per_channel=fp8_repack_per_channel,
        fp8_sm89_f16_accum=fp8_sm89_f16_accum,
        attention_mode=attention_mode,
        zero_weight_transpose=zero_weight_transpose,
        save_fp8_activations=save_fp8_activations,
        activation_checkpointing=activation_checkpointing,
        w4_group_size=w4_group_size,
        low_memory=low_memory,
    )
    suite_graph_cache: dict[Any, Any] | None = {} if (use_cuda_graph and not offload_encoder) else None
    ref_embeddings: dict[str, torch.Tensor] = {}
    if reference_embeddings_path is not None and Path(reference_embeddings_path).is_file():
        ref_embeddings = load_file(str(reference_embeddings_path))

    collected_embeddings: dict[str, torch.Tensor] = {}
    hf_ds_cache: dict[Any, Any] = {}
    loader_cache: dict[Any, Any] = {}
    lm1b_blocks: torch.Tensor | None = None
    per_network: dict[str, dict[str, Any]] = {}
    suite_peak_vram_gib = 0.0

    can_fast_window_io = hasattr(pipeline, "prepare_state") and hasattr(pipeline, "tokenizer")
    total_nets = len(networks)
    try:
        for idx, net_name in enumerate(networks, start=1):
            spec = EVAL_NETWORK_SPECS[net_name]
            if dev.type == "cuda":
                torch.cuda.reset_peak_memory_stats(dev)

            model, adapter = load_eval_network(net_name)
            encode_target: nn.Module = adapter if adapter is not None else model
            orig_theta_sd = {k: v.detach().cpu().clone() for k, v in encode_target.state_dict().items()}

            # Build (or reuse cached) dataset loaders once per (dataset_name, transform_key)
            t_eval_s = 0.0
            if spec.task_type == "classification":
                test_loader, bn_loader = _build_vision_loaders(
                    spec.dataset_name,
                    eval_batch_size=eval_batch_size,
                    bn_samples=bn_recalib_samples if spec.has_batchnorm else 0,
                    seed=seed,
                    max_imagenet_samples=max_imagenet_samples,
                    device=dev,
                    cache=hf_ds_cache,
                    loader_cache=loader_cache,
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

            # 1. Single prepare_state() + Encode
            if offload_encoder:
                _set_stage_devices(pipeline, "encode", dev)
            t0 = time.perf_counter()
            if can_fast_window_io:
                windows = pipeline.prepare_state(orig_theta_sd)
                encoded = _encode_windows_fast(
                    pipeline,
                    windows,
                    orig_theta_sd,
                    device=dev,
                    batch_size=batch_size,
                    use_cuda_graph=use_cuda_graph,
                    graph_cache=suite_graph_cache,
                )
            else:
                encoded = pipeline.encode(encode_target, batch_size=batch_size)
                windows = pipeline.prepare_state(encoded.state_dict)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            encode_time_s = time.perf_counter() - t0

            pooled_emb, num_valid_tokens = compute_pooled_embedding(encoded, windows)
            collected_embeddings[net_name] = pooled_emb

            # 2. Step-0 Decode (reuses prepared windows + suite/network decode graph cache)
            if offload_encoder:
                _set_stage_devices(pipeline, "decode", dev)
            net_decode_cache: dict[Any, Any] | None = (
                suite_graph_cache
                if suite_graph_cache is not None
                else ({} if (use_cuda_graph and dev.type == "cuda") else None)
            )
            owns_net_decode_cache = (net_decode_cache is not None) and (net_decode_cache is not suite_graph_cache)

            t0 = time.perf_counter()
            if can_fast_window_io:
                decoded_step0 = _decode_windows_fast(
                    pipeline,
                    encoded,
                    windows,
                    device=dev,
                    batch_size=batch_size,
                    use_cuda_graph=use_cuda_graph,
                    graph_cache=net_decode_cache,
                )
            else:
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
                if hasattr(recon_model, "tie_weights"):
                    recon_model.tie_weights()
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

            # 3. Latent Refinement + Refined Decode (reuses prepared windows + cached decoder/refiner graphs)
            t0 = time.perf_counter()
            refined_encoded, refine_loss_start, refine_loss_end = refine_latents(
                pipeline,
                encoded,
                windows,
                device=dev,
                refine_steps=refine_steps,
                refine_lr=refine_lr,
                batch_size=refine_batch_size,
                use_cuda_graph=use_cuda_graph,
                graph_cache=net_decode_cache,
            )
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            refine_time_s = time.perf_counter() - t0

            t0 = time.perf_counter()
            if can_fast_window_io:
                decoded_refined = _decode_windows_fast(
                    pipeline,
                    refined_encoded,
                    windows,
                    device=dev,
                    batch_size=batch_size,
                    use_cuda_graph=use_cuda_graph,
                    graph_cache=net_decode_cache,
                )
            else:
                decoded_refined = pipeline.decode(refined_encoded, batch_size=batch_size)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            decode_refined_time_s = time.perf_counter() - t0

            if owns_net_decode_cache and net_decode_cache:
                net_decode_cache.clear()
                if dev.type == "cuda":
                    torch.cuda.empty_cache()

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
    finally:
        _shutdown_loader_cache(loader_cache)
        if suite_graph_cache:
            suite_graph_cache.clear()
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
    p.add_argument("--max-lm1b-blocks", type=int, default=256, help="Max 1024-token LM1B blocks (0 = full test split).")
    p.add_argument("--offload-encoder", action="store_true")
    p.add_argument("--use-amp", action="store_true")
    p.add_argument("--amp-dtype", default="bfloat16", choices=("bfloat16", "float16"))
    p.add_argument("--torch-dtype", default=None, choices=("float32", "bfloat16", "float16"))
    p.add_argument("--use-theta-kernels", action="store_true")
    p.add_argument("--kernel-mode", default="auto", choices=("auto", "int8", "fp8", "w4a8", "bf16"))
    p.add_argument("--backward-mode", default="auto", choices=("auto", "bf16", "int8", "fp8", "w4a8"))
    p.add_argument("--no-fp8-repack", action="store_true")
    p.add_argument("--no-fp8-sm89-f16-accum", action="store_true")
    p.add_argument("--attention-mode", default="auto", choices=("auto", "sage", "sdpa"))
    p.add_argument("--no-cuda-graph", action="store_true")
    p.add_argument("--zero-weight-transpose", action="store_true")
    p.add_argument("--save-fp8-activations", default="auto", choices=("auto", "always", "never"))
    p.add_argument("--activation-checkpointing", action="store_true")
    p.add_argument("--w4-group-size", type=int, default=128, choices=(64, 128))
    p.add_argument("--low-memory", action="store_true")
    p.add_argument("--no-native-nvfp4", action="store_true")
    p.add_argument("--reference-embeddings", default=None, help="Path to FP32 reference embeddings .safetensors.")
    p.add_argument("--save-embeddings", default=None, help="Path to save 128-d pooled embeddings .safetensors.")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    load_kwargs: dict[str, Any] = {"use_amp": args.use_amp, "amp_dtype": args.amp_dtype}
    if args.torch_dtype is not None:
        load_kwargs["torch_dtype"] = getattr(torch, args.torch_dtype)
    if args.use_theta_kernels and not args.no_native_nvfp4:
        try:
            from theta_kernels import load_theta_pipeline

            pipeline = load_theta_pipeline(
                args.checkpoint, device=args.device, native_nvfp4=True, **load_kwargs
            )
        except ImportError:
            pipeline = WeightSpacePipeline.from_pretrained(args.checkpoint, **load_kwargs)
    else:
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
        max_lm1b_blocks=None if args.max_lm1b_blocks == 0 else args.max_lm1b_blocks,
        offload_encoder=args.offload_encoder,
        use_theta_kernels=args.use_theta_kernels,
        kernel_mode=args.kernel_mode,
        backward_mode=args.backward_mode,
        fp8_repack_per_channel=not args.no_fp8_repack,
        fp8_sm89_f16_accum=not args.no_fp8_sm89_f16_accum,
        attention_mode=args.attention_mode,
        use_cuda_graph=not args.no_cuda_graph,
        zero_weight_transpose=args.zero_weight_transpose,
        save_fp8_activations=args.save_fp8_activations,
        activation_checkpointing=args.activation_checkpointing,
        w4_group_size=args.w4_group_size,
        low_memory=args.low_memory,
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
