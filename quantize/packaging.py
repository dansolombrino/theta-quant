"""Packaging and drop-in WeightSpacePipeline reload verification for quantized Theta checkpoints.

Handles the exact Hugging Face repository layout required by ``wsl-theta==1.0.2``'s
``WeightSpacePipeline.from_pretrained`` and ``ThetaModel.from_pretrained``:

    <output_dir>/
      config.json                     # root pipeline metadata (omitted by upstream save_pretrained)
      quantization_manifest.json      # provenance, quant scope, param counts, disk sizes
      model/
        config.json                   # ThetaConfig + dtype + quantization_config
        model.safetensors             # (or sharded model-00001-of-NNNNN.safetensors + index)
      preprocessing/
        lape_config.json
        lape_index.json               # copied from official backbone when present
        lape.safetensors              # copied/linked from official backbone when present
"""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download, split_torch_state_dict_into_shards
from huggingface_hub.utils import EntryNotFoundError
from safetensors.torch import save_file as save_safetensors_file
from theta.lape import LAPE_CONFIG
from theta.modeling import ThetaModel
from theta.pipeline_weight_space import WeightSpacePipeline

try:
    from hf_release.specs import QuantScopeAudit, audit_theta_quant_scope
except ImportError:
    from specs import QuantScopeAudit, audit_theta_quant_scope


ROOT_PIPELINE_CONFIG: dict[str, str] = {
    "model_type": "theta",
    "pipeline_class": "WeightSpacePipeline",
    "model_config": "model/config.json",
}

MANIFEST_SCHEMA_VERSION = "theta-quant-manifest-v1"
PREPROCESSING_FILES: tuple[str, ...] = (
    "lape_config.json",
    "lape_index.json",
    "lape.safetensors",
)


@dataclass
class VerificationReport:
    """Structured result from reloading and exercising a saved Theta pipeline repo."""

    repo_dir: str
    device: str
    encode_ok: bool
    decode_ok: bool
    backward_ok: bool
    num_windows: int
    num_state_keys: int
    model_safetensors_bytes: int
    total_repo_bytes: int
    max_abs_diff_vs_ref: float | None = None
    rmse_vs_ref: float | None = None
    refine_losses: list[float] = field(default_factory=list)
    refine_grad_norms: list[float] = field(default_factory=list)
    latent_delta_norm: float | None = None
    quantization_config: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _installed_library_versions() -> dict[str, str]:
    pkgs = (
        "torch",
        "transformers",
        "wsl-theta",
        "compressed-tensors",
        "torchao",
        "auto-round",
        "safetensors",
        "accelerate",
        "huggingface-hub",
    )
    versions: dict[str, str] = {}
    for pkg in pkgs:
        try:
            versions[pkg] = importlib_metadata.version(pkg)
        except importlib_metadata.PackageNotFoundError:
            versions[pkg] = "not-installed"
    return versions


def _copy_or_link_file(src: Path, dst: Path, *, allow_hardlink: bool = True) -> None:
    """Copy a file to ``dst``, using a hardlink for large artifacts when on the same filesystem."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if allow_hardlink:
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def _populate_preprocessing(
    src_repo_path: str | os.PathLike[str] | None,
    output_dir: Path,
    *,
    local_files_only: bool = True,
) -> dict[str, str]:
    """Copy/link ``preprocessing/{lape_config.json, lape_index.json, lape.safetensors}`` into ``output_dir``.

    When ``src_repo_path`` is ``None``, writes ``theta.lape.LAPE_CONFIG`` so synthetic
    unit-test repos still reload via ``WeightSpacePipeline.from_pretrained``.
    """
    prep_dir = output_dir / "preprocessing"
    prep_dir.mkdir(parents=True, exist_ok=True)
    copied: dict[str, str] = {}

    if src_repo_path is None:
        lape_cfg_dst = prep_dir / "lape_config.json"
        lape_cfg_dst.write_text(json.dumps(LAPE_CONFIG, indent=2) + "\n")
        copied["lape_config.json"] = "default_theta_lape_config"
        return copied

    src_path = Path(src_repo_path)
    if src_path.is_dir():
        src_prep = src_path / "preprocessing"
        for fname in PREPROCESSING_FILES:
            candidate = src_prep / fname
            if candidate.is_file():
                _copy_or_link_file(
                    candidate,
                    prep_dir / fname,
                    allow_hardlink=(fname == "lape.safetensors"),
                )
                copied[fname] = str(candidate)
    else:
        repo_id = str(src_repo_path)
        for fname in PREPROCESSING_FILES:
            try:
                cached = Path(
                    hf_hub_download(
                        repo_id=repo_id,
                        filename=f"preprocessing/{fname}",
                        local_files_only=local_files_only,
                    )
                )
                _copy_or_link_file(
                    cached,
                    prep_dir / fname,
                    allow_hardlink=(fname == "lape.safetensors"),
                )
                copied[fname] = f"{repo_id}:preprocessing/{fname}"
            except (EntryNotFoundError, FileNotFoundError, OSError):
                if fname == "lape_config.json":
                    # Fall back to default LAPE config if not cached locally
                    (prep_dir / fname).write_text(json.dumps(LAPE_CONFIG, indent=2) + "\n")
                    copied[fname] = "default_theta_lape_config_fallback"

    if not (prep_dir / "lape_config.json").is_file():
        (prep_dir / "lape_config.json").write_text(json.dumps(LAPE_CONFIG, indent=2) + "\n")
        copied["lape_config.json"] = "default_theta_lape_config"

    return copied


def _save_sharded_safetensors(
    state_dict: dict[str, torch.Tensor],
    model_dir: Path,
    *,
    max_shard_size: str | int = "5GB",
    metadata: dict[str, str] | None = None,
) -> list[Path]:
    """Save a raw state dict as single or sharded ``.safetensors`` matching HF conventions."""
    model_dir.mkdir(parents=True, exist_ok=True)
    # Remove any previous safetensors files/index in model_dir to avoid stale shards
    for stale in model_dir.glob("model*.safetensors*"):
        stale.unlink()

    contiguous_sd = {k: v.detach().contiguous().cpu() for k, v in state_dict.items()}
    split = split_torch_state_dict_into_shards(
        contiguous_sd,
        filename_pattern="model{suffix}.safetensors",
        max_shard_size=max_shard_size,
    )
    file_metadata = {"format": "pt"}
    if metadata:
        file_metadata.update(metadata)

    saved_files: list[Path] = []
    for filename, tensor_names in split.filename_to_tensors.items():
        shard = {name: contiguous_sd[name] for name in tensor_names}
        shard_path = model_dir / filename
        save_safetensors_file(shard, str(shard_path), metadata=file_metadata)
        saved_files.append(shard_path)

    if split.is_sharded:
        index = {
            "metadata": {"total_size": split.total_size},
            "weight_map": split.tensor_to_filename,
        }
        (model_dir / "model.safetensors.index.json").write_text(
            json.dumps(index, indent=2, sort_keys=True) + "\n"
        )

    return saved_files


def _measure_disk_sizes(repo_dir: Path) -> dict[str, Any]:
    """Return exact disk byte counts for model safetensors and the whole repo."""
    per_file: dict[str, int] = {}
    model_safetensors_bytes = 0
    num_shards = 0
    total_repo_bytes = 0

    for p in sorted(repo_dir.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(repo_dir).as_posix()
        sz = p.stat().st_size
        per_file[rel] = sz
        total_repo_bytes += sz
        if rel.startswith("model/") and rel.endswith(".safetensors"):
            model_safetensors_bytes += sz
            num_shards += 1

    return {
        "model_safetensors_bytes": model_safetensors_bytes,
        "model_safetensors_mb": round(model_safetensors_bytes / (1024 * 1024), 4),
        "num_model_shards": num_shards,
        "total_repo_bytes": total_repo_bytes,
        "total_repo_mb": round(total_repo_bytes / (1024 * 1024), 4),
        "per_file_bytes": per_file,
    }


def save_theta_pipeline_repo(
    model: ThetaModel,
    src_repo_path: str | os.PathLike[str] | None,
    output_dir: str | os.PathLike[str],
    extra_metadata: dict[str, Any] | None = None,
    *,
    state_dict: dict[str, torch.Tensor] | None = None,
    safetensors_metadata: dict[str, str] | None = None,
    max_shard_size: str | int = "5GB",
    scope_audit: QuantScopeAudit | None = None,
    post_save_config_hook: Callable[[Path], None] | None = None,
    local_files_only: bool = True,
) -> dict[str, Any]:
    """Write a 100% valid, drop-in ``WeightSpacePipeline.from_pretrained`` repository.

    Args:
        model: ``ThetaModel`` whose config (including ``quantization_config``) and weights
            are serialized to ``output_dir / "model"``.
        src_repo_path: Local path or cached HF repo ID of the source official Theta repo
            used to copy/link ``preprocessing/{lape_config.json, lape_index.json, lape.safetensors}``.
            Pass ``None`` for synthetic test models (writes default ``LAPE_CONFIG``).
        output_dir: Target directory for the complete Hugging Face pipeline repo.
        extra_metadata: Optional dict merged into ``quantization_manifest.json``
            (e.g., ``variant``, ``method``, ``calibration_provenance``, ``metrics``).
        state_dict: Optional pre-built state dict (used by FP8 export where ``weight`` and
            ``weight_scale_inv`` are emitted directly without mutating module parameters).
            When ``None``, uses ``model.save_pretrained(output_dir / "model", safe_serialization=True)``.
        safetensors_metadata: Optional extra safetensors header metadata when ``state_dict`` is given.
        max_shard_size: Maximum shard size passed to ``save_pretrained`` or sharded safetensors saver.
        scope_audit: Optional pre-quantization ``QuantScopeAudit`` (recommended when ``model``
            has already been compressed/replaced so original parameter counts are preserved).
        post_save_config_hook: Optional callback receiving ``output_dir / "model"`` after
            ``save_pretrained`` (e.g., ``ModelCompressor.update_config``).
        local_files_only: Passed to ``hf_hub_download`` when resolving ``src_repo_path`` as a repo ID.

    Returns:
        The written ``quantization_manifest.json`` dictionary.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    model_dir = out / "model"
    model_dir.mkdir(parents=True, exist_ok=True)

    # 1. Root config.json required by Theta Hub metadata & WeightSpacePipeline repos
    (out / "config.json").write_text(json.dumps(ROOT_PIPELINE_CONFIG, indent=2) + "\n")

    # 2. Compute scope audit before any custom saving if not supplied
    audit = scope_audit if scope_audit is not None else audit_theta_quant_scope(model)

    # 3. Save model/ (weights + model/config.json preserving quantization_config)
    if state_dict is not None:
        model.config.save_pretrained(model_dir)
        _save_sharded_safetensors(
            state_dict,
            model_dir,
            max_shard_size=max_shard_size,
            metadata=safetensors_metadata,
        )
    else:
        # Remove stale safetensors before saving so shard counts are exact
        for stale in model_dir.glob("model*.safetensors*"):
            stale.unlink()
        model.save_pretrained(
            model_dir,
            safe_serialization=True,
            max_shard_size=max_shard_size,
        )

    if post_save_config_hook is not None:
        post_save_config_hook(model_dir)

    # 4. Copy/link preprocessing/ (LAPE config + store)
    preprocessing_sources = _populate_preprocessing(
        src_repo_path,
        out,
        local_files_only=local_files_only,
    )

    # 5. Read back finalized model/config.json for manifest accuracy
    model_config_path = model_dir / "config.json"
    model_config_dict = json.loads(model_config_path.read_text()) if model_config_path.is_file() else {}

    # 6. Measure disk sizes (before manifest, then update with final manifest size)
    disk_sizes = _measure_disk_sizes(out)

    manifest: dict[str, Any] = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_repo": str(src_repo_path) if src_repo_path is not None else None,
        "model_architecture": {
            "model_type": model_config_dict.get("model_type", "theta"),
            "d_model": model_config_dict.get("d_model", getattr(model.config, "d_model", None)),
            "num_layers": model_config_dict.get("num_layers", getattr(model.config, "num_layers", None)),
            "dtype": model_config_dict.get("dtype"),
        },
        "quantization_config": model_config_dict.get("quantization_config"),
        "quant_scope": {
            "total_params": audit.total_params,
            "quantized_params": audit.quantized_params,
            "quantized_fraction": audit.quantized_fraction,
            "num_quantized_modules": len(audit.quantized_modules),
            "num_ignored_linears": len(audit.ignored_linears),
            "quantized_modules": list(audit.quantized_modules),
            "modules_to_not_convert": list(audit.ignored_linears),
            "category_params": dict(audit.category_params),
        },
        "preprocessing_sources": preprocessing_sources,
        "disk_sizes": disk_sizes,
        "library_versions": _installed_library_versions(),
    }
    if extra_metadata:
        manifest.update(extra_metadata)

    manifest_path = out / "quantization_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def _default_tiny_test_module(seed: int = 1234) -> nn.Module:
    """Deterministic tiny neural network used to exercise encode/decode/refine."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    net = nn.Sequential(
        nn.Linear(16, 16),
        nn.ReLU(),
        nn.Linear(16, 8),
    )
    with torch.no_grad():
        for p in net.parameters():
            p.copy_(torch.randn(p.shape, generator=gen, dtype=p.dtype) * 0.1)
    return net


def _resolve_test_lape(
    pipeline: WeightSpacePipeline,
    state_dict: dict[str, torch.Tensor],
    lape: dict[str, torch.Tensor] | None,
) -> dict[str, torch.Tensor] | None:
    if lape is not None:
        return lape
    # Check whether the pipeline's LAPEStore covers all keys; if not, build deterministic synthetic LAPE
    if pipeline.lape_resolver.store is not None:
        try:
            pipeline.lape_resolver.resolve(state_dict, None)
            return None
        except ValueError:
            pass
    lape_dim = int(pipeline.config["signal_dims"]["lape"])
    gen = torch.Generator(device="cpu").manual_seed(999)
    return {
        k: torch.randn(lape_dim, generator=gen, dtype=torch.float32) * 0.05
        for k in state_dict
    }


def verify_reloaded_pipeline(
    repo_dir: str | os.PathLike[str],
    *,
    device: str = "cpu",
    check_backward: bool = True,
    test_module: nn.Module | None = None,
    lape: dict[str, torch.Tensor] | None = None,
    ref_decoded: dict[str, torch.Tensor] | None = None,
    refine_steps: int = 2,
    refine_lr: float = 1e-2,
) -> VerificationReport:
    """Reload via **unmodified** ``WeightSpacePipeline.from_pretrained`` and verify encode/decode/refine.

    Checks:
      1. ``encode()`` succeeds on a tiny ``nn.Module`` and returns finite latents.
      2. ``decode()`` succeeds and returns finite tensors with exact keys and shapes.
      3. If ``check_backward=True``, runs ``refine_steps`` (default 2) steps of Adam latent
         refinement (``loss.backward()`` w.r.t. latents ``z`` through frozen ``pipeline.model.decode``)
         and asserts ``z.grad`` is non-None, finite, and non-zero at every step.
    """
    repo_path = Path(repo_dir)
    if not (repo_path / "config.json").is_file():
        raise FileNotFoundError(f"Missing root config.json in {repo_path}")
    if not (repo_path / "model" / "config.json").is_file():
        raise FileNotFoundError(f"Missing model/config.json in {repo_path}")
    if not (repo_path / "preprocessing" / "lape_config.json").is_file():
        raise FileNotFoundError(f"Missing preprocessing/lape_config.json in {repo_path}")

    model_cfg = json.loads((repo_path / "model" / "config.json").read_text())
    disk_sizes = _measure_disk_sizes(repo_path)

    # Unmodified upstream load
    pipeline = WeightSpacePipeline.from_pretrained(repo_path)
    target_device = torch.device(device)
    if target_device.type != "cpu":
        pipeline = pipeline.to(target_device)

    net = test_module if test_module is not None else _default_tiny_test_module()
    expected_sd = {k: v.detach().cpu() for k, v in net.state_dict().items()}
    resolved_lape = _resolve_test_lape(pipeline, expected_sd, lape)

    # 1. Verify encode()
    encoded = pipeline.encode(net, lape=resolved_lape)
    if not encoded.latents:
        raise AssertionError("pipeline.encode() returned an empty latent list")
    for idx, z_i in enumerate(encoded.latents):
        if not torch.isfinite(z_i).all():
            raise AssertionError(f"Non-finite values in encoded.latents[{idx}]")
    encode_ok = True

    # 2. Verify decode()
    decoded = pipeline.decode(encoded, lape=resolved_lape)
    if set(decoded.state_dict.keys()) != set(expected_sd.keys()):
        raise AssertionError(
            f"Decoded state_dict keys mismatch: {sorted(decoded.state_dict)} vs {sorted(expected_sd)}"
        )
    for k, ref_t in expected_sd.items():
        dec_t = decoded.state_dict[k]
        if tuple(dec_t.shape) != tuple(ref_t.shape):
            raise AssertionError(
                f"Shape mismatch for key {k!r}: got {tuple(dec_t.shape)}, expected {tuple(ref_t.shape)}"
            )
        if not torch.isfinite(dec_t).all():
            raise AssertionError(f"Non-finite values in decoded tensor {k!r}")
    decode_ok = True

    max_abs_diff: float | None = None
    rmse_vs_ref: float | None = None
    if ref_decoded is not None:
        sq_sum = 0.0
        n_elem = 0
        max_d = 0.0
        for k, dec_t in decoded.state_dict.items():
            diff = (dec_t.float() - ref_decoded[k].detach().cpu().float()).abs()
            max_d = max(max_d, float(diff.max().item()))
            sq_sum += float((diff * diff).sum().item())
            n_elem += diff.numel()
        max_abs_diff = max_d
        rmse_vs_ref = (sq_sum / max(n_elem, 1)) ** 0.5

    # 3. Verify Adam latent refinement backward pass through frozen pipeline.model.decode(...)
    backward_ok = False
    refine_losses: list[float] = []
    refine_grad_norms: list[float] = []
    latent_delta_norm: float | None = None

    if check_backward:
        for p in pipeline.model.parameters():
            p.requires_grad_(False)
        windows = pipeline.prepare_state(encoded.state_dict, lape=resolved_lape)
        z_init = torch.stack(encoded.latents).detach().float().to(target_device)
        z = z_init.clone().requires_grad_(True)
        pos = torch.stack([w.pos for w in windows]).to(target_device)
        sigs = {
            name: torch.stack([w.signals[name] for w in windows]).to(target_device)
            for name in windows[0].signals
        }
        target_tokens = torch.stack([w.tokens for w in windows]).float()
        target_mask = torch.stack([w.mask for w in windows]).bool()

        optimizer = torch.optim.Adam([z], lr=refine_lr)
        for step in range(refine_steps):
            optimizer.zero_grad(set_to_none=True)
            out = pipeline.model.decode(z, pos, signals=sigs)
            # Note: ThetaAutoEncoder.batch_decode returns CPU tensor while preserving autograd graph
            out_f = out.float()
            if target_mask.any():
                loss = ((out_f - target_tokens)[target_mask] ** 2).mean()
            else:
                loss = (out_f - target_tokens).pow(2).mean()
            if not torch.isfinite(loss):
                raise AssertionError(f"Non-finite refinement loss at step {step}: {loss.item()}")
            loss.backward()
            if z.grad is None:
                raise AssertionError(f"z.grad is None at refinement step {step}")
            if not torch.isfinite(z.grad).all():
                raise AssertionError(f"Non-finite values in z.grad at refinement step {step}")
            grad_max = float(z.grad.abs().max().item())
            if grad_max <= 0.0:
                raise AssertionError(f"z.grad is identically zero at refinement step {step}")
            grad_norm = float(z.grad.norm().item())
            refine_losses.append(float(loss.item()))
            refine_grad_norms.append(grad_norm)
            optimizer.step()
            if not torch.isfinite(z).all():
                raise AssertionError(f"Non-finite values in latent z after Adam step {step}")

        latent_delta_norm = float((z.detach() - z_init).norm().item())
        if refine_steps > 0 and latent_delta_norm <= 0.0:
            raise AssertionError("Latent z did not change after Adam refinement steps")
        backward_ok = True

    return VerificationReport(
        repo_dir=str(repo_path),
        device=str(target_device),
        encode_ok=encode_ok,
        decode_ok=decode_ok,
        backward_ok=backward_ok,
        num_windows=len(encoded.latents),
        num_state_keys=len(decoded.state_dict),
        model_safetensors_bytes=int(disk_sizes["model_safetensors_bytes"]),
        total_repo_bytes=int(disk_sizes["total_repo_bytes"]),
        max_abs_diff_vs_ref=max_abs_diff,
        rmse_vs_ref=rmse_vs_ref,
        refine_losses=refine_losses,
        refine_grad_norms=refine_grad_norms,
        latent_delta_norm=latent_delta_norm,
        quantization_config=model_cfg.get("quantization_config"),
    )
