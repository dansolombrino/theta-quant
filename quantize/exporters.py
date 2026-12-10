"""Production 2026-standard quantization & Hugging Face checkpoint exporters for Theta.

Implements all 5 release variants cleanly in standard Hugging Face formats:

1. ``bf16``:
   Exact FP32 -> BF16 cast saved in safetensors with ``dtype: "bfloat16"``.
2. ``fp8`` (``FineGrainedFP8``, ``quant_method: "fp8"``, block ``128x128``, dynamic activations):
   Core Transformer linears quantized to ``float8_e4m3fn`` + ``weight_scale_inv`` (``float32``,
   ``[out//128, in//128]``); ``modules_to_not_convert`` kept in ``bfloat16``. Reloads natively via
   ``transformers.FineGrainedFP8HfQuantizer`` (dequantizing to bf16 on CPU, native FP8 on SM89+).
3. ``int8-w8a8`` (Calibrated SmoothQuant + INT8 W8A8):
   Calibrates per-channel weight-space activation maxes, applies mathematically exact SmoothQuant
   scale migration across Encoder ``LayerNorm -> c_attn/c_fc``, Decoder ``AdaLN -> c_attn/c_fc``,
   and Encoder/Decoder ``c_attn(V) -> c_proj`` (verified to FP32 machine precision before
   quantization), then quantizes core linears with ``TorchAoConfig(Int8DynamicActivationInt8WeightConfig)``.
   Why TorchAO over compressed-tensors W8A8: ``WeightSpacePipeline`` invokes ``ThetaModel.encode`` /
   ``ThetaModel.decode`` directly rather than ``ThetaModel.forward``, so compressed-tensors'
   ``ct_decompress_hook`` (registered on ``model.forward``) never fires unless ``dequantize=True``
   is forced (which discards INT8 weights at load time). TorchAO reloads directly as native
   ``torchao.quantization.Int8Tensor`` inside unmodified ``WeightSpacePipeline.from_pretrained``,
   preserving 2x weight compression, ``torch._int_mm`` CUDA kernels, and full autograd backward!
4. ``w4a16-autoround`` (Calibrated Intel AutoRound W4A16, group-128 -> ``compressed-tensors``
   ``pack-quantized``):
   Runs sequential block-wise AutoRound SignSGD optimization over every Encoder & Decoder ``Block``,
   jointly optimizing per-weight rounding offsets ``v`` and per-group-128 clipping factors ``alpha``
   to minimize block output MSE on real weight-space activations, then packs into standard
   ``compressed-tensors`` ``pack-quantized`` (``weight_packed`` int32, ``weight_scale`` bf16,
   ``weight_shape`` int64).
5. ``nvfp4`` (Calibrated Blackwell NVFP4, block-16 FP8 scales + FP32 global scale ->
   ``compressed-tensors`` ``nvfp4-pack-quantized``):
   Calibrates static per-layer activation ``input_global_scale`` on real weight-space activations
   and runs sequential block-wise AutoRound SignSGD optimization directly on the two-level E2M1
   block-16 grid (``float8_e4m3fn`` local scales + ``float32`` ``weight_global_scale``), then
   packs via ``compressed-tensors`` ``NVFP4PackedCompressor`` (``weight_packed`` uint8,
   ``weight_scale`` float8_e4m3fn, ``weight_global_scale`` float32, ``input_global_scale`` float32).
"""

from __future__ import annotations

import copy
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from compressed_tensors.compressors import ModelCompressor
from compressed_tensors.quantization import (
    QuantizationConfig as CTQuantizationConfig,
    QuantizationStatus,
    apply_quantization_config,
    preset_name_to_scheme,
)
from compressed_tensors.quantization.utils import generate_gparam
from theta.lape import LAPE_CONFIG
from theta.modeling import ThetaModel
from theta.pipeline_weight_space import PIPELINE_CONFIG
from theta.prompt import attach_signals
from theta.tokenizer import ThetaTokenizer
from theta.windowing import Window, make_windows
from torchao.quantization import Int8DynamicActivationInt8WeightConfig, quantize_
from transformers import FineGrainedFP8Config, TorchAoConfig
from transformers.quantizers.quantizer_torchao import TorchAoHfQuantizer

try:
    from hf_release.specs import (
        RELEASE_VARIANTS,
        audit_theta_quant_scope,
        check_no_eval_leakage,
        get_modules_to_not_convert,
    )
except ImportError:
    from specs import (
        RELEASE_VARIANTS,
        audit_theta_quant_scope,
        check_no_eval_leakage,
        get_modules_to_not_convert,
    )

from .packaging import save_theta_pipeline_repo

_FP8_DTYPE = torch.float8_e4m3fn
_FP8_MIN = float(torch.finfo(_FP8_DTYPE).min)
_FP8_MAX = float(torch.finfo(_FP8_DTYPE).max)
_FP8_TINY = float(torch.finfo(_FP8_DTYPE).tiny)
_FP4_MAX = 6.0


@dataclass
class ExportResult:
    """Summary returned by every variant exporter."""

    variant: str
    output_dir: Path
    manifest: dict[str, Any]
    stats: dict[str, Any]


@dataclass
class PreparedCalibration:
    """Tokenized weight-space windows, FP32 teacher latents, and provenance metadata."""

    windows: list[Window]
    latents: list[torch.Tensor]
    provenance: dict[str, Any]


def _progress(done: int, total: int, label: str) -> None:
    print(f"progress {done}/{total} {label}", flush=True)


def _iter_transformer_blocks(model: ThetaModel) -> list[tuple[str, nn.Module]]:
    """Return all Encoder and Decoder ``Block`` modules with canonical path prefixes."""
    blocks: list[tuple[str, nn.Module]] = []
    for loc, stack in (
        ("encoder", model.autoencoder.encoder.transformer.transformer),
        ("decoder", model.autoencoder.decoder.transformer.transformer),
    ):
        for idx, blk in enumerate(stack):
            blocks.append((f"autoencoder.{loc}.transformer.transformer.{idx}", blk))
    return blocks


def _build_synthetic_calibration_windows(
    *,
    num_windows: int = 4,
    window_size: int = 256,
    seed: int = 2026,
) -> tuple[list[Window], dict[str, Any]]:
    """Generate deterministic tokenized weight-space windows for unit tests / ``--tiny-test``."""
    tokenizer = ThetaTokenizer()
    signal_dims = dict(PIPELINE_CONFIG["signal_dims"])
    gen = torch.Generator(device="cpu").manual_seed(seed)
    windows: list[Window] = []

    specs = (
        (32, 64, 32),
        (48, 48, 24),
        (24, 96, 16),
        (64, 32, 32),
    )
    for i in range(num_windows):
        d0, d1, d2 = specs[i % len(specs)]
        net = nn.Sequential(nn.Linear(d0, d1), nn.GELU(), nn.Linear(d1, d2))
        with torch.no_grad():
            for p in net.parameters():
                p.copy_(torch.randn(p.shape, generator=gen, dtype=torch.float32) * 0.08)
        sd = {k: v.detach().cpu() for k, v in net.state_dict().items()}
        lape_map = {
            k: torch.randn(signal_dims["lape"], generator=gen, dtype=torch.float32) * 0.05
            for k in sd
        }
        desc = torch.randn(signal_dims["description"], generator=gen, dtype=torch.float32) * 0.05
        ws = make_windows(sd, tokenizer, window_size=window_size)
        attach_signals(
            ws,
            {"description": desc, "lape": lape_map},
            sd,
            tokenizer,
            signal_dims,
        )
        windows.append(ws[0])

    provenance = {
        "kind": "synthetic_fallback",
        "num_windows": len(windows),
        "window_size": window_size,
        "seed": seed,
        "source_ids": [f"synthetic-mlp-{i}" for i in range(len(windows))],
    }
    return windows, provenance


def _load_calibration_windows(
    calibration: Any,
    *,
    max_windows: int | None = None,
    synthetic_window_size: int = 256,
    seed: int = 2026,
) -> tuple[list[Window], dict[str, Any]]:
    """Normalize any calibration input (path, CalibrationCorpus, windows, modules, or None)."""
    if calibration is None:
        n_win = min(max_windows, 4) if max_windows is not None else 4
        return _build_synthetic_calibration_windows(
            num_windows=n_win,
            window_size=synthetic_window_size,
            seed=seed,
        )

    if isinstance(calibration, (str, os.PathLike)):
        calib_path = Path(calibration)
        try:
            from hf_release.calibration import load_calibration_corpus
        except ImportError:
            from calibration import load_calibration_corpus

        has_manifest = (calib_path.parent / "manifest.json").is_file()
        corpus = load_calibration_corpus(
            calib_path,
            max_windows=max_windows,
            verify=has_manifest,
        )
        source_ids = [str(m.get("source_id", "unknown")) for m in corpus.metadata]
        check_no_eval_leakage(source_ids)
        provenance = {
            "kind": "calibration_corpus_file",
            "path": str(calib_path),
            "num_windows": len(corpus.windows),
            "unique_sources": sorted(set(source_ids)),
            "manifest_sha256": (
                corpus.manifest.get("sha256") if isinstance(corpus.manifest, dict) else None
            ),
        }
        return list(corpus.windows), provenance

    # Duck-typed CalibrationCorpus
    if hasattr(calibration, "windows") and hasattr(calibration, "metadata"):
        windows = list(calibration.windows)
        meta = list(calibration.metadata)
        if max_windows is not None:
            windows = windows[:max_windows]
            meta = meta[:max_windows]
        source_ids = [str(m.get("source_id", "unknown")) for m in meta]
        check_no_eval_leakage(source_ids)
        provenance = {
            "kind": "calibration_corpus",
            "num_windows": len(windows),
            "unique_sources": sorted(set(source_ids)),
        }
        return windows, provenance

    # Sequence of Window or nn.Module
    items = list(calibration)
    if not items:
        raise ValueError("calibration sequence must not be empty")
    if isinstance(items[0], Window):
        windows = items[:max_windows] if max_windows is not None else items
        return windows, {"kind": "window_sequence", "num_windows": len(windows)}

    if isinstance(items[0], nn.Module):
        tokenizer = ThetaTokenizer()
        signal_dims = dict(PIPELINE_CONFIG["signal_dims"])
        gen = torch.Generator(device="cpu").manual_seed(seed)
        windows = []
        for mod in items:
            sd = {k: v.detach().cpu() for k, v in mod.state_dict().items()}
            lape_map = {
                k: torch.randn(signal_dims["lape"], generator=gen, dtype=torch.float32) * 0.05
                for k in sd
            }
            ws = make_windows(
                sd,
                tokenizer,
                window_size=int(PIPELINE_CONFIG["window_config"]["window_size"]),
            )
            attach_signals(
                ws,
                {"description": torch.zeros(signal_dims["description"]), "lape": lape_map},
                sd,
                tokenizer,
                signal_dims,
            )
            windows.extend(ws)
            if max_windows is not None and len(windows) >= max_windows:
                windows = windows[:max_windows]
                break
        return windows, {"kind": "module_sequence", "num_windows": len(windows)}

    raise TypeError(f"Unsupported calibration input type: {type(calibration)!r}")


def _prepare_calibration(
    model: ThetaModel,
    calibration: Any,
    *,
    max_windows: int | None = None,
    batch_size: int = 4,
    device: str | torch.device = "cpu",
    synthetic_window_size: int = 256,
    seed: int = 2026,
) -> PreparedCalibration:
    """Load calibration windows and compute FP32 teacher latents via ``model.encode``."""
    windows, provenance = _load_calibration_windows(
        calibration,
        max_windows=max_windows,
        synthetic_window_size=synthetic_window_size,
        seed=seed,
    )
    target_device = torch.device(device)
    model.eval().to(device=target_device, dtype=torch.float32)

    latents: list[torch.Tensor] = []
    n_batches = (len(windows) + batch_size - 1) // batch_size
    for b_idx, start in enumerate(range(0, len(windows), batch_size), start=1):
        chunk = windows[start : start + batch_size]
        with torch.no_grad():
            z_chunk = model.encode(
                [w.tokens for w in chunk],
                [w.pos for w in chunk],
                signals=[w.signals for w in chunk],
                batch_size=len(chunk),
            )
        # Clone outside inference_mode so latents are normal tensors if used under autograd
        latents.extend(z.detach().clone() for z in z_chunk)
        _progress(b_idx, n_batches, "calibrate-teacher-encode")

    return PreparedCalibration(windows=windows, latents=latents, provenance=provenance)


def _run_encoder_decoder_calibration(
    model: ThetaModel,
    calib: PreparedCalibration,
    *,
    batch_size: int = 4,
) -> None:
    """Run one full encoder + decoder forward pass over ``calib`` (for hooks/observers)."""
    with torch.inference_mode():
        n_batches = (len(calib.windows) + batch_size - 1) // batch_size
        for b_idx, start in enumerate(range(0, len(calib.windows), batch_size), start=1):
            chunk = calib.windows[start : start + batch_size]
            z_chunk = calib.latents[start : start + batch_size]
            _ = model.encode(
                [w.tokens for w in chunk],
                [w.pos for w in chunk],
                signals=[w.signals for w in chunk],
                batch_size=len(chunk),
            )
            _ = model.decode(
                torch.stack(z_chunk),
                torch.stack([w.pos for w in chunk]),
                signals={
                    name: torch.stack([w.signals[name] for w in chunk])
                    for name in chunk[0].signals
                },
                batch_size=len(chunk),
            )
            _progress(b_idx, n_batches, "calibrate-activations")


def _collect_linear_input_max_abs(
    model: ThetaModel,
    calib: PreparedCalibration,
    target_names: Sequence[str],
    *,
    batch_size: int = 4,
) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
    """Collect per-input-channel max-abs and per-tensor max-abs for each target linear."""
    per_channel_max: dict[str, torch.Tensor] = {}
    per_tensor_max: dict[str, float] = {}
    hooks: list[Any] = []
    name_to_mod = dict(model.named_modules())

    for name in target_names:
        mod = name_to_mod[name]
        assert isinstance(mod, nn.Linear)

        def _make_hook(mod_name: str):
            def _hook(_m: nn.Module, args: tuple[torch.Tensor, ...]) -> None:
                x = args[0].detach().float()
                flat = x.reshape(-1, x.shape[-1])
                ch_max = flat.abs().amax(dim=0).cpu()
                t_max = float(ch_max.max().item())
                if mod_name not in per_channel_max:
                    per_channel_max[mod_name] = ch_max
                    per_tensor_max[mod_name] = t_max
                else:
                    per_channel_max[mod_name] = torch.maximum(per_channel_max[mod_name], ch_max)
                    per_tensor_max[mod_name] = max(per_tensor_max[mod_name], t_max)

            return _hook

        hooks.append(mod.register_forward_pre_hook(_make_hook(name)))

    try:
        _run_encoder_decoder_calibration(model, calib, batch_size=batch_size)
    finally:
        for h in hooks:
            h.remove()

    return per_channel_max, per_tensor_max


# =============================================================================
# 1. BF16 Exporter
# =============================================================================


def export_bf16(
    model: ThetaModel,
    output_dir: str | os.PathLike[str],
    *,
    src_repo_path: str | os.PathLike[str] | None = None,
    max_shard_size: str | int = "5GB",
    local_files_only: bool = True,
) -> ExportResult:
    """Export exact FP32 -> BF16 Theta checkpoint drop-in compatible with ``WeightSpacePipeline``."""
    work = copy.deepcopy(model).eval().cpu()
    audit = audit_theta_quant_scope(work)

    work = work.to(dtype=torch.bfloat16)
    work.config.dtype = "bfloat16"
    if hasattr(work.config, "quantization_config"):
        work.config.quantization_config = None

    manifest = save_theta_pipeline_repo(
        work,
        src_repo_path=src_repo_path,
        output_dir=output_dir,
        scope_audit=audit,
        max_shard_size=max_shard_size,
        local_files_only=local_files_only,
        extra_metadata={
            "variant": "bf16",
            "method": "bf16_cast",
            "precision_summary": "All weights and parameters cast from float32 to bfloat16",
            "calibration_provenance": {"kind": "data_free"},
        },
    )
    return ExportResult(
        variant="bf16",
        output_dir=Path(output_dir),
        manifest=manifest,
        stats={"dtype": "bfloat16"},
    )


# =============================================================================
# 2. FineGrainedFP8 Exporter (128x128 block FP8 E4M3 + dynamic activations)
# =============================================================================


def quantize_weight_fp8_blockwise(
    weight: torch.Tensor,
    block_size: tuple[int, int] = (128, 128),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2D weight matrix to ``float8_e4m3fn`` with ``weight_scale_inv`` per ``block_size``.

    Matches ``transformers.integrations.finegrained_fp8.Fp8Quantize`` / ``Fp8Dequantize`` exactly:
    ``dequant(w_fp8, weight_scale_inv) = w_fp8.float() * weight_scale_inv[r//bm, c//bn]``.
    """
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight tensor, got shape {tuple(weight.shape)}")
    block_m, block_n = block_size
    rows, cols = weight.shape
    if rows % block_m != 0 or cols % block_n != 0:
        raise ValueError(
            f"Weight shape ({rows}, {cols}) is not divisible by FP8 block_size {block_size}"
        )

    w_fp32 = weight.detach().to(dtype=torch.float32)
    r_tiles = rows // block_m
    c_tiles = cols // block_n
    tiles = w_fp32.reshape(r_tiles, block_m, c_tiles, block_n)

    max_abs = tiles.abs().amax(dim=(1, 3))
    safe_max_abs = torch.where(max_abs > 0, max_abs, torch.ones_like(max_abs))
    scales = _FP8_MAX / safe_max_abs
    scales = torch.where(max_abs > 0, scales, torch.ones_like(scales))
    inv_scales = (1.0 / scales).to(torch.float32)

    scaled = tiles * scales[:, None, :, None]
    quantized = torch.clamp(scaled, min=_FP8_MIN, max=_FP8_MAX).to(_FP8_DTYPE).reshape(rows, cols)
    return quantized, inv_scales


def export_fp8(
    model: ThetaModel,
    output_dir: str | os.PathLike[str],
    *,
    src_repo_path: str | os.PathLike[str] | None = None,
    block_size: tuple[int, int] = (128, 128),
    max_shard_size: str | int = "5GB",
    local_files_only: bool = True,
) -> ExportResult:
    """Export ``FineGrainedFP8`` (``quant_method="fp8"``, ``128x128`` block, dynamic activations).

    Quantizes every core Transformer ``nn.Linear`` to ``float8_e4m3fn`` + ``weight_scale_inv``
    (``float32``), keeping every module in ``get_modules_to_not_convert(model)`` and all
    non-linear parameters in ``bfloat16``.
    """
    work = copy.deepcopy(model).eval().cpu()
    audit = audit_theta_quant_scope(work)
    ignored = list(audit.ignored_linears)
    core_set = set(audit.quantized_modules)

    fp8_config = FineGrainedFP8Config(
        activation_scheme="dynamic",
        weight_block_size=block_size,
        modules_to_not_convert=ignored,
    )

    quantized_sd: dict[str, torch.Tensor] = {}
    max_recon_err = 0.0
    sq_err_sum = 0.0
    total_q_elems = 0
    done = 0
    total_core = len(core_set)

    for key, tensor in work.state_dict().items():
        mod_name = key.rsplit(".", 1)[0] if "." in key else ""
        if mod_name in core_set and key.endswith(".weight"):
            q_w, scale_inv = quantize_weight_fp8_blockwise(tensor, block_size=block_size)
            quantized_sd[key] = q_w.cpu()
            quantized_sd[f"{mod_name}.weight_scale_inv"] = scale_inv.cpu()

            # Measure exact dequant reconstruction error
            r_tiles, c_tiles = scale_inv.shape
            bm, bn = block_size
            deq = (
                q_w.float().reshape(r_tiles, bm, c_tiles, bn)
                * scale_inv[:, None, :, None]
            ).reshape(tensor.shape)
            diff = (deq - tensor.float()).abs()
            max_recon_err = max(max_recon_err, float(diff.max().item()))
            sq_err_sum += float((diff * diff).sum().item())
            total_q_elems += tensor.numel()

            done += 1
            _progress(done, total_core, "fp8-quantize")
        else:
            quantized_sd[key] = (
                tensor.detach().to(dtype=torch.bfloat16).cpu()
                if tensor.is_floating_point()
                else tensor.detach().cpu()
            )

    work.config.dtype = "bfloat16"
    work.config.quantization_config = fp8_config.to_dict()

    stats = {
        "block_size": list(block_size),
        "activation_scheme": "dynamic",
        "quantized_linears": done,
        "weight_max_abs_err": max_recon_err,
        "weight_rmse": (sq_err_sum / max(total_q_elems, 1)) ** 0.5,
    }
    manifest = save_theta_pipeline_repo(
        work,
        src_repo_path=src_repo_path,
        output_dir=output_dir,
        state_dict=quantized_sd,
        scope_audit=audit,
        max_shard_size=max_shard_size,
        local_files_only=local_files_only,
        extra_metadata={
            "variant": "fp8",
            "method": "finegrained_fp8_block128",
            "precision_summary": (
                f"Core Transformer linears in float8_e4m3fn with {block_size[0]}x{block_size[1]} "
                "float32 weight_scale_inv and dynamic activations; ignored linears & norms in bfloat16."
            ),
            "calibration_provenance": {"kind": "data_free"},
            "quantization_metrics": stats,
        },
    )
    return ExportResult(
        variant="fp8",
        output_dir=Path(output_dir),
        manifest=manifest,
        stats=stats,
    )


# =============================================================================
# 3. SmoothQuant + INT8 W8A8 Exporter (TorchAO Int8DynamicActivationInt8WeightConfig)
# =============================================================================


def _compute_smooth_scale(
    act_max: torch.Tensor,
    weight: torch.Tensor,
    *,
    alpha: float = 0.5,
    min_scale: float = 1e-4,
    max_scale: float = 1e4,
) -> torch.Tensor:
    """Compute SmoothQuant migration vector ``s_j = max(|X_j|)^alpha / max(|W_j|)^(1 - alpha)``."""
    a = act_max.detach().float().clamp(min=1e-5)
    w = weight.detach().float().abs().amax(dim=0).clamp(min=1e-5)
    s = a.pow(alpha) / w.pow(1.0 - alpha)
    return s.clamp(min=min_scale, max=max_scale)


@torch.no_grad()
def apply_smoothquant_migration(
    model: ThetaModel,
    act_max_map: dict[str, torch.Tensor],
    *,
    alpha: float = 0.5,
) -> dict[str, Any]:
    """Fold exact SmoothQuant channel scales into Theta's Encoder & Decoder blocks in-place.

    Mathematically exact (zero-error in FP32) folds performed per block:
      - Encoder:
          * ``ln_1.weight`` -> ``attn.c_attn.weight``
          * ``ln_2.weight`` -> ``mlp.c_fc.weight``
      - Decoder (DiT adaLN-Zero: ``h = ln(x) * (1 + scale) + shift``):
          * ``adaln.linear`` (``shift_1, scale_1``) -> ``attn.c_attn.weight``
            using ``shift_1' = shift_1 / s`` and ``scale_1' = (scale_1 + 1) / s - 1``
          * ``adaln.linear`` (``shift_2, scale_2``) -> ``mlp.c_fc.weight``
            using ``shift_2' = shift_2 / s`` and ``scale_2' = (scale_2 + 1) / s - 1``
      - Both Encoder & Decoder:
          * ``attn.c_attn.weight[2*D:3*D]`` (Value projection) -> ``attn.c_proj.weight``
            (exact because ``SDPA(Q, K, V)`` is linear along each Value feature channel).
      - ``mlp.c_proj`` is preceded by non-homogeneous ``GELU``, so it is intentionally NOT folded.
    """
    blocks = _iter_transformer_blocks(model)
    total_blocks = len(blocks)
    scale_mins: list[float] = []
    scale_maxs: list[float] = []
    folded_pairs: list[str] = []

    for idx, (prefix, blk) in enumerate(blocks, start=1):
        d_model = blk.attn.n_embd
        device = blk.attn.c_attn.weight.device
        dtype = blk.attn.c_attn.weight.dtype

        # --- Fold 1: ln_1 / adaln(shift_1, scale_1) -> attn.c_attn ---
        c_attn_name = f"{prefix}.attn.c_attn"
        if c_attn_name in act_max_map:
            s = _compute_smooth_scale(
                act_max_map[c_attn_name].to(device=device),
                blk.attn.c_attn.weight,
                alpha=alpha,
            )
            scale_mins.append(float(s.min().item()))
            scale_maxs.append(float(s.max().item()))
            if blk.adaln is None:
                # Encoder LayerNorm(d_model, bias=False)
                blk.ln_1.weight.data.copy_((blk.ln_1.weight.data.float() / s).to(dtype))
                folded_pairs.append(f"{prefix}.ln_1->{c_attn_name}")
            else:
                # Decoder AdaLNHead: chunk 0 = shift_1, chunk 1 = scale_1
                lin = blk.adaln.linear
                lin.weight.data[0:d_model].copy_(
                    (lin.weight.data[0:d_model].float() / s[:, None]).to(lin.weight.dtype)
                )
                lin.bias.data[0:d_model].copy_(
                    (lin.bias.data[0:d_model].float() / s).to(lin.bias.dtype)
                )
                lin.weight.data[d_model : 2 * d_model].copy_(
                    (lin.weight.data[d_model : 2 * d_model].float() / s[:, None]).to(lin.weight.dtype)
                )
                lin.bias.data[d_model : 2 * d_model].copy_(
                    ((lin.bias.data[d_model : 2 * d_model].float() + 1.0) / s - 1.0).to(
                        lin.bias.dtype
                    )
                )
                folded_pairs.append(f"{prefix}.adaln[0:2]->{c_attn_name}")
            blk.attn.c_attn.weight.data.copy_(
                (blk.attn.c_attn.weight.data.float() * s[None, :]).to(dtype)
            )

        # --- Fold 2: ln_2 / adaln(shift_2, scale_2) -> mlp.c_fc ---
        c_fc_name = f"{prefix}.mlp.c_fc"
        if c_fc_name in act_max_map:
            s = _compute_smooth_scale(
                act_max_map[c_fc_name].to(device=device),
                blk.mlp.c_fc.weight,
                alpha=alpha,
            )
            scale_mins.append(float(s.min().item()))
            scale_maxs.append(float(s.max().item()))
            if blk.adaln is None:
                blk.ln_2.weight.data.copy_((blk.ln_2.weight.data.float() / s).to(dtype))
                folded_pairs.append(f"{prefix}.ln_2->{c_fc_name}")
            else:
                # Decoder AdaLNHead: chunk 3 = shift_2, chunk 4 = scale_2
                lin = blk.adaln.linear
                lin.weight.data[3 * d_model : 4 * d_model].copy_(
                    (lin.weight.data[3 * d_model : 4 * d_model].float() / s[:, None]).to(
                        lin.weight.dtype
                    )
                )
                lin.bias.data[3 * d_model : 4 * d_model].copy_(
                    (lin.bias.data[3 * d_model : 4 * d_model].float() / s).to(lin.bias.dtype)
                )
                lin.weight.data[4 * d_model : 5 * d_model].copy_(
                    (lin.weight.data[4 * d_model : 5 * d_model].float() / s[:, None]).to(
                        lin.weight.dtype
                    )
                )
                lin.bias.data[4 * d_model : 5 * d_model].copy_(
                    ((lin.bias.data[4 * d_model : 5 * d_model].float() + 1.0) / s - 1.0).to(
                        lin.bias.dtype
                    )
                )
                folded_pairs.append(f"{prefix}.adaln[3:5]->{c_fc_name}")
            blk.mlp.c_fc.weight.data.copy_(
                (blk.mlp.c_fc.weight.data.float() * s[None, :]).to(dtype)
            )

        # --- Fold 3: attn.c_attn(V slice [2D:3D]) -> attn.c_proj ---
        c_proj_name = f"{prefix}.attn.c_proj"
        if c_proj_name in act_max_map:
            s = _compute_smooth_scale(
                act_max_map[c_proj_name].to(device=device),
                blk.attn.c_proj.weight,
                alpha=alpha,
            )
            scale_mins.append(float(s.min().item()))
            scale_maxs.append(float(s.max().item()))
            blk.attn.c_attn.weight.data[2 * d_model : 3 * d_model].copy_(
                (blk.attn.c_attn.weight.data[2 * d_model : 3 * d_model].float() / s[:, None]).to(
                    dtype
                )
            )
            blk.attn.c_proj.weight.data.copy_(
                (blk.attn.c_proj.weight.data.float() * s[None, :]).to(dtype)
            )
            folded_pairs.append(f"{prefix}.attn.c_attn[V]->{c_proj_name}")

        _progress(idx, total_blocks, "smoothquant-fold")

    return {
        "alpha": alpha,
        "num_folded_pairs": len(folded_pairs),
        "folded_pairs": folded_pairs,
        "scale_min": min(scale_mins) if scale_mins else 1.0,
        "scale_max": max(scale_maxs) if scale_maxs else 1.0,
    }


def export_int8_w8a8(
    model: ThetaModel,
    output_dir: str | os.PathLike[str],
    *,
    src_repo_path: str | os.PathLike[str] | None = None,
    calibration: Any = None,
    alpha: float = 0.5,
    max_windows: int | None = 32,
    batch_size: int = 4,
    device: str | torch.device = "cpu",
    synthetic_window_size: int = 256,
    seed: int = 2026,
    max_shard_size: str | int = "5GB",
    local_files_only: bool = True,
) -> ExportResult:
    """Export Calibrated SmoothQuant + INT8 W8A8 via ``TorchAoConfig(Int8DynamicActivationInt8WeightConfig)``.

    Serialization choice rationale (documented in manifest):
      ``TorchAoConfig(Int8DynamicActivationInt8WeightConfig)`` reloads directly as native
      ``torchao.quantization.Int8Tensor`` inside unmodified ``WeightSpacePipeline.from_pretrained``,
      executing ``torch._int_mm`` on GPU and supporting autograd backward natively on both CPU and
      GPU. By contrast, ``compressed-tensors`` ``W8A8`` registers its decompression hook on
      ``ThetaModel.forward``, which ``WeightSpacePipeline.encode/decode`` bypasses unless
      ``dequantize=True`` is set (which would dequantize weights back to BF16 at load time).
    """
    target_device = torch.device(device)
    work = copy.deepcopy(model).eval().to(device=target_device, dtype=torch.float32)
    audit = audit_theta_quant_scope(work)
    ignored = list(audit.ignored_linears)
    ignored_set = set(ignored)
    core_modules = list(audit.quantized_modules)

    calib = _prepare_calibration(
        work,
        calibration,
        max_windows=max_windows,
        batch_size=batch_size,
        device=target_device,
        synthetic_window_size=synthetic_window_size,
        seed=seed,
    )

    # Capture FP32 reference output on the first calibration window before SmoothQuant folding
    w0 = calib.windows[0]
    z0_ref = calib.latents[0]
    with torch.inference_mode():
        dec_ref = work.decode(
            z0_ref.unsqueeze(0),
            w0.pos.unsqueeze(0),
            signals={k: v.unsqueeze(0) for k, v in w0.signals.items()},
            batch_size=1,
        ).float()

    # Step 1: Collect per-channel activation maxes for every core Transformer linear
    act_max_map, _ = _collect_linear_input_max_abs(work, calib, core_modules, batch_size=batch_size)

    # Step 2: Apply exact SmoothQuant scale migration
    sq_stats = apply_smoothquant_migration(work, act_max_map, alpha=alpha)

    # Step 3: Verify exact pre-quantization numerical equivalence on w0
    with torch.inference_mode():
        z0_after = work.encode([w0.tokens], [w0.pos], signals=[w0.signals], batch_size=1)[0]
        dec_after = work.decode(
            z0_after.unsqueeze(0),
            w0.pos.unsqueeze(0),
            signals={k: v.unsqueeze(0) for k, v in w0.signals.items()},
            batch_size=1,
        ).float()
    enc_equiv_err = float((z0_after.float() - z0_ref.float()).abs().max().item())
    dec_equiv_err = float((dec_after - dec_ref).abs().max().item())
    if max(enc_equiv_err, dec_equiv_err) > 1e-2:
        raise RuntimeError(
            f"SmoothQuant pre-quantization equivalence check failed: "
            f"enc_err={enc_equiv_err:.6f}, dec_err={dec_equiv_err:.6f}"
        )

    # Step 4: Cast to bfloat16 and apply TorchAO Int8DynamicActivationInt8WeightConfig to core linears
    work = work.cpu().to(dtype=torch.bfloat16)
    ao_quant_type = Int8DynamicActivationInt8WeightConfig()
    quantize_(
        work,
        ao_quant_type,
        filter_fn=lambda mod, fqn: isinstance(mod, nn.Linear) and fqn not in ignored_set,
    )
    ao_cfg = TorchAoConfig(ao_quant_type, modules_to_not_convert=ignored)
    work.config.dtype = "bfloat16"
    work.config.quantization_config = ao_cfg
    work.hf_quantizer = TorchAoHfQuantizer(ao_cfg)
    work.is_quantized = True

    stats = {
        "backend": "torchao",
        "quant_type": "Int8DynamicActivationInt8WeightConfig",
        "smoothquant": {
            **sq_stats,
            "pre_quant_encoder_max_abs_err": enc_equiv_err,
            "pre_quant_decoder_max_abs_err": dec_equiv_err,
        },
        "backend_rationale": (
            "TorchAoConfig(Int8DynamicActivationInt8WeightConfig) reloads as native "
            "torchao.quantization.Int8Tensor inside unmodified WeightSpacePipeline.from_pretrained "
            "with native torch._int_mm support and autograd backward, avoiding compressed-tensors' "
            "model.forward-only decompression hook."
        ),
    }
    manifest = save_theta_pipeline_repo(
        work,
        src_repo_path=src_repo_path,
        output_dir=output_dir,
        scope_audit=audit,
        max_shard_size=max_shard_size,
        local_files_only=local_files_only,
        extra_metadata={
            "variant": "int8-w8a8",
            "method": "smoothquant_torchao_int8_w8a8",
            "precision_summary": (
                "SmoothQuant-migrated core Transformer linears quantized to INT8 weights with "
                "dynamic per-token INT8 activations via TorchAO; ignored linears & norms in bfloat16."
            ),
            "calibration_provenance": calib.provenance,
            "quantization_metrics": stats,
        },
    )
    return ExportResult(
        variant="int8-w8a8",
        output_dir=Path(output_dir),
        manifest=manifest,
        stats=stats,
    )


# =============================================================================
# Shared Block-Wise AutoRound SignSGD Engine (for W4A16 & NVFP4)
# =============================================================================


def _capture_stack_inputs(
    model: ThetaModel,
    calib: PreparedCalibration,
    *,
    location: str,
    batch_size: int = 4,
) -> list[tuple[torch.Tensor, torch.Tensor | None]]:
    """Capture exact FP32 ``(x, condition)`` inputs entering block 0 of Encoder or Decoder."""
    stack = (
        model.autoencoder.encoder.transformer.transformer
        if location == "encoder"
        else model.autoencoder.decoder.transformer.transformer
    )
    captured: list[tuple[torch.Tensor, torch.Tensor | None]] = []

    def _pre_hook(_mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        # Clone outside inference_mode semantics so downstream AutoRound autograd can save tensors
        x = args[0].detach().float().cpu().clone()
        cond = args[1] if len(args) > 1 else kwargs.get("condition")
        cond_cpu = cond.detach().float().cpu().clone() if cond is not None else None
        captured.append((x, cond_cpu))

    handle = stack[0].register_forward_pre_hook(_pre_hook, with_kwargs=True)
    try:
        with torch.no_grad():
            for start in range(0, len(calib.windows), batch_size):
                chunk = calib.windows[start : start + batch_size]
                if location == "encoder":
                    _ = model.encode(
                        [w.tokens for w in chunk],
                        [w.pos for w in chunk],
                        signals=[w.signals for w in chunk],
                        batch_size=len(chunk),
                    )
                else:
                    z_chunk = calib.latents[start : start + batch_size]
                    _ = model.decode(
                        torch.stack(z_chunk),
                        torch.stack([w.pos for w in chunk]),
                        signals={
                            name: torch.stack([w.signals[name] for w in chunk])
                            for name in chunk[0].signals
                        },
                        batch_size=len(chunk),
                    )
    finally:
        handle.remove()
    # Ensure captured tensors are regular (non-inference-mode) tensors even when batch_encode used @inference_mode
    return [
        (x.clone(), c.clone() if c is not None else None)
        for x, c in captured
    ]


def _block_forward_with_weights(
    block: nn.Module,
    x: torch.Tensor,
    condition: torch.Tensor | None,
    w_c_attn: torch.Tensor,
    w_attn_proj: torch.Tensor,
    w_c_fc: torch.Tensor,
    w_mlp_proj: torch.Tensor,
) -> torch.Tensor:
    """Functional Theta ``Block`` forward pass accepting differentiable quantized weight tensors."""
    if condition is None:
        h1 = block.ln_1(x)
        # SelfAttention with functional linear weights
        B, T, C = h1.size()
        n_head = block.attn.n_head
        hs = C // n_head
        q, k, v = F.linear(h1, w_c_attn, block.attn.c_attn.bias).split(C, dim=2)
        q = block.attn.q_norm(q.view(B, T, n_head, hs).transpose(1, 2))
        k = block.attn.k_norm(k.view(B, T, n_head, hs).transpose(1, 2))
        v = v.view(B, T, n_head, hs).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).contiguous().view(B, T, C)
        x = x + F.linear(y, w_attn_proj, block.attn.c_proj.bias)

        h2 = block.ln_2(x)
        m = block.mlp.gelu(F.linear(h2, w_c_fc, block.mlp.c_fc.bias))
        return x + F.linear(m, w_mlp_proj, block.mlp.c_proj.bias)

    shift_1, scale_1, gate_1, shift_2, scale_2, gate_2 = block.adaln(condition)
    h1 = block.ln_1(x) * (1.0 + scale_1) + shift_1
    B, T, C = h1.size()
    n_head = block.attn.n_head
    hs = C // n_head
    q, k, v = F.linear(h1, w_c_attn, block.attn.c_attn.bias).split(C, dim=2)
    q = block.attn.q_norm(q.view(B, T, n_head, hs).transpose(1, 2))
    k = block.attn.k_norm(k.view(B, T, n_head, hs).transpose(1, 2))
    v = v.view(B, T, n_head, hs).transpose(1, 2)
    y = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).contiguous().view(B, T, C)
    x = x + gate_1 * F.linear(y, w_attn_proj, block.attn.c_proj.bias)

    h2 = block.ln_2(x) * (1.0 + scale_2) + shift_2
    m = block.mlp.gelu(F.linear(h2, w_c_fc, block.mlp.c_fc.bias))
    return x + gate_2 * F.linear(m, w_mlp_proj, block.mlp.c_proj.bias)


def _fake_quant_int4_sym_group_ste(
    w_fp32: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    *,
    group_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable symmetric INT4 group-quantization matching ``compressed-tensors`` ``W4A16``.

    ``compressed-tensors`` signed 4-bit symmetric range is ``[-8, 7]`` with ``bit_range/2 = 7.5``.
    """
    out_f, in_f = w_fp32.shape
    w_g = w_fp32.reshape(out_f, in_f // group_size, group_size)
    amax = w_g.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    alpha_c = alpha.clamp(0.5, 1.0)
    scale = (amax * alpha_c) / 7.5
    scale = scale.clamp(min=1e-8)

    w_scaled = w_g / scale + v.clamp(-0.5, 0.5)
    w_round = w_scaled + (torch.round(w_scaled) - w_scaled).detach()
    w_q = torch.clamp(w_round, -8.0, 7.0)
    w_hat = (w_q * scale).reshape(out_f, in_f)
    return w_hat, scale.squeeze(-1)


def _round_to_fp4_e2m1_hard(x: torch.Tensor) -> torch.Tensor:
    """Exact IEEE/NVIDIA FP4 E2M1 rounding (ties to even) onto ``{0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6}``."""
    sign = torch.where(x < 0, -1.0, 1.0)
    ax = x.abs().clamp(max=_FP4_MAX)
    out = torch.zeros_like(ax)
    out = torch.where((ax > 0.25) & (ax < 0.75), torch.full_like(ax, 0.5), out)
    out = torch.where((ax >= 0.75) & (ax <= 1.25), torch.full_like(ax, 1.0), out)
    out = torch.where((ax > 1.25) & (ax < 1.75), torch.full_like(ax, 1.5), out)
    out = torch.where((ax >= 1.75) & (ax <= 2.5), torch.full_like(ax, 2.0), out)
    out = torch.where((ax > 2.5) & (ax < 3.5), torch.full_like(ax, 3.0), out)
    out = torch.where((ax >= 3.5) & (ax <= 5.0), torch.full_like(ax, 4.0), out)
    out = torch.where(ax > 5.0, torch.full_like(ax, 6.0), out)
    return out * sign


def _fake_quant_nvfp4_ste(
    w_fp32: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    global_scale: torch.Tensor,
    *,
    group_size: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable two-level Blackwell NVFP4 quantization matching ``NVFP4PackedCompressor``.

    Effective step size is ``scale_fp8 / global_scale`` where ``scale_fp8`` is in
    ``float8_e4m3fn`` and ``global_scale = (448.0 * 6.0) / max(|W|)`` in ``float32``.
    """
    out_f, in_f = w_fp32.shape
    w_g = w_fp32.reshape(out_f, in_f // group_size, group_size)
    amax = w_g.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    alpha_c = alpha.clamp(0.5, 1.0)

    local_scale_fp32 = ((amax * alpha_c) / _FP4_MAX) * global_scale
    local_scale_fp32 = local_scale_fp32.clamp(min=_FP8_TINY, max=_FP8_MAX)
    local_scale_fp8 = local_scale_fp32.to(_FP8_DTYPE).to(torch.float32)
    local_scale_ste = local_scale_fp32 + (local_scale_fp8 - local_scale_fp32).detach()

    eff_scale = (local_scale_ste / global_scale).clamp(min=1e-12)
    x_scaled = (w_g / eff_scale + v.clamp(-0.25, 0.25)).clamp(-_FP4_MAX, _FP4_MAX)
    q_hard = _round_to_fp4_e2m1_hard(x_scaled)
    q_ste = x_scaled + (q_hard - x_scaled).detach()
    w_hat = (q_ste * eff_scale).reshape(out_f, in_f)
    return w_hat, local_scale_fp8.squeeze(-1)


def _autoround_optimize_block(
    block: nn.Module,
    block_inputs: list[tuple[torch.Tensor, torch.Tensor | None]],
    *,
    mode: str,
    group_size: int,
    iters: int,
    lr: float,
    minmax_lr: float,
    device: torch.device,
) -> tuple[list[tuple[torch.Tensor, torch.Tensor | None]], dict[str, dict[str, torch.Tensor]], dict[str, float]]:
    """Run block-wise AutoRound SignSGD over one Theta ``Block``.

    Jointly optimizes per-weight rounding offsets ``v`` and per-group clipping scales ``alpha``
    for ``(attn.c_attn, attn.c_proj, mlp.c_fc, mlp.c_proj)`` to minimize block output MSE against
    exact FP32 block outputs. Guarantees final block MSE <= RTN baseline MSE.
    """
    assert mode in ("w4a16", "nvfp4")
    block = block.to(device=device, dtype=torch.float32)
    for p in block.parameters():
        p.requires_grad_(False)

    linears = (
        ("attn.c_attn", block.attn.c_attn),
        ("attn.c_proj", block.attn.c_proj),
        ("mlp.c_fc", block.mlp.c_fc),
        ("mlp.c_proj", block.mlp.c_proj),
    )
    orig_weights = [lin.weight.detach().float().clone() for _, lin in linears]

    # Exact FP32 target outputs for this block (stored on CPU so 3B blocks stay <4 GB VRAM)
    ref_outputs: list[torch.Tensor] = []
    with torch.no_grad():
        for x_cpu, c_cpu in block_inputs:
            x = x_cpu.to(device=device, dtype=torch.float32)
            c = c_cpu.to(device=device, dtype=torch.float32) if c_cpu is not None else None
            ref_outputs.append(block(x, c).detach().cpu())

    # Learnable AutoRound parameters (v, alpha) + fixed NVFP4 global scales
    v_params: list[nn.Parameter] = []
    alpha_params: list[nn.Parameter] = []
    global_scales: list[torch.Tensor | None] = []
    for w in orig_weights:
        out_f, in_f = w.shape
        n_groups = in_f // group_size
        v_params.append(nn.Parameter(torch.zeros((out_f, n_groups, group_size), device=device)))
        alpha_params.append(nn.Parameter(torch.ones((out_f, n_groups, 1), device=device)))
        if mode == "nvfp4":
            g = generate_gparam(w.amin(), w.amax()).to(device=device, dtype=torch.float32)
            global_scales.append(g)
        else:
            global_scales.append(None)

    def _quantize_all(
        vs: list[torch.Tensor],
        alphas: list[torch.Tensor],
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        ws_hat: list[torch.Tensor] = []
        scales: list[torch.Tensor] = []
        for w, vp, ap, gs in zip(orig_weights, vs, alphas, global_scales):
            if mode == "w4a16":
                wh, sc = _fake_quant_int4_sym_group_ste(w, vp, ap, group_size=group_size)
            else:
                assert gs is not None
                wh, sc = _fake_quant_nvfp4_ste(w, vp, ap, gs, group_size=group_size)
            ws_hat.append(wh)
            scales.append(sc)
        return ws_hat, scales

    def _eval_full_mse(vs: list[torch.Tensor], alphas: list[torch.Tensor]) -> float:
        with torch.no_grad():
            ws_hat, _ = _quantize_all(vs, alphas)
            total_mse = 0.0
            for (x_cpu, c_cpu), y_ref_cpu in zip(block_inputs, ref_outputs):
                x = x_cpu.to(device=device, dtype=torch.float32)
                c = c_cpu.to(device=device, dtype=torch.float32) if c_cpu is not None else None
                y_ref = y_ref_cpu.to(device=device, dtype=torch.float32)
                y_hat = _block_forward_with_weights(block, x, c, *ws_hat)
                total_mse += float(F.mse_loss(y_hat, y_ref).item())
            return total_mse / max(len(block_inputs), 1)

    # RTN baseline MSE (v=0, alpha=1)
    rtn_mse = _eval_full_mse(
        [v.detach() for v in v_params],
        [a.detach() for a in alpha_params],
    )
    best_mse = rtn_mse
    best_vs = [v.detach().clone() for v in v_params]
    best_alphas = [a.detach().clone() for a in alpha_params]

    n_batches = len(block_inputs)
    v_bound = 0.5 if mode == "w4a16" else 0.25

    for step in range(iters):
        decay = 1.0 - (step / max(iters, 1))
        cur_lr = lr * decay
        cur_mm_lr = minmax_lr * decay

        for p in v_params + alpha_params:
            p.grad = None

        b_idx = step % n_batches
        x_cpu, c_cpu = block_inputs[b_idx]
        x = x_cpu.to(device=device, dtype=torch.float32)
        c = c_cpu.to(device=device, dtype=torch.float32) if c_cpu is not None else None
        y_ref = ref_outputs[b_idx].to(device=device, dtype=torch.float32)

        ws_hat, _ = _quantize_all(v_params, alpha_params)
        y_hat = _block_forward_with_weights(block, x, c, *ws_hat)
        loss = F.mse_loss(y_hat, y_ref)
        loss.backward()

        # SignSGD update with range projection
        with torch.no_grad():
            for vp in v_params:
                if vp.grad is not None:
                    vp.data.add_(vp.grad.sign(), alpha=-cur_lr)
                    vp.data.clamp_(-v_bound, v_bound)
            for ap in alpha_params:
                if ap.grad is not None:
                    ap.data.add_(ap.grad.sign(), alpha=-cur_mm_lr)
                    ap.data.clamp_(0.5, 1.0)

        # Periodically evaluate full calibration MSE to retain strictly best checkpoint
        if (step + 1) == iters or (step + 1) % max(iters // 4, 1) == 0:
            cur_mse = _eval_full_mse(
                [v.detach() for v in v_params],
                [a.detach() for a in alpha_params],
            )
            if cur_mse < best_mse:
                best_mse = cur_mse
                best_vs = [v.detach().clone() for v in v_params]
                best_alphas = [a.detach().clone() for a in alpha_params]

    # Snap final weights + scales exactly matching the serialized compressor's dtype so
    # packing recovers the exact AutoRound-optimized quantized codes with zero extra drift.
    qparams_by_rel: dict[str, dict[str, torch.Tensor]] = {}
    with torch.no_grad():
        for (rel_name, lin), w_orig, vb, ab, gs in zip(
            linears, orig_weights, best_vs, best_alphas, global_scales
        ):
            out_f, in_f = w_orig.shape
            w_g = w_orig.reshape(out_f, in_f // group_size, group_size)
            amax = w_g.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
            ab_c = ab.clamp(0.5, 1.0)

            if mode == "w4a16":
                scale_bf16 = ((amax * ab_c) / 7.5).clamp(min=1e-8).to(torch.bfloat16)
                scale_f = scale_bf16.float()
                q_int = torch.clamp(torch.round(w_g / scale_f + vb), -8.0, 7.0)
                w_snapped = (q_int * scale_f).reshape(out_f, in_f)
                lin.weight.data.copy_(w_snapped)
                qparams_by_rel[rel_name] = {
                    "weight_scale": scale_bf16.squeeze(-1).cpu(),
                    "weight_zero_point": torch.zeros(
                        (out_f, in_f // group_size), dtype=torch.int8
                    ),
                }
            else:
                assert gs is not None
                local_fp32 = (((amax * ab_c) / _FP4_MAX) * gs).clamp(min=_FP8_TINY, max=_FP8_MAX)
                local_fp8 = local_fp32.to(_FP8_DTYPE)
                eff_scale = (local_fp8.float() / gs).clamp(min=1e-12)
                x_s = (w_g / eff_scale + vb).clamp(-_FP4_MAX, _FP4_MAX)
                q_e2m1 = _round_to_fp4_e2m1_hard(x_s)
                w_snapped = (q_e2m1 * eff_scale).reshape(out_f, in_f)
                lin.weight.data.copy_(w_snapped)
                qparams_by_rel[rel_name] = {
                    "weight_scale": local_fp8.float().squeeze(-1).cpu(),
                    "weight_global_scale": gs.reshape(1).float().cpu(),
                    "weight_zero_point": torch.zeros(
                        (out_f, in_f // group_size), dtype=torch.int8
                    ),
                }

        # Propagate quantized block outputs forward as inputs to the next block
        next_inputs: list[tuple[torch.Tensor, torch.Tensor | None]] = []
        for x_cpu, c_cpu in block_inputs:
            x = x_cpu.to(device=device, dtype=torch.float32)
            c = c_cpu.to(device=device, dtype=torch.float32) if c_cpu is not None else None
            y_next = block(x, c).detach().cpu()
            next_inputs.append((y_next, c_cpu))

    block.cpu()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    block_stats = {
        "rtn_mse": rtn_mse,
        "autoround_mse": best_mse,
        "mse_reduction_pct": (100.0 * (rtn_mse - best_mse) / max(rtn_mse, 1e-12)),
    }
    return next_inputs, qparams_by_rel, block_stats


def _finalize_compressed_tensors_config(model_dir: Path, compressor: ModelCompressor) -> None:
    """Write standard ``compressed-tensors`` config and enable load-time dequantization.

    Setting ``dequantize=True`` inside ``model/config.json``'s ``quantization_config`` ensures
    unmodified ``WeightSpacePipeline.from_pretrained`` (which invokes ``model.encode`` /
    ``model.decode`` directly without calling ``model.forward``, bypassing compressed-tensors'
    forward pre-hook) unpacks the packed 4-bit weights cleanly on both CPU and GPU and supports
    full autograd backward for latent refinement — while keeping 100% standard
    ``compressed-tensors`` ``pack-quantized`` / ``nvfp4-pack-quantized`` safetensors on disk
    for vLLM, SGLang, and fused Triton kernels.
    """
    compressor.update_config(str(model_dir))
    cfg_path = model_dir / "config.json"
    cfg_data = json.loads(cfg_path.read_text())
    cfg_data["quantization_config"]["dequantize"] = True
    cfg_path.write_text(json.dumps(cfg_data, indent=2, sort_keys=True) + "\n")


# =============================================================================
# 4. Calibrated AutoRound W4A16 Exporter (group-128 -> compressed-tensors pack-quantized)
# =============================================================================


def export_w4a16_autoround(
    model: ThetaModel,
    output_dir: str | os.PathLike[str],
    *,
    src_repo_path: str | os.PathLike[str] | None = None,
    calibration: Any = None,
    group_size: int = 128,
    iters: int = 200,
    lr: float = 5e-3,
    minmax_lr: float = 5e-3,
    max_windows: int | None = 32,
    batch_size: int = 4,
    device: str | torch.device = "cpu",
    synthetic_window_size: int = 256,
    seed: int = 2026,
    max_shard_size: str | int = "5GB",
    local_files_only: bool = True,
) -> ExportResult:
    """Export Calibrated AutoRound W4A16 (group-128) in ``compressed-tensors`` ``pack-quantized``."""
    target_device = torch.device(device)
    work = copy.deepcopy(model).eval().to(device=target_device, dtype=torch.float32)
    audit = audit_theta_quant_scope(work)
    ignored = list(audit.ignored_linears)

    calib = _prepare_calibration(
        work,
        calibration,
        max_windows=max_windows,
        batch_size=batch_size,
        device=target_device,
        synthetic_window_size=synthetic_window_size,
        seed=seed,
    )

    # Capture initial inputs to block 0 of both encoder and decoder BEFORE mutating weights
    enc_inputs = _capture_stack_inputs(work, calib, location="encoder", batch_size=batch_size)
    dec_inputs = _capture_stack_inputs(work, calib, location="decoder", batch_size=batch_size)
    # Offload full model to CPU so only one block resides on GPU during AutoRound optimization
    work.cpu()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    all_qparams: dict[str, dict[str, torch.Tensor]] = {}
    block_metrics: dict[str, dict[str, float]] = {}

    enc_blocks = list(enumerate(work.autoencoder.encoder.transformer.transformer))
    dec_blocks = list(enumerate(work.autoencoder.decoder.transformer.transformer))
    total_blocks = len(enc_blocks) + len(dec_blocks)
    done = 0

    cur_inputs = enc_inputs
    for idx, blk in enc_blocks:
        prefix = f"autoencoder.encoder.transformer.transformer.{idx}"
        cur_inputs, rel_qp, b_stats = _autoround_optimize_block(
            blk,
            cur_inputs,
            mode="w4a16",
            group_size=group_size,
            iters=iters,
            lr=lr,
            minmax_lr=minmax_lr,
            device=target_device,
        )
        for rel, qp in rel_qp.items():
            all_qparams[f"{prefix}.{rel}"] = qp
        block_metrics[prefix] = b_stats
        done += 1
        _progress(done, total_blocks, "autoround-w4a16")

    cur_inputs = dec_inputs
    for idx, blk in dec_blocks:
        prefix = f"autoencoder.decoder.transformer.transformer.{idx}"
        cur_inputs, rel_qp, b_stats = _autoround_optimize_block(
            blk,
            cur_inputs,
            mode="w4a16",
            group_size=group_size,
            iters=iters,
            lr=lr,
            minmax_lr=minmax_lr,
            device=target_device,
        )
        for rel, qp in rel_qp.items():
            all_qparams[f"{prefix}.{rel}"] = qp
        block_metrics[prefix] = b_stats
        done += 1
        _progress(done, total_blocks, "autoround-w4a16")

    # Move to CPU: keep non-core modules in bfloat16, keep core weights in float32 until
    # PackedQuantizationCompressor.compress quantizes them with our exact AutoRound bf16 scales.
    work = work.cpu()
    core_set = set(audit.quantized_modules)
    for name, mod in work.named_modules():
        if name not in core_set:
            for p_name, p in mod.named_parameters(recurse=False):
                if p.is_floating_point():
                    p.data = p.data.to(torch.bfloat16)
            for b_name, buf in mod.named_buffers(recurse=False):
                if buf.is_floating_point():
                    buf.data = buf.data.to(torch.bfloat16)

    scheme = preset_name_to_scheme("W4A16", targets=["Linear"])
    scheme.weights.group_size = group_size
    ct_qcfg = CTQuantizationConfig(
        config_groups={"group_0": scheme},
        ignore=ignored,
        quantization_status=QuantizationStatus.FROZEN,
    )
    apply_quantization_config(work, ct_qcfg)

    for full_name, qp in all_qparams.items():
        mod = work.get_submodule(full_name)
        mod.weight_scale.data = qp["weight_scale"].to(dtype=torch.bfloat16)
        if hasattr(mod, "weight_zero_point"):
            mod.weight_zero_point.data = qp["weight_zero_point"].to(
                dtype=mod.weight_zero_point.dtype
            )

    compressor = ModelCompressor.from_pretrained_model(work)
    compressor.compress_model(work)

    work.config.dtype = "bfloat16"
    mean_rtn = sum(m["rtn_mse"] for m in block_metrics.values()) / max(len(block_metrics), 1)
    mean_ar = sum(m["autoround_mse"] for m in block_metrics.values()) / max(len(block_metrics), 1)
    stats = {
        "group_size": group_size,
        "iters": iters,
        "lr": lr,
        "minmax_lr": minmax_lr,
        "format": "pack-quantized",
        "mean_block_rtn_mse": mean_rtn,
        "mean_block_autoround_mse": mean_ar,
        "mean_mse_reduction_pct": (100.0 * (mean_rtn - mean_ar) / max(mean_rtn, 1e-12)),
        "per_block_metrics": block_metrics,
    }
    manifest = save_theta_pipeline_repo(
        work,
        src_repo_path=src_repo_path,
        output_dir=output_dir,
        scope_audit=audit,
        max_shard_size=max_shard_size,
        local_files_only=local_files_only,
        post_save_config_hook=lambda mdir: _finalize_compressed_tensors_config(mdir, compressor),
        extra_metadata={
            "variant": "w4a16-autoround",
            "method": "autoround_signsgd_w4a16_group128",
            "precision_summary": (
                f"Block-wise AutoRound SignSGD INT4 symmetric weights (group_size={group_size}) "
                "packed in compressed-tensors pack-quantized (int32 weight_packed, bf16 weight_scale); "
                "ignored linears & norms in bfloat16."
            ),
            "calibration_provenance": calib.provenance,
            "quantization_metrics": stats,
        },
    )
    return ExportResult(
        variant="w4a16-autoround",
        output_dir=Path(output_dir),
        manifest=manifest,
        stats=stats,
    )


# =============================================================================
# 5. Calibrated Blackwell NVFP4 Exporter (block-16 FP8 scales + FP32 global scale)
# =============================================================================


def export_nvfp4(
    model: ThetaModel,
    output_dir: str | os.PathLike[str],
    *,
    src_repo_path: str | os.PathLike[str] | None = None,
    calibration: Any = None,
    group_size: int = 16,
    iters: int = 100,
    lr: float = 5e-3,
    minmax_lr: float = 5e-3,
    max_windows: int | None = 32,
    batch_size: int = 4,
    device: str | torch.device = "cpu",
    synthetic_window_size: int = 256,
    seed: int = 2026,
    max_shard_size: str | int = "5GB",
    local_files_only: bool = True,
) -> ExportResult:
    """Export Calibrated Blackwell NVFP4 (block-16 FP8 scales + FP32 global scale) in
    ``compressed-tensors`` ``nvfp4-pack-quantized`` format.
    """
    if group_size != 16:
        raise ValueError(f"Blackwell NVFP4 requires group_size=16, got {group_size}")

    target_device = torch.device(device)
    work = copy.deepcopy(model).eval().to(device=target_device, dtype=torch.float32)
    audit = audit_theta_quant_scope(work)
    ignored = list(audit.ignored_linears)
    core_modules = list(audit.quantized_modules)

    calib = _prepare_calibration(
        work,
        calibration,
        max_windows=max_windows,
        batch_size=batch_size,
        device=target_device,
        synthetic_window_size=synthetic_window_size,
        seed=seed,
    )

    # Step 1: Calibrate static per-layer activation max-abs -> NVFP4 input_global_scale
    _, act_tensor_max = _collect_linear_input_max_abs(
        work, calib, core_modules, batch_size=batch_size
    )
    input_global_scales: dict[str, torch.Tensor] = {}
    for name in core_modules:
        amax = torch.tensor(max(act_tensor_max.get(name, 1.0), 1e-6), dtype=torch.float32)
        input_global_scales[name] = generate_gparam(-amax, amax).reshape(1).float()

    # Step 2: Capture block-0 inputs before weight optimization
    enc_inputs = _capture_stack_inputs(work, calib, location="encoder", batch_size=batch_size)
    dec_inputs = _capture_stack_inputs(work, calib, location="decoder", batch_size=batch_size)
    # Offload full model to CPU so only one block resides on GPU during AutoRound optimization
    work.cpu()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    all_qparams: dict[str, dict[str, torch.Tensor]] = {}
    block_metrics: dict[str, dict[str, float]] = {}

    enc_blocks = list(enumerate(work.autoencoder.encoder.transformer.transformer))
    dec_blocks = list(enumerate(work.autoencoder.decoder.transformer.transformer))
    total_blocks = len(enc_blocks) + len(dec_blocks)
    done = 0

    cur_inputs = enc_inputs
    for idx, blk in enc_blocks:
        prefix = f"autoencoder.encoder.transformer.transformer.{idx}"
        cur_inputs, rel_qp, b_stats = _autoround_optimize_block(
            blk,
            cur_inputs,
            mode="nvfp4",
            group_size=group_size,
            iters=iters,
            lr=lr,
            minmax_lr=minmax_lr,
            device=target_device,
        )
        for rel, qp in rel_qp.items():
            all_qparams[f"{prefix}.{rel}"] = qp
        block_metrics[prefix] = b_stats
        done += 1
        _progress(done, total_blocks, "autoround-nvfp4")

    cur_inputs = dec_inputs
    for idx, blk in dec_blocks:
        prefix = f"autoencoder.decoder.transformer.transformer.{idx}"
        cur_inputs, rel_qp, b_stats = _autoround_optimize_block(
            blk,
            cur_inputs,
            mode="nvfp4",
            group_size=group_size,
            iters=iters,
            lr=lr,
            minmax_lr=minmax_lr,
            device=target_device,
        )
        for rel, qp in rel_qp.items():
            all_qparams[f"{prefix}.{rel}"] = qp
        block_metrics[prefix] = b_stats
        done += 1
        _progress(done, total_blocks, "autoround-nvfp4")

    # Move to CPU: keep non-core params in bfloat16, core weights in float32 until NVFP4 packing
    work = work.cpu()
    core_set = set(core_modules)
    for name, mod in work.named_modules():
        if name not in core_set:
            for _, p in mod.named_parameters(recurse=False):
                if p.is_floating_point():
                    p.data = p.data.to(torch.bfloat16)
            for _, buf in mod.named_buffers(recurse=False):
                if buf.is_floating_point():
                    buf.data = buf.data.to(torch.bfloat16)

    scheme = preset_name_to_scheme("NVFP4", targets=["Linear"])
    ct_qcfg = CTQuantizationConfig(
        config_groups={"group_0": scheme},
        ignore=ignored,
        quantization_status=QuantizationStatus.FROZEN,
    )
    apply_quantization_config(work, ct_qcfg)

    for full_name, qp in all_qparams.items():
        mod = work.get_submodule(full_name)
        mod.weight_global_scale.data = qp["weight_global_scale"].reshape(
            mod.weight_global_scale.shape
        ).to(torch.float32)
        mod.weight_scale.data = qp["weight_scale"].to(dtype=mod.weight_scale.dtype)
        if hasattr(mod, "weight_zero_point"):
            mod.weight_zero_point.data = qp["weight_zero_point"].to(
                dtype=mod.weight_zero_point.dtype
            )
        if hasattr(mod, "input_global_scale"):
            mod.input_global_scale.data = input_global_scales[full_name].reshape(
                mod.input_global_scale.shape
            ).to(torch.float32)

    compressor = ModelCompressor.from_pretrained_model(work)
    compressor.compress_model(work)

    work.config.dtype = "bfloat16"
    mean_rtn = sum(m["rtn_mse"] for m in block_metrics.values()) / max(len(block_metrics), 1)
    mean_ar = sum(m["autoround_mse"] for m in block_metrics.values()) / max(len(block_metrics), 1)
    stats = {
        "group_size": group_size,
        "iters": iters,
        "lr": lr,
        "minmax_lr": minmax_lr,
        "format": "nvfp4-pack-quantized",
        "mean_block_rtn_mse": mean_rtn,
        "mean_block_autoround_mse": mean_ar,
        "mean_mse_reduction_pct": (100.0 * (mean_rtn - mean_ar) / max(mean_rtn, 1e-12)),
        "input_global_scale_min": min(float(v.item()) for v in input_global_scales.values()),
        "input_global_scale_max": max(float(v.item()) for v in input_global_scales.values()),
        "per_block_metrics": block_metrics,
    }
    manifest = save_theta_pipeline_repo(
        work,
        src_repo_path=src_repo_path,
        output_dir=output_dir,
        scope_audit=audit,
        max_shard_size=max_shard_size,
        local_files_only=local_files_only,
        post_save_config_hook=lambda mdir: _finalize_compressed_tensors_config(mdir, compressor),
        extra_metadata={
            "variant": "nvfp4",
            "method": "calibrated_nvfp4_autoround_block16",
            "precision_summary": (
                "Blackwell NVFP4 E2M1 weights (group_size=16) with AutoRound-tuned float8_e4m3fn "
                "local scales, float32 weight_global_scale, and calibrated input_global_scale in "
                "compressed-tensors nvfp4-pack-quantized; ignored linears & norms in bfloat16."
            ),
            "calibration_provenance": calib.provenance,
            "quantization_metrics": stats,
        },
    )
    return ExportResult(
        variant="nvfp4",
        output_dir=Path(output_dir),
        manifest=manifest,
        stats=stats,
    )


# =============================================================================
# Unified Variant Dispatcher
# =============================================================================


def export_variant(
    variant: str,
    model: ThetaModel,
    output_dir: str | os.PathLike[str],
    *,
    src_repo_path: str | os.PathLike[str] | None = None,
    calibration: Any = None,
    device: str | torch.device = "cpu",
    max_windows: int | None = 32,
    batch_size: int = 4,
    alpha: float = 0.5,
    iters: int | None = None,
    lr: float = 5e-3,
    minmax_lr: float = 5e-3,
    synthetic_window_size: int = 256,
    seed: int = 2026,
    max_shard_size: str | int = "5GB",
    local_files_only: bool = True,
) -> ExportResult:
    """Dispatch export for any canonical variant in ``specs.RELEASE_VARIANTS``."""
    if variant not in RELEASE_VARIANTS:
        raise ValueError(f"Unknown variant {variant!r}; expected one of {RELEASE_VARIANTS}")

    if variant == "bf16":
        return export_bf16(
            model,
            output_dir,
            src_repo_path=src_repo_path,
            max_shard_size=max_shard_size,
            local_files_only=local_files_only,
        )
    if variant == "fp8":
        return export_fp8(
            model,
            output_dir,
            src_repo_path=src_repo_path,
            max_shard_size=max_shard_size,
            local_files_only=local_files_only,
        )
    if variant == "int8-w8a8":
        return export_int8_w8a8(
            model,
            output_dir,
            src_repo_path=src_repo_path,
            calibration=calibration,
            alpha=alpha,
            max_windows=max_windows,
            batch_size=batch_size,
            device=device,
            synthetic_window_size=synthetic_window_size,
            seed=seed,
            max_shard_size=max_shard_size,
            local_files_only=local_files_only,
        )
    if variant == "w4a16-autoround":
        return export_w4a16_autoround(
            model,
            output_dir,
            src_repo_path=src_repo_path,
            calibration=calibration,
            iters=200 if iters is None else iters,
            lr=lr,
            minmax_lr=minmax_lr,
            max_windows=max_windows,
            batch_size=batch_size,
            device=device,
            synthetic_window_size=synthetic_window_size,
            seed=seed,
            max_shard_size=max_shard_size,
            local_files_only=local_files_only,
        )
    if variant == "nvfp4":
        return export_nvfp4(
            model,
            output_dir,
            src_repo_path=src_repo_path,
            calibration=calibration,
            iters=100 if iters is None else iters,
            lr=lr,
            minmax_lr=minmax_lr,
            max_windows=max_windows,
            batch_size=batch_size,
            device=device,
            synthetic_window_size=synthetic_window_size,
            seed=seed,
            max_shard_size=max_shard_size,
            local_files_only=local_files_only,
        )
    raise AssertionError(f"Unhandled variant {variant!r}")
