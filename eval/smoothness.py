"""Official Blog §5.5 Latent-Space Smoothness (Noise Perturbation) Benchmark for Theta.

Reproduces Weight Space Labs' Blog §5.5 experiment:
- Take ``torchvision.models.resnet18(weights="IMAGENET1K_V1")`` (original ImageNet top-1: 69.7%).
- Encode window 0 (its first 41 tensors, ``conv1`` through ``layer2.1.conv1``) to latents ``z0``.
- Compute ``sigma = rms(z0)`` (the root mean square of this model's latents; ~0.95 for Theta-3B).
- Perturb window 0's latents across 21 evenly spaced noise levels ``a in [0.00, 0.40]``:
      ``z_a = (1 - a) * z0 + a * sigma * eps``
  using a single fixed Gaussian sample ``eps ~ N(0, I)`` so every level has the exact same
  noise-to-signal ratio across FP32, BF16, and quantized checkpoints.
- Decode ONLY window 0, keep all remaining windows' weights identical to the original ResNet-18,
  optionally recalibrate BatchNorm statistics on unlabeled training images, and measure
  ImageNet-1k validation top-1 accuracy.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from theta import WeightSpacePipeline
from theta.windowing import Window, to_state_dict
from torchvision.models import ResNet18_Weights, resnet18

from .reconstruction import (
    _build_vision_loaders,
    _encode_windows_fast,
    _maybe_apply_theta_kernels,
    _set_stage_devices,
    _shutdown_loader_cache,
    evaluate_classification_top1,
    recalibrate_batchnorm,
)

# Exact 21 noise levels from Blog §5.5 (0.00, 0.02, ..., 0.40).
DEFAULT_NOISE_LEVELS: tuple[float, ...] = tuple(round(0.02 * i, 4) for i in range(21))

# Published Blog §5.5 reference points for Theta-3B (with KL term, original 69.7%).
OFFICIAL_SMOOTHNESS_BLOG: dict[str, Any] = {
    "original_top1": 69.7,
    "theta-3B_with_kl": {
        "sigma": 0.95,
        "top1_by_a": {
            "0.0": 66.2,
            "0.1": 62.8,
            "0.2": 46.8,
            "0.3": 9.3,
            "0.4": 0.1,
        },
    },
    "theta-3B_no_kl": {
        "sigma": 1.68,
        "top1_by_a": {
            "0.0": 64.2,
            "0.1": 57.5,
            "0.2": 29.2,
            "0.3": 2.2,
            "0.4": 0.1,
        },
    },
}


def perturb_latent_window(
    z0: torch.Tensor,
    eps: torch.Tensor,
    noise_level: float,
    sigma: float,
) -> torch.Tensor:
    """Exact Blog §5.5 latent interpolation: ``(1 - a) * z0 + a * sigma * eps``."""
    a = float(noise_level)
    return (1.0 - a) * z0.float() + (a * float(sigma)) * eps.float()


def compute_smoothness_auc(
    noise_levels: Sequence[float],
    accuracies: Sequence[float],
) -> float:
    """Trapezoidal area under the top-1 accuracy vs. noise level curve, normalized by span."""
    if len(noise_levels) < 2 or len(noise_levels) != len(accuracies):
        return float(np.mean(accuracies)) if accuracies else 0.0
    xs = np.asarray(noise_levels, dtype=np.float64)
    ys = np.asarray(accuracies, dtype=np.float64)
    order = np.argsort(xs)
    xs = xs[order]
    ys = ys[order]
    span = float(xs[-1] - xs[0])
    if span <= 0.0:
        return float(ys.mean())
    trapz = getattr(np, "trapezoid", None) or np.trapz
    return float(trapz(ys, xs) / span)


def evaluate_latent_smoothness(
    pipeline: WeightSpacePipeline,
    *,
    device: str | torch.device = "cuda",
    noise_levels: Sequence[float] = DEFAULT_NOISE_LEVELS,
    bn_recalib_samples: int = 512,
    eval_batch_size: int = 256,
    max_imagenet_samples: int | None = None,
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
    seed: int = 0,
    checkpoint_id: str = "",
    backbone: str = "",
    variant: str = "",
) -> dict[str, Any]:
    """Run the Blog §5.5 ImageNet ResNet-18 window-0 Gaussian perturbation smoothness sweep."""
    dev = torch.device(device)
    t_start = time.perf_counter()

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

    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1).eval()
    orig_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    windows = pipeline.prepare_state(orig_sd)
    w0 = windows[0]

    hf_cache: dict[Any, Any] = {}
    loader_cache: dict[Any, Any] = {}
    graph_cache: dict[Any, Any] | None = {} if (use_cuda_graph and dev.type == "cuda") else None

    try:
        test_loader, bn_loader = _build_vision_loaders(
            "imagenet1k",
            eval_batch_size=eval_batch_size,
            bn_samples=bn_recalib_samples,
            seed=seed,
            max_imagenet_samples=max_imagenet_samples,
            device=dev,
            cache=hf_cache,
            loader_cache=loader_cache,
        )
        orig_top1 = evaluate_classification_top1(model, test_loader, dev)
        model.cpu()

        # Encode ONLY window 0.
        if offload_encoder:
            _set_stage_devices(pipeline, "encode", dev)
        encoded_w0 = _encode_windows_fast(
            pipeline,
            [w0],
            orig_sd,
            device=dev,
            batch_size=1,
            use_cuda_graph=use_cuda_graph,
            graph_cache=graph_cache,
        )
        z0 = encoded_w0.latents[0].detach().float().cpu()
        valid_mask = w0.mask.any(dim=-1)
        z0_valid = z0[valid_mask]
        sigma = float(z0_valid.pow(2).mean().sqrt().item())

        # Single deterministic noise tensor shared across all noise levels & variants.
        gen = torch.Generator(device="cpu").manual_seed(seed)
        eps = torch.randn(z0.shape, generator=gen, dtype=torch.float32)

        if offload_encoder:
            _set_stage_devices(pipeline, "decode", dev)

        levels = [round(float(a), 4) for a in noise_levels]
        curve: list[dict[str, float]] = []
        total = len(levels)

        for idx, a in enumerate(levels, start=1):
            z_a = perturb_latent_window(z0, eps, a, sigma)
            # Decode window 0 tokens only, then combine with untouched original windows[1:]
            # so every weight outside window 0 remains bit-for-bit identical to ResNet-18.
            autoencoder = getattr(pipeline.model, "autoencoder", None)
            use_amp = bool(pipeline.config.get("use_amp", False))
            amp_dtype = getattr(torch, pipeline.config.get("amp_dtype", "bfloat16"))
            dec_dtype = (
                autoencoder.decoder.output_layer.weight.dtype
                if autoencoder is not None and hasattr(autoencoder.decoder, "output_layer")
                else amp_dtype
            )
            with torch.inference_mode():
                with torch.autocast(dev.type, enabled=use_amp, dtype=amp_dtype):
                    tok_w0 = pipeline.model.decode(
                        z_a.unsqueeze(0).to(dtype=dec_dtype),
                        w0.pos.unsqueeze(0),
                        signals={k: v.unsqueeze(0) for k, v in w0.signals.items()},
                        batch_size=1,
                    )[0].float().cpu()
            merged_windows = [Window(tokens=tok_w0, mask=w0.mask, pos=w0.pos), *windows[1:]]
            recon_sd = to_state_dict(merged_windows, orig_sd, pipeline.tokenizer)

            recon_model = copy.deepcopy(model)
            recon_model.load_state_dict(recon_sd, strict=True)
            if bn_loader is not None:
                recalibrate_batchnorm(recon_model, bn_loader, dev)
            top1 = evaluate_classification_top1(recon_model, test_loader, dev)
            del recon_model

            curve.append({"a": a, "top1_acc": round(top1, 4)})
            print(f"progress {idx}/{total} a={a:.2f} top1={top1:.2f}%", flush=True)
    finally:
        _shutdown_loader_cache(loader_cache)
        if graph_cache:
            graph_cache.clear()
            if dev.type == "cuda":
                torch.cuda.empty_cache()

    accs = [row["top1_acc"] for row in curve]
    by_key = {f"{row['a']:.2f}": row["top1_acc"] for row in curve}
    summary = {
        "original_top1": round(orig_top1, 4),
        "latent_rms_sigma": round(sigma, 6),
        "num_levels": len(curve),
        "mean_top1_acc": round(float(np.mean(accs)), 4),
        "normalized_auc": round(compute_smoothness_auc(levels, accs), 4),
        "top1_at_0.00": by_key.get("0.00"),
        "top1_at_0.10": by_key.get("0.10"),
        "top1_at_0.20": by_key.get("0.20"),
        "top1_at_0.30": by_key.get("0.30"),
        "top1_at_0.40": by_key.get("0.40"),
        "total_wall_time_s": round(time.perf_counter() - t_start, 2),
    }

    return {
        "schema_version": "theta-hf-smoothness-v1",
        "metadata": {
            "checkpoint": checkpoint_id,
            "backbone": backbone,
            "variant": variant,
            "device": str(dev),
            "gpu_name": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
            "use_theta_kernels": kernels_applied,
            "bn_recalib_samples": bn_recalib_samples,
            "max_imagenet_samples": max_imagenet_samples,
            "seed": seed,
            "num_windows_total": len(windows),
            "window0_valid_tokens": int(valid_mask.sum().item()),
        },
        "summary": summary,
        "curve": curve,
    }


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run the official Blog §5.5 ResNet-18 window-0 latent smoothness benchmark."
    )
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--backbone", default="")
    p.add_argument("--variant", default="")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--bn-samples", type=int, default=512)
    p.add_argument("--eval-batch-size", type=int, default=256)
    p.add_argument("--max-imagenet-samples", type=int, default=None)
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

    result = evaluate_latent_smoothness(
        pipeline,
        device=args.device,
        bn_recalib_samples=args.bn_samples,
        eval_batch_size=args.eval_batch_size,
        max_imagenet_samples=args.max_imagenet_samples,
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
