"""Unified CLI for quantizing and exporting production Hugging Face Theta checkpoints.

Examples (run from ``hf_release/``):

    # Export FineGrainedFP8 for theta-3B using CUDA:
    python -m quantize.cli --backbone theta-3B --variant fp8 \\
        --output-dir exports/theta-3B-fp8 --device cuda

    # Export calibrated AutoRound W4A16 using the verified calibration corpus:
    python -m quantize.cli --backbone theta-3B --variant w4a16-autoround \\
        --calibration artifacts/calibration_windows.pt \\
        --output-dir exports/theta-3B-w4a16-autoround --device cuda

    # Fast self-contained CPU smoke test on a synthetic ThetaModel(d_model=256, num_layers=1):
    CUDA_VISIBLE_DEVICES="" python -m quantize.cli --tiny-test --variant all \\
        --output-dir /tmp/theta-tiny-exports --device cpu

    # Dry-run scope audit without writing checkpoints:
    CUDA_VISIBLE_DEVICES="" python -m quantize.cli --tiny-test --variant fp8 \\
        --output-dir /tmp/theta-dry --dry-run
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import torch
from theta.configuration import ThetaConfig
from theta.modeling import ThetaModel

try:
    from hf_release.calibration import DEFAULT_CALIBRATION_OUTPUT
except ImportError:
    try:
        from calibration import DEFAULT_CALIBRATION_OUTPUT
    except ImportError:
        DEFAULT_CALIBRATION_OUTPUT = (
            Path(__file__).resolve().parent.parent / "artifacts" / "calibration_windows.pt"
        )

try:
    from hf_release.specs import OFFICIAL_BACKBONES, RELEASE_VARIANTS, audit_theta_quant_scope
except ImportError:
    from specs import OFFICIAL_BACKBONES, RELEASE_VARIANTS, audit_theta_quant_scope

from .exporters import export_variant
from .packaging import verify_reloaded_pipeline

_CALIBRATED_VARIANTS = frozenset({"int8-w8a8", "w4a16-autoround", "nvfp4"})


def _resolve_device(device_arg: str) -> str:
    if device_arg == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device_arg


def _resolve_variants(variant_arg: str) -> list[str]:
    if variant_arg == "all":
        return list(RELEASE_VARIANTS)
    variants = [v.strip() for v in variant_arg.split(",") if v.strip()]
    for v in variants:
        if v not in RELEASE_VARIANTS:
            raise ValueError(
                f"Unknown variant {v!r}; expected one of {RELEASE_VARIANTS} or 'all'"
            )
    return variants


def _load_backbone(
    backbone_arg: str,
    *,
    tiny_test: bool,
    local_files_only: bool,
) -> tuple[ThetaModel, str | None]:
    if tiny_test:
        torch.manual_seed(0)
        model = ThetaModel(ThetaConfig(d_model=256, num_layers=1)).eval()
        return model, None

    repo_or_path = OFFICIAL_BACKBONES.get(backbone_arg, backbone_arg)
    is_local = Path(repo_or_path).is_dir()
    kwargs = {} if is_local else {"local_files_only": local_files_only}
    model = ThetaModel.from_pretrained(repo_or_path, **kwargs).eval()
    return model, repo_or_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m quantize.cli",
        description="Quantize and export Hugging Face drop-in WeightSpacePipeline Theta checkpoints.",
    )
    parser.add_argument(
        "--backbone",
        default="theta-3B",
        help=(
            f"Backbone key ({', '.join(OFFICIAL_BACKBONES)}) or local pipeline repo path "
            "(ignored when --tiny-test is set)."
        ),
    )
    parser.add_argument(
        "--variant",
        default="fp8",
        help=(
            f"Variant to export: one of {', '.join(RELEASE_VARIANTS)}, a comma-separated list, "
            "or 'all'."
        ),
    )
    parser.add_argument(
        "--calibration",
        type=str,
        default=str(DEFAULT_CALIBRATION_OUTPUT),
        help=(
            "Path to saved calibration_windows.pt corpus (default: "
            f"{DEFAULT_CALIBRATION_OUTPUT}). Ignored for --tiny-test unless --use-calibration-in-tiny is set."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Destination directory (for multiple variants, writes <output-dir>/<variant>).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Compute device for calibration/optimization: 'cpu', 'cuda', or 'auto'.",
    )
    parser.add_argument(
        "--max-windows",
        type=int,
        default=32,
        help="Maximum number of calibration windows to use (default: 32).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Batch size during activation/block calibration (default: 4).",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.5,
        help="SmoothQuant migration strength alpha in [0, 1] for int8-w8a8 (default: 0.5).",
    )
    parser.add_argument(
        "--iters",
        type=int,
        default=None,
        help="AutoRound SignSGD iterations per block (default: 200 for w4a16-autoround, 100 for nvfp4; 12 in --tiny-test).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=5e-3,
        help="AutoRound rounding offset SignSGD learning rate (default: 5e-3).",
    )
    parser.add_argument(
        "--minmax-lr",
        type=float,
        default=5e-3,
        help="AutoRound clipping factor SignSGD learning rate (default: 5e-3).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=2026,
        help="Deterministic random seed (default: 2026).",
    )
    parser.add_argument(
        "--max-shard-size",
        type=str,
        default="5GB",
        help="Maximum safetensors shard size (default: 5GB).",
    )
    parser.add_argument(
        "--allow-download",
        action="store_true",
        help="Allow downloading source backbone files from HF Hub if not already cached locally.",
    )
    parser.add_argument(
        "--tiny-test",
        action="store_true",
        help="Run against a synthetic ThetaModel(d_model=256, num_layers=1) with fast synthetic calibration.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Audit quantization scope and print the export plan without running quantization or writing files.",
    )
    parser.add_argument(
        "--verify",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Verify exported checkpoint(s) via unmodified WeightSpacePipeline.from_pretrained (default: True).",
    )
    parser.add_argument(
        "--check-backward",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="During --verify, also run 2 steps of Adam latent refinement backward pass (default: True).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    variants = _resolve_variants(args.variant)
    device = _resolve_device(args.device)
    local_files_only = not args.allow_download

    model, src_repo = _load_backbone(
        args.backbone,
        tiny_test=args.tiny_test,
        local_files_only=local_files_only,
    )
    audit = audit_theta_quant_scope(model)

    calibration_input: str | None
    if args.tiny_test:
        calibration_input = None
    else:
        calib_path = Path(args.calibration)
        needs_calib = any(v in _CALIBRATED_VARIANTS for v in variants)
        if needs_calib and not calib_path.is_file():
            raise FileNotFoundError(
                f"Calibration corpus not found at {calib_path}. "
                "Generate it via `python -m calibration.corpus` or pass --calibration <path>."
            )
        calibration_input = str(calib_path) if calib_path.is_file() else None

    out_root = Path(args.output_dir)
    plan = {
        "backbone": "synthetic-tiny(d_model=256,num_layers=1)" if args.tiny_test else args.backbone,
        "source_repo": src_repo,
        "variants": variants,
        "device": device,
        "calibration": calibration_input or "synthetic_fallback",
        "output_dir": str(out_root),
        "total_params": audit.total_params,
        "quantized_params": audit.quantized_params,
        "quantized_fraction": round(audit.quantized_fraction, 6),
        "num_quantized_modules": len(audit.quantized_modules),
        "num_ignored_linears": len(audit.ignored_linears),
    }

    if args.dry_run:
        print(json.dumps({"dry_run": True, "plan": plan}, indent=2), flush=True)
        return 0

    multi = len(variants) > 1
    summaries: list[dict] = []
    for idx, variant in enumerate(variants, start=1):
        target_dir = (out_root / variant) if multi else out_root
        iters = args.iters
        if iters is None and args.tiny_test:
            iters = 12
        max_win = min(args.max_windows, 2) if args.tiny_test else args.max_windows
        synth_len = 64 if args.tiny_test else 256

        print(f"progress {idx}/{len(variants)} export-{variant}", flush=True)
        result = export_variant(
            variant,
            model,
            target_dir,
            src_repo_path=src_repo,
            calibration=calibration_input,
            device=device,
            max_windows=max_win,
            batch_size=args.batch_size,
            alpha=args.alpha,
            iters=iters,
            lr=args.lr,
            minmax_lr=args.minmax_lr,
            synthetic_window_size=synth_len,
            seed=args.seed,
            max_shard_size=args.max_shard_size,
            local_files_only=local_files_only,
        )

        entry = {
            "variant": variant,
            "output_dir": str(result.output_dir),
            "model_safetensors_bytes": result.manifest["disk_sizes"]["model_safetensors_bytes"],
            "stats": result.stats,
        }
        if args.verify:
            report = verify_reloaded_pipeline(
                result.output_dir,
                device=device,
                check_backward=args.check_backward,
            )
            entry["verification"] = report.to_dict()
        summaries.append(entry)

    print(json.dumps({"dry_run": False, "plan": plan, "results": summaries}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
