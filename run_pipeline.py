"""End-to-end production pipeline runner for quantized Theta Hugging Face releases.

Stages (resumable & idempotent):
  1. ``export-cpu``  : Export bf16 & fp8 checkpoints (no calibration needed)
  2. ``export-gpu``  : Calibrate & export int8-w8a8 (SmoothQuant), w4a16-autoround, nvfp4
  3. ``eval-recon``  : Official 7-network Blog §5.2–5.3 reconstruction, 10-step refine & embedding eval
  4. ``eval-lopt``   : Official Blog §5.4 SmallCNN CIFAR-10 latent optimization benchmark
  5. ``bench``       : Exclusive-GPU CUDA-event latency, throughput & VRAM benchmark (+ theta_kernels)
  6. ``cards``       : Generate publication-grade HF README.md model cards from verified JSON results
  7. ``publish``     : Validate & publish to ``<namespace>/<backbone>-<variant>`` + Hub verify
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

import torch
from theta import WeightSpacePipeline
from theta.modeling import ThetaModel

from calibration import DEFAULT_CALIBRATION_OUTPUT
from cards.generator import write_model_card
from cards.publish import publish_release, verify_hub_roundtrip
from eval.latent_opt import run_latent_opt_eval
from eval.reconstruction import evaluate_reconstruction_suite
from quantize.exporters import export_variant
from quantize.packaging import verify_reloaded_pipeline
from specs import DEFAULT_HF_NAMESPACE, OFFICIAL_BACKBONES, RELEASE_VARIANTS, hf_repo_id
from theta_kernels.bench import benchmark_kernels

ROOT = Path(__file__).resolve().parent
EXPORTS_DIR = ROOT / "exports"
RESULTS_DIR = ROOT / "artifacts" / "results"


def _clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _parse_list(arg: str, valid: Sequence[str]) -> list[str]:
    if arg == "all":
        return list(valid)
    items = [x.strip() for x in arg.split(",") if x.strip()]
    for x in items:
        if x not in valid:
            raise ValueError(f"Invalid item {x!r}; expected one of {tuple(valid)} or 'all'")
    return items


def _is_exported(repo_dir: Path) -> bool:
    if not (repo_dir / "config.json").is_file():
        return False
    if not (repo_dir / "model" / "config.json").is_file():
        return False
    if not (repo_dir / "quantization_manifest.json").is_file():
        return False
    model_dir = repo_dir / "model"
    has_single = (model_dir / "model.safetensors").is_file()
    has_sharded = (model_dir / "model.safetensors.index.json").is_file()
    return has_single or has_sharded


def stage_export(
    backbones: list[str],
    variants: list[str],
    *,
    device: str,
    calibration: Path,
    max_windows: int,
    batch_size: int,
    autoround_iters_w4: int,
    autoround_iters_nvfp4: int,
    verify: bool,
    force: bool,
) -> None:
    jobs = [(b, v) for b in backbones for v in variants]
    loaded_backbone: str | None = None
    model: ThetaModel | None = None
    src_repo: str | None = None

    for idx, (backbone, variant) in enumerate(jobs, start=1):
        out_dir = EXPORTS_DIR / f"{backbone}-{variant}"
        if not force and _is_exported(out_dir):
            print(f"progress {idx}/{len(jobs)} skip-existing {backbone}-{variant}", flush=True)
            continue

        t0 = time.perf_counter()
        if backbone != loaded_backbone:
            del model
            model = None
            _clear_cuda()
            src_repo = OFFICIAL_BACKBONES[backbone]
            print(f"[export] Loading {src_repo} on CPU...", flush=True)
            model = ThetaModel.from_pretrained(src_repo, local_files_only=True).eval()
            loaded_backbone = backbone

        iters = autoround_iters_w4 if variant == "w4a16-autoround" else (
            autoround_iters_nvfp4 if variant == "nvfp4" else None
        )
        print(f"[export] Starting {backbone}-{variant} on device={device} (iters={iters})...", flush=True)
        res = export_variant(
            variant,
            model,
            out_dir,
            src_repo_path=src_repo,
            calibration=str(calibration) if variant in ("int8-w8a8", "w4a16-autoround", "nvfp4") else None,
            device=device,
            max_windows=max_windows,
            batch_size=batch_size,
            iters=iters,
            local_files_only=True,
        )
        ver_dict: dict[str, Any] | None = None
        if verify:
            # Verify via unmodified WeightSpacePipeline reload + encode/decode/2-step backward
            _clear_cuda()
            rep = verify_reloaded_pipeline(out_dir, device=device, check_backward=True)
            ver_dict = rep.to_dict()
            assert rep.encode_ok and rep.decode_ok and rep.backward_ok
            _clear_cuda()

        dt = time.perf_counter() - t0
        sz_mb = res.manifest["disk_sizes"]["model_safetensors_mb"]
        summary_path = RESULTS_DIR / "exports" / f"{backbone}-{variant}.json"
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(
            json.dumps(
                {
                    "backbone": backbone,
                    "variant": variant,
                    "output_dir": str(out_dir),
                    "model_safetensors_mb": sz_mb,
                    "elapsed_s": round(dt, 2),
                    "stats": res.stats,
                    "verification": ver_dict,
                },
                indent=2,
            )
            + "\n"
        )
        print(
            f"progress {idx}/{len(jobs)} exported {backbone}-{variant} ({sz_mb:.1f} MiB, {dt:.1f}s)",
            flush=True,
        )

    del model
    _clear_cuda()


def stage_eval_recon(
    backbones: list[str],
    variants: list[str],
    *,
    device: str,
    include_fp32_baseline: bool,
    use_theta_kernels: bool,
    force: bool,
) -> None:
    targets: list[tuple[str, str, bool]] = []
    for b in backbones:
        if include_fp32_baseline:
            targets.append((b, "fp32", False))
        for v in variants:
            targets.append((b, v, False))
            if use_theta_kernels and v in ("fp8", "int8-w8a8"):
                targets.append((b, v, True))

    for idx, (backbone, variant, accel) in enumerate(targets, start=1):
        tag = f"{variant}+kernels" if accel else variant
        out_json = RESULTS_DIR / "recon" / f"{backbone}-{tag}.json"
        emb_ref = RESULTS_DIR / "recon" / f"{backbone}-fp32-embeddings.pt"
        if not force and out_json.is_file():
            print(f"progress {idx}/{len(targets)} skip-existing recon {backbone}-{tag}", flush=True)
            continue

        _clear_cuda()
        repo_path = OFFICIAL_BACKBONES[backbone] if variant == "fp32" else str(EXPORTS_DIR / f"{backbone}-{variant}")
        load_kwargs: dict[str, Any] = {}
        if variant == "fp32":
            load_kwargs["local_files_only"] = True
        print(f"[eval-recon] Loading {repo_path} (accel={accel})...", flush=True)
        pipe = WeightSpacePipeline.from_pretrained(repo_path, **load_kwargs)
        # Keep encoder offloaded on 3B FP32 (13 GB) & bf16/w4a16/nvfp4 (6.5 GB) so 24 GB GPUs never OOM during refine
        offload_encoder = (backbone == "theta-3B")
        refine_bs = 1 if backbone == "theta-3B" else 4
        eval_bs = 4 if backbone == "theta-3B" else 8
        if not offload_encoder:
            pipe = pipe.to(device)
        else:
            pipe.model.to("cpu")

        res = evaluate_reconstruction_suite(
            pipe,
            device=device,
            batch_size=eval_bs,
            refine_batch_size=refine_bs,
            refine_steps=10,
            refine_lr=0.05,
            offload_encoder=offload_encoder,
            use_theta_kernels=accel,
            reference_embeddings_path=(emb_ref if variant != "fp32" and emb_ref.is_file() else None),
            save_embeddings_path=(RESULTS_DIR / "recon" / f"{backbone}-{tag}-embeddings.pt"),
            checkpoint_id=hf_repo_id(backbone, variant) if variant != "fp32" else OFFICIAL_BACKBONES[backbone],
            backbone=backbone,
            variant=tag,
        )
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(res, indent=2) + "\n")
        vis = res.get("summary", {}).get("vision_avg_refine_top1")
        nll = res.get("summary", {}).get("gpt2_lm1b_refine_nll")
        cos = res.get("summary", {}).get("mean_embedding_cosine_vs_fp32")
        print(
            f"progress {idx}/{len(targets)} recon {backbone}-{tag} vis_ref={vis} gpt2_nll={nll} emb_cos={cos}",
            flush=True,
        )
        del pipe
        _clear_cuda()


def stage_eval_lopt(
    backbones: list[str],
    variants: list[str],
    *,
    device: str,
    seeds: tuple[int, ...],
    include_fp32_baseline: bool,
    use_theta_kernels: bool,
    force: bool,
) -> None:
    targets: list[tuple[str, str, bool]] = []
    for b in backbones:
        if include_fp32_baseline:
            targets.append((b, "fp32", False))
        for v in variants:
            targets.append((b, v, False))
            if use_theta_kernels and v in ("fp8", "int8-w8a8"):
                targets.append((b, v, True))

    for idx, (backbone, variant, accel) in enumerate(targets, start=1):
        tag = f"{variant}+kernels" if accel else variant
        out_json = RESULTS_DIR / "latent_opt" / f"{backbone}-{tag}.json"
        if not force and out_json.is_file():
            print(f"progress {idx}/{len(targets)} skip-existing lopt {backbone}-{tag}", flush=True)
            continue

        _clear_cuda()
        repo_path = OFFICIAL_BACKBONES[backbone] if variant == "fp32" else str(EXPORTS_DIR / f"{backbone}-{variant}")
        load_kwargs: dict[str, Any] = {"local_files_only": True} if variant == "fp32" else {}
        print(f"[eval-lopt] Loading {repo_path} (accel={accel})...", flush=True)
        pipe = WeightSpacePipeline.from_pretrained(repo_path, **load_kwargs).to(device)
        res = run_latent_opt_eval(
            pipe,
            device=device,
            seeds=seeds,
            use_theta_kernels=accel,
            checkpoint_id=hf_repo_id(backbone, variant) if variant != "fp32" else OFFICIAL_BACKBONES[backbone],
            backbone=backbone,
            variant=tag,
        )
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(res, indent=2) + "\n")
        print(
            f"progress {idx}/{len(targets)} lopt {backbone}-{tag} speedup={res.get('summary', {}).get('median_speedup_over_adam')}",
            flush=True,
        )
        del pipe
        _clear_cuda()


def stage_bench(
    backbones: list[str],
    *,
    device: str,
    batch_size: int,
    gpu_tag: str,
    force: bool,
) -> None:
    bench_variants = (
        "fp32",
        "bf16",
        "bf16+compile",
        "fp8",
        "fp8+kernels",
        "fp8+kernels(fp8-bwd)",
        "int8-w8a8",
        "int8-w8a8+kernels",
        "int8-w8a8+kernels(int8-bwd)",
        "w4a16-autoround",
        "nvfp4",
    )
    for idx, backbone in enumerate(backbones, start=1):
        out_json = RESULTS_DIR / "bench" / f"{backbone}-{gpu_tag}.json"
        if not force and out_json.is_file():
            print(f"progress {idx}/{len(backbones)} skip-existing bench {backbone}-{gpu_tag}", flush=True)
            continue

        _clear_cuda()
        src_repo = OFFICIAL_BACKBONES[backbone]
        print(f"[bench] Loading base {src_repo} for {gpu_tag} benchmarking...", flush=True)
        base_model = ThetaModel.from_pretrained(src_repo, local_files_only=True).eval()

        def _resolve_repo(variant_name: str, _b: str = backbone) -> str | None:
            cand = EXPORTS_DIR / f"{_b}-{variant_name}"
            return str(cand) if _is_exported(cand) else None

        bs = batch_size if backbone != "theta-3B" else min(batch_size, 2)
        rows = benchmark_kernels(
            base_model=base_model,
            variants=bench_variants,
            workloads=("encode", "decode", "refine", "latent_opt"),
            batch_size=bs,
            window_size=2048,
            device=device,
            warmup=3,
            iters=10,
            refine_steps=10,
            repo_resolver=_resolve_repo,
        )
        gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
        payload = {
            "backbone": backbone,
            "gpu_tag": gpu_tag,
            "gpu_name": gpu_name,
            "batch_size": bs,
            "window_size": 2048,
            "results": [asdict(r) for r in rows],
        }
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"progress {idx}/{len(backbones)} bench {backbone}-{gpu_tag} ({len(rows)} rows)", flush=True)
        del base_model
        _clear_cuda()


def stage_cards(
    backbones: list[str],
    variants: list[str],
    *,
    namespace: str,
    gpu_tag: str,
) -> None:
    jobs = [(b, v) for b in backbones for v in variants]
    for idx, (backbone, variant) in enumerate(jobs, start=1):
        repo_dir = EXPORTS_DIR / f"{backbone}-{variant}"
        if not _is_exported(repo_dir):
            raise FileNotFoundError(f"Cannot build card: missing exported repo at {repo_dir}")
        manifest = json.loads((repo_dir / "quantization_manifest.json").read_text())

        fp32_recon_path = RESULTS_DIR / "recon" / f"{backbone}-fp32.json"
        recon_path = RESULTS_DIR / "recon" / f"{backbone}-{variant}.json"
        recon_kernels_path = RESULTS_DIR / "recon" / f"{backbone}-{variant}+kernels.json"
        lopt_path = RESULTS_DIR / "latent_opt" / f"{backbone}-{variant}.json"
        lopt_kernels_path = RESULTS_DIR / "latent_opt" / f"{backbone}-{variant}+kernels.json"
        bench_path = RESULTS_DIR / "bench" / f"{backbone}-{gpu_tag}.json"
        extra_bench_paths = sorted(
            p
            for p in (RESULTS_DIR / "bench").glob(f"{backbone}-*.json")
            if p.name != bench_path.name
        )

        fp32_eval_res = json.loads(fp32_recon_path.read_text()) if fp32_recon_path.is_file() else None
        eager_eval_res = json.loads(recon_path.read_text()) if recon_path.is_file() else None
        is_kernels_eval = False
        if variant == "int8-w8a8" and recon_kernels_path.is_file():
            eval_res = json.loads(recon_kernels_path.read_text())
            is_kernels_eval = True
        else:
            eval_res = eager_eval_res

        if variant == "int8-w8a8" and lopt_kernels_path.is_file():
            lopt_res = json.loads(lopt_kernels_path.read_text())
        else:
            lopt_res = json.loads(lopt_path.read_text()) if lopt_path.is_file() else None

        bench_res = json.loads(bench_path.read_text()) if bench_path.is_file() else None
        extra_benches = [json.loads(p.read_text()) for p in extra_bench_paths]

        card_path = write_model_card(
            repo_dir / "README.md",
            backbone=backbone,
            variant=variant,
            namespace=namespace,
            manifest=manifest,
            eval_results=eval_res,
            fp32_eval_results=fp32_eval_res,
            eager_eval_results=eager_eval_res,
            is_kernels_eval=is_kernels_eval,
            latent_opt_results=lopt_res,
            bench_results=bench_res,
            extra_bench_results=extra_benches or None,
        )
        print(f"progress {idx}/{len(jobs)} card {card_path}", flush=True)


def stage_publish(
    backbones: list[str],
    variants: list[str],
    *,
    namespace: str,
    private: bool,
    dry_run: bool,
    verify_load_pipeline: bool,
) -> None:
    jobs = [(b, v) for b in backbones for v in variants]
    reports: list[dict[str, Any]] = []
    for idx, (backbone, variant) in enumerate(jobs, start=1):
        repo_dir = EXPORTS_DIR / f"{backbone}-{variant}"
        rep = publish_release(
            repo_dir,
            backbone=backbone,
            variant=variant,
            namespace=namespace,
            private=private,
            dry_run=dry_run,
            verify=(not dry_run),
            verify_load_pipeline=verify_load_pipeline,
        )
        reports.append(rep)
        print(
            f"progress {idx}/{len(jobs)} publish {rep['repo_id']} private={rep['private']} uploaded={rep['uploaded']}",
            flush=True,
        )
    out_path = RESULTS_DIR / "publish_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(reports, indent=2) + "\n")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="End-to-end quantized Theta HF release orchestrator.")
    parser.add_argument(
        "--stage",
        required=True,
        choices=["export-cpu", "export-gpu", "eval-recon", "eval-lopt", "bench", "cards", "publish"],
    )
    parser.add_argument("--backbones", default="all", help="Comma list of backbones or 'all'")
    parser.add_argument("--variants", default="all", help="Comma list of variants or 'all'")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--calibration", default=str(DEFAULT_CALIBRATION_OUTPUT))
    parser.add_argument("--max-windows", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--autoround-iters-w4", type=int, default=150)
    parser.add_argument("--autoround-iters-nvfp4", type=int, default=100)
    parser.add_argument("--seeds", default="2001,2002,2003")
    parser.add_argument("--gpu-tag", default="rtx4090")
    parser.add_argument("--namespace", default=DEFAULT_HF_NAMESPACE)
    parser.add_argument("--include-fp32", action="store_true")
    parser.add_argument("--use-theta-kernels", action="store_true")
    parser.add_argument("--verify", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--verify-load-pipeline", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--public", action="store_true", help="Explicitly publish public (default is PRIVATE)")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    # Note: do NOT set USE_HUB_KERNELS=0 globally — transformers' FineGrainedFP8 uses
    # kernels-community/finegrained-fp8 on SM89+ GPUs (ViT eval sets use_kernels=False locally).
    backbones = _parse_list(args.backbones, list(OFFICIAL_BACKBONES.keys()))
    variants = _parse_list(args.variants, list(RELEASE_VARIANTS))

    if args.stage == "export-cpu":
        cpu_vars = [v for v in variants if v in ("bf16", "fp8")]
        stage_export(
            backbones,
            cpu_vars,
            device="cpu",
            calibration=Path(args.calibration),
            max_windows=args.max_windows,
            batch_size=args.batch_size,
            autoround_iters_w4=args.autoround_iters_w4,
            autoround_iters_nvfp4=args.autoround_iters_nvfp4,
            verify=args.verify,
            force=args.force,
        )
    elif args.stage == "export-gpu":
        gpu_vars = [v for v in variants if v in ("int8-w8a8", "w4a16-autoround", "nvfp4")]
        stage_export(
            backbones,
            gpu_vars,
            device=args.device,
            calibration=Path(args.calibration),
            max_windows=args.max_windows,
            batch_size=args.batch_size,
            autoround_iters_w4=args.autoround_iters_w4,
            autoround_iters_nvfp4=args.autoround_iters_nvfp4,
            verify=args.verify,
            force=args.force,
        )
    elif args.stage == "eval-recon":
        stage_eval_recon(
            backbones,
            variants,
            device=args.device,
            include_fp32_baseline=args.include_fp32,
            use_theta_kernels=args.use_theta_kernels,
            force=args.force,
        )
    elif args.stage == "eval-lopt":
        seeds = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip())
        stage_eval_lopt(
            backbones,
            variants,
            device=args.device,
            seeds=seeds,
            include_fp32_baseline=args.include_fp32,
            use_theta_kernels=args.use_theta_kernels,
            force=args.force,
        )
    elif args.stage == "bench":
        stage_bench(
            backbones,
            device=args.device,
            batch_size=args.batch_size,
            gpu_tag=args.gpu_tag,
            force=args.force,
        )
    elif args.stage == "cards":
        stage_cards(
            backbones,
            variants,
            namespace=args.namespace,
            gpu_tag=args.gpu_tag,
        )
    elif args.stage == "publish":
        stage_publish(
            backbones,
            variants,
            namespace=args.namespace,
            private=(not args.public),
            dry_run=args.dry_run,
            verify_load_pipeline=args.verify_load_pipeline,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
