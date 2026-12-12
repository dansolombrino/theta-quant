"""Standalone GPU/CPU benchmark suite for Theta quantized checkpoints & fused kernels.

Measures CUDA-event warmed-up latency (``ms/window``), throughput (``windows/s``),
peak VRAM (``MiB``), and numerical parity (``max_abs_err``, ``cos_sim``, ``grad_cos_sim``)
across precision/kernel variants for:
- ``encode``: Encoder forward pass on ``[B, 2048, 256]`` weight token windows
- ``decode``: Decoder forward pass on ``[B, 2048, 128]`` latent windows
- ``refine``: 10-step forward+backward latent refinement loop (``latents.requires_grad_(True)``)
- ``latent_opt``: 126-token SmallCNN latent optimization step (decode + downstream loss + bwd)

Usage (when a GPU is free)::

    python -m theta_kernels.bench --backbone theta-3B --batch-size 4 \\
        --variants bf16 bf16+compile fp8+kernels int8-w8a8+kernels int8-w8a8+kernels(int8-bwd)
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .accelerate import accelerate_theta

ALL_BENCH_VARIANTS: tuple[str, ...] = (
    "fp32",
    "bf16",
    "bf16+compile",
    "fp8",
    "fp8+kernels",
    "fp8+kernels(fp8-bwd)",
    "fp8+kernels(fp8-bwd,low-mem)",
    "int8-w8a8",
    "int8-w8a8+kernels",
    "int8-w8a8+kernels(int8-bwd)",
    "int8-w8a8+kernels(int8-bwd,low-mem)",
    "w4a16-autoround",
    "w4a16-autoround+w4a8",
    "w4a16-autoround+w4a8-g64",
    "nvfp4",
    "nvfp4+w4a8",
    "nvfp4+w4a8-g64",
)
ALL_WORKLOADS: tuple[str, ...] = (
    "encode",
    "decode",
    "refine",
    "latent_opt",
)


@dataclass
class BenchmarkResult:
    variant: str
    workload: str
    device: str
    batch_size: int
    window_size: int
    latency_ms_per_window: float
    throughput_windows_per_sec: float
    peak_vram_mib: float
    max_abs_err: Optional[float] = None
    cos_sim: Optional[float] = None
    grad_cos_sim: Optional[float] = None
    status: str = "ok"
    note: str = ""


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _reset_vram(device: torch.device) -> None:
    if device.type == "cuda":
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)


def _peak_vram_mib(device: torch.device) -> float:
    if device.type == "cuda":
        return float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
    return 0.0


def _time_fn(
    fn: Callable[[], Any],
    device: torch.device,
    warmup: int = 3,
    iters: int = 10,
) -> tuple[float, float, Any]:
    """Return ``(mean_ms, peak_vram_mib, last_result)`` using CUDA events on GPU or perf_counter on CPU."""
    last = None
    for _ in range(warmup):
        last = fn()
    _sync(device)
    _reset_vram(device)

    if device.type == "cuda":
        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)
        start_ev.record()
        for _ in range(iters):
            last = fn()
        end_ev.record()
        torch.cuda.synchronize(device)
        elapsed_ms = float(start_ev.elapsed_time(end_ev)) / max(iters, 1)
    else:
        t0 = time.perf_counter()
        for _ in range(iters):
            last = fn()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / max(iters, 1)

    return elapsed_ms, _peak_vram_mib(device), last


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().cpu().float().reshape(-1)
    bf = b.detach().cpu().float().reshape(-1)
    if af.norm() == 0 or bf.norm() == 0:
        return 1.0 if torch.allclose(af, bf) else 0.0
    return float(F.cosine_similarity(af, bf, dim=0).item())


def _max_abs_err(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.detach().cpu().float() - b.detach().cpu().float()).abs().max().item())


def _make_synthetic_inputs(
    batch_size: int,
    window_size: int,
    device: torch.device,
    dtype: torch.dtype,
    seed: int = 42,
) -> dict[str, Any]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    tokens = torch.randn((batch_size, window_size, 256), generator=gen, dtype=torch.float32)
    latents = torch.randn((batch_size, window_size, 128), generator=gen, dtype=torch.float32)
    positions = torch.randint(0, 64, (batch_size, window_size, 3), generator=gen, dtype=torch.long)
    lape = torch.randn((batch_size, window_size, 512), generator=gen, dtype=torch.float32)
    desc = torch.randn((batch_size, 512), generator=gen, dtype=torch.float32)
    target_tokens = torch.randn((batch_size, window_size, 256), generator=gen, dtype=torch.float32)

    return {
        "tokens": tokens.to(device=device, dtype=dtype),
        "latents": latents.to(device=device, dtype=dtype),
        "positions": positions.to(device=device),
        "enc_signals": {"lape": lape.to(device=device, dtype=dtype)},
        "dec_signals": {
            "lape": lape.to(device=device, dtype=dtype),
            "description": desc.to(device=device, dtype=dtype),
        },
        "target_tokens": target_tokens.to(device=device, dtype=dtype),
    }


def _run_encode_once(autoencoder: nn.Module, inp: dict[str, Any]) -> torch.Tensor:
    with torch.inference_mode():
        prepared = autoencoder._prepare_signals(inp["enc_signals"], "encoder", inp["tokens"].shape[0])
        conds = autoencoder._conditions("encoder", prepared)
        z = autoencoder.encoder(inp["tokens"], inp["positions"], conds)
        if autoencoder.sampler is not None:
            z = autoencoder.sampler(z)
        return z


def _run_decode_once(autoencoder: nn.Module, inp: dict[str, Any]) -> torch.Tensor:
    with torch.inference_mode():
        prepared = autoencoder._prepare_signals(inp["dec_signals"], "decoder", inp["latents"].shape[0])
        conds = autoencoder._conditions("decoder", prepared)
        return autoencoder.decoder(inp["latents"], inp["positions"], conds)


def _run_refine_steps(
    autoencoder: nn.Module,
    inp: dict[str, Any],
    steps: int = 10,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run ``steps`` forward+backward refinement iterations on latents and return ``(decoded, first_grad)``."""
    z = inp["latents"].detach().clone().requires_grad_(True)
    opt = torch.optim.Adam([z], lr=1e-2)
    target = inp["target_tokens"]
    with torch.no_grad():
        prepared = autoencoder._prepare_signals(inp["dec_signals"], "decoder", z.shape[0])
        conds = {
            target: [t.detach() for t in tensors]
            for target, tensors in autoencoder._conditions("decoder", prepared).items()
        }

    first_grad: Optional[torch.Tensor] = None
    decoded = target
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        decoded = autoencoder.decoder(z, inp["positions"], conds)
        loss = F.mse_loss(decoded.float(), target.float())
        loss.backward()
        if first_grad is None and z.grad is not None:
            first_grad = z.grad.detach().clone()
        opt.step()

    assert first_grad is not None
    return decoded.detach(), first_grad


def _run_latent_opt_step(
    autoencoder: nn.Module,
    inp: dict[str, Any],
    active_tokens: int = 126,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run one 126-token SmallCNN-style latent optimization step (decode + downstream loss + bwd)."""
    z = inp["latents"][:1].detach().clone().requires_grad_(True)
    pos = inp["positions"][:1]
    dec_sig = {k: v[:1] for k, v in inp["dec_signals"].items()}
    prepared = autoencoder._prepare_signals(dec_sig, "decoder", 1)
    conds = autoencoder._conditions("decoder", prepared)

    decoded = autoencoder.decoder(z, pos, conds)
    # Downstream SmallCNN proxy loss over the active 126 weight tokens
    n_tok = min(active_tokens, decoded.shape[1])
    w_slice = decoded[:, :n_tok, :].float()
    loss = (w_slice.pow(2).mean() - 0.1 * w_slice.mean())
    loss.backward()
    assert z.grad is not None
    return decoded[:, :n_tok, :].detach(), z.grad.detach().clone()


def _prepare_variant_model(
    base_model: nn.Module,
    variant: str,
    device: torch.device,
    repo_resolver: Optional[Callable[[str], Optional[str]]] = None,
) -> tuple[nn.Module, torch.dtype]:
    """Instantiate or transform a ``ThetaModel`` for ``variant``."""
    from theta import ThetaModel

    if repo_resolver is not None:
        base_variant = variant.split("+", 1)[0]
        repo_path = repo_resolver(variant) or repo_resolver(base_variant)
        if repo_path is not None:
            model = ThetaModel.from_pretrained(repo_path).eval().to(device)
            model.requires_grad_(False)
            if variant == "fp8+kernels":
                accelerate_theta(model, mode="fp8", backward_mode="bf16", fuse_ops=True, fp8_repack_per_channel=True, fp8_sm89_f16_accum=True, attention_mode="sage")
            elif variant == "fp8+kernels(fp8-bwd)":
                accelerate_theta(model, mode="fp8", backward_mode="fp8", fuse_ops=True, fp8_repack_per_channel=True, fp8_sm89_f16_accum=True, attention_mode="sage")
            elif variant == "fp8+kernels(fp8-bwd,low-mem)":
                accelerate_theta(model, mode="fp8", backward_mode="fp8", fuse_ops=True, fp8_repack_per_channel=True, fp8_sm89_f16_accum=True, attention_mode="sage", low_memory=True)
            elif variant == "int8-w8a8+kernels":
                accelerate_theta(model, mode="int8", backward_mode="bf16", fuse_ops=True, attention_mode="sage")
            elif variant == "int8-w8a8+kernels(int8-bwd)":
                accelerate_theta(model, mode="int8", backward_mode="int8", fuse_ops=True, attention_mode="sage")
            elif variant == "int8-w8a8+kernels(int8-bwd,low-mem)":
                accelerate_theta(model, mode="int8", backward_mode="int8", fuse_ops=True, attention_mode="sage", low_memory=True)
            elif variant in ("w4a16-autoround+w4a8", "nvfp4+w4a8"):
                accelerate_theta(model, mode="w4a8", backward_mode="w4a8", fuse_ops=True, attention_mode="sage")
            elif variant in ("w4a16-autoround+w4a8-g64", "nvfp4+w4a8-g64"):
                accelerate_theta(model, mode="w4a8", backward_mode="w4a8", fuse_ops=True, attention_mode="sage", w4_group_size=64)
            elif variant == "bf16+compile":
                accelerate_theta(model, mode="bf16", fuse_ops=True, compile_mode="default")
            dtype = model.autoencoder.decoder.output_layer.weight.dtype
            return model, dtype
    # In-memory synthetic / cloned transformation from base_model
    model = copy.deepcopy(base_model).eval()
    if variant == "fp32":
        model = model.to(device=device, dtype=torch.float32)
        return model, torch.float32
    if variant == "bf16":
        model = model.to(device=device, dtype=torch.bfloat16)
        return model, torch.bfloat16
    if variant == "bf16+compile":
        model = model.to(device=device, dtype=torch.bfloat16)
        accelerate_theta(model, mode="bf16", fuse_ops=True, compile_mode="default")
        return model, torch.bfloat16
    if variant == "fp8":
        model = model.to(device=device, dtype=torch.bfloat16)
        accelerate_theta(model, mode="fp8", backward_mode="bf16", fuse_ops=False)
        return model, torch.bfloat16
    if variant == "fp8+kernels":
        model = model.to(device=device, dtype=torch.bfloat16)
        model.requires_grad_(False)
        accelerate_theta(model, mode="fp8", backward_mode="bf16", fuse_ops=True, fp8_repack_per_channel=True, fp8_sm89_f16_accum=True, attention_mode="sage")
        return model, torch.bfloat16
    if variant == "fp8+kernels(fp8-bwd)":
        model = model.to(device=device, dtype=torch.bfloat16)
        model.requires_grad_(False)
        accelerate_theta(model, mode="fp8", backward_mode="fp8", fuse_ops=True, fp8_repack_per_channel=True, fp8_sm89_f16_accum=True, attention_mode="sage")
        return model, torch.bfloat16
    if variant == "fp8+kernels(fp8-bwd,low-mem)":
        model = model.to(device=device, dtype=torch.bfloat16)
        model.requires_grad_(False)
        accelerate_theta(model, mode="fp8", backward_mode="fp8", fuse_ops=True, fp8_repack_per_channel=True, fp8_sm89_f16_accum=True, attention_mode="sage", low_memory=True)
        return model, torch.bfloat16
    if variant == "int8-w8a8":
        model = model.to(device=device, dtype=torch.bfloat16)
        accelerate_theta(model, mode="int8", backward_mode="bf16", fuse_ops=False)
        return model, torch.bfloat16
    if variant == "int8-w8a8+kernels":
        model = model.to(device=device, dtype=torch.bfloat16)
        model.requires_grad_(False)
        accelerate_theta(model, mode="int8", backward_mode="bf16", fuse_ops=True, attention_mode="sage")
        return model, torch.bfloat16
    if variant == "int8-w8a8+kernels(int8-bwd)":
        model = model.to(device=device, dtype=torch.bfloat16)
        model.requires_grad_(False)
        accelerate_theta(model, mode="int8", backward_mode="int8", fuse_ops=True, attention_mode="sage")
        return model, torch.bfloat16
    if variant == "int8-w8a8+kernels(int8-bwd,low-mem)":
        model = model.to(device=device, dtype=torch.bfloat16)
        model.requires_grad_(False)
        accelerate_theta(model, mode="int8", backward_mode="int8", fuse_ops=True, attention_mode="sage", low_memory=True)
        return model, torch.bfloat16
    if variant in ("w4a16-autoround+w4a8", "nvfp4+w4a8"):
        model = model.to(device=device, dtype=torch.bfloat16)
        model.requires_grad_(False)
        accelerate_theta(model, mode="w4a8", backward_mode="w4a8", fuse_ops=True, attention_mode="sage")
        return model, torch.bfloat16
    if variant in ("w4a16-autoround+w4a8-g64", "nvfp4+w4a8-g64"):
        model = model.to(device=device, dtype=torch.bfloat16)
        model.requires_grad_(False)
        accelerate_theta(model, mode="w4a8", backward_mode="w4a8", fuse_ops=True, attention_mode="sage", w4_group_size=64)
        return model, torch.bfloat16
    if variant in ("w4a16-autoround", "nvfp4"):
        raise NotImplementedError(
            f"Variant {variant!r} requires a pre-quantized checkpoint supplied via repo_resolver."
        )


def benchmark_kernels(
    base_model: Optional[nn.Module] = None,
    variants: Sequence[str] = ALL_BENCH_VARIANTS,
    workloads: Sequence[str] = ALL_WORKLOADS,
    batch_size: int = 2,
    window_size: int = 2048,
    device: str = "cuda",
    warmup: int = 3,
    iters: int = 10,
    refine_steps: int = 10,
    repo_resolver: Optional[Callable[[str], Optional[str]]] = None,
) -> list[BenchmarkResult]:
    """Run the Theta kernel benchmark matrix and return structured ``BenchmarkResult`` entries."""
    dev = torch.device(device)
    if base_model is None:
        from theta import ThetaConfig, ThetaModel

        base_model = ThetaModel(ThetaConfig(d_model=256, num_layers=1)).eval()

    # Compute reference outputs/gradients in bf16 (or fp32 if requested first) for parity checks
    ref_dtype = torch.float32 if "fp32" in variants else torch.bfloat16
    ref_model = copy.deepcopy(base_model).eval().to(device=dev, dtype=ref_dtype)
    ref_model.requires_grad_(False)
    is_large_3b = sum(p.numel() for p in ref_model.parameters()) > 1_500_000_000
    ref_inp = _make_synthetic_inputs(batch_size, window_size, dev, ref_dtype)
    ref_outputs: dict[str, Any] = {}
    if "encode" in workloads:
        ref_outputs["encode"] = _run_encode_once(ref_model.autoencoder, ref_inp).detach().cpu()
    if is_large_3b and ref_dtype == torch.float32 and dev.type == "cuda":
        ref_model.autoencoder.encoder.to("cpu")
        if "encoder" in ref_model.autoencoder.signal_modules:
            ref_model.autoencoder.signal_modules["encoder"].to("cpu")
        if ref_model.autoencoder.sampler is not None:
            ref_model.autoencoder.sampler.to("cpu")
        torch.cuda.empty_cache()
    if "decode" in workloads:
        ref_outputs["decode"] = _run_decode_once(ref_model.autoencoder, ref_inp).detach().cpu()
    if "refine" in workloads:
        ro, rg = _run_refine_steps(ref_model.autoencoder, ref_inp, steps=refine_steps)
        ref_outputs["refine"] = (ro.detach().cpu(), rg.detach().cpu())
    if "latent_opt" in workloads:
        lo, lg = _run_latent_opt_step(ref_model.autoencoder, ref_inp)
        ref_outputs["latent_opt"] = (lo.detach().cpu(), lg.detach().cpu())
    del ref_model
    _reset_vram(dev)

    results: list[BenchmarkResult] = []
    total_units = len(variants) * len(workloads)
    done_units = 0

    for variant in variants:
        try:
            model, dtype = _prepare_variant_model(base_model, variant, dev, repo_resolver=repo_resolver)
        except Exception as exc:
            for wl in workloads:
                done_units += 1
                results.append(
                    BenchmarkResult(
                        variant=variant,
                        workload=wl,
                        device=str(dev),
                        batch_size=batch_size,
                        window_size=window_size,
                        latency_ms_per_window=0.0,
                        throughput_windows_per_sec=0.0,
                        peak_vram_mib=0.0,
                        status="skipped",
                        note=str(exc),
                    )
                )
                print(f"progress {done_units}/{total_units} {variant}:{wl} (skipped)", flush=True)
            continue

        inp = _make_synthetic_inputs(batch_size, window_size, dev, dtype)
        ae = model.autoencoder
        model.requires_grad_(False)
        offloaded_enc = False

        for wl in workloads:
            done_units += 1
            try:
                if is_large_3b and variant == "fp32" and dev.type == "cuda" and wl != "encode" and not offloaded_enc:
                    ae.encoder.to("cpu")
                    if "encoder" in ae.signal_modules:
                        ae.signal_modules["encoder"].to("cpu")
                    if ae.sampler is not None:
                        ae.sampler.to("cpu")
                    torch.cuda.empty_cache()
                    offloaded_enc = True
                if wl == "encode":
                    ms, vram, out = _time_fn(lambda: _run_encode_once(ae, inp), dev, warmup=warmup, iters=iters)
                    ms_per_win = ms / batch_size
                    max_err = _max_abs_err(out, ref_outputs["encode"])
                    cs = _cos_sim(out, ref_outputs["encode"])
                    gcs = None
                elif wl == "decode":
                    ms, vram, out = _time_fn(lambda: _run_decode_once(ae, inp), dev, warmup=warmup, iters=iters)
                    ms_per_win = ms / batch_size
                    max_err = _max_abs_err(out, ref_outputs["decode"])
                    cs = _cos_sim(out, ref_outputs["decode"])
                    gcs = None
                elif wl == "refine":
                    ms, vram, (out, grad) = _time_fn(
                        lambda: _run_refine_steps(ae, inp, steps=refine_steps),
                        dev,
                        warmup=max(1, warmup // 2),
                        iters=max(1, iters // 2),
                    )
                    ms_per_win = ms / batch_size
                    ref_out, ref_grad = ref_outputs["refine"]
                    max_err = _max_abs_err(out, ref_out)
                    cs = _cos_sim(out, ref_out)
                    gcs = _cos_sim(grad, ref_grad)
                elif wl == "latent_opt":
                    ms, vram, (out, grad) = _time_fn(
                        lambda: _run_latent_opt_step(ae, inp),
                        dev,
                        warmup=warmup,
                        iters=iters,
                    )
                    ms_per_win = ms
                    ref_out, ref_grad = ref_outputs["latent_opt"]
                    max_err = _max_abs_err(out, ref_out)
                    cs = _cos_sim(out, ref_out)
                    gcs = _cos_sim(grad, ref_grad)
                else:
                    raise ValueError(f"Unknown workload {wl!r}")

                tput = 1000.0 / ms_per_win if ms_per_win > 0 else 0.0
                results.append(
                    BenchmarkResult(
                        variant=variant,
                        workload=wl,
                        device=str(dev),
                        batch_size=batch_size,
                        window_size=window_size,
                        latency_ms_per_window=ms_per_win,
                        throughput_windows_per_sec=tput,
                        peak_vram_mib=vram,
                        max_abs_err=max_err,
                        cos_sim=cs,
                        grad_cos_sim=gcs,
                    )
                )
            except Exception as exc:
                results.append(
                    BenchmarkResult(
                        variant=variant,
                        workload=wl,
                        device=str(dev),
                        batch_size=batch_size,
                        window_size=window_size,
                        latency_ms_per_window=0.0,
                        throughput_windows_per_sec=0.0,
                        peak_vram_mib=0.0,
                        status="error",
                        note=str(exc),
                    )
                )
            print(f"progress {done_units}/{total_units} {variant}:{wl}", flush=True)

        del model
        _reset_vram(dev)

    return results


def format_markdown_table(results: Sequence[BenchmarkResult]) -> str:
    header = (
        "| Variant | Workload | ms/win | win/s | Peak VRAM (MiB) | Max Abs Err | Cos Sim | Grad Cos Sim | Status |\n"
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |"
    )
    rows = [header]
    for r in results:
        err_s = f"{r.max_abs_err:.4e}" if r.max_abs_err is not None else "-"
        cs_s = f"{r.cos_sim:.6f}" if r.cos_sim is not None else "-"
        gcs_s = f"{r.grad_cos_sim:.6f}" if r.grad_cos_sim is not None else "-"
        rows.append(
            f"| {r.variant} | {r.workload} | {r.latency_ms_per_window:.2f} | "
            f"{r.throughput_windows_per_sec:.2f} | {r.peak_vram_mib:.1f} | "
            f"{err_s} | {cs_s} | {gcs_s} | {r.status} |"
        )
    return "\n".join(rows)


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Benchmark Theta quantized variants and fused kernels.")
    p.add_argument("--backbone", type=str, default=None, help="HF repo or local path for base ThetaModel.")
    p.add_argument("--d-model", type=int, default=256, help="Synthetic ThetaConfig d_model if --backbone omitted.")
    p.add_argument("--num-layers", type=int, default=1, help="Synthetic ThetaConfig num_layers if --backbone omitted.")
    p.add_argument("--variants", nargs="+", default=list(ALL_BENCH_VARIANTS))
    p.add_argument("--workloads", nargs="+", default=list(ALL_WORKLOADS))
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--window-size", type=int, default=2048)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--iters", type=int, default=10)
    p.add_argument("--refine-steps", type=int, default=10)
    p.add_argument("--json-out", type=Path, default=None)
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = _parse_args(argv)
    from theta import ThetaConfig, ThetaModel

    if args.backbone is not None:
        base_model = ThetaModel.from_pretrained(args.backbone).eval()
    else:
        base_model = ThetaModel(ThetaConfig(d_model=args.d_model, num_layers=args.num_layers)).eval()

    results = benchmark_kernels(
        base_model=base_model,
        variants=args.variants,
        workloads=args.workloads,
        batch_size=args.batch_size,
        window_size=args.window_size,
        device=args.device,
        warmup=args.warmup,
        iters=args.iters,
        refine_steps=args.refine_steps,
    )
    print("\n" + format_markdown_table(results))
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps([asdict(r) for r in results], indent=2) + "\n")


if __name__ == "__main__":  # pragma: no cover
    main()
