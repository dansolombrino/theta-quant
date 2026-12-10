"""Official Latent Optimization benchmark (Weight Space Labs Blog §5.4 / ``notebooks/train.ipynb``).

Compares Adam directly in weight space vs. Adam in the frozen (quantized) Theta decoder's
latent space on CIFAR-10 ``SmallCNN`` across multiple seeds, measuring:
- Steps to reach 66.0% test accuracy and speedup over weight-space Adam
- Pure optimization step wall-clock latency (ms/step) and total wall time (s)
- Peak GPU VRAM (GiB)
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from theta import WeightSpacePipeline
from theta.windowing import Window, to_state_dict
from torch.func import functional_call

from .reconstruction import _maybe_apply_theta_kernels

DEFAULT_SEEDS: tuple[int, ...] = (2001, 2002, 2003)
DEFAULT_TARGET_ACC: float = 66.0
DEFAULT_BATCH_SIZE: int = 128
DEFAULT_MAX_STEPS: int = 10_000
DEFAULT_EVAL_EVERY: int = 10
DEFAULT_SHELL_STEPS: int = 1500
DEFAULT_ADAM_LR: float = 0.003
DEFAULT_LATENT_LR_BY_BACKBONE: dict[str, float] = {
    "theta-3B": 0.02,
    "theta-1B": 0.03,
    "theta-200M": 0.03,
}

# Published official Blog §5.4 / README numbers for CIFAR-10 SmallCNN (median of 10 seeds).
OFFICIAL_LATENT_OPT_BLOG: dict[str, dict[str, Any]] = {
    "adam": {"steps_plain": 7934, "speedup_plain": 1.0},
    "theta-3B": {"steps_plain": 3766, "speedup_plain": 2.11, "latent_lr": 0.02},
    "theta-1B": {"steps_plain": 5037, "speedup_plain": 1.58, "latent_lr": 0.03},
    "theta-200M": {
        "steps_plain": 3534,
        "speedup_plain": 2.25,
        "steps_shell": 2822,
        "speedup_shell": 2.81,
        "latent_lr": 0.03,
    },
}


class SmallCNN(nn.Module):
    """Exact CIFAR-10 ``SmallCNN`` architecture from Weight Space Labs' ``notebooks/train.ipynb``."""

    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2),
            nn.ReLU(),
            nn.Conv2d(16, 32, 3, padding="same"),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding="same"),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(32, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


def load_cifar10_tensors(
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Load normalized CIFAR-10 train (first 11/12, exact ``train.ipynb`` split) and test tensors."""
    mean = torch.tensor((0.4914, 0.4822, 0.4465), dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor((0.2470, 0.2435, 0.2616), dtype=torch.float32).view(1, 3, 1, 1)

    def _split(split: str) -> tuple[torch.Tensor, torch.Tensor]:
        ds = load_dataset("uoft-cs/cifar10", split=split)
        arr = np.stack([np.asarray(row["img"].convert("RGB"), dtype=np.uint8) for row in ds], axis=0)
        x = torch.from_numpy(arr).float().div_(255.0).permute(0, 3, 1, 2)
        x = (x - mean) / std
        y = torch.tensor(ds["label"], dtype=torch.long)
        return x.to(device), y.to(device)

    x_train, y_train = _split("train")
    trim = len(y_train) // 12
    x_train, y_train = x_train[:-trim], y_train[:-trim]
    x_test, y_test = _split("test")
    return x_train, y_train, x_test, y_test


@torch.no_grad()
def _eval_test_accuracy(
    forward_fn: Callable[[torch.Tensor], torch.Tensor],
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    chunk_size: int = 2000,
) -> float:
    correct = 0
    for i in range(0, len(y_test), chunk_size):
        logits = forward_fn(x_test[i : i + chunk_size])
        correct += int((logits.argmax(dim=-1) == y_test[i : i + chunk_size]).sum().item())
    return 100.0 * correct / len(y_test)


def _train_loop(
    params: list[nn.Parameter],
    forward_fn: Callable[[torch.Tensor], torch.Tensor],
    *,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    lr: float,
    seed: int,
    device: torch.device,
    batch_size: int = DEFAULT_BATCH_SIZE,
    max_steps: int = DEFAULT_MAX_STEPS,
    eval_every: int = DEFAULT_EVAL_EVERY,
    target_acc: float = DEFAULT_TARGET_ACC,
    after_step: Callable[[int], None] | None = None,
) -> dict[str, Any]:
    """Run ``train.ipynb`` optimization loop while tracking step latency and peak VRAM."""
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    optimizer = torch.optim.Adam(params, lr=lr)
    generator = torch.Generator(device=device).manual_seed(seed)
    order = torch.empty(0, dtype=torch.long, device=device)
    used = 0

    curve_steps: list[int] = []
    curve_acc: list[float] = []
    best_acc = 0.0
    reached_target = False
    steps_run = 0
    pure_step_time_s = 0.0
    t_wall_start = time.perf_counter()

    for step in range(1, max_steps + 1):
        if used + batch_size > len(order):
            order = torch.randperm(len(y_train), generator=generator, device=device)
            used = 0
        idx = order[used : used + batch_size]
        used += batch_size

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t_step = time.perf_counter()

        loss = F.cross_entropy(forward_fn(x_train[idx]), y_train[idx])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if after_step is not None:
            after_step(step)

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        pure_step_time_s += time.perf_counter() - t_step
        steps_run = step

        if step % eval_every == 0:
            acc = _eval_test_accuracy(forward_fn, x_test, y_test)
            curve_steps.append(step)
            curve_acc.append(round(acc, 3))
            if acc > best_acc:
                best_acc = acc
            if acc >= target_acc:
                reached_target = True
                break

    wall_time_s = time.perf_counter() - t_wall_start
    peak_vram_gib = (
        float(torch.cuda.max_memory_allocated(device) / (1024 ** 3))
        if device.type == "cuda"
        else 0.0
    )

    return {
        "steps": steps_run,
        "reached_target": reached_target,
        "best_test_acc": round(best_acc, 3),
        "final_test_acc": curve_acc[-1] if curve_acc else round(best_acc, 3),
        "ms_per_step": round(1000.0 * pure_step_time_s / max(steps_run, 1), 3),
        "total_wall_time_s": round(wall_time_s, 3),
        "peak_vram_gib": round(peak_vram_gib, 3),
        "curve": {"steps": curve_steps, "test_acc": curve_acc},
    }


def resolve_latent_lr(backbone: str, explicit_lr: float | None = None) -> float:
    if explicit_lr is not None:
        return explicit_lr
    return DEFAULT_LATENT_LR_BY_BACKBONE.get(backbone, 0.03)


def run_latent_opt_eval(
    pipeline: WeightSpacePipeline,
    *,
    device: str | torch.device = "cuda",
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    target_acc: float = DEFAULT_TARGET_ACC,
    batch_size: int = DEFAULT_BATCH_SIZE,
    max_steps: int = DEFAULT_MAX_STEPS,
    eval_every: int = DEFAULT_EVAL_EVERY,
    shell_steps: int = DEFAULT_SHELL_STEPS,
    adam_lr: float = DEFAULT_ADAM_LR,
    latent_lr: float | None = None,
    skip_adam: bool = False,
    use_theta_kernels: bool = False,
    checkpoint_id: str = "",
    backbone: str = "",
    variant: str = "",
) -> dict[str, Any]:
    """Run multi-seed ``SmallCNN`` CIFAR-10 latent optimization vs Adam weight-space baseline."""
    dev = torch.device(device)
    pipeline.to(dev)
    pipeline.model.eval()
    pipeline.model.requires_grad_(False)
    kernels_applied = _maybe_apply_theta_kernels(pipeline, use_theta_kernels)

    eff_latent_lr = resolve_latent_lr(backbone, latent_lr)
    use_amp = bool(pipeline.config.get("use_amp", False))
    amp_dtype = getattr(torch, pipeline.config.get("amp_dtype", "bfloat16"))

    x_train, y_train, x_test, y_test = load_cifar10_tensors(dev)

    total_runs = len(seeds) * (1 if skip_adam else 2)
    completed_runs = 0
    per_seed: dict[str, dict[str, Any]] = {}

    for seed in seeds:
        torch.manual_seed(seed)
        base_net = SmallCNN().to(dev)
        w0 = {name: p.detach().clone() for name, p in base_net.named_parameters()}
        seed_entry: dict[str, Any] = {"seed": seed}

        # 1. Weight-space Adam baseline
        if not skip_adam:
            adam_net = SmallCNN().to(dev)
            adam_net.load_state_dict(w0, strict=True)
            adam_res = _train_loop(
                list(adam_net.parameters()),
                adam_net,
                x_train=x_train,
                y_train=y_train,
                x_test=x_test,
                y_test=y_test,
                lr=adam_lr,
                seed=seed,
                device=dev,
                batch_size=batch_size,
                max_steps=max_steps,
                eval_every=eval_every,
                target_acc=target_acc,
            )
            seed_entry["adam"] = adam_res
            completed_runs += 1
            print(
                f"progress {completed_runs}/{total_runs} seed={seed} adam "
                f"steps={adam_res['steps']} acc={adam_res['final_test_acc']}%",
                flush=True,
            )

        # 2. Frozen Theta latent optimization (exact train.ipynb recipe)
        state_dict_cpu = {name: value.cpu() for name, value in w0.items()}
        full_window = pipeline.prepare_state(state_dict_cpu)[0]
        n_tokens = int(full_window.mask.any(dim=-1).sum().item())
        window = Window(
            tokens=full_window.tokens[:n_tokens],
            mask=full_window.mask[:n_tokens],
            pos=full_window.pos[:n_tokens],
            signals={name: value[:n_tokens] for name, value in full_window.signals.items()},
        )
        positions = window.pos[None].to(dev)
        signals = {name: value[None].to(dev) for name, value in window.signals.items()}

        with torch.no_grad():
            with torch.autocast(dev.type, enabled=use_amp, dtype=amp_dtype):
                z0 = pipeline.model.encode(
                    [window.tokens], [window.pos], signals=[window.signals]
                )[0].float().to(dev)

        radius = float(z0.shape[-1] ** 0.5)

        def shell(z_in: torch.Tensor) -> torch.Tensor:
            return radius * F.normalize(z_in, dim=-1)

        def decode_weights(z_in: torch.Tensor) -> dict[str, torch.Tensor]:
            with torch.autocast(dev.type, enabled=use_amp, dtype=amp_dtype):
                decoded_tokens = pipeline.model.decode(
                    z_in[None], positions, signals=signals
                )[0].float().cpu()
            weights = to_state_dict(
                [Window(decoded_tokens, window.mask, window.pos)],
                state_dict_cpu,
                pipeline.tokenizer,
            )
            return {name: value.to(dev) for name, value in weights.items()}

        z_param = nn.Parameter(shell(z0).clone())
        with torch.no_grad():
            init_decoded = decode_weights(shell(z0))
            base_offset = {name: w0[name] - init_decoded[name] for name in w0}

        latent_net = SmallCNN().to(dev)

        def latent_forward(x: torch.Tensor) -> torch.Tensor:
            decoded = decode_weights(shell(z_param))
            weights = {name: base_offset[name] + decoded[name] for name in w0}
            return functional_call(latent_net, weights, (x,))

        def keep_on_shell(step: int) -> None:
            if step <= shell_steps:
                with torch.no_grad():
                    z_param.copy_(shell(z_param))

        latent_res = _train_loop(
            [z_param],
            latent_forward,
            x_train=x_train,
            y_train=y_train,
            x_test=x_test,
            y_test=y_test,
            lr=eff_latent_lr,
            seed=seed,
            device=dev,
            batch_size=batch_size,
            max_steps=max_steps,
            eval_every=eval_every,
            target_acc=target_acc,
            after_step=keep_on_shell if shell_steps > 0 else None,
        )
        latent_res["n_tokens"] = n_tokens
        seed_entry["latent"] = latent_res

        if "adam" in seed_entry and latent_res["steps"] > 0:
            seed_entry["speedup_over_adam"] = round(
                seed_entry["adam"]["steps"] / latent_res["steps"], 4
            )
        per_seed[str(seed)] = seed_entry

        completed_runs += 1
        print(
            f"progress {completed_runs}/{total_runs} seed={seed} latent "
            f"steps={latent_res['steps']} acc={latent_res['final_test_acc']}% "
            f"ms/step={latent_res['ms_per_step']}",
            flush=True,
        )

    latent_steps = [entry["latent"]["steps"] for entry in per_seed.values()]
    latent_ms = [entry["latent"]["ms_per_step"] for entry in per_seed.values()]
    latent_vram = [entry["latent"]["peak_vram_gib"] for entry in per_seed.values()]
    adam_steps = [entry["adam"]["steps"] for entry in per_seed.values() if "adam" in entry]
    adam_ms = [entry["adam"]["ms_per_step"] for entry in per_seed.values() if "adam" in entry]
    speedups = [
        entry["speedup_over_adam"]
        for entry in per_seed.values()
        if "speedup_over_adam" in entry
    ]

    summary: dict[str, Any] = {
        "num_seeds": len(seeds),
        "target_acc": target_acc,
        "latent_median_steps": round(float(statistics.median(latent_steps)), 1),
        "latent_mean_steps": round(float(statistics.mean(latent_steps)), 1),
        "latent_reached_count": sum(1 for e in per_seed.values() if e["latent"]["reached_target"]),
        "latent_mean_ms_per_step": round(float(statistics.mean(latent_ms)), 3),
        "latent_peak_vram_gib": round(float(max(latent_vram)), 3),
        "adam_median_steps": round(float(statistics.median(adam_steps)), 1) if adam_steps else None,
        "adam_mean_steps": round(float(statistics.mean(adam_steps)), 1) if adam_steps else None,
        "adam_mean_ms_per_step": round(float(statistics.mean(adam_ms)), 3) if adam_ms else None,
        "median_speedup_over_adam": (
            round(float(statistics.median(adam_steps) / statistics.median(latent_steps)), 4)
            if adam_steps and statistics.median(latent_steps) > 0
            else None
        ),
        "mean_per_seed_speedup": round(float(statistics.mean(speedups)), 4) if speedups else None,
    }

    return {
        "schema_version": "theta-hf-latent-opt-v1",
        "metadata": {
            "checkpoint": checkpoint_id,
            "backbone": backbone,
            "variant": variant,
            "device": str(dev),
            "gpu_name": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
            "use_theta_kernels": kernels_applied,
            "seeds": list(seeds),
            "target_acc": target_acc,
            "batch_size": batch_size,
            "max_steps": max_steps,
            "eval_every": eval_every,
            "shell_steps": shell_steps,
            "adam_lr": adam_lr,
            "latent_lr": eff_latent_lr,
        },
        "summary": summary,
        "seeds": per_seed,
    }


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run the official CIFAR-10 SmallCNN latent optimization benchmark (Blog §5.4)."
    )
    p.add_argument("--checkpoint", required=True, help="Local path or HF Hub repo ID for WeightSpacePipeline.")
    p.add_argument("--out", required=True, help="Output JSON path.")
    p.add_argument("--backbone", default="", help="Backbone name (theta-3B, theta-1B, theta-200M).")
    p.add_argument("--variant", default="", help="Variant label.")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    p.add_argument("--target-acc", type=float, default=DEFAULT_TARGET_ACC)
    p.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    p.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS)
    p.add_argument("--eval-every", type=int, default=DEFAULT_EVAL_EVERY)
    p.add_argument("--shell-steps", type=int, default=DEFAULT_SHELL_STEPS)
    p.add_argument("--adam-lr", type=float, default=DEFAULT_ADAM_LR)
    p.add_argument("--latent-lr", type=float, default=None)
    p.add_argument("--skip-adam", action="store_true")
    p.add_argument("--use-amp", action="store_true")
    p.add_argument("--amp-dtype", default="bfloat16", choices=("bfloat16", "float16"))
    p.add_argument("--torch-dtype", default=None, choices=("float32", "bfloat16", "float16"))
    p.add_argument("--use-theta-kernels", action="store_true")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    load_kwargs: dict[str, Any] = {"use_amp": args.use_amp, "amp_dtype": args.amp_dtype}
    if args.torch_dtype is not None:
        load_kwargs["torch_dtype"] = getattr(torch, args.torch_dtype)
    pipeline = WeightSpacePipeline.from_pretrained(args.checkpoint, **load_kwargs)
    result = run_latent_opt_eval(
        pipeline,
        device=args.device,
        seeds=tuple(args.seeds),
        target_acc=args.target_acc,
        batch_size=args.batch_size,
        max_steps=args.max_steps,
        eval_every=args.eval_every,
        shell_steps=args.shell_steps,
        adam_lr=args.adam_lr,
        latent_lr=args.latent_lr,
        skip_adam=args.skip_adam,
        use_theta_kernels=args.use_theta_kernels,
        checkpoint_id=args.checkpoint,
        backbone=args.backbone,
        variant=args.variant,
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
