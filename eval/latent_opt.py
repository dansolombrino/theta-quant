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
OFFICIAL_10_SEEDS: tuple[int, ...] = tuple(range(2000, 2010))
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
    eval_forward_builder: Callable[[], Callable[[torch.Tensor], torch.Tensor]] | None = None,
) -> float:
    # When eval_forward_builder is provided, decode weights ONCE per eval instead of 5x (exact!)
    fn = eval_forward_builder() if eval_forward_builder is not None else forward_fn
    correct_t = torch.zeros((), dtype=torch.long, device=y_test.device)
    for i in range(0, len(y_test), chunk_size):
        logits = fn(x_test[i : i + chunk_size])
        correct_t += (logits.argmax(dim=-1) == y_test[i : i + chunk_size]).sum()
    return 100.0 * int(correct_t.item()) / len(y_test)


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
    eval_forward_builder: Callable[[], Callable[[torch.Tensor], torch.Tensor]] | None = None,
) -> dict[str, Any]:
    """Run ``train.ipynb`` optimization loop while tracking step latency and peak VRAM."""
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    optimizer = torch.optim.Adam(params, lr=lr, fused=(device.type == "cuda"))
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
            acc = _eval_test_accuracy(forward_fn, x_test, y_test, eval_forward_builder=eval_forward_builder)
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


class _FusedSmallCNNGatherFn(torch.autograd.Function):
    """Single-kernel Triton gather/scatter for concatenated SmallCNN weights from decoded tokens."""

    @staticmethod
    def forward(
        ctx,
        decoded_tokens: torch.Tensor,
        flat_indices: torch.Tensor,
        mean_vec: torch.Tensor,
        num_elements: int,
    ) -> torch.Tensor:
        from theta_kernels.v5_smallm import fused_smallcnn_gather_weights

        ctx.save_for_backward(flat_indices)
        ctx.num_elements = num_elements
        ctx.orig_shape = decoded_tokens.shape
        return fused_smallcnn_gather_weights(decoded_tokens, flat_indices, mean_vec=mean_vec, out_dtype=torch.float32)

    @staticmethod
    def backward(ctx, grad_flat: torch.Tensor):
        from theta_kernels.v5_smallm import fused_smallcnn_scatter_grad

        (flat_indices,) = ctx.saved_tensors
        grad_tok = fused_smallcnn_scatter_grad(
            grad_flat, flat_indices, num_elements=ctx.num_elements, out_dtype=torch.float32
        )
        return grad_tok.view(ctx.orig_shape), None, None, None


class GraphedLatentOptStep:
    """Full-step CUDA-Graphed latent optimization runner for CIFAR-10 ``SmallCNN``.

    Captures the entire optimization step (batch gather -> shell projection -> explicit
    Theta decoder forward -> ``SmallCNN`` forward + cross-entropy + backward -> explicit
    Theta decoder backward -> exact analytical shell Jacobian backward -> fused capturable
    Adam update -> optional shell re-projection) into two CUDA Graphs sharing one memory
    pool (``_g_step_shell`` and ``_g_step_plain``).

    Reusable across seeds via ``reset_seed(...)`` with zero graph recapture.
    """

    def __init__(
        self,
        graphed_runner: Any,
        latent_net: nn.Module,
        x_train: torch.Tensor,
        y_train: torch.Tensor,
        gpu_gather_idx: dict[str, torch.Tensor],
        gpu_shapes: dict[str, tuple[int, ...]],
        *,
        batch_size: int,
        lr: float,
        radius: float,
        z_init: torch.Tensor,
        base_offset: dict[str, torch.Tensor],
    ) -> None:
        self.graphed_runner = graphed_runner
        self.latent_net = latent_net
        self.x_train = x_train
        self.y_train = y_train
        self.param_names: tuple[str, ...] = tuple(gpu_gather_idx.keys())
        self.gpu_gather_idx = {k: v.detach().contiguous() for k, v in gpu_gather_idx.items()}
        self.gpu_shapes = dict(gpu_shapes)
        self.batch_size = int(batch_size)
        self.lr = float(lr)
        self.radius = float(radius)
        self.device = z_init.device
        self.dec_dtype = graphed_runner.dtype
        self.n_tokens = int(z_init.shape[0])
        self.z_dim = int(z_init.shape[1])

        # Static buffers at fixed GPU addresses across all steps and seeds.
        self.idx_static = torch.arange(self.batch_size, dtype=torch.long, device=self.device)
        self.z_param = nn.Parameter(z_init.detach().float().clone().contiguous())
        self.z_grad_static = torch.zeros_like(self.z_param)
        self.z_param.grad = self.z_grad_static
        self._m_static = torch.zeros_like(self.z_param)
        self._v_static = torch.zeros_like(self.z_param)
        self._step_buf_i32 = torch.zeros((1,), device=self.device, dtype=torch.int32)
        self._inv_norm_static = torch.ones((self.n_tokens,), device=self.device, dtype=torch.float32)
        self.base_offset_static = {
            name: base_offset[name].detach().float().clone().contiguous()
            for name in self.param_names
        }
        # Concatenate all param gather indices & base offsets for 1-kernel v5 gather/scatter!
        self._concat_indices = torch.cat([self.gpu_gather_idx[name] for name in self.param_names], dim=0).contiguous()
        self._concat_base_offset = torch.cat(
            [self.base_offset_static[name].reshape(-1) for name in self.param_names], dim=0
        ).contiguous()
        self._param_slices: list[tuple[str, int, int, tuple[int, ...]]] = []
        off = 0
        for name in self.param_names:
            sz = int(self.gpu_gather_idx[name].numel())
            self._param_slices.append((name, off, off + sz, self.gpu_shapes[name]))
            off += sz
        self._num_decoded_elems = int(self.n_tokens * int(graphed_runner.out_w.shape[0]))

        self._stream = graphed_runner._stream
        self._capture_graphs()
        self._reset_state(z_init, base_offset)

    def matches(
        self,
        *,
        n_tokens: int,
        z_dim: int,
        batch_size: int,
        lr: float,
        radius: float,
        gpu_gather_idx: dict[str, torch.Tensor],
        gpu_shapes: dict[str, tuple[int, ...]],
    ) -> bool:
        if (
            self.n_tokens != n_tokens
            or self.z_dim != z_dim
            or self.batch_size != batch_size
            or self.lr != float(lr)
            or self.radius != float(radius)
            or tuple(gpu_gather_idx.keys()) != self.param_names
            or gpu_shapes != self.gpu_shapes
        ):
            return False
        return all(
            torch.equal(self.gpu_gather_idx[name], gpu_gather_idx[name])
            for name in self.param_names
        )

    def _run_step(self, *, keep_on_shell: bool) -> None:
        from theta_kernels.v5_smallm import fused_shell_bwd_and_adam_step, fused_shell_project_fwd

        x_b = self.x_train.index_select(0, self.idx_static)
        y_b = self.y_train.index_select(0, self.idx_static)

        with torch.no_grad():
            _, inv_norm = fused_shell_project_fwd(
                self.z_param.data,
                self.radius,
                out_dtype=self.dec_dtype,
                z_proj_out=self.graphed_runner.z_static[0],
                inv_norm_out=self._inv_norm_static,
            )
            out_static, saved, xp, mf, rf = self.graphed_runner._run_fwd_explicit(
                self.graphed_runner.z_static
            )

        with torch.enable_grad():
            decoded_in = out_static[0].detach().requires_grad_(True)
            w_flat = _FusedSmallCNNGatherFn.apply(
                decoded_in, self._concat_indices, self._concat_base_offset, self._num_decoded_elems
            )
            weights = {
                name: w_flat[s:e].view(shp) for name, s, e, shp in self._param_slices
            }
            logits = functional_call(self.latent_net, weights, (x_b,))
            loss = F.cross_entropy(logits, y_b)
            d_decoded = torch.autograd.grad(loss, decoded_in)[0]

        with torch.no_grad():
            self.graphed_runner.dout_static.copy_(d_decoded[None].to(self.dec_dtype))
            dz_static = self.graphed_runner._run_bwd_explicit(
                self.graphed_runner.dout_static, saved, xp, mf, rf
            )
            fused_shell_bwd_and_adam_step(
                dz_static[0],
                self.z_param.data,
                inv_norm,
                self._m_static,
                self._v_static,
                self._step_buf_i32,
                lr=self.lr,
                beta1=0.9,
                beta2=0.999,
                eps=1e-8,
                radius=self.radius,
                project_after=keep_on_shell,
                z_out=self.graphed_runner.z_static[0],
                out_dtype=self.dec_dtype,
            )

    def _capture_graphs(self) -> None:
        # 1 warmup pass on default stream to initialize cuDNN Conv2d & Triton autotuners
        # at fixed GPU addresses outside the captured graph pool.
        self._run_step(keep_on_shell=True)
        torch.cuda.synchronize(self.device)

        s = self._stream
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            self._run_step(keep_on_shell=True)
            self._run_step(keep_on_shell=False)
        torch.cuda.current_stream(self.device).wait_stream(s)
        torch.cuda.synchronize(self.device)
        torch.cuda.empty_cache()

        pool = torch.cuda.graphs.graph_pool_handle()

        self._g_step_shell = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._g_step_shell, pool=pool, stream=s):
            self._run_step(keep_on_shell=True)

        self._g_step_plain = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._g_step_plain, pool=pool, stream=s):
            self._run_step(keep_on_shell=False)

        torch.cuda.synchronize(self.device)

    def _reset_state(
        self,
        z_init: torch.Tensor,
        base_offset: dict[str, torch.Tensor],
    ) -> None:
        with torch.no_grad():
            self.z_param.data.copy_(z_init)
            self.z_grad_static.zero_()
            self._m_static.zero_()
            self._v_static.zero_()
            self._step_buf_i32.zero_()
            for name, s, e, _ in self._param_slices:
                self.base_offset_static[name].copy_(base_offset[name])
                self._concat_base_offset[s:e].copy_(base_offset[name].reshape(-1))

    def reset_seed(
        self,
        z_init: torch.Tensor,
        base_offset: dict[str, torch.Tensor],
        positions: torch.Tensor,
        conds: dict[str, list[torch.Tensor]],
    ) -> None:
        """Reset static buffers, Adam moments/step, and decoder conditions in-place for a new seed."""
        self._reset_state(z_init, base_offset)
        self.graphed_runner.update_conditions(positions, conds)

    def step(self, idx: torch.Tensor, *, keep_on_shell: bool) -> None:
        self.idx_static.copy_(idx)
        if keep_on_shell:
            self._g_step_shell.replay()
        else:
            self._g_step_plain.replay()

    @torch.no_grad()
    def eval_forward_builder(self) -> Callable[[torch.Tensor], torch.Tensor]:
        z_s = self.radius * F.normalize(self.z_param.data, dim=-1)
        decoded_tokens = self.graphed_runner(z_s[None].to(self.dec_dtype))[0].float()
        flat = decoded_tokens.reshape(-1)
        weights = {
            name: self.base_offset_static[name]
            + flat.index_select(0, self.gpu_gather_idx[name]).view(self.gpu_shapes[name])
            for name in self.param_names
        }
        return lambda x: functional_call(self.latent_net, weights, (x,))


def _train_loop_graphed(
    step_runner: GraphedLatentOptStep,
    *,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    seed: int,
    device: torch.device,
    batch_size: int = DEFAULT_BATCH_SIZE,
    max_steps: int = DEFAULT_MAX_STEPS,
    eval_every: int = DEFAULT_EVAL_EVERY,
    target_acc: float = DEFAULT_TARGET_ACC,
    shell_steps: int = DEFAULT_SHELL_STEPS,
) -> dict[str, Any]:
    """Run ``train.ipynb`` optimization loop using full-step CUDA Graphs (1 sync per ``eval_every``)."""
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)

    generator = torch.Generator(device=device).manual_seed(seed)
    order = torch.empty(0, dtype=torch.long, device=device)
    used = 0

    start_ev = torch.cuda.Event(enable_timing=True)
    end_ev = torch.cuda.Event(enable_timing=True)

    curve_steps: list[int] = []
    curve_acc: list[float] = []
    best_acc = 0.0
    reached_target = False
    steps_run = 0
    pure_step_time_s = 0.0
    t_wall_start = time.perf_counter()

    step = 0
    while step < max_steps:
        chunk_len = min(eval_every, max_steps - step)
        chunk_steps: list[int] = []
        chunk_indices: list[torch.Tensor] = []
        for _ in range(chunk_len):
            step += 1
            if used + batch_size > len(order):
                order = torch.randperm(len(y_train), generator=generator, device=device)
                used = 0
            chunk_indices.append(order[used : used + batch_size])
            used += batch_size
            chunk_steps.append(step)

        start_ev.record()
        for s_num, idx in zip(chunk_steps, chunk_indices):
            step_runner.step(idx, keep_on_shell=(s_num <= shell_steps))
        end_ev.record()
        torch.cuda.synchronize(device)
        pure_step_time_s += start_ev.elapsed_time(end_ev) / 1000.0
        steps_run = step

        if step % eval_every == 0:
            acc = _eval_test_accuracy(
                lambda x: x,
                x_test,
                y_test,
                eval_forward_builder=step_runner.eval_forward_builder,
            )
            curve_steps.append(step)
            curve_acc.append(round(acc, 3))
            if acc > best_acc:
                best_acc = acc
            if acc >= target_acc:
                reached_target = True
                break

    wall_time_s = time.perf_counter() - t_wall_start
    peak_vram_gib = float(torch.cuda.max_memory_allocated(device) / (1024 ** 3))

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
    offload_encoder: bool = True,
    checkpoint_id: str = "",
    backbone: str = "",
    variant: str = "",
) -> dict[str, Any]:
    """Run multi-seed ``SmallCNN`` CIFAR-10 latent optimization vs Adam weight-space baseline."""
    dev = torch.device(device)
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
    eff_latent_lr = resolve_latent_lr(backbone, latent_lr)
    use_amp = bool(pipeline.config.get("use_amp", False))
    amp_dtype = getattr(torch, pipeline.config.get("amp_dtype", "bfloat16"))

    x_train, y_train, x_test, y_test = load_cifar10_tensors(dev)

    total_runs = len(seeds) * (1 if skip_adam else 2)
    completed_runs = 0
    per_seed: dict[str, dict[str, Any]] = {}
    cached_graphed_runner = None
    cached_step_runner: GraphedLatentOptStep | None = None
    encoder_offloaded = False

    def _set_encoder_device(target_dev: torch.device) -> None:
        nonlocal encoder_offloaded
        ae = getattr(pipeline.model, "autoencoder", None)
        if ae is None or dev.type != "cuda":
            return
        if target_dev.type == "cpu":
            ae.encoder.to(target_dev)
            if hasattr(ae.encoder, "input_layer"):
                ae.encoder.input_layer.to(dev)
            if "encoder" in ae.signal_modules:
                ae.signal_modules["encoder"].to(target_dev)
            if ae.sampler is not None:
                ae.sampler.to(target_dev)
            encoder_offloaded = True
            torch.cuda.empty_cache()
        else:
            ae.encoder.to(dev)
            if "encoder" in ae.signal_modules:
                ae.signal_modules["encoder"].to(dev)
            if ae.sampler is not None:
                ae.sampler.to(dev)
            encoder_offloaded = False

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

        if encoder_offloaded:
            _set_encoder_device(dev)
        with torch.no_grad():
            with torch.autocast(dev.type, enabled=use_amp, dtype=amp_dtype):
                z0 = pipeline.model.encode(
                    [window.tokens], [window.pos], signals=[window.signals]
                )[0].float().to(dev)
        if offload_encoder and dev.type == "cuda":
            _set_encoder_device(torch.device("cpu"))

        radius = float(z0.shape[-1] ** 0.5)

        def shell(z_in: torch.Tensor) -> torch.Tensor:
            return radius * F.normalize(z_in, dim=-1)

        # Precompute exact GPU gather index per parameter tensor (bitwise identical to CPU to_state_dict!)
        token_dim = int(window.tokens.shape[-1])
        idx_tokens_f64 = torch.arange(n_tokens * token_dim, dtype=torch.float64).view(n_tokens, token_dim)
        ref_sd_f64 = {name: val.to(torch.float64) for name, val in state_dict_cpu.items()}
        idx_sd = to_state_dict([Window(idx_tokens_f64, window.mask, window.pos)], ref_sd_f64, pipeline.tokenizer)
        gpu_gather_idx = {name: idx_sd[name].long().reshape(-1).to(dev) for name in w0}
        gpu_shapes = {name: tuple(w0[name].shape) for name in w0}

        autoencoder = getattr(pipeline.model, "autoencoder", None)
        dec_dtype = (
            autoencoder.decoder.output_layer.weight.dtype
            if autoencoder is not None and hasattr(autoencoder.decoder, "output_layer")
            else amp_dtype
        )

        # Precompute constant decoder conditions once per seed and optionally capture CUDA Graph!
        graphed_runner = None
        direct_decoder = None
        dec_conds: dict[str, list[torch.Tensor]] | None = None
        if autoencoder is not None:
            with torch.no_grad():
                dec_sig_names = set(autoencoder._signal_names("decoder")) if hasattr(autoencoder, "_signal_names") else set(signals.keys())
                dec_signals = {k: v.to(dtype=dec_dtype) for k, v in signals.items() if k in dec_sig_names}
                prepared = autoencoder._prepare_signals(dec_signals, "decoder", 1)
                conds = {k: [t.detach() for t in v] for k, v in autoencoder._conditions("decoder", prepared).items()}
                dec_conds = conds
                if use_cuda_graph and dev.type == "cuda":
                    if cached_graphed_runner is not None and cached_graphed_runner.shape == (1, n_tokens, z0.shape[-1]):
                        try:
                            cached_graphed_runner.update_conditions(positions, conds)
                            graphed_runner = cached_graphed_runner
                        except Exception:
                            graphed_runner = None
                    if graphed_runner is None:
                        try:
                            from theta_kernels.accelerate import GraphedThetaDecoder

                            graphed_runner = GraphedThetaDecoder(
                                autoencoder.decoder,
                                z0[None].detach().to(dec_dtype),
                                positions,
                                conds,
                            )
                            cached_graphed_runner = graphed_runner
                            cached_step_runner = None
                        except Exception:
                            graphed_runner = None
                if graphed_runner is None:
                    direct_decoder = (autoencoder.decoder, conds)

        def decode_weights(z_in: torch.Tensor) -> dict[str, torch.Tensor]:
            if graphed_runner is not None:
                decoded_tokens = graphed_runner(z_in[None].to(dec_dtype))[0].float()
            elif direct_decoder is not None:
                dec_mod, conds = direct_decoder
                with torch.autocast(dev.type, enabled=use_amp, dtype=amp_dtype):
                    decoded_tokens = dec_mod(z_in[None].to(dec_dtype), positions, conds)[0].float()
            else:
                with torch.autocast(dev.type, enabled=use_amp, dtype=amp_dtype):
                    decoded_tokens = pipeline.model.decode(
                        z_in[None], positions, signals=signals
                    )[0].float().to(dev)
            flat = decoded_tokens.reshape(-1)
            return {name: flat[gpu_gather_idx[name]].view(gpu_shapes[name]) for name in w0}

        z_init = shell(z0).detach().clone()
        with torch.no_grad():
            init_decoded = decode_weights(z_init)
            base_offset = {name: w0[name] - init_decoded[name] for name in w0}

        step_runner: GraphedLatentOptStep | None = None
        if use_cuda_graph and graphed_runner is not None and dec_conds is not None and dev.type == "cuda":
            if cached_step_runner is not None and cached_step_runner.matches(
                n_tokens=n_tokens,
                z_dim=int(z_init.shape[-1]),
                batch_size=batch_size,
                lr=eff_latent_lr,
                radius=radius,
                gpu_gather_idx=gpu_gather_idx,
                gpu_shapes=gpu_shapes,
            ):
                try:
                    cached_step_runner.reset_seed(z_init, base_offset, positions, dec_conds)
                    step_runner = cached_step_runner
                except Exception:
                    step_runner = None
            if step_runner is None:
                try:
                    step_runner = GraphedLatentOptStep(
                        graphed_runner,
                        SmallCNN().to(dev),
                        x_train,
                        y_train,
                        gpu_gather_idx,
                        gpu_shapes,
                        batch_size=batch_size,
                        lr=eff_latent_lr,
                        radius=radius,
                        z_init=z_init,
                        base_offset=base_offset,
                    )
                    cached_step_runner = step_runner
                except Exception:
                    step_runner = None

        if step_runner is not None:
            latent_res = _train_loop_graphed(
                step_runner,
                x_train=x_train,
                y_train=y_train,
                x_test=x_test,
                y_test=y_test,
                seed=seed,
                device=dev,
                batch_size=batch_size,
                max_steps=max_steps,
                eval_every=eval_every,
                target_acc=target_acc,
                shell_steps=shell_steps,
            )
        else:
            z_param = nn.Parameter(z_init)
            latent_net = SmallCNN().to(dev)

            def latent_forward(x: torch.Tensor) -> torch.Tensor:
                decoded = decode_weights(shell(z_param))
                weights = {name: base_offset[name] + decoded[name] for name in w0}
                return functional_call(latent_net, weights, (x,))

            def eval_forward_builder() -> Callable[[torch.Tensor], torch.Tensor]:
                decoded = decode_weights(shell(z_param))
                weights = {name: base_offset[name] + decoded[name] for name in w0}
                return lambda x: functional_call(latent_net, weights, (x,))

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
                eval_forward_builder=eval_forward_builder,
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

    if cached_step_runner is not None:
        del cached_step_runner
    if cached_graphed_runner is not None:
        del cached_graphed_runner
    if encoder_offloaded:
        _set_encoder_device(dev)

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
    p.add_argument(
        "--official-10-seeds",
        action="store_true",
        help="Use the exact 10 official Blog §5.4 seeds (2000..2009), overriding --seeds.",
    )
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
    p.add_argument("--no-offload-encoder", action="store_true")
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
    seeds = OFFICIAL_10_SEEDS if args.official_10_seeds else tuple(args.seeds)
    result = run_latent_opt_eval(
        pipeline,
        device=args.device,
        seeds=seeds,
        target_acc=args.target_acc,
        batch_size=args.batch_size,
        max_steps=args.max_steps,
        eval_every=args.eval_every,
        shell_steps=args.shell_steps,
        adam_lr=args.adam_lr,
        latent_lr=args.latent_lr,
        skip_adam=args.skip_adam,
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
        offload_encoder=not args.no_offload_encoder,
        checkpoint_id=args.checkpoint,
        backbone=args.backbone,
        variant=args.variant,
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
