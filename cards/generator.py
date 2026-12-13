"""Publication-grade Hugging Face model card generator for quantized Theta checkpoints.

Follows 2026 Hugging Face Hub metadata standards:
- ``license: mit``
- ``base_model: weightspacelabs/<backbone>``
- ``base_model_relation: quantized`` for quantized variants (omitted for ``bf16`` pure
  precision cast, since HF Hub only permits ``quantized | adapter | finetune | merge``)
- ``library_name: pytorch`` and ``pipeline_tag: other``
- Structured tags for Theta, weight-space learning, quantization format, and runtime library
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml

from eval.latent_opt import OFFICIAL_LATENT_OPT_BLOG
from eval.reconstruction import EVAL_NETWORK_NAMES, EVAL_NETWORK_SPECS, OFFICIAL_BLOG_RESULTS
from specs import (
    DEFAULT_HF_NAMESPACE,
    EVAL_EXCLUSION_PATTERNS,
    OFFICIAL_BACKBONES,
    RELEASE_VARIANTS,
    hf_repo_id,
)

# Allowed Hugging Face Hub values for ``base_model_relation``.
HF_ALLOWED_BASE_MODEL_RELATIONS: frozenset[str] = frozenset(
    {"quantized", "adapter", "finetune", "merge"}
)

# Default parameter counts & FP32 disk sizes from hf_release/artifacts/backbone_audit.json.
DEFAULT_BACKBONE_STATS: dict[str, dict[str, Any]] = {
    "theta-3B": {
        "total_params": 3_267_324_544,
        "quantized_params": 3_170_893_824,
        "quantized_fraction": 0.970486,
        "quantized_module_count": 112,
        "ignored_linear_count": 27,
        "fp32_bytes": 13_069_345_312,
        "d_model": 3072,
        "num_layers": 14,
    },
    "theta-1B": {
        "total_params": 942_475_904,
        "quantized_params": 905_969_664,
        "quantized_fraction": 0.961266,
        "quantized_module_count": 128,
        "ignored_linear_count": 29,
        "fp32_bytes": 3_769_948_720,
        "d_model": 1536,
        "num_layers": 16,
    },
    "theta-200M": {
        "total_params": 216_198_784,
        "quantized_params": 201_326_592,
        "quantized_fraction": 0.931211,
        "quantized_module_count": 64,
        "ignored_linear_count": 21,
        "fp32_bytes": 864_820_232,
        "d_model": 1024,
        "num_layers": 8,
    },
}

GITHUB_REPO_URL = "https://github.com/dansolombrino/theta-quant"
GPU_UNLOCK_BENCHMARK_NOTE = (
    "> **Hardware note ([`gpu-unlock`](https://github.com/Zagitta/gpu-unlock)):** "
    "RTX 4090, RTX 3090 Ti, RTX 3090, and RTX 3080 Ti latency benchmarks were measured with "
    "[`Zagitta/gpu-unlock`](https://github.com/Zagitta/gpu-unlock) active at boot, lifting "
    "NVIDIA's consumer GeForce half-rate cap on FP16/BF16/TF32 FP32-accumulate Tensor Core ops "
    "(matching workstation/datacenter rates; outputs are bit-identical and INT8/FP8 Tensor Core "
    "GEMMs are unaffected; the Turing RTX 2080 Ti was tested stock). All accuracy, fidelity, "
    "and step-count results are unaffected; on stock (locked) GeForce cards, absolute BF16/4-bit "
    "latencies will be slower, making the reported `W8A8` (`fp8+kernels` / `int8-w8a8+kernels`) "
    "speedups over BF16 **conservative lower bounds**."
)

_UNLOCKED_GPU_MARKERS: tuple[str, ...] = ("4090", "3090", "3080 Ti")

VARIANT_METADATA: dict[str, dict[str, Any]] = {
    "bf16": {
        "title_suffix": "BF16",
        "is_quantized": False,
        "format_label": "BFloat16 (16-bit)",
        "quant_scheme": "Pure BF16 weight downcast (no low-bit quantization)",
        "runtime_packages": ["wsl-theta"],
        "extra_tags": ["bfloat16", "bf16"],
        "hardware": {
            "Ampere (RTX 3090 / A100, SM80/86)": "Native BF16 Tensor Cores",
            "Ada Lovelace (RTX 4090 / L40S, SM89)": "Native BF16 Tensor Cores",
            "Hopper (H100 / H200, SM90)": "Native BF16 Tensor Cores",
            "Blackwell (RTX 5090 / B200, SM100/120)": "Native BF16 Tensor Cores",
        },
        "expected_compression": 2.0,
    },
    "fp8": {
        "title_suffix": "FP8 (Block-128×128 E4M3)",
        "is_quantized": True,
        "format_label": "FP8 E4M3 (FineGrained block-128×128)",
        "quant_scheme": (
            "Hugging Face `FineGrainedFP8Config` (block-128×128 FP8 E4M3FN weights with "
            "dynamic FP8 activations on core Transformer block linears)"
        ),
        "runtime_packages": ["wsl-theta", "transformers>=5.0"],
        "extra_tags": ["quantized", "fp8", "float8", "finegrained-fp8"],
        "hardware": {
            "Turing (RTX 2080 Ti / T4, SM75)": "Dequantized FP16 fallback",
            "Ampere (RTX 3090 / A100, SM80/86)": "Dequantized BF16 fallback (drop-in)",
            "Ada Lovelace (RTX 4090 / L40S, SM89)": "Native FP8 Tensor Cores (`theta-kernels` v5: 532 TOPS cuBLASLt + quantized FA2 bwd; up to 3.22× 7-net refine, 5.70× latent opt vs BF16, non-checkpointed `bs=8` CUDA graphs at `496.5 ms/win`; zero-`W^T` `low_memory=True`)",
            "Hopper (H100 / H200, SM90)": "Native FP8 Tensor Cores (`theta-kernels` v5)",
            "Blackwell (RTX 5090 / B200, SM100/120)": "Native FP8 Tensor Cores (`theta-kernels` v5)",
        },
        "expected_compression": 3.85,
    },
    "int8-w8a8": {
        "title_suffix": "INT8 W8A8 (SmoothQuant + TorchAO)",
        "is_quantized": True,
        "format_label": "INT8 W8A8 (per-channel weights, dynamic per-token activations)",
        "quant_scheme": (
            "Leak-free weight-space SmoothQuant activation migration (folded across Encoder LN, "
            "Decoder DiT AdaLN, and `c_attn[V]→c_proj`) serialized via native `TorchAoConfig` "
            "(`Int8DynamicActivationInt8WeightConfig`) on core Transformer block linears"
        ),
        "runtime_packages": ["wsl-theta", "torchao>=0.10"],
        "extra_tags": ["quantized", "int8", "w8a8", "smoothquant", "torchao"],
        "hardware": {
            "Turing (RTX 2080 Ti / T4, SM75)": "Native INT8 IMMA + auto FP16 (`theta-kernels` v5: up to 1.85× decode / 1.69× refine vs FP16; fits `theta-3B` on 11 GB)",
            "Ampere (RTX 3090 / 3090 Ti / A100, SM80/86)": "Native INT8 Tensor Cores (`theta-kernels` v5: up to 1.97× decode / 1.81× refine vs BF16)",
            "Ada Lovelace (RTX 4090 / L40S, SM89)": "Native INT8 Tensor Cores (`theta-kernels` v5: Group-128 INT8 MLP + quantized FA2 bwd; `64.96%` aligned 7-net Vision avg `-0.07 pp` vs BF16, 5.68× latent opt, `bs=8` CUDA graphs at `500.9 ms/win`)",
            "Hopper (H100 / H200, SM90)": "Native INT8 Tensor Cores (`theta-kernels` v5)",
            "Blackwell (RTX 5090 / B200, SM100/120)": "Native INT8 Tensor Cores (`theta-kernels` v5)",
        },
        "expected_compression": 3.85,
    },
    "w4a16-autoround": {
        "title_suffix": "W4A16 (AutoRound Group-128)",
        "is_quantized": True,
        "format_label": "INT4 W4A16 (symmetric group-128 AutoRound)",
        "quant_scheme": (
            "Block-wise Intel `AutoRound` SignSGD INT4 W4A16 (symmetric group size 128, "
            "`compressed-tensors` `pack-quantized` INT32 weights + BF16 scales) calibrated on "
            "leak-free weight-space windows"
        ),
        "runtime_packages": ["wsl-theta", "compressed-tensors>=0.15"],
        "extra_tags": ["quantized", "int4", "w4a16", "autoround", "compressed-tensors"],
        "hardware": {
            "Turing (RTX 2080 Ti / T4, SM75)": "Signed W4A8 kernels (`theta-kernels` v5: up to 1.78× decode / 1.55× refine vs FP16 in 3.81 GiB)",
            "Ampere (RTX 3090 / 3090 Ti / A100, SM80/86)": "Signed W4A8 kernels (`theta-kernels` v5: up to 1.87× decode / 1.74× refine vs BF16 in 4.70 GiB) + drop-in BF16 unpack",
            "Ada Lovelace (RTX 4090 / L40S, SM89)": "Signed W4A8 kernels (`theta-kernels` v5: exact row scales + fused small-M Split-K; sub-5 ms `4.94 ms/step` / 6.35× BF16 / 7.09× FP32 latent opt in `2.78 GiB`) + drop-in BF16 unpack",
            "Hopper (H100 / H200, SM90)": "Signed W4A8 kernels (`theta-kernels` v5) + drop-in BF16 unpack",
            "Blackwell (RTX 5090 / B200, SM100/120)": "Signed W4A8 kernels (`theta-kernels` v5) + drop-in BF16 unpack",
        },
        "expected_compression": 6.9,
    },
    "nvfp4": {
        "title_suffix": "NVFP4 (E2M1 Block-16 + FP8 Scales)",
        "is_quantized": True,
        "format_label": "NVFP4 (FP4 E2M1, block-16 FP8 E4M3 scales + FP32 tensor scale)",
        "quant_scheme": (
            "Calibrated AutoRound `compressed-tensors` NVFP4 (`nvfp4-pack-quantized`: 4-bit E2M1 "
            "weights with block-16 FP8 E4M3FN local scales and FP32 per-tensor global scale) on "
            "core Transformer block linears"
        ),
        "runtime_packages": ["wsl-theta", "compressed-tensors>=0.15"],
        "extra_tags": ["quantized", "fp4", "nvfp4", "compressed-tensors"],
        "hardware": {
            "Turing (RTX 2080 Ti / T4, SM75)": "Native NVFP4 emulation (`theta-kernels` v5: up to 1.75× decode / 1.43× refine vs FP16 in 3.86 GiB; `1.34 GiB` latent opt)",
            "Ampere (RTX 3090 / 3090 Ti / A100, SM80/86)": "Native NVFP4 emulation (`theta-kernels` v5: up to 1.86× decode / 1.72× refine vs BF16 in 4.81 GiB) + drop-in BF16 unpack",
            "Ada Lovelace (RTX 4090 / L40S, SM89)": "Native NVFP4 emulation (`theta-kernels` v5: 1-pass `NVFP4→FP8` unpack cuts error 3×, `63.75%` aligned 7-net Vision avg / GPT-2 NLL `6.46`, `bs=8` CUDA graphs in `14.80 GiB` at `502.1 ms/win`)",
            "Hopper (H100 / H200, SM90)": "Native NVFP4 emulation (`theta-kernels` v5) + drop-in BF16 unpack",
            "Blackwell (RTX 5090 / B200, SM100/120)": "Native Blackwell FP4 Tensor Cores + `theta-kernels` v5 / drop-in unpack",
        },
        "expected_compression": 6.4,
    },
}

BASE_TAGS: tuple[str, ...] = (
    "theta",
    "wsl-theta",
    "weight-space-learning",
    "weight-space",
    "weight-reconstruction",
    "model-embedding",
    "autoencoder",
    "foundation-model",
)

THETA_BIBTEX = """@article{wsl2026theta,
  author = {Knyazev, Boris and Lutz, Urban and Falk, Damian and Jin, David and Asefaw, Aron and Meynent, L{\\'e}o and Gr{\\"a}vinghoff, Moritz and Ettling, Tobias and Tzevelekakis, Konstantinos and St{\\"a}deli, Rico and Borth, Damian},
  title = {Theta: A Foundation Model of Neural Networks},
  journal = {Weight Space Labs: Blog},
  year = {2026},
  note = {https://weightspacelabs.ai/theta/}
}"""


def build_frontmatter(backbone: str, variant: str) -> dict[str, Any]:
    """Build 2026 HF Hub-compliant YAML frontmatter dictionary."""
    if backbone not in OFFICIAL_BACKBONES:
        raise ValueError(f"Unknown backbone {backbone!r}; expected one of {tuple(OFFICIAL_BACKBONES)}")
    if variant not in RELEASE_VARIANTS:
        raise ValueError(f"Unknown variant {variant!r}; expected one of {RELEASE_VARIANTS}")

    vmeta = VARIANT_METADATA[variant]
    fm: dict[str, Any] = {
        "license": "mit",
        "base_model": OFFICIAL_BACKBONES[backbone],
    }
    if vmeta["is_quantized"]:
        fm["base_model_relation"] = "quantized"
        assert fm["base_model_relation"] in HF_ALLOWED_BASE_MODEL_RELATIONS
    fm["library_name"] = "pytorch"
    fm["pipeline_tag"] = "other"
    fm["tags"] = list(dict.fromkeys([*BASE_TAGS, *vmeta["extra_tags"]]))
    return fm


def _fmt_gib(num_bytes: int | float | None) -> str:
    if num_bytes is None:
        return "—"
    return f"{num_bytes / (1024 ** 3):.2f} GiB"


def _fmt_gb(num_bytes: int | float | None) -> str:
    if num_bytes is None:
        return "—"
    return f"{num_bytes / 1e9:.2f} GB"


def _fmt_num(val: float | int | None, fmt: str = ".1f", suffix: str = "") -> str:
    if val is None:
        return "—"
    return f"{val:{fmt}}{suffix}"


def _render_reconstruction_table(
    backbone: str,
    eval_results: dict[str, Any] | None,
    *,
    fp32_eval_results: dict[str, Any] | None = None,
    eager_eval_results: dict[str, Any] | None = None,
    is_kernels_eval: bool = False,
) -> str:
    """Render the 7-network reconstruction, refinement, and embedding-preservation table."""
    blog_orig = OFFICIAL_BLOG_RESULTS["original"]
    blog_bb = OFFICIAL_BLOG_RESULTS.get(backbone, {})
    blog_s0 = blog_bb.get("step0", {})
    blog_ref = blog_bb.get("refined", {})

    if eval_results is None:
        return ""

    fp32_nets = (fp32_eval_results or {}).get("networks", {})
    fp32_summary = (fp32_eval_results or {}).get("summary", {})
    fp32_col_hdr = "FP32 Baseline (Step 0 → 10)" if fp32_nets else "Official FP32 (Step 0 → 10)"
    q_col_hdr = (
        "Quantized + `theta-kernels` (Step 0 → 10)"
        if is_kernels_eval
        else "Quantized (Step 0 → 10)"
    )

    nets = eval_results.get("networks", {})
    summary = eval_results.get("summary", {})
    lines = [
        f"| Network | Metric | Original | {fp32_col_hdr} | {q_col_hdr} | Δ Refined vs FP32 | Weight $R^2$ (Step 10) | 128-d Emb Cos vs FP32 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for net_name in EVAL_NETWORK_NAMES:
        spec = EVAL_NETWORK_SPECS[net_name]
        row = nets.get(net_name)
        fp32_row = fp32_nets.get(net_name)
        is_lm = spec.task_type == "lm"
        metric_lbl = "NLL ↓" if is_lm else "Top-1 ↑"
        fmt = ".2f" if is_lm else ".1f"
        sfx = "" if is_lm else "%"

        orig_val = row["original_metric"] if row else blog_orig.get(net_name)
        fp32_s0 = fp32_row.get("step0_metric") if fp32_row else blog_s0.get(net_name)
        fp32_ref = fp32_row.get("refined_metric") if fp32_row else blog_ref.get(net_name)
        fp32_str = (
            f"{_fmt_num(fp32_s0, fmt, sfx)} → {_fmt_num(fp32_ref, fmt, sfx)}"
            if fp32_s0 is not None and fp32_ref is not None
            else "—"
        )

        if row is not None:
            q_s0 = row.get("step0_metric")
            q_ref = row.get("refined_metric")
            q_str = f"{_fmt_num(q_s0, fmt, sfx)} → **{_fmt_num(q_ref, fmt, sfx)}**"
            if q_ref is not None and fp32_ref is not None:
                delta = q_ref - fp32_ref
                delta_str = f"{delta:+{fmt}}{sfx}"
            else:
                delta_str = "—"
            r2_str = _fmt_num(row.get("refined_weight_r2"), ".4f")
            cos_str = _fmt_num(row.get("embedding_cosine_sim_128d"), ".5f")
        else:
            q_str = "—"
            delta_str = "—"
            r2_str = "—"
            cos_str = "—"

        lines.append(
            f"| {spec.display_name} | {metric_lbl} | {_fmt_num(orig_val, fmt, sfx)} | "
            f"{fp32_str} | {q_str} | {delta_str} | {r2_str} | {cos_str} |"
        )

    # Vision average row (6 vision networks, matching Weight Space Labs' official table)
    v_orig = summary.get("vision_avg_original_top1", blog_orig.get("vision_avg"))
    v_fp32_s0 = fp32_summary.get("vision_avg_step0_top1", blog_s0.get("vision_avg"))
    v_fp32_ref = fp32_summary.get("vision_avg_refined_top1", blog_ref.get("vision_avg"))
    v_q_s0 = summary.get("vision_avg_step0_top1")
    v_q_ref = summary.get("vision_avg_refined_top1")
    v_delta = (
        f"{(v_q_ref - v_fp32_ref):+.2f}%"
        if v_q_ref is not None and v_fp32_ref is not None
        else "—"
    )
    mean_cos = summary.get("mean_embedding_cosine_sim_128d")
    lines.append(
        f"| **Vision Average (6 nets)** | **Top-1 ↑** | **{_fmt_num(v_orig, '.1f', '%')}** | "
        f"**{_fmt_num(v_fp32_s0, '.2f', '%')} → {_fmt_num(v_fp32_ref, '.2f', '%')}** | "
        f"**{_fmt_num(v_q_s0, '.2f', '%')} → {_fmt_num(v_q_ref, '.2f', '%')}** | "
        f"**{v_delta}** | — | **{_fmt_num(mean_cos, '.5f')}** |"
    )

    note_block = ""
    if is_kernels_eval and eager_eval_results is not None:
        es = eager_eval_results.get("summary", {})
        e_s0 = es.get("vision_avg_step0_top1")
        e_ref = es.get("vision_avg_refined_top1")
        e_nll = es.get("gpt2_lm1b_refined_nll")
        if e_s0 is not None and e_ref is not None and e_ref < e_s0 - 3.0:
            note_block = (
                f"\n> **Important — Use `theta-kernels` for Refinement / Latent Optimization:** "
                f"Without `accelerate_theta(pipeline)`, eager `TorchAO` INT8 matches FP32 on forward "
                f"encode/decode ({e_s0:.2f}% Vision Avg at Step 0) **but collapses during 10-step "
                f"refinement** ({e_ref:.2f}% Vision Avg, GPT-2 NLL {e_nll:.2f}) due to inaccurate "
                f"autograd gradients through `Int8Tensor`. Wrapping the pipeline with "
                f"`accelerate_theta(pipeline)` from [`theta-kernels`]({GITHUB_REPO_URL}) fixes "
                f"backward gradient fidelity (`> 0.998` cosine vs FP32) and delivers the results above "
                f"while running **1.3–1.95× faster than BF16**.\n"
            )
    return "\n".join(lines) + "\n" + note_block


def _render_latent_opt_table(
    backbone: str,
    latent_opt_results: dict[str, Any] | None,
    *,
    adam_ref_results: dict[str, Any] | None = None,
) -> str:
    """Render the CIFAR-10 SmallCNN latent optimization table (Blog §5.4)."""
    if latent_opt_results is None:
        return (
            "_Latent optimization benchmark pending. Run "
            "`python -m eval.latent_opt` to populate this table._\n"
        )
    s = latent_opt_results.get("summary", {})
    meta = latent_opt_results.get("metadata", {})
    blog = OFFICIAL_LATENT_OPT_BLOG.get(backbone, {})

    ref_s = (adam_ref_results or {}).get("summary", {})
    adam_steps = s.get("adam_median_steps") or ref_s.get("adam_median_steps")
    adam_ms = s.get("adam_mean_ms_per_step") or ref_s.get("adam_mean_ms_per_step")
    lat_steps = s.get("latent_median_steps")
    speedup = s.get("median_speedup_over_adam")
    if speedup is None and adam_steps and lat_steps and lat_steps > 0:
        speedup = float(adam_steps) / float(lat_steps)
    ms_step = s.get("latent_mean_ms_per_step")
    vram = s.get("latent_peak_vram_gib")
    reached = s.get("latent_reached_count")
    num_seeds = s.get("num_seeds") or len(meta.get("seeds", []))
    raw_seeds = meta.get("seeds", [])
    if raw_seeds == list(range(2000, 2010)):
        seeds_str = "2000–2009 (all 10 official Blog §5.4 seeds)"
    else:
        seeds_str = ", ".join(str(x) for x in raw_seeds)
    gpu_name = meta.get("gpu_name")
    gpu_note = f" on **{gpu_name}**" if gpu_name else ""
    reached_str = f"{reached}/{num_seeds}" if reached is not None and num_seeds else "—"

    lines = [
        f"Evaluated on CIFAR-10 `SmallCNN`{gpu_note} (target **{meta.get('target_acc', 66.0):.1f}%** test accuracy, "
        f"seeds `{seeds_str}`, `shell_steps={meta.get('shell_steps', 1500)}` per `train.ipynb`, "
        f"latent LR `{meta.get('latent_lr', '—')}`, reached **{reached_str}**).",
        "",
        "| Optimizer | Seeds Reached | Median Steps to 66% ↓ | Speedup over Adam ↑ | Step Latency (ms/step) ↓ | Peak VRAM (GiB) ↓ |",
        "|---|---:|---:|---:|---:|---:|",
        f"| Adam on weights (`lr={meta.get('adam_lr', 0.003)}`) | — | {_fmt_num(adam_steps, '.0f')} | 1.00× | {_fmt_num(adam_ms, '.2f')} | — |",
        f"| **Quantized {backbone} latent opt** | **{reached_str}** | **{_fmt_num(lat_steps, '.0f')}** | **{_fmt_num(speedup, '.2f', '×')}** | **{_fmt_num(ms_step, '.2f')}** | **{_fmt_num(vram, '.2f')}** |",
    ]
    if blog:
        if "steps_shell" in blog and meta.get("shell_steps", 1500) > 0:
            lines.append(
                f"| Official FP32 {backbone} (Blog §5.4, shell) | 10/10 | {blog['steps_shell']} | "
                f"{_fmt_num(blog.get('speedup_shell'), '.2f', '×')} | — | — |"
            )
        lines.append(
            f"| Official FP32 {backbone} (Blog §5.4, plain) | 10/10 | {blog.get('steps_plain', '—')} | "
            f"{_fmt_num(blog.get('speedup_plain'), '.2f', '×')} | — | — |"
        )
    return "\n".join(lines) + "\n"


def _render_smoothness_table(
    backbone: str,
    smoothness_results: dict[str, Any] | None,
    *,
    fp32_smoothness_results: dict[str, Any] | None = None,
) -> str:
    """Render the Blog §5.5 KL latent-space smoothness (noise perturbation) table."""
    if smoothness_results is None:
        return ""
    s = smoothness_results.get("summary", {})
    fp32_s = (fp32_smoothness_results or {}).get("summary", {})
    variant_lbl = (smoothness_results.get("metadata") or {}).get("variant") or "quantized"

    def _row(label: str, d: dict[str, Any], bold: bool = False) -> str:
        sig = _fmt_num(d.get("latent_rms_sigma"), ".4f")
        a0 = _fmt_num(d.get("top1_at_0.00"), ".2f", "%")
        a1 = _fmt_num(d.get("top1_at_0.10"), ".2f", "%")
        a2 = _fmt_num(d.get("top1_at_0.20"), ".2f", "%")
        a3 = _fmt_num(d.get("top1_at_0.30"), ".2f", "%")
        a4 = _fmt_num(d.get("top1_at_0.40"), ".2f", "%")
        auc = _fmt_num(d.get("normalized_auc"), ".2f", "%")
        if bold:
            return f"| **{label}** | **{sig}** | **{a0}** | **{a1}** | **{a2}** | **{a3}** | **{a4}** | **{auc}** |"
        return f"| {label} | {sig} | {a0} | {a1} | {a2} | {a3} | {a4} | {auc} |"

    lines = [
        f"Evaluated on ImageNet-1k `ResNet-18` window 0 (first 41 tensors, `conv1.weight`–`layer2.1.conv1.weight`) "
        f"across **21 Gaussian noise levels** `a ∈ [0.00, 0.40]` (`z_a = (1 - a)·z0 + a·σ·ε`, full 50k validation set, "
        f"512-image BN recalibration):",
        "",
        "| Model | Latent RMS `σ` | `a = 0.00` | `a = 0.10` | `a = 0.20` | `a = 0.30` | `a = 0.40` | Normalized AUC ↑ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        "| *Official Blog §5.5 (`theta-3B` w/ KL)* | *0.95* | *66.2%* | *62.8%* | *46.8%* | *9.3%* | *~0.1%* | — |",
        "| *Official Blog §5.5 (`theta-3B` no KL)* | *1.68* | *64.2%* | *57.5%* | *29.2%* | *2.2%* | *~0.1%* | — |",
    ]
    if fp32_s:
        lines.append(_row(f"Measured FP32 `{backbone}`", fp32_s, bold=False))
    lines.append(_row(f"`{backbone}` (`{variant_lbl}`)", s, bold=True))
    return "\n".join(lines) + "\n"


def _extract_bench_rows(bench_results: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not bench_results:
        return []
    rows: list[dict[str, Any]] = []
    if isinstance(bench_results.get("results"), list):
        rows = bench_results["results"]
    elif isinstance(bench_results.get("modes"), list):
        rows = bench_results["modes"]
    elif isinstance(bench_results.get("modes"), dict):
        for mode_name, vals in bench_results["modes"].items():
            entry = dict(vals)
            entry.setdefault("mode", mode_name)
            rows.append(entry)
    elif isinstance(bench_results.get("benchmarks"), list):
        rows = bench_results["benchmarks"]
    elif isinstance(bench_results.get("results"), dict):
        for mode_name, vals in bench_results["results"].items():
            entry = dict(vals)
            entry.setdefault("mode", mode_name)
            rows.append(entry)
    return [r for r in rows if r.get("status", "ok") == "ok"]


def _variant_bench_rows(
    bench_results: dict[str, Any] | None,
    variant: str,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Group ``bench_results`` rows by ``variant_label -> workload -> row``."""
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for r in _extract_bench_rows(bench_results):
        v = r.get("variant") or r.get("mode") or r.get("name") or "unknown"
        wl = r.get("workload") or r.get("stage") or "encode+decode"
        out.setdefault(v, {})[wl] = r
    return out


def _render_fidelity_table(
    variant: str,
    bench_results: dict[str, Any] | None,
) -> str:
    """Render numerical & autograd gradient fidelity vs official FP32 from CUDA bench results."""
    grouped = _variant_bench_rows(bench_results, variant)
    # Match exact variant and any accelerated kernel sub-modes (e.g. fp8+kernels(fp8-bwd)).
    matching = [
        k for k in grouped
        if k == variant or k.startswith(f"{variant}+")
    ]
    if not matching:
        return ""

    gpu_name = (
        (bench_results or {}).get("gpu_name")
        or (bench_results or {}).get("device_name")
        or "CUDA GPU"
    )
    lines = [
        f"Measured on **{gpu_name}** against the official FP32 reference (`window_size=2048` weight windows):",
        "",
        "| Mode | Encode Cosine ↑ | Decode Cosine ↑ | 10-Step Refine Cosine ↑ | Autograd Gradient Cosine ↑ | Decode Max Abs Err ↓ |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for mode in matching:
        wls = grouped[mode]
        enc_cos = (wls.get("encode") or {}).get("cos_sim")
        dec_cos = (wls.get("decode") or {}).get("cos_sim")
        ref_cos = (wls.get("refine") or {}).get("cos_sim")
        grad_cos = (wls.get("refine") or {}).get("grad_cos_sim")
        dec_err = (wls.get("decode") or {}).get("max_abs_err")
        lines.append(
            f"| `{mode}` | {_fmt_num(enc_cos, '.5f')} | {_fmt_num(dec_cos, '.5f')} | "
            f"{_fmt_num(ref_cos, '.5f')} | {_fmt_num(grad_cos, '.5f')} | {_fmt_num(dec_err, '.4f')} |"
        )
    return "\n".join(lines) + "\n"


def _render_kernel_bench_table(
    bench_results: dict[str, Any] | None,
    *,
    variant: str | None = None,
    extra_bench_results: list[dict[str, Any]] | None = None,
) -> str:
    """Render GPU inference/refinement latency, speedup vs BF16/FP32, and VRAM tables."""
    all_benches: list[dict[str, Any]] = []
    if bench_results:
        all_benches.append(bench_results)
    if extra_bench_results:
        all_benches.extend(b for b in extra_bench_results if b)
    if not all_benches:
        return ""

    sections: list[str] = []
    for bench in all_benches:
        rows = _extract_bench_rows(bench)
        if not rows:
            continue
        gpu_name = (
            bench.get("gpu_name")
            or bench.get("device_name")
            or bench.get("metadata", {}).get("gpu_name", "GPU")
        )
        bs = bench.get("batch_size")
        ws = bench.get("window_size", 2048)

        # Detect rich multi-workload schema from theta_kernels/bench.py vs legacy flat schema.
        has_workloads = any(r.get("variant") and r.get("workload") in {"encode", "decode", "refine", "latent_opt"} for r in rows)
        if has_workloads:
            grouped: dict[str, dict[str, dict[str, Any]]] = {}
            for r in rows:
                grouped.setdefault(r["variant"], {})[r["workload"]] = r

            # Show baselines (fp32, bf16, bf16+compile) + this variant and all its +kernels modes + all variants if variant is None.
            ordered_modes: list[str] = []
            for k in grouped:
                if variant is None or k in ("fp32", "bf16", "bf16+compile") or k == variant or k.startswith(f"{variant}+"):
                    ordered_modes.append(k)

            bf16_enc = ((grouped.get("bf16") or {}).get("encode") or {}).get("latency_ms_per_window")
            bf16_ref = ((grouped.get("bf16") or {}).get("refine") or {}).get("latency_ms_per_window")

            hdr_extra = f" (`batch_size={bs}`, `window_size={ws}`)" if bs else f" (`window_size={ws}`)"
            lines = [
                f"#### {gpu_name}{hdr_extra}",
                "",
                "| Execution Mode | Encode (ms/win) ↓ | Decode (ms/win) ↓ | 10-Step Refine (ms/win) ↓ | Latent Opt (ms/win) ↓ | Speedup vs BF16 (Enc / Ref) ↑ | Peak VRAM (GiB) ↓ |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
            for mode in ordered_modes:
                wls = grouped[mode]
                enc = (wls.get("encode") or {}).get("latency_ms_per_window")
                dec = (wls.get("decode") or {}).get("latency_ms_per_window")
                ref = (wls.get("refine") or {}).get("latency_ms_per_window")
                lopt = (wls.get("latent_opt") or {}).get("latency_ms_per_window")
                vram_mib = (wls.get("refine") or wls.get("encode") or {}).get("peak_vram_mib")
                vram_gib = (vram_mib / 1024.0) if vram_mib is not None else None
                sp_enc = f"{bf16_enc / enc:.2f}×" if (bf16_enc and enc) else "—"
                sp_ref = f"{bf16_ref / ref:.2f}×" if (bf16_ref and ref) else "—"
                highlight = variant is not None and (mode == variant or mode.startswith(f"{variant}+"))
                lbl = f"**`{mode}`**" if highlight else f"`{mode}`"
                lines.append(
                    f"| {lbl} | {_fmt_num(enc, '.2f')} | {_fmt_num(dec, '.2f')} | "
                    f"{_fmt_num(ref, '.1f')} | {_fmt_num(lopt, '.2f')} | "
                    f"{sp_enc} / {sp_ref} | {_fmt_num(vram_gib, '.2f')} |"
                )
            sections.append("\n".join(lines))
        else:
            lines = [
                f"Measured on **{gpu_name}** (fixed 2,048-token weight windows).",
                "",
                "| Execution Mode | Workload | Latency (ms/window) ↓ | Throughput (windows/s) ↑ | Peak VRAM (GiB) ↓ |",
                "|---|---|---:|---:|---:|",
            ]
            for r in rows:
                mode = r.get("mode") or r.get("name") or "unknown"
                workload = r.get("workload") or r.get("stage") or "encode+decode"
                lat = r.get("ms_per_window") or r.get("latency_ms_per_window") or r.get("latency_ms")
                tput = r.get("windows_per_sec") or r.get("throughput_windows_per_sec") or r.get("throughput")
                if tput is None and lat is not None and lat > 0:
                    tput = 1000.0 / lat
                vram = r.get("peak_vram_gib") or r.get("peak_memory_gib")
                if vram is None and r.get("peak_vram_mib") is not None:
                    vram = r["peak_vram_mib"] / 1024.0
                lines.append(
                    f"| `{mode}` | {workload} | {_fmt_num(lat, '.2f')} | {_fmt_num(tput, '.2f')} | {_fmt_num(vram, '.2f')} |"
                )
            sections.append("\n".join(lines))

    if sections and any(
        any(marker in (b.get("gpu_name") or b.get("device_name") or b.get("metadata", {}).get("gpu_name", "")) for marker in _UNLOCKED_GPU_MARKERS)
        for b in all_benches
    ):
        sections.insert(0, GPU_UNLOCK_BENCHMARK_NOTE)
    return "\n\n".join(sections) + ("\n" if sections else "")


def generate_model_card(
    backbone: str,
    variant: str,
    *,
    namespace: str = DEFAULT_HF_NAMESPACE,
    manifest: dict[str, Any] | None = None,
    eval_results: dict[str, Any] | None = None,
    fp32_eval_results: dict[str, Any] | None = None,
    eager_eval_results: dict[str, Any] | None = None,
    is_kernels_eval: bool = False,
    latent_opt_results: dict[str, Any] | None = None,
    adam_ref_results: dict[str, Any] | None = None,
    smoothness_results: dict[str, Any] | None = None,
    fp32_smoothness_results: dict[str, Any] | None = None,
    bench_results: dict[str, Any] | None = None,
    extra_bench_results: list[dict[str, Any]] | None = None,
) -> str:
    """Render a complete, publication-grade Hugging Face ``README.md`` model card."""
    repo_id = hf_repo_id(backbone, variant, namespace=namespace)
    base_repo = OFFICIAL_BACKBONES[backbone]
    vmeta = VARIANT_METADATA[variant]
    bstats = DEFAULT_BACKBONE_STATS[backbone]
    manifest = manifest or {}

    fm = build_frontmatter(backbone, variant)
    fm_yaml = yaml.safe_dump(fm, sort_keys=False, allow_unicode=True).strip()

    disk_sizes = manifest.get("disk_sizes") or {}
    qscope = manifest.get("quant_scope") or {}

    fp32_bytes = manifest.get("fp32_model_bytes", bstats["fp32_bytes"])
    quant_bytes = (
        manifest.get("quantized_model_bytes")
        or manifest.get("model_bytes")
        or disk_sizes.get("model_safetensors_bytes")
    )
    compression_ratio = manifest.get("compression_ratio")
    if compression_ratio is None and quant_bytes and fp32_bytes:
        compression_ratio = fp32_bytes / quant_bytes
    if compression_ratio is None:
        compression_ratio = vmeta["expected_compression"]

    total_params = manifest.get("total_params", bstats["total_params"])
    quantized_params = (
        manifest.get("quantized_params")
        or (qscope.get("category_params") or {}).get("transformer_block_core_weights")
        or bstats["quantized_params"]
    )
    quantized_fraction = (
        manifest.get("quantized_fraction")
        or qscope.get("quantized_fraction")
        or bstats["quantized_fraction"]
    )
    quantized_module_count = (
        manifest.get("quantized_module_count")
        or qscope.get("num_quantized_modules")
        or bstats["quantized_module_count"]
    )
    ignored_linears = (
        manifest.get("modules_to_not_convert")
        or manifest.get("ignored_linears")
        or qscope.get("modules_to_not_convert")
        or []
    )
    ignored_count = len(ignored_linears) if ignored_linears else bstats["ignored_linear_count"]

    # Extract peak VRAM & numerical cosine from eval_results or CUDA bench_results
    grouped_bench = _variant_bench_rows(bench_results, variant)
    primary_mode = next(
        (m for m in (f"{variant}+kernels(fp8-bwd)", f"{variant}+kernels(int8-bwd)", variant) if m in grouped_bench),
        None,
    )
    bench_vram_gib = None
    bench_dec_cos = None
    bench_grad_cos = None
    if primary_mode:
        wls = grouped_bench[primary_mode]
        vram_mib = (wls.get("refine") or wls.get("encode") or {}).get("peak_vram_mib")
        if vram_mib is not None:
            bench_vram_gib = vram_mib / 1024.0
        bench_dec_cos = (wls.get("decode") or {}).get("cos_sim")
        bench_grad_cos = (wls.get("refine") or {}).get("grad_cos_sim")

    peak_vram_gib = (
        eval_results.get("summary", {}).get("peak_vram_gib")
        if eval_results
        else (manifest.get("peak_vram_gib") or bench_vram_gib)
    )
    emb_cos = (
        eval_results.get("summary", {}).get("mean_embedding_cosine_sim_128d")
        if eval_results
        else None
    )

    calib_info = manifest.get("calibration") or manifest.get("calibration_provenance") or {}
    calib_sources = (
        calib_info.get("sources")
        or calib_info.get("source_repos")
        or calib_info.get("unique_sources")
        or []
    )
    calib_windows = calib_info.get("num_windows") or calib_info.get("windows")
    calib_models = calib_info.get("num_models") or (len(calib_sources) if calib_sources else None)

    pip_deps = " ".join(vmeta["runtime_packages"])
    hw_rows = "\n".join(f"| {arch} | {support} |" for arch, support in vmeta["hardware"].items())
    exclusions_md = "\n".join(f"- `{pat}`" for pat in EVAL_EXCLUSION_PATTERNS)

    if calib_sources:
        calib_provenance_md = (
            f"Calibrated on **{calib_models} open-weight models** "
            f"({calib_windows or '—'} weight-space windows) sampled exclusively from non-overlapping "
            "checkpoints:\n"
            + "\n".join(f"- `{src}`" for src in calib_sources[:20])
            + ("\n- _(...additional leak-checked sources recorded in `quantization_manifest.json`)_" if len(calib_sources) > 20 else "")
        )
    elif variant == "bf16":
        calib_provenance_md = "Data-free BF16 downcast — no calibration dataset required."
    elif calib_info.get("kind") == "data_free":
        calib_provenance_md = "Data-free block-128×128 FP8 quantization — no calibration dataset required."
    else:
        calib_provenance_md = (
            "Calibrated strictly on leak-checked weight-space windows "
            "(full provenance recorded in `quantization_manifest.json`)."
        )

    sibling_links = " · ".join(
        f"**`{v}`**" if v == variant else f"[`{v}`](https://huggingface.co/{hf_repo_id(backbone, v, namespace=namespace)})"
        for v in RELEASE_VARIANTS
    )

    fidelity_table = _render_fidelity_table(variant, bench_results)
    bench_table = _render_kernel_bench_table(
        bench_results,
        variant=variant,
        extra_bench_results=extra_bench_results,
    )

    benchmark_sections: list[str] = []
    sec_idx = 1
    if eval_results is not None:
        gpt2_params = ((eval_results.get("networks") or {}).get("gpt2_lm1b") or {}).get("num_float_params")
        is_aligned_recon = (gpt2_params == 7_753_856)
        recon_protocol = (
            "following Weight Space Labs' `refine.ipynb` (10 Adam steps, `lr=0.05`, unlabeled BatchNorm recalibration "
            "on 512 training images for ResNets, `timm` `vit_small_patch16_224.augreg_in1k`, deduplicated 7.75M `gpt2_lm1b` "
            "on 256 LM1B blocks verified within `0.0001` NLL of the full test split)"
            if is_aligned_recon
            else "following Weight Space Labs' `refine.ipynb` (10 Adam steps, `lr=0.05`, unlabeled BatchNorm recalibration "
            "on 512 training images for ResNets, 256 LM1B blocks; note: this backbone's recon table used "
            "`WinKawaks/vit-small-patch16-224` with an apples-to-apples FP32 baseline in the same harness)"
        )
        benchmark_sections.append(
            f"### {sec_idx}. 7-Network Reconstruction, 10-Step Latent Refinement & Embedding Preservation (Blog §5.2–§5.3)\n\n"
            f'Evaluated directly through unmodified `WeightSpacePipeline.from_pretrained("{repo_id}")` '
            + ("accelerated with `theta_kernels.accelerate_theta` " if is_kernels_eval else "")
            + recon_protocol
            + " and `embed.ipynb` (128-d mean-pooled valid-token latent embedding cosine similarity vs FP32, "
            "compared apples-to-apples against our measured FP32 baseline in the same harness).\n\n"
            + _render_reconstruction_table(
                backbone,
                eval_results,
                fp32_eval_results=fp32_eval_results,
                eager_eval_results=eager_eval_results,
                is_kernels_eval=is_kernels_eval,
            )
        )
        sec_idx += 1
    if latent_opt_results is not None:
        benchmark_sections.append(
            f"### {sec_idx}. Latent Optimization Speedup (`SmallCNN` CIFAR-10, Blog §5.4)\n\n"
            + _render_latent_opt_table(backbone, latent_opt_results, adam_ref_results=adam_ref_results)
        )
        sec_idx += 1
    if smoothness_results is not None:
        benchmark_sections.append(
            f"### {sec_idx}. KL Latent-Space Smoothness Under Noise (Blog §5.5)\n\n"
            + _render_smoothness_table(
                backbone,
                smoothness_results,
                fp32_smoothness_results=fp32_smoothness_results,
            )
        )
        sec_idx += 1
    if fidelity_table:
        benchmark_sections.append(
            f"### {sec_idx}. Numerical & Differentiable Refinement Fidelity vs Official FP32\n\n"
            + fidelity_table
        )
        sec_idx += 1
    if bench_table:
        benchmark_sections.append(
            f"### {sec_idx}. GPU Inference & Refinement Latency, Speedup & VRAM\n\n"
            + bench_table
        )
        sec_idx += 1

    if benchmark_sections:
        benchmark_sections.append(
            "> **Evaluation scope vs. the original Theta blog:** Covers Blog §5.2–§5.3 (7-network 10-step refinement), "
            "§5.4 (`SmallCNN` CIFAR-10 across all 10 official seeds `2000–2009` with `shell_steps=1500` per `train.ipynb`), "
            "and §5.5 (21-level ResNet-18 window-0 smoothness on `theta-3B`). Blog §5.1 50k-model 1-NN retrieval is proxied "
            "via 128-d pooled embedding cosine vs. FP32 on the 7 eval networks; 50/200-step refinement curves, Tiny ViT, and "
            "Higgs MLP tasks are omitted. Full JSONs and methodology audit live in "
            f"[`theta-quant`]({GITHUB_REPO_URL}).\n"
        )

    benchmarks_md = (
        "\n".join(benchmark_sections)
        if benchmark_sections
        else f"See [{GITHUB_REPO_URL}]({GITHUB_REPO_URL}) for the full evaluation and benchmarking suite.\n"
    )

    fidelity_glance_row = (
        f"| Mean 128-d Embedding Cosine vs FP32 | {_fmt_num(emb_cos, '.5f')} |"
        if emb_cos is not None
        else (
            f"| Decode / Gradient Cosine vs FP32 | {_fmt_num(bench_dec_cos, '.5f')} / {_fmt_num(bench_grad_cos, '.5f')} |"
            if bench_dec_cos is not None
            else "| Mean 128-d Embedding Cosine vs FP32 | — |"
        )
    )

    if variant == "nvfp4":
        kernels_snippet = f"""from theta_kernels import accelerate_theta, load_theta_pipeline

# Keep NVFP4 weights compressed on load (~1.7-5.5 s vs ~50 s CPU dequant)
pipeline = load_theta_pipeline("{repo_id}", device="cuda", native_nvfp4=True)
pipeline = accelerate_theta(
    pipeline,
    mode="w4a8",
    backward_mode="w4a8",
    fuse_ops=True,
    attention_mode="sage",
    low_memory=False,  # set True for zero-W^T adjoint backward (1.34 GiB lopt126 on 3B)
)"""
    elif variant == "w4a16-autoround":
        kernels_snippet = f"""from theta import WeightSpacePipeline
from theta_kernels import accelerate_theta

pipeline = WeightSpacePipeline.from_pretrained("{repo_id}").to("cuda")
pipeline = accelerate_theta(
    pipeline,
    mode="w4a8",
    backward_mode="w4a8",
    fuse_ops=True,
    attention_mode="sage",
)"""
    elif variant == "fp8":
        kernels_snippet = f"""from theta import WeightSpacePipeline
from theta_kernels import accelerate_theta

pipeline = WeightSpacePipeline.from_pretrained("{repo_id}").to("cuda")
pipeline = accelerate_theta(
    pipeline,
    mode="fp8",
    backward_mode="fp8",
    fuse_ops=True,
    fp8_repack_per_channel=True,
    fp8_sm89_f16_accum=True,
    attention_mode="sage",
    low_memory=True,  # lossless zero-W^T adjoint backward (-1.5 GiB VRAM on 3B)
)"""
    elif variant == "int8-w8a8":
        kernels_snippet = f"""from theta import WeightSpacePipeline
from theta_kernels import accelerate_theta

pipeline = WeightSpacePipeline.from_pretrained("{repo_id}").to("cuda")
pipeline = accelerate_theta(
    pipeline,
    mode="int8",
    backward_mode="int8",
    fuse_ops=True,
    attention_mode="sage",
)"""
    else:
        kernels_snippet = f"""from theta import WeightSpacePipeline
from theta_kernels import accelerate_theta

pipeline = WeightSpacePipeline.from_pretrained("{repo_id}").to("cuda")
pipeline = accelerate_theta(pipeline, mode="auto", fuse_ops=True)"""

    card = f"""---
{fm_yaml}
---

# {repo_id}

**{vmeta['title_suffix']}** release of [{base_repo}](https://huggingface.co/{base_repo}), Weight Space Labs' foundation model of neural networks — **drop-in compatible** with unmodified `wsl-theta`'s `WeightSpacePipeline.from_pretrained(...)`.

Encode PyTorch model weights into Theta's compact 128-d differentiable latent space, decode them back into functional networks, run 10-step latent refinement, and optimize networks in latent space with **{compression_ratio:.2f}× smaller disk footprint**.

- **Base model:** [{base_repo}](https://huggingface.co/{base_repo})
- **Format:** {vmeta['format_label']}
- **Quantized scope:** {quantized_module_count} core encoder/decoder Transformer block linears ({quantized_fraction * 100:.2f}% of {total_params / 1e9:.2f}B parameters); {ignored_count} conditioning/I/O/AdaLN/sampler linears preserved in full/half precision
- **Code & Fused Kernels (`theta-kernels`):** [{GITHUB_REPO_URL}]({GITHUB_REPO_URL})
- **Sibling `{backbone}` releases:** {sibling_links}
- **License:** MIT (matching upstream [{base_repo}](https://huggingface.co/{base_repo}))

## At a Glance

| Property | Value |
|---|---|
| Repository | `{repo_id}` |
| Base Checkpoint | `{base_repo}` ({_fmt_gb(fp32_bytes)} FP32) |
| Released Weight Size | {_fmt_gb(quant_bytes)} ({_fmt_gib(quant_bytes)}) |
| Compression Ratio vs FP32 | **{compression_ratio:.2f}×** |
| Total Parameters | {total_params:,} (`d_model={bstats['d_model']}`, `{bstats['num_layers']}` encoder + `{bstats['num_layers']}` decoder layers) |
| Quantized Parameters | {quantized_params:,} (**{quantized_fraction * 100:.2f}%**) |
| Peak GPU VRAM (10-step refine) | {_fmt_num(peak_vram_gib, '.2f', ' GiB')} |
{fidelity_glance_row}

### Hardware Compatibility

| GPU Architecture | Support |
|---|---|
{hw_rows}

## Quantization Methodology & Leak-Free Calibration

### Scheme & Precision Scope
- **Method:** {vmeta['quant_scheme']}.
- **Protected layers (`modules_to_not_convert` / `ignore`):** All {ignored_count} non-core linear modules are kept unquantized to preserve conditioning sensitivity and exact latent geometry:
  - Encoder & decoder `input_layer`, `output_layer`, and `position_embedding.mix`
  - All decoder `adaln.linear` and `final_adaln.linear` modulation heads
  - LAPE & description signal projection modules (`signal_modules.*`)
  - Gaussian latent sampler (`sampler.fc_mean`, `sampler.fc_std`)

### Zero-Leakage Calibration Provenance
{calib_provenance_md}

Every calibration pipeline enforces `check_no_eval_leakage(...)` against the held-out evaluation exclusion list so **zero** held-out evaluation networks or zoos ever enter calibration:
{exclusions_md}

## Benchmarks

{benchmarks_md}
## Quickstart

### Installation

```bash
pip install {pip_deps}
```

### Drop-In Encode, Decode & 10-Step Latent Refinement

```python
import copy
import torch
from torchvision.models import resnet18, ResNet18_Weights
from theta import EncodedModel, WeightSpacePipeline

device = "cuda"
pipeline = WeightSpacePipeline.from_pretrained("{repo_id}").to(device)
pipeline.model.requires_grad_(False)

# 1. Encode & decode any supported PyTorch network
net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1).eval()
encoded = pipeline.encode(net, batch_size=8)
decoded = pipeline.decode(encoded, batch_size=8)

reconstructed = copy.deepcopy(net)
reconstructed.load_state_dict(decoded.state_dict)

# 2. Optional: 10-step latent refinement (data-free weight matching)
windows = pipeline.prepare_state(encoded.state_dict)
refined_latents = []
for start in range(0, len(windows), 8):
    batch = windows[start : start + 8]
    tokens = torch.stack([w.tokens for w in batch]).float()
    mask = torch.stack([w.mask for w in batch])
    pos = torch.stack([w.pos for w in batch])
    signals = {{k: torch.stack([w.signals[k] for w in batch]) for k in batch[0].signals}}
    z = torch.stack([l.float() for l in encoded.latents[start : start + 8]]).to(device).requires_grad_()
    opt = torch.optim.Adam([z], lr=0.05)
    for _ in range(10):
        pred = pipeline.model.decode(z, pos, signals=signals)
        loss = (((pred - tokens) ** 2 * mask).sum((1, 2)) / ((tokens ** 2) * mask).sum((1, 2))).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    refined_latents.extend(z.detach().cpu().unbind(0))

refined = EncodedModel(latents=refined_latents, state_dict=encoded.state_dict)
reconstructed.load_state_dict(pipeline.decode(refined, batch_size=8).state_dict)
```

### Optional: Fused Kernel Acceleration (`theta-kernels` v5)

For **pure-Triton quantized FlashAttention-2 backward**, **Group-128 INT8 MLP fusion** (`64.96%` aligned 7-net Vision avg, `-0.07 pp` vs BF16), **532 TOPS SM 8.9 FP8 `cuBLASLt`**, **1-pass `NVFP4→FP8` unpack** (`63.75%` aligned Vision avg, GPT-2 NLL `6.46`), **sub-5 ms (`4.94 ms/step`, 6.35× BF16 / 7.09× FP32) latent optimization**, and **non-checkpointed `bs=8` (16k tokens/step) CUDA graphs** on 24 GB Ada — plus **1.86–1.97×** on Ampere (RTX 3090 Ti / 3080 Ti) and **1.75–1.85× vs FP16** on 11 GB Turing (RTX 2080 Ti) — wrap the pipeline with [`theta-kernels`]({GITHUB_REPO_URL}) (`quantized_attn_bwd="auto"` is enabled automatically):

```bash
pip install "theta-kernels @ git+{GITHUB_REPO_URL}.git"
```

```python
{kernels_snippet}
```

## License

Released under the [MIT License](https://github.com/weightspacelabs/theta/blob/main/LICENSE), matching the upstream [{base_repo}](https://huggingface.co/{base_repo}) checkpoint.

## Citation

If you use this quantized checkpoint, please cite Weight Space Labs' Theta release:

```bibtex
{THETA_BIBTEX}
```
"""
    return card


def write_model_card(
    output_path: str | Path,
    backbone: str,
    variant: str,
    *,
    namespace: str = DEFAULT_HF_NAMESPACE,
    manifest: dict[str, Any] | None = None,
    eval_results: dict[str, Any] | None = None,
    fp32_eval_results: dict[str, Any] | None = None,
    eager_eval_results: dict[str, Any] | None = None,
    is_kernels_eval: bool = False,
    latent_opt_results: dict[str, Any] | None = None,
    adam_ref_results: dict[str, Any] | None = None,
    smoothness_results: dict[str, Any] | None = None,
    fp32_smoothness_results: dict[str, Any] | None = None,
    bench_results: dict[str, Any] | None = None,
    extra_bench_results: list[dict[str, Any]] | None = None,
) -> Path:
    """Generate and write ``README.md`` to ``output_path``."""
    card = generate_model_card(
        backbone=backbone,
        variant=variant,
        namespace=namespace,
        manifest=manifest,
        eval_results=eval_results,
        fp32_eval_results=fp32_eval_results,
        eager_eval_results=eager_eval_results,
        is_kernels_eval=is_kernels_eval,
        latent_opt_results=latent_opt_results,
        adam_ref_results=adam_ref_results,
        smoothness_results=smoothness_results,
        fp32_smoothness_results=fp32_smoothness_results,
        bench_results=bench_results,
        extra_bench_results=extra_bench_results,
    )
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(card, encoding="utf-8")
    return out


def _load_optional_json(path: str | None) -> dict[str, Any] | None:
    if not path:
        return None
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"JSON file not found: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate a Hugging Face README.md model card for a quantized Theta release.")
    p.add_argument("--backbone", required=True, choices=tuple(OFFICIAL_BACKBONES))
    p.add_argument("--variant", required=True, choices=RELEASE_VARIANTS)
    p.add_argument("--namespace", default=DEFAULT_HF_NAMESPACE)
    p.add_argument("--out", required=True, help="Output README.md path.")
    p.add_argument("--manifest", default=None, help="Path to quantization_manifest.json.")
    p.add_argument("--eval-json", default=None, help="Path to 7-network eval result.json.")
    p.add_argument("--latent-opt-json", default=None, help="Path to latent_opt result.json.")
    p.add_argument("--bench-json", default=None, help="Path to theta_kernels/bench.py result.json.")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    out = write_model_card(
        args.out,
        backbone=args.backbone,
        variant=args.variant,
        namespace=args.namespace,
        manifest=_load_optional_json(args.manifest),
        eval_results=_load_optional_json(args.eval_json),
        latent_opt_results=_load_optional_json(args.latent_opt_json),
        bench_results=_load_optional_json(args.bench_json),
    )
    print(f"Wrote model card to {out}", flush=True)


if __name__ == "__main__":
    main()
