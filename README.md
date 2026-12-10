# theta-quant

**Production quantization (`BF16`, `FP8`, SmoothQuant `INT8 W8A8`, AutoRound `W4A16`, `NVFP4`) and fused Triton + Tensor-Core inference & latent-refinement kernels (`theta-kernels`) for [Weight Space Labs' Theta](https://weightspacelabs.ai/theta/) foundation models (`theta-3B`, `theta-1B`, `theta-200M`).**

- **15 drop-in Hugging Face checkpoints** — every checkpoint loads directly with unmodified `wsl-theta`'s `WeightSpacePipeline.from_pretrained(...)` and supports `encode()`, `decode()`, differentiable 10-step latent refinement, and latent optimization.
- **Up to 7.15× smaller disk footprint** — `theta-3B` shrinks from `13.07 GB` (FP32) to `3.36 GB` (FP8/INT8), `1.98 GB` (NVFP4), or `1.83 GB` (AutoRound INT4 W4A16).
- **Up to 2.04× faster than BF16 (7.91× faster than FP32)** — `theta-kernels` provides fused Triton `LayerNorm/AdaLN→INT8`, `GELU→INT8`, `QK-RMSNorm`, and `torch._scaled_mm` / `torch._int_mm` forward **and** quantized Tensor-Core `dX = dY_q @ W_q` backward passes for differentiable refinement and latent optimization.
- **Fixes eager TorchAO INT8 gradient degradation** — stock `TorchAO` INT8 degrades autograd gradient cosine similarity (`0.501` on `theta-1B`, `0.885` on `theta-3B`) and runs 2.5–4× slower than BF16; `theta-kernels` restores gradient cosine to **`0.9982–0.9997`** while running **1.94× faster than BF16 on Ada (RTX 4090)** and **1.35–1.46× faster on Ampere (RTX 3090 Ti)**.
- **Strict zero-leakage calibration** — calibrated on a SHA-256-verified 128-window corpus spanning 26 open-weight models (ViTs, language transformers, CNNs, small networks; 0 missing LAPE keys) with hard `check_no_eval_leakage(...)` enforcement against Weight Space Labs' held-out evaluation suite.

---

## Released Hugging Face Checkpoints

Browse all 15 checkpoints in the **[Quantized Theta Hugging Face Collection](https://huggingface.co/collections/dansolombrino/quantized-theta-weight-space-labs-6b1a7919048db0f43fa57699)**. Every checkpoint is published under the MIT license (preserving upstream `Copyright (c) 2026 WeightSpace Labs`) and verified end-to-end with unmodified `WeightSpacePipeline.from_pretrained(...)`:

| Backbone | Official FP32 | `bf16` (2.0×) | `fp8` (Block-128×128) | `int8-w8a8` (SmoothQuant + TorchAO) | `w4a16-autoround` (INT4 g128) | `nvfp4` (E2M1 Block-16) |
|---|---:|---|---|---|---|---|
| **`theta-3B`** (3.27B) | 13.07 GB | [`theta-3B-bf16`](https://huggingface.co/dansolombrino/theta-3B-bf16) (6.53 GB) | [`theta-3B-fp8`](https://huggingface.co/dansolombrino/theta-3B-fp8) (3.36 GB, **3.88×**) | [`theta-3B-int8-w8a8`](https://huggingface.co/dansolombrino/theta-3B-int8-w8a8) (3.37 GB, **3.88×**) | [`theta-3B-w4a16-autoround`](https://huggingface.co/dansolombrino/theta-3B-w4a16-autoround) (1.83 GB, **7.15×**) | [`theta-3B-nvfp4`](https://huggingface.co/dansolombrino/theta-3B-nvfp4) (1.98 GB, **6.61×**) |
| **`theta-1B`** (942M) | 3.77 GB | [`theta-1B-bf16`](https://huggingface.co/dansolombrino/theta-1B-bf16) (1.89 GB) | [`theta-1B-fp8`](https://huggingface.co/dansolombrino/theta-1B-fp8) (0.98 GB, **3.85×**) | [`theta-1B-int8-w8a8`](https://huggingface.co/dansolombrino/theta-1B-int8-w8a8) (0.98 GB, **3.84×**) | [`theta-1B-w4a16-autoround`](https://huggingface.co/dansolombrino/theta-1B-w4a16-autoround) (0.54 GB, **6.98×**) | [`theta-1B-nvfp4`](https://huggingface.co/dansolombrino/theta-1B-nvfp4) (0.58 GB, **6.47×**) |
| **`theta-200M`** (216M) | 0.86 GB | [`theta-200M-bf16`](https://huggingface.co/dansolombrino/theta-200M-bf16) (0.43 GB) | [`theta-200M-fp8`](https://huggingface.co/dansolombrino/theta-200M-fp8) (0.23 GB, **3.74×**) | [`theta-200M-int8-w8a8`](https://huggingface.co/dansolombrino/theta-200M-int8-w8a8) (0.23 GB, **3.73×**) | [`theta-200M-w4a16-autoround`](https://huggingface.co/dansolombrino/theta-200M-w4a16-autoround) (0.13 GB, **6.47×**) | [`theta-200M-nvfp4`](https://huggingface.co/dansolombrino/theta-200M-nvfp4) (0.14 GB, **6.05×**) |

> **Which checkpoint should I pick?**
> - **Ada / Hopper / Blackwell GPUs (RTX 4090, L40S, H100, RTX 5090):** `fp8` + `theta-kernels` for peak speed (**~2.0× vs BF16** on encode, decode, 10-step refine, and latent optimization) and 3.88× smaller weights.
> - **Ampere GPUs (RTX 3090 / 3090 Ti / A100):** `int8-w8a8` + `theta-kernels` for native INT8 Tensor-Core speedups (**1.30–1.46× vs BF16**) and 3.88× smaller weights.
> - **Minimum storage / download size:** `nvfp4` (6.61× smaller, higher numerical fidelity than INT4, Blackwell FP4-ready) or `w4a16-autoround` (7.15× smaller, fits `theta-3B` weights in 1.83 GB).
> - **Zero extra dependencies:** `bf16` (2.0× smaller, 4.0× faster than official FP32 with `wsl-theta` alone).

---

## Quickstart

### 1. Drop-In Usage with Unmodified `wsl-theta`

```bash
pip install wsl-theta transformers>=5.0  # for bf16 / fp8
# pip install torchao>=0.10              # additionally for int8-w8a8
# pip install compressed-tensors>=0.15   # additionally for w4a16-autoround / nvfp4
```

```python
import copy
import torch
from torchvision.models import resnet18, ResNet18_Weights
from theta import WeightSpacePipeline

pipeline = WeightSpacePipeline.from_pretrained("dansolombrino/theta-3B-fp8").to("cuda")
pipeline.model.requires_grad_(False)

net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1).eval()
encoded = pipeline.encode(net, batch_size=8)
decoded = pipeline.decode(encoded, batch_size=8)

reconstructed = copy.deepcopy(net)
reconstructed.load_state_dict(decoded.state_dict)
```

### 2. One-Line Kernel Acceleration (`theta-kernels`)

```bash
pip install "theta-kernels @ git+https://github.com/dansolombrino/theta-quant.git"
```

```python
from theta import WeightSpacePipeline
from theta_kernels import accelerate_theta

pipeline = WeightSpacePipeline.from_pretrained("dansolombrino/theta-3B-fp8").to("cuda")
pipeline = accelerate_theta(pipeline, mode="auto", fuse_ops=True)
# Now encode(), decode(), 10-step refine(), and latent optimization all use
# fused Triton epilogues + FP8/INT8 Tensor Cores (both forward and dX backward)!
```

For Ampere GPUs (SM 8.0 / SM 8.6), load `dansolombrino/theta-3B-int8-w8a8` and call the exact same `accelerate_theta(pipeline, mode="auto", fuse_ops=True)` — it automatically dispatches to `FastInt8W8A8Linear` (`torch._int_mm` forward + quantized INT8 `dX` backward) with fused `LayerNorm/AdaLN→INT8` and `GELU→INT8` Triton kernels.

---

## Why Theta Needs Custom W8A8 + Quantized-Backward Kernels

Unlike autoregressive LLM decoding (`M = 1` token per step, memory-bandwidth bound), Theta operates on full 2,048-token bidirectional weight windows (`M = B × 2048`, arithmetic intensity ≈ 1,120 FLOPs/byte):

- **Theta is 100% compute-bound**, not bandwidth-bound. Weight-only `W4A16` delivers **6.5–7.15× disk compression** while running at BF16 compute throughput (`1.00×` speed).
- **Real speedups require `W8A8` Tensor Core GEMMs** (`FP8` on SM 8.9+ via `torch._scaled_mm`, `INT8` on SM 8.0+ via `torch._int_mm`) paired with fused Triton epilogues that eliminate extra HBM round-trips for dynamic per-row quantization.
- **Refinement & latent optimization spend ~67% of their time in `backward()`** (`dX = dY @ W` through the frozen decoder). Using quantized Tensor-Core `dX = dY_q @ W_q` backward cuts 10-step refine and latent-optimization latency in half (`1,209 ms → 594.5 ms` on RTX 4090) while preserving gradient cosine similarity at **`> 0.999`**.

> **Deep Dive:** See [`docs/QUANTIZED_BACKWARD_AND_REFINEMENT.md`](docs/QUANTIZED_BACKWARD_AND_REFINEMENT.md) for the full breakdown of how each format (`nvfp4`, `w4a16-autoround`, `fp8`, `int8-w8a8`) and `theta-kernels` backward mode (`bf16-bwd`, `fp8-bwd`, `int8-bwd`) holds up across 10-step refinement, ~4k-step latent optimization, and gradient-fidelity benchmarks.

---

## Benchmarks

All latency, throughput, peak VRAM, output cosine (`cos`), and autograd gradient cosine (`gcos`) measurements were collected on dedicated, idle GPUs using CUDA events (`warmup=3`, `iters=10`, `window_size=2048`). Raw JSON outputs are checked into [`benchmarks/`](benchmarks/).

> **Hardware note ([`gpu-unlock`](https://github.com/Zagitta/gpu-unlock)):** All Ampere and Ada GeForce benchmarks (**RTX 4090**, **RTX 3090 Ti**, **RTX 3090**, **RTX 3080 Ti**) were measured with the open-source [`Zagitta/gpu-unlock`](https://github.com/Zagitta/gpu-unlock) boot module active, lifting NVIDIA's consumer half-rate cap on FP16/BF16/TF32 FP32-accumulate Tensor Core MMA to workstation/datacenter rates (Turing **RTX 2080 Ti** was tested stock). Outputs are bit-identical (zero impact on accuracy, NLL, weight $R^2$, gradient/embedding cosine, latent-opt step counts, or VRAM), and INT8/FP8 Tensor Core GEMMs are unaffected. On stock (locked) GeForce cards, absolute BF16/4-bit latencies will be slower, making the reported `W8A8` (`fp8+kernels` / `int8-w8a8+kernels`) speedups over BF16 **conservative lower bounds**.

### `theta-3B` — RTX 4090 (Ada Lovelace, SM 8.9, `batch_size=2`)

| Execution Mode | Encode (ms/win) ↓ | Decode (ms/win) ↓ | 10-Step Refine (ms/win) ↓ | Latent Opt (ms/win) ↓ | Speedup vs BF16 (Enc / Ref) ↑ | Peak VRAM (GiB) ↓ | Decode Cos ↑ | Grad Cos ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fp32` (official) | 188.95 | 192.19 | 4,146.8 | 411.67 | 0.25× / 0.29× | 14.62 | 1.00000 | 1.00000 |
| `bf16` | 47.48 | 48.49 | 1,209.1 | 114.39 | 1.00× / 1.00× | 11.67 | 0.99986 | 0.99990 |
| `bf16+compile` | 43.55 | 45.11 | 1,064.1 | 104.27 | 1.09× / 1.14× | 10.36 | 0.99986 | 0.99990 |
| `fp8` (stock HF `FineGrainedFP8`) | 41.45 | 42.46 | 1,206.2 | 119.17 | 1.15× / 1.00× | 8.74 | 0.99983 | 0.99982 |
| **`fp8+kernels(fp8-bwd)`** | **23.90** | **24.91** | **594.5** | **56.07** | **1.99× / 2.03×** | **8.90** | 0.99966 | 0.99920 |
| `int8-w8a8` (eager TorchAO) | 119.81 | 120.61 | 1,234.6 | 146.66 | 0.40× / 0.98× | 3.83 | 0.99983 | 0.88520 |
| **`int8-w8a8+kernels(int8-bwd)`** | **24.53** | **24.94** | **621.4** | **64.72** | **1.94× / 1.95×** | **9.04** | **0.99983** | **0.99972** |
| `w4a16-autoround` | 47.11 | 48.49 | 1,208.2 | 114.23 | 1.01× / 1.00× | 11.67 | 0.99936 | 0.99771 |
| `nvfp4` | 47.00 | 48.07 | 1,206.3 | 114.01 | 1.01× / 1.00× | 11.67 | 0.99959 | 0.99906 |

### `theta-3B` — RTX 3090 Ti (Ampere, SM 8.6, `batch_size=1`)

| Execution Mode | Encode (ms/win) ↓ | Decode (ms/win) ↓ | 10-Step Refine (ms/win) ↓ | Latent Opt (ms/win) ↓ | Speedup vs BF16 (Enc / Ref) ↑ | Peak VRAM (GiB) ↓ | Decode Cos ↑ | Grad Cos ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fp32` (official) | 341.68 | 346.49 | 7,986.2 | 794.47 | 0.19× / 0.20× | 10.39 | 1.00000 | 1.00000 |
| `bf16` | 65.62 | 68.23 | 1,605.7 | 160.54 | 1.00× / 1.00× | 8.89 | 1.00000 | 0.99984 |
| `bf16+compile` | 66.47 | 66.07 | 1,419.9 | 141.83 | 0.99× / 1.13× | 8.23 | 1.00000 | 0.99984 |
| `int8-w8a8` (eager TorchAO) | 211.92 | 214.82 | 2,201.8 | 220.41 | 0.31× / 0.73× | 3.50 | 0.99970 | 0.70902 |
| **`int8-w8a8+kernels(int8-bwd)`** | **48.69** | **49.88** | **1,235.8** | **123.50** | **1.35× / 1.30×** | **6.85** | **0.99971** | **0.99850** |
| `w4a16-autoround` | 65.07 | 68.16 | 1,607.9 | 160.69 | 1.01× / 1.00× | 8.89 | 0.99716 | 0.98938 |
| `nvfp4` | 65.19 | 68.10 | 1,605.3 | 160.48 | 1.01× / 1.00× | 8.89 | 0.99950 | 0.99750 |

### `theta-1B` & `theta-200M` Summary

| Backbone | GPU | Best Accelerated Mode | Encode (ms/win) | 10-Step Refine (ms/win) | Speedup vs BF16 (Enc / Ref) | Speedup vs FP32 (Enc / Ref) | Decode Cos / Grad Cos |
|---|---|---|---:|---:|---:|---:|---:|
| **`theta-1B`** | RTX 4090 (`bs=2`) | `fp8+kernels(fp8-bwd)` | **9.14** | **249.0** | **1.60× / 1.66×** | **7.03× / 6.22×** | 0.99979 / 0.99816 |
| **`theta-1B`** | RTX 4090 (`bs=2`) | `int8-w8a8+kernels(int8-bwd)` | **10.51** | **277.3** | **1.39× / 1.49×** | **6.12× / 5.58×** | 0.99982 / 0.99820 |
| **`theta-1B`** | RTX 3090 Ti (`bs=2`) | `int8-w8a8+kernels(int8-bwd)` | **19.32** | **596.0** | **1.31× / 1.46×** | **5.94× / 6.41×** | 0.99983 / 0.99821 |
| **`theta-200M`** | RTX 4090 (`bs=2`) | `fp8+kernels(fp8-bwd)` | **2.81** | **94.6** | **1.33× / 1.09×** | **5.80× / 4.49×** | 0.99976 / 0.99964 |
| **`theta-200M`** | RTX 3090 Ti (`bs=2`) | `int8-w8a8+kernels(int8-bwd)` | **6.14** | **195.5** | **1.28× / 1.35×** | **4.82× / 5.50×** | 0.99990 / 0.99976 |

### Turing (`SM 7.5`, 11 GB RTX 2080 Ti) — Automatic FP16 + INT8 `IMMA` Acceleration

Turing GPUs (RTX 2080 Ti, Tesla T4, Quadro RTX) have **no native BF16 Tensor Cores** (`BF16` GEMMs run 1.5× slower than FP32, and `BF16` SDPA falls back to `O(T²)` MATH attention, causing `theta-3B` to OOM on 11 GB). Calling `accelerate_theta(pipeline)` automatically detects `SM < 8.0` and promotes non-core compute/epilogues/SDPA to **native `FP16` (HMMA + Cutlass Memory-Efficient SDPA)** while running core linears on **105.5 TOPS `INT8` (`torch._int_mm` IMMA)**:

| Backbone | Mode (RTX 2080 Ti, 11 GB) | Encode (ms/win) ↓ | Decode (ms/win) ↓ | 10-Step Refine (ms/win) ↓ | Peak VRAM (GiB) ↓ | Speedup vs BF16 (Enc / Ref) ↑ | Speedup vs FP16 (Enc / Ref) ↑ |
|---|---|---:|---:|---:|---:|---:|---:|
| **`theta-3B`** (`bs=1`) | `fp32` / `bf16` (emulated) | OOM | OOM | OOM | >11.0 | — | — |
| **`theta-3B`** (`bs=1`) | `fp16` (HMMA + Eff-SDPA) | 194.50 | 201.48 | 5,004.9 | 8.87 | — | 1.00× / 1.00× |
| **`theta-3B`** (`bs=1`) | **`int8+kernels(fp16-ep, fp16-bwd)`** | **141.92** | **143.76** | 5,207.0 | **5.49** | — | **1.37×** / 0.96× |
| **`theta-3B`** (`bs=1`) | **`int8+kernels(fp16-ep, int8-bwd)`** | 175.74 | 176.76 | **4,383.5** | **6.84** | — | 1.11× / **1.14×** |
| **`theta-3B`** (`bs=2`) | **`int8+kernels(fp16-ep, int8-bwd)`** | **169.55** | **172.89** | 4,719.5 | **9.01** | — | 1.15× / 1.06× |
| **`theta-1B`** (`bs=1`) | `fp32` (official) | 251.23 | 256.44 | 7,459.0 | 5.96 | 1.63× / 1.25× | 0.33× / 0.30× |
| **`theta-1B`** (`bs=1`) | `bf16` (emulated on SM 7.5) | 410.00 | 422.22 | 9,327.7 | 6.84 | 1.00× / 1.00× | 0.20× / 0.24× |
| **`theta-1B`** (`bs=1`) | `fp16` (HMMA + Eff-SDPA) | 83.29 | 87.26 | 2,235.6 | 3.36 | 4.92× / 4.17× | 1.00× / 1.00× |
| **`theta-1B`** (`bs=1`) | **`int8+kernels(fp16-ep, fp16-bwd)`** | **50.97** | **54.37** | 1,974.0 | **2.17** | **8.04×** / 4.73× | **1.63×** / 1.13× |
| **`theta-1B`** (`bs=1`) | **`int8+kernels(fp16-ep, int8-bwd)`** | **53.47** | **57.36** | **1,655.1** | **2.60** | **7.67× / 5.64×** | **1.56× / 1.35×** |
| **`theta-200M`** (`bs=2`) | `bf16` (emulated on SM 7.5) | 121.55 | 122.47 | 2,784.0 | 4.19 | 1.00× / 1.00× | 0.20× / 0.24× |
| **`theta-200M`** (`bs=2`) | `fp16` (HMMA + Eff-SDPA) | 24.25 | 25.70 | 669.8 | 1.54 | 5.01× / 4.16× | 1.00× / 1.00× |
| **`theta-200M`** (`bs=2`) | **`int8+kernels(fp16-ep, int8-bwd)`** | **14.58** | **15.26** | **477.8** | **1.25** | **8.34× / 5.83×** | **1.66× / 1.40×** |

### 7-Network Reconstruction & 10-Step Refinement Accuracy (Blog §5.2–§5.3, All 15 Checkpoints)

Evaluated end-to-end through unmodified `WeightSpacePipeline.from_pretrained(...)` across 6 vision networks (ResNet-18 CIFAR-10/100/ImageNet, ResNet-50 ImageNet, ViT-S CIFAR-10/ImageNet) and GPT-2 LM1B (apples-to-apples against our measured FP32 baseline in the same harness; raw JSONs in [`benchmarks/recon/`](benchmarks/recon/)):

| Backbone | Variant | Vision Avg (Step 0 → 10) ↑ | Δ Refined vs FP32 | GPT-2 LM1B NLL (Step 10) ↓ | Mean 128-d Emb Cos ↑ |
|---|---|---:|---:|---:|---:|
| **`theta-3B`** | `fp32` (baseline) | 54.94% → 60.51% | — | 6.45 | 1.0000 |
| **`theta-3B`** | **`bf16`** (2.00×) | **55.24% → 60.39%** | **-0.12%** | 6.47 | **0.9988** |
| **`theta-3B`** | **`fp8`** (3.88×) | **54.82% → 60.38%** | **-0.13%** | **6.46** | **0.9618** |
| **`theta-3B`** | `int8-w8a8` (eager TorchAO) | 55.20% → 18.96% *(bwd collapse)* | -41.55% | 16.77 | 0.9865 |
| **`theta-3B`** | **`int8-w8a8` + `theta-kernels`** (3.88×) | **55.06% → 60.34%** | **-0.17%** | **6.43** | **0.9865** |
| **`theta-3B`** | **`nvfp4`** (6.61×) | **53.83% → 60.21%** | **-0.30%** | **6.48** | **0.9519** |
| **`theta-3B`** | **`w4a16-autoround`** (7.15×) | **54.80% → 59.80%** | **-0.71%** | 6.50 | 0.9314 |
| **`theta-1B`** | `fp32` (baseline) | 47.63% → 54.94% | — | 6.47 | 1.0000 |
| **`theta-1B`** | **`bf16`** (2.00×) | **46.96% → 54.93%** | **-0.01%** | 6.64 | **0.9984** |
| **`theta-1B`** | **`fp8`** (3.85×) | **44.43% → 54.88%** | **-0.06%** | 6.80 | 0.8088 |
| **`theta-1B`** | `int8-w8a8` (eager TorchAO) | 44.83% → 20.01% *(bwd collapse)* | -34.93% | 10.08 | 0.9679 |
| **`theta-1B`** | **`int8-w8a8` + `theta-kernels`** (3.84×) | **44.78% → 54.41%** | **-0.53%** | 6.95 | **0.9684** |
| **`theta-1B`** | **`nvfp4`** (6.47×) | **38.08% → 53.21%** | **-1.73%** | **7.03** | **0.8599** |
| **`theta-1B`** | **`w4a16-autoround`** (6.98×) | **32.11% → 53.00%** | **-1.94%** | 7.57 | 0.8209 |
| **`theta-200M`** | `fp32` (baseline) | 37.98% → 43.93% | — | 6.98 | 1.0000 |
| **`theta-200M`** | **`bf16`** (2.00×) | **36.61% → 43.98%** | **+0.05%** | 7.09 | **0.9973** |
| **`theta-200M`** | **`fp8`** (3.74×) | **36.45% → 43.61%** | **-0.32%** | **6.92** | 0.8382 |
| **`theta-200M`** | `int8-w8a8` (eager TorchAO) | 34.78% → 27.48% *(bwd collapse)* | -16.45% | 8.55 | 0.9752 |
| **`theta-200M`** | **`int8-w8a8` + `theta-kernels`** (3.73×) | **35.13% → 42.46%** | **-1.47%** | 6.99 | **0.9748** |
| **`theta-200M`** | **`nvfp4`** (6.05×) | **34.53% → 42.61%** | **-1.32%** | **6.96** | 0.7993 |
| **`theta-200M`** | **`w4a16-autoround`** (6.47×) | **33.22% → 41.30%** | **-2.63%** | 7.15 | 0.7225 |

> **Two key findings across all 3 backbones:**
> 1. **INT8 Refinement Rescue:** Eager `TorchAO` INT8 matches FP32 on forward encode/decode (Step 0) but collapses during 10-step refinement (`-16.5%` to `-41.6%`) due to inaccurate backward gradients through `Int8Tensor`. Applying `accelerate_theta(pipeline)` from `theta-kernels` simultaneously rescues refinement accuracy to within **-0.17% of FP32 on `theta-3B`** (and **-0.53% on `theta-1B`**) while running **1.30–1.95× faster than BF16** (and **5.6–8.3× faster than BF16 on Turing**).
> 2. **4-bit NVFP4 beats INT4 AutoRound everywhere:** `nvfp4` beats `w4a16-autoround` on every single backbone in Vision Avg (`3B: 60.21% vs 59.80%`, `1B: 53.21% vs 53.00%`, `200M: 42.61% vs 41.30%`), GPT-2 NLL (`6.48 vs 6.50`, `7.03 vs 7.57`, `6.96 vs 7.15`), and 128-d embedding cosine (`0.952 vs 0.931` on `3B`), reaching within **-0.30% of FP32 on `theta-3B` at 6.61× compression**.

### Latent Optimization Speedup (`SmallCNN` CIFAR-10, 3 Seeds, Blog §5.4)

Median training steps to reach **66.0% CIFAR-10 test accuracy** vs Adam on weights (`lr=0.003`, seeds `2001/2002/2003`; raw JSONs in [`benchmarks/latent_opt/`](benchmarks/latent_opt/)):

| Backbone | Official FP32 | `bf16` | `fp8` | `fp8` + `theta-kernels` | `int8-w8a8` (eager) | `int8-w8a8` + `theta-kernels` | `w4a16-autoround` | `nvfp4` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`theta-3B`** (RTX 4090) | 2.19× *(13.3 GiB)* | **2.17×** *(7.1 GiB)* | **2.16×** *(4.2 GiB)* | **2.11×** *(4.2 GiB)* | fails *(10k)* | **1.69×** *(4.4 GiB)* | **2.14×** *(7.1 GiB)* | **2.28×** *(7.1 GiB)* |
| **`theta-1B`** (RTX 3090) | 1.88× *(4.5 GiB)* | **1.77×** *(2.6 GiB)* | **1.90×** *(2.6 GiB)* | **2.29×** *(2.6 GiB)* | fails *(10k)* | **1.88×** *(1.8 GiB)* | **1.90×** *(2.6 GiB)* | **1.92×** *(2.6 GiB)* |
| **`theta-200M`** (RTX 3080 Ti) | 2.87× *(1.7 GiB)* | **2.95×** *(1.3 GiB)* | **3.21×** *(1.3 GiB)* | **2.96×** *(1.3 GiB)* | fails *(10k)* | **2.66×** *(1.1 GiB)* | **3.18×** *(1.3 GiB)* | **2.86×** *(1.3 GiB)* |

---

## Quantization Architecture & Leak-Free Calibration

### Protected Non-Core Precision Scope
Only the core encoder and decoder Transformer block attention/MLP linears (`c_attn`, `c_proj`, `c_fc`, `mlp.c_proj`) are quantized — accounting for **97.05%** of `theta-3B` (112 linears), **96.13%** of `theta-1B` (128 linears), and **93.12%** of `theta-200M` (64 linears). All conditioning, modulation, positional, and latent-sampling linears are explicitly protected via `modules_to_not_convert` / `ignore`:
- Encoder & decoder `input_layer`, `output_layer`, `position_embedding.mix`
- Every decoder DiT `adaln.linear` and `final_adaln.linear`
- LAPE & description signal projections (`signal_modules.*`)
- Gaussian latent sampler (`sampler.fc_mean`, `sampler.fc_std`)

### Zero-Leakage Weight-Space Calibration Corpus
Calibration uses 128 fixed-seed (`seed=42`) weight windows sampled from 26 open-weight models across 4 architecture families (8 ViTs, 6 language transformers, 6 CNNs, 6 small networks; 25% AdaLN-conditioned; 0 missing LAPE keys; full SHA-256 provenance in [`benchmarks/calibration_manifest.json`](benchmarks/calibration_manifest.json)). Every source is checked against `check_no_eval_leakage(...)` to guarantee zero overlap with Weight Space Labs' 7-network evaluation suite (`eval-zoo-*`, `WinKawaks/vit-small-patch16-224`, `torchvision:resnet18/50`, `SmallCNN`).

---

## Reproducing the Pipeline

```bash
git clone https://github.com/dansolombrino/theta-quant.git
cd theta-quant
pip install -e ".[all]"

# 1. Build leak-free 128-window calibration corpus
python -m calibration.corpus --out artifacts/calibration_windows.pt --manifest artifacts/manifest.json

# 2. Export checkpoints (CPU for bf16/fp8, CUDA GPU for SmoothQuant INT8 / AutoRound W4A16 / NVFP4)
python run_pipeline.py --stage export-cpu --backbones all --variants bf16,fp8
python run_pipeline.py --stage export-gpu --backbones all --variants int8-w8a8,w4a16-autoround,nvfp4

# 3. Benchmark kernels on your GPU
python run_pipeline.py --stage bench --backbones all --gpu-tag rtx4090 --device cuda

# 4. Run Weight Space Labs' official Blog §5.2–§5.4 evaluation suite
python run_pipeline.py --stage eval-recon --backbones all --variants all --include-fp32 --use-theta-kernels
python run_pipeline.py --stage eval-lopt --backbones all --variants all --include-fp32 --use-theta-kernels

# 5. Run the test suite (73 unit & integration tests)
CUDA_VISIBLE_DEVICES="" pytest -q tests/
```

---

## Repository Structure

```
theta-quant/
├── theta_kernels/       # Pip-installable fused Triton + Tensor-Core package (accelerate_theta, FastInt8/Fp8, bench)
├── calibration/         # Leak-free weight-space calibration corpus builder & verifier
├── quantize/            # BF16, FineGrainedFP8, SmoothQuant+TorchAO INT8, AutoRound W4A16 & NVFP4 exporters
├── eval/                # Official Blog §5.2–5.4 7-network recon, 128-d embedding & SmallCNN latent-opt suite
├── cards/               # HF model card generator & Hub publisher
├── benchmarks/          # Verified RTX 4090 (SM89), RTX 3090 Ti (SM86) & RTX 2080 Ti (SM75) JSONs & manifests
├── docs/                # Technical deep dives (quantized backward & latent refinement analysis)
├── tests/               # 73 unit & end-to-end integration tests
├── specs.py             # Shared architecture specs & eval-exclusion contract
└── run_pipeline.py      # Resumable end-to-end CLI orchestrator
```

---

## License & Citation

Code and quantized checkpoints are released under the [MIT License](LICENSE), matching upstream Weight Space Labs Theta checkpoints.

If you use these checkpoints or kernels, please cite Weight Space Labs' Theta release:

```bibtex
@article{wsl2026theta,
  author = {Knyazev, Boris and Lutz, Urban and Falk, Damian and Jin, David and Asefaw, Aron and Meynent, L{\'e}o and Gr{\"a}vinghoff, Moritz and Ettling, Tobias and Tzevelekakis, Konstantinos and St{\"a}deli, Rico and Borth, Damian},
  title = {Theta: A Foundation Model of Neural Networks},
  journal = {Weight Space Labs: Blog},
  year = {2026},
  note = {https://weightspacelabs.ai/theta/}
}
```
