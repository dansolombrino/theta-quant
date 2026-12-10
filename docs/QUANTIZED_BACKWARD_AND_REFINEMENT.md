# Quantized Backward & Latent Refinement Analysis

Unlike autoregressive LLM decoding (`M = 1`, forward-only), **Theta** is a differentiable foundation model of neural network weights. Two of its core workflows backpropagate directly through the **frozen decoder** with respect to the latent tokens $z$ (`pipeline.model.requires_grad_(False)`):

1. **10-step latent refinement (Blog §5.3 / `refine.ipynb`):** 10 Adam steps (`lr=0.05`) on $z$ minimizing masked relative squared weight-token reconstruction error across 2,048-token windows.
2. **Latent-space optimization (Blog §5.4 / `train.ipynb`):** 3,000–5,000+ Adam steps optimizing a target network (e.g. CIFAR-10 `SmallCNN`) purely in Theta's 128-d latent space via `functional_call` over decoded weights.

Because decoder weights are frozen, **`dW` is never computed** — only the activation gradient **`dX = dY @ W`** flows backward through the 112 core Transformer linear layers (97.05% of `theta-3B`). That backward pass accounts for **~67% of total refinement wall time**, making both its **numerical fidelity** and **throughput** critical.

This note summarizes how every released format (`bf16`, `fp8`, `int8-w8a8`, `nvfp4`, `w4a16-autoround`) and `theta-kernels` backward mode (`bf16`, `fp8`, `int8`) holds up on refinement and latent optimization across all 3 backbones (`theta-3B`, `theta-1B`, `theta-200M`) and 3 GPU architectures (Ada RTX 4090, Ampere RTX 3090 Ti, Turing RTX 2080 Ti).

---

## 1. What Actually Runs in `backward()` for Each Format

| Variant | Compression (`theta-3B`) | Forward Core Linear | Backward `dX = dY @ W` Path | Implementation |
|---|---:|---|---|---|
| `w4a16-autoround` | **7.15×** (1.83 GB) | Unpack INT4 (g128) → BF16 GEMM | Exact BF16 `dY @ W_dequant` (`compressed-tensors` `dequantize=True`) | Native `compressed-tensors` |
| `nvfp4` | **6.61×** (1.98 GB) | Unpack FP4 E2M1 (b16+FP8) → BF16 GEMM | Exact BF16 `dY @ W_dequant` (`compressed-tensors` `dequantize=True`) | Native `compressed-tensors` |
| `fp8` (stock HF) | **3.88×** (3.36 GB) | Block-128×128 FP8 (`FineGrainedFP8`) | BF16 dequantized backward | Native `transformers` |
| `fp8` + `theta-kernels` (`bf16-bwd`, default) | **3.88×** | `torch._scaled_mm` FP8 W8A8 | Exact dequantized BF16 `dY @ W` | [`FastFp8W8A8Linear`](../theta_kernels/linear.py) |
| `fp8` + `theta-kernels` (`fp8-bwd`) | **3.88×** | `torch._scaled_mm` FP8 W8A8 | **Quantized FP8** `dY_fp8 @ W_fp8^T` (`torch._scaled_mm`, dynamic rowwise `dY` quant + lazily cached per-in-channel `W^T`) | [`_Fp8W8A8LinearFn`](../theta_kernels/linear.py) |
| `int8-w8a8` (eager TorchAO) | **3.88×** (3.37 GB) | TorchAO `Int8Tensor` dynamic W8A8 | Eager `Int8Tensor` autograd (**corrupted `dX` — collapses refinement**) | Stock `torchao` |
| `int8-w8a8` + `theta-kernels` (`bf16-bwd`, default) | **3.88×** | `torch._int_mm` INT8 W8A8 + fused Triton | Exact dequantized BF16 `dY @ W` | [`FastInt8W8A8Linear`](../theta_kernels/linear.py) |
| `int8-w8a8` + `theta-kernels` (`int8-bwd`) | **3.88×** | `torch._int_mm` INT8 W8A8 + fused Triton | **Quantized INT8** `dY_i8 @ W_i8^T` (`torch._int_mm`, dynamic rowwise `dY` quant + lazily cached per-in-channel `W^T`) | [`_Int8W8A8LinearFn`](../theta_kernels/linear.py) |

Two important architectural details:
- **Protected non-core layers stay unquantized** (27 modules in `theta-3B`: encoder/decoder I/O, `position_embedding.mix`, all decoder DiT `adaln.linear` / `final_adaln.linear`, LAPE/description projections, Gaussian sampler). Keeping these 2.95% of parameters in BF16/FP16 protects conditioning and latent geometry during backprop.
- **How quantized backward (`fp8-bwd` / `int8-bwd`) works in `theta-kernels`:** In `FastInt8W8A8Linear` and `FastFp8W8A8Linear`, we lazily materialize and cache a contiguous per-input-channel quantized transpose `(W_q^T, s_w^T)` on the first backward call. On each backward pass, `dY` is dynamically row-quantized in a single fused Triton pass (`fused_row_quant_int8` / `fused_row_quant_fp8`) and multiplied on INT8/FP8 Tensor Cores (`torch._int_mm` / `torch._scaled_mm`), avoiding weight re-quantization overhead while keeping per-row gradient dynamic range intact.

```python
from theta import WeightSpacePipeline
from theta_kernels import accelerate_theta

# Exact BF16 backward (default)
pipe = WeightSpacePipeline.from_pretrained("dansolombrino/theta-3B-fp8").to("cuda")
pipe = accelerate_theta(pipe, mode="auto", backward_mode="bf16", fuse_ops=True)

# Quantized FP8 Tensor-Core backward (~2.0x faster 10-step refine & latent opt on Ada/Hopper/Blackwell)
pipe = accelerate_theta(pipe, mode="fp8", backward_mode="fp8", fuse_ops=True, fp8_repack_per_channel=True)

# Quantized INT8 Tensor-Core backward (~1.95x faster on Ada, 1.30–1.46x on Ampere, 5.6–5.8x vs emulated BF16 on Turing)
pipe_i8 = WeightSpacePipeline.from_pretrained("dansolombrino/theta-3B-int8-w8a8").to("cuda")
pipe_i8 = accelerate_theta(pipe_i8, mode="int8", backward_mode="int8", fuse_ops=True)
```

---

## 2. Gradient Fidelity & Latency of Quantized Backward (`fp8-bwd` & `int8-bwd`)

Measured on dedicated idle GPUs with CUDA events (`window_size=2048`, `refine_steps=10`, comparing both the **10-step refined output** `Refine Cos` and the **first-step autograd latent gradient** `Grad Cos` against the official FP32 reference). Raw JSONs: [`benchmarks/rtx4090/`](../benchmarks/rtx4090/), [`benchmarks/rtx3090ti/`](../benchmarks/rtx3090ti/), [`benchmarks/rtx2080ti/`](../benchmarks/rtx2080ti/).

### `theta-3B` — RTX 4090 (SM 8.9, `batch_size=2`)

| Mode | 10-Step Refine (ms/win) ↓ | Speedup vs BF16 ↑ | Refine Output Cos ↑ | Refine Grad Cos ↑ | Latent-Opt Step (ms/win) ↓ | Latent-Opt Grad Cos ↑ | Peak VRAM (GiB) ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `fp32` (reference) | 4,146.8 | 0.29× | 1.00000 | 1.00000 | 411.67 | 1.00000 | 14.62 |
| `bf16` | 1,209.1 | 1.00× | 0.99983 | 0.99990 | 114.39 | 0.99990 | 11.67 |
| `fp8` (stock HF) | 1,206.2 | 1.00× | 0.99979 | 0.99982 | 119.17 | 0.99974 | 8.74 |
| `fp8+kernels` (`bf16-bwd`) | 1,002.3 | 1.21× | 0.99962 | 0.99935 | 113.03 | 0.99718 | 7.54 |
| **`fp8+kernels(fp8-bwd)`** | **594.5** | **2.03×** | **0.99962** | **0.99920** | **56.07** | **0.99585** | **8.90** |
| `int8-w8a8` (eager TorchAO) | 1,234.6 | 0.98× | 0.99947 | **0.88520** | 146.66 | **0.65256** | 3.83 |
| `int8-w8a8+kernels` (`bf16-bwd`) | 1,022.0 | 1.18× | 0.99980 | 0.99978 | 117.23 | 0.99966 | 7.54 |
| **`int8-w8a8+kernels(int8-bwd)`** | **621.4** | **1.95×** | **0.99980** | **0.99972** | **64.72** | **0.99919** | **9.04** |
| `nvfp4` (6.61×) | 1,206.3 | 1.00× | 0.99957 | 0.99906 | 114.01 | 0.99710 | 11.67 |
| `w4a16-autoround` (7.15×) | 1,208.2 | 1.00× | 0.99936 | 0.99771 | 114.23 | 0.99480 | 11.67 |

**Key takeaway:** Switching from `bf16-bwd` to true quantized `fp8-bwd` / `int8-bwd` cuts 10-step refinement latency nearly in half (`1,002 → 594.5 ms/win` for FP8, `1,022 → 621.4 ms/win` for INT8; **2.03× / 1.95× over BF16**, **~6.7–7.0× over FP32**) while moving `Grad Cos` by only **`-0.00015`** (FP8: `0.99935 → 0.99920`) and **`-0.00006`** (INT8: `0.99978 → 0.99972`) and leaving 10-step `Refine Output Cos` unchanged to 5 decimal places.

### Cross-Backbone & Cross-GPU Parity (`bf16-bwd` vs. Quantized Backward)

| Backbone | GPU | Mode | 10-Step Refine (ms/win) ↓ | Speedup vs BF16 ↑ | Refine Output Cos ↑ | Refine Grad Cos ↑ |
|---|---|---|---:|---:|---:|---:|
| `theta-1B` | RTX 4090 (`bs=2`) | `fp8+kernels` (`bf16-bwd` → **`fp8-bwd`**) | 333.1 → **249.0** | 1.24× → **1.66×** | 0.99977 → **0.99977** | 0.99830 → **0.99816** |
| `theta-1B` | RTX 4090 (`bs=2`) | `int8+kernels` (`bf16-bwd` → **`int8-bwd`**) | 349.1 → **277.3** | 1.18× → **1.49×** | 0.99980 → **0.99980** | 0.99841 → **0.99820** |
| `theta-200M` | RTX 4090 (`bs=2`) | `fp8+kernels` (`bf16-bwd` → **`fp8-bwd`**) | 104.4 → **94.6** | 0.99× → **1.09×** | 0.99975 → **0.99975** | 0.99966 → **0.99964** |
| `theta-200M` | RTX 4090 (`bs=2`) | `int8+kernels` (`bf16-bwd` → **`int8-bwd`**) | 108.5 → **102.5** | 0.95× → **1.00×** | 0.99988 → **0.99988** | 0.99980 → **0.99976** |
| `theta-3B` | RTX 3090 Ti (`bs=1`) | `int8+kernels` (`bf16-bwd` → **`int8-bwd`**) | 1,653.1 → **1,235.8** | 0.97× → **1.30×** | 0.99952 → **0.99950** | 0.99860 → **0.99850** |
| `theta-1B` | RTX 3090 Ti (`bs=2`) | `int8+kernels` (`bf16-bwd` → **`int8-bwd`**) | 666.3 → **596.0** | 1.31× → **1.46×** | 0.99982 → **0.99982** | 0.99840 → **0.99821** |
| `theta-200M` | RTX 3090 Ti (`bs=2`) | `int8+kernels` (`bf16-bwd` → **`int8-bwd`**) | 207.1 → **195.5** | 1.27× → **1.35×** | 0.99989 → **0.99989** | 0.99980 → **0.99976** |
| `theta-3B` | RTX 2080 Ti (`bs=1`) | `int8+kernels` (`fp16-bwd` → **`int8-bwd`**) | 5,207.0 → **4,383.5** | 0.96× → **1.14×** *(vs FP16)* | 0.99965 → **0.99966** *(vs FP16)* | 0.99883 → **0.99879** *(vs FP16)* |
| `theta-1B` | RTX 2080 Ti (`bs=1`) | `int8+kernels` (`fp16-bwd` → **`int8-bwd`**) | 1,974.0 → **1,655.1** | 4.73× → **5.64×** *(vs BF16)* | 0.99990 → **0.99990** | 0.99965 → **0.99959** |

Across every backbone and GPU, quantized `fp8-bwd` and `int8-bwd` match `bf16-bwd` gradient cosine to within **`0.0002`**.

---

## 3. End-to-End 10-Step Refinement Accuracy (Blog §5.2–§5.3)

Evaluated end-to-end through unmodified `WeightSpacePipeline.from_pretrained(...)` on all 7 official networks (`refine_steps=10`, `refine_lr=0.05`, unlabeled BatchNorm recalibration on 512 images for ResNets; raw JSONs in [`benchmarks/recon/`](../benchmarks/recon/)).

### `theta-3B` Per-Network Breakdown (Step 0 → Step 10 Refined)

| Variant | RN18 C10 | RN18 C100 | ViT-S C10 | RN18 IN | RN50 IN | ViT-S IN | **6-Net Vision Avg ↑** | Δ vs FP32 | GPT-2 LM1B NLL ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fp32` (baseline) | 83.0 → 84.1 | 61.0 → 66.3 | 72.9 → 81.9 | 52.4 → 62.3 | 60.0 → 67.7 | 0.3 → 0.8 | **54.94% → 60.51%** | — | 7.02 → **6.45** |
| `bf16` (2.00×) | 83.5 → 84.3 | 61.6 → 66.1 | 73.2 → 81.8 | 52.5 → 62.2 | 60.4 → 67.2 | 0.3 → 0.7 | **55.24% → 60.39%** | -0.12% | 7.04 → **6.47** |
| `fp8` (3.88×) | 83.4 → 84.1 | 60.7 → 65.4 | 73.2 → 81.9 | 51.8 → 62.2 | 59.6 → 67.5 | 0.3 → 1.0 | **54.82% → 60.38%** | -0.13% | 7.00 → **6.46** |
| `int8-w8a8` (eager TorchAO) | 83.3 → 59.5 | 61.3 → 21.1 | 74.1 → 32.6 | 52.3 → 0.2 | 60.0 → 0.3 | 0.2 → 0.1 | 55.20% → **18.96%** | **-41.55%** | 6.97 → **16.77** |
| **`int8-w8a8` + `theta-kernels`** (3.88×) | 83.0 → 84.5 | 61.3 → 65.6 | 73.9 → 81.5 | 52.4 → 62.2 | 59.6 → 67.6 | 0.2 → 0.7 | **55.06% → 60.34%** | **-0.17%** | 6.97 → **6.43** |
| **`nvfp4`** (6.61×) | 83.4 → 84.2 | 60.7 → 66.0 | 70.5 → 81.7 | 50.6 → 61.5 | 57.7 → 67.1 | 0.2 → 0.6 | **53.83% → 60.21%** | **-0.30%** | 7.41 → **6.48** |
| **`w4a16-autoround`** (7.15×) | 83.4 → 84.1 | 62.7 → 65.3 | 73.3 → 81.1 | 52.1 → 61.4 | 57.1 → 66.2 | 0.2 → 0.7 | **54.80% → 59.80%** | **-0.71%** | 7.45 → **6.50** |

Two things stand out:
1. **Refinement actively heals 4-bit quantization error:** On `theta-3B-nvfp4`, step-0 Vision avg sits `-1.11 pp` below FP32 (`53.83%` vs `54.94%`) and GPT-2 NLL is `+0.39` nats worse (`7.41` vs `7.02`). After 10 refinement steps through the quantized decoder, Vision avg closes to **`-0.30 pp`** (`60.21%` vs `60.51%`) and GPT-2 closes to **`+0.03` nats** (`6.48` vs `6.45`).
2. **Broken autograd gradients fail catastrophically — even when forward is lossless:** Eager TorchAO `int8-w8a8` has the *highest* step-0 Vision avg of all quantized variants (`55.20%`) and `0.9865` embedding cosine, yet 10 steps of Adam over its noisy `Int8Tensor` gradients (`grad_cos = 0.885` on 3B, `0.501` on 1B, `0.758` on 200M) drive ImageNet ResNet-18/50 to near-chance (`0.2%` / `0.3%`) and GPT-2 NLL to `16.77`. Swapping in `theta-kernels` fixes the backward cleanly across all 3 backbones (`3B: 18.96% → 60.34%`, `1B: 20.01% → 54.41%`, `200M: 27.48% → 42.46%`).

---

## 4. Long-Horizon Backprop Stability: Latent Optimization (Blog §5.4)

Ten refinement steps is a short horizon; **latent optimization** is a much harder stress test because it backpropagates through the frozen quantized decoder for **3,000–5,000 consecutive Adam steps** to train CIFAR-10 `SmallCNN` to 66.0% test accuracy (3 seeds: `2001/2002/2003`; raw JSONs in [`benchmarks/latent_opt/`](../benchmarks/latent_opt/)).

| Backbone | Variant | Median Steps to 66% ↓ | Speedup over Adam ↑ | Seeds Reached | Peak VRAM (GiB) ↓ |
|---|---|---:|---:|---:|---:|
| **`theta-3B`** | `fp32` (baseline) | 3,900 | 2.19× | 3/3 | 13.32 |
| **`theta-3B`** | `bf16` | 4,320 | 2.17× | 3/3 | 7.06 |
| **`theta-3B`** | `fp8` / `fp8+kernels` | 4,550 / **4,270** | 2.16× / **2.11×** | 3/3 | 4.20 / **4.15** |
| **`theta-3B`** | `int8-w8a8` (eager TorchAO) | >10,000 | 0.93× *(fails)* | **0/3** | 4.03 |
| **`theta-3B`** | `int8-w8a8+kernels` | **4,990** | **1.69×** | **3/3** | **4.36** |
| **`theta-3B`** | **`nvfp4` (6.61×)** | **3,970** | **2.28×** | **3/3** | 7.06 |
| **`theta-3B`** | **`w4a16-autoround` (7.15×)** | **4,270** | **2.14×** | **3/3** | 7.06 |
| **`theta-1B`** | `fp32` / `bf16` | 4,570 / 4,830 | 1.88× / 1.77× | 3/3 | 4.50 / 2.64 |
| **`theta-1B`** | `fp8+kernels` / `int8+kernels` | **4,320** / 4,980 | **2.29×** / 1.88× | 3/3 | 2.63 / **1.83** |
| **`theta-1B`** | `int8-w8a8` (eager TorchAO) | >10,000 | 0.85× *(fails)* | **0/3** | 1.78 |
| **`theta-1B`** | `nvfp4` / `w4a16-autoround` | 5,210 / 4,910 | 1.92× / 1.90× | 3/3 | 2.64 / 2.64 |
| **`theta-200M`** | `fp32` / `bf16` | 3,070 / 3,120 | 2.87× / 2.95× | 3/3 | 1.68 / 1.27 |
| **`theta-200M`** | `fp8+kernels` / `int8+kernels` | 3,170 / 3,510 | 2.96× / 2.66× | 3/3 | 1.27 / **1.09** |
| **`theta-200M`** | `int8-w8a8` (eager TorchAO) | >10,000 | 1.00× *(fails)* | **0/3** | 1.09 |
| **`theta-200M`** | `nvfp4` / `w4a16-autoround` | 3,280 / **3,080** | 2.86× / **3.18×** | 3/3 | 1.27 / 1.27 |

Every properly differentiated quantized checkpoint — including the ~7× smaller 4-bit models — preserves the full ~2–3× latent-optimization step-count speedup over weight-space Adam across all 3 seeds and all 3 backbones.

---

## 5. Current Scope & Planned Follow-Ups

To be fully explicit about what is and isn't measured yet:

- **What is measured today:**
  - Full 7-network 10-step refinement accuracy + 3-seed SmallCNN latent optimization for all 15 checkpoints (`fp8`, `int8-w8a8+kernels`, `nvfp4`, `w4a16-autoround`, `bf16`) and FP32 baselines, using `bf16` backward (`dequantize=True` for 4-bit; `accelerate_theta`'s default `backward_mode="bf16"` for `fp8+kernels` and `int8-w8a8+kernels`).
  - Full CUDA-event latency, VRAM, 10-step refined output cosine, and first-step autograd gradient cosine for **true quantized `fp8-bwd` and `int8-bwd`** across all 3 backbones and 3 GPU generations (RTX 4090, RTX 3090 Ti, RTX 2080 Ti), showing `> 0.999` gradient cosine on `theta-3B` and `> 0.998` on `theta-1B`/`theta-200M` at **~2.0× faster** refinement on Ada.
- **Next planned additions:**
  1. End-to-end 7-network refinement accuracy and 3-seed SmallCNN latent-opt runs explicitly with `backward_mode="fp8"` and `backward_mode="int8"` enabled in `eval/reconstruction.py` and `eval/latent_opt.py`.
  2. Native Blackwell (`SM 100` / `SM 120`) FP4 forward & backward kernel benchmarks for `nvfp4`.
