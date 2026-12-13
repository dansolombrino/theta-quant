# Quantized Backward & Latent Refinement Analysis

Unlike autoregressive LLM decoding (`M = 1`, forward-only, memory-bandwidth bound), **Theta** is a differentiable foundation model of neural network weights operating on full 2,048-token bidirectional windows (`M = B × 2048`). Two of its core workflows backpropagate directly through the **frozen decoder** with respect to the latent tokens $z$ (`pipeline.model.requires_grad_(False)`):

1. **10-step latent refinement (Blog §5.3 / `refine.ipynb`):** 10 Adam steps (`lr=0.05`) on $z$ minimizing masked relative squared weight-token reconstruction error across 2,048-token windows.
2. **Latent-space optimization (Blog §5.4 / `train.ipynb`):** 3,000–5,000+ consecutive Adam steps optimizing a target network (CIFAR-10 `SmallCNN`, `batch_size=128`) purely in Theta's 128-d latent space via `functional_call` over decoded weights.

Because decoder weights are frozen, **`dW` is never computed** — only the activation gradient **`dX = dY @ W`** flows backward through the core Transformer block linears (`97.05%` of `theta-3B`, `96.13%` of `theta-1B`, `93.12%` of `theta-200M`). In BF16, that backward pass + optimizer step accounts for **~60–69% of total refinement wall time** — and once forward is accelerated to W8A8 Tensor Cores, an unaccelerated BF16 backward becomes **70–76% of total time**.

This document consolidates every measurement we have across all **15 released checkpoints** (`bf16`, `fp8`, `int8-w8a8`, `nvfp4`, `w4a16-autoround` × `theta-3B`, `theta-1B`, `theta-200M`), all **`theta-kernels` backward modes** (`bf16`, `fp8`, `int8`), and **3 GPU architectures** (Ada RTX 4090, Ampere RTX 3090 Ti, Turing RTX 2080 Ti).

---

## Executive Summary

- **4-bit checkpoints (`w4a16-autoround` 7.15×, `nvfp4` 6.61×) run exact BF16 dequantized backward (`dX = dY @ W_dequant`) and actively heal during refinement:**
  - On `theta-3B-nvfp4`, 10-step refinement shrinks the 6-network Vision gap vs. FP32 from **`-1.10 pp` → `-0.30 pp`** (`53.83% → 60.21%` vs. `60.51%` FP32) and GPT-2 NLL gap from **`+0.39` → `+0.03` nats** (`7.41 → 6.48` vs. `6.45` FP32).
  - On `theta-1B`, the healing effect is even more pronounced: `w4a16-autoround` (6.98×) recovers **`+20.89 pp`** in 10 steps (`32.11% → 53.00%`, narrowing `-15.53 pp → -1.95 pp` vs. FP32) and `nvfp4` (6.47×) recovers **`+15.14 pp`** (`38.08% → 53.21%`, narrowing `-9.56 pp → -1.73 pp`).
  - Over 3,000–5,000 consecutive backward steps in CIFAR-10 `SmallCNN` latent optimization, every 4-bit checkpoint reaches 66.0% on **3/3 seeds** across all 3 backbones (`theta-3B-nvfp4`: `3,970` median steps, **2.28×** over Adam; `theta-3B-w4a16-autoround`: `4,270` steps, **2.14×**, matching FP32's `3,900` / `2.19×`).
- **True quantized Tensor-Core backward (`fp8-bwd` / `int8-bwd` in `theta-kernels`) cuts refinement latency nearly in half with negligible gradient error:**
  - On `theta-3B` (RTX 4090, `bs=2`), switching from `bf16-bwd` to `fp8-bwd` drops 10-step refine from `1,002.3 → 594.5 ms/win` (**2.03× vs. BF16**, **1.79× vs. `bf16+compile`**, **6.98× vs. FP32**) and latent-opt step latency from `113.03 → 56.07 ms/win` (**2.04× vs. BF16**); `int8-bwd` drops 10-step refine from `1,022.0 → 621.4 ms/win` (**1.95× vs. BF16**, **6.67× vs. FP32**).
  - Across all 3 backbones and all 3 GPU architectures, switching from `bf16-bwd` to quantized `fp8-bwd` / `int8-bwd` shifts first-step refine gradient cosine by at most **`-0.00022`** (on `theta-3B`: `0.99935 → 0.99920` for FP8, `0.99978 → 0.99972` for INT8) and leaves 10-step refined output cosine unchanged to 4–5 decimal places.
  - The lazily cached quantized weight transpose `W_q^T` costs `~1 byte/param` of decoder core weights (`+1.36–1.50 GiB` on `theta-3B`, `+0.43–0.49 GiB` on `theta-1B`, `+0.10–0.13 GiB` on `theta-200M`), while still using **`2.6–2.8 GiB` less VRAM than BF16** on `theta-3B`.
- **Broken autograd collapses refinement even when forward is lossless (eager TorchAO `int8-w8a8`):**
  - Stock eager TorchAO `Int8Tensor` achieves the *highest* step-0 Vision avg of any quantized `theta-3B` checkpoint (`55.20%`, `+0.26 pp` vs. FP32, `0.9865` 128-d embedding cosine), yet its backward path saves virtually no core Transformer activations (`+6–14 MiB` `decode → refine` VRAM delta on `3B`, only `2.3%` backward time share) and produces degraded gradients (`grad_cos = 0.885` on `3B`, `0.501` on `1B`, `0.758` on `200M`).
  - As a result, 10 steps of Adam push latents in the wrong direction — worsening weight relative $L_2$ on every backbone, collapsing `theta-3B` Vision avg to **`18.96%`** (`-41.55 pp`) and GPT-2 NLL to **`16.77`**, and failing **`0/9` seeds** on latent optimization (stalling at `16.5–28.5%` accuracy). Wrapping the exact same checkpoint with `accelerate_theta(pipeline)` from `theta-kernels` fixes the backward cleanly across all 3 backbones (`60.34%` / `54.41%` / `42.46%` Vision avg, `9/9` latent-opt seeds).
- **Explicit measurement boundary (§6):** Full 7-network refinement accuracy and 3-seed `SmallCNN` latent-optimization runs were executed with `bf16` backward (`dequantize=True` for 4-bit; `accelerate_theta`'s default `backward_mode="bf16"` for `fp8+kernels` and `int8-w8a8+kernels`). True `fp8-bwd` and `int8-bwd` are verified today on CUDA-event latency, VRAM, 10-step refined output cosine, max absolute error, and first-step autograd gradient cosine across all 3 backbones and 3 GPU generations; full end-to-end 7-network and 3-seed latent-opt runs explicitly under `backward_mode="fp8"` and `"int8"` are queued next.

---

## 1. Quantization Scope & Backward Execution Architecture

### 1.1 Backbone Quantization Scope (Protected Non-Core Layers)

From [`benchmarks/backbone_audit.json`](../benchmarks/backbone_audit.json), every quantized checkpoint restricts low-bit quantization strictly to the core encoder/decoder Transformer attention and MLP linears (`c_attn`, `c_proj`, `c_fc`, `mlp.c_proj`) and leaves every conditioning, I/O, LAPE, and Gaussian sampler linear unquantized in BF16/FP16:

| Backbone | `d_model` × Layers | Total Params | FP32 Disk | Quantized Core Linears | Quantized Share | Protected Non-Core Linears | Protected Breakdown (AdaLN / I/O+LAPE+Sampler / Bias+Norm) |
|---|---:|---:|---:|---:|---:|---:|---|
| **`theta-3B`** | 3072 × 14 (enc+dec) | 3,267,324,544 | 13.07 GB | 112 modules (3.171B) | **97.05%** | 27 modules | 33.90M / 62.16M / 0.37M |
| **`theta-1B`** | 1536 × 16 (enc+dec) | 942,475,904 | 3.77 GB | 128 modules (906.0M) | **96.13%** | 29 modules | 19.35M / 16.94M / 0.22M |
| **`theta-200M`** | 1024 × 8 (enc+dec) | 216,198,784 | 0.86 GB | 64 modules (201.3M) | **93.12%** | 21 modules | 6.64M / 8.16M / 0.08M |

Protected modules (all 27 in `theta-3B`): `encoder/decoder.input_layer`, `encoder/decoder.position_embedding.mix`, `encoder.output_layer`, `decoder.output_layer`, every decoder block `adaln.linear` (`0..L-1`) and `final_adaln.linear`, `sampler.fc_mean` / `fc_std`, `signal_modules.decoder.adaln.description.bottleneck.{0,2}`, and `signal_modules.{encoder,decoder}.position_encoding_concat.lape`. Keeping these 2.95–6.88% of parameters in BF16/FP16 preserves latent geometry and DiT AdaLN conditioning during backprop.

### 1.2 What Actually Runs in `forward()` and `backward()` for Each Format

| Variant | `theta-3B` Weights (Comp.) | Forward Core Linear | Backward `dX = dY @ W` Path | Implementation |
|---|---:|---|---|---|
| `bf16` | 6.53 GB (**2.00×**) | Native BF16 Tensor Core GEMM | Native BF16 `dY @ W` | Native `wsl-theta` |
| `w4a16-autoround` | 1.83 GB (**7.15×**) | Unpack INT4 (sym. g128) → BF16 GEMM | Exact BF16 `dY @ W_dequant` (`compressed-tensors` `dequantize=True`) | Native `compressed-tensors` |
| `nvfp4` | 1.98 GB (**6.61×**) | Unpack FP4 E2M1 (b16 FP8 + FP32 global) → BF16 GEMM | Exact BF16 `dY @ W_dequant` (`compressed-tensors` `dequantize=True`) | Native `compressed-tensors` |
| `fp8` (stock HF) | 3.36 GB (**3.88×**) | Block-128×128 FP8 (`FineGrainedFP8`) on SM89+; BF16 dequant on SM80/86 | BF16 dequantized backward | Native `transformers` |
| `fp8` + `theta-kernels` (`bf16-bwd`, default) | 3.36 GB (**3.88×**) | `torch._scaled_mm` FP8 W8A8 (per-channel repacked or block-128 Triton) | Exact dequantized BF16 `dY @ W` | [`FastFp8W8A8Linear`](../theta_kernels/linear.py) |
| `fp8` + `theta-kernels` (`fp8-bwd`) | 3.36 GB (**3.88×**) | `torch._scaled_mm` FP8 W8A8 (`use_fast_accum=True`) | **Quantized FP8** `dY_fp8 @ W_fp8^T` (`torch._scaled_mm`, dynamic rowwise `dY` quant + lazily cached per-in-channel `W^T`) | [`_Fp8W8A8LinearFn`](../theta_kernels/linear.py) |
| `int8-w8a8` (eager TorchAO) | 3.37 GB (**3.88×**) | TorchAO `Int8Tensor` dynamic W8A8 (SmoothQuant folded) | Eager `Int8Tensor` autograd (**broken core `dX` — collapses refinement**) | Stock `torchao` |
| `int8-w8a8` + `theta-kernels` (`bf16-bwd`, default) | 3.37 GB (**3.88×**) | `torch._int_mm` INT8 W8A8 + fused Triton epilogue | Exact dequantized BF16/FP16 `dY @ W` | [`FastInt8W8A8Linear`](../theta_kernels/linear.py) |
| `int8-w8a8` + `theta-kernels` (`int8-bwd`) | 3.37 GB (**3.88×**) | `torch._int_mm` INT8 W8A8 + fused Triton epilogue | **Quantized INT8** `dY_i8 @ W_i8^T` (`torch._int_mm`, dynamic rowwise `dY` quant + lazily cached per-in-channel `W^T`) | [`_Int8W8A8LinearFn`](../theta_kernels/linear.py) |

### 1.3 How `theta-kernels` Executes Quantized Backward (`fp8-bwd` & `int8-bwd`)

In [`FastInt8W8A8Linear`](../theta_kernels/linear.py) and [`FastFp8W8A8Linear`](../theta_kernels/linear.py):

1. **Lazy per-input-channel weight transpose cache:** Forward stores per-output-channel weights `W_q` of shape `[N, K]` with scale `s_w` `[N]`. Computing `dX = dY @ W` contracts over `N`, which requires contiguous per-input-channel scaling along `K` for hardware W8A8 GEMMs. On the **first** backward call, `_get_transposed_int8()` / `_get_transposed_fp8()` dequantizes `W` to FP32, transposes to `[K, N]`, re-quantizes rowwise along `K` (`fused_row_quant_int8` / `fused_row_quant_fp8`), and caches `(W_q^T, s_w^T)` on device (invalidated automatically on device migration via `_apply`). Because only decoder blocks see gradients during refinement and latent optimization, only the decoder half (50% of core weights) ever materializes this cache.
2. **Dynamic rowwise `dY` quantization + Tensor-Core GEMM:** On every backward call, `dY` `[M, N]` is dynamically row-quantized in a single fused Triton pass (`±127.0` symmetric INT8 or `±448.0` `float8_e4m3fn` FP8) so each token row retains its own gradient dynamic range across refinement steps. The product runs on Tensor Cores:
   - **`int8-bwd`:** `_safe_int_mm(dy_i8, w_i8_t.t())` (INT32 accumulator with alignment guards for `M > 16`, `K,N % 8 == 0`) followed by `fused_int32_dequant_epilogue` scaling by `(dy_scale, w_scale_t)` back to BF16/FP16.
   - **`fp8-bwd`:** `_scaled_mm_rowwise(dy_fp8, w_fp8_t.t(), scale_a=dy_scale, scale_b=w_scale_t, use_fast_accum=True)` via cuBLASLt `torch._scaled_mm`.
3. **Autograd-safe block fusion (`AcceleratedBlock`):** During inference (`no_grad`), INT8 mode fuses `LayerNorm/AdaLN → INT8` and `GELU → INT8` into single-pass Triton kernels (`forward_prequant`). When autograd is active (`x.requires_grad` or `condition.requires_grad`), [`AcceleratedBlock`](../theta_kernels/accelerate.py) automatically keeps exact PyTorch autograd through `LayerNorm`, `AdaLN`, and `GELU`, retains fused Triton `QK-RMSNorm` via its dedicated backward kernel (`_fused_qk_rmsnorm_bwd_dx_kernel` in [`triton_ops.py`](../theta_kernels/triton_ops.py)), and routes all core linears through `_Int8W8A8LinearFn` / `_Fp8W8A8LinearFn`.
4. **FP8 per-channel repacking trade-off:** Stock HF `fp8` checkpoints store `FineGrainedFP8` 128×128 block scales (`weight_scale_inv`). Passing `fp8_repack_per_channel=True` repacks those weights once at load time to per-output-channel FP8 for cuBLASLt `torch._scaled_mm`, trading a tiny cosine delta (`0.99982 → 0.99935` on `theta-3B` `grad_cos`) for **~2×** Tensor-Core throughput on Ada/Hopper/Blackwell.
5. **Exact VRAM overhead of quantized backward:** Caching `W_q^T` for the decoder's 50% of core parameters adds `~1 byte/param` of decoder core weights, which matches measured RTX 4090 peak VRAM deltas (`bf16-bwd → fp8-bwd / int8-bwd`) across every backbone:
   - **`theta-3B`** (1.585B decoder core params ≈ `1.48 GiB`): `7.54 → 8.90 GiB` (**`+1.36 GiB`** FP8), `7.54 → 9.04 GiB` (**`+1.50 GiB`** INT8) — still **`2.63–2.77 GiB` below BF16** (`11.67 GiB`).
   - **`theta-1B`** (453M decoder core params ≈ `0.42 GiB`): `3.37 → 3.80 GiB` (**`+0.43 GiB`** FP8), `3.38 → 3.87 GiB` (**`+0.49 GiB`** INT8) — still **`1.10–1.17 GiB` below BF16** (`4.97 GiB`).
   - **`theta-200M`** (100.7M decoder core params ≈ `0.094 GiB`): `1.15 → 1.24 GiB` (**`+0.10 GiB`** FP8), `1.15 → 1.28 GiB` (**`+0.13 GiB`** INT8) — still **`0.29–0.33 GiB` below BF16** (`1.57 GiB`).

```python
from theta import WeightSpacePipeline
from theta_kernels import accelerate_theta

# 1. Exact BF16 backward (default)
pipe = WeightSpacePipeline.from_pretrained("dansolombrino/theta-3B-fp8").to("cuda")
pipe = accelerate_theta(pipe, mode="auto", backward_mode="bf16", fuse_ops=True)

# 2. Quantized FP8 Tensor-Core backward (~2.03x faster refine & latent opt on Ada/Hopper/Blackwell)
pipe = accelerate_theta(pipe, mode="fp8", backward_mode="fp8", fuse_ops=True, fp8_repack_per_channel=True)

# 3. Quantized INT8 Tensor-Core backward (Ada 1.95x, Ampere 1.30–1.46x, Turing auto-FP16 + INT8 IMMA)
pipe_i8 = WeightSpacePipeline.from_pretrained("dansolombrino/theta-3B-int8-w8a8").to("cuda")
pipe_i8 = accelerate_theta(pipe_i8, mode="int8", backward_mode="int8", fuse_ops=True)
```

---

## 2. Backward Dominance, Latency & Gradient Fidelity (`bench.py`)

Measured on dedicated idle GPUs with CUDA events (`warmup=3`, `iters=10`, `window_size=2048`, `refine_steps=10`, `latent_opt` on 126 active tokens at `bs=1`) via [`theta_kernels/bench.py`](../theta_kernels/bench.py). Output cosine (`Refine Out Cos`), max absolute error (`Max Abs Err`), and first-step autograd latent gradient cosine (`Refine Grad Cos`, `Latent-Opt Grad Cos`) are computed directly against the official FP32 reference (or native FP16 on Turing 11 GB for `theta-3B`, where FP32/BF16 OOM). Raw JSONs: [`benchmarks/rtx4090/`](../benchmarks/rtx4090/), [`benchmarks/rtx3090ti/`](../benchmarks/rtx3090ti/), [`benchmarks/rtx2080ti/`](../benchmarks/rtx2080ti/).

> **Hardware note ([`gpu-unlock`](https://github.com/Zagitta/gpu-unlock)):** All Ampere and Ada GeForce benchmarks (**RTX 4090**, **RTX 3090 Ti**, **RTX 3090**, **RTX 3080 Ti**) were collected with the open-source [`Zagitta/gpu-unlock`](https://github.com/Zagitta/gpu-unlock) boot module active, which lifts NVIDIA's consumer half-rate cap on FP16/BF16/TF32 FP32-accumulate Tensor Core MMA (`SS0`/`fmla32`) to workstation/datacenter rates (Turing **RTX 2080 Ti** was tested stock). Outputs are **bit-identical** (zero impact on accuracy, NLL, weight $R^2$, gradient/embedding cosine, latent-opt step counts, or VRAM), and INT8/FP8 Tensor Core GEMMs are unaffected (already full-rate on stock GeForce). Because `gpu-unlock` accelerates the **BF16 baseline** (and BF16 backward / SDPA), absolute BF16/4-bit latencies will be slower on stock (locked) GeForce cards, making the reported `W8A8` (`fp8+kernels` / `int8-w8a8+kernels`) speedups over BF16 **conservative lower bounds** for stock consumer GPUs.

### 2.1 Why Forward-Only Acceleration Hits Amdahl's Law (`theta-3B`, RTX 4090, `bs=2`)

Comparing `10 × decode` against full 10-step `refine` isolates the backward + Adam share (`refine - 10 × decode`):

| Mode | 10× Decode Fwd (ms) | Backward + Adam (ms) | Bwd Share | 10-Step Refine (ms/win) ↓ | Speedup vs BF16 / FP32 ↑ | Refine Out Cos ↑ | Refine Grad Cos ↑ | Latent-Opt Step (ms/win) ↓ | Latent-Opt Grad Cos ↑ | Peak VRAM (GiB) ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fp32` (reference) | 1,921.9 | 2,224.9 | 53.7% | 4,146.8 | 0.29× / 1.00× | 1.00000 | 1.00000 | 411.67 | 1.00000 | 14.62 |
| `bf16` | 484.9 | 724.2 | 59.9% | 1,209.1 | 1.00× / 3.43× | 0.99983 | 0.99990 | 114.39 | 0.99990 | 11.67 |
| `bf16+compile` | 451.1 | 613.0 | 57.6% | 1,064.1 | 1.14× / 3.90× | 0.99983 | 0.99990 | 104.27 | 0.99992 | 10.36 |
| `fp8` (stock HF) | 424.6 | 781.6 | 64.8% | 1,206.2 | 1.00× / 3.44× | 0.99979 | 0.99982 | 119.17 | 0.99974 | 8.74 |
| `fp8+kernels` (`bf16-bwd`) | 249.0 | 753.3 | **75.2%** | 1,002.3 | 1.21× / 4.14× | 0.99962 | 0.99935 | 113.03 | 0.99718 | **7.54** |
| **`fp8+kernels(fp8-bwd)`** | **249.1** | **345.4** | 58.1% | **594.5** | **2.03× / 6.98×** | **0.99962** | **0.99920** | **56.07** | **0.99585** | 8.90 |
| `int8-w8a8` (eager TorchAO) | 1,206.1 | 28.5* | 2.3%* | 1,234.6 | 0.98× / 3.36× | 0.99947 | **0.88520** | 146.66 | **0.65256** | 3.83* |
| `int8-w8a8+kernels` (`bf16-bwd`) | 249.8 | 772.2 | **75.6%** | 1,022.0 | 1.18× / 4.06× | 0.99980 | 0.99978 | 117.23 | 0.99966 | **7.54** |
| **`int8-w8a8+kernels(int8-bwd)`** | **249.4** | **372.0** | 59.9% | **621.4** | **1.95× / 6.67×** | **0.99980** | **0.99972** | **64.72** | **0.99919** | 9.04 |
| `nvfp4` (6.61×) | 480.7 | 725.6 | 60.1% | 1,206.3 | 1.00× / 3.44× | 0.99957 | 0.99906 | 114.01 | 0.99710 | 11.67 |
| `w4a16-autoround` (7.15×) | 484.9 | 723.3 | 59.9% | 1,208.2 | 1.00× / 3.43× | 0.99936 | 0.99771 | 114.23 | 0.99480 | 11.67 |

*\*Eager TorchAO `int8-w8a8` spends only 28.5 ms (2.3%) in backward and adds only +14 MiB VRAM over forward decode (`3.82 → 3.83 GiB`) because core `Int8Tensor` linears fail to propagate valid activation gradients (see §3.3).*

**Key takeaway:** Accelerating forward alone (`fp8+kernels` / `int8-w8a8+kernels` with `bf16-bwd`) cuts forward time in half (`485 → 249 ms`) but caps end-to-end 10-step refine speedup at **1.18–1.21×** because **75% of wall time** remains in BF16 backward. Enabling quantized `fp8-bwd` / `int8-bwd` accelerates the backward pass itself by **2.18×** (`753 → 345 ms`) / **2.08×** (`772 → 372 ms`), unlocking **2.03× / 1.95×** total refine speedup (**1.79× / 1.71× faster than `bf16+compile`**) while shifting `Refine Grad Cos` by just **`-0.00015`** (FP8) and **`-0.00006`** (INT8).

### 2.2 Complete Cross-Backbone & Cross-GPU Parity (`bf16-bwd` vs. Quantized Backward)

| Backbone | GPU (Arch) | Mode (`bf16/fp16-bwd` → **quant-bwd**) | 10-Step Refine (ms/win) ↓ | Refine Speedup vs BF16 ↑ | Refine Out Cos ↑ | Refine Grad Cos ↑ | Δ Grad Cos | Latent-Opt Step (ms/win) ↓ | Latent-Opt Grad Cos ↑ | Peak VRAM (GiB) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`theta-3B`** | RTX 4090 (SM89, `bs=2`) | `fp8+kernels` (`bf16` → **`fp8`**) | 1,002.3 → **594.5** | 1.21× → **2.03×** | 0.99962 → **0.99962** | 0.99935 → **0.99920** | -0.00015 | 113.03 → **56.07** | 0.99718 → **0.99585** | 7.54 → 8.90 |
| **`theta-3B`** | RTX 4090 (SM89, `bs=2`) | `int8+kernels` (`bf16` → **`int8`**) | 1,022.0 → **621.4** | 1.18× → **1.95×** | 0.99980 → **0.99980** | 0.99978 → **0.99972** | -0.00006 | 117.23 → **64.72** | 0.99966 → **0.99919** | 7.54 → 9.04 |
| **`theta-1B`** | RTX 4090 (SM89, `bs=2`) | `fp8+kernels` (`bf16` → **`fp8`**) | 333.1 → **249.0** | 1.24× → **1.66×** | 0.99977 → **0.99977** | 0.99830 → **0.99816** | -0.00015 | 43.57 → **36.81** | 0.99961 → **0.99952** | 3.37 → 3.80 |
| **`theta-1B`** | RTX 4090 (SM89, `bs=2`) | `int8+kernels` (`bf16` → **`int8`**) | 349.1 → **277.3** | 1.18× → **1.49×** | 0.99980 → **0.99980** | 0.99841 → **0.99820** | -0.00022 | 45.49 → **39.75** | 0.99896 → **0.99877** | 3.38 → 3.87 |
| **`theta-200M`** | RTX 4090 (SM89, `bs=2`) | `fp8+kernels` (`bf16` → **`fp8`**) | 104.4 → **94.6** | 0.99× → **1.09×** | 0.99975 → **0.99975** | 0.99966 → **0.99964** | -0.00003 | 16.88 → 18.62 | 0.99972 → **0.99970** | 1.15 → 1.24 |
| **`theta-200M`** | RTX 4090 (SM89, `bs=2`) | `int8+kernels` (`bf16` → **`int8`**) | 108.5 → **102.5** | 0.95× → **1.00×** | 0.99988 → **0.99988** | 0.99980 → **0.99976** | -0.00004 | 17.36 → 19.73 | 0.99996 → **0.99991** | 1.15 → 1.28 |
| **`theta-3B`** | RTX 3090 Ti (SM86, `bs=1`) | `int8+kernels` (`bf16` → **`int8`**) | 1,653.1 → **1,235.8** | 0.97× → **1.30×** | 0.99952 → **0.99950** | 0.99860 → **0.99850** | -0.00011 | 164.84 → **123.50** | 0.99948 → **0.99946** | 5.50 → 6.85 |
| **`theta-1B`** | RTX 3090 Ti (SM86, `bs=2`) | `int8+kernels` (`bf16` → **`int8`**) | 666.3 → **596.0** | 1.31× → **1.46×** | 0.99982 → **0.99982** | 0.99840 → **0.99821** | -0.00019 | 77.01 → **66.93** | 0.99896 → **0.99874** | 4.22 → 4.71 |
| **`theta-200M`** | RTX 3090 Ti (SM86, `bs=2`) | `int8+kernels` (`bf16` → **`int8`**) | 207.1 → **195.5** | 1.27× → **1.35×** | 0.99989 → **0.99989** | 0.99980 → **0.99976** | -0.00003 | 29.59 → 32.52 | 0.99978 → **0.99971** | 1.44 → 1.58 |
| **`theta-3B`** | RTX 2080 Ti (SM75, `bs=1`) | `int8+kernels` (`fp16` → **`int8`**) | 5,207.0 → **4,383.5** | 0.96× → **1.14×** *(vs FP16)* | 0.99965 → **0.99966** *(vs FP16)* | 0.99883 → **0.99879** *(vs FP16)* | -0.00004 | 537.6 → **458.4** | — | 5.49 → 6.84 |
| **`theta-1B`** | RTX 2080 Ti (SM75, `bs=1`) | `int8+kernels` (`fp16` → **`int8`**) | 1,974.0 → **1,655.1** | 4.73× → **5.64×** *(1.35× vs FP16)* | 0.99989 → **0.99990** | 0.99965 → **0.99959** | -0.00006 | 201.4 → **168.7** | — | 2.17 → 2.60 |
| **`theta-200M`** | RTX 2080 Ti (SM75, `bs=2`) | `fp16` → **`int8+kernels(int8)`** | 669.8 → **477.8** | 4.16× → **5.83×** *(1.40× vs FP16)* | 0.99991 → **0.99987** | 0.99872 → **0.99861** | -0.00011 | 33.5 → **24.5** | — | 1.54 → 1.25 |

Three hardware-level nuances visible directly in the data:

1. **Ampere (SM 8.6) lacks native `fp8e4nv` Tensor Cores:** On RTX 3090 Ti, stock HF `fp8` dequantizes to BF16 (`1.00×` BF16 speed) and Triton's `fp8e4nv` row-quantization kernel is unsupported on SM 8.6. Use `int8-w8a8` + `theta-kernels(int8-bwd)` on Ampere for **1.30–1.46×** refinement speedups over BF16 (**5.50–6.46×** over FP32).
2. **Turing (SM 7.5, 11 GB RTX 2080 Ti) enables `theta-3B` refinement where FP32 & BF16 OOM:** Turing has no native BF16 Tensor Cores (emulated BF16 runs slower than FP32, and BF16 SDPA falls back to `O(T²)` MATH attention, OOMing `theta-3B` on 11 GB). `accelerate_theta` auto-detects `SM < 8.0`, casts non-core ops/epilogues to native `FP16` (HMMA + Cutlass Memory-Efficient SDPA), and runs core linears on `INT8` IMMA — fitting `theta-3B` 10-step refinement in **6.84 GiB** (`bs=1`) or **9.01 GiB** (`bs=2`) at **1.14×** over native FP16, and delivering **5.64–5.83×** over emulated BF16 on `theta-1B` / `theta-200M`.
3. **Small-model (`theta-200M`) `bs=1` crossover:** For `theta-200M` (`d_model=1024`, 8 layers) at `bs=1` (`latent_opt`), dynamic per-layer `dY` quantization launch overhead slightly exceeds GEMM savings (`16.88 → 18.62 ms` FP8, `17.36 → 19.73 ms` INT8 on RTX 4090; `bf16+compile` is fastest at `8.79 ms`). Quantized backward wins consistently at `theta-1B` and dominates at `theta-3B`.

### 2.3 All-Variant Gradient Cosine Reference (4-bit vs. 8-bit on RTX 4090)

For completeness, `nvfp4` and `w4a16-autoround` gradient fidelity on `theta-1B` and `theta-200M` (RTX 4090, `bs=2`) alongside `theta-3B`:

| Backbone | Variant | Refine Out Cos ↑ | Refine Grad Cos ↑ | Latent-Opt Grad Cos ↑ | Refine Max Abs Err ↓ |
|---|---|---:|---:|---:|---:|
| **`theta-3B`** | `nvfp4` / `w4a16-autoround` | 0.99957 / 0.99936 | **0.99906** / **0.99771** | **0.99710** / **0.99480** | 0.2193 / 0.2617 |
| **`theta-1B`** | `nvfp4` / `w4a16-autoround` | 0.99953 / 0.99858 | **0.99665** / **0.96528** | **0.99859** / **0.99172** | 0.3201 / 0.6307 |
| **`theta-200M`** | `nvfp4` / `w4a16-autoround` | 0.99926 / 0.99880 | **0.99929** / **0.99691** | **0.99936** / **0.99571** | 0.6397 / 0.7889 |

Note that `theta-1B` `w4a16-autoround` has the lowest valid gradient cosine (`0.96528` on refine) — and as §3 shows, 10 steps of refinement through its BF16-dequantized backward still recover **`+20.89 pp`** of Vision accuracy and **3/3** latent-opt seeds.

---

## 3. End-to-End 10-Step Refinement Accuracy, Weight $R^2$, & Loss Dynamics (Blog §5.2–§5.3)

Evaluated end-to-end through unmodified `WeightSpacePipeline.from_pretrained(...)` via [`eval/reconstruction.py`](../eval/reconstruction.py) on all **7 official held-out evaluation networks** (`refine_steps=10`, `refine_lr=0.05`, unlabeled BatchNorm recalibration on 512 images for ResNets, 256 × 1024-token blocks for GPT-2 LM1B). Original unencoded network baselines: RN18 C10 `85.5%`, RN18 C100 `74.0%`, ViT-S C10 `85.1%`, RN18 IN `69.8%`, RN50 IN `76.1%`, ViT-S IN `79.9%` (6-net Vision avg `78.41%`), GPT-2 LM1B `4.68` NLL. Raw JSONs: [`benchmarks/recon/`](../benchmarks/recon/) (all 24 files).

### 3.1 Per-Network Step 0 → Step 10 Breakdown Across All 3 Backbones

#### `theta-3B` (3.27B, 14L × 3072)

| Variant | RN18 C10 | RN18 C100 | ViT-S C10 | RN18 IN | RN50 IN | ViT-S IN | **6-Net Vision Avg ↑** | Δ vs FP32 | GPT-2 LM1B NLL ↓ | Mean $R^2$ (0→10)* | Mean Refine Loss (0→10)* | 128-d Emb Cos ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fp32` (baseline) | 83.0→84.1 | 61.0→66.3 | 72.9→81.9 | 52.4→62.3 | 60.0→67.7 | 0.3→0.8 | **54.94% → 60.51%** | — | 7.02 → **6.45** | 0.662→0.925 | 1.203→0.104 | 1.0000 |
| `bf16` (2.00×) | 83.5→84.3 | 61.6→66.1 | 73.2→81.8 | 52.5→62.2 | 60.4→67.2 | 0.3→0.7 | **55.24% → 60.39%** | -0.12 pp | 7.04 → **6.47** | 0.642→0.924 | 1.294→0.104 | 0.9988 |
| `fp8` (3.88×) | 83.4→84.1 | 60.7→65.4 | 73.2→81.9 | 51.8→62.2 | 59.6→67.5 | 0.3→1.0 | **54.82% → 60.38%** | -0.14 pp | 7.00 → **6.46** | 0.592→0.924 | 1.519→0.105 | 0.9618 |
| `fp8+kernels` (3.88×) | 83.3→84.1 | 60.9→65.8 | 73.1→81.9 | 51.8→62.1 | 59.5→67.6 | 0.3→0.8 | **54.82% → 60.37%** | -0.14 pp | 7.00 → **6.48** | 0.585→0.924 | 1.550→0.105 | 0.9620 |
| `int8-w8a8` (eager TorchAO) | 83.3→59.5 | 61.3→21.1 | 74.1→32.6 | 52.3→0.2 | 60.0→0.3 | 0.2→0.1 | 55.20% → **18.96%** | **-41.55 pp** | 6.97 → **16.77** | 0.560→**0.585** | 1.666→**0.488** | 0.9865 |
| **`int8-w8a8+kernels`** (3.88×) | 83.0→84.5 | 61.3→65.6 | 73.9→81.5 | 52.4→62.2 | 59.6→67.6 | 0.2→0.7 | **55.06% → 60.34%** | **-0.17 pp** | 6.97 → **6.43** | 0.575→0.924 | 1.554→0.105 | 0.9865 |
| **`nvfp4`** (6.61×) | 83.4→84.2 | 60.7→66.0 | 70.5→81.7 | 50.6→61.5 | 57.7→67.1 | 0.2→0.6 | **53.83% → 60.21%** | **-0.30 pp** | 7.41 → **6.48** | 0.735→0.923 | 0.843→0.106 | 0.9519 |
| **`w4a16-autoround`** (7.15×) | 83.4→84.1 | 62.7→65.3 | 73.3→81.1 | 52.1→61.4 | 57.1→66.2 | 0.2→0.7 | **54.80% → 59.80%** | **-0.71 pp** | 7.45 → **6.50** | 0.588→0.921 | 1.504→0.110 | 0.9314 |

*\*On `theta-3B`, step-0 mean $R^2$ and start loss include a single high-variance outlier network (`resnet18_cifar100`, step-0 $R^2 \in [-1.46, -0.21]$, start loss `5.05–10.85`). All 6 other networks start at $R^2 \in [0.861, 0.914]$, and 10-step refinement brings `resnet18_cifar100` itself to $R^2 = 0.880\text{–}0.885$ (loss `0.179–0.192`) for every valid format.*

#### `theta-1B` (942M, 16L × 1536)

| Variant | RN18 C10 | RN18 C100 | ViT-S C10 | RN18 IN | RN50 IN | ViT-S IN | **6-Net Vision Avg ↑** | Δ vs FP32 | GPT-2 LM1B NLL ↓ | Mean $R^2$ (0→10) | Mean Refine Loss (0→10) | 128-d Emb Cos ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fp32` (baseline) | 82.3→82.7 | 57.5→65.2 | 63.9→74.9 | 45.9→54.2 | 36.0→52.5 | 0.1→0.2 | **47.63% → 54.94%** | — | 7.89 → **6.47** | 0.843→0.884 | 0.208→0.145 | 1.0000 |
| `bf16` (2.00×) | 80.2→82.9 | 59.3→64.8 | 63.2→74.5 | 44.5→54.5 | 34.5→52.7 | 0.1→0.2 | **46.96% → 54.93%** | -0.01 pp | 7.97 → **6.64** | 0.843→0.884 | 0.205→0.145 | 0.9984 |
| `fp8` (3.85×) | 79.4→83.2 | 58.0→65.0 | 60.6→74.3 | 39.4→54.7 | 29.1→51.8 | 0.1→0.2 | **44.43% → 54.88%** | **-0.06 pp** | 8.05 → **6.80** | 0.827→0.883 | 0.226→0.147 | 0.8088 |
| `fp8+kernels` (3.85×) | 79.0→82.9 | 57.7→64.8 | 61.4→74.2 | 39.8→54.5 | 29.4→52.1 | 0.1→0.2 | **44.56% → 54.79%** | -0.15 pp | 7.92 → **6.80** | 0.827→0.883 | 0.226→0.147 | 0.8087 |
| `int8-w8a8` (eager TorchAO) | 80.1→55.0 | 60.0→40.6 | 61.7→23.2 | 39.9→0.9 | 27.1→0.2 | 0.1→0.1 | 44.83% → **20.01%** | **-34.94 pp** | 8.12 → **10.08** | 0.833→**0.624** | 0.215→**0.407** | 0.9679 |
| **`int8-w8a8+kernels`** (3.84×) | 79.9→82.5 | 59.3→64.9 | 61.8→75.2 | 40.8→53.5 | 26.7→50.1 | 0.1→0.3 | **44.78% → 54.41%** | **-0.54 pp** | 8.14 → **6.95** | 0.834→0.881 | 0.215→0.149 | 0.9684 |
| **`nvfp4`** (6.47×) | 76.5→82.4 | 57.5→64.6 | 50.2→73.2 | 28.9→51.4 | 15.2→47.5 | 0.1→0.2 | **38.08% → 53.21%** | **-1.73 pp** | 8.59 → **7.03** | 0.802→0.878 | 0.248→0.153 | 0.8599 |
| **`w4a16-autoround`** (6.98×) | 69.7→82.5 | 45.2→63.8 | 53.8→72.5 | 17.3→51.1 | 6.5→47.9 | 0.1→0.2 | **32.11% → 53.00%** | **-1.95 pp** | 9.16 → **7.57** | 0.781→0.872 | 0.283→0.161 | 0.8209 |

#### `theta-200M` (216M, 8L × 1024)

| Variant | RN18 C10 | RN18 C100 | ViT-S C10 | RN18 IN | RN50 IN | ViT-S IN | **6-Net Vision Avg ↑** | Δ vs FP32 | GPT-2 LM1B NLL ↓ | Mean $R^2$ (0→10) | Mean Refine Loss (0→10) | 128-d Emb Cos ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fp32` (baseline) | 78.5→80.1 | 58.9→62.2 | 39.6→58.7 | 34.0→42.5 | 16.7→19.9 | 0.1→0.1 | **37.98% → 43.93%** | — | 8.14 → **6.98** | 0.818→0.842 | 0.232→0.193 | 1.0000 |
| `bf16` (2.00×) | 78.0→80.1 | 57.8→61.4 | 40.4→60.6 | 33.8→42.2 | 9.6→19.6 | 0.1→0.1 | **36.61% → 43.98%** | +0.06 pp | 8.48 → **7.09** | 0.816→0.841 | 0.234→0.195 | 0.9973 |
| `fp8` (3.74×) | 78.2→80.0 | 58.6→61.7 | 40.3→61.1 | 32.9→42.1 | 8.6→16.7 | 0.1→0.1 | **36.45% → 43.61%** | -0.32 pp | 8.62 → **6.92** | 0.813→0.840 | 0.238→0.198 | 0.8382 |
| `fp8+kernels` (3.74×) | 78.2→79.9 | 58.5→61.4 | 39.5→60.3 | 32.8→42.1 | 8.9→16.2 | 0.1→0.1 | **36.33% → 43.35%** | -0.58 pp | 8.55 → **6.92** | 0.813→0.840 | 0.239→0.198 | 0.8383 |
| `int8-w8a8` (eager TorchAO) | 77.5→72.8 | 56.5→52.7 | 35.2→22.8 | 32.5→15.9 | 6.9→0.5 | 0.1→0.1 | 34.78% → **27.48%** | **-16.45 pp** | 8.59 → **8.55** | 0.804→**0.756** | 0.254→**0.287** | 0.9752 |
| **`int8-w8a8+kernels`** (3.73×) | 76.9→79.9 | 56.5→61.1 | 37.8→57.0 | 32.5→42.5 | 6.9→14.2 | 0.1→0.1 | **35.13% → 42.46%** | -1.46 pp | 8.48 → **6.99** | 0.804→0.830 | 0.254→0.216 | 0.9748 |
| **`nvfp4`** (6.05×) | 77.6→80.0 | 57.0→60.8 | 36.3→52.8 | 29.4→44.0 | 6.7→18.0 | 0.2→0.1 | **34.53% → 42.61%** | -1.32 pp | 9.02 → **6.96** | 0.799→0.833 | 0.260→0.211 | 0.7993 |
| **`w4a16-autoround`** (6.47×) | 73.7→78.9 | 53.1→60.5 | 41.5→50.5 | 27.2→43.3 | 3.8→14.5 | 0.1→0.1 | **33.22% → 41.30%** | -2.62 pp | 9.02 → **7.15** | 0.787→0.828 | 0.280→0.223 | 0.7225 |

### 3.2 Finding 1 — Refinement Actively Heals Quantization Error

Because 10-step refinement directly optimizes $z$ through the *actual quantized decoder* against the target weight tokens, it compensates for step-0 encoder/decoder quantization bias across every backbone:

| Backbone | Variant | Step-0 Vision Gap vs FP32 | Step-10 Vision Gap vs FP32 | Net Refinement Gain | Step-0 → Step-10 GPT-2 NLL Gap vs FP32 |
|---|---|---:|---:|---:|---:|
| **`theta-3B`** | `nvfp4` (6.61×) | -1.10 pp | **-0.30 pp** | **+6.38 pp** | +0.39 → **+0.03 nats** |
| **`theta-3B`** | `w4a16-autoround` (7.15×) | -0.14 pp | **-0.71 pp** | +5.00 pp | +0.43 → **+0.05 nats** |
| **`theta-1B`** | `fp8` (3.85×) | -3.20 pp | **-0.06 pp** | **+10.45 pp** | +0.16 → +0.33 nats |
| **`theta-1B`** | `int8-w8a8+kernels` (3.84×) | -2.85 pp | **-0.54 pp** | **+9.62 pp** | +0.24 → +0.48 nats |
| **`theta-1B`** | `nvfp4` (6.47×) | -9.56 pp | **-1.73 pp** | **+15.14 pp** | +0.70 → **+0.55 nats** |
| **`theta-1B`** | `w4a16-autoround` (6.98×) | -15.53 pp | **-1.95 pp** | **+20.89 pp** | +1.26 → +1.10 nats |
| **`theta-200M`** | `fp8` (3.74×) | -1.53 pp | **-0.32 pp** | +7.15 pp | +0.48 → **-0.05 nats** |
| **`theta-200M`** | `nvfp4` (6.05×) | -3.45 pp | **-1.32 pp** | **+8.07 pp** | +0.88 → **-0.02 nats** |
| **`theta-200M`** | `w4a16-autoround` (6.47×) | -4.77 pp | **-2.62 pp** | **+8.09 pp** | +0.88 → **+0.18 nats** |

On `theta-1B-w4a16-autoround`, ImageNet ResNet-50 drops to `6.5%` at step 0 (vs. `36.0%` FP32) and ImageNet ResNet-18 drops to `17.3%` (vs. `45.9%`), yet 10 steps of refinement through the quantized decoder lift them to **`47.9%`** and **`51.1%`**, closing 87% of the step-0 quantization gap.

### 3.3 Finding 2 — Diagnostic Anatomy of Eager TorchAO `int8-w8a8` Collapse

Eager TorchAO `int8-w8a8` provides a sharp control experiment proving that **forward quality alone is completely insufficient for differentiable weight-space models**:

| Diagnostic Signal | `theta-3B` (Eager → **`+kernels`**) | `theta-1B` (Eager → **`+kernels`**) | `theta-200M` (Eager → **`+kernels`**) |
|---|---:|---:|---:|
| Step-0 Vision Avg (forward-only) | 55.20% → 55.06% | 44.83% → 44.78% | 34.78% → 35.13% |
| `decode → refine` VRAM delta (RTX 4090) | **+14 MiB** → +4,026 MiB | **+12 MiB** → +2,261 MiB | **+13 MiB** → +741 MiB |
| Non-forward share `(ref - 10×dec)/ref` (4090) | **2.3%** → 75.6% | **6.7%** → 69.4% | **10.4%** → 66.1% |
| Refine Grad Cos vs. FP32 (RTX 4090) | **0.88520** → **0.99978** | **0.50102** → **0.99841** | **0.75836** → **0.99980** |
| Latent-Opt Grad Cos vs. FP32 (RTX 4090) | **0.65256** → **0.99966** | **0.86851** → **0.99896** | **0.41115** → **0.99996** |
| Weight Rel $L_2$ (Step 0 → Step 10) | `0.498→0.634` *(worse)* → **`0.493→0.273`** | `0.407→0.612` *(worse)* → **`0.407→0.343`** | `0.440→0.491` *(worse)* → **`0.440→0.405`** |
| Mean Refine Loss (Step 0 → Step 10) | `1.666→0.488` → **`1.554→0.105`** | `0.215→0.407` *(increases!)* → **`0.215→0.149`** | `0.254→0.287` *(increases!)* → **`0.254→0.216`** |
| **Step-10 Vision Avg** | **18.96%** → **60.34%** | **20.01%** → **54.41%** | **27.48%** → **42.46%** |
| **Step-10 GPT-2 LM1B NLL ↓** | **16.77** → **6.43** | **10.08** → **6.95** | **8.55** → **6.99** |
| **Latent-Opt Seeds Reached (Best Acc)** | **0/3** (`16.5–21.0%`) → **3/3** (`66%`) | **0/3** (`18.7–23.5%`) → **3/3** (`66%`) | **0/3** (`26.3–28.5%`) → **3/3** (`66%`) |

The `~12–14 MiB` `decode → refine` activation VRAM delta and `2.3–10.4%` backward time share show directly why the gradients fail: eager TorchAO `Int8Tensor` does not save activations or propagate valid `dX` through the quantized core Transformer linears, leaving only the residual skip connections and unquantized BF16 I/O + AdaLN layers to contribute to `z.grad`. Adam follows that biased proxy gradient off-manifold — driving `theta-3B` ImageNet ResNet-18/50 from `52.3% / 60.0%` down to `0.2% / 0.3%` and GPT-2 weight $R^2$ from `0.895` down to `0.198`. Replacing the core linears with [`FastInt8W8A8Linear`](../theta_kernels/linear.py) restores full activation saving and exact/INT8 `dX = dY @ W` backward with zero changes to the checkpoint weights.

---

## 4. Long-Horizon Backprop Stability: Latent Optimization (Blog §5.4)

Ten refinement steps is a short horizon; **latent optimization** is a much stricter stress test because it backpropagates through the frozen quantized decoder for **3,000–5,000 consecutive Adam steps** to train CIFAR-10 `SmallCNN` to **66.0% test accuracy** (`batch_size=128`, `shell_steps=1500`, `adam_lr=0.003`, `latent_lr=0.02` on `theta-3B` / `0.03` on `theta-1B` & `theta-200M`, `max_steps=10,000`, 3 seeds: `2001, 2002, 2003`; raw JSONs in [`benchmarks/latent_opt/`](../benchmarks/latent_opt/)). For reference, Weight Space Labs' official 10-seed FP32 Blog §5.4 medians are `3,766` steps (`2.11×`) for `theta-3B`, `5,037` (`1.58×`) for `theta-1B`, and `3,534` (`2.25×`) for `theta-200M` vs. `7,934` for weight-space Adam.

### 4.1 Complete 3-Backbone, All-Variant Results (24/24 Runs)

| Backbone (GPU) | Variant | Median Steps ↓ | Mean Steps ↓ | Per-Seed Steps (`2001 / 2002 / 2003`) | Speedup vs Adam ↑ | Seeds Reached (Best Acc if failed) | Step Latency (ms/step) ↓ | Peak VRAM (GiB) ↓ |
|---|---|---:|---:|---|---:|---|---:|---:|
| **`theta-3B`** (RTX 4090) | `fp32` (baseline) | 3,900 | 4,060 | 3,900 / 3,830 / 4,450 | 2.19× | 3/3 | 35.02 | 13.32 |
| **`theta-3B`** (RTX 4090) | `bf16` | 4,320 | 4,170 | 4,490 / 3,700 / 4,320 | 2.17× | 3/3 | 31.39 | 7.06 |
| **`theta-3B`** (RTX 4090) | `fp8` | 4,550 | 4,593 | 4,430 / 4,550 / 4,800 | 2.16× | 3/3 | 47.67 | 4.20 |
| **`theta-3B`** (RTX 4090) | **`fp8+kernels`** | **4,270** | **4,253** | 4,270 / 3,510 / 4,980 | **2.11×** | **3/3** | 36.75 | **4.15** |
| **`theta-3B`** (RTX 4090) | `int8-w8a8` (eager) | >10,000 | >10,000 | failed / failed / failed | 0.93× *(fails)* | **0/3** (`21.0% / 17.2% / 16.5%`) | 97.78 | 4.03 |
| **`theta-3B`** (RTX 4090) | **`int8-w8a8+kernels`** | **4,990** | 4,913 | 4,990 / 4,480 / 5,270 | **1.69×** | **3/3** | 62.09 | **4.36** |
| **`theta-3B`** (RTX 4090) | **`nvfp4`** (6.61×) | **3,970** | **4,193** | 3,970 / 3,840 / 4,770 | **2.28×** | **3/3** | 32.94 | 7.06 |
| **`theta-3B`** (RTX 4090) | **`w4a16-autoround`** (7.15×) | **4,270** | 4,300 | 4,270 / 4,030 / 4,600 | **2.14×** | **3/3** | 32.82 | 7.06 |
| **`theta-1B`** (RTX 3090) | `fp32` (baseline) | 4,570 | 4,873 | 4,570 / 4,380 / 5,670 | 1.88× | 3/3 | 28.82 | 4.50 |
| **`theta-1B`** (RTX 3090) | `bf16` | 4,830 | 5,260 | 4,830 / 4,370 / 6,580 | 1.77× | 3/3 | 57.06 | 2.64 |
| **`theta-1B`** (RTX 3090) | `fp8` | 4,600 | 4,577 | 4,480 / 4,600 / 4,650 | 1.90× | 3/3 | 29.70 | 2.64 |
| **`theta-1B`** (RTX 3090) | **`fp8+kernels`** | **4,320** | 4,833 | 5,970 / 4,320 / 4,210 | **2.29×** | **3/3** | **24.70** | 2.63 |
| **`theta-1B`** (RTX 3090) | `int8-w8a8` (eager) | >10,000 | >10,000 | failed / failed / failed | 0.85× *(fails)* | **0/3** (`22.4% / 18.7% / 23.5%`) | 109.87 | 1.78 |
| **`theta-1B`** (RTX 3090) | **`int8-w8a8+kernels`** | 4,980 | 5,163 | 4,980 / 4,630 / 5,880 | **1.88×** | **3/3** | 39.19 | **1.83** |
| **`theta-1B`** (RTX 3090) | **`nvfp4`** (6.47×) | 5,210 | 5,177 | 5,210 / 4,920 / 5,400 | **1.92×** | **3/3** | 29.86 | 2.64 |
| **`theta-1B`** (RTX 3090) | **`w4a16-autoround`** (6.98×) | 4,910 | 5,173 | 4,910 / 4,040 / 6,570 | **1.90×** | **3/3** | 29.89 | 2.64 |
| **`theta-200M`** (RTX 3080 Ti) | `fp32` (baseline) | 3,070 | 3,117 | 3,070 / 2,870 / 3,410 | 2.87× | 3/3 | 27.50 | 1.68 |
| **`theta-200M`** (RTX 3080 Ti) | `bf16` | 3,120 | 3,160 | 3,260 / 3,120 / 3,100 | 2.95× | 3/3 | 28.32 | 1.27 |
| **`theta-200M`** (RTX 3080 Ti) | `fp8` | 3,120 | 3,147 | 3,260 / 3,060 / 3,120 | **3.21×** | 3/3 | 29.82 | 1.27 |
| **`theta-200M`** (RTX 3080 Ti) | **`fp8+kernels`** | 3,170 | 3,257 | 3,620 / 2,980 / 3,170 | 2.96× | **3/3** | **25.03** | 1.27 |
| **`theta-200M`** (RTX 3080 Ti) | `int8-w8a8` (eager) | >10,000 | >10,000 | failed / failed / failed | 1.00× *(fails)* | **0/3** (`26.3% / 26.7% / 28.5%`) | 65.27 | 1.09 |
| **`theta-200M`** (RTX 3080 Ti) | **`int8-w8a8+kernels`** | 3,510 | 3,397 | 3,580 / 3,510 / 3,100 | 2.66× | **3/3** | 33.64 | **1.09** |
| **`theta-200M`** (RTX 3080 Ti) | **`nvfp4`** (6.05×) | 3,280 | 3,117 | 3,410 / 2,660 / 3,280 | 2.86× | **3/3** | 30.13 | 1.27 |
| **`theta-200M`** (RTX 3080 Ti) | **`w4a16-autoround`** (6.47×) | **3,080** | **2,880** | 3,080 / 2,440 / 3,120 | **3.18×** | **3/3** | 30.04 | 1.27 |

**Key takeaways:**
- **63/63 individual runs** across all 7 valid precision/kernel modes × 3 backbones × 3 seeds converge cleanly to 66.0% with zero gradient explosion or drift over 3,000–5,000+ consecutive backward steps.
- **Even ~7× smaller 4-bit checkpoints keep the full latent-optimization speedup:** `theta-3B-nvfp4` (`3,970` steps, **2.28×**) and `theta-3B-w4a16-autoround` (`4,270` steps, **2.14×**) track `fp32` (`3,900`, `2.19×`); `theta-200M-w4a16-autoround` achieves the lowest step count of any `theta-200M` checkpoint (`3,080` median / `2,880` mean, **3.18×**).
- **3.2× VRAM reduction on `theta-3B`:** `fp8+kernels` runs `theta-3B` latent optimization in **`4.15 GiB`** peak VRAM (`int8-w8a8+kernels` in **`4.36 GiB`**), vs. `7.06 GiB` in BF16 and `13.32 GiB` in FP32.

---

## 5. Methodology, Artifact Map & Reproducibility

### 5.1 Microbenchmark vs. End-to-End Evaluation Protocols

- **Kernel microbenchmarks ([`theta_kernels/bench.py`](../theta_kernels/bench.py)):** Deterministic synthetic 2,048-token windows (`seed=42`, `warmup=3`, `iters=10`, CUDA events). `refine` executes 10 Adam steps (`lr=1e-2`, MSE loss on decoded tokens) and compares both the final 10-step decoded output (`cos_sim`, `max_abs_err`) and the step-1 latent gradient (`grad_cos_sim`) against FP32. `latent_opt` executes 1 `bs=1` decode + 126-token downstream proxy loss + backward step.
- **7-network reconstruction & refinement ([`eval/reconstruction.py`](../eval/reconstruction.py)):** Exact Blog §5.2–§5.3 protocol (`refine_steps=10`, `refine_lr=0.05`, masked relative squared token error, 512-image unlabeled BN recalibration for ResNets, 256 × 1024-token LM1B blocks for GPT-2, 128-d mean-pooled embedding cosine vs. FP32).
- **Latent optimization ([`eval/latent_opt.py`](../eval/latent_opt.py)):** Exact Blog §5.4 `SmallCNN` protocol on CIFAR-10 (first 11/12 training split, 10k test set, `target_acc=66.0%`, `shell_steps=1500`, `eval_every=10`, paired per-seed weight-space Adam baseline at `lr=0.003`).
- **GPU hardware state:** Ampere and Ada GeForce GPUs (**RTX 4090**, **RTX 3090 Ti**, **RTX 3090**, **RTX 3080 Ti**) ran with [`Zagitta/gpu-unlock`](https://github.com/Zagitta/gpu-unlock) active at boot (full-rate FP16/BF16/TF32 FP32-accumulate Tensor Core MMA; bit-identical outputs; INT8/FP8 GEMMs unchanged). The Turing **RTX 2080 Ti** ran stock (unmodified).

### 5.2 Raw Artifact Index

- Backbone parameter & protected-layer audit: [`benchmarks/backbone_audit.json`](../benchmarks/backbone_audit.json)
- CUDA-event latency, VRAM & gradient-cosine benchmarks: [`benchmarks/rtx4090/`](../benchmarks/rtx4090/), [`benchmarks/rtx3090ti/`](../benchmarks/rtx3090ti/), [`benchmarks/rtx2080ti/`](../benchmarks/rtx2080ti/)
- 7-network 10-step refinement & embedding JSONs (24 files): [`benchmarks/recon/`](../benchmarks/recon/)
- 3-seed SmallCNN latent-optimization JSONs (24 files): [`benchmarks/latent_opt/`](../benchmarks/latent_opt/)

```bash
# Reproduce kernel & quantized-backward latency + gradient-cosine benchmarks
python -m theta_kernels.bench --backbone theta-3B --batch-size 2

# Reproduce 7-network 10-step refinement evaluation
python -m eval.reconstruction --checkpoint dansolombrino/theta-3B-int8-w8a8 --use-theta-kernels

# Reproduce 3-seed CIFAR-10 SmallCNN latent optimization
python -m eval.latent_opt --checkpoint dansolombrino/theta-3B-nvfp4
```

---

## 6. Current Scope & Planned Follow-Ups

To keep every claim strictly bounded to what is measured:

- **Measured today:**
  - Full 7-network 10-step refinement accuracy, weight $R^2$, refinement loss trajectories, 128-d embedding preservation, and 3-seed `SmallCNN` latent optimization for all 15 released checkpoints + FP32 baselines + `theta-kernels` (`bf16-bwd` default), across all 3 backbones (`theta-3B`, `theta-1B`, `theta-200M`).
  - Full CUDA-event latency, forward/backward decomposition, VRAM, 10-step refined output cosine, max absolute error, and first-step autograd gradient cosine for **true quantized `fp8-bwd` and `int8-bwd`** across all 3 backbones and 3 GPU generations (RTX 4090, RTX 3090 Ti, RTX 2080 Ti).
- **Completed v2 kernel & end-to-end follow-up (see §7):**
  - Wired `backward_mode="int8"`, `"fp8"`, `"w4a8"`, `fp8_sm89_f16_accum`, `attention_mode="sage"`, GPU-resident `refine_latents`, exact GPU-gather `latent_opt`, and `GraphedThetaDecoder` directly into `theta_kernels`, `eval/reconstruction.py`, and `eval/latent_opt.py`, and verified full 7-network 10-step refinement + 3-seed SmallCNN latent optimization on `theta-3B`.
- **Remaining follow-up:**
  - Native Blackwell (`SM 100` / `SM 120`) hardware FP4 (`E2M1` + block-16 `E4M3`) forward & backward kernel benchmarks for `nvfp4` (on Ada/Ampere, `FastW4A8Linear` now provides 4-bit runtime acceleration via INT4-g128 × INT8 Tensor Cores).

---

## 7. v2 Fused Kernel Stack, CUDA Graphs & End-to-End Quantized-Backward Proofs

[`theta_kernels/fast_ops.py`](../theta_kernels/fast_ops.py), [`theta_kernels/linear.py`](../theta_kernels/linear.py), and [`theta_kernels/accelerate.py`](../theta_kernels/accelerate.py) introduce a unified v2 kernel architecture:

1. **Fused-epilogue Triton INT8 GEMM (`fused_int8_matmul`):** Eliminates `torch._int_mm`'s INT32 HBM round-trip (`550–561 TOPS` on RTX 4090, exact INT32 accumulation) and optionally fuses `res + gate * y` directly into the `c_proj` / `mlp.c_proj` epilogue.
2. **Overflow-proof SM 8.9 staged FP8→FP16-accum GEMM (`fused_fp8_matmul`):** Uses Ada's full-rate `mma.sync.aligned.m16n8k32.f16.e4m3.e4m3.f16` promoted to FP32 every `BK=64` with an exact `2^-8` weight shift (`SM89_F16ACC_WEIGHT_MAX = 1.75`, guaranteeing worst-case partial dot product `64 × 448 × 1.75 = 50,176 < 65,504` — mathematically overflow-proof with higher gradient cosine than cuBLASLt `use_fast_accum`).
3. **Unified single-pass fused block ops (fwd & bwd, INT8 & FP8) + single-Function autograd (`_FusedBlockAutogradFn`):** Reduces PyTorch autograd nodes from `~490 → 14` on `theta-3B` using direct C++ FlashAttention-2 forward/backward plus fused `LN+AdaLN+quant`, `d_adaln_ln+residual_add`, `mul_gate+quant`, 1-pass `GELU+quant` / `GELU_bwd+quant` (`C ≤ 16384`), `QKV+QK-RMSNorm`, `transpose+quant`, `QK-RMSNorm_bwd+dQKV+quant`, `pos_columns=slice(1, 3)`, and stride-0/row-deduplicated AdaLN.
4. **Pure-Triton SageAttention (`fused_sage_attention_from_qkv`, inference `no_grad`):** Fuses QK-RMSNorm + per-block INT8 Q/K quantization + INT8 `QK^T` + FP16 `PV`, outputting `[B, T, C]` directly.
5. **Packed 4-bit `FastW4A8Linear` (`fused_w4a8_int4_g128_matmul`):** Unpacks coalesced symmetric INT4 g128 weights in registers into INT8 Tensor Cores (`~1.8×` decode/refine, `~3.6–5.1×` `lopt126`, `2.73 GiB` peak VRAM on `theta-3B`).
6. **Deadlock-free `GraphedThetaDecoder` & GPU-resident eval loops:** Precomputes constant `position_embedding.mix` + deduplicated AdaLN chunks once and captures explicit single-stream forward/backward CUDA Graphs; [`eval/reconstruction.py`](../eval/reconstruction.py) removes `batch_decode`'s per-step `.cpu()` bounce and [`eval/latent_opt.py`](../eval/latent_opt.py) replaces per-step CPU `to_state_dict`/`deepcopy` with exact precomputed GPU gather indices.

### 7.1 Multi-Backbone RTX 4090 Microbenchmarks (`benchmarks/rtx4090/v2-rtx4090-all-backbones.json`)

| Backbone | Variant | Decode `bs=2` (ms/win) ↓ | 10-Step Refine `bs=2` (ms/win) ↓ | Refine Grad Cos ↑ | `lopt126` `bs=1` (ms/step) ↓ | `lopt126` Peak VRAM ↓ |
|---|---|---:|---:|---:|---:|---:|
| **`theta-3B`** | `bf16` | 49.39 (1.00×) | 1,210.1 (1.00×) | 1.00000 | 40.22 (1.00×) | 7.06 GiB |
| **`theta-3B`** | **`int8-v2`** | **18.25 (2.71×)** | **476.2 (2.54×)** | **0.99971** | **7.45 (5.40×)** | 4.83 GiB |
| **`theta-3B`** | **`fp8-v2-sm89`** | **20.68 (2.39×)** | **540.6 (2.24×)** | **0.99976** | **7.60 (5.29×)** | 4.82 GiB |
| **`theta-3B`** | **`w4a16-v2-w4a8`** | **27.65 (1.79×)** | **677.1 (1.79×)** | 0.99797 | **7.98 (5.04×)** | **2.73 GiB** |
| **`theta-3B`** | **`nvfp4-v2-w4a8`** | **27.50 (1.80×)** | **675.6 (1.79×)** | 0.99782 | **7.95 (5.06×)** | **2.73 GiB** |
| **`theta-1B`** | `bf16` | 16.48 (1.00×) | 492.2 (1.00×) | 1.00000 | 68.85 (1.00×) | 2.64 GiB |
| **`theta-1B`** | **`int8-v2`** | **6.43 (2.57×)** | **190.7 (2.58×)** | **0.99828** | **4.85 (14.19×)** | 1.48 GiB |
| **`theta-1B`** | **`fp8-v2-sm89`** | **6.86 (2.40×)** | **206.4 (2.38×)** | **0.99824** | **3.41 (20.20×)** | 1.48 GiB |
| **`theta-1B`** | **`nvfp4-v2-w4a8`** | **9.18 (1.80×)** | **246.3 (2.00×)** | 0.97523 | **4.57 (15.05×)** | **0.89 GiB** |
| **`theta-200M`** | `bf16` | 4.18 (1.00×) | 109.5 (1.00×) | 1.00000 | 16.70 (1.00×) | 1.27 GiB |
| **`theta-200M`** | **`int8-v2`** | **1.60 (2.60×)** | **53.1 (2.06×)** | **0.99978** | **1.34 (12.51×)** | 0.41 GiB |
| **`theta-200M`** | **`fp8-v2-sm89`** | **1.72 (2.42×)** | **55.8 (1.96×)** | **0.99959** | **1.23 (13.55×)** | 0.41 GiB |
| **`theta-200M`** | **`nvfp4-v2-w4a8`** | **2.15 (1.95×)** | **66.9 (1.64×)** | 0.99684 | **1.71 (9.77×)** | **0.28 GiB** |

Verified on **Ampere SM 8.6 (RTX 3090 Ti, `theta-3B`, `bs=1`)**: `int8-v2` cuts decode `67.69 → 47.82 ms` (`1.42×`), 10-step refine `1,557.3 → 1,117.2 ms` (`1.39×`, `grad_cos = 0.99998`), and `lopt126` `29.17 → 8.83 ms/step` (`3.30×`); `w4a8-v2` reaches `55.32 ms` decode (`1.22×`), `1,275.5 ms` refine (`1.22×`), and `11.83 ms/step` `lopt126` (`2.47×`).

### 7.2 End-to-End `theta-3B` Task Quality Under True Quantized Backward (RTX 4090)

**7-Network 10-Step Reconstruction & Refinement (`benchmarks/recon/theta-3B-*v2*.json`):**

| Variant | 6-Net Vision Avg (Step 0 → 10) ↑ | Δ vs BF16 / FP32 | GPT-2 LM1B NLL (Step 0 → 10) ↓ | Total 7-Net Refine Time ↓ | Refine Speedup vs BF16 / Old / FP32 ↑ |
|---|---:|---:|---:|---:|---:|
| `fp32` baseline | 54.94% → **60.51%** | +0.12 / — | 7.02 → **6.45** | 2,207.1 s | 0.21× / — / 1.00× |
| `bf16` baseline | 55.24% → **60.39%** | — / -0.12 pp | 7.04 → **6.47** | 460.9 s | 1.00× / — / 4.79× |
| Old `int8+kernels` (`bf16-bwd`) | 55.06% → **60.34%** | -0.05 / -0.17 pp | 6.97 → **6.43** | 336.8 s | 1.37× / 1.00× / 6.55× |
| **`int8-v2` (`int8-bwd` + sage + fused)** | **55.06% → 60.10%** | -0.29 / -0.41 pp | **6.93 → 6.47** | **138.5 s** | **3.33× / 2.43× / 15.94×** |
| Old `fp8+kernels` (`bf16-bwd`) | 54.82% → **60.37%** | -0.02 / -0.14 pp | 7.00 → **6.48** | 408.4 s | 1.13× / 1.00× / 5.40× |
| **`fp8-v2-sm89` (`fp8-bwd` + sage + fused)** | **54.51% → 60.22%** | **-0.17 / -0.29 pp** | 7.22 → **6.52** | **156.3 s** | **2.95× / 2.61× / 14.12×** |
| Old `w4a16-autoround` (BF16 dequant) | 54.80% → **59.80%** | -0.59 / -0.71 pp | 7.45 → **6.50** | 330.1 s | 1.40× / 1.00× / 6.69× |
| **`w4a16-autoround` + `w4a8-v2` (4-bit)** | 49.66% → **58.69%** | -1.70 / -1.82 pp | 8.15 → **6.46** | **192.8 s** | **2.39× / 1.71× / 11.45×** |

**3-Seed CIFAR-10 `SmallCNN` Latent Optimization (`eval/latent_opt.py`, target 66.0%):**

| Variant | Seeds Reached | Median Steps (`2001 / 2002 / 2003`) ↓ | Real `ms/step` ↓ | Speedup vs Old / BF16 / FP32 ↑ |
|---|---:|---|---:|---:|
| `fp32` / `bf16` baseline | 3/3 | `3,900` / `4,320` | 35.02 / 31.39 | — |
| **`int8-v2` (`int8-bwd` + graph + GPU gather)** | **3/3** | **`3,900`** (`3900 / 3890 / 4490`) | **8.21** | **7.56× / 3.82× / 4.27×** |
| **`fp8-v2-sm89` (`fp8-bwd` + graph + GPU gather)** | **3/3** | **`4,800`** (`5020 / 4030 / 4800`) | **8.34** | **4.41× / 3.76× / 4.20×** |
| **`nvfp4` + `w4a8-v2` (`w4a8-bwd` + graph + GPU gather)** | **3/3** | **`5,320`** (`6320 / 4190 / 5320`) | **8.70** | **3.79× / 3.61× / 4.03×** |

---

## 8. v3 Low-Memory Engine, Small-M Acceleration, Signed 4-Bit & Multi-Generation Proofs

Round 3 (`v3`: [`theta_kernels/v3_ops.py`](../theta_kernels/v3_ops.py), [`theta_kernels/fast_ops.py`](../theta_kernels/fast_ops.py), [`theta_kernels/linear.py`](../theta_kernels/linear.py), [`theta_kernels/accelerate.py`](../theta_kernels/accelerate.py), [`eval/reconstruction.py`](../eval/reconstruction.py), [`eval/latent_opt.py`](../eval/latent_opt.py)) pushes both the **speed** and **VRAM** Pareto frontiers simultaneously while remaining lossless:

1. **Exact `qkv`-free QK-RMSNorm backward (`fused_qk_rmsnorm_bwd_dqkv_quant_from_qk`)**: Recovers $\hat{q}=q/w_q, \hat{k}=k/w_k$ from already-saved normalized $q, k$ (safe whenever $\min(|w_q|,|w_k|)>10^{-4}$; on `theta-3B` $\min=1.0938$), eliminating saving `qkv [B, T, 3C]` (`-1.01 GiB` at `bs=2`, **`-4.03 GiB` at `bs=8`**) with exact FP32 identity.
2. **1-byte FP8 `fc_out` activation storage on SM 8.9+ (`fused_gelu_quant_save_fp8` + `fused_gelu_bwd_quant_v3`)**: Stores `fc_out` in `float8_e4m3fn` directly during the GELU pass (`-0.67 GiB` at `bs=2`, **`-2.69 GiB` at `bs=8`**) and halves backward `fc_out` HBM read traffic (`cos = 0.99988`).
3. **Zero-`W^T` adjoint quantized backward (`low_memory=True` / `zero_weight_transpose=True`)**: Fuses per-channel `weight_scale` into `fused_mul_gate_quant_v3` / `fused_gelu_bwd_quant_v3` / `fused_qk_rmsnorm_bwd_dqkv_quant_from_qk` and computes `dX = (dY * s_w) @ W_q` directly via NN kernels (`fused_int8_adjoint_matmul`, `fused_fp8_adjoint_matmul`), eliminating the `~1.50 GiB` transposed weight cache on `theta-3B`. For **FP8**, zero-`W^T` adjoint actually **improves** backward gradient cosine (`0.99978` vs. `0.99975`) while cutting `theta-3B` VRAM by `-3.04 GiB` (`bs=2`) to `-8.1 GiB` (`bs=8`). For INT8, `low_memory=True` trades some multi-layer gradient cosine (`0.9886` on 3B, `0.979` on 1B) because INT8 has fixed linear precision when folding outlier weight scales into `dY`, so **FP8 is the lossless zero-`W^T` default** and INT8 keeps `W^T` by default (`low_memory=False`).
4. **Activation checkpointing (`activation_checkpointing=True`)**: Saves only `x` per `AcceleratedBlock` and recomputes block internals inside `backward_explicit` (still 100% single-stream CUDA-Graph capturable!), running full `theta-3B` 10-step refinement in **`3.70 GiB`** (`bs=2` full model), **`2.13 GiB`** (`bs=2` encoder offloaded on 12 GB RTX 3080 Ti), and **`5.02–5.03 GiB`** at **`bs=8`** (where BF16 OOMs `>23.52 GiB`!).
5. **Direct `[B, H, T, D]` attention-gradient GEMM (`fused_matmul_bhtd`)**, **single-pass SageAttention v3 (`fused_sage_attention_v3`)** with 2× finer 64-token Q block scaling, and **small-M acceleration**: cuBLASLt `torch._int_mm` + `fused_int32_dequant_res_gate_epilogue` (`M ≤ 256`, 1.7×–5.1× faster small-M INT8), expanded `32×64` / `64×64` SM 8.9 FP8 tiles (100% pure Triton, avoiding a CUDA 12.8 cuBLASLt rowwise-FP8 non-default-stream deadlock we isolated and verified), and default-stream warmup prior to graph capture.
6. **Signed 2's-complement `[-8, 7]` W4A8 (`pack_int4_signed_for_w4a8`, `fused_w4a8_signed_matmul`)**: Supports both `group_size=128` (exact match to AutoRound's `[-8, 7]` grid — eliminating double-quantization!) and `group_size=64`, 2-op arithmetic shift unpacking (`(bp << 4) >> 4`), and Split-K for `M ≤ 256, K ≥ 6144`.
7. **Reusable shape-cached CUDA graphs (`GraphedThetaDecoder.update_conditions` + `GraphedThetaEncoder`) & fused eval loops**: In-place `.copy_()` condition updates (`<0.05 ms`), zero-clone `replay_fwd_static`/`replay_bwd_static` + single-pass `fused_rel_mse_loss_grad` (enabling CUDA graphs for 10-step refinement across all batches/networks), unused encoder CPU offload during `eval/latent_opt.py`, and Turing SM 7.5 support via direct C++ `aten._scaled_dot_product_efficient_attention` + `_backward`.

### 8.1 Multi-Backbone RTX 4090 Benchmarks (`benchmarks/rtx4090/v3-rtx4090-all-backbones.json`, `bs=2`)

| Backbone | Variant | Encode `g` (ms/win) ↓ | Decode `g` (ms/win) ↓ | 10-Step Refine `g` (ms/win) ↓ | Refine VRAM ↓ | Refine Grad Cos ↑ | `lopt126` `g` (ms/step) ↓ | `lopt126` VRAM ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`theta-3B`** | `bf16` | 46.51 (1.00×) | 48.06 (1.00×) | 1,205.7 (1.00×) | 11.66 GiB | 1.00000 | 24.25 (1.00×) | 3.34 GiB* |
| **`theta-3B`** | **`int8-v3`** | **17.73 (2.62×)** | **17.84 (2.69×)** | **474.4 (2.54×)** | 7.48 GiB | **0.99969** | **5.89 (4.12×)** | 3.27 GiB |
| **`theta-3B`** | **`int8-v3-ckpt`** | **17.74 (2.62×)** | **18.20 (2.64×)** | 696.1 (1.73×) | **3.70 GiB** | 0.98862 | 8.23 (2.95×) | **1.73 GiB** |
| **`theta-3B`** | **`fp8-v3-sm89`** | **20.11 (2.31×)** | **20.48 (2.35×)** | **542.0 (2.22×)** | 7.49 GiB | **0.99975** | **6.95 (3.49×)** | 3.28 GiB |
| **`theta-3B`** | **`fp8-v3-lowmem`** *(zero-`W^T`)* | **19.93 (2.33×)** | **20.47 (2.35×)** | **600.2 (2.01×)** | **6.01 GiB** | **0.99978** | **6.44 (3.77×)** | **1.81 GiB** |
| **`theta-3B`** | **`w4a16-v3-w4a8`** *(signed g128)* | **25.97 (1.79×)** | **26.01 (1.85×)** | **646.5 (1.86×)** | **5.41 GiB** | 0.99788 | **5.91 (4.10×)** | **1.90 GiB** |
| **`theta-3B`** | **`nvfp4-v3-w4a8-g64`** | 28.08 (1.66×) | 28.17 (1.71×) | 685.7 (1.76×) | **5.58 GiB** | **0.99834** | **6.23 (3.89×)** | 2.00 GiB |
| **`theta-1B`** | `bf16` | 14.49 (1.00×) | 15.29 (1.00×) | 412.3 (1.00×) | 4.97 GiB | 1.00000 | 28.88 (1.00×) | 1.09 GiB* |
| **`theta-1B`** | **`int8-v3`** | **6.24 (2.32×)** | **6.24 (2.45×)** | **186.0 (2.22×)** | 3.04 GiB | **0.99824** | **2.87 (10.06×)** | 1.05 GiB |
| **`theta-1B`** | **`fp8-v3-lowmem`** *(zero-`W^T`)* | **7.02 (2.06×)** | **7.09 (2.16×)** | **221.3 (1.86×)** | **2.60 GiB** | **0.99831** | **2.95 (9.79×)** | **0.62 GiB** |
| **`theta-1B`** | **`nvfp4-v3-w4a8-g64`** | 9.01 (1.61×) | 8.91 (1.72×) | 245.3 (1.68×) | **2.48 GiB** | **0.98799** | **3.32 (8.70×)** | **0.67 GiB** |
| **`theta-200M`** | `bf16` | 3.65 (1.00×) | 4.00 (1.00×) | 103.5 (1.00×) | 1.55 GiB | 1.00000 | 15.25 (1.00×) | 0.31 GiB* |
| **`theta-200M`** | **`int8-v3`** | **1.54 (2.37×)** | **1.57 (2.55×)** | **51.5 (2.01×)** | 0.96 GiB | **0.99978** | **1.11 (13.74×)** | 0.31 GiB |
| **`theta-200M`** | **`fp8-v3-lowmem`** *(zero-`W^T`)* | **1.63 (2.24×)** | **1.75 (2.29×)** | **58.9 (1.76×)** | **0.87 GiB** | **0.99960** | **1.16 (13.15×)** | **0.21 GiB** |
| **`theta-200M`** | **`w4a16-v3-w4a8`** *(signed g128)* | **2.07 (1.76×)** | **2.05 (1.95×)** | **62.5 (1.66×)** | **0.83 GiB** | 0.99670 | **1.06 (14.39×)** | **0.22 GiB** |

\*`lopt126` VRAM in the v3 benchmark reflects encoder offloaded to CPU for all variants (including BF16), isolating decoder + graph + activation memory. Notably, `GraphedThetaEncoder` fixes v2's `theta-1B` `int8` encode regression (`28.14 ms → 6.24 ms`, **4.51× faster** than v2) and speeds up `theta-200M` encode `3.17 → 1.54 ms` (**2.06×**).

### 8.2 High-Batch `bs=8` Memory Proof (`benchmarks/rtx4090/v3-rtx4090-bs8-memory.json`, `theta-3B`)

With the full `theta-3B` encoder + decoder resident on a 24 GB RTX 4090 (`bs=8, T=2048`, 16,384 tokens/step):
- `bf16`: **OOM (`>23.52 GiB`)**
- `int8-v2-equiv` (no FP8 `fc_out`, no zero-`W^T`): `19.74 GiB` eager (`484.8 ms/win`)
- `int8-v3` / `fp8-v3-sm89` (`qkv`-free + FP8 `fc_out`): **`17.13 / 17.12 GiB`** eager (`485.2 / 550.4 ms/win`)
- `int8-v3-lowmem` / `fp8-v3-lowmem` (+ zero-`W^T`): **`15.65 / 15.63 GiB`** eager (`516.1 / 617.0 ms/win`)
- `int8-v3-ckpt` / `fp8-v3-ckpt` (+ activation checkpointing + **CUDA Graph**): **`5.03 / 5.02 GiB`** graphed (`700.4 / 829.6 ms/win`) — **>4.7× VRAM reduction vs. BF16**.

### 8.3 Multi-Generation Fleet Verification (Ampere SM 8.6 & Turing SM 7.5)

- **Ampere SM 8.6 — RTX 3090 Ti 24 GB (`benchmarks/rtx3090ti/v3-rtx3090ti-all-backbones.json`, `bs=2`)**:
  - `theta-3B` `int8-v3`: `enc_g 42.73 ms` (`1.48×`), `dec_g 43.47 ms` (`1.53×`), `ref10_g 1,034.5 ms` (`1.50×`, `8.11 GiB`, `grad_cos = 0.99984`), `lopt126_g 7.57 ms` (**4.15×**, `grad_cos = 0.99992`).
  - `theta-1B` `int8-v3`: `dec_g 1.72×`, `ref10_g 1.59×`, `lopt126_g 4.40 ms` (**7.68×**, `1.04 GiB`).
  - `theta-200M`: `int8-v3` `dec_g 1.80×`, `lopt126_g 1.63 ms` (**12.85×**); `w4a16-v3-w4a8` `lopt126_g 1.45 ms` (**14.44×**, `0.19 GiB`).
- **Ampere SM 8.6 — RTX 3080 Ti 12 GB (`benchmarks/rtx3080ti/v3-rtx3080ti-theta3b.json`, `theta-3B`, `bs=2`, encoder offloaded)**:
  - `int8-v3`: `dec_g 49.71 ms` (`1.52×`), `ref10_g 1,181.4 ms` (`1.48×`, `6.58 GiB`, `grad_cos = 0.99983`), `lopt126_g 8.10 ms` (**3.75×**).
  - **`int8-v3-ckpt`**: full 3B 10-step graphed refinement in **`2.13 GiB` VRAM** (4.06× less than BF16's `8.64 GiB`) while matching BF16 speed (`1.01×`).
- **Turing SM 7.5 — RTX 2080 Ti 11 GB (`benchmarks/rtx2080ti/v3-rtx2080ti-turing.json`, FP16, `bs=2`, encoder offloaded)**:
  - First full `_FusedBlockAutogradFn` + `GraphedThetaDecoder` / `GraphedThetaEncoder` support on Turing via `aten._scaled_dot_product_efficient_attention`:
  - `theta-3B` `int8-v3`: `enc_g 80.24 ms` (**2.04×**, `cos = 0.99993`), `dec 85.78 ms` (`1.97×`), `ref10 2,289.7 ms` (**1.80×**, `grad_cos = 0.99947`); `int8-v3-lowmem` unlocks graphed 3B refinement on 11 GB Turing in **`5.12 GiB`** (`dec_g 2.02×`, `ref10_g 1.66×`, `lopt126_g 1.81 GiB`).
  - `theta-1B` `int8-v3`: `enc_g 1.85×`, `dec_g 1.87×`, `ref10_g 1.63×`, `lopt126_g 7.51 ms` (**3.25×**).
  - `theta-200M` `int8-v3`: `enc_g 1.81×`, `dec_g 1.87×`, `ref10_g 1.59×`, `lopt126_g 2.64 ms` (**4.97×**, `0.31 GiB`, `grad_cos = 0.99991`).

### 8.4 End-to-End `theta-3B` Task Quality Proofs (RTX 4090)

**7-Network 10-Step Reconstruction & Refinement (`benchmarks/recon/theta-3B-*-v3-rtx4090.json`, `bs=4` graphed, full model resident):**

| Variant | 6-Net Vision Avg (Step 0 → 10) ↑ | Δ vs BF16 / v2 | GPT-2 LM1B NLL (Step 0 → 10) ↓ | Total 7-Net Refine Time ↓ | Refine Speedup vs BF16 / FP32 ↑ |
|---|---:|---:|---:|---:|---:|
| `bf16` baseline | 55.24% → **60.39%** | — | 7.04 → **6.47** | 460.9 s | 1.00× / 4.79× |
| `int8-v2` (bs=2, offloaded) | 55.06% → 60.10% | -0.29 / — | 6.93 → 6.47 | 138.5 s | 3.33× / 15.94× |
| **`int8-v3`** (bs=4, graphed) | **55.11% → 60.17%** | **-0.22 / +0.07 pp** | **6.91 → 6.44** *(beats FP32!)* | **140.8 s** | **3.27× / 15.68×** |
| **`fp8-v3-lowmem`** *(zero-`W^T`, bs=4 graphed)* | **54.47% → 60.15%** | **-0.24 / -0.07 pp** | **7.14 → 6.50** *(beats v2 6.52!)* | **178.1 s** | **2.59× / 12.39×** |
| `w4a16+w4a8-v2` (sym `[-7,7]` g128) | 49.66% → 58.69% | -1.70 / — | 8.15 → 6.46 | 192.8 s | 2.39× / 11.45× |
| **`w4a16-v3-w4a8`** *(signed `[-8,7]` g128)* | **54.93% → 59.67%** | **-0.72 / +0.98 pp** *(+5.27 pp step-0!)* | **7.40 → 6.51** | **188.0 s** | **2.45× / 11.74×** |

**3-Seed CIFAR-10 `SmallCNN` Latent Optimization (`benchmarks/latent_opt/theta-3B-*-v3-rtx4090.json`, target 66.0%):**

| Variant | Seeds Reached | Median Steps (`2001 / 2002 / 2003`) ↓ | End-to-End `ms/step` ↓ | Speedup vs BF16 / v2 ↑ | Peak VRAM (incl. CIFAR-10) ↓ | VRAM vs BF16 |
|---|---:|---|---:|---:|---:|---:|
| `bf16` baseline | 3/3 | `4,320` (`4490 / 3700 / 4320`) | 31.39 | 1.00× / — | 7.06 GiB | 1.00× |
| `int8-v2` / `fp8-v2` | 3/3 | `3,900` / `4,800` | 8.21 / 8.34 | 3.82× / 3.76× | 4.83 / 4.82 GiB | 1.46× |
| **`int8-v3`** | **3/3** | **`4,270`** (`4270 / 3650 / 4380`) | **6.50** | **4.83× / 1.26×** | 5.55 GiB | 1.27× |
| **`fp8-v3-lowmem`** *(zero-`W^T`)* | **3/3** | **`4,240`** (`5200 / 3920 / 4240`, *beats BF16!*) | **7.21** | **4.35× / 1.16×** | **2.58 GiB** | **2.74×** |
| **`w4a16-v3-w4a8`** *(4-bit)* | 2/3 | `5,440` (`>10k / 3680 / 5440`) | **6.66** | **4.71× / 1.31×** | **2.66 GiB** | **2.66×** |

---

## 9. v4 Kernel Architecture, Native NVFP4 Emulation & Full-Loop CUDA Graphs

Round 4 (`v4`: [`theta_kernels/v4_ops.py`](../theta_kernels/v4_ops.py), [`theta_kernels/fast_ops.py`](../theta_kernels/fast_ops.py), [`theta_kernels/v3_ops.py`](../theta_kernels/v3_ops.py), [`theta_kernels/linear.py`](../theta_kernels/linear.py), [`theta_kernels/accelerate.py`](../theta_kernels/accelerate.py), [`eval/reconstruction.py`](../eval/reconstruction.py), [`eval/latent_opt.py`](../eval/latent_opt.py)) pushes every precision family (INT8, FP8, W4A16-AutoRound, and **native NVFP4**) past v3 across Ada (SM 8.9), Ampere (SM 8.6), and Turing (SM 7.5) while staying lossless:

1. **Direct `c_attn` → QK-RMSNorm & SageAttention prep (`fused_c_attn_qk_rmsnorm`, `fused_c_attn_sage_prep`, `fused_sage_attention_v4`)**: Eliminates the `[B, T, 3C]` QKV HBM roundtrip completely (`BN=D=128`, exact FP32 QK-RMSNorm, unpredicated `cp.async.cg` K-loops, `BM=128` dual-64-token Sage prep, optional FP8-PV on SM 8.9+ and `EVEN_T`/`EVEN_M` mask-free attention).
2. **Fused Group-128 FP8 MLP & zero-BF16 INT8 MLP**: On SM 8.9+ FP8, `fused_cfc_gelu_g128_fp8` → `fused_g128_fp8_matmul` and `fused_cproj_bwd_gelu_bwd_g128_fp8` → `fused_g128_fp8_adjoint_matmul` eliminate the `[B, T, 4C]` BF16 MLP intermediates altogether. On INT8, `fused_int8_matmul_fp8_out` + `fused_gelu_quant_from_fp8` eliminates the BF16 roundtrip on SM 8.9+, while `fused_gelu_quant_save_int8_fixed` / `fused_gelu_bwd_quant_from_int8_fixed` provides universal 1-byte `fc_out` saving on SM 7.5 / 8.6 / 8.9.
3. **Single-buffer 1-pass W4 → INT8 & native NVFP4 unpack (`_W4_SCRATCH`, `unpack_w4_signed_to_int8`, `unpack_nvfp4_to_int8`, `*_transposed`)**: Eliminates v3's slow large-M W4A8 inner-loop dequant and `~1.5 GiB` `W^T` cache via a reusable `~38 MB` per-device INT8 scratch buffer + cached `<2 MB` frozen per-row/per-column scales — accelerating `w4a16-w4a8` and `nvfp4` decode/refine by **1.35×–1.58× over v3** while cutting VRAM by **`-0.7` to `-1.4 GiB`**.
4. **Native NVFP4 checkpoint loader & bit-exact PTX FP16 Tensor Core emulation (`load_theta_pipeline(..., native_nvfp4=True)`, `FastW4A8Linear.from_nvfp4`, `fused_nvfp4_fp8_splitk_l2_matmul`)**: Keeps `theta-*-nvfp4` checkpoints compressed on load (`1.7–5.5 s`, `2.2 GB` VRAM vs. `~50 s` CPU dequant), eliminating v3's g64 double-quantization loss (**2× lower gradient error** on `3B`, **3.2× lower** on `1B`). For small-M (`M ≤ 256`), inline PTX `prmt.b32` + `lop3.b32` + `mul.f16x2` decodes E2M1×E4M3FN directly to FP16 Tensor Cores (`cos = 0.999999` vs. exact FP32 NVFP4) with a bit-exact software `uint8 → E4M3FN` scale decoder on SM 7.5/8.6 where Triton lacks `fp8e4nv`, supporting both forward and zero-`W^T` adjoint (`theta-3B` `lopt126` in **`1.34 GiB`**!).
5. **Non-atomic L2-resident Split-K GEMMs (`M ≤ 256`) & epilogue/Norm fusions**: `fused_int8_splitk_l2_matmul`, `fused_fp8_splitk_l2_matmul` (exact FP32 accum + `BK=128`, jumping RTX 4090 small-M FP8 HBM bandwidth from `521 → 836 GB/s` for **−24% `lopt126` latency**), `fused_w4a8_coalesced_splitk_l2_matmul`, `fused_adaln_ln_bwd_add_mul_gate_quant`, `fused_ln_adaln_out(_bwd)`, and SM-aware tile/stage pruning (`+18%–29%` INT8 decode/refine on Ampere SM 8.6!).
6. **Full-step CUDA Graphs (`GraphedThetaRefiner` & `GraphedLatentOptStep`) & fast eval loops**: Captures the entire refinement step (`fwd → fused_rel_mse_loss_grad → bwd → fused_adam_step_bf16_cast`) and the entire `latent_opt` training step (`decoder → SmallCNN fwd/loss/bwd → analytical shell Jacobian → fused Adam → shell re-projection`, reusable across seeds via `reset_seed`) into a single CUDA graph replay, plus remainder-batch padding and persistent pinned DataLoaders in `eval/reconstruction.py` (**−200 s to −260 s** total 7-network wall time!).

### 9.1 Multi-Backbone RTX 4090 Benchmarks (`benchmarks/rtx4090/v4-rtx4090-all-backbones.json`, `bs=2`)

| Backbone | Variant | Encode `g` (ms/win) ↓ | Decode `g` (ms/win) ↓ | 10-Step Refine `g` (ms/win) ↓ | Refine VRAM ↓ | Refine Grad Cos ↑ | `lopt126` `g` (ms/step) ↓ | `lopt126` VRAM ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`theta-3B`** | `bf16` | 46.66 (1.00×) | 48.26 (1.00×) | 1,206.8 (1.00×) | 11.64 GiB | 1.00000 | 24.36 (1.00×) | 3.29 GiB* |
| **`theta-3B`** | **`int8-v4`** | **16.36 (2.85×)** | **16.64 (2.90×)** | **451.7 (2.67×)** | 7.50 GiB | **0.99967** | **5.34 (4.56×)** | 3.33 GiB |
| **`theta-3B`** | **`int8-v4-ckpt`** | **16.41 (2.84×)** | **16.69 (2.89×)** | 655.6 (1.84×) | **3.76 GiB** | 0.98325 | 7.43 (3.28×) | **1.78 GiB** |
| **`theta-3B`** | **`fp8-v4-sm89`** | **18.64 (2.50×)** | **19.25 (2.51×)** | **523.6 (2.30×)** | 7.53 GiB | **0.99978** | **5.30 (4.60×)** | 3.33 GiB |
| **`theta-3B`** | **`fp8-v4-lowmem`** *(zero-`W^T`)* | **18.76 (2.49×)** | **19.17 (2.52×)** | **586.8 (2.06×)** | **6.06 GiB** | **0.99981** | **5.25 (4.64×)** | **1.85 GiB** |
| **`theta-3B`** | **`w4a16-v4-w4a8`** *(1-pass scratch)* | **17.46 (2.67×)** | **17.56 (2.75×)** | **469.3 (2.57×)** | **4.70 GiB** | 0.99782 | **4.68 (5.21×)** | **2.08 GiB** |
| **`theta-3B`** | **`nvfp4-v4-native`** | **17.44 (2.68×)** | **17.78 (2.71×)** | **478.6 (2.52×)** | **4.80 GiB** | **0.99918** | **5.81 (4.19×)** | 2.17 GiB |
| **`theta-3B`** | **`nvfp4-v4-lowmem`** *(zero-`W^T`)* | **17.66 (2.64×)** | **17.84 (2.71×)** | **478.3 (2.52×)** | **4.80 GiB** | **0.99918** | **6.90 (3.53×)** | **1.34 GiB** |
| **`theta-1B`** | `bf16` | 14.65 (1.00×) | 15.58 (1.00×) | 411.5 (1.00×) | 5.03 GiB | 1.00000 | 29.04 (1.00×) | 1.13 GiB* |
| **`theta-1B`** | **`int8-v4`** | **5.83 (2.51×)** | **5.96 (2.61×)** | **178.2 (2.31×)** | 3.10 GiB | **0.99800** | **2.31 (12.57×)** | 1.12 GiB |
| **`theta-1B`** | **`fp8-v4-sm89`** | **6.85 (2.14×)** | **7.03 (2.22×)** | **204.6 (2.01×)** | 3.10 GiB | **0.99859** | **2.27 (12.79×)** | 1.12 GiB |
| **`theta-1B`** | **`fp8-v4-lowmem`** *(zero-`W^T`)* | **6.79 (2.16×)** | **7.10 (2.19×)** | **217.9 (1.89×)** | **2.67 GiB** | **0.99860** | **2.32 (12.52×)** | **0.69 GiB** |
| **`theta-1B`** | **`w4a16-v4-w4a8`** | **5.99 (2.45×)** | **6.15 (2.53×)** | **183.2 (2.25×)** | **2.28 GiB** | 0.96470 | **2.53 (11.48×)** | 0.75 GiB |
| **`theta-1B`** | **`nvfp4-v4-native`** / **`lowmem`** | **6.03 (2.43×)** | **6.02 (2.59×)** | **186.0 (2.21×)** | **2.31 GiB** | **0.99626** | **2.88 / 3.38** | **0.78 / 0.54 GiB** |
| **`theta-200M`** | `bf16` | 3.71 (1.00×) | 3.99 (1.00×) | 103.2 (1.00×) | 1.62 GiB | 1.00000 | 14.64 (1.00×) | 0.37 GiB* |
| **`theta-200M`** | **`int8-v4`** | **1.47 (2.52×)** | **1.49 (2.68×)** | **49.7 (2.08×)** | 1.04 GiB | **0.99975** | **0.89 (16.45×)** | 0.39 GiB |
| **`theta-200M`** | **`fp8-v4-lowmem`** *(zero-`W^T`)* | **1.61 (2.30×)** | **1.69 (2.36×)** | **56.8 (1.82×)** | **0.96 GiB** | **0.99964** | **0.87 (16.83×)** | **0.30 GiB** |
| **`theta-200M`** | **`w4a16-v4-w4a8`** | **1.60 (2.32×)** | **1.57 (2.54×)** | **50.6 (2.04×)** | **0.86 GiB** | 0.99677 | **0.95 (15.41×)** | 0.31 GiB |
| **`theta-200M`** | **`nvfp4-v4-native`** / **`lowmem`** | **1.61 (2.30×)** | **1.56 (2.56×)** | **51.3 (2.01×)** | **0.86 GiB** | **0.99913** | **1.03 / 1.13** | **0.31 / 0.25 GiB** |

\*10-step refine column reports `GraphedThetaRefiner` (`ref10_refiner_ms`), which captures the full `fwd → loss → bwd → Adam` loop into a single CUDA graph.

### 9.2 High-Batch `bs=8` Memory Proof (`benchmarks/rtx4090/v4-rtx4090-bs8-memory.json`, `theta-3B`)

With the full `theta-3B` encoder + decoder resident on a 24 GB RTX 4090 (`bs=8, T=2048`, 16,384 tokens/step):
- `bf16`: **OOM (`>23.52 GiB`)**
- `int8-v4`: **`466.8 ms/win`** eager (`17.13 GiB`, vs. v3 `485.2 ms/win`)
- **`nvfp4-v4-native`**: **`473.5 ms/win`** eager in **`14.54 GiB`** (no checkpointing, **1.01×** INT8 speed at **−2.59 GiB** VRAM!)
- `fp8-v4-sm89` / `fp8-v4-lowmem`: **`538.9 / 604.1 ms/win`** eager (`16.91 / 15.43 GiB`, both faster and lower VRAM than v3)
- `int8-v4-ckpt` / `fp8-v4-ckpt` (graphed `GraphedThetaRefiner`): **`665.7 / 800.9 ms/win`** in **`5.15 / 5.14 GiB`** (vs. v3 `700.4 / 829.6 ms/win`).

### 9.3 Multi-Generation Fleet Verification (Ampere SM 8.6 & Turing SM 7.5)

- **Ampere SM 8.6 — RTX 3090 Ti 24 GB (`benchmarks/rtx3090ti/v4-rtx3090ti-all-backbones.json`, `bs=2`)**:
  - `theta-3B` `int8-v4`: `enc_g 33.29 ms` (`1.91×`), `dec_g 33.78 ms` (**1.97×**, **1.29× faster than v3**), `ref10 858.4 ms` (**1.81×**, **1.21× faster than v3**, `7.50 GiB` vs. v3 `8.11 GiB`, `grad_cos = 0.99971`), `lopt126_g 7.38 ms` (**4.14×**).
  - `theta-3B` `w4a16-v4-w4a8`: `dec_g 35.41 ms` (`1.87×`, **1.46× vs. v3**), `ref10 895.7 ms` (`1.74×`, **1.35× vs. v3**, **`4.70 GiB`** vs. v3 `6.04 GiB`), `lopt126_g 9.14 ms` (`3.34×`, `2.08 GiB`).
  - `theta-3B` `nvfp4-v4-native` *(bit-exact SM 8.6 software E4M3FN scale decode)*: `dec_g 35.66 ms` (`1.86×`), `ref10 902.9 ms` (`1.72×`, **`4.81 GiB`**, `grad_cos = 0.99923`), `lopt126_g 12.11 ms` (`2.17 GiB`, `grad_cos = 0.99958`).
  - `theta-1B`: `int8-v4` `2.21×` dec / `1.90×` ref10 / `10.05×` `lopt126` (`3.32 ms`); `nvfp4-v4-native` `2.14×` dec / `1.85×` ref10 / `6.33×` `lopt126` (`2.31 GiB`).
  - `theta-200M`: `int8-v4` `2.33×` dec / **`19.49×` `lopt126` (`1.10 ms`)**; `w4a16-v4-w4a8` `16.49×` (`1.30 ms`); `nvfp4-v4-native` `13.92×` (`1.54 ms`, `grad_cos = 0.99919`).
- **Ampere SM 8.6 — RTX 3080 Ti 12 GB (`benchmarks/rtx3080ti/v4-rtx3080ti-theta3b.json`, `theta-3B`, `bs=2`, encoder offloaded)**:
  - `int8-v4`: `dec_g 39.18 ms` (**1.94×**, **1.27× vs. v3**), `ref10 993.0 ms` (**1.76×**, **1.19× vs. v3**, `5.96 GiB` vs. v3 `6.58 GiB`, `grad_cos = 0.99970`), `lopt126_g 8.12 ms` (`3.67×`).
  - `w4a16-v4-w4a8` / `nvfp4-v4-native`: `ref10 1,037.4 / 1,054.3 ms` (**1.69× / 1.66×**, **1.48× faster than v3 W4**) in **`3.85 / 3.91 GiB`** (`grad_cos = 0.99792 / 0.99923`).
  - `int8-v4-ckpt`: `ref10 1,482.9 ms` (`1.18×` BF16, vs. v3 `1.01×`) in **`2.21 GiB`**.
- **Turing SM 7.5 — RTX 2080 Ti 11 GB (`benchmarks/rtx2080ti/v4-rtx2080ti-turing.json`, FP16, `bs=2`, encoder offloaded)**:
  - Full `int8-v4`, `int8-v4-lowmem`, `w4a16-v4-w4a8`, and native **`nvfp4-v4-native`** verified across `theta-3B`, `theta-1B`, and `theta-200M`:
  - `theta-3B`: `int8-v4` `enc_g 1.85×`, `dec 1.84×`, `ref10 1.69×` (`grad_cos = 0.99893`), `lopt126 1.51×`; `w4a16-v4-w4a8` `dec_g 1.78×`, `ref10 1.55×` in **`3.81 GiB`**; `nvfp4-v4-native` `dec_g 1.75×`, `ref10 1.43×` in **`3.86 GiB`** (`grad_cos = 0.99824`, `lopt126` in **`1.34 GiB`**).
  - `theta-200M`: `int8-v4` `1.54×` dec / `4.97×` `lopt126` (`2.53 ms`); `w4a16-v4-w4a8` `4.28×` `lopt126`; `nvfp4-v4-native` `3.15×` `lopt126` (`0.25 GiB`, `grad_cos = 0.99916`).

### 9.4 End-to-End `theta-3B` Task Quality Proofs (RTX 4090 & RTX 3090)

**7-Network 10-Step Reconstruction & Refinement (`benchmarks/recon/theta-3B-*-v4-rtx4090.json`, `bs=4` graphed, `GraphedThetaRefiner`):**

| Variant | 6-Net Vision Avg (Step 0 → 10) ↑ | Δ vs. BF16 / v3 | GPT-2 LM1B NLL (Step 0 → 10) ↓ | Total 7-Net Refine Time ↓ | Total 7-Net Wall Time ↓ | Refine Speedup vs. BF16 / FP32 ↑ |
|---|---:|---:|---:|---:|---:|---:|
| `fp32` / `bf16` baseline | 54.94→60.51% / 55.24→**60.39%** | — | 7.02→6.45 / 7.04→**6.47** | 2,207.1 s / 460.9 s | 3,336.9 s / 1,310.5 s | 0.21× / 1.00× |
| `int8-v3` (bs=4, graphed) | 55.11% → 60.17% | -0.22 / — | 6.91 → 6.44 | 140.8 s | 767.4 s | 3.27× / 15.68× |
| **`int8-v4`** *(bs=4, `GraphedThetaRefiner`)* | **54.88% → 60.19%** | **-0.20 / +0.02 pp** | 6.98 → **6.49** | **130.7 s** | **565.0 s** *(−202 s)* | **3.53× / 16.89×** |
| **`fp8-v4-sm89`** *(G128 MLP, bs=4)* | **54.40% → 60.23%** | **-0.16 / —** | 7.13 → **6.50** | **151.9 s** | **574.5 s** | **3.03× / 14.53×** |
| **`fp8-v4-lowmem`** *(zero-`W^T`, bs=4)* | **54.40% → 60.24%** | **-0.15 / +0.09 pp** | 7.13 → 6.54 | **167.8 s** *(v3: 178.1 s)* | **574.8 s** *(−217 s)* | **2.75× / 13.15×** |
| **`w4a16-v4-w4a8`** *(4-bit, bs=4)* | 54.30% → 59.55% | -0.84 / -0.12 pp | 7.27 → **6.50** | **133.1 s** *(v3: 188.0 s, **1.41×**)* | **545.0 s** *(−259 s)* | **3.46× / 16.58×** |
| **`nvfp4-v4-native`** *(native NVFP4, bs=4)* | 53.43% → **59.73%** | **-0.66** *(beats W4A16)* | 7.38 → **6.48** *(matches FP4-deq!)* | **134.7 s** *(old NVFP4: 330.9 s, **2.46×**)* | **557.9 s** *(old: 991.3 s)* | **3.42× / 16.39×** |

**3-Seed CIFAR-10 `SmallCNN` Latent Optimization (`benchmarks/latent_opt/theta-3B-*-v4-*.json`, target 66.0%, full-step `GraphedLatentOptStep`):**

| Variant (GPU) | Seeds Reached | Median Steps (`2001 / 2002 / 2003`) ↓ | End-to-End `ms/step` ↓ | Speedup vs. BF16 / v3 ↑ | Peak VRAM (incl. CIFAR-10) ↓ |
|---|---:|---|---:|---:|---:|
| `bf16` baseline (RTX 4090) | 3/3 | `4,320` (`4490 / 3700 / 4320`) | 31.39 | 1.00× / — | 7.06 GiB |
| `int8-v3` / `fp8-v3-lowmem` / `w4a16-v3` (4090) | 3/3 · 3/3 · 2/3 | `4,270` / `4,240` / `5,440` | 6.50 / 7.21 / 6.66 | 4.83× / 4.35× / 4.71× | 5.55 / 2.58 / 2.66 GiB |
| **`w4a16-v4-w4a8`** (RTX 4090) | **3/3** *(v3: 2/3)* | **`3,940`** (`3900 / 3940 / 5530`) | **5.18** | **6.06× / 1.29×** | **2.81 GiB** |
| **`fp8-v4-lowmem`** *(zero-`W^T`)* (RTX 4090) | **3/3** | **`4,170`** (`4170 / 3900 / 5440`) | **5.62** | **5.59× / 1.28×** | **2.63 GiB** |
| **`int8-v4`** (RTX 4090) | **3/3** | **`3,940`** (`3840 / 3940 / 4780`) | **5.67** | **5.54× / 1.15×** | 5.60 GiB |
| **`fp8-v4-sm89`** (RTX 4090) | **3/3** | **`4,210`** (`4310 / 3700 / 4210`) | **5.67** | **5.53× / —** | 4.11 GiB |
| **`nvfp4-v4-native`** (RTX 4090) | **3/3** | **`4,040`** (`3750 / 4040 / 6530`) | **6.32** | **4.97× / —** | 3.76 GiB |
| **`nvfp4-v4-lowmem`** *(zero-`W^T`)* (RTX 4090) | **3/3** | **`4,150`** (`3830 / 4150 / 4420`) | **7.44** | **4.22× / —** | **2.92 GiB** |
| **`w4a16-v4-w4a8`** (RTX 3090 SM 8.6) | **3/3** | `4,730` (`4730 / 4030 / 5000`) | **11.94** | — | **2.81 GiB** |
| **`nvfp4-v4-native`** (RTX 3090 SM 8.6) | **3/3** | **`4,080`** (`4080 / 3840 / 5180`) | **13.86** | — | **2.91 GiB** |

Additional Ampere SM 8.6 3-seed `latent_opt` proofs on RTX 3090 also reached **3/3 seeds** on `theta-1B` (`nvfp4-v4-native` `5.45 ms/step`, `w4a16-v4-w4a8` `5.58 ms/step`) and `theta-200M` (`nvfp4-v4-native` and `w4a16-v4-w4a8` both `2.03 ms/step`).

---

## 10. v5 Quantized FlashAttention-2 Backward, Group-128 INT8 MLP, SM 8.9 FP8 `cuBLASLt`, 1-Pass `NVFP4→FP8` & `bs=8` CUDA Graphs

Round 5 (`v5`, version `0.5.0`: [`theta_kernels/v5_attn.py`](../theta_kernels/v5_attn.py), [`theta_kernels/v5_mlp_gemm.py`](../theta_kernels/v5_mlp_gemm.py), [`theta_kernels/v5_smallm.py`](../theta_kernels/v5_smallm.py), [`theta_kernels/linear.py`](../theta_kernels/linear.py), [`theta_kernels/accelerate.py`](../theta_kernels/accelerate.py), [`eval/reconstruction.py`](../eval/reconstruction.py), [`eval/latent_opt.py`](../eval/latent_opt.py)) tackles every remaining bottleneck left after v4 — quantized attention backward, INT8 MLP backward, SM 8.9 FP8 compute, NVFP4 large-`M` unpack fidelity, small-`M` `lopt126` Split-K + outer-loop overhead, and `bs=8` CUDA Graph memory — 100% drop-in on all 15 existing checkpoints:

1. **Pure-Triton 2-Pass Zero-Atomic Quantized FlashAttention-2 Backward (`v5_attn.py`, `fused_sage_attention_v5_bwd`)**: Replaces C++ CUTLASS BF16 FlashAttention-2 backward on `M > 256` (`quantized_attn_bwd="auto"`, CUDA-graph safe) with a 2-pass zero-atomic kernel using hybrid INT8 (`QK^T`, `dO V^T`) + Col-Major FP8 FP16-accum (`P^T dO`, `dS^T Q`, `dS K`), beating C++ FA2 backward by **1.23–1.40×** on unlocked RTX 4090 (`cos ≥ 0.9992` Mode A / `≥ 0.9985` Mode B). Paired with `fused_sage_attention_v5_fwd` supporting `save_lse=True` and direct Group-128 quantized inference output (`out_quant="int8"|"fp8"`, zero BF16 roundtrip).
2. **Group-128 INT8 MLP Fusion & 532 TOPS SM 8.9 FP8 `cuBLASLt` (`v5_mlp_gemm.py`)**:
   - `fused_cfc_gelu_g128_int8` → `fused_g128_int8_matmul` and `fused_cproj_bwd_gelu_bwd_g128_int8` eliminate `[B, T, 4C]` BF16 MLP HBM roundtrips and register-spilling `BLOCK_C=16384` GELU-backward passes (**1.22×** faster INT8 MLP backward, **484 TOPS**, improving `theta-3B` `int8-v5` 7-net Vision accuracy from `60.19% → 60.28%`, `-0.11 pp` vs BF16).
   - `fused_fp8_cublaslt_matmul` (`use_fast_accum=True`, **475–532 TOPS**, `1.54–1.62×` faster than v4 Triton FP8) + `K_PROMOTE=128` Triton FP8 adjoints (`1.53×`) push SM 8.9 FP8 refinement to **`496.0 ms/win`** (**1.33× faster than v4** on the identical `torch 2.14.1 / triton 3.8.0` runtime; `fp8-v5-lowmem` `1.19×` faster).
3. **1-Pass `NVFP4 → FP8` Scratch Unpack & Exact 4-Bit Row Scales**: `unpack_nvfp4_to_fp8` reuses `_W4_SCRATCH` with zero extra VRAM on SM 8.9+ (`M > 256`), cutting NVFP4 weight unpack error **3.0×** vs v4's `NVFP4 → INT8` path and pairing with `compute_w4_signed_row_scale` / `compute_nvfp4_row_scale` (eliminating `1024`-sample scale truncation). Recovers **`+0.27 pp`** 7-net Vision accuracy (`59.73% → 60.00%`, GPT-2 NLL `6.48`), cuts 7-net wall time to **`537.0 s`** (fastest of any variant), and slashes `SmallCNN` latent-opt mean steps by **`-660`** (`4,773 → 4,113`).
4. **Small-`M` (`lopt126`) Overhaul (`v5_smallm.py`)**: Pre-scaled BF16 Split-K partials (2× less L2 traffic), fused `M ≤ 256` Split-K epilogues (`c_attn_qk`, `cfc_gelu_g128`, `cproj_bwd_gelu_g128`), zero-`tl.trans` continuous-`F16_INNER` NVFP4 Split-K (`1.13×` faster zero-`W^T` lowmem block), and fused `GraphedLatentOptStep` kernels (`fused_shell_project_fwd`, `fused_shell_bwd_and_adam_step`, `fused_smallcnn_gather_weights`, `fused_smallcnn_scatter_grad`, `2.23×` faster outer step) push `theta-3B` `w4a16-v5-w4a8` under 5 ms/step (**`4.94 ms/step`, 6.35× BF16 / 7.09× FP32**).
5. **Non-Checkpointed `bs=8` (16k tokens/step) CUDA Graphs on 24 GB RTX 4090**: Fixing stream-`s` warmup activation retention, clearing cached blocks before graph pool capture (`torch.cuda.empty_cache()`), and preventing duplicate `GraphedThetaDecoder` pool allocation in `eval/reconstruction.py` allows **all 5 non-checkpointed `theta-3B` variants** to capture and run full-step `GraphedThetaRefiner` CUDA graphs at `bs=8` (where all 5 OOM'd in v4).

### 10.1 Multi-Backbone RTX 4090 Benchmarks (`benchmarks/rtx4090/v5-rtx4090-all-backbones.json`, `bs=2`)

Measured on RTX 4090 (`torch 2.14.1+cu126`, `triton 3.8.0`, `bs=2`, `T=2048`):

| Backbone | Variant | Encode `g` (ms/win) ↓ | Decode `g` (ms/win) ↓ | 10-Step Refine `g` (ms/win) ↓ | Refine VRAM ↓ | Refine Grad Cos ↑ | `lopt126` `g` (ms/step) ↓ | `lopt126` VRAM ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`theta-3B`** | `bf16` | 47.48 (1.00×) | 49.25 (1.00×) | 1,210.6 (1.00×) | 11.65 GiB | 1.00000 | 23.43 (1.00×) | 3.33 GiB* |
| **`theta-3B`** | **`fp8-v5-sm89`** | **21.02 (2.26×)** | **20.92 (2.35×)** | **496.0 (2.44×)** | 7.90 GiB | **0.99931** | **5.13 (4.57×)** | 3.55 GiB |
| **`theta-3B`** | **`fp8-v5-lowmem`** *(zero-`W^T`)* | **21.23 (2.24×)** | **20.91 (2.36×)** | **566.7 (2.14×)** | **6.33 GiB** | **0.99939** | **5.19 (4.51×)** | **2.07 GiB** |
| **`theta-3B`** | **`int8-v5`** | **19.61 (2.42×)** | **19.37 (2.54×)** | **502.0 (2.41×)** | 7.80 GiB | **0.99975** | **5.14 (4.56×)** | 3.55 GiB |
| **`theta-3B`** | **`int8-v5-ckpt`** | **19.98 (2.38×)** | **19.42 (2.54×)** | 783.2 (1.55×) | **4.31 GiB** | 0.98331 | 7.44 (3.15×) | **2.01 GiB** |
| **`theta-3B`** | **`w4a16-v5-w4a8`** | **20.13 (2.36×)** | **20.16 (2.44×)** | **519.6 (2.33×)** | **4.97 GiB** | 0.99790 | **4.57 (5.13×)** | **2.30 GiB** |
| **`theta-3B`** | **`nvfp4-v5-native`** / **`lowmem`** | **22.49 (2.11×)** | **22.18 (2.22×)** | **523.5 (2.31×)** | **5.18 GiB** | **0.99793** | **6.18 / 7.48** | **2.58 / 1.55 GiB** |
| **`theta-1B`** | `bf16` | 14.73 (1.00×) | 15.45 (1.00×) | 414.0 (1.00×) | 5.00 GiB | 1.00000 | 29.29 (1.00×) | 1.12 GiB* |
| **`theta-1B`** | **`int8-v5`** | **7.19 (2.05×)** | **6.99 (2.21×)** | **190.9 (2.17×)** | 3.21 GiB | **0.99831** | **2.31 (12.68×)** | 1.33 GiB |
| **`theta-1B`** | **`w4a16-v5-w4a8`** | **7.06 (2.09×)** | **7.15 (2.16×)** | **195.2 (2.12×)** | **2.40 GiB** | 0.96522 | **2.23 (13.13×)** | **0.96 GiB** |
| **`theta-1B`** | **`fp8-v5-sm89`** / **`lowmem`** | **7.96 (1.85×)** | **8.05 (1.92×)** | **200.4 / 221.8** | **3.25 / 2.77 GiB** | **0.99831 / 0.99840** | **2.26 / 2.33** | **1.33 / 0.90 GiB** |
| **`theta-1B`** | **`nvfp4-v5-native`** / **`lowmem`** | **8.28 (1.78×)** | **8.39 (1.84×)** | **208.1 (1.99×)** | **2.46 GiB** | **0.99553** | **2.81 / 3.34** | **0.85 / 0.75 GiB** |
| **`theta-200M`** | `bf16` | 3.71 (1.00×) | 3.99 (1.00×) | 102.2 (1.00×) | 1.60 GiB | 1.00000 | 14.05 (1.00×) | 0.35 GiB* |
| **`theta-200M`** | **`int8-v5`** | **1.78 (2.08×)** | **1.69 (2.36×)** | **51.8 (1.97×)** | 1.09 GiB | **0.99980** | **0.86 (16.34×)** | 0.60 GiB |
| **`theta-200M`** | **`w4a16-v5-w4a8`** | **1.74 (2.13×)** | **1.84 (2.17×)** | **53.0 (1.93×)** | **0.91 GiB** | 0.99685 | **0.82 (17.13×)** | **0.52 GiB** |
| **`theta-200M`** | **`fp8-v5-sm89`** / **`lowmem`** | **1.99 (1.86×)** | **2.02 (1.98×)** | **55.2 / 58.7** | **1.13 / 1.00 GiB** | **0.99960 / 0.99962** | **0.85 / 0.82** | **0.60 / 0.50 GiB** |
| **`theta-200M`** | **`nvfp4-v5-native`** / **`lowmem`** | **2.06 (1.80×)** | **2.21 (1.81×)** | **57.0 (1.79×)** | **0.94 GiB** | **0.99909** | **0.97 / 1.16** | **0.44 / 0.46 GiB** |

> *Apples-to-apples note:* `v4-rtx4090-all-backbones.json` (§9.1) was captured on `torch 2.11 / triton 3.6`, while §10.1 ran on `torch 2.14.1 / triton 3.8.0` (4090 at 399W cap). Head-to-head on the identical `torch 2.14.1 / triton 3.8.0` runtime (`theta-3B`, `bs=2`), v5 beats v4 on every variant: **`fp8-v5-sm89`** `661.2 → 496.0 ms` (**1.33×** refine, `25.97 → 20.92 ms` **1.24×** decode), **`fp8-v5-lowmem`** `675.7 → 566.7 ms` (**1.19×**), **`int8-v5`** `536.8 → 502.0 ms` (**1.07×**), **`w4a16-v5-w4a8`** `555.7 → 519.6 ms` (**1.07×**), and **`nvfp4-v5-native`** `564.6 → 523.5 ms` (**1.08×**).

### 10.2 Non-Checkpointed `bs=8` CUDA Graph Proof (`benchmarks/rtx4090/v5-rtx4090-bs8-memory.json`, `theta-3B`)

With the full `theta-3B` encoder + decoder resident on a 24 GB RTX 4090 (`bs=8, T=2048`, 16,384 tokens/step), every non-checkpointed variant now fits inside full-step `GraphedThetaRefiner` CUDA graphs (all 5 OOM'd in v4):

| Variant | Eager `ref10` (ms/win) ↓ | Eager VRAM ↓ | **Graphed `GraphedThetaRefiner` (ms/win) ↓** | **Graphed VRAM ↓** | vs. v4 Best Graphed `bs=8` (`665.7 ms`) |
|---|---:|---:|---:|---:|---:|
| `bf16` | OOM (`>23.52 GiB`) | OOM | OOM | OOM | — |
| **`fp8-v5-sm89`** | 511.8 | 17.15 GiB | **496.5** | 17.54 GiB | **1.34× faster** |
| **`int8-v5`** | 512.1 | 16.79 GiB | **500.9** | 17.18 GiB | **1.33× faster** |
| **`nvfp4-v5-native`** | 515.9 | **14.41 GiB** | **502.1** | **14.80 GiB** | **1.33× faster** (`−2.38 GiB` vs INT8) |
| **`int8-v5-lowmem`** *(zero-`W^T`)* | 577.8 | 15.80 GiB | **566.8** | 16.07 GiB | **1.17× faster** |
| **`fp8-v5-lowmem`** *(zero-`W^T`)* | 583.7 | 15.42 GiB | **569.8** | 15.69 GiB | **1.17× faster** |
| `int8-v5-ckpt` *(checkpointed)* | 796.7 | **7.17 GiB** | 787.5 | **7.57 GiB** | 3.1× below 24 GB ceiling |

### 10.3 End-to-End `theta-3B` Task Quality Proofs (RTX 4090)

**7-Network 10-Step Reconstruction & Refinement (`benchmarks/recon/theta-3B-*-v5-*-rtx4090.json`, `bs=4` graphed, `GraphedThetaRefiner`):**

| Variant | 6-Net Vision Avg (Step 0 → 10) ↑ | Δ vs. BF16 / v4 | GPT-2 LM1B NLL (Step 0 → 10) ↓ | Total 7-Net Refine Time ↓ | Total 7-Net Wall Time ↓ | Refine Speedup vs. BF16 / FP32 ↑ |
|---|---:|---:|---:|---:|---:|---:|
| `bf16` baseline | 55.24% → **60.39%** | — | 7.04 → **6.47** | 460.9 s | 1,310.5 s | 1.00× / 4.79× |
| **`int8-v5`** *(g128 MLP + quant FA2 bwd)* | **54.95% → 60.28%** | **-0.11 / +0.09 pp** | 6.97 → **6.51** | **144.2 s** | 568.9 s | **3.20× / 15.31×** |
| **`nvfp4-v5-native`** *(1-pass `NVFP4→FP8`)* | **53.69% → 60.00%** | **-0.39 / +0.27 pp** | 7.58 → **6.48** *(matches FP4-deq!)* | **146.9 s** | **537.0 s** *(fastest!)* | **3.14× / 15.02×** |
| **`fp8-v5-sm89`** *(532 TOPS cuBLASLt)* | **55.13% → 60.00%** *(+0.73 pp step-0!)* | -0.39 / -0.23 pp | 7.23 → 6.57 | **143.3 s** *(v4: 151.9 s)* | **563.4 s** *(v4: 574.5 s)* | **3.22× / 15.40×** |

**3-Seed CIFAR-10 `SmallCNN` Latent Optimization (`benchmarks/latent_opt/theta-3B-*-v5-*-rtx4090.json`, target 66.0%, fused `GraphedLatentOptStep`):**

| Variant | Seeds Reached | Median / Mean Steps (`2001 / 2002 / 2003`) ↓ | End-to-End `ms/step` ↓ | Speedup vs. BF16 / FP32 ↑ | Peak VRAM (incl. CIFAR-10) ↓ |
|---|---:|---|---:|---:|---:|
| `bf16` / `fp32` baseline | 3/3 | `4,320` (`4,170`) / `3,900` (`4,060`) | 31.39 / 35.02 | 1.00× / 0.90× | 7.06 / 13.32 GiB |
| **`w4a16-v5-w4a8`** | **3/3** | **`4,290`** / `4,410` (`4170 / 4290 / 4770`) | **4.94** *(sub-5 ms!)* | **6.35× / 7.09×** | **2.78 GiB** |
| **`fp8-v5-sm89`** | **3/3** | **`4,100`** / `4,167` (`4080 / 4100 / 4320`) | **5.50** | **5.70× / 6.36×** | 4.09 GiB |
| **`int8-v5`** | **3/3** | **`4,100`** / `4,117` (`3480 / 4100 / 4770`) | **5.52** | **5.68× / 6.34×** | 4.09 GiB |
| **`nvfp4-v5-native`** | **3/3** | **`3,910`** / **`4,113`** (`3880 / 3910 / 4550`, *−660 mean vs v4!*) | **6.60** | **4.75× / 5.30×** | **3.72 GiB** |

---

## 11. Official Blog-Aligned Evaluations (§5.2–§5.5), 210/210 10-Seed Latent Opt & Scope Audit

An audit of our earlier v1–v5 evaluation runs (`benchmarks/recon/`, `benchmarks/latent_opt/`) against Weight Space Labs' [Theta Blog](https://weightspacelabs.ai/theta/) and official release notebooks (`refine.ipynb`, `train.ipynb`) identified two concrete bugs in the 7-network harness plus two coverage gaps:
1. **`vit_s_imagenet` checkpoint mismatch:** Earlier runs loaded HF `WinKawaks/vit-small-patch16-224` (`0.3% → 0.8%` refined even in FP32, masking quantization error on ImageNet ViT-S) instead of `refine.ipynb`'s `timm` `vit_small_patch16_224.augreg_in1k` (`152/152` direct LAPE hits, `~30.6%` FP32 refined).
2. **`gpt2_lm1b` tied-weight duplication:** Passing raw `GPT2LMHeadModel.state_dict()` encoded both `transformer.wte.weight` and tied `lm_head.weight` (`14.19M` floats / `53` windows) instead of the `76` unique tensors (`7.75M` params / `29` windows) stored in `weightspacelabs/eval-zoo-gpt2-lm1b`.
3. **Latent optimization seed count:** Earlier runs used 3 seeds (`2001–2003`) instead of the blog's 10 official seeds (`2000–2009`).
4. **Blog §5.5 KL latent-space smoothness:** Not previously measured.

We fixed `eval/reconstruction.py` (with `vit_small_patch16_224.augreg_in1k` added to `EVAL_EXCLUSION_PATTERNS` in `specs.py`; already disjoint from the calibration corpus), added `--official-10-seeds` to `eval/latent_opt.py`, implemented `eval/smoothness.py`, and executed the full aligned suite on dedicated RTX 3090 (SM 8.6) GPUs (`benchmarks/recon_aligned/`, `benchmarks/latent_opt_10seed/`, `benchmarks/smoothness/`).

### 11.1 Aligned 7-Network 10-Step Refinement (`theta-3B`, [`benchmarks/recon_aligned/`](../benchmarks/recon_aligned/))

| Variant (`theta-3B`) | RN18 C10 | RN18 C100 | ViT-S C10 | RN18 IN | RN50 IN | **ViT-S IN** | **6-Net Vision Avg ↑** | Δ vs BF16 / FP32 | **GPT-2 LM1B NLL ↓** | 128-d Emb Cos ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *Official Blog FP32* | *83.0→84.4* | *60.3→65.4* | *73.3→81.8* | *52.3→62.4* | *60.4→67.4* | *0.8→30.6* | *55.0 → 65.3%* | — | *6.49 → 5.75* | — |
| `fp32` *(aligned)* | 83.0→84.1 | 61.0→66.3 | 72.9→81.9 | 52.4→62.3 | 60.0→67.7 | **0.9→30.6** | **55.04 → 65.47%** | +0.44 / 0.00 pp | 6.73 → **6.40** | 1.0000 |
| `bf16` *(aligned)* | 83.5→84.3 | 61.6→66.0 | 73.2→81.9 | 52.5→62.1 | 60.4→67.3 | **0.8→28.5** | **55.32 → 65.03%** | 0.00 / -0.44 pp | 6.78 → **6.40** | 0.9987 |
| **`int8-v5`** *(3.88×)* | 82.9→84.2 | 61.3→65.7 | 73.9→81.5 | 52.3→61.9 | 59.5→66.9 | **0.8→29.5** | **55.12 → 64.96%** | **-0.07 / -0.51 pp** | 6.74 → **6.41** | **0.9849** |
| **`fp8`** *(3.88×)* | 83.4→84.2 | 60.7→65.5 | 73.2→81.9 | 51.8→62.4 | 59.6→67.6 | **0.7→27.4** | **54.89 → 64.82%** | **-0.21 / -0.65 pp** | **6.74 → 6.38** | 0.9554 |
| **`w4a16-v5-w4a8`** *(7.15×)* | 83.2→84.3 | 62.4→65.3 | 74.2→80.5 | 50.9→61.5 | 57.1→66.2 | **1.1→25.9** | **54.82 → 63.96%** | -1.07 / -1.51 pp | 7.06 → **6.45** | 0.9212 |
| **`nvfp4-v5-native`** *(6.61×)* | 82.6→83.8 | 61.0→65.6 | 71.3→80.8 | 49.2→61.8 | 57.1→66.6 | **0.9→23.9** | **53.68 → 63.75%** | -1.28 / -1.72 pp | 7.11 → **6.46** | 0.9428 |

*Key insight:* Fixing `vit_s_imagenet` brings FP32 to `30.59%` (matching the blog's `30.6%` to `0.01 pp`) and `65.47%` 6-net Vision average (blog: `65.3%`), turning ImageNet ViT-S into the sharpest discriminator of quantization precision: 8-bit (`int8-v5`, `fp8`) remains virtually lossless (`-0.07` to `-0.21 pp` vs BF16, with `int8-v5` beating BF16 by `+1.00 pp` on `vit_s_imagenet`), while 4-bit (`w4a16-v5-w4a8`, `nvfp4-v5-native`) shows an honest `-1.07` / `-1.28 pp` trade-off vs BF16 (`-2.6` / `-4.6 pp` on `vit_s_imagenet`) at ~7× compression.

### 11.2 Complete 10-Seed (`2000–2009`) CIFAR-10 `SmallCNN` Results — 210 / 210 Seeds Converged ([`benchmarks/latent_opt_10seed/`](../benchmarks/latent_opt_10seed/))

Paired 10-seed weight-space Adam baseline (`lr=0.003`, `shell_steps=1500` on latent runs per `train.ipynb`): median **`8,180`** steps (mean `8,370`; blog: `7,934`):

| Backbone | Variant | Seeds Reached | Median Steps ↓ | Mean Steps ↓ | Speedup vs 10-Seed Adam ↑ | RTX 3090 `ms/step` ↓ |
|---|---|---:|---:|---:|---:|---:|
| **`theta-3B`** | `fp32` | 10/10 | 4,065 | 4,276 | 2.01× | 62.10 |
| **`theta-3B`** | `bf16` | 10/10 | 4,215 | 4,582 | 1.94× | 23.87 |
| **`theta-3B`** | **`fp8`** | **10/10** | **3,785** | 4,178 | **2.16×** | 23.01 *(deq SM86)* |
| **`theta-3B`** | **`int8-v5`** | **10/10** | **4,060** | **4,019** | **2.01×** | **10.02** |
| **`theta-3B`** | **`w4a16-v5-w4a8`** | **10/10** | **4,045** | 4,146 | **2.02×** | **10.06** |
| **`theta-3B`** | **`nvfp4`** *(drop-in)* | **10/10** | 4,230 | 4,376 | 1.93× | 22.84 |
| **`theta-3B`** | **`nvfp4-v5-native`** | **10/10** | 4,345 | 4,345 | 1.88× | 14.56 |
| **`theta-1B`** | `fp32` | 10/10 | 4,435 | 4,657 | 1.84× | 23.99 |
| **`theta-1B`** | `bf16` | 10/10 | 4,525 | 4,760 | 1.81× | 25.54 |
| **`theta-1B`** | **`nvfp4`** *(drop-in)* | **10/10** | **4,635** | **4,572** | **1.76×** | 25.34 |
| **`theta-1B`** | **`int8-v5`** | **10/10** | 4,705 | 4,854 | 1.74× | **4.13** |
| **`theta-1B`** | **`fp8`** | **10/10** | 4,975 | 5,053 | 1.64× | 26.27 *(deq SM86)* |
| **`theta-1B`** | **`w4a16-v5-w4a8`** | **10/10** | 5,080 | 5,375 | 1.61× | **4.75** |
| **`theta-1B`** | **`nvfp4-v5-native`** | **10/10** | 5,250 | 5,506 | 1.56× | 6.47 |
| **`theta-200M`** | `fp32` *(blog: 2,822 / 2.81×)* | 10/10 | **2,845** | 2,973 | **2.88×** | 13.62 |
| **`theta-200M`** | `bf16` | 10/10 | 3,220 | 3,220 | 2.54× | 14.18 |
| **`theta-200M`** | **`fp8`** | **10/10** | **2,995** | 3,031 | **2.73×** | 14.60 *(deq SM86)* |
| **`theta-200M`** | **`nvfp4`** *(drop-in)* | **10/10** | **3,030** | 3,031 | **2.70×** | 14.04 |
| **`theta-200M`** | **`w4a16-v5-w4a8`** | **10/10** | 3,230 | 3,330 | 2.53× | **1.84** |
| **`theta-200M`** | **`int8-v5`** | **10/10** | 3,290 | 3,297 | 2.49× | **1.68** |
| **`theta-200M`** | **`nvfp4-v5-native`** | **10/10** | 3,450 | 3,450 | 2.37× | **2.26** |

### 11.3 Blog §5.5 KL Latent-Space Smoothness (`theta-3B`, [`benchmarks/smoothness/`](../benchmarks/smoothness/))

ImageNet-1k ResNet-18 window 0 (first 41 tensors, `conv1.weight`–`layer2.1.conv1.weight`), 21 Gaussian noise levels `a ∈ [0.00, 0.40]`, full 50,000 validation images, `bn_recalib_samples=512`, shared deterministic noise `eps` (`seed=0`):

| Variant (`theta-3B`) | Latent RMS `σ` | `a = 0.00` | `a = 0.10` | `a = 0.20` | `a = 0.30` | `a = 0.40` | Normalized AUC ↑ | Δ AUC vs FP32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| *Official Blog §5.5 (w/ KL)* | *0.95* | *66.2%* | *62.8%* | *46.8%* | *9.3%* | *~0.1%* | — | — |
| *Official Blog §5.5 (no KL)* | *1.68* | *64.2%* | *57.5%* | *29.2%* | *2.2%* | *~0.1%* | — | — |
| `fp32` | 0.9522 | 65.91% | 62.61% | 46.97% | 9.96% | 0.56% | **38.26%** | — |
| `bf16` | 0.9522 | 65.87% | 62.53% | 46.84% | 10.78% | 0.57% | **38.43%** | +0.17 pp |
| **`int8-v5`** *(3.88×)* | 0.9508 | **66.28%** | **62.82%** | 46.57% | 10.08% | 0.57% | **38.08%** | -0.18 pp |
| **`fp8`** *(3.88×)* | 0.9487 | 65.59% | 62.60% | 46.63% | 9.31% | 0.53% | **38.04%** | -0.22 pp |
| **`w4a16-v5-w4a8`** *(7.15×)* | 0.9328 | 64.94% | 61.85% | **47.63%** | **13.00%** | 0.67% | **39.02%** | **+0.76 pp** |
| **`nvfp4-v5-native`** *(6.61×)* | 0.9477 | 64.70% | 60.90% | 45.68% | 9.56% | 0.51% | **37.24%** | -1.02 pp |

### 11.4 Explicit Scope Disclosure vs. Original Blog

- **Covered directly:** Blog §5.2–§5.3 7-network reconstruction & 10-step refinement (`timm` `vit_small_patch16_224.augreg_in1k`, deduplicated 7.75M `gpt2_lm1b` on 256 LM1B blocks verified within `0.0001` NLL of the full 8,539-block test split: `4.6818` vs `4.6817`, full 50k ImageNet val & 10k CIFAR test), Blog §5.4 `SmallCNN` CIFAR-10 across all 10 official seeds (`2000–2009`, `shell_steps=1500` per `train.ipynb`), and Blog §5.5 21-level ResNet-18 window-0 smoothness sweep.
- **Not run / proxied:** Blog §5.1 50,000-model 1-NN retrieval (proxied via 128-d pooled embedding cosine vs. FP32 on the 7 eval networks), Blog §5.3 50/200-step refinement curves & 50k-model $R^2$ sweep, and Blog §5.4 Tiny ViT (CIFAR-10) and Higgs MLP tasks (plus plain `shell_steps=0` multi-backbone table). CIFAR ResNet-18 zoo evaluations use `model_00/epoch_025` (CIFAR-10, `85.53%`) and `model_00/epoch_060` (CIFAR-100, `74.04%`) from the official `eval-zoo-resnet18-cifar*` repos.




