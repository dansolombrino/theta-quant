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
- **Planned follow-ups:**
  1. End-to-end 7-network 10-step refinement accuracy and 3-seed `SmallCNN` latent-optimization runs explicitly wired with `backward_mode="fp8"` and `backward_mode="int8"` in [`eval/reconstruction.py`](../eval/reconstruction.py) and [`eval/latent_opt.py`](../eval/latent_opt.py).
  2. Native Blackwell (`SM 100` / `SM 120`) FP4 forward & backward kernel benchmarks for `nvfp4` (currently unpacking to BF16 via `compressed-tensors` `dequantize=True`).
