# theta-quant

**Production quantization (`BF16`, `FP8`, SmoothQuant `INT8 W8A8`, AutoRound `W4A16`, `NVFP4`) and fused Triton + Tensor-Core inference, latent-refinement & latent-optimization kernels (`theta-kernels` v5) for [Weight Space Labs' Theta](https://weightspacelabs.ai/theta/) foundation models (`theta-3B`, `theta-1B`, `theta-200M`).**

- **15 drop-in Hugging Face checkpoints** — every checkpoint loads directly with unmodified `wsl-theta`'s `WeightSpacePipeline.from_pretrained(...)` and supports `encode()`, `decode()`, differentiable 10-step latent refinement, and latent optimization.
- **Up to 7.15× smaller disk footprint** — `theta-3B` shrinks from `13.07 GB` (FP32) to `3.36 GB` (FP8/INT8), `1.98 GB` (NVFP4), or `1.83 GB` (AutoRound INT4 W4A16).
- **NEW in `theta-kernels` v5 (drop-in across all 15 existing checkpoints):**
  - **Pure-Triton Quantized FlashAttention-2 Backward (`v5_attn.py`)** — 2-pass zero-atomic hybrid INT8 (`QK^T`, `dO V^T`) + Col-Major FP8 FP16-accum (`P^T dO`, `dS^T Q`, `dS K`) beats C++ CUTLASS FlashAttention-2 backward by **1.23–1.40×** (`cos ≥ 0.9992`, CUDA-graph safe), plus direct Group-128 quantized inference output (`out_quant="int8"|"fp8"`, zero BF16 roundtrip).
  - **Group-128 INT8 MLP Fusion & 532 TOPS SM 8.9 FP8 cuBLASLt (`v5_mlp_gemm.py`)** — eliminates `[B, T, 4C]` BF16 HBM roundtrips and register-spilling `BLOCK_C=16384` GELU-backward kernels (**1.22×** faster INT8 MLP backward, **484 TOPS**), pushes SM 8.9 FP8 to **1.33× faster refinement (`496.0 ms/win`)** than v4 on identical `torch 2.14 / triton 3.8`, and elevates `int8-v5` 7-net Vision accuracy to **`60.28%` (`-0.11 pp` vs BF16, better than v4's `60.19%`)**.
  - **1-Pass `NVFP4 → FP8` Scratch Unpack & Exact 4-Bit Row Scales** — cuts NVFP4 weight unpack error **3.0×** with zero extra VRAM, recovering **+0.27 pp** 7-net Vision accuracy (`59.73% → 60.00%`, GPT-2 NLL `6.48` matching exact BF16 dequant, fastest 7-net wall time `537.0 s`) and slashing `SmallCNN` latent-opt mean steps by **-660** (`4,773 → 4,113`).
  - **Small-`M` (`lopt126`) Overhaul (`v5_smallm.py`)** — pre-scaled BF16 Split-K partials (2× less L2 traffic), fused `c_attn` QK-RMSNorm & MLP GELU Split-K epilogues, zero-`tl.trans` continuous-`F16_INNER` NVFP4 Split-K, and single-kernel fused shell+Adam & SmallCNN gather/scatter push `w4a16-v5-w4a8` under 5 ms/step (**`4.94 ms/step`, 6.35× BF16 / 7.09× FP32**, `12/12` seeds pass).
  - **Non-Checkpointed `bs=8` (16k tokens/step) CUDA Graphs on 24 GB RTX 4090** — eliminating warmup pool leaks and duplicate refiner pools lets **all 5 non-checkpointed `theta-3B` variants** capture and run CUDA-graphed at `bs=8` (**`496.5 ms/win` `fp8-v5-sm89`, `500.9 ms/win` `int8-v5`, `502.1 ms/win` `nvfp4-v5-native` in `14.80 GiB`** — **1.34× faster** than v4's best graphed `bs=8`!).
- **Up to 2.90× faster decode, 3.53× faster 7-net 10-step refinement (16.89× vs FP32), and 6.06× faster latent optimization vs BF16 on RTX 4090** — `theta-kernels` v4 combines single-Function fused block autograd (`~490 → 14` nodes on `theta-3B`), fused `c_attn → QK-RMSNorm`, pure-Triton SageAttention v4, overflow-proof SM 8.9 FP8→FP16-accum & Group-128 FP8 MLP kernels, non-atomic L2-resident Split-K GEMMs, and **full-step CUDA graphs** (`GraphedThetaRefiner` & `GraphedLatentOptStep`).
- **4-bit checkpoints (`NVFP4` & `W4A16-AutoRound`) are now fast at runtime — even without Blackwell** — `load_theta_pipeline(..., native_nvfp4=True)` keeps NVFP4 weights compressed on load (`1.7–5.5 s`, `2.2 GB` VRAM) and runs bit-exact inline-PTX NVFP4 emulation on Ada, Ampere, and Turing (**2.71× decode / 3.42× 7-net refine / 4.97× latent-opt** on 4090); 1-pass signed W4A8 makes `w4a16-autoround` the **fastest end-to-end latent-opt variant on RTX 4090 (`6.06×` BF16, `5.18 ms/step`)**.
- **Massive VRAM reductions across every GPU generation** — zero-`W^T` adjoint quantized backward, `qkv`-free QK-RMSNorm backward, 1-byte FP8/INT8 MLP activation storage, and CUDA-graph-compatible activation checkpointing fit `theta-3B` latent opt in **`1.34 GiB`** (`nvfp4-lowmem`), `bs=2` 10-step refinement in **`2.21 GiB`** (12 GB RTX 3080 Ti) / **`3.76–4.80 GiB`** (full model), and `bs=8` (16k tokens/step) in **`5.14 GiB`** graphed / **`14.54 GiB`** eager `nvfp4` on 24 GB 4090 (where BF16 OOMs `>23.5 GiB`).
- **Ampere & Turing acceleration** — **1.86–1.97× decode / 1.72–1.81× refine** on Ampere (RTX 3090 Ti / 3080 Ti) across INT8, W4A16, and NVFP4; **1.75–1.85× vs FP16** on 11 GB Turing (RTX 2080 Ti), where FP32/BF16 OOM.
- **Fixes eager TorchAO INT8 gradient collapse** — stock eager `TorchAO` INT8 collapses 10-step refinement (`60.5% → 19.0%` on `theta-3B`) and fails `0/9` latent-opt seeds; `theta-kernels` restores gradient cosine to **`0.9997`** and converges **`18/18` latent-opt seeds across all 6 v4 variants** (all beating BF16's median step count!).
- **Strict zero-leakage calibration** — calibrated on a SHA-256-verified 128-window corpus spanning 26 open-weight models with hard `check_no_eval_leakage(...)` enforcement against Weight Space Labs' held-out evaluation suite.

---

## Released Hugging Face Checkpoints

Browse all 15 checkpoints in the **[Quantized Theta Hugging Face Collection](https://huggingface.co/collections/dansolombrino/quantized-theta-weight-space-labs-6b1a7919048db0f43fa57699)**. Every checkpoint is published under the MIT license (preserving upstream `Copyright (c) 2026 WeightSpace Labs`) and verified end-to-end with unmodified `WeightSpacePipeline.from_pretrained(...)`:

| Backbone | Official FP32 | `bf16` (2.0×) | `fp8` (Block-128×128) | `int8-w8a8` (SmoothQuant + TorchAO) | `w4a16-autoround` (INT4 g128) | `nvfp4` (E2M1 Block-16) |
|---|---:|---|---|---|---|---|
| **`theta-3B`** (3.27B) | 13.07 GB | [`theta-3B-bf16`](https://huggingface.co/dansolombrino/theta-3B-bf16) (6.53 GB) | [`theta-3B-fp8`](https://huggingface.co/dansolombrino/theta-3B-fp8) (3.36 GB, **3.88×**) | [`theta-3B-int8-w8a8`](https://huggingface.co/dansolombrino/theta-3B-int8-w8a8) (3.37 GB, **3.88×**) | [`theta-3B-w4a16-autoround`](https://huggingface.co/dansolombrino/theta-3B-w4a16-autoround) (1.83 GB, **7.15×**) | [`theta-3B-nvfp4`](https://huggingface.co/dansolombrino/theta-3B-nvfp4) (1.98 GB, **6.61×**) |
| **`theta-1B`** (942M) | 3.77 GB | [`theta-1B-bf16`](https://huggingface.co/dansolombrino/theta-1B-bf16) (1.89 GB) | [`theta-1B-fp8`](https://huggingface.co/dansolombrino/theta-1B-fp8) (0.98 GB, **3.85×**) | [`theta-1B-int8-w8a8`](https://huggingface.co/dansolombrino/theta-1B-int8-w8a8) (0.98 GB, **3.84×**) | [`theta-1B-w4a16-autoround`](https://huggingface.co/dansolombrino/theta-1B-w4a16-autoround) (0.54 GB, **6.98×**) | [`theta-1B-nvfp4`](https://huggingface.co/dansolombrino/theta-1B-nvfp4) (0.58 GB, **6.47×**) |
| **`theta-200M`** (216M) | 0.86 GB | [`theta-200M-bf16`](https://huggingface.co/dansolombrino/theta-200M-bf16) (0.43 GB) | [`theta-200M-fp8`](https://huggingface.co/dansolombrino/theta-200M-fp8) (0.23 GB, **3.74×**) | [`theta-200M-int8-w8a8`](https://huggingface.co/dansolombrino/theta-200M-int8-w8a8) (0.23 GB, **3.73×**) | [`theta-200M-w4a16-autoround`](https://huggingface.co/dansolombrino/theta-200M-w4a16-autoround) (0.13 GB, **6.47×**) | [`theta-200M-nvfp4`](https://huggingface.co/dansolombrino/theta-200M-nvfp4) (0.14 GB, **6.05×**) |

> **Which checkpoint should I pick (with `theta-kernels` v5)?**
> - **Best fidelity + peak speed across Ada, Ampere & Turing:** `int8-w8a8` (**`60.28%` 7-net Vision avg (`-0.11 pp` vs BF16)**, **5.68×** latent opt, `bs=8` CUDA graphs at `500.9 ms/win` on 4090; **1.97× / 1.81×** on 3090 Ti; **1.85× / 1.69× vs FP16** on 2080 Ti).
> - **Fastest `bs=2`/`bs=8` refinement + zero-`W^T` 8-bit VRAM (Ada / Hopper / Blackwell):** `fp8` (`496.0 ms/win` `bs=2` / **`496.5 ms/win` `bs=8` CUDA-graphed**, **5.70×** latent-opt; add `low_memory=True` for lossless zero-`W^T` backward).
> - **Smallest footprint + fast 4-bit runtime (Ada, Ampere, Turing, Blackwell):** `nvfp4` (6.61× smaller, **`60.00%` 7-net Vision avg / GPT-2 NLL `6.48`**, fastest 7-net wall time `537.0 s`, `bs=8` CUDA graphs in `14.80 GiB` at `502.1 ms/win`, `1.55 GiB` lowmem `lopt126`) or `w4a16-autoround` (7.15× smaller, **sub-5 ms `4.94 ms/step` / 6.35× BF16 / 7.09× FP32** end-to-end latent-opt on 4090).
> - **Zero extra dependencies:** `bf16` (2.0× smaller, ~4× faster than official FP32 with `wsl-theta` alone).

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

### 2. Accelerated Inference, Quantized Backward & Full-Step CUDA Graphs (`theta-kernels` v5)

```bash
pip install "theta-kernels @ git+https://github.com/dansolombrino/theta-quant.git"
```

```python
from theta_kernels import accelerate_theta, load_theta_pipeline

# Option A: INT8 W8A8 (fastest encode/decode/refine across Ada, Ampere & Turing)
pipe = load_theta_pipeline("dansolombrino/theta-3B-int8-w8a8", device="cuda")
pipe = accelerate_theta(pipe, mode="int8", backward_mode="int8", fuse_ops=True, attention_mode="sage")

# Option B: FP8 low-memory (zero-W^T adjoint backward, -1.5 GiB VRAM, 60.24% 7-net vision avg)
pipe = load_theta_pipeline("dansolombrino/theta-3B-fp8", device="cuda")
pipe = accelerate_theta(
    pipe,
    mode="fp8",
    backward_mode="fp8",
    fuse_ops=True,
    fp8_repack_per_channel=True,
    fp8_sm89_f16_accum=True,
    attention_mode="sage",
    low_memory=True,
)

# Option C: Native NVFP4 (loads compressed in ~2-5 s, runs fast on Ada/Ampere/Turing via inline PTX)
pipe = load_theta_pipeline("dansolombrino/theta-3B-nvfp4", device="cuda", native_nvfp4=True)
pipe = accelerate_theta(pipe, mode="w4a8", backward_mode="w4a8", fuse_ops=True, attention_mode="sage")

# Option D: AutoRound W4A16 with 1-pass signed W4A8 (6.06x end-to-end latent opt on RTX 4090)
pipe = load_theta_pipeline("dansolombrino/theta-3B-w4a16-autoround", device="cuda")
pipe = accelerate_theta(pipe, mode="w4a8", backward_mode="w4a8", fuse_ops=True, attention_mode="sage")

# Optional: add activation_checkpointing=True to fit bs=8 3B refinement in 5.14 GiB!
```

For repeated refinement loops, `make_graphed_refiner(pipe.model, z_example, pos, signals, lr=0.05)` captures the entire `decode → fused rel-MSE loss → quantized backward → fused Adam` step into a single reusable CUDA Graph.

---

## Why Theta Needs Custom Quantized Forward + Backward Kernels

Unlike autoregressive LLM decoding (`M = 1` token per step, memory-bandwidth bound), Theta operates on full 2,048-token bidirectional weight windows (`M = B × 2048`, arithmetic intensity ≈ 1,120 FLOPs/byte) — while latent optimization (`SmallCNN`, 126 active tokens, `bs=1`) runs in the small-`M` regime:

- **Large-`M` windows (`encode` / `decode` / `refine`) are compute-bound:** Real speedups require W8A8 Tensor-Core GEMMs (`INT8` / `FP8`) and 1-pass register/scratch unpacking (`W4A8` / native `NVFP4`) paired with fused Triton epilogues (`c_attn → QK-RMSNorm`, Group-128 FP8 MLP, SageAttention v4) that eliminate `[B, T, 3C]` and `[B, T, 4C]` HBM round-trips.
- **Refinement & latent optimization spend ~60–75% of wall time in `backward()`** (`dX = dY @ W` through the frozen decoder; `dW` is never computed). Quantized Tensor-Core backward (`int8` / `fp8` / `w4a8` + zero-`W^T` adjoint) paired with single-Function block autograd (`~490 → 14` nodes) and full-step CUDA graphs cuts refinement and latent-opt latency by **2.7–6.1× vs BF16** while preserving gradient cosine at **`> 0.999`**.
- **Small-`M` latent optimization (`M ≤ 256`) is bandwidth- and launch-bound:** Non-atomic L2-resident Split-K GEMMs (pushing RTX 4090 small-`M` FP8 HBM bandwidth from `521 → 836 GB/s`), inline-PTX NVFP4 decode, and full-step `GraphedLatentOptStep` unlock **5–6×** speedups on `theta-3B` and **12–19.5×** on `theta-1B` / `theta-200M`.

> **Deep Dive:** See [`docs/QUANTIZED_BACKWARD_AND_REFINEMENT.md`](docs/QUANTIZED_BACKWARD_AND_REFINEMENT.md) for the full v1 → v2 → v3 → v4 → v5 kernel evolution, roofline analysis, VRAM breakdown, and every cross-GPU benchmark table.

---

## Benchmarks (`theta-kernels` v5 & v4)

### 0. `theta-kernels` v5 Highlights (RTX 4090, `torch 2.14.1+cu126`, `triton 3.8.0`)

Raw JSONs: [`v5-rtx4090-all-backbones.json`](benchmarks/rtx4090/v5-rtx4090-all-backbones.json), [`v5-rtx4090-bs8-memory.json`](benchmarks/rtx4090/v5-rtx4090-bs8-memory.json), [`benchmarks/recon/theta-3B-*-v5-*.json`](benchmarks/recon/), [`benchmarks/latent_opt/theta-3B-*-v5-*.json`](benchmarks/latent_opt/).

**Apples-to-apples `theta-3B` (`bs=2`, `T=2048`, identical `torch 2.14.1 / triton 3.8.0` environment):**

| Variant (`theta-3B`) | v4 `dec_g` → **v5 `dec_g`** | v4 `ref10` → **v5 `ref10`** (Speedup) | `bs=8` Graphed `ref10` (VRAM) | 7-Net Vision (Step 0 → 10, ΔBF16) | 3-Seed `SmallCNN` `lopt` (Med Steps · ms/step) |
|---|---:|---:|---:|---:|---:|
| **`fp8-v5-sm89`** | `25.97 →` **`20.92 ms`** (`1.24×`) | `661.2 →` **`496.0 ms`** (**`1.33×`**) | **`496.5 ms`** (`17.54 GiB`, v4 OOM) | `55.13% → 60.00%` (`-0.39 pp`) | `4,100` · **`5.50 ms`** (**`5.71×`** BF16) |
| **`fp8-v5-lowmem`** | `25.99 →` **`20.91 ms`** (`1.24×`) | `675.7 →` **`566.7 ms`** (**`1.19×`**) | **`569.8 ms`** (`15.69 GiB`, v4 OOM) | — | — |
| **`int8-v5`** | `20.08 →` **`19.37 ms`** (`1.04×`) | `536.8 →` **`502.0 ms`** (**`1.07×`**) | **`500.9 ms`** (`17.18 GiB`, v4 OOM) | `54.95% →` **`60.28%`** (**`-0.11 pp`**) | `4,100` · **`5.52 ms`** (**`5.69×`** BF16) |
| **`w4a16-v5-w4a8`** | `21.16 →` **`20.16 ms`** (`1.05×`) | `555.7 →` **`519.6 ms`** (**`1.07×`**) | — | — | `4,290` · **`4.94 ms`** (**`6.35×`** BF16) |
| **`nvfp4-v5-native`** | `21.36 → 22.18 ms` *(3× lower err)* | `564.6 →` **`523.5 ms`** (**`1.08×`**) | **`502.1 ms`** (**`14.80 GiB`**, v4 OOM) | `53.69% →` **`60.00%`** (**`+0.27 pp` vs v4**) | **`3,910`** *(mean `4,113`, -660 vs v4)* · `6.60 ms` |

*(Note: `v4-rtx4090-all-backbones.json` below was collected earlier on `torch 2.11 / triton 3.6`; the table above compares true `v4` vs `v5` head-to-head on identical `torch 2.14.1 / triton 3.8.0`.)*

---

### 1. Multi-Backbone RTX 4090 (`SM 8.9`, `batch_size=2`, Graphed — v4 Cross-GPU Baseline)

Raw JSON: [`benchmarks/rtx4090/v4-rtx4090-all-backbones.json`](benchmarks/rtx4090/v4-rtx4090-all-backbones.json) (`ref10` via `GraphedThetaRefiner`; `lopt126` at `bs=1` with encoder offloaded).

| Backbone | Variant (v4) | Encode `g` (ms/win) ↓ | Decode `g` (ms/win) ↓ | 10-Step Refine `g` (ms/win) ↓ | Refine VRAM ↓ | Refine Grad Cos ↑ | `lopt126` `g` (ms/step) ↓ | `lopt126` VRAM ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`theta-3B`** | `bf16` | 46.66 (1.00×) | 48.26 (1.00×) | 1,206.8 (1.00×) | 11.64 GiB | 1.00000 | 24.36 (1.00×) | 3.29 GiB |
| **`theta-3B`** | **`int8-v4`** | **16.36 (2.85×)** | **16.64 (2.90×)** | **451.7 (2.67×)** | 7.50 GiB | **0.99967** | **5.34 (4.56×)** | 3.33 GiB |
| **`theta-3B`** | **`int8-v4-ckpt`** | **16.41 (2.84×)** | **16.69 (2.89×)** | 655.6 (1.84×) | **3.76 GiB** | 0.98325 | 7.43 (3.28×) | **1.78 GiB** |
| **`theta-3B`** | **`fp8-v4-sm89`** | **18.64 (2.50×)** | **19.25 (2.51×)** | **523.6 (2.30×)** | 7.53 GiB | **0.99978** | **5.30 (4.60×)** | 3.33 GiB |
| **`theta-3B`** | **`fp8-v4-lowmem`** *(zero-`W^T`)* | **18.76 (2.49×)** | **19.17 (2.52×)** | **586.8 (2.06×)** | **6.06 GiB** | **0.99981** | **5.25 (4.64×)** | **1.85 GiB** |
| **`theta-3B`** | **`w4a16-v4-w4a8`** *(1-pass signed)* | **17.46 (2.67×)** | **17.56 (2.75×)** | **469.3 (2.57×)** | **4.70 GiB** | 0.99782 | **4.68 (5.21×)** | **2.08 GiB** |
| **`theta-3B`** | **`nvfp4-v4-native`** | **17.44 (2.68×)** | **17.78 (2.71×)** | **478.6 (2.52×)** | **4.80 GiB** | **0.99918** | **5.81 (4.19×)** | 2.17 GiB |
| **`theta-3B`** | **`nvfp4-v4-lowmem`** *(zero-`W^T`)* | **17.66 (2.64×)** | **17.84 (2.71×)** | **478.3 (2.52×)** | **4.80 GiB** | **0.99918** | **6.90 (3.53×)** | **1.34 GiB** |
| **`theta-1B`** | `bf16` | 14.65 (1.00×) | 15.58 (1.00×) | 411.5 (1.00×) | 5.03 GiB | 1.00000 | 29.04 (1.00×) | 1.13 GiB |
| **`theta-1B`** | **`int8-v4`** | **5.83 (2.51×)** | **5.96 (2.61×)** | **178.2 (2.31×)** | 3.10 GiB | **0.99800** | **2.31 (12.57×)** | 1.12 GiB |
| **`theta-1B`** | **`fp8-v4-sm89`** / **`lowmem`** | **6.85 / 6.79** | **7.03 / 7.10** | **204.6 / 217.9** | **3.10 / 2.67 GiB** | **0.99860** | **2.27 (12.79×)** | **0.69 GiB** |
| **`theta-1B`** | **`w4a16-v4-w4a8`** | **5.99 (2.45×)** | **6.15 (2.53×)** | **183.2 (2.25×)** | **2.28 GiB** | 0.96470 | **2.53 (11.48×)** | 0.75 GiB |
| **`theta-1B`** | **`nvfp4-v4-native`** / **`lowmem`** | **6.03 (2.43×)** | **6.02 (2.59×)** | **186.0 (2.21×)** | **2.31 GiB** | **0.99626** | **2.88 / 3.38** | **0.78 / 0.54 GiB** |
| **`theta-200M`** | `bf16` | 3.71 (1.00×) | 3.99 (1.00×) | 103.2 (1.00×) | 1.62 GiB | 1.00000 | 14.64 (1.00×) | 0.37 GiB |
| **`theta-200M`** | **`int8-v4`** | **1.47 (2.52×)** | **1.49 (2.68×)** | **49.7 (2.08×)** | 1.04 GiB | **0.99975** | **0.89 (16.45×)** | 0.39 GiB |
| **`theta-200M`** | **`fp8-v4-lowmem`** *(zero-`W^T`)* | **1.61 (2.30×)** | **1.69 (2.36×)** | **56.8 (1.82×)** | **0.96 GiB** | **0.99964** | **0.87 (16.83×)** | **0.30 GiB** |
| **`theta-200M`** | **`w4a16-v4-w4a8`** | **1.60 (2.32×)** | **1.57 (2.54×)** | **50.6 (2.04×)** | **0.86 GiB** | 0.99677 | **0.95 (15.41×)** | 0.31 GiB |
| **`theta-200M`** | **`nvfp4-v4-native`** / **`lowmem`** | **1.61 (2.30×)** | **1.56 (2.56×)** | **51.3 (2.01×)** | **0.86 GiB** | **0.99913** | **1.03 / 1.13** | **0.31 / 0.25 GiB** |

**High-batch `bs=8` memory proof (`theta-3B`, 16,384 tokens/step, full model resident on 24 GB RTX 4090, [`v4-rtx4090-bs8-memory.json`](benchmarks/rtx4090/v4-rtx4090-bs8-memory.json)):**
- `bf16`: **OOM (`>23.52 GiB`)**
- `nvfp4-v4-native` (eager, no checkpointing): **`473.5 ms/win`** in **`14.54 GiB`**
- `int8-v4` / `fp8-v4-lowmem` (eager): **`466.8 / 604.1 ms/win`** in **`17.13 / 15.43 GiB`**
- `int8-v4-ckpt` / `fp8-v4-ckpt` (graphed `GraphedThetaRefiner` + checkpointing): **`665.7 / 800.9 ms/win`** in **`5.15 / 5.14 GiB`** (**>4.5× VRAM reduction vs BF16**)

### 2. Ampere (`SM 8.6`) & Turing (`SM 7.5`) Fleet Results (`theta-3B`, `batch_size=2`)

| GPU (Arch) | Variant (v4) | Decode `g` (ms/win) ↓ | 10-Step Refine (ms/win) ↓ | Speedup (Dec / Ref) ↑ | Refine VRAM ↓ | Refine Grad Cos ↑ | `lopt126` `g` (ms/step) ↓ |
|---|---|---:|---:|---:|---:|---:|---:|
| **RTX 3090 Ti** (24 GB, SM 8.6) | **`int8-v4`** | **33.78** | **858.4** | **1.97× / 1.81×** *(vs BF16)* | 7.50 GiB | **0.99971** | **7.38 (4.14×)** |
| **RTX 3090 Ti** (24 GB, SM 8.6) | **`w4a16-v4-w4a8`** | **35.41** | **895.7** | **1.87× / 1.74×** *(vs BF16)* | **4.70 GiB** | 0.99788 | **9.14 (3.34×)** |
| **RTX 3090 Ti** (24 GB, SM 8.6) | **`nvfp4-v4-native`** | **35.66** | **902.9** | **1.86× / 1.72×** *(vs BF16)* | **4.81 GiB** | **0.99923** | **12.11** *(2.17 GiB)* |
| **RTX 3080 Ti** (12 GB, enc offload) | **`int8-v4`** | **39.18** | **993.0** | **1.94× / 1.76×** *(vs BF16)* | 5.96 GiB | **0.99970** | **8.12 (3.67×)** |
| **RTX 3080 Ti** (12 GB, enc offload) | **`w4a16` / `nvfp4-v4`** | — | **1,037 / 1,054** | **1.69× / 1.66×** *(ref vs BF16)* | **3.85 / 3.91 GiB** | **0.9979 / 0.9992** | — |
| **RTX 3080 Ti** (12 GB, enc offload) | **`int8-v4-ckpt`** | — | **1,482.9** | **1.18×** *(ref vs BF16)* | **2.21 GiB** | — | — |
| **RTX 2080 Ti** (11 GB, SM 7.5, FP16) | **`int8-v4`** | **1.84×** | **1.69×** | **1.84× / 1.69×** *(vs FP16; BF16 OOM)* | — | **0.99893** | **1.51×** |
| **RTX 2080 Ti** (11 GB, SM 7.5, FP16) | **`w4a16-v4-w4a8`** | **1.78×** | **1.55×** | **1.78× / 1.55×** *(vs FP16)* | **3.81 GiB** | — | — |
| **RTX 2080 Ti** (11 GB, SM 7.5, FP16) | **`nvfp4-v4-native`** | **1.75×** | **1.43×** | **1.75× / 1.43×** *(vs FP16)* | **3.86 GiB** | **0.99824** | *(1.34 GiB)* |

On RTX 3090 Ti, `theta-1B` reaches `2.21×` decode / `10.05×` `lopt126` (`int8-v4`) and `theta-200M` reaches `2.33×` decode / **`19.49×` `lopt126` (`1.10 ms`)**. Full JSONs: [`rtx3090ti`](benchmarks/rtx3090ti/v4-rtx3090ti-all-backbones.json), [`rtx3080ti`](benchmarks/rtx3080ti/v4-rtx3080ti-theta3b.json), [`rtx2080ti`](benchmarks/rtx2080ti/v4-rtx2080ti-turing.json).

### 3. End-to-End 7-Network 10-Step Refinement Under True Quantized Backward (`theta-3B`, RTX 4090, Blog §5.2–§5.3)

Evaluated end-to-end across all 7 official held-out networks (`eval/reconstruction.py`, `bs=4`, `GraphedThetaRefiner`; raw JSONs in [`benchmarks/recon/`](benchmarks/recon/)):

| Variant | 6-Net Vision Avg (Step 0 → 10) ↑ | Δ vs BF16 | GPT-2 LM1B NLL (Step 10) ↓ | Total 7-Net Refine Time ↓ | Refine Speedup vs BF16 / FP32 ↑ |
|---|---:|---:|---:|---:|---:|
| `fp32` (baseline) | 54.94% → **60.51%** | +0.12 pp | **6.45** | 2,207.1 s | 0.21× / 1.00× |
| `bf16` (baseline) | 55.24% → **60.39%** | — | **6.47** | 460.9 s | 1.00× / 4.79× |
| `int8-w8a8` (eager TorchAO) | 55.20% → 18.96% *(bwd collapse)* | -41.43 pp | 16.77 | — | — |
| **`int8-v4`** *(true `int8-bwd`)* | **54.88% → 60.19%** | **-0.20 pp** | **6.49** | **130.7 s** | **3.53× / 16.89×** |
| **`fp8-v4-sm89`** *(G128 MLP, `fp8-bwd`)* | **54.40% → 60.23%** | **-0.16 pp** | **6.50** | **151.9 s** | **3.03× / 14.53×** |
| **`fp8-v4-lowmem`** *(zero-`W^T`, `fp8-bwd`)* | **54.40% → 60.24%** | **-0.15 pp** | **6.54** | **167.8 s** | **2.75× / 13.15×** |
| **`w4a16-v4-w4a8`** *(signed 4-bit)* | 54.30% → **59.55%** | -0.84 pp | **6.50** | **133.1 s** | **3.46× / 16.58×** |
| **`nvfp4-v4-native`** *(native PTX NVFP4)* | 53.43% → **59.73%** | **-0.66 pp** | **6.48** | **134.7 s** | **3.42× / 16.39×** |

### 4. End-to-End 3-Seed CIFAR-10 `SmallCNN` Latent Optimization (`theta-3B`, Blog §5.4)

Full-step `GraphedLatentOptStep` across 3,000–5,000+ consecutive quantized backward steps (`target=66.0%`, seeds `2001/2002/2003`; raw JSONs in [`benchmarks/latent_opt/`](benchmarks/latent_opt/)). **18/18 seeds converge across all 6 v4 variants on RTX 4090 — and all 6 beat BF16's `4,320` median step count:**

| Variant (GPU) | Seeds Reached | Median Steps (`2001 / 2002 / 2003`) ↓ | End-to-End `ms/step` ↓ | Speedup vs BF16 ↑ | Peak VRAM (incl. CIFAR-10) ↓ |
|---|---:|---|---:|---:|---:|
| `bf16` baseline (RTX 4090) | 3/3 | `4,320` (`4490 / 3700 / 4320`) | 31.39 | 1.00× | 7.06 GiB |
| `int8-w8a8` eager TorchAO (RTX 4090) | **0/3** *(fails)* | `>10,000` | 97.78 | — | 4.03 GiB |
| **`w4a16-v4-w4a8`** (RTX 4090) | **3/3** | **`3,940`** (`3900 / 3940 / 5530`) | **5.18** | **6.06×** | **2.81 GiB** |
| **`fp8-v4-lowmem`** *(zero-`W^T`)* (RTX 4090) | **3/3** | **`4,170`** (`4170 / 3900 / 5440`) | **5.62** | **5.59×** | **2.63 GiB** |
| **`int8-v4`** (RTX 4090) | **3/3** | **`3,940`** (`3840 / 3940 / 4780`) | **5.67** | **5.54×** | 5.60 GiB |
| **`fp8-v4-sm89`** (RTX 4090) | **3/3** | **`4,210`** (`4310 / 3700 / 4210`) | **5.67** | **5.53×** | 4.11 GiB |
| **`nvfp4-v4-native`** (RTX 4090) | **3/3** | **`4,040`** (`3750 / 4040 / 6530`) | **6.32** | **4.97×** | 3.76 GiB |
| **`nvfp4-v4-lowmem`** *(zero-`W^T`)* (RTX 4090) | **3/3** | **`4,150`** (`3830 / 4150 / 4420`) | **7.44** | **4.22×** | **2.92 GiB** |
| **`w4a16-v4-w4a8`** (RTX 3090 SM 8.6) | **3/3** | `4,730` (`4730 / 4030 / 5000`) | **11.94** | — | **2.81 GiB** |
| **`nvfp4-v4-native`** (RTX 3090 SM 8.6) | **3/3** | **`4,080`** (`4080 / 3840 / 5180`) | **13.86** | — | **2.91 GiB** |

Ampere RTX 3090 3-seed proofs also reach **3/3 seeds** on `theta-1B` (`nvfp4-v4-native` `5.45 ms/step`, `w4a16-v4-w4a8` `5.58 ms/step`) and `theta-200M` (both `2.03 ms/step`). See [`docs/QUANTIZED_BACKWARD_AND_REFINEMENT.md`](docs/QUANTIZED_BACKWARD_AND_REFINEMENT.md) for the complete 15/15 baseline tables across all 3 backbones.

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

# 5. Run the test suite (257 unit, kernel parity & integration tests)
pytest -q tests/
```

---

## Repository Structure

```
theta-quant/
├── theta_kernels/       # Pip-installable v4 fused Triton + Tensor-Core + CUDA-graph package
│   ├── accelerate.py    # accelerate_theta, GraphedThetaEncoder/Decoder/Refiner, activation checkpointing
│   ├── linear.py        # FastInt8W8A8Linear, FastFp8W8A8Linear, FastW4A8Linear, load_theta_pipeline
│   ├── triton_ops.py    # v1 base Triton quantization & QK-RMSNorm kernels
│   ├── fast_ops.py      # v2 fused INT8/FP8/W4A8 GEMMs, block fusions & SageAttention
│   ├── v3_ops.py        # v3 zero-W^T adjoints, qkv-free QK-RMSNorm, FP8 fc_out, signed W4A8
│   ├── v4_ops.py        # v4 c_attn fusion, G128 FP8 MLP, native PTX NVFP4, L2 Split-K, fused Adam
│   └── bench.py         # Multi-workload CUDA-event microbenchmark harness
├── calibration/         # Leak-free weight-space calibration corpus builder & verifier
├── quantize/            # BF16, FineGrainedFP8, SmoothQuant+TorchAO INT8, AutoRound W4A16 & NVFP4 exporters
├── eval/                # Official Blog §5.2–§5.4 7-network recon & GraphedLatentOptStep SmallCNN suite
├── cards/               # HF model card generator & Hub publisher
├── benchmarks/          # Verified RTX 4090 (SM89), 3090 Ti/3080 Ti (SM86) & 2080 Ti (SM75) v1–v4 JSONs
├── docs/                # Technical deep dives (quantized backward & latent refinement analysis)
├── tests/               # 257 unit, PTX compile, live GPU parity & end-to-end integration tests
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
