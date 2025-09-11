# EfficientViT-PTQ (ADE20K)

Post-Training Quantization (PTQ) pipeline for **EfficientViT segmentation** models on **ADE20K**. This repo provides:

* **FP32 baseline evaluation**
* **PTQ simulation** (weight-only / activation-only / W+A) with fine‑grained control of *stages, include/exclude patterns, head/stem gating*
* **INT8 checkpoint builder** that mirrors the simulation path (keeps parity)
* **Saved-model evaluator** with robust ADE20K label handling (reduce‑zero/ignore)

The goal is to quantize **all linear attention blocks (stages 1–4)** to INT8 for hardware acceleration, while keeping **stem/head** as FP32 or INT8 depending on accuracy constraints.

---

## Table of Contents

* [Environment](#environment)
* [Data: ADE20K](#data-ade20k)
* [Scripts](#scripts)
* [Quick Start](#quick-start)

  * [1) FP32 Baseline](#1-fp32-baseline)
  * [2) PTQ Simulation Recipes](#2-ptq-simulation-recipes)
  * [3) Build & Save an INT8 Checkpoint](#3-build--save-an-int8-checkpoint)
  * [4) Evaluate a Saved INT8 Checkpoint](#4-evaluate-a-saved-int8-checkpoint)
* [Flag Cheatsheet](#flag-cheatsheet)
* [Design Notes](#design-notes)
* [Troubleshooting](#troubleshooting)
* [Reference Results (ADE20K Val)](#reference-results-ade20k-val)
* [License](#license)

---

## Environment

```bash
conda create -n efficientvit-ptq python=3.10 -y
conda activate efficientvit-ptq
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install numpy pillow tqdm
# plus whatever EfficientViT requires (already vendored under third_party/)
```

> CUDA/driver versions may vary. Use the appropriate PyTorch build for your system.

---

## Data: ADE20K

Folder layout (val split):

```
ADEChallengeData2016/
  images/
    validation/
      ADE_val_00000001.jpg
      ...
  annotations/
    validation/
      ADE_val_00000001.png
      ...
```

Create a **calibration list** (2000 images; adjust as needed):

```bash
ls data/ADEChallengeData2016/images/validation/*.jpg | head -n 2000 \
  > data/calib_ade20k_512.txt
```

---

## Scripts

* `scripts/ptq_eval_trio.py` — **main simulator**. Runs FP32 or simulated INT8 with rich filtering:

  * stage subset (`--sim-stages`), head/stem gating (`--quant-head`, `--quant-stem01`)
  * include/exclude pattern matching (e.g., `context_module.main.qkv`, `.main.depth_conv.conv`)
  * weight/activation bitwidth & mode (per‑channel/per‑tensor)
  * optional equalization/centering flags (no‑op by default)

* `scripts/ptq_build_int8.py` — **builder**. Wraps the same Conv2d modules with weight/activation fake‑quant as simulation and saves **`state_dict` + `meta`** for perfect reproduction.

* `scripts/ptq_eval_int8_saved.py` — **saved‑model evaluator**. Loads the INT8‑wrapped state dict and evaluates on ADE20K with robust mask handling (`reduce_zero_label` + ignore).

> All three use *identical preprocessing* (resize to 512, ImageNet norm) for parity.

---

## Quick Start

### 1) FP32 Baseline

```bash
python scripts/ptq_eval_trio.py \
  --model b2 \
  --ckpt weights/efficientvit_seg_b2_ade20k.clean.pt \
  --ade20k-root data/ADEChallengeData2016 \
  --limit 20000 --img-size 512 --batch-size 8 --gpu 0 \
  --simulate-int8 0 \
  --bn-fold 0 \
  --norm imagenet --decode np \
  --ignore-label 255 --reduce-zero-label 1 \
  --verbose
```

Expected ballpark (val): **mIoU ≈ 44.9%, pixAcc ≈ 80.4%**

---

### 2) PTQ Simulation Recipes

> Notation: *DW = depthwise conv*, *Inv = inverted conv*, *qkv/proj = attention QKV/projection convs*.

#### 2‑A) Linear Attention **only** (stages 1–4)

**W‑only**

```bash
python scripts/ptq_eval_trio.py \
  --model b2 --ckpt weights/efficientvit_seg_b2_ade20k.clean.pt \
  --ade20k-root data/ADEChallengeData2016 \
  --limit 20000 --img-size 512 --batch-size 8 --gpu 0 \
  --simulate-int8 1 --sim-w 1 --sim-a 0 \
  --sim-stages "1,2,3,4" --quant-head 0 --quant-stem01 0 \
  --sim-w-per-tensor 0 --sim-w-bits 8 \
  --sim-include "context_module.main.qkv,context_module.main.proj" \
  --sim-exclude "" --bn-fold 0 \
  --norm imagenet --decode np --ignore-label 255 --reduce-zero-label 1 --verbose
```

**A‑only** (with calibration)

```bash
python scripts/ptq_eval_trio.py \
  --model b2 --ckpt weights/efficientvit_seg_b2_ade20k.clean.pt \
  --ade20k-root data/ADEChallengeData2016 \
  --limit 20000 --img-size 512 --batch-size 8 --gpu 0 \
  --simulate-int8 1 --sim-w 0 --sim-a 1 \
  --sim-stages "1,2,3,4" --quant-head 0 --quant-stem01 0 \
  --sim-a-per-tensor 1 --sim-a-bits 8 \
  --sim-a-pt-spread 1e9 --sim-a-min-ch 16 \
  --sim-include "context_module.main.qkv,context_module.main.proj" \
  --bn-fold 0 --limit-calib 1600 --calib-list data/calib_ade20k_512.txt \
  --norm imagenet --decode np --ignore-label 255 --reduce-zero-label 1 --verbose
```

**W+A** (attention only)

```bash
python scripts/ptq_eval_trio.py ... \
  --simulate-int8 1 --sim-w 1 --sim-a 1 \
  --sim-include "context_module.main.qkv,context_module.main.proj"
```

> These are typically **stable** (≈ FP32 mIoU) on ADE20K.

#### 2‑B) Convs (DW / DW+Inv)

Start from **stages 3–4** (safe region), then expand.

**DW A‑only (stages 3–4)**

```bash
python scripts/ptq_eval_trio.py ... \
  --simulate-int8 1 --sim-w 0 --sim-a 1 \
  --sim-stages "3,4" --quant-head 1 --quant-stem01 0 \
  --sim-a-per-tensor 1 --sim-a-bits 8 \
  --sim-a-pt-spread 1e9 --sim-a-min-ch 16 \
  --sim-include ".main.depth_conv.conv" \
  --limit-calib 1600 --calib-list data/calib_ade20k_512.txt
```

**DW+Inv A‑only (stages 3–4)**

```bash
... --sim-include ".main.depth_conv.conv,.main.inverted_conv.conv"
```

> Expanding A‑only to stages **1–4 or 0–4** without proper skipping often **collapses accuracy**. Use `--sim-a-pt-spread` and start from deeper stages.

#### 2‑C) Attention (1–4) + Conv (3–4) **W+A**

```bash
python scripts/ptq_eval_trio.py ... \
  --simulate-int8 1 --sim-w 1 --sim-a 1 \
  --sim-stages "1,2,3,4" \
  --sim-include "context_module.main.qkv,context_module.main.proj,.main.depth_conv.conv,.main.inverted_conv.conv" \
  --limit-calib 1600 --calib-list data/calib_ade20k_512.txt
```

> This mirrors the configuration we ultimately **build** and save.

---

### 3) Build & Save an INT8 Checkpoint

The builder mirrors the sim path (same selection & calibration) and saves a state\_dict with a `meta` block for reproducibility.

```bash
python scripts/ptq_build_int8.py \
  --model b2 \
  --ckpt weights/efficientvit_seg_b2_ade20k.clean.pt \
  --ade20k-root data/ADEChallengeData2016 \
  --img-size 512 --batch-size 8 --gpu 0 \
  --stages "1,2,3,4" \
  --quant-head 0 --quant-stem01 0 \
  --include "context_module.main.qkv,context_module.main.proj,.main.depth_conv.conv,.main.inverted_conv.conv" \
  --exclude "" \
  --w-bits 8 --a-bits 8 \
  --w-per-tensor 0 --a-per-tensor 1 \
  --a-pt-spread 1e9 --a-min-ch 16 \
  --limit-calib 1600 --calib-list data/calib_ade20k_512.txt \
  --out checkpoints/quantized/ship_b2_int8_all_attn_all_conv.pt
```

> If you only want Conv(3–4) + Attention(1–4), set `--stages` accordingly and restrict `--include` patterns.

---

### 4) Evaluate a Saved INT8 Checkpoint

```bash
python scripts/ptq_eval_int8_saved.py \
  --model checkpoints/quantized/ship_b2_int8_all_attn_all_conv.pt \
  --arch efficientvit-seg-b2-ade20k \
  --ade20k-root data/ADEChallengeData2016 \
  --img-size 512 --batch-size 8 --limit 20000 \
  --device cuda \
  --norm imagenet --decode np \
  --ignore-label 255 --reduce-zero-label 1 \
  --calib-list data/calib_ade20k_512.txt --limit-calib 1600 \
  --verbose
```

> The evaluator matches `ptq_eval_trio.py` preprocessing and metrics (mIoU/pixAcc). It contains robust handling for `reduce_zero_label` and out‑of‑range labels to avoid histogram errors.

---

## Flag Cheatsheet

* **Stage / scope**

  * `--sim-stages "1,2,3,4"` — which backbone stages to quantize
  * `--quant-head {0,1}` — include decoder head
  * `--quant-stem01 {0,1}` — include input stem
  * `--sim-include` / `--sim-exclude` — string patterns to match module names

    * Attention: `context_module.main.qkv`, `context_module.main.proj`
    * Convs: `.main.depth_conv.conv` (DW), `.main.inverted_conv.conv` (Inv), `.main.point_conv.conv` (PW)

* **Quant settings**

  * Weight: `--sim-w {0,1}`, `--sim-w-bits 8`, `--sim-w-per-tensor {0,1}`
  * Activation: `--sim-a {0,1}`, `--sim-a-bits 8`, `--sim-a-per-tensor {0,1}`
  * Activation calibration: `--limit-calib 1600`, `--calib-list ...`
  * Skip heuristic (A‑only): `--sim-a-pt-spread 1e9`, `--sim-a-min-ch 16`

* **Optional** (wired; no‑op unless you implement them)

  * Equalization: `--eq-strength`, `--eq-cap`, `--eq-floor`
  * Centering: `--center-strength`
  * h‑swish gate aware calib: `--hs-aware`, `--hs-gate`

---

## Design Notes

* **Parity**: `ptq_build_int8.py` attaches the same wrappers/hooks as the sim path. The saved model should match sim within small tolerance (±0.2 mIoU), assuming identical flags.
* **Attention INT8**: EfficientViT attention is implemented with Conv2d ops (qkv/proj). These are stable to quantize (W/A) across stages 1–4.
* **Convs INT8**: Activation‑only across shallow stages can collapse accuracy without skip heuristics. Begin from stages 3–4 and expand gradually.
* **Head/Stem**: Often safe to keep FP32; you may quantize them if accuracy allows.

---

## Troubleshooting

* **`FileNotFoundError: No ADE20K (img,ann) pairs`**

  * Ensure `images/validation/*.jpg` and `annotations/validation/*.png` exist. Typos in split names are common.

* **`Cannot find b2 in the model zoo`**

  * Use `--model b2` for constructors and `--arch efficientvit-seg-b2-ade20k` when an explicit arch string is expected.

* **Saved‑model eval errors (histogram reshape, size mismatch)**

  * Fixed in `ptq_eval_int8_saved.py`: proper `reduce_zero_label` order and out‑of‑range masking in the confusion matrix.

* **Activation‑only across 1–4 / 0–4 collapses**

  * Use `--sim-a-pt-spread` and grow stages gradually; start with stages 3–4.

* **Sanity checks**

  * Simulator prints: *"target convs"*, *"fake‑quantized convs"*, *"activation fake‑quant hooks"* counts.
  * Saved‑model eval prints a quick scan of patched Conv2d forwards.

---

## Reference Results (ADE20K Val)

> Your numbers may vary slightly (±0.2 mIoU) by hardware/seed.

| Config (512, bs=8)              |             mIoU |  pixAcc | Notes                          |
| ------------------------------- | ---------------: | ------: | ------------------------------ |
| FP32 baseline                   |          \~44.88 | \~80.38 | `ptq_eval_trio.py` FP32        |
| Attention 1–4 **W‑only**        |          \~44.89 | \~80.38 | stable                         |
| Attention 1–4 **A‑only**        |          \~44.89 | \~80.37 | needs calib list               |
| Attention 1–4 **W+A**           |          \~44.89 | \~80.38 | stable                         |
| **DW A‑only** (stg 3–4)         |          \~44.80 | \~80.34 | safe start                     |
| **DW+Inv A‑only** (stg 3–4)     |          \~44.82 | \~80.34 | safe start                     |
| **DW+Inv A‑only** (stg 1–4)     | ↓ (can collapse) |       – | expand cautiously              |
| **Saved INT8** DW+Inv (stg 3–4) |           \~43.8 |  \~80.1 | built via builder; near‑parity |

---

## License

This project follows the original EfficientViT license for the vendored code under `third_party/efficientvit`. New PTQ scripts are provided under the same license as this repository (choose one and update here).

---

**Acknowledgements**

* EfficientViT authors for the model zoo and training code.
* ADE20K dataset creators.

> Issues or PRs welcome — please include the exact command, commit hash, and a short log excerpt (`[SIM] target convs ...`, `[DATA] calib ...`, `[TRIO-PTQ] ...`).
