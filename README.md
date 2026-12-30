# DS-Edit: Attribute Disentanglement and Semantic Steering for Image Editing

Official implementation of **DS-Edit** (*Disentangled Semantic Steering for Image Editing*), a training-free inference-time method that turns prompt-induced intermediate feature differences in a frozen diffusion/flow transformer (SD3.5 Medium) into spatially selective, attribute-disentangled steering updates.

## Overview

Text-guided image editing often requires changing one attribute of an object while preserving other overlapping attributes at the same spatial location. DS-Edit addresses the representation–editing gap at a shared DirectEdit inversion state through four components:

1. **Paired Readout & Spatial Localization (`depth_fields.py`)**: Measures intermediate feature and velocity shifts at matched inversion states to localize edit weights $m$ and blending masks $M$, combining token-level and regional feature directions.
2. **Cross-Context Target Anchor (`steering.py`)**: Reinforces the intended semantic shift using a shared unit target direction aggregated across diverse context pairs.
3. **Dynamic Protection Subspace & Orthogonal Decomposition (`verify.py`, `steering.py`)**: Uses MLLM-proposed candidate factors verified by CLIP against the source image to construct a layerwise orthonormal protection basis $Q_\ell$ via thin QR factorization, projecting the combined update onto $\mathrm{span}(Q_\ell)^\perp$.
4. **Spatially Adaptive Norm Recovery (`steering.py`)**: Restores update magnitude according to local response strength $m_i$ along the projected residual while preserving exact orthogonality ($u_i Q_\ell = 0$).

### PIE-Bench Quantitative Results (SD3.5 Medium)

| Method | Backbone | Struct. $\downarrow$ | PSNR $\uparrow$ | LPIPS $\downarrow$ | MSE $\downarrow$ | SSIM $\uparrow$ | Full CLIP $\uparrow$ | Edit CLIP $\uparrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| DirectEdit | SD3.5 | 14.65 | **31.82** | 31.36 | 21.64 | 92.28 | 25.64 | **22.67** |
| **DS-Edit (Ours)** | SD3.5 | **6.22** | 31.19 | **21.29** | **13.58** | **93.18** | **25.65** | 22.21 |

> Structural distance and LPIPS are scaled by $10^3$, MSE by $10^4$, and SSIM by $10^2$. Structure and CLIP metrics cover all 700 PIE-Bench images; background preservation metrics cover the 556 images with unedited regions.

---

## Repository Structure

```text
.
├── check.py               # Zero-GPU verification of CLIP decisions, anchors, basis ranks, and reference.csv
├── depth_fields.py        # Paired feature/velocity readout and spatial localization
├── steering.py            # Shared difference operator, anchor injection, QR projection, and norm recovery
├── generate.py            # Main PIE-Bench generation pipeline on frozen SD3.5 Medium
├── verify.py              # Fresh CLIP verification of MLLM-proposed protection candidates
├── score.py               # PIE-Bench structural, background, and CLIP evaluation
├── protocol.py            # Shared experiment configuration and protocol definitions
├── test_steering.py       # CPU tensor smoke test for basis ranks and layer-step steering calls
├── reference.csv          # Per-image evaluation scores for DS-Edit on PIE-Bench (700 cases)
├── inputs/                # Cached MLLM plans, verified attribute pairs, cross-context anchors, and prompts
├── diagnostics/           # Ablation audit, non-target attribute probe, sensitivity replay, and RMS traces
└── directedit/            # Retained SD3.5 subset of DirectEdit (inversion, MMDiT hooks, and evaluator)
```

This repository reproduces the full method on PIE-Bench using the cached per-image plans, verified prompt pairs, and general target anchors. It contains no image dataset, model weights, personal logs, or API credentials.

---

## Quick Check Without a GPU

Run from the repository root using Python 3.10 or later, with assertions enabled:

```bash
python check.py
```

This standard-library check reconstructs selection from 2,800 archived CLIP comparisons, checks the 700 sets of prompt pairs and anchors, and aggregates `reference.csv` (which holds per-image scores for DS-Edit).

- Expected counts for protection basis ranks `0`, `1`, and `2`: `135`, `248`, and `317`.
- Expected column means: `6.22`, `31.19`, `21.29`, `13.58`, `93.18`, `25.65`, and `22.21`.
- Four background metrics cover 556 images; other metrics cover all 700. The metric code already applies the scaling reported in the paper.

To reproduce extended ablation, category, attribute, and anchor-sensitivity summaries (requires `numpy`):

```bash
python diagnostics/audit.py
```

See [`diagnostics/README.md`](diagnostics/README.md) for non-target attribute probing and diagnostic variant replay.

---

## Environment and External Assets

Use Linux, Python 3.10, and a CUDA GPU (experiments used A100 GPUs with one visible device per process). Minimal installation recipe and CPU tensor smoke test:

```bash
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python test_steering.py
```

Supply the original PIE-Bench v1 data and locally authorized pretrained models, keeping their original file layouts next to `generate.py`:

```text
data/mapping_file.json
data/annotation_images/...
models/stable-diffusion-3.5-medium/model_index.json
models/clip-vit-large-patch14/...
models/openai/clip-vit-large-patch14/...
models/dino/hubconf.py
models/torch/hub/checkpoints/...
```

- Use the full Diffusers pipeline for `stabilityai/stable-diffusion-3.5-medium`, including all three text encoders.
- Both CLIP paths point to the same `openai/clip-vit-large-patch14` Transformers snapshot (the second can be a symlink under `models/openai` to `../clip-vit-large-patch14`; the evaluator resolves the OpenAI model name relative to `models/`).
- Use a local checkout of `facebookresearch/dino` for DINO ViT-B/8. Place `dino_vitbase8_pretrain.pth` and the default TorchMetrics LPIPS AlexNet backbone `alexnet-owt-7be5be79.pth` in the torch hub checkpoint directory before offline scoring.

---

## Generate, Evaluate, and Aggregate

```bash
export CUDA_VISIBLE_DEVICES=0
python generate.py --pie data --models models --out results
python score.py --pie data --models models --out results
python check.py --out results
```

- **Smoke run**: Append `--limit 1` to each command and use a separate output folder.
- **Distributed inference**: Launch one `generate.py` process per GPU with `--shards 4` and a distinct `--shard` index from `0` through `3` (setting `CUDA_VISIBLE_DEVICES` separately per process). Wait for all shards before scoring. The same sharding options apply to `score.py` and `verify.py`. Run `check.py` once after all scores are present.
- **Outputs**: Generated images are written to `edited/`; per-image spatial weights, predicted masks, and projection diagnostics are in `records/`; evaluation scores are in `scores/`. Use a new output folder for each configuration.

---

## Attribute Selection and Steering

The fixed planning prompt and user template are under `inputs/`. The multimodal assistant supplied the cached scene and factors in `inputs/plans.json` (the first factor is the edit target and never enters verification). The anchor prompts in `inputs/anchors.json` were prepared separately and reused (each ordered anchor list contains two source–target pairs). No external MLLM API request is made during reproduction.

To rerun CLIP verification from scratch using the cached plans:

```bash
python verify.py --pie data --models models --out rerun
python generate.py --pie data --models models --out rerun --fresh
python score.py --pie data --models models --out rerun
python check.py --out rerun
```

The default generator reads `inputs/pairs.json`; passing `--fresh` uses the newly verified pairs. Annotated masks are used only by `score.py`. `generate.py` forms a layer-specific QR basis and applies the target-only steering intervention at MMDiT layers `2`, `8`, and `14` with anchor strength `0.035`.

---

## Third-Party Code and License Notices

`directedit/` contains the SD3.5 subset of DirectEdit, including its evaluation routines. Its original MIT license ([`directedit/LICENSE`](directedit/LICENSE)) and Apache 2.0 third-party notices ([`directedit/LICENSE-APACHE.txt`](directedit/LICENSE-APACHE.txt)) are retained. Dataset and pretrained model access remain subject to the respective providers' terms.
