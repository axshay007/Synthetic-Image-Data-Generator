# Synthetic Image Data Generator — Blueprint, Workflow & Architecture

> Standalone project evolved from [`axshay007/Semi-Supervised-Learning-through-GANs`](https://github.com/axshay007/Semi-Supervised-Learning-through-GANs) (HAM10000 Melanoma SGAN).

## 1. Executive Summary

This repository is a dedicated, modular **Synthetic Image Data Generator**, keeping the original [`Semi-Supervised-Learning-through-GANs`](https://github.com/axshay007/Semi-Supervised-Learning-through-GANs) repository untouched.

Why a standalone repository works best:
- The original repo focused on **classification** (the Discriminator was the main output; the Generator was a `56×56` helper with no uniqueness check, no DiffAugment, and no export pipeline).
- Separating the **data-generation engine** keeps both projects clean, independent, and easy to iterate on as you add new domains (e.g., injuries, fungal infections, rashes, surface defects).

---

## 2. Reality Check: Small Datasets (20 vs. 200 vs. 1,000+ Images)

Generating **1,000–2,000 truly unique, realistic images** from a tiny dataset behaves very differently depending on how many real seed images you supply:

| Seed Images / Class | Target Output | Vanilla GAN from Scratch | Recommended Approach | Expected Visual Quality & Diversity |
| :--- | :--- | :--- | :--- | :--- |
| **10–50** (e.g., 20) | 100–200 | Fails: memorizes seeds or collapses into identical blobs | **Mode `augment`** (domain-aware geometric/photometric) or **Pretrained Diffusion LoRA** (external GPU) | Augment: reliable, sharp, preserves true pathology, moderate structural diversity. LoRA: high diversity. |
| **100–300** (e.g., 200) | 1,000–2,000 | Unstable: Discriminator overfits quickly | **Mode `hybrid`** (Augment + **DiffAugment-GAN** with EMA weights & quality filter) — *upgrade path: StyleGAN2-ADA / SD LoRA* | Viable texture/color/shape variations at `64×64`–`128×128`; best paired with deduplication + human spot-check. |
| **1,000+** | 5,000–20,000+ | Stable with tuning | **Mode `gan`** (Conditional DiffAugment-GAN / StyleGAN2-ADA) | Strong diversity, smooth latent interpolation, realistic synthesis. |

> **Critical rule for medical datasets (injuries, fungal infections):**  
> Never train a downstream diagnostic model *only* on synthetic images, and never mix generated variants of a test image into training (**data leakage**). Always split your real images into `train` / `val` / `test` **before** running the generator, and generate synthetic samples **only from `train`**.

---

## 3. Audit of Original Repository (Issues Addressed in New Engine)

| Original File | Issue | How the New Engine Handles It |
| :--- | :--- | :--- |
| [`models/generator.py`](https://github.com/axshay007/Semi-Supervised-Learning-through-GANs/blob/main/models/generator.py) | Fixed `56×56` resolution; no EMA; no spherical latent sampling | Configurable `64×64`, `128×128`, or `256×256` progressive DCGAN; EMA shadow weights; SLERP interpolation |
| [`models/discriminator.py`](https://github.com/axshay007/Semi-Supervised-Learning-through-GANs/blob/main/models/discriminator.py) | Discriminator overfits tiny datasets (no DiffAugment / spectral stability / label smoothing) | Differentiable Augmentation (`color`, `translation`, `cutout`) on both real & fake batches + one-sided label smoothing |
| [`utils/ham10000_loader.py`](https://github.com/axshay007/Semi-Supervised-Learning-through-GANs/blob/main/utils/ham10000_loader.py) | `flow_from_directory(unlabeled_dir)` expects nested subdirs; crashes or finds 0 files on flat folders | [`dataset_manager.py`](data_generator/dataset_manager.py) supports both multi-class (`input/<class>/*`) and single-class flat folders (`input/*`) |
| [`train.py`](https://github.com/axshay007/Semi-Supervised-Learning-through-GANs/blob/main/train.py) | Calls `model.discriminator.evaluate(test_generator)` on an uncompiled dual-head model | Standalone generation pipeline with explicit JSON/CSV metrics, contact sheet, and checkpointing |
| All scripts | No generated-image export, no duplicate/blur filtering | [`quality_filter.py`](data_generator/quality_filter.py) rejects corrupt, blank, blurry, and near-duplicate images via dHash + sharpness + contrast |

---

## 4. End-to-End Architecture & Workflow

```mermaid
flowchart TD
    A["Input Seed Dataset\n(e.g., 20–200 imgs/class:\ninjury/, fungal_infection/)"] --> B["Stage 1: Ingest & Audit\n(dataset_manager.py)\nValidate RGB, sizes, corrupt files"]
    B --> C{"Generation Mode"}
    C -->|"augment (works on CPU, 20+ imgs)"| D["Stage 2A: Domain Augmenter\n(augmenter.py)\nAffine, crop, perspective,\nlighting/color jitter, blur/noise"]
    C -->|"gan (GPU recommended, 200+ imgs)"| E["Stage 2B: DiffAugment GAN\n(gan_backend.py)\nTrain G vs D with DiffAugment,\nlabel smoothing & EMA weights"]
    C -->|"hybrid (recommended for 200→2000)"| F["Stage 2C: Hybrid Pipeline\nPre-augment seeds + train GAN\n+ blend Augment & GAN pools"]
    D --> G["Stage 3: Candidate Pool\n(Generate target × oversample_factor)"]
    E --> G
    F --> G
    G --> H["Stage 4: Quality & Uniqueness Gate\n(quality_filter.py)\n1. Blank/exposure check\n2. Sharpness (gradient energy)\n3. Perceptual dHash dedup\n   (vs seeds & vs kept fakes)"]
    H --> I{"Reached target\ncount/class?"}
    I -->|"No (max rounds)"| C
    I -->|"Yes"| J["Stage 5: Export & Reporting\n(pipeline.py)\n- output/<class>/*.png\n- manifest.csv (provenance)\n- summary_report.json\n- contact_sheet.png"]
```

### How Each Stage Works

#### Stage 1 — Ingest & Audit (`data_generator/dataset_manager.py`)
- Scans `input_dir`.
  - If subdirectories exist (e.g., `input/injury/`, `input/fungal_infection/`), each subfolder becomes a class label.
  - If images sit directly in `input_dir`, they are grouped under a default class (`default`).
- Validates every image (`.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`), skips unreadable/corrupt files, records dimensions and aspect ratios, and flags small-dataset warnings (`< 50` images or `< 200` images).

#### Stage 2 — Synthesis Engine
1. **Domain-Aware Augmenter (`data_generator/augmenter.py`)**
   - Uses **label-preserving** randomized pipelines tuned for skin/medical/object photography (subtle rotation, flips, zoom/crop, shear/perspective warp, brightness/contrast/color balance, gentle hue/saturation jitter, soft blur or micro-noise).
   - Supports **CutMix/MixUp-free** conservative defaults so lesion boundaries remain medically plausible.
   - Works purely on CPU using Pillow — zero GPU or TensorFlow required.
   - Also acts as a **seed multiplier** before GAN training (e.g., turning 20–200 raw images into a richer distribution of viewpoints/lighting conditions for the Discriminator).

2. **DiffAugment GAN Backend (`data_generator/gan_backend.py`)**
   - **Generator**: Latent vector $z \in \mathbb{R}^{d}$ $\to$ Dense projection $\to$ progressive upsampling (`4×4 → 8×8 → 16×16 → 32×32 → 64×64 [→ 128×128 → 256×256]`) using `Conv2DTranspose` + `BatchNormalization` + `LeakyReLU` $\to$ `tanh` RGB output in `[-1, 1]`.
   - **Discriminator**: Strided convolutional blocks with `LeakyReLU` + `Dropout` + `LayerNormalization`/optional spectral-style constraint $\to$ real/fake logit output (trained with binary cross-entropy from logits + **one-sided label smoothing** `0.9` for real labels).
   - **DiffAugment (Key Few-Shot Upgrade)**:
     - Applies identical *differentiable* transforms (random brightness, saturation, contrast, spatial translation, and random cutout) to **both** real and generated images inside the training step.
     - Gradients flow cleanly back to the Generator while stopping the Discriminator from memorizing your 200 images.
   - **EMA (Exponential Moving Average)**: Maintains smoothed Generator shadow weights (`decay=0.995`) for sharper, less noisy samples at export time.
   - **SLERP Latent Sampling**: Generates both fresh Gaussian samples and spherical linear interpolations (`slerp`) between anchor vectors to smoothly explore novel variations between learned features.
   - **Per-Class Training**: Trains cleanly per class so `injury` and `fungal_infection` never bleed into each other (and leaves a clean interface for adding Conditional Projection / Label Embedding later).

3. **Hybrid Mode (`--mode hybrid`)**
   - Uses GAN when TensorFlow is available and each class meets the minimum sample threshold, generating e.g. 60% GAN samples + 40% augmented samples (configurable via `--gan_ratio`).
   - If TensorFlow is unavailable or a class has too few images (e.g. `< 50` by default), it automatically falls back to `augment` for that class and logs why in `summary_report.json`.

#### Stage 3 & 4 — Quality & Uniqueness Gate (`data_generator/quality_filter.py`)
Every generated candidate must pass four automated checks before entering the final dataset:
1. **Exposure / Variance Check**: Rejects near-blank, washed-out, or collapsed single-color images (`stddev < min_std`).
2. **Sharpness Check**: Computes average spatial gradient magnitude (Sobel-like edge energy) to reject overly blurry GAN artifacts (`sharpness < min_sharpness`).
3. **Uniqueness Check (Perceptual dHash)**:
   - Computes a 64-bit difference hash (`dHash`) for every real seed image and every accepted synthetic image.
   - Rejects candidates whose Hamming distance is below `min_hash_distance` against **either** any seed image (prevents verbatim memorization!) **or** any already-accepted generated image (prevents duplicates!).
4. **Provenance Tracking**: Records exact `source` (`augment` or `gan`), `parent_image` (if augmented), `dhash`, `sharpness`, `contrast_std`, and nearest seed distance in `manifest.csv`.

#### Stage 5 — Export & Reporting
Running the pipeline produces:
```text
generated_dataset/
├── injury/
│   ├── injury_aug_00001.png
│   └── ...
├── fungal_infection/
│   ├── fungal_infection_aug_00001.png
│   └── ...
├── manifest.csv            # Per-image metadata & quality metrics
├── summary_report.json     # Counts, rejection reasons, config snapshot, warnings
└── contact_sheet.png       # Visual grid comparing real seeds vs generated samples
```

---

## 5. Module Layout

```text
Semi-Supervised-Learning-through-GANs/
├── data_generator/
│   ├── __init__.py
│   ├── config.py              # GeneratorConfig dataclass & validation
│   ├── dataset_manager.py     # Multi-class/flat folder scanner & image auditor
│   ├── augmenter.py           # Domain-aware image augmentation engine
│   ├── quality_filter.py      # dHash deduplication, sharpness & contrast gates
│   ├── gan_backend.py         # DiffAugment DCGAN + EMA + SLERP (TensorFlow 2)
│   ├── visualization_utils.py # Side-by-side contact sheet generator (Pillow)
│   └── pipeline.py            # End-to-end orchestrator (audit→synth→filter→export)
├── generate_data.py           # CLI entry point (supports --demo mode)
├── tests/
│   └── test_data_generator.py # Automated unit & end-to-end tests
├── requirements-generator.txt # Dependencies for augmentation & optional GAN
├── DATA_GENERATOR_BLUEPRINT.md
│
│  (Original SGAN files preserved below)
├── models/
├── utils/
├── train.py
├── evaluate.py
└── prepare_dataset.py
```

---

## 6. Quick Start

### A. Test Immediately with the Built-In Demo (No Real Data or GPU Needed)
```bash
python3 generate_data.py --demo --target_per_class 60
```

### B. Expand Your Own Dataset (Augment Mode — CPU Friendly, Great for 20→200)
Put your images in class folders:
```text
my_raw_data/
├── injury/             # e.g., 20–200 images
└── fungal_infection/   # e.g., 20–200 images
```
Then run:
```bash
python3 generate_data.py \
  --input my_raw_data \
  --output expanded_data \
  --mode augment \
  --target_per_class 1000 \
  --image_size 256
```

### C. Train & Generate with DiffAugment GAN (GPU Recommended, 200→2000)
Install TensorFlow & NumPy first:
```bash
pip install -r requirements-generator.txt
```
Then run `gan` or `hybrid` mode:
```bash
python3 generate_data.py \
  --input my_raw_data \
  --output expanded_gan_data \
  --mode hybrid \
  --gan_ratio 0.5 \
  --epochs 200 \
  --image_size 128 \
  --target_per_class 1500 \
  --diffaugment \
  --save_models checkpoints_gen
```

---

## 7. Roadmap for Future Upgrades (Where You Can Add On)

1. **Class-Specific Augmentation Presets** (`config.py` / `augmenter.py`):
   - Separate tuning profiles (e.g., `medical_skin` with conservative color shifts vs. `industrial_defect` with full 360° rotation).
2. **Pretrained Diffusion LoRA Backend** (`diffusion_backend.py`):
   - Plug into the exact same Stage 2 interface (`generate_candidates(...)`) using Hugging Face `diffusers` for photorealistic **20 → 200** and **200 → 2,000** synthesis at `512×512`–`1024×1024`.
3. **StyleGAN2-ADA / Transfer Learning Backend**:
   - Fine-tune a pretrained FFHQ/AFHQ/medical checkpoint with **FreezeD** for sharper textures on 200–500 images.
4. **Semantic Embedding Filter (CLIP / ResNet Cosine Similarity)**:
   - Plug into `quality_filter.py` to reject off-distribution fakes that don't look like the target condition, plus enforce diversity across clusters.
5. **Interactive Web UI / Labeling Review App**:
   - Approve/reject generated images in a browser grid before exporting to your training dataset.
