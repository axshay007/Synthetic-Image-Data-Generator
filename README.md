# Synthetic Image Data Generator

A modular synthetic image dataset generator designed to expand small datasets (e.g., **20 → 200** or **200 → 1,000–2,000** images for domains like injuries, fungal infections, or custom classes) with automated quality filtering and perceptual deduplication.

> Evolved from [`axshay007/Semi-Supervised-Learning-through-GANs`](https://github.com/axshay007/Semi-Supervised-Learning-through-GANs) (HAM10000 Melanoma SGAN), refactored into a standalone data-generation engine.

**Live Web App (runs 100% in your browser — privacy-first, no upload to any server):**  
https://axshay007.github.io/Synthetic-Image-Data-Generator/

**Engineering Docs & Measured Results (Interview-Ready):**
- **[`docs/Synthetic_Image_Studio_Complete_Guide.pdf`](docs/Synthetic_Image_Studio_Complete_Guide.pdf)** — **8-page Beginner-to-Depth & Interview Handbook (PDF):** plain-English guide covering 4-way app usage, architecture diagram, every generation method (Augment → Realistic → GAN → DreamBooth + LoRA) with every new term explained in brackets `( ... )`, real measured benchmarks, your 38-image acne ZIP case study, A–Z glossary, and Top 10 Interview Q&A.
- [`BENCHMARKS.md`](BENCHMARKS.md) — Real 44-image comparison (`naive_copy`, `classic_augment`, `realistic_uncached` vs. `realistic_cached_full`, tone ablation, and `stretch_distortion_stress`), resolution & uniqueness sweeps, and skip-diffusion triage.
  - **27.38× CPU speedup** (`690.72 ms → 25.23 ms/img`, `96.3%` faster) and **4.3× lower peak RAM** (`2,474 KB → 578 KB`) via deterministic LUTs, cached lighting/vignette masks, and noise-tile bank.
  - **63.6% (`28/44`)** valid without Diffusion; **100% (`44/44`)** of skewed/stretched images (`1.85×` horizontal stretch) and **100% (`44/44`)** of duplicates caught automatically.
- [`DESIGN_DECISIONS.md`](DESIGN_DECISIONS.md) — Why each method was chosen, optimization story, local vs. server metric policy, privacy-first positioning, and tough interview Q&A.
- **Forensic Dataset Worthiness Auditor (`evaluate_dataset.py`):** Run `python3 evaluate_dataset.py your_export.zip --output_dir audit_out` to check whether images are truly AI-generated or transformed copies, detect hidden duplicated/pre-augmented seed lineages, flag dark-border/triangle padding & clipping (`KEEP` / `CAUTION` / `DROP`), measure pairwise diversity, and generate a color-coded `audit_flagged_sheet.png`.
- **DreamBooth + LoRA High-Quality Image Generation:** Train on 20–200 real images (with automatic black-triangle/duplicate seed cleaning, prior-preservation loss, Min-SNR weighting, and `vflip=False` for faces) using [`scripts/train_dreambooth_lora.py`](scripts/train_dreambooth_lora.py) or the 1-click free GPU notebook [`notebooks/DreamBooth_LoRA_Colab.ipynb`](notebooks/DreamBooth_LoRA_Colab.ipynb). See [`docs/PHOTOREALISTIC_DIFFUSION_GUIDE.md`](docs/PHOTOREALISTIC_DIFFUSION_GUIDE.md).
- **1-Command Privacy-First Local Run:** `./run_local.sh` (macOS/Linux) or `run_local.bat` (Windows) — binds strictly to `127.0.0.1:8000` with `STUDIO_MODE=local`.

## Features

- **Multi-class & flat dataset auditing** (`data_generator/dataset_manager.py`): validates images, fixes EXIF orientation, converts RGBA/grayscale to RGB, skips corrupt files, and warns on small seed counts.
- **Physics-based Realistic CPU engine** (`data_generator/realism_ops.py` + `data_generator/augmenter.py`): `photoreal_medical` preset combining elastic organic mesh deformation, directional lighting/shadow gradients, color temperature shifts, optical lens vignetting, signal-aware sensor noise + JPEG ISP artifacts, interior rotation trim, and **cross-seed skin/lighting tone transfer**.
- **Pretrained Diffusion Img2Img + LoRA backend** (`data_generator/diffusion_backend.py` + `scripts/train_lora.py`): lazy-imported Hugging Face `diffusers` backend for photorealistic novel synthesis from 20–200 seeds on a GPU. See [`docs/PHOTOREALISTIC_DIFFUSION_GUIDE.md`](docs/PHOTOREALISTIC_DIFFUSION_GUIDE.md).
- **DiffAugment DCGAN backend** (`data_generator/gan_backend.py`): lazy-imported TensorFlow 2 backend supporting `64`/`128`/`256`px RGB output, differentiable augmentation (`color`, `translation`, `cutout`), one-sided label smoothing, EMA generator weights, checkpoint saving, and SLERP latent interpolation.
- **Realism scoring & quality gate** (`data_generator/quality_filter.py`): rejects blank/low-contrast, blurry, overexposed/clipped, verbatim seed copies, and near-duplicate samples via 64-bit perceptual `dHash`, and assigns every image a **0–100 Realism Score**.
- **Provenance & reporting**: exports `<class>/*.png`, `manifest.csv`, `summary_report.json`, and a visual side-by-side `contact_sheet.png`.

## Architecture & Blueprint

See [`BLUEPRINT.md`](BLUEPRINT.md) for the full Mermaid workflow diagram, small-dataset feasibility matrix (20 vs. 200 vs. 1,000+ images), audit of improvements over the original SGAN repo, and roadmap. For GPU photorealism, see [`docs/PHOTOREALISTIC_DIFFUSION_GUIDE.md`](docs/PHOTOREALISTIC_DIFFUSION_GUIDE.md).

## Project Structure

```text
Synthetic-Image-Data-Generator/
├── app.py                        # FastAPI Web Studio server (v1.1.0)
├── web/
│   ├── index.html                # Drag-and-drop Studio UI
│   ├── styles.css                # Responsive design system
│   └── app.js                    # Upload, generate, sort by realism, curate & ZIP export
├── data_generator/
│   ├── __init__.py
│   ├── config.py                 # GeneratorConfig dataclass & validation
│   ├── dataset_manager.py        # Multi-class/flat folder scanner & auditor
│   ├── realism_ops.py            # Elastic warp, lighting, WB, vignette, ISP noise & tone transfer
│   ├── augmenter.py              # Pure-Pillow domain augmentation engine
│   ├── quality_filter.py         # dHash dedup, clipping check & 0-100 Realism Score
│   ├── gan_backend.py            # DiffAugment DCGAN + EMA + SLERP (TensorFlow 2)
│   ├── diffusion_backend.py      # Stable Diffusion Img2Img + LoRA (PyTorch/Diffusers)
│   ├── visualization_utils.py    # Side-by-side contact sheet builder
│   └── pipeline.py               # End-to-end orchestrator
├── scripts/
│   └── train_lora.py             # GPU LoRA fine-tuning helper for 20-200 seed images
├── docs/
│   └── PHOTOREALISTIC_DIFFUSION_GUIDE.md
├── tests/
│   ├── test_data_generator.py    # Pipeline, realism & quality tests
│   └── test_web_app.py           # FastAPI Web Studio API tests
├── generate_data.py              # CLI entry point (supports --demo)
├── BLUEPRINT.md                  # Architecture, workflow & roadmap
├── requirements.txt              # Core Pillow + Web Studio + optional TF/NumPy GAN
├── requirements-diffusion.txt    # Optional GPU Stable Diffusion + LoRA deps
└── README.md
```

## Installation

Core & Web Studio (CPU friendly):
```bash
pip install pillow>=10.0.0 fastapi>=0.110.0 uvicorn>=0.27.0 python-multipart>=0.0.9
```

Full setup (including optional TensorFlow DiffAugment-GAN backend, GPU recommended):
```bash
pip install -r requirements.txt
```

## Web Studio (Upload & Generate in Browser)

Start the web server:
```bash
python3 -m uvicorn app:app --host 0.0.0.0 --port 8000
```
Then open `http://localhost:8000` in your browser to:
- Drag & drop seed images under any class label (or click **Load Demo Dataset**).
- Choose `Hybrid`, `Augment`, or `GAN` mode, domain preset, image size, and target count.
- Inspect generated images with quality/uniqueness metrics (`dHash`, sharpness, contrast, seed distance), exclude unwanted samples, view the side-by-side contact sheet, and download a ready-to-train **ZIP** archive.

## CLI Quick Start

### 1. Run the built-in demo (no real dataset or GPU required)
```bash
python3 generate_data.py --demo --target_per_class 60
```

### 2. Expand your own dataset (20 → 200, CPU-friendly)
Organize your seed images into class folders:
```text
my_raw_data/
├── injury/
└── fungal_infection/
```
Then run:
```bash
python3 generate_data.py \
  --input my_raw_data \
  --output expanded_data \
  --mode augment \
  --preset medical_skin \
  --target_per_class 200 \
  --image_size 256
```

### 3. Hybrid DiffAugment-GAN + Augmentation (200 → 2,000, GPU recommended)
```bash
python3 generate_data.py \
  --input my_raw_data \
  --output expanded_gan_data \
  --mode hybrid \
  --gan_ratio 0.5 \
  --epochs 200 \
  --image_size 128 \
  --target_per_class 2000 \
  --save_models checkpoints_gen
```

> **Note:** Hybrid mode automatically falls back to `augment` if TensorFlow/NumPy are not installed or if a class has fewer seeds than `--min_gan_samples` (default `50`).

## Running Tests

```bash
python3 -m unittest discover -s tests -v
```

## Author
- [Akshay Pratap](https://github.com/axshay007)
