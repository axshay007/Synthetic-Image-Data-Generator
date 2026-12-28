# Synthetic Image Data Generator

A modular synthetic image dataset generator designed to expand small datasets (e.g., **20 → 200** or **200 → 1,000–2,000** images for domains like injuries, fungal infections, or custom classes) with automated quality filtering and perceptual deduplication.

> Evolved from [`axshay007/Semi-Supervised-Learning-through-GANs`](https://github.com/axshay007/Semi-Supervised-Learning-through-GANs) (HAM10000 Melanoma SGAN), refactored into a standalone data-generation engine.

## Features

- **Multi-class & flat dataset auditing** (`data_generator/dataset_manager.py`): validates images, fixes EXIF orientation, converts RGBA/grayscale to RGB, skips corrupt files, and warns on small seed counts.
- **Domain-aware augmentation** (`data_generator/augmenter.py`): pure-Pillow CPU pipeline with `medical_skin`, `general`, and `strict` presets (flips, rotation with mean-border fill, subtle perspective warp, random crop/zoom, photometric jitter, blur, micro-noise, cutout).
- **DiffAugment DCGAN backend** (`data_generator/gan_backend.py`): lazy-imported TensorFlow 2 backend supporting `64`/`128`/`256`px RGB output, differentiable augmentation (`color`, `translation`, `cutout`), one-sided label smoothing, EMA generator weights, checkpoint saving, and SLERP latent interpolation.
- **Quality & uniqueness gate** (`data_generator/quality_filter.py`): rejects blank/low-contrast images, blurry images, verbatim seed copies, and near-duplicate generated samples via 64-bit perceptual `dHash`.
- **Provenance & reporting**: exports `<class>/*.png`, `manifest.csv`, `summary_report.json`, and a visual side-by-side `contact_sheet.png`.

## Architecture & Blueprint

See [`BLUEPRINT.md`](BLUEPRINT.md) for the full Mermaid workflow diagram, small-dataset feasibility matrix (20 vs. 200 vs. 1,000+ images), audit of improvements over the original SGAN repo, and roadmap (Diffusion LoRA, StyleGAN2-ADA, CLIP filtering, review UI).

## Project Structure

```text
Synthetic-Image-Data-Generator/
├── app.py                     # FastAPI Web Studio server
├── web/
│   ├── index.html             # Drag-and-drop Studio UI
│   ├── styles.css             # Responsive design system
│   └── app.js                 # Upload, generate, inspect, curate & ZIP export
├── data_generator/
│   ├── __init__.py
│   ├── config.py              # GeneratorConfig dataclass & validation
│   ├── dataset_manager.py     # Multi-class/flat folder scanner & auditor
│   ├── augmenter.py           # Pure-Pillow domain augmentation engine
│   ├── quality_filter.py      # dHash dedup, contrast & sharpness filtering
│   ├── gan_backend.py         # DiffAugment DCGAN + EMA + SLERP (TensorFlow 2)
│   ├── visualization_utils.py # Side-by-side contact sheet builder
│   └── pipeline.py            # End-to-end orchestrator
├── tests/
│   ├── test_data_generator.py # Pipeline unit & end-to-end tests
│   └── test_web_app.py        # FastAPI Web Studio API tests
├── generate_data.py           # CLI entry point (supports --demo)
├── BLUEPRINT.md               # Architecture, workflow & roadmap
├── requirements.txt           # Core Pillow + Web Studio + optional TF/NumPy GAN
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
