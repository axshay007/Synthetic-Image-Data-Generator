# Design Decisions, Trade-Offs & Interview Playbook

> Use this guide to explain **what method was chosen**, **why**, **what alternatives were rejected**, and **real measured results** (see [`BENCHMARKS.md`](BENCHMARKS.md)).

---

## 1. Why This Project Exists (Problem Framing)

Anyone can wire up a Diffusion API or demo notebook. In real ML/AI engineering — especially for **small medical/research datasets (20–200 images)** like skin injuries or fungal infections — reviewers immediately ask:
1. *Are the generated images actually useful, or are they duplicates or stretched/distorted?*
2. *Did you benchmark against simpler baselines before reaching for expensive GPU models?*
3. *What are your latency, memory, and compute trade-offs?*
4. *How do you protect sensitive research data?*

This repository answers all four with **working code, deterministic optimizations, automated structural triage, and reproducible benchmarks**.

---

## 2. Method Selection Matrix (Why We Used What We Used)

| Approach | Used Here? | Best Seed Count | Advantages | Disadvantages / Why Not Always Used |
| :--- | :--- | :--- | :--- | :--- |
| **Naive Copy Baseline** (`naive_copy`) | Benchmark baseline only | Any | 0.04 ms/img, preserves exact pixels | `0/44` valid: zero diversity (`dHash=0`, `SSIM=1.000`). Models memorize immediately. |
| **Classic Geometric Augmentation** (`augment`) | Yes (baseline & fallback) | 10–1,000+ | Fast, label-preserving | Rigid affine shapes; flat rotation corners; cannot vary lighting mood or skin tone naturally. |
| **Physics-Based Realistic CPU Engine** (`realistic`) | **Yes — Default CPU engine** | 10–200+ | **`25.23 ms/img` (`39.6 img/s`)**, **`578 KB` peak RAM**, zero GPU, **`63.6%` (`28/44`) valid without Diffusion**. Smooth elastic contours, directional lighting, WB shift, lens vignette, ISP noise, cross-seed tone matching. | Cannot invent brand-new unseen anatomy/backgrounds outside seed structure. |
| **DiffAugment DCGAN** (`gan`) | Optional GPU backend | 200–1,000+ | Learns class distribution from scratch; EMA + SLERP give smooth latent variety. | Vanilla GAN collapses on **20 images**. Requires GPU + TensorFlow + careful tuning. |
| **Pretrained Diffusion Img2Img + LoRA** (`diffusion`) | Optional GPU backend | 20–200+ | Pretrained visual prior already understands human skin, lighting, and natural texture. LoRA locks in target pathology. | Heavy GPU compute (seconds/image on GPU, unusable on CPU). Should be **skipped** when simpler CPU ops already produce valid outputs. |

**Why Hybrid Triage (`Diffusion → GAN → Realistic`)?**  
Don't burn GPU budget generating images that deterministic image processing can already produce cleanly. In our 44-image evaluation, **63.6% (`28/44`)** of `realistic_cached_full` samples hit the Goldilocks zone without calling Diffusion at all.

---

## 3. Deterministic Optimization Story (Before vs. After)

During profiling of [`realism_ops.py`](data_generator/realism_ops.py), three hot paths dominated CPU latency:
1. Per-pixel Python loop multiplying every pixel by directional lighting gain.
2. Recomputing `24×24` trigonometric/exponent vignette masks and 256-entry `gamma **` LUTs for every image.
3. Calling `random.gauss()` **3× per pixel** (49,152 RNG calls per `128×128` image!) for camera noise.

**Fix (hard-coding deterministic reusable components):**
- Quantized `@lru_cache` **gamma LUTs**, **vignette RGB masks**, and **(multiply, add) lighting map pairs** composited via C-level Pillow `ImageChops`.
- Precomputed deterministic **4-tile sensor-noise bank** cropped/flipped and blended via `Image.blend`.
- Single-pass RGB `image.point(lut_r + lut_g + lut_b)` instead of `split() → 3× point() → merge()`.

**Measured Impact (exact same seed set, 44 images @ `128×128`, 4-core CPU):**
- Avg latency: **`690.72 ms` → `25.23 ms`** (**`27.38×` speedup**, **`96.3%` latency reduction**!)
- P95 latency: **`1,009.65 ms` → `35.43 ms`** (**`28.5×` tighter tail!**)
- Peak Python RAM: **`2,474 KB` → `578 KB`** (**`4.3×` lower memory!**)

---

## 4. Why Multiple Evaluation Metrics Beat Any Single Score

Relying on just one number (e.g., FID or loss) hides failure modes like **duplicates**, **left-right stretching**, or **ruined core structure**. Our [`evaluator.py`](data_generator/evaluator.py) checks **four independent axes**:

1. **Duplicate / Memorization (`dHash` + `SSIM > 0.94`):**  
   Catches `naive_copy` (`0/44` passed; `SSIM = 1.000`, `dHash = 0`).
2. **Directional Skew / Stretch (`skew_stretch_ratio`):**  
   Compares `(gx / gy)` gradient anisotropy of the generated image vs. its parent seed.  
   - Untouched copy: **`1.00×`**
   - 1.85× horizontal stretch stress test (`stretch_distortion_stress`): **`2.16×` max skew → `0/44` (`100%`) caught and rejected!**
3. **Core Structure Retention (windowed 8×8 `SSIM` + gradient-map cosine similarity):**  
   Verifies overall shape/outline (face, lesion boundary, ring structure) survives transformation without drifting into noise.  
   *Honest limitation to share in interviews:* pixel-aligned `edge_similarity` drops when an image is shifted/cropped heavily even if the lesion itself still looks realistic (which is why some cropped `realistic` samples are conservatively flagged for human spot-check!). Future upgrade: replace pixel-wise edge correlation with **CLIP / DINOv2 / ResNet embedding cosine similarity**.
4. **Exposure / Artifact Gate (`clipped_ratio`, `sharpness`, `contrast_std`):**  
   Rejects blown-out pure white / crushed black frames, flat blobs, and blurry outputs.

---

## 5. Privacy-First Local Distribution vs. Hosted Deployment

- **Research / Medical / Proprietary Data → Local-First:**  
  Data never leaves the user's machine. Launch with **1 command**:
  - macOS / Linux: `./run_local.sh` (binds strictly to `127.0.0.1:8000` with `STUDIO_MODE=local`)
  - Windows: `run_local.bat`
  - Optional standalone `.exe` packaging (Windows):
    ```bash
    pip install pyinstaller
    pyinstaller --onefile --add-data "web;web" --name SyntheticImageStudio app.py
    ```
  - Static zero-backend browser demo on GitHub Pages (`site/`): images are processed 100% inside client-side Canvas JS — **nothing is ever uploaded to any server**.
- **When to host externally on a central server:**  
  Only when the product genuinely depends on shared accounts, centralized moderation, or large-scale pooled data collection (e.g., 10,000+ users).

### Metrics Visibility Policy (`STUDIO_MODE`)

| Metric | Local / On-Device (`STUDIO_MODE=local`) | Shared Hosted Server (`STUDIO_MODE=server`) | Why |
| :--- | :--- | :--- | :--- |
| Generated count & accepted ratio | Shown | Shown | User-facing output quality |
| Throughput (`img/s`) | Shown | Shown | User-facing speed |
| Skip-Diffusion % & Max Skew | Shown | Shown | Dataset quality transparency |
| **Latency (`ms/img`, `µs/img`)** | **Shown** | Hidden | Researcher hardware tuning vs. internal infra detail |
| **Peak RAM (`MB` / `KB`)** | **Shown** | **Hidden** | Never expose internal server memory usage to external users |
| **Compute device (`CPU`/`GPU`)** | **Shown** | Hidden | On-device resource awareness only |

---

## 6. Tough Interview Questions & Crisp Answers

1. **Q: Why didn't you just train a GAN or run Diffusion on everything?**  
   *A:* On 20 seed images, a vanilla DCGAN memorizes or mode-collapses. Diffusion produces higher novelty, but costs orders of magnitude more GPU latency. By running our deterministic `realistic` engine first and triaging with SSIM/edge/skew/dHash, **`63.6%` (`28/44`)** of outputs skip Diffusion cleanly at **`25.23 ms/img` (`578 KB` peak RAM)** on CPU.

2. **Q: How do you prove your generated images aren't just distorted or stretched?**  
   *A:* We evaluate every output against its parent seed on `skew_stretch_ratio` (gradient anisotropy ratio), windowed 8×8 `SSIM`, edge-map cosine similarity, clipped-exposure ratio, and perceptual `dHash`. We validated the detector with an adversarial stress test (`stretch_distortion_stress`, 1.85× L/R pull) — it caught **44/44 (100%)** skewed outputs (`max skew = 2.16×`).

3. **Q: What did you optimize and what was the measured speedup?**  
   *A:* Profiling showed per-pixel `rng.gauss()` noise and repeated mask/LUT math made `realistic` mode take **`690.72 ms/img`**. Moving to deterministic cached LUTs, cached lighting/vignette masks composited with C-level `ImageChops`, and a reusable noise-tile bank cut latency to **`25.23 ms/img`** — a **`27.38×` speedup** and **`4.3×` lower peak RAM** (`2,474 KB → 578 KB`).

4. **Q: What happens when you scale image size or uniqueness threshold?**  
   *A:* From our sweep in [`BENCHMARKS.md`](BENCHMARKS.md): scaling `64 → 128 → 256 px` increases latency from **`19.74 ms → 24.01 ms → 48.97 ms`** (`2.5×` slower) while peak RAM stays flat at `~532–537 KB` thanks to mask reuse. Raising `min_hash_distance` from `0 → 12` keeps acceptance high (`96%`) on diverse seeds while rejecting exact/near duplicates (`1` rejected out of `25`).

5. **Q: How do you prevent medical data leakage?**  
   *A:* Always split real images into `train` / `val` / `test` **before** generation, and synthesize **only** from `train`. Every generated file records its `parent_image` in `manifest.csv` for full auditability.

6. **Q: What would you build next at production scale?**  
   *A:* (1) Replace pixel-aligned edge correlation with **CLIP / DINOv2 embedding cosine similarity** for shift-invariant structure & drift scoring; (2) train a **Domain LoRA** on 50–200 real clinical images for the `needs_diffusion` bucket; (3) run real-vs-synthetic downstream classifier ablation (`Real Only` vs `Real + Synthetic`) to measure actual F1/AUC lift on held-out test images.
