"""Structural retention, distortion detection, and skip-diffusion evaluation.

Answers the core engineering questions technical reviewers ask about synthetic
image generators:
1. Is the image genuinely useful or skewed/stretched/distorted?
2. Is core structure preserved relative to the parent seed (e.g., face/lesion shape)?
3. Where does it sit on similarity vs. difference (too identical vs. drifted)?
4. Does it actually need Diffusion/GPU compute, or can simpler CPU image
   processing produce a valid output cleanly ("skip diffusion" triage)?
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Tuple
from PIL import Image

from .quality_filter import (
    _pixels,
    compute_clipped_ratio,
    compute_contrast_std,
    compute_dhash,
    compute_realism_score,
    compute_sharpness,
    hamming_distance,
)


def _gray_probe(image: Image.Image, size: int = 64) -> List[float]:
    gray = image.convert("L").resize((size, size), Image.Resampling.BILINEAR)
    return [float(v) for v in _pixels(gray)]


def _directional_gradients(gray: List[float], size: int) -> Tuple[float, float, List[float]]:
    """Return (mean_abs_gx, mean_abs_gy, gradient_magnitude_map)."""
    gx_sum = 0.0
    gy_sum = 0.0
    mags: List[float] = []
    n = size - 1
    for y in range(n):
        row = y * size
        next_row = (y + 1) * size
        for x in range(n):
            c = gray[row + x]
            gx = abs(gray[row + x + 1] - c)
            gy = abs(gray[next_row + x] - c)
            gx_sum += gx
            gy_sum += gy
            mags.append(math.hypot(gx, gy))
    denom = max(1, n * n)
    return gx_sum / denom, gy_sum / denom, mags


def compute_ssim(img_a: Image.Image, img_b: Image.Image, probe_size: int = 64) -> float:
    """Compute global structural similarity (SSIM, range [-1, 1]) in pure Python.

    Fast luminance-structure check between a generated image and its parent seed.
    """
    a = _gray_probe(img_a, probe_size)
    b = _gray_probe(img_b, probe_size)
    n = len(a)
    if n == 0:
        return 0.0

    # Windowed 8x8 block average gives far better shape sensitivity than one global box
    win = 8
    blocks = probe_size // win
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    total_ssim = 0.0
    count = 0

    for by in range(blocks):
        for bx in range(blocks):
            sum_a = sum_b = sum_aa = sum_bb = sum_ab = 0.0
            m = win * win
            for dy in range(win):
                row = (by * win + dy) * probe_size + bx * win
                for dx in range(win):
                    va = a[row + dx]
                    vb = b[row + dx]
                    sum_a += va
                    sum_b += vb
                    sum_aa += va * va
                    sum_bb += vb * vb
                    sum_ab += va * vb
            mu_a = sum_a / m
            mu_b = sum_b / m
            var_a = max(0.0, sum_aa / m - mu_a * mu_a)
            var_b = max(0.0, sum_bb / m - mu_b * mu_b)
            cov_ab = sum_ab / m - mu_a * mu_b
            num = (2.0 * mu_a * mu_b + c1) * (2.0 * cov_ab + c2)
            den = (mu_a * mu_a + mu_b * mu_b + c1) * (var_a + var_b + c2)
            total_ssim += num / den if den > 1e-9 else 1.0
            count += 1

    return round(total_ssim / max(1, count), 4)


def compute_edge_structure_similarity(
    generated: Image.Image,
    parent: Image.Image,
    probe_size: int = 64,
) -> float:
    """Cosine similarity between gradient-magnitude maps (core shape retention)."""
    ga = _gray_probe(generated, probe_size)
    gb = _gray_probe(parent, probe_size)
    _, _, mag_a = _directional_gradients(ga, probe_size)
    _, _, mag_b = _directional_gradients(gb, probe_size)
    dot = sum(x * y for x, y in zip(mag_a, mag_b))
    na = math.sqrt(sum(x * x for x in mag_a))
    nb = math.sqrt(sum(y * y for y in mag_b))
    if na < 1e-6 or nb < 1e-6:
        return 0.0
    return round(max(0.0, min(1.0, dot / (na * nb))), 4)


def compute_skew_stretch_ratio(
    generated: Image.Image,
    parent: Image.Image,
    probe_size: int = 64,
) -> float:
    """Detect asymmetric horizontal vs. vertical stretching/skewing.

    Compares the (gx / gy) gradient-anisotropy ratio of the generated image
    against its parent seed.
    - 1.00 = identical aspect balance (no stretching)
    - > 1.35 = noticeable directional stretching/skewing (e.g., left-right pull)
    """
    ga = _gray_probe(generated, probe_size)
    gb = _gray_probe(parent, probe_size)
    gx_a, gy_a, _ = _directional_gradients(ga, probe_size)
    gx_b, gy_b, _ = _directional_gradients(gb, probe_size)
    aniso_a = (gx_a + 1e-3) / (gy_a + 1e-3)
    aniso_b = (gx_b + 1e-3) / (gy_b + 1e-3)
    ratio = aniso_a / aniso_b
    # Fold into >= 1.0 so horizontal and vertical stretching are scored symmetrically
    sym = max(ratio, 1.0 / max(1e-6, ratio))
    return round(sym, 3)


def compute_corner_artifact_ratio(image: Image.Image, probe_size: int = 64) -> float:
    """Detect unnatural flat/solid triangular corners introduced by rotation/warp.

    Returns interior_std / corner_std; very high values (> 3.5) flag flat border fill.
    Actually returns corner flatness score in [0, 1] where 1.0 means completely flat corners.
    """
    gray = _gray_probe(image, probe_size)
    c_size = max(4, probe_size // 8)
    corner_vals: List[float] = []
    for y in list(range(c_size)) + list(range(probe_size - c_size, probe_size)):
        row = y * probe_size
        for x in list(range(c_size)) + list(range(probe_size - c_size, probe_size)):
            corner_vals.append(gray[row + x])

    def _std(vals: List[float]) -> float:
        m = sum(vals) / max(1, len(vals))
        return math.sqrt(sum((v - m) ** 2 for v in vals) / max(1, len(vals)))

    c_std = _std(corner_vals)
    full_std = _std(gray)
    if full_std < 1e-3:
        return 1.0
    # Lower corner variance relative to image variance indicates potential flat border triangles
    return round(max(0.0, min(1.0, 1.0 - min(1.0, c_std / (full_std * 0.55)))), 3)


@dataclass
class ImageEvaluation:
    """Per-image similarity, structure, distortion, and skip-diffusion triage."""

    index: int
    ssim_vs_parent: float
    edge_similarity: float
    dhash_distance_vs_parent: int
    skew_stretch_ratio: float
    corner_flatness: float
    sharpness: float
    contrast_std: float
    clipped_ratio: float
    realism_score: float
    triage_bucket: str  # 'valid_no_diffusion', 'too_similar', 'needs_diffusion', 'distorted_or_drifted'
    could_skip_diffusion: bool
    reasons: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return asdict(self)


def evaluate_pair(
    generated: Image.Image,
    parent: Image.Image,
    index: int = 0,
    # Calibrated Goldilocks thresholds for medical/natural image augmentation
    min_ssim: float = 0.30,
    max_ssim: float = 0.94,
    min_edge_sim: float = 0.25,
    max_skew_ratio: float = 1.40,
    min_dhash_dist: int = 2,
    max_dhash_dist: int = 34,
    min_sharpness: float = 1.5,
    min_contrast_std: float = 5.0,
    max_clipped_ratio: float = 0.25,
) -> ImageEvaluation:
    """Evaluate a generated image against its parent seed and classify its utility."""
    ssim = compute_ssim(generated, parent)
    edge_sim = compute_edge_structure_similarity(generated, parent)
    skew = compute_skew_stretch_ratio(generated, parent)
    corner_flat = compute_corner_artifact_ratio(generated)
    sharp = round(compute_sharpness(generated), 2)
    contrast = round(compute_contrast_std(generated), 2)
    clipped = round(compute_clipped_ratio(generated), 4)
    dhash_dist = hamming_distance(compute_dhash(generated), compute_dhash(parent))
    realism = compute_realism_score(sharp, contrast, clipped, dhash_dist)

    reasons: List[str] = []
    if contrast < min_contrast_std:
        reasons.append("low_contrast")
    if sharp < min_sharpness:
        reasons.append("blurry")
    if clipped > max_clipped_ratio:
        reasons.append("clipped_exposure")
    if skew > max_skew_ratio:
        reasons.append(f"skewed_or_stretched(ratio={skew:.2f})")

    is_distorted = bool(reasons) or ssim < min_ssim or edge_sim < min_edge_sim or dhash_dist > max_dhash_dist
    if ssim < min_ssim:
        reasons.append(f"structure_lost(ssim={ssim:.2f})")
    if edge_sim < min_edge_sim:
        reasons.append(f"edge_drift(edge={edge_sim:.2f})")
    if dhash_dist > max_dhash_dist:
        reasons.append(f"excessive_drift(dhash={dhash_dist})")

    is_too_similar = (not is_distorted) and (dhash_dist < min_dhash_dist or ssim > max_ssim)
    if is_too_similar:
        reasons.append(f"near_duplicate(ssim={ssim:.2f},dhash={dhash_dist})")

    # Moderate structure/low visual diversity where a generative diffusion prior adds real novelty
    needs_diff = (
        not is_distorted
        and not is_too_similar
        and (dhash_dist < 6 and ssim > 0.85)
    )
    if needs_diff:
        reasons.append("low_novelty_diffusion_candidate")

    if is_distorted:
        bucket = "distorted_or_drifted"
        skip_diff = False
    elif is_too_similar:
        bucket = "too_similar"
        skip_diff = False
    elif needs_diff:
        bucket = "needs_diffusion"
        skip_diff = False
    else:
        bucket = "valid_no_diffusion"
        skip_diff = True

    return ImageEvaluation(
        index=index,
        ssim_vs_parent=ssim,
        edge_similarity=edge_sim,
        dhash_distance_vs_parent=dhash_dist,
        skew_stretch_ratio=skew,
        corner_flatness=corner_flat,
        sharpness=sharp,
        contrast_std=contrast,
        clipped_ratio=clipped,
        realism_score=realism,
        triage_bucket=bucket,
        could_skip_diffusion=skip_diff,
        reasons=reasons,
    )


def summarize_evaluations(evals: List[ImageEvaluation]) -> Dict:
    """Aggregate bucket counts, skip-diffusion ratio, and mean quality metrics."""
    n = max(1, len(evals))
    buckets = {
        "valid_no_diffusion": 0,
        "too_similar": 0,
        "needs_diffusion": 0,
        "distorted_or_drifted": 0,
    }
    for e in evals:
        buckets[e.triage_bucket] = buckets.get(e.triage_bucket, 0) + 1

    skip_count = sum(1 for e in evals if e.could_skip_diffusion)
    return {
        "total_images": len(evals),
        "could_skip_diffusion_count": skip_count,
        "could_skip_diffusion_pct": round(skip_count / n * 100.0, 1),
        "buckets": buckets,
        "avg_ssim": round(sum(e.ssim_vs_parent for e in evals) / n, 3),
        "avg_edge_similarity": round(sum(e.edge_similarity for e in evals) / n, 3),
        "avg_dhash_distance": round(sum(e.dhash_distance_vs_parent for e in evals) / n, 2),
        "avg_skew_stretch_ratio": round(sum(e.skew_stretch_ratio for e in evals) / n, 3),
        "max_skew_stretch_ratio": round(max((e.skew_stretch_ratio for e in evals), default=0.0), 3),
        "avg_corner_flatness": round(sum(e.corner_flatness for e in evals) / n, 3),
        "avg_realism_score": round(sum(e.realism_score for e in evals) / n, 1),
    }
