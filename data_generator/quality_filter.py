from dataclasses import dataclass
from typing import Dict, List, Optional
from PIL import Image, ImageStat


def _pixels(image: Image.Image) -> List[int]:
    if hasattr(image, "get_flattened_data"):
        return list(image.get_flattened_data())
    return list(image.getdata())


def compute_dhash(image: Image.Image, hash_size: int = 8) -> int:
    """Compute a 64-bit perceptual difference hash (dHash) using Pillow only."""
    gray = image.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    px = _pixels(gray)
    bits = 0
    row_w = hash_size + 1
    for row in range(hash_size):
        offset = row * row_w
        for col in range(hash_size):
            bits = (bits << 1) | (1 if px[offset + col] < px[offset + col + 1] else 0)
    return bits


def hamming_distance(h1: int, h2: int) -> int:
    """Fast bitwise Hamming distance between two integer perceptual hashes."""
    return (h1 ^ h2).bit_count()


def compute_contrast_std(image: Image.Image) -> float:
    """Return luminance standard deviation on [0, 255] scale."""
    stat = ImageStat.Stat(image.convert("L"))
    return float(stat.stddev[0])


def compute_sharpness(image: Image.Image, probe_size: int = 64) -> float:
    """Compute mean spatial gradient magnitude (edge energy) as a blur metric."""
    gray = image.convert("L").resize((probe_size, probe_size), Image.Resampling.BILINEAR)
    px = _pixels(gray)
    total = 0.0
    count = 0
    for y in range(probe_size - 1):
        row = y * probe_size
        next_row = (y + 1) * probe_size
        for x in range(probe_size - 1):
            cur = px[row + x]
            gx = abs(px[row + x + 1] - cur)
            gy = abs(px[next_row + x] - cur)
            total += gx + gy
            count += 1
    return total / max(1, count)


def compute_clipped_ratio(image: Image.Image, probe_size: int = 64) -> float:
    """Return fraction of pixels blown out pure white (>=252) or crushed black (<=3)."""
    gray = image.convert("L").resize((probe_size, probe_size), Image.Resampling.BILINEAR)
    px = _pixels(gray)
    clipped = sum(1 for v in px if v <= 3 or v >= 252)
    return clipped / max(1, len(px))


def compute_realism_score(
    sharpness: float,
    contrast_std: float,
    clipped_ratio: float,
    nearest_seed_distance: Optional[int],
) -> float:
    """Composite 0-100 visual realism & dataset-utility heuristic score.

    Rewards:
    - Natural sharpness (without over-sharpened ringing)
    - Healthy dynamic range / tonal contrast
    - Low blown-out / crushed clipping
    - Meaningful perceptual novelty relative to the closest seed image
    """
    # Sharpness peaks around 6-18 mean gradient energy for natural photos
    if sharpness <= 0:
        sharp_s = 0.0
    elif sharpness < 18.0:
        sharp_s = min(1.0, sharpness / 9.0)
    else:
        sharp_s = max(0.6, 1.0 - (sharpness - 18.0) / 60.0)

    # Healthy contrast std typically sits in 22-65 for natural skin/object photos
    if contrast_std < 8.0:
        contrast_s = contrast_std / 8.0 * 0.35
    elif contrast_std <= 68.0:
        contrast_s = min(1.0, 0.35 + (contrast_std - 8.0) / 30.0)
    else:
        contrast_s = max(0.65, 1.0 - (contrast_std - 68.0) / 80.0)

    exposure_s = max(0.0, 1.0 - clipped_ratio * 3.5)

    if nearest_seed_distance is None:
        novelty_s = 0.85
    else:
        # Sweet spot: clearly distinct (dist >= 4) without total domain drift (dist <= 32)
        if nearest_seed_distance <= 32:
            novelty_s = min(1.0, 0.35 + nearest_seed_distance / 14.0)
        else:
            novelty_s = max(0.65, 1.0 - (nearest_seed_distance - 32) / 40.0)

    score = (0.30 * sharp_s + 0.25 * contrast_s + 0.25 * exposure_s + 0.20 * novelty_s) * 100.0
    return round(max(0.0, min(100.0, score)), 1)


@dataclass
class QualityMetrics:
    """Quality, realism & uniqueness metrics for a single candidate image."""

    dhash: int
    dhash_hex: str
    contrast_std: float
    sharpness: float
    clipped_ratio: float
    realism_score: float
    nearest_seed_distance: Optional[int]
    nearest_kept_distance: Optional[int]
    accepted: bool
    reject_reason: Optional[str] = None


@dataclass
class FilterStats:
    """Aggregate accept/reject counts for one class."""

    evaluated: int = 0
    accepted: int = 0
    rejected_low_contrast: int = 0
    rejected_blurry: int = 0
    rejected_clipped: int = 0
    rejected_near_seed: int = 0
    rejected_duplicate: int = 0

    def to_dict(self) -> Dict[str, int]:
        return {
            "evaluated": self.evaluated,
            "accepted": self.accepted,
            "rejected_low_contrast": self.rejected_low_contrast,
            "rejected_blurry": self.rejected_blurry,
            "rejected_clipped": self.rejected_clipped,
            "rejected_near_seed": self.rejected_near_seed,
            "rejected_duplicate": self.rejected_duplicate,
        }


class QualityAndUniquenessFilter:
    """Filters flat, blurry, overexposed/clipped, memorized, and duplicate images."""

    def __init__(
        self,
        seed_images: List[Image.Image],
        min_contrast_std: float = 6.0,
        min_sharpness: float = 2.0,
        max_clipped_ratio: float = 0.25,
        min_hash_distance: int = 3,
        min_seed_hash_distance: int = 1,
    ):
        self.min_contrast_std = min_contrast_std
        self.min_sharpness = min_sharpness
        self.max_clipped_ratio = max_clipped_ratio
        self.min_hash_distance = min_hash_distance
        self.min_seed_hash_distance = min_seed_hash_distance
        self.seed_hashes: List[int] = [compute_dhash(img) for img in seed_images]
        self.kept_hashes: List[int] = []
        self.stats = FilterStats()

    def evaluate(self, image: Image.Image) -> QualityMetrics:
        """Evaluate a candidate image and register its hash if accepted."""
        self.stats.evaluated += 1

        contrast_std = compute_contrast_std(image)
        sharpness = compute_sharpness(image)
        clipped_ratio = compute_clipped_ratio(image)
        dhash = compute_dhash(image)
        dhash_hex = f"{dhash:016x}"

        nearest_seed = min((hamming_distance(dhash, sh) for sh in self.seed_hashes), default=None)
        nearest_kept = min((hamming_distance(dhash, kh) for kh in self.kept_hashes), default=None)
        realism_score = compute_realism_score(sharpness, contrast_std, clipped_ratio, nearest_seed)

        reject_reason: Optional[str] = None
        if contrast_std < self.min_contrast_std:
            self.stats.rejected_low_contrast += 1
            reject_reason = "low_contrast"
        elif sharpness < self.min_sharpness:
            self.stats.rejected_blurry += 1
            reject_reason = "blurry"
        elif clipped_ratio > self.max_clipped_ratio:
            self.stats.rejected_clipped += 1
            reject_reason = "clipped_exposure"
        elif (
            nearest_seed is not None
            and self.min_seed_hash_distance > 0
            and nearest_seed < self.min_seed_hash_distance
        ):
            self.stats.rejected_near_seed += 1
            reject_reason = "near_seed_duplicate"
        elif (
            nearest_kept is not None
            and self.min_hash_distance > 0
            and nearest_kept < self.min_hash_distance
        ):
            self.stats.rejected_duplicate += 1
            reject_reason = "duplicate"

        accepted = reject_reason is None
        if accepted:
            self.kept_hashes.append(dhash)
            self.stats.accepted += 1

        return QualityMetrics(
            dhash=dhash,
            dhash_hex=dhash_hex,
            contrast_std=round(contrast_std, 2),
            sharpness=round(sharpness, 2),
            clipped_ratio=round(clipped_ratio, 4),
            realism_score=realism_score,
            nearest_seed_distance=nearest_seed,
            nearest_kept_distance=nearest_kept,
            accepted=accepted,
            reject_reason=reject_reason,
        )
