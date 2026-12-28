from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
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


@dataclass
class QualityMetrics:
    """Quality & uniqueness metrics for a single candidate image."""

    dhash: int
    dhash_hex: str
    contrast_std: float
    sharpness: float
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
    rejected_near_seed: int = 0
    rejected_duplicate: int = 0

    def to_dict(self) -> Dict[str, int]:
        return {
            "evaluated": self.evaluated,
            "accepted": self.accepted,
            "rejected_low_contrast": self.rejected_low_contrast,
            "rejected_blurry": self.rejected_blurry,
            "rejected_near_seed": self.rejected_near_seed,
            "rejected_duplicate": self.rejected_duplicate,
        }


class QualityAndUniquenessFilter:
    """Filters corrupt, flat, blurry, memorized, and duplicate generated images."""

    def __init__(
        self,
        seed_images: List[Image.Image],
        min_contrast_std: float = 6.0,
        min_sharpness: float = 2.0,
        min_hash_distance: int = 3,
        min_seed_hash_distance: int = 1,
    ):
        self.min_contrast_std = min_contrast_std
        self.min_sharpness = min_sharpness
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
        dhash = compute_dhash(image)
        dhash_hex = f"{dhash:016x}"

        nearest_seed = min((hamming_distance(dhash, sh) for sh in self.seed_hashes), default=None)
        nearest_kept = min((hamming_distance(dhash, kh) for kh in self.kept_hashes), default=None)

        reject_reason: Optional[str] = None
        if contrast_std < self.min_contrast_std:
            self.stats.rejected_low_contrast += 1
            reject_reason = "low_contrast"
        elif sharpness < self.min_sharpness:
            self.stats.rejected_blurry += 1
            reject_reason = "blurry"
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
            nearest_seed_distance=nearest_seed,
            nearest_kept_distance=nearest_kept,
            accepted=accepted,
            reject_reason=reject_reason,
        )
