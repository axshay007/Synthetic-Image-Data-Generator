import math
import random
from dataclasses import dataclass
from typing import Optional, Tuple
from PIL import Image, ImageEnhance, ImageFilter

from .realism_ops import (
    apply_camera_jpeg_and_noise,
    apply_color_temperature_shift,
    apply_directional_lighting,
    apply_elastic_mesh_warp,
    apply_realistic_local_contrast,
    apply_vignette,
    transfer_color_tone,
)


@dataclass(frozen=True)
class AugmentationPreset:
    """Bounds for label-preserving image augmentations."""

    max_rotation_deg: float
    allow_hflip: bool
    allow_vflip: bool
    crop_scale_range: Tuple[float, float]
    brightness_range: Tuple[float, float]
    contrast_range: Tuple[float, float]
    color_range: Tuple[float, float]
    sharpness_range: Tuple[float, float]
    perspective_strength: float
    blur_prob: float
    max_blur_radius: float
    noise_prob: float
    noise_strength: float
    cutout_prob: float
    max_cutout_frac: float


PRESETS = {
    # Designed for camera-authentic medical/skin photography: zero artificial
    # cutout boxes, gentle natural optics, and subtle lighting/contour variety.
    "photoreal_medical": AugmentationPreset(
        max_rotation_deg=18.0,
        allow_hflip=True,
        allow_vflip=True,
        crop_scale_range=(0.76, 0.94),
        brightness_range=(0.88, 1.12),
        contrast_range=(0.90, 1.12),
        color_range=(0.90, 1.10),
        sharpness_range=(0.88, 1.25),
        perspective_strength=0.045,
        blur_prob=0.14,
        max_blur_radius=0.8,
        noise_prob=0.0,
        noise_strength=4.5,
        cutout_prob=0.0,
        max_cutout_frac=0.0,
    ),
    # Upright portrait/face preset (e.g., facial acne): disables vertical flip
    # and constrains rotation so faces are never flipped upside-down.
    "photoreal_face": AugmentationPreset(
        max_rotation_deg=12.0,
        allow_hflip=True,
        allow_vflip=False,
        crop_scale_range=(0.80, 0.95),
        brightness_range=(0.88, 1.10),
        contrast_range=(0.90, 1.12),
        color_range=(0.90, 1.10),
        sharpness_range=(0.90, 1.22),
        perspective_strength=0.035,
        blur_prob=0.10,
        max_blur_radius=0.7,
        noise_prob=0.0,
        noise_strength=4.0,
        cutout_prob=0.0,
        max_cutout_frac=0.0,
    ),
    # Conservative color/lighting & geometry so skin lesions, injuries, and fungal
    # infections keep clinically recognizable color and border characteristics.
    "medical_skin": AugmentationPreset(
        max_rotation_deg=25.0,
        allow_hflip=True,
        allow_vflip=True,
        crop_scale_range=(0.78, 0.98),
        brightness_range=(0.82, 1.18),
        contrast_range=(0.85, 1.18),
        color_range=(0.85, 1.15),
        sharpness_range=(0.80, 1.35),
        perspective_strength=0.06,
        blur_prob=0.18,
        max_blur_radius=1.1,
        noise_prob=0.22,
        noise_strength=8.0,
        cutout_prob=0.10,
        max_cutout_frac=0.14,
    ),
    # Stronger variety for general object/texture datasets.
    "general": AugmentationPreset(
        max_rotation_deg=35.0,
        allow_hflip=True,
        allow_vflip=False,
        crop_scale_range=(0.70, 0.98),
        brightness_range=(0.72, 1.28),
        contrast_range=(0.75, 1.30),
        color_range=(0.75, 1.25),
        sharpness_range=(0.70, 1.50),
        perspective_strength=0.10,
        blur_prob=0.22,
        max_blur_radius=1.4,
        noise_prob=0.28,
        noise_strength=11.0,
        cutout_prob=0.18,
        max_cutout_frac=0.18,
    ),
    # Minimal perturbation when preserving exact orientation/color is critical.
    "strict": AugmentationPreset(
        max_rotation_deg=12.0,
        allow_hflip=True,
        allow_vflip=False,
        crop_scale_range=(0.88, 0.99),
        brightness_range=(0.90, 1.10),
        contrast_range=(0.92, 1.10),
        color_range=(0.92, 1.08),
        sharpness_range=(0.90, 1.15),
        perspective_strength=0.03,
        blur_prob=0.08,
        max_blur_radius=0.7,
        noise_prob=0.10,
        noise_strength=5.0,
        cutout_prob=0.0,
        max_cutout_frac=0.0,
    ),
}


def _solve_perspective_coeffs(src_pts, dst_pts):
    """Solve 8-parameter perspective transform matrix without NumPy."""
    matrix = []
    rhs = []
    for (x, y), (u, v) in zip(src_pts, dst_pts):
        matrix.append([x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y])
        rhs.append(u)
        matrix.append([0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y])
        rhs.append(v)

    # Gaussian elimination with partial pivoting
    n = 8
    aug = [matrix[i] + [rhs[i]] for i in range(n)]
    for col in range(n):
        pivot_row = max(range(col, n), key=lambda r: abs(aug[r][col]))
        aug[col], aug[pivot_row] = aug[pivot_row], aug[col]
        pivot = aug[col][col]
        if abs(pivot) < 1e-12:
            return None
        for j in range(col, n + 1):
            aug[col][j] /= pivot
        for row in range(n):
            if row == col:
                continue
            factor = aug[row][col]
            for j in range(col, n + 1):
                aug[row][j] -= factor * aug[col][j]
    return [aug[i][n] for i in range(n)]


def _apply_perspective(img: Image.Image, strength: float, rng: random.Random) -> Image.Image:
    w, h = img.size
    dx = w * strength
    dy = h * strength
    dst = [(0.0, 0.0), (float(w), 0.0), (float(w), float(h)), (0.0, float(h))]
    src = [
        (rng.uniform(-dx, dx), rng.uniform(-dy, dy)),
        (w + rng.uniform(-dx, dx), rng.uniform(-dy, dy)),
        (w + rng.uniform(-dx, dx), h + rng.uniform(-dy, dy)),
        (rng.uniform(-dx, dx), h + rng.uniform(-dy, dy)),
    ]
    # Clamp slightly inward to avoid huge dark borders by reflecting crop box later
    coeffs = _solve_perspective_coeffs(dst, src)
    if coeffs is None:
        return img
    return img.transform(
        (w, h),
        Image.Transform.PERSPECTIVE,
        coeffs,
        resample=Image.Resampling.BICUBIC,
        fillcolor=_mean_border_color(img),
    )


def _mean_border_color(img: Image.Image) -> Tuple[int, int, int]:
    """Compute average edge color so rotated/warped borders blend naturally."""
    thumb = img.resize((16, 16), Image.Resampling.BILINEAR)
    px = thumb.load()
    r_sum = g_sum = b_sum = count = 0
    for i in range(16):
        for (x, y) in ((i, 0), (i, 15), (0, i), (15, i)):
            r, g, b = px[x, y]
            r_sum += r
            g_sum += g
            b_sum += b
            count += 1
    return (r_sum // count, g_sum // count, b_sum // count)


def _apply_random_crop(img: Image.Image, scale_range: Tuple[float, float], rng: random.Random) -> Image.Image:
    w, h = img.size
    scale = rng.uniform(*scale_range)
    cw = max(8, int(round(w * scale)))
    ch = max(8, int(round(h * scale)))
    left = rng.randint(0, max(0, w - cw))
    top = rng.randint(0, max(0, h - ch))
    return img.crop((left, top, left + cw, top + ch)).resize((w, h), Image.Resampling.BICUBIC)


def _apply_additive_noise(img: Image.Image, strength: float, rng: random.Random) -> Image.Image:
    """Apply subtle Gaussian-like sensor noise without requiring NumPy."""
    w, h = img.size
    sigma = rng.uniform(strength * 0.35, strength)
    # Build a small random perturbation tile & composite for fast CPU execution
    noise_vals = []
    # For small/medium sizes, direct per-pixel jitter gives authentic texture
    if w * h <= 256 * 256:
        data = img.get_flattened_data() if hasattr(img, "get_flattened_data") else img.getdata()
        out = []
        for r, g, b in data:
            n = int(rng.gauss(0.0, sigma))
            out.append((
                0 if r + n < 0 else (255 if r + n > 255 else r + n),
                0 if g + n < 0 else (255 if g + n > 255 else g + n),
                0 if b + n < 0 else (255 if b + n > 255 else b + n),
            ))
        noisy = Image.new("RGB", (w, h))
        noisy.putdata(out)
        return noisy

    # Tile-based blend for large images
    tile_size = 128
    tile = Image.new("RGB", (tile_size, tile_size))
    tile.putdata([
        (
            max(0, min(255, int(128 + rng.gauss(0.0, sigma * 2)))),
            max(0, min(255, int(128 + rng.gauss(0.0, sigma * 2)))),
            max(0, min(255, int(128 + rng.gauss(0.0, sigma * 2)))),
        )
        for _ in range(tile_size * tile_size)
    ])
    tile = tile.resize((w, h), Image.Resampling.BILINEAR)
    return Image.blend(img, tile, alpha=min(0.08, sigma / 180.0))


def _apply_cutout(img: Image.Image, max_frac: float, rng: random.Random) -> Image.Image:
    w, h = img.size
    cw = max(4, int(w * rng.uniform(max_frac * 0.4, max_frac)))
    ch = max(4, int(h * rng.uniform(max_frac * 0.4, max_frac)))
    left = rng.randint(0, max(0, w - cw))
    top = rng.randint(0, max(0, h - ch))
    fill = _mean_border_color(img)
    out = img.copy()
    patch = Image.new("RGB", (cw, ch), fill)
    out.paste(patch, (left, top))
    return out


class DomainAugmenter:
    """Domain-aware image augmentation generator using pure Pillow + stdlib."""

    def __init__(self, preset: str = "medical_skin", target_size: int = 128, seed: int = 42):
        if preset not in PRESETS:
            raise ValueError(f"Unknown preset '{preset}'. Choose from {tuple(PRESETS.keys())}")
        self.preset_name = preset
        self.preset = PRESETS[preset]
        self.target_size = target_size
        self.rng = random.Random(seed)

    def augment(
        self,
        image: Image.Image,
        reference_image: Optional[Image.Image] = None,
        enable_realism_ops: bool = False,
        enable_tone_transfer: bool = False,
        tone_transfer_strength: float = 0.45,
        use_fast_cache: bool = True,
    ) -> Image.Image:
        """Create a single randomized, label-preserving synthetic variant."""
        p = self.preset
        img = image.convert("RGB")
        if img.size != (self.target_size, self.target_size):
            img = img.resize((self.target_size, self.target_size), Image.Resampling.BICUBIC)

        # 0. Optional cross-seed skin/lighting tone transfer (before geometry)
        if enable_tone_transfer and reference_image is not None and self.rng.random() < 0.78:
            strength = self.rng.uniform(tone_transfer_strength * 0.45, tone_transfer_strength)
            img = transfer_color_tone(img, reference_image, strength=strength)

        # 1. Flips
        if p.allow_hflip and self.rng.random() < 0.5:
            img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        if p.allow_vflip and self.rng.random() < 0.5:
            img = img.transpose(Image.Transpose.FLIP_TOP_BOTTOM)

        # 2. Rotation with natural edge fill (+ interior trim in realism mode to avoid flat corners)
        angle = self.rng.uniform(-p.max_rotation_deg, p.max_rotation_deg)
        if abs(angle) > 0.5:
            fill = _mean_border_color(img)
            img = img.rotate(angle, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=fill)
            if enable_realism_ops:
                rad = math.radians(abs(angle))
                denom = math.cos(rad) + math.sin(rad)
                safe_scale = max(0.72, min(0.96, 1.0 / max(1.0, denom)))
                w, h = img.size
                cw = max(8, int(w * safe_scale))
                ch = max(8, int(h * safe_scale))
                left = (w - cw) // 2
                top = (h - ch) // 2
                img = img.crop((left, top, left + cw, top + ch)).resize((w, h), Image.Resampling.BICUBIC)

        # 3. Organic elastic surface deformation (simulates curved tissue / pose variation)
        if enable_realism_ops and self.rng.random() < 0.75:
            img = apply_elastic_mesh_warp(img, self.rng, grid_cells=4, strength=0.042)

        # 4. Subtle perspective warp (simulates camera angle variation)
        if p.perspective_strength > 0 and self.rng.random() < (0.45 if enable_realism_ops else 0.55):
            img = _apply_perspective(img, p.perspective_strength, self.rng)

        # 5. Random zoom/crop (simulates distance & framing shifts)
        if self.rng.random() < 0.85:
            img = _apply_random_crop(img, p.crop_scale_range, self.rng)

        # 6. Photometric variations (simulates different lighting/cameras)
        img = ImageEnhance.Brightness(img).enhance(self.rng.uniform(*p.brightness_range))
        img = ImageEnhance.Contrast(img).enhance(self.rng.uniform(*p.contrast_range))
        img = ImageEnhance.Color(img).enhance(self.rng.uniform(*p.color_range))
        img = ImageEnhance.Sharpness(img).enhance(self.rng.uniform(*p.sharpness_range))

        # 7. Real-world lighting gradient, white balance, gamma & lens vignette
        if enable_realism_ops:
            if self.rng.random() < 0.80:
                img = apply_directional_lighting(img, self.rng, max_strength=0.22, use_fast_cache=use_fast_cache)
            if self.rng.random() < 0.65:
                img = apply_color_temperature_shift(img, self.rng, max_shift=0.075)
            if self.rng.random() < 0.60:
                img = apply_realistic_local_contrast(img, self.rng, amount_range=(0.88, 1.15), use_fast_cache=use_fast_cache)
            if self.rng.random() < 0.55:
                img = apply_vignette(img, self.rng, max_darkening=0.18, use_fast_cache=use_fast_cache)

        # 8. Mild blur or micro-noise
        if self.rng.random() < p.blur_prob:
            radius = self.rng.uniform(0.3, p.max_blur_radius)
            img = img.filter(ImageFilter.GaussianBlur(radius=radius))

        if enable_realism_ops:
            if self.rng.random() < 0.72:
                img = apply_camera_jpeg_and_noise(img, self.rng, max_noise=4.2, use_fast_cache=use_fast_cache)
        elif self.rng.random() < p.noise_prob:
            img = _apply_additive_noise(img, p.noise_strength, self.rng)

        # 9. Occasional small cutout (disabled in photoreal_medical preset)
        if not enable_realism_ops and p.cutout_prob > 0 and self.rng.random() < p.cutout_prob:
            img = _apply_cutout(img, p.max_cutout_frac, self.rng)

        # Ensure final dimensions strictly match target_size
        if img.size != (self.target_size, self.target_size):
            img = img.resize((self.target_size, self.target_size), Image.Resampling.BICUBIC)

        return img
