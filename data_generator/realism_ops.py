"""Physics-based realism operations for natural, camera-authentic image synthesis.

Pure Pillow + Python stdlib implementation (zero NumPy/GPU required).
Includes deterministic precomputed caches (gamma LUTs, quantized vignette masks,
and a reusable camera-noise tile bank) so hot-path synthesis stays fast and
reproducible on CPU — with toggleable uncached path for A/B benchmarking.
"""

from __future__ import annotations

import functools
import io
import math
import random
from typing import List, Tuple
from PIL import Image, ImageChops, ImageStat


def _clamp_u8(v: float) -> int:
    if v <= 0.0:
        return 0
    if v >= 255.0:
        return 255
    return int(round(v))


@functools.lru_cache(maxsize=64)
def _cached_gamma_lut(gamma_q: float) -> Tuple[int, ...]:
    """Deterministic cached gamma LUT (quantized to 0.02 increments)."""
    lut = [_clamp_u8(255.0 * ((i / 255.0) ** gamma_q)) for i in range(256)]
    return tuple(lut * 3)


@functools.lru_cache(maxsize=64)
def _cached_vignette_mask(size: Tuple[int, int], strength_q: float) -> Image.Image:
    """Precompute and cache smooth optical vignetting RGB mask at target resolution."""
    w, h = size
    gw, gh = 24, 24
    vals = []
    for y in range(gh):
        ny = (y / (gh - 1)) * 2.0 - 1.0
        for x in range(gw):
            nx = (x / (gw - 1)) * 2.0 - 1.0
            r2 = nx * nx + ny * ny
            factor = max(0.55, 1.0 - strength_q * (r2 / 2.0) ** 1.35)
            vals.append(_clamp_u8(factor * 255.0))
    mask = Image.new("L", (gw, gh))
    mask.putdata(vals)
    return mask.resize((w, h), Image.Resampling.BICUBIC).convert("RGB")


@functools.lru_cache(maxsize=64)
def _cached_lighting_map(
    size: Tuple[int, int],
    mode: str,
    angle_bin: int,
    cx_q: float,
    cy_q: float,
    strength_q: float,
    bright_center: bool,
) -> Tuple[Image.Image, Image.Image]:
    """Return cached (multiply_mask_rgb, highlight_add_rgb) pair for C-level compositing."""
    w, h = size
    gw, gh = 24, 24
    mul_vals = []
    add_vals = []

    if mode == "linear":
        angle = (angle_bin / 12.0) * 2.0 * math.pi
        dx = math.cos(angle)
        dy = math.sin(angle)
        for y in range(gh):
            ny = (y / (gh - 1)) * 2.0 - 1.0
            for x in range(gw):
                nx = (x / (gw - 1)) * 2.0 - 1.0
                proj = (nx * dx + ny * dy) / 1.414
                delta = proj * strength_q
                if delta >= 0:
                    mul_vals.append(255)
                    add_vals.append(_clamp_u8(delta * 165.0))
                else:
                    mul_vals.append(_clamp_u8((1.0 + delta) * 255.0))
                    add_vals.append(0)
    else:
        for y in range(gh):
            ny = y / (gh - 1)
            for x in range(gw):
                nx = x / (gw - 1)
                dist = math.hypot(nx - cx_q, ny - cy_q)
                falloff = min(1.0, dist / 0.95)
                delta = (
                    (strength_q * 0.6 - falloff * strength_q)
                    if bright_center
                    else (-strength_q * 0.5 + falloff * strength_q)
                )
                if delta >= 0:
                    mul_vals.append(255)
                    add_vals.append(_clamp_u8(delta * 165.0))
                else:
                    mul_vals.append(_clamp_u8((1.0 + delta) * 255.0))
                    add_vals.append(0)

    mul_img = Image.new("L", (gw, gh))
    mul_img.putdata(mul_vals)
    add_img = Image.new("L", (gw, gh))
    add_img.putdata(add_vals)
    return (
        mul_img.resize((w, h), Image.Resampling.BICUBIC).convert("RGB"),
        add_img.resize((w, h), Image.Resampling.BICUBIC).convert("RGB"),
    )


@functools.lru_cache(maxsize=1)
def _noise_tile_bank() -> Tuple[Image.Image, ...]:
    """Deterministic bank of 4 reusable 160x160 neutral-gray sensor-noise tiles."""
    bank = []
    for seed in (101, 202, 303, 404):
        rng = random.Random(seed)
        size = 160
        data = []
        for _ in range(size * size):
            luma = rng.gauss(0.0, 22.0)
            cr = rng.gauss(0.0, 5.5)
            cb = rng.gauss(0.0, 5.5)
            data.append((
                _clamp_u8(128.0 + luma + cr),
                _clamp_u8(128.0 + luma),
                _clamp_u8(128.0 + luma + cb),
            ))
        tile = Image.new("RGB", (size, size))
        tile.putdata(data)
        bank.append(tile)
    return tuple(bank)


def clear_realism_caches() -> None:
    """Clear precomputed LUT/mask caches (useful for cold-vs-warm benchmarks)."""
    _cached_gamma_lut.cache_clear()
    _cached_vignette_mask.cache_clear()
    _cached_lighting_map.cache_clear()
    _noise_tile_bank.cache_clear()


def apply_elastic_mesh_warp(
    img: Image.Image,
    rng: random.Random,
    grid_cells: int = 4,
    strength: float = 0.045,
) -> Image.Image:
    """Apply a smooth, organic displacement field using Pillow MESH transform."""
    w, h = img.size
    max_dx = max(1.0, w * strength)
    max_dy = max(1.0, h * strength)

    pts = []
    for gy in range(grid_cells + 1):
        row = []
        for gx in range(grid_cells + 1):
            base_x = (gx / grid_cells) * w
            base_y = (gy / grid_cells) * h
            is_border = gx == 0 or gx == grid_cells or gy == 0 or gy == grid_cells
            if is_border:
                row.append((base_x, base_y))
            else:
                row.append((base_x + rng.uniform(-max_dx, max_dx), base_y + rng.uniform(-max_dy, max_dy)))
        pts.append(row)

    mesh = []
    for gy in range(grid_cells):
        for gx in range(grid_cells):
            x0 = int(round((gx / grid_cells) * w))
            y0 = int(round((gy / grid_cells) * h))
            x1 = int(round(((gx + 1) / grid_cells) * w))
            y1 = int(round(((gy + 1) / grid_cells) * h))
            nw = pts[gy][gx]
            ne = pts[gy][gx + 1]
            se = pts[gy + 1][gx + 1]
            sw = pts[gy + 1][gx]
            mesh.append(((x0, y0, x1, y1), (nw[0], nw[1], sw[0], sw[1], se[0], se[1], ne[0], ne[1])))

    return img.transform((w, h), Image.Transform.MESH, mesh, resample=Image.Resampling.BICUBIC)


def apply_directional_lighting(
    img: Image.Image,
    rng: random.Random,
    max_strength: float = 0.24,
    use_fast_cache: bool = True,
) -> Image.Image:
    """Apply a smooth directional or radial illumination gradient (lamp/flash)."""
    rgb = img.convert("RGB")
    mode = rng.choice(("linear", "radial"))
    strength = rng.uniform(0.08, max_strength)

    if use_fast_cache:
        angle_bin = rng.randint(0, 11)
        cx_q = round(rng.uniform(0.2, 0.8) * 5) / 5.0
        cy_q = round(rng.uniform(0.2, 0.8) * 5) / 5.0
        strength_q = round(strength * 20) / 20.0
        bright_center = rng.random() < 0.65
        mul_mask, add_mask = _cached_lighting_map(
            rgb.size, mode, angle_bin, cx_q, cy_q, strength_q, bright_center
        )
        shaded = ImageChops.multiply(rgb, mul_mask)
        return ImageChops.add(shaded, add_mask)

    # Uncached per-pixel Python fallback (kept for reproducible before/after benchmarking)
    w, h = rgb.size
    gw, gh = 24, 24
    mask_img = Image.new("L", (gw, gh))
    if mode == "linear":
        angle = rng.uniform(0, 2 * math.pi)
        dx, dy = math.cos(angle), math.sin(angle)
        vals = [
            _clamp_u8((1.0 + ((((x / (gw - 1)) * 2 - 1) * dx + ((y / (gh - 1)) * 2 - 1) * dy) / 1.414) * strength) * 128.0)
            for y in range(gh)
            for x in range(gw)
        ]
    else:
        cx, cy = rng.uniform(0.2, 0.8), rng.uniform(0.2, 0.8)
        bright_center = rng.random() < 0.65
        vals = [
            _clamp_u8(
                (
                    (1.0 + strength * 0.6 - min(1.0, math.hypot(x / (gw - 1) - cx, y / (gh - 1) - cy) / 0.95) * strength)
                    if bright_center
                    else (1.0 - strength * 0.5 + min(1.0, math.hypot(x / (gw - 1) - cx, y / (gh - 1) - cy) / 0.95) * strength)
                )
                * 128.0
            )
            for y in range(gh)
            for x in range(gw)
        ]
    mask_img.putdata(vals)
    gain_map = mask_img.resize((w, h), Image.Resampling.BICUBIC)
    px = rgb.get_flattened_data() if hasattr(rgb, "get_flattened_data") else rgb.getdata()
    gp = gain_map.get_flattened_data() if hasattr(gain_map, "get_flattened_data") else gain_map.getdata()
    out = [(_clamp_u8(r * (g / 128.0)), _clamp_u8(gr * (g / 128.0)), _clamp_u8(b * (g / 128.0))) for (r, gr, b), g in zip(px, gp)]
    result = Image.new("RGB", (w, h))
    result.putdata(out)
    return result


def apply_color_temperature_shift(
    img: Image.Image,
    rng: random.Random,
    max_shift: float = 0.08,
) -> Image.Image:
    """Shift white balance gently between warm tungsten and cool daylight."""
    shift = rng.uniform(-max_shift, max_shift)
    r_gain = 1.0 + shift
    g_gain = 1.0 + shift * 0.12
    b_gain = 1.0 - shift
    lut_r = [_clamp_u8(i * r_gain) for i in range(256)]
    lut_g = [_clamp_u8(i * g_gain) for i in range(256)]
    lut_b = [_clamp_u8(i * b_gain) for i in range(256)]
    return img.convert("RGB").point(lut_r + lut_g + lut_b)


def apply_vignette(
    img: Image.Image,
    rng: random.Random,
    max_darkening: float = 0.22,
    use_fast_cache: bool = True,
) -> Image.Image:
    """Apply subtle natural camera-lens vignetting near the corners."""
    rgb = img.convert("RGB")
    strength = rng.uniform(0.06, max_darkening)
    if use_fast_cache:
        strength_q = round(strength * 25) / 25.0
        return ImageChops.multiply(rgb, _cached_vignette_mask(rgb.size, strength_q))

    w, h = rgb.size
    gw, gh = 24, 24
    vals = [
        _clamp_u8(max(0.55, 1.0 - strength * ((((x / (gw - 1)) * 2 - 1) ** 2 + ((y / (gh - 1)) * 2 - 1) ** 2) / 2.0) ** 1.35) * 255.0)
        for y in range(gh)
        for x in range(gw)
    ]
    mask = Image.new("L", (gw, gh))
    mask.putdata(vals)
    return ImageChops.multiply(rgb, mask.resize((w, h), Image.Resampling.BICUBIC).convert("RGB"))


def apply_camera_jpeg_and_noise(
    img: Image.Image,
    rng: random.Random,
    max_noise: float = 5.5,
    jpeg_quality_range: Tuple[int, int] = (74, 95),
    use_fast_cache: bool = True,
) -> Image.Image:
    """Simulate subtle smartphone sensor noise and JPEG re-encoding."""
    w, h = img.size
    rgb = img.convert("RGB")
    if max_noise > 0:
        sigma = rng.uniform(1.2, max_noise)
        if use_fast_cache:
            bank = _noise_tile_bank()
            tile = bank[rng.randrange(len(bank))]
            if rng.random() < 0.5:
                tile = tile.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            if rng.random() < 0.5:
                tile = tile.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            if tile.size[0] >= w and tile.size[1] >= h:
                ox = rng.randint(0, tile.size[0] - w)
                oy = rng.randint(0, tile.size[1] - h)
                crop_tile = tile.crop((ox, oy, ox + w, oy + h))
            else:
                crop_tile = tile.resize((w, h), Image.Resampling.BILINEAR)
            alpha = min(0.16, sigma / 28.0)
            # Soft-light style centered blend via Image.blend keeps tone neutral
            rgb = Image.blend(rgb, crop_tile, alpha=alpha)
        elif w * h <= 256 * 256:
            data = rgb.get_flattened_data() if hasattr(rgb, "get_flattened_data") else rgb.getdata()
            out = []
            for r, g, b in data:
                lum = (0.299 * r + 0.587 * g + 0.114 * b) / 255.0
                scale = 1.15 - 0.5 * lum
                luma_n = rng.gauss(0.0, sigma * scale)
                chroma_r = rng.gauss(0.0, sigma * 0.25)
                chroma_b = rng.gauss(0.0, sigma * 0.25)
                out.append((
                    _clamp_u8(r + luma_n + chroma_r),
                    _clamp_u8(g + luma_n),
                    _clamp_u8(b + luma_n + chroma_b),
                ))
            noisy = Image.new("RGB", (w, h))
            noisy.putdata(out)
            rgb = noisy

    if rng.random() < 0.6:
        buf = io.BytesIO()
        q = rng.randint(*jpeg_quality_range)
        rgb.save(buf, format="JPEG", quality=q)
        buf.seek(0)
        with Image.open(buf) as decoded:
            rgb = decoded.convert("RGB").copy()
    return rgb


def transfer_color_tone(
    source: Image.Image,
    reference: Image.Image,
    strength: float = 0.55,
) -> Image.Image:
    """Match per-channel mean/std from reference seed onto source structure."""
    src = source.convert("RGB")
    ref = reference.convert("RGB")
    src_stat = ImageStat.Stat(src)
    ref_stat = ImageStat.Stat(ref)

    lut_all: List[int] = []
    alpha = max(0.0, min(1.0, strength))
    for ch_idx in range(3):
        s_mean = src_stat.mean[ch_idx]
        s_std = max(1.0, src_stat.stddev[ch_idx])
        r_mean = ref_stat.mean[ch_idx]
        r_std = max(1.0, ref_stat.stddev[ch_idx])
        ratio = max(0.72, min(1.38, r_std / s_std))
        target_mean = s_mean * (1.0 - alpha) + r_mean * alpha
        target_ratio = 1.0 * (1.0 - alpha) + ratio * alpha
        lut_all.extend(_clamp_u8((x - s_mean) * target_ratio + target_mean) for x in range(256))

    # Single C-level RGB point() pass instead of split()+3x point()+merge()
    return src.point(lut_all)


def apply_realistic_local_contrast(
    img: Image.Image,
    rng: random.Random,
    amount_range: Tuple[float, float] = (0.88, 1.16),
    use_fast_cache: bool = True,
) -> Image.Image:
    """Gentle midtone gamma modulation for authentic exposure diversity."""
    gamma = rng.uniform(*amount_range)
    if use_fast_cache:
        gamma_q = round(gamma * 50) / 50.0
        return img.convert("RGB").point(_cached_gamma_lut(gamma_q))
    lut = [_clamp_u8(255.0 * ((i / 255.0) ** gamma)) for i in range(256)]
    return img.convert("RGB").point(lut * 3)
