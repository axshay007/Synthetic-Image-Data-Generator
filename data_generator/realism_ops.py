"""Physics-based realism operations for natural, camera-authentic image synthesis.

Pure Pillow + Python stdlib implementation (zero NumPy/GPU required).
Applies subtle real-world optical, lighting, surface, and camera ISP effects so
expanded datasets look like distinct real photographs rather than flat crops:

- Smooth elastic surface deformation (organic contour variation via Pillow MESH)
- Directional lighting & radial shadow/flash gradients
- Color temperature (white balance) shift (warm tungsten <-> cool daylight)
- Subtle optical lens vignetting
- Signal-aware camera noise + optional JPEG compression artifacts
- Cross-seed luminance/color tone transfer (matches lighting/skin tone across seeds)
"""

from __future__ import annotations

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


def apply_elastic_mesh_warp(
    img: Image.Image,
    rng: random.Random,
    grid_cells: int = 4,
    strength: float = 0.045,
) -> Image.Image:
    """Apply a smooth, organic displacement field using Pillow MESH transform.

    Simulates subtle curvature of skin/surfaces and minor pose/shape variation
    without harsh straight-line affine seams.
    """
    w, h = img.size
    max_dx = max(1.0, w * strength)
    max_dy = max(1.0, h * strength)

    # Create perturbed interior grid vertices; keep outer border anchored/mild
    # so we never pull blank borders into the frame.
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
                dx = rng.uniform(-max_dx, max_dx)
                dy = rng.uniform(-max_dy, max_dy)
                row.append((base_x + dx, base_y + dy))
        pts.append(row)

    mesh = []
    for gy in range(grid_cells):
        for gx in range(grid_cells):
            x0 = int(round((gx / grid_cells) * w))
            y0 = int(round((gy / grid_cells) * h))
            x1 = int(round(((gx + 1) / grid_cells) * w))
            y1 = int(round(((gy + 1) / grid_cells) * h))
            # Source quad: (nw, sw, se, ne)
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
) -> Image.Image:
    """Apply a smooth directional or radial illumination gradient (lamp/flash)."""
    w, h = img.size
    rgb = img.convert("RGB")

    # Build low-res gradient mask (fast) and bicubic-upsample for silk-smooth falloff
    gw, gh = 24, 24
    mask_img = Image.new("L", (gw, gh))
    mode = rng.choice(("linear", "radial"))
    strength = rng.uniform(0.08, max_strength)

    if mode == "linear":
        angle = rng.uniform(0, 2 * math.pi)
        dx = math.cos(angle)
        dy = math.sin(angle)
        vals = []
        for y in range(gh):
            ny = (y / (gh - 1)) * 2.0 - 1.0
            for x in range(gw):
                nx = (x / (gw - 1)) * 2.0 - 1.0
                proj = (nx * dx + ny * dy) / 1.414
                # Center gain around 1.0 -> mapped onto byte [0..255] with 128 = neutral
                gain = 1.0 + proj * strength
                vals.append(_clamp_u8(gain * 128.0))
    else:
        cx = rng.uniform(0.2, 0.8)
        cy = rng.uniform(0.2, 0.8)
        bright_center = rng.random() < 0.65
        vals = []
        for y in range(gh):
            ny = y / (gh - 1)
            for x in range(gw):
                nx = x / (gw - 1)
                dist = math.hypot(nx - cx, ny - cy)
                falloff = min(1.0, dist / 0.95)
                gain = (1.0 + strength * 0.6 - falloff * strength) if bright_center else (1.0 - strength * 0.5 + falloff * strength)
                vals.append(_clamp_u8(gain * 128.0))

    mask_img.putdata(vals)
    gain_map = mask_img.resize((w, h), Image.Resampling.BICUBIC)
    gain_rgb = gain_map.convert("RGB")
    # Multiply against (gain * 2) via ImageChops: pixel * (g / 128) = (pixel * g * 2) / 255
    # To avoid darkening on neutral 128, split into additive bright/dark offset using blend
    lut = [min(255, int(round(i * 1.992))) for i in range(256)]
    if gain_map.mode == "L":
        scaled_l = gain_map.point(lut)
        # Apply soft illumination modulation with clamp
        px = rgb.get_flattened_data() if hasattr(rgb, "get_flattened_data") else rgb.getdata()
        gp = gain_map.get_flattened_data() if hasattr(gain_map, "get_flattened_data") else gain_map.getdata()
        out = [
            (
                _clamp_u8(r * (g / 128.0)),
                _clamp_u8(gr * (g / 128.0)),
                _clamp_u8(b * (g / 128.0)),
            )
            for (r, gr, b), g in zip(px, gp)
        ]
        result = Image.new("RGB", (w, h))
        result.putdata(out)
        return result
    return ImageChops.multiply(rgb, gain_rgb)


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
    r, g, b = img.convert("RGB").split()
    r = r.point(lambda x: _clamp_u8(x * r_gain))
    g = g.point(lambda x: _clamp_u8(x * g_gain))
    b = b.point(lambda x: _clamp_u8(x * b_gain))
    return Image.merge("RGB", (r, g, b))


def apply_vignette(
    img: Image.Image,
    rng: random.Random,
    max_darkening: float = 0.22,
) -> Image.Image:
    """Apply subtle natural camera-lens vignetting near the corners."""
    w, h = img.size
    strength = rng.uniform(0.06, max_darkening)
    gw, gh = 24, 24
    vals = []
    for y in range(gh):
        ny = (y / (gh - 1)) * 2.0 - 1.0
        for x in range(gw):
            nx = (x / (gw - 1)) * 2.0 - 1.0
            r2 = nx * nx + ny * ny
            factor = max(0.55, 1.0 - strength * (r2 / 2.0) ** 1.35)
            vals.append(_clamp_u8(factor * 255.0))
    mask = Image.new("L", (gw, gh))
    mask.putdata(vals)
    mask = mask.resize((w, h), Image.Resampling.BICUBIC)
    return ImageChops.multiply(img.convert("RGB"), mask.convert("RGB"))


def apply_camera_jpeg_and_noise(
    img: Image.Image,
    rng: random.Random,
    max_noise: float = 5.5,
    jpeg_quality_range: Tuple[int, int] = (74, 95),
) -> Image.Image:
    """Simulate subtle smartphone sensor noise and JPEG re-encoding."""
    w, h = img.size
    rgb = img.convert("RGB")
    if max_noise > 0 and w * h <= 256 * 256:
        sigma = rng.uniform(1.2, max_noise)
        data = rgb.get_flattened_data() if hasattr(rgb, "get_flattened_data") else rgb.getdata()
        out = []
        for r, g, b in data:
            # Shot-like weighting: slightly more visible in darker midtones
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
    """Match per-channel mean/std from reference seed onto source structure.

    Produces realistic cross-seed skin-tone and ambient-lighting combinations
    while preserving the pathology/object geometry of ``source``.
    """
    src = source.convert("RGB")
    ref = reference.convert("RGB")
    src_stat = ImageStat.Stat(src)
    ref_stat = ImageStat.Stat(ref)

    channels_out: List[Image.Image] = []
    alpha = max(0.0, min(1.0, strength))
    for ch_idx, ch in enumerate(src.split()):
        s_mean = src_stat.mean[ch_idx]
        s_std = max(1.0, src_stat.stddev[ch_idx])
        r_mean = ref_stat.mean[ch_idx]
        r_std = max(1.0, ref_stat.stddev[ch_idx])
        # Dampen extreme contrast transfer ratios so skin colors stay natural
        ratio = max(0.72, min(1.38, r_std / s_std))
        target_mean = s_mean * (1.0 - alpha) + r_mean * alpha
        target_ratio = 1.0 * (1.0 - alpha) + ratio * alpha
        lut = [
            _clamp_u8((x - s_mean) * target_ratio + target_mean)
            for x in range(256)
        ]
        channels_out.append(ch.point(lut))

    return Image.merge("RGB", tuple(channels_out))


def apply_realistic_local_contrast(
    img: Image.Image,
    rng: random.Random,
    amount_range: Tuple[float, float] = (0.88, 1.16),
) -> Image.Image:
    """Gentle midtone gamma modulation for authentic exposure diversity."""
    gamma = rng.uniform(*amount_range)
    lut = [_clamp_u8(255.0 * ((i / 255.0) ** gamma)) for i in range(256)]
    return img.convert("RGB").point(lut * 3)
