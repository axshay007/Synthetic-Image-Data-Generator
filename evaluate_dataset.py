#!/usr/bin/env python3
"""Forensic Dataset Worthiness Auditor for Synthetic Image Datasets.

Inspects any exported ZIP archive or output folder (with manifest.csv) and
answers honestly:
  1. Are these truly AI-generated (GAN/Diffusion) or transformed seed copies?
  2. How many unique source identities/subjects actually exist behind filenames?
  3. Which images are ruined by black triangles, white/black borders, clipping,
     or blur — and should be DROPPED before training?
  4. Are there near-duplicate clusters among the generated images?
  5. What is the overall Dataset Worthiness Score (0-100) and verdict?

Usage:
    python3 evaluate_dataset.py path/to/synthetic_dataset.zip --output_dir audit_report
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import statistics
import tempfile
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple
from PIL import Image, ImageDraw, ImageFont, ImageStat

from data_generator.quality_filter import (
    _pixels,
    compute_clipped_ratio,
    compute_contrast_std,
    compute_dhash,
    compute_sharpness,
    hamming_distance,
)


def extract_root_parent(filename: str) -> str:
    """Strip common Keras ImageDataGenerator / ' - Copy' suffixes without merging distinct subjects."""
    stem = os.path.splitext(os.path.basename(filename or "unknown"))[0]
    stem = re.sub(r"\s*-\s*copy(\s*\(\d+\))?", "", stem, flags=re.IGNORECASE)
    stem = re.sub(r"_0_\d+$", "", stem)
    return stem.strip(" _-") or "unknown"


def compute_dead_border_metrics(image: Image.Image) -> Dict[str, float]:
    """Detect solid/tinted dark rotation triangles and uniform white/black padding borders.

    Checks both near-black/near-white pixel ratios AND locally flat dark regions
    so triangles tinted by tone transfer (e.g. RGB ~18,12,8) are still caught.
    """
    rgb = image.convert("RGB")
    w, h = rgb.size
    px = _pixels(rgb)
    total = max(1, len(px))

    near_black = sum(1 for r, g, b in px if r <= 28 and g <= 28 and b <= 28)
    near_white = sum(1 for r, g, b in px if r >= 245 and g >= 245 and b >= 245)

    # Check the 4 outer corner squares (16% of width/height each) for flatness or dark/white fill
    cw = max(6, int(w * 0.16))
    ch = max(6, int(h * 0.16))
    corner_ranges = [
        (range(0, ch), range(0, cw)),
        (range(0, ch), range(w - cw, w)),
        (range(h - ch, h), range(0, cw)),
        (range(h - ch, h), range(w - cw, w)),
    ]
    flat_dark_corners = 0
    flat_light_corners = 0
    corner_total = 0
    corner_dead = 0

    for ys, xs in corner_ranges:
        lumas = []
        for y in ys:
            row = y * w
            for x in xs:
                r, g, b = px[row + x]
                lum = 0.299 * r + 0.587 * g + 0.114 * b
                lumas.append(lum)
                corner_total += 1
                if lum <= 30.0 or lum >= 245.0:
                    corner_dead += 1
        c_mean = sum(lumas) / max(1, len(lumas))
        c_std = (sum((v - c_mean) ** 2 for v in lumas) / max(1, len(lumas))) ** 0.5
        if c_mean <= 42.0 and c_std <= 14.0:
            flat_dark_corners += 1
        elif c_mean >= 235.0 and c_std <= 12.0:
            flat_light_corners += 1

    # Also detect locally uniform dark tiles across the full frame (catches huge rotated triangles)
    tile_sz = max(8, w // 8)
    flat_dark_tiles = 0
    total_tiles = 0
    for ty in range(0, h - tile_sz + 1, tile_sz):
        for tx in range(0, w - tile_sz + 1, tile_sz):
            t_luma = []
            for y in range(ty, ty + tile_sz):
                row = y * w
                for x in range(tx, tx + tile_sz):
                    r, g, b = px[row + x]
                    t_luma.append(0.299 * r + 0.587 * g + 0.114 * b)
            tm = sum(t_luma) / len(t_luma)
            ts = (sum((v - tm) ** 2 for v in t_luma) / len(t_luma)) ** 0.5
            total_tiles += 1
            if tm <= 42.0 and ts <= 9.0:
                flat_dark_tiles += 1

    flat_dark_pct = round(flat_dark_tiles / max(1, total_tiles) * 100.0, 2)
    return {
        "black_pct": round(near_black / total * 100.0, 2),
        "white_pct": round(near_white / total * 100.0, 2),
        "flat_dark_tile_pct": flat_dark_pct,
        "flat_dark_corners": flat_dark_corners,
        "flat_light_corners": flat_light_corners,
        "corner_dead_pct": round(corner_dead / max(1, corner_total) * 100.0, 2),
    }


def _classify_image(row: Dict, dead: Dict[str, float], sharpness: float, contrast: float, clipped: float) -> Tuple[str, List[str]]:
    reasons: List[str] = []
    status = "KEEP"

    # Hard failures (DROP)
    if dead["black_pct"] >= 18.0 or dead["flat_dark_tile_pct"] >= 15.0 or dead["flat_dark_corners"] >= 3:
        pct = max(dead["black_pct"], dead["flat_dark_tile_pct"])
        reasons.append(f"heavy_dark_border({pct:.0f}%)")
        status = "DROP"
    elif dead["white_pct"] >= 25.0:
        reasons.append(f"heavy_white_padding({dead['white_pct']:.0f}%)")
        status = "DROP"
    if clipped >= 0.18:
        reasons.append(f"severe_clipping({clipped*100:.0f}%)")
        status = "DROP"
    if sharpness < 2.0:
        reasons.append(f"too_blurry({sharpness:.1f})")
        status = "DROP"
    if contrast < 8.0:
        reasons.append(f"flat_low_contrast({contrast:.1f})")
        status = "DROP"

    # Soft warnings (CAUTION)
    if status != "DROP":
        if dead["black_pct"] >= 7.0 or dead["flat_dark_tile_pct"] >= 6.0 or dead["flat_dark_corners"] >= 1:
            pct = max(dead["black_pct"], dead["flat_dark_tile_pct"])
            reasons.append(f"dark_triangles({pct:.0f}%)")
            status = "CAUTION"
        if dead["corner_dead_pct"] >= 30.0 and not any("dark" in r for r in reasons):
            reasons.append(f"dead_corners({dead['corner_dead_pct']:.0f}%)")
            status = "CAUTION"
        if clipped >= 0.10:
            reasons.append(f"high_clipping({clipped*100:.0f}%)")
            status = "CAUTION"
        if sharpness < 6.0:
            reasons.append(f"soft_focus({sharpness:.1f})")
            status = "CAUTION"

    return status, reasons


def _build_flagged_sheet(records: List[Dict], images: Dict[str, Image.Image], output_path: str) -> str:
    """Create a color-coded visual audit sheet: GREEN=KEEP, AMBER=CAUTION, RED=DROP."""
    cols = min(8, max(1, len(records)))
    rows_n = (len(records) + cols - 1) // cols
    tile = 124
    pad = 8
    header_h = 46

    canvas = Image.new("RGB", (cols * (tile + pad) + pad, header_h + rows_n * (tile + 20 + pad) + pad), (18, 20, 26))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    counts = Counter(r["verdict"] for r in records)
    draw.text(
        (pad, 14),
        f"Dataset Forensic Audit  |  KEEP={counts['KEEP']} (Green)   CAUTION={counts['CAUTION']} (Amber)   DROP={counts['DROP']} (Red)",
        fill=(235, 238, 245),
        font=font,
    )

    color_map = {
        "KEEP": (52, 211, 153),
        "CAUTION": (251, 191, 36),
        "DROP": (248, 113, 113),
    }

    for idx, rec in enumerate(records):
        cx = pad + (idx % cols) * (tile + pad)
        cy = header_h + (idx // cols) * (tile + 20 + pad)
        color = color_map[rec["verdict"]]
        im = images[rec["filename"]].resize((tile, tile), Image.Resampling.BICUBIC)
        canvas.paste(im, (cx, cy))
        draw.rectangle([cx - 1, cy - 1, cx + tile, cy + tile], outline=color, width=3)

        # Corner index & verdict badge
        draw.rectangle([cx + 4, cy + 4, cx + 52, cy + 19], fill=(15, 18, 24))
        draw.text((cx + 7, cy + 6), f"#{idx+1} {rec['verdict'][:4]}", fill=color, font=font)

        short_reason = rec["reasons"][0][:20] if rec["reasons"] else f"bk={rec['black_pct']:.0f}% sh={rec['sharpness']:.0f}"
        draw.text((cx + 2, cy + tile + 4), short_reason, fill=color, font=font)

    canvas.save(output_path)
    return output_path


def audit_directory(data_dir: str, output_dir: str) -> Dict:
    os.makedirs(output_dir, exist_ok=True)
    manifest_path = os.path.join(data_dir, "manifest.csv")
    summary_path = os.path.join(data_dir, "summary_report.json")

    if not os.path.isfile(manifest_path):
        raise FileNotFoundError(f"manifest.csv not found in {data_dir}")

    summary_meta = {}
    if os.path.isfile(summary_path):
        with open(summary_path, encoding="utf-8") as f:
            summary_meta = json.load(f)

    with open(manifest_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    records: List[Dict] = []
    images: Dict[str, Image.Image] = {}
    hashes: List[Tuple[int, str]] = []
    rgb_means: List[Tuple[float, float, float]] = []
    root_counts = Counter()
    source_counts = Counter()
    class_counts = Counter()

    for idx, row in enumerate(rows):
        rel = row["filename"].replace("\\", "/")
        img_path = os.path.join(data_dir, rel)
        if not os.path.isfile(img_path):
            continue
        with Image.open(img_path) as raw:
            im = raw.convert("RGB").copy()
        images[rel] = im

        dead = compute_dead_border_metrics(im)
        sharp = compute_sharpness(im)
        contrast = compute_contrast_std(im)
        clipped = compute_clipped_ratio(im)
        dh = compute_dhash(im)
        stat = ImageStat.Stat(im)
        rgb_means.append((stat.mean[0], stat.mean[1], stat.mean[2]))
        hashes.append((dh, rel))

        root = extract_root_parent(row.get("parent_image", ""))
        root_counts[root] += 1
        source_counts[row.get("source", "unknown")] += 1
        class_counts[row.get("class_name", "unknown")] += 1

        verdict, reasons = _classify_image(row, dead, sharp, contrast, clipped)
        records.append({
            "index": idx + 1,
            "filename": rel,
            "class_name": row.get("class_name", ""),
            "source": row.get("source", ""),
            "parent_image": row.get("parent_image", ""),
            "root_parent": root,
            "reported_realism_score": float(row["realism_score"]) if row.get("realism_score") else None,
            "sharpness": round(sharp, 2),
            "contrast_std": round(contrast, 2),
            "clipped_ratio": round(clipped, 4),
            "nearest_seed_distance": int(row["nearest_seed_distance"]) if row.get("nearest_seed_distance") else None,
            **dead,
            "verdict": verdict,
            "reasons": reasons,
        })

    # Pairwise perceptual diversity across ALL generated images
    pair_dists: List[int] = []
    near_dupes: List[Dict] = []
    for i in range(len(hashes)):
        for j in range(i + 1, len(hashes)):
            dist = hamming_distance(hashes[i][0], hashes[j][0])
            pair_dists.append(dist)
            if dist <= 8:
                near_dupes.append({"img_a": hashes[i][1], "img_b": hashes[j][1], "dhash_dist": dist})

    pair_dists_sorted = sorted(pair_dists)
    n = max(1, len(records))
    verdict_counts = Counter(r["verdict"] for r in records)

    # Identify true generation origin
    has_ai_gen = source_counts.get("gan", 0) > 0 or source_counts.get("diffusion", 0) > 0
    if has_ai_gen:
        origin_type = "ai_generative_synthesis"
        origin_verdict = "Contains true neural generative synthesis (GAN/Diffusion)."
    else:
        origin_type = "physics_augmentation_only"
        origin_verdict = (
            "NOT newly synthesized AI images — these are physics-based / geometric "
            "transformations of your uploaded seed images (no GAN or Diffusion ran)."
        )

    # Compute honest RGB tone spread
    r_vals = [m[0] for m in rgb_means] or [0.0]
    g_vals = [m[1] for m in rgb_means] or [0.0]
    b_vals = [m[2] for m in rgb_means] or [0.0]
    tone_spread = round((statistics.pstdev(r_vals) + statistics.pstdev(g_vals) + statistics.pstdev(b_vals)) / 3.0, 2)

    # Compute composite Dataset Worthiness Score (0-100)
    keep_ratio = verdict_counts["KEEP"] / n
    drop_ratio = verdict_counts["DROP"] / n
    unique_ratio = len(root_counts) / n  # 1.0 = every image has distinct base parent
    p10_dist = pair_dists_sorted[int(len(pair_dists_sorted) * 0.1)] if pair_dists_sorted else 0
    diversity_s = min(1.0, p10_dist / 18.0)
    # Penalize heavy reliance on duplicated/pre-augmented seeds
    lineage_s = min(1.0, unique_ratio / 0.50)

    worthiness_score = round(
        max(0.0, min(100.0, (0.45 * keep_ratio + 0.25 * lineage_s + 0.20 * diversity_s + 0.10 * (1.0 - drop_ratio)) * 100.0)),
        1,
    )
    if worthiness_score >= 78 and drop_ratio <= 0.10:
        overall_grade = "WORTH_USING"
    elif worthiness_score >= 52:
        overall_grade = "CAUTION_CLEAN_FIRST"
    else:
        overall_grade = "NOT_WORTH_AS_IS"

    sheet_path = os.path.join(output_dir, "audit_flagged_sheet.png")
    if records:
        _build_flagged_sheet(records, images, sheet_path)

    report = {
        "source_engine": summary_meta.get("engine", "unknown"),
        "source_options": summary_meta.get("options", {}),
        "total_images": len(records),
        "class_distribution": dict(class_counts),
        "source_distribution": dict(source_counts),
        "origin_type": origin_type,
        "origin_verdict": origin_verdict,
        "worthiness_score": worthiness_score,
        "overall_grade": overall_grade,
        "verdict_counts": {
            "KEEP": verdict_counts["KEEP"],
            "CAUTION": verdict_counts["CAUTION"],
            "DROP": verdict_counts["DROP"],
        },
        "lineage_audit": {
            "unique_root_parents": len(root_counts),
            "avg_images_per_root_parent": round(len(records) / max(1, len(root_counts)), 2),
            "top_repeated_parents": root_counts.most_common(10),
            "leakage_warning": (
                "Split train/val/test by root_parent BEFORE generating so variants of the "
                "same person/photo never appear in both train and validation!"
            ),
        },
        "artifact_audit": {
            "images_with_black_ge_5pct": sum(1 for r in records if r["black_pct"] >= 5.0),
            "images_with_black_ge_15pct": sum(1 for r in records if r["black_pct"] >= 15.0),
            "images_with_clipped_ge_15pct": sum(1 for r in records if r["clipped_ratio"] >= 0.15),
            "avg_black_pct": round(statistics.mean(r["black_pct"] for r in records), 2) if records else 0.0,
            "avg_clipped_pct": round(statistics.mean(r["clipped_ratio"] * 100 for r in records), 2) if records else 0.0,
        },
        "diversity_audit": {
            "pairwise_dhash_min": pair_dists_sorted[0] if pair_dists_sorted else None,
            "pairwise_dhash_p10": p10_dist,
            "pairwise_dhash_mean": round(statistics.mean(pair_dists), 2) if pair_dists else None,
            "near_duplicate_pair_count": len(near_dupes),
            "near_duplicate_pairs_sample": near_dupes[:10],
            "rgb_tone_spread": tone_spread,
        },
        "flagged_sheet_path": sheet_path,
        "images": records,
    }

    json_path = os.path.join(output_dir, "dataset_audit_report.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    md_lines = [
        "# Dataset Worthiness Audit Report",
        "",
        f"**Overall Verdict:** `{overall_grade}` — **Worthiness Score: `{worthiness_score} / 100`**",
        "",
        f"> **Are these truly AI-generated?**  \n> {origin_verdict}",
        "",
        "## 1. Summary Metrics",
        "",
        "| Parameter | Measured Value | Interpretation |",
        "| :--- | :--- | :--- |",
        f"| Total Images Audited | `{report['total_images']}` | Engine: `{report['source_engine']}` |",
        f"| Source Breakdown | `{report['source_distribution']}` | `realistic` / `augment` = transforms; `gan` / `diffusion` = neural synthesis |",
        f"| Class Label(s) | `{report['class_distribution']}` | Verify label matches your real dataset (e.g. `acne`, not default `injury`) |",
        f"| **KEEP / CAUTION / DROP** | **`{verdict_counts['KEEP']}` / `{verdict_counts['CAUTION']}` / `{verdict_counts['DROP']}`** | Drop red-flagged images before training |",
        f"| Unique Base Parent Photos | **`{len(root_counts)}`** (`{report['lineage_audit']['avg_images_per_root_parent']}×` avg each) | Low count means pre-augmented or duplicated input seeds |",
        f"| Images w/ ≥5% Black Padding | `{report['artifact_audit']['images_with_black_ge_5pct']}/{len(records)}` | `≥15%`: `{report['artifact_audit']['images_with_black_ge_15pct']}` |",
        f"| Images w/ ≥15% Clipped Pixels | `{report['artifact_audit']['images_with_clipped_ge_15pct']}/{len(records)}` | Overexposed / crushed areas |",
        f"| Pairwise dHash Diversity | min=`{report['diversity_audit']['pairwise_dhash_min']}`, p10=`{p10_dist}`, mean=`{report['diversity_audit']['pairwise_dhash_mean']}` | `<8` = visually very similar (`{len(near_dupes)}` pairs) |",
        f"| RGB Tone Spread | `{tone_spread}` | Higher = broader lighting/skin-tone coverage |",
        "",
        "## 2. Most Repeated Base Parent Identities",
        "",
        "| Base Parent Name | Generated Copies |",
        "| :--- | ---: |",
    ]
    for name, cnt in root_counts.most_common(10):
        md_lines.append(f"| `{name}` | `{cnt}` |")

    md_lines.extend([
        "",
        "## 3. Recommended Actions",
        "",
        "1. **Do NOT treat these as newly generated faces** — report them accurately as augmented/transformed copies unless run through Diffusion + LoRA or GAN.",
        "2. **Deduplicate your input seed folder FIRST** (remove Keras `_0_1234.jpeg` / `- Copy` rotated black-triangle images).",
        "3. **Disable vertical flip (`vflip`) for upright face/portrait datasets** (use the new `photoreal_face` preset!).",
        "4. **Drop all `DROP`-flagged images** (and review `CAUTION` images) using `audit_flagged_sheet.png`.",
        "5. **Group train/val splits by `root_parent`** so variants of the same person never leak across train and test.",
        "",
    ])

    md_path = os.path.join(output_dir, "DATASET_AUDIT.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit whether a generated dataset ZIP or folder is worth training on")
    parser.add_argument("input_path", type=str, help="Path to exported .zip file or directory containing manifest.csv")
    parser.add_argument("--output_dir", type=str, default="dataset_audit_output", help="Where to save report & flagged sheet")
    args = parser.parse_args()

    if zipfile.is_zipfile(args.input_path):
        with tempfile.TemporaryDirectory() as tmp:
            with zipfile.ZipFile(args.input_path) as zf:
                zf.extractall(tmp)
            report = audit_directory(tmp, args.output_dir)
    else:
        report = audit_directory(args.input_path, args.output_dir)

    print(f"Worthiness Score: {report['worthiness_score']} / 100  [{report['overall_grade']}]")
    print(f"Origin: {report['origin_verdict']}")
    print(f"KEEP / CAUTION / DROP: {report['verdict_counts']}")
    print(f"Unique base parent photos: {report['lineage_audit']['unique_root_parents']} (out of {report['total_images']} images)")
    print(f"Saved report to: {args.output_dir}/DATASET_AUDIT.md")
    print(f"Saved visual sheet to: {args.output_dir}/audit_flagged_sheet.png")


if __name__ == "__main__":
    main()
