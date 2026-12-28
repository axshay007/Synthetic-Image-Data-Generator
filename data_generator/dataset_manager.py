import os
from dataclasses import dataclass, field
from typing import Dict, List, Tuple
from PIL import Image, ImageOps


SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


@dataclass
class ClassAudit:
    """Summary statistics for a single class directory."""

    class_name: str
    valid_paths: List[str] = field(default_factory=list)
    corrupt_paths: List[str] = field(default_factory=list)
    widths: List[int] = field(default_factory=list)
    heights: List[int] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    @property
    def count(self) -> int:
        return len(self.valid_paths)

    def to_dict(self) -> Dict:
        return {
            "class_name": self.class_name,
            "valid_count": self.count,
            "corrupt_count": len(self.corrupt_paths),
            "corrupt_files": [os.path.basename(p) for p in self.corrupt_paths],
            "min_resolution": [min(self.widths), min(self.heights)] if self.widths else None,
            "max_resolution": [max(self.widths), max(self.heights)] if self.widths else None,
            "avg_resolution": (
                [round(sum(self.widths) / len(self.widths), 1),
                 round(sum(self.heights) / len(self.heights), 1)]
                if self.widths
                else None
            ),
            "warnings": list(self.warnings),
        }


def load_rgb_image(path: str, size: Tuple[int, int] | None = None) -> Image.Image:
    """Load an image, normalize EXIF orientation, convert to RGB, and optionally resize."""
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img)
        if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
            rgba = img.convert("RGBA")
            background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            rgb = Image.alpha_composite(background, rgba).convert("RGB")
        else:
            rgb = img.convert("RGB")
        if size is not None and rgb.size != size:
            rgb = rgb.resize(size, Image.Resampling.BICUBIC)
        return rgb.copy()


def _is_image_file(filename: str) -> bool:
    return os.path.splitext(filename)[1].lower() in SUPPORTED_EXTENSIONS


def audit_dataset(input_dir: str, min_gan_samples: int = 50) -> Dict[str, ClassAudit]:
    """Scan a flat or class-subdirectory dataset and validate every image.

    Supports both:
    - Multi-class layout: ``input_dir/<class_name>/*.jpg|png|...``
    - Single-class flat layout: ``input_dir/*.jpg|png|...`` (assigned class ``default``)
    """
    if not os.path.isdir(input_dir):
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")

    entries = sorted(os.listdir(input_dir))
    subdirs = [
        name for name in entries
        if os.path.isdir(os.path.join(input_dir, name)) and not name.startswith(".")
    ]

    class_sources: Dict[str, str] = {}
    if subdirs:
        for name in subdirs:
            class_sources[name] = os.path.join(input_dir, name)
    else:
        class_sources["default"] = input_dir

    audits: Dict[str, ClassAudit] = {}
    for class_name, folder in class_sources.items():
        audit = ClassAudit(class_name=class_name)
        for root, _, files in os.walk(folder):
            for fname in sorted(files):
                if fname.startswith(".") or not _is_image_file(fname):
                    continue
                fpath = os.path.join(root, fname)
                try:
                    with Image.open(fpath) as img:
                        img.verify()
                    with Image.open(fpath) as img:
                        w, h = img.size
                    audit.valid_paths.append(fpath)
                    audit.widths.append(w)
                    audit.heights.append(h)
                except Exception:
                    audit.corrupt_paths.append(fpath)

        if audit.count == 0:
            audit.warnings.append("No valid images found in this class folder.")
        elif audit.count < 30:
            audit.warnings.append(
                f"Very small dataset ({audit.count} images). Classical augmentation or "
                "pretrained Diffusion LoRA is strongly recommended over training a GAN from scratch."
            )
        elif audit.count < min_gan_samples:
            audit.warnings.append(
                f"Small dataset ({audit.count} < {min_gan_samples} images). Hybrid mode will "
                "fall back to augmentation for this class unless min_gan_samples is lowered."
            )
        elif audit.count < 200:
            audit.warnings.append(
                f"Moderate few-shot dataset ({audit.count} images). Enable DiffAugment and "
                "manually inspect the contact sheet for artifacts."
            )

        if audit.corrupt_paths:
            audit.warnings.append(f"Skipped {len(audit.corrupt_paths)} unreadable/corrupt file(s).")

        audits[class_name] = audit

    return audits
