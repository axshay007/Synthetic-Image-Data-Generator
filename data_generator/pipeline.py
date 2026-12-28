import csv
import json
import os
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from PIL import Image

from .augmenter import DomainAugmenter
from .config import GeneratorConfig
from .dataset_manager import ClassAudit, audit_dataset, load_rgb_image
from .gan_backend import DiffAugmentGANBackend, is_gan_backend_available
from .quality_filter import QualityAndUniquenessFilter
from .visualization_utils import build_contact_sheet


@dataclass
class ClassGenerationResult:
    """Output summary for a single class."""

    class_name: str
    seed_count: int
    effective_mode: str
    saved_count: int
    target_count: int
    saved_by_source: Dict[str, int] = field(default_factory=dict)
    filter_stats: Dict[str, int] = field(default_factory=dict)
    gan_summary: Optional[Dict] = None
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return {
            "class_name": self.class_name,
            "seed_count": self.seed_count,
            "effective_mode": self.effective_mode,
            "saved_count": self.saved_count,
            "target_count": self.target_count,
            "saved_by_source": self.saved_by_source,
            "filter_stats": self.filter_stats,
            "gan_summary": self.gan_summary,
            "notes": self.notes,
        }


class DataGeneratorPipeline:
    """End-to-end synthetic dataset generator pipeline."""

    def __init__(self, config: GeneratorConfig):
        self.config = config
        self.config.validate()
        self.rng = random.Random(config.seed)

    def _resolve_class_plan(self, audit: ClassAudit) -> Tuple[str, int, int, List[str]]:
        """Determine effective synthesis mode and target counts for a class."""
        cfg = self.config
        notes: List[str] = list(audit.warnings)
        gan_ok, gan_reason = is_gan_backend_available()

        if cfg.mode == "augment":
            return "augment", cfg.target_per_class, 0, notes

        if cfg.mode == "gan":
            if not gan_ok:
                raise RuntimeError(f"Requested mode='gan', but {gan_reason}")
            return "gan", 0, cfg.target_per_class, notes

        # hybrid mode
        if not gan_ok:
            notes.append(f"Hybrid fallback to 'augment': {gan_reason}")
            return "augment", cfg.target_per_class, 0, notes
        if audit.count < cfg.min_gan_samples:
            notes.append(
                f"Hybrid fallback to 'augment': {audit.count} seeds < min_gan_samples={cfg.min_gan_samples}."
            )
            return "augment", cfg.target_per_class, 0, notes
        if cfg.image_size not in (64, 128, 256):
            notes.append(
                f"Hybrid fallback to 'augment': GAN requires image_size in {{64, 128, 256}}, got {cfg.image_size}."
            )
            return "augment", cfg.target_per_class, 0, notes

        gan_target = int(round(cfg.target_per_class * cfg.gan_ratio))
        aug_target = cfg.target_per_class - gan_target
        return "hybrid", aug_target, gan_target, notes

    def run(self) -> Dict:
        """Execute audit, synthesis, quality filtering, export, and reporting."""
        cfg = self.config
        os.makedirs(cfg.output_dir, exist_ok=True)
        audits = audit_dataset(cfg.input_dir, min_gan_samples=cfg.min_gan_samples)
        if not audits:
            raise ValueError(f"No classes found in {cfg.input_dir}")

        manifest_rows: List[Dict] = []
        class_results: Dict[str, ClassGenerationResult] = {}
        contact_samples: Dict[str, Tuple[List[Image.Image], List[Tuple[Image.Image, str]]]] = {}

        print(f"=== Synthetic Data Generator ({cfg.mode.upper()} | preset={cfg.preset} | size={cfg.image_size}px) ===")
        for class_idx, (class_name, audit) in enumerate(audits.items()):
            print(f"\n[{class_name}] Valid seed images: {audit.count}")
            if audit.count == 0:
                class_results[class_name] = ClassGenerationResult(
                    class_name=class_name,
                    seed_count=0,
                    effective_mode="skipped",
                    saved_count=0,
                    target_count=cfg.target_per_class,
                    notes=["Skipped: no valid images found."],
                )
                continue

            effective_mode, aug_target, gan_target, notes = self._resolve_class_plan(audit)
            print(f"  Effective mode: {effective_mode} (augment={aug_target}, gan={gan_target})")

            out_class_dir = os.path.join(cfg.output_dir, class_name)
            os.makedirs(out_class_dir, exist_ok=True)

            seed_images = [
                load_rgb_image(p, size=(cfg.image_size, cfg.image_size))
                for p in audit.valid_paths
            ]
            augmenter = DomainAugmenter(
                preset=cfg.preset,
                target_size=cfg.image_size,
                seed=cfg.seed + class_idx * 1009,
            )
            qfilter = QualityAndUniquenessFilter(
                seed_images=seed_images,
                min_contrast_std=cfg.min_contrast_std,
                min_sharpness=cfg.min_sharpness,
                min_hash_distance=cfg.min_hash_distance,
                min_seed_hash_distance=cfg.min_seed_hash_distance,
            )

            saved_by_source: Dict[str, int] = {"seed": 0, "augment": 0, "gan": 0}
            preview_generated: List[Tuple[Image.Image, str]] = []
            saved_counter = 0

            def save_item(img: Image.Image, source: str, parent: str, metrics_dict: Dict):
                nonlocal saved_counter
                saved_counter += 1
                filename = f"{class_name}_{source}_{saved_counter:05d}.png"
                rel_path = os.path.join(class_name, filename)
                img.save(os.path.join(out_class_dir, filename), format="PNG")
                saved_by_source[source] = saved_by_source.get(source, 0) + 1
                manifest_rows.append({
                    "class_name": class_name,
                    "filename": rel_path,
                    "source": source,
                    "parent_image": parent,
                    **metrics_dict,
                })
                if len(preview_generated) < cfg.contact_sheet_samples_per_class:
                    preview_generated.append((img.copy(), source))

            # Optional copy of original seeds into output folder
            if cfg.include_original_seeds:
                for p, img in zip(audit.valid_paths, seed_images):
                    save_item(img, "seed", os.path.basename(p), {
                        "dhash": "",
                        "contrast_std": "",
                        "sharpness": "",
                        "nearest_seed_distance": 0,
                        "nearest_kept_distance": "",
                    })

            # Stage 2A: Domain-aware augmentation generation
            if aug_target > 0:
                max_attempts = max(aug_target, aug_target * cfg.max_attempts_multiplier)
                attempts = 0
                aug_saved = 0
                while aug_saved < aug_target and attempts < max_attempts:
                    src_idx = attempts % len(seed_images)
                    attempts += 1
                    candidate = augmenter.augment(seed_images[src_idx])
                    m = qfilter.evaluate(candidate)
                    if m.accepted:
                        aug_saved += 1
                        save_item(candidate, "augment", os.path.basename(audit.valid_paths[src_idx]), {
                            "dhash": m.dhash_hex,
                            "contrast_std": m.contrast_std,
                            "sharpness": m.sharpness,
                            "nearest_seed_distance": m.nearest_seed_distance,
                            "nearest_kept_distance": m.nearest_kept_distance,
                        })
                if aug_saved < aug_target:
                    notes.append(
                        f"Augment reached {aug_saved}/{aug_target} unique samples after {attempts} attempts. "
                        "Consider adding more seed images or lowering min_hash_distance."
                    )

            # Stage 2B: DiffAugment GAN training & generation
            gan_summary_dict = None
            if gan_target > 0:
                # Pre-augment seeds so the GAN sees richer lighting/pose coverage
                gan_train_pool: List[Image.Image] = list(seed_images)
                extra_needed = max(0, len(seed_images) * (cfg.gan_seed_multiplier - 1))
                for i in range(extra_needed):
                    gan_train_pool.append(augmenter.augment(seed_images[i % len(seed_images)]))

                backend = DiffAugmentGANBackend(
                    image_size=cfg.image_size,
                    latent_dim=cfg.latent_dim,
                    learning_rate=cfg.learning_rate,
                    ema_decay=cfg.ema_decay,
                    use_diffaugment=cfg.use_diffaugment,
                    diffaugment_policy=cfg.diffaugment_policy,
                    seed=cfg.seed + class_idx * 1009,
                )
                gan_summary = backend.fit(
                    class_name=class_name,
                    images=gan_train_pool,
                    epochs=cfg.gan_epochs,
                    batch_size=cfg.gan_batch_size,
                    save_dir=cfg.save_models_dir,
                )
                gan_summary_dict = gan_summary.to_dict()

                gan_saved = 0
                rounds = 0
                max_rounds = cfg.max_attempts_multiplier
                while gan_saved < gan_target and rounds < max_rounds:
                    rounds += 1
                    deficit = gan_target - gan_saved
                    batch_draw = max(deficit, int(deficit * 1.5))
                    candidates = backend.generate(batch_draw, slerp_fraction=cfg.slerp_fraction)
                    for cand in candidates:
                        if gan_saved >= gan_target:
                            break
                        m = qfilter.evaluate(cand)
                        if m.accepted:
                            gan_saved += 1
                            save_item(cand, "gan", "latent_z", {
                                "dhash": m.dhash_hex,
                                "contrast_std": m.contrast_std,
                                "sharpness": m.sharpness,
                                "nearest_seed_distance": m.nearest_seed_distance,
                                "nearest_kept_distance": m.nearest_kept_distance,
                            })
                if gan_saved < gan_target:
                    notes.append(
                        f"GAN reached {gan_saved}/{gan_target} accepted samples after {rounds} rounds."
                    )

            contact_samples[class_name] = (
                seed_images[:cfg.contact_sheet_samples_per_class],
                preview_generated,
            )

            class_results[class_name] = ClassGenerationResult(
                class_name=class_name,
                seed_count=audit.count,
                effective_mode=effective_mode,
                saved_count=saved_counter,
                target_count=cfg.target_per_class + (audit.count if cfg.include_original_seeds else 0),
                saved_by_source=saved_by_source,
                filter_stats=qfilter.stats.to_dict(),
                gan_summary=gan_summary_dict,
                notes=notes,
            )
            print(
                f"  Saved: {saved_counter} (aug={saved_by_source['augment']}, "
                f"gan={saved_by_source['gan']}, seed={saved_by_source['seed']}) | "
                f"Filter accepted {qfilter.stats.accepted}/{qfilter.stats.evaluated}"
            )
            for note in notes:
                print(f"  Note: {note}")

        # Export manifest.csv
        manifest_path = os.path.join(cfg.output_dir, "manifest.csv")
        fieldnames = [
            "class_name", "filename", "source", "parent_image",
            "dhash", "contrast_std", "sharpness",
            "nearest_seed_distance", "nearest_kept_distance",
        ]
        with open(manifest_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(manifest_rows)

        # Export contact sheet
        contact_sheet_path = None
        if cfg.export_contact_sheet and contact_samples:
            contact_sheet_path = os.path.join(cfg.output_dir, "contact_sheet.png")
            build_contact_sheet(
                contact_samples,
                contact_sheet_path,
                tile_size=min(128, max(64, cfg.image_size)),
                max_per_side=cfg.contact_sheet_samples_per_class,
            )

        gan_ok, gan_reason = is_gan_backend_available()
        report = {
            "config": cfg.to_dict(),
            "gan_backend_available": gan_ok,
            "gan_backend_status": gan_reason,
            "total_generated_images": sum(r.saved_count for r in class_results.values()),
            "manifest_path": manifest_path,
            "contact_sheet_path": contact_sheet_path,
            "classes": {k: v.to_dict() for k, v in class_results.items()},
        }

        report_path = os.path.join(cfg.output_dir, "summary_report.json")
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

        print(f"\nDone! Output directory: {cfg.output_dir}")
        print(f"  Manifest: {manifest_path}")
        print(f"  Report:   {report_path}")
        if contact_sheet_path:
            print(f"  Contact:  {contact_sheet_path}")
        return report
