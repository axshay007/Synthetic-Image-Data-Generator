import csv
import json
import os
import random
import time
import tracemalloc
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from PIL import Image

from .augmenter import DomainAugmenter
from .config import GeneratorConfig
from .dataset_manager import ClassAudit, audit_dataset, load_rgb_image
from .diffusion_backend import DiffusionImg2ImgBackend, is_diffusion_backend_available
from .evaluator import ImageEvaluation, evaluate_pair, summarize_evaluations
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
    avg_realism_score: Optional[float] = None
    saved_by_source: Dict[str, int] = field(default_factory=dict)
    filter_stats: Dict[str, int] = field(default_factory=dict)
    evaluation_summary: Optional[Dict] = None
    gan_summary: Optional[Dict] = None
    diffusion_summary: Optional[Dict] = None
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return {
            "class_name": self.class_name,
            "seed_count": self.seed_count,
            "effective_mode": self.effective_mode,
            "saved_count": self.saved_count,
            "target_count": self.target_count,
            "avg_realism_score": self.avg_realism_score,
            "saved_by_source": self.saved_by_source,
            "filter_stats": self.filter_stats,
            "evaluation_summary": self.evaluation_summary,
            "gan_summary": self.gan_summary,
            "diffusion_summary": self.diffusion_summary,
            "notes": self.notes,
        }


class DataGeneratorPipeline:
    """End-to-end synthetic dataset generator pipeline."""

    def __init__(self, config: GeneratorConfig):
        self.config = config
        self.config.validate()
        self.rng = random.Random(config.seed)

    def _resolve_class_plan(self, audit: ClassAudit) -> Tuple[str, int, int, int, int, List[str]]:
        """Return (effective_mode, aug_target, realistic_target, gan_target, diffusion_target, notes)."""
        cfg = self.config
        notes: List[str] = list(audit.warnings)
        gan_ok, gan_reason = is_gan_backend_available()
        diff_ok, diff_reason = is_diffusion_backend_available()

        if cfg.mode == "augment":
            return "augment", cfg.target_per_class, 0, 0, 0, notes

        if cfg.mode == "realistic":
            return "realistic", 0, cfg.target_per_class, 0, 0, notes

        if cfg.mode == "gan":
            if not gan_ok:
                raise RuntimeError(f"Requested mode='gan', but {gan_reason}")
            return "gan", 0, 0, cfg.target_per_class, 0, notes

        if cfg.mode == "diffusion":
            if not diff_ok:
                raise RuntimeError(f"Requested mode='diffusion', but {diff_reason}")
            return "diffusion", 0, 0, 0, cfg.target_per_class, notes

        # hybrid mode: prefers Diffusion -> GAN -> physics-based Realistic CPU engine
        if diff_ok:
            diff_target = int(round(cfg.target_per_class * max(0.5, cfg.gan_ratio)))
            real_target = cfg.target_per_class - diff_target
            return "hybrid_diffusion", 0, real_target, 0, diff_target, notes

        if gan_ok and audit.count >= cfg.min_gan_samples and cfg.image_size in (64, 128, 256):
            gan_target = int(round(cfg.target_per_class * cfg.gan_ratio))
            real_target = cfg.target_per_class - gan_target
            return "hybrid_gan", 0, real_target, gan_target, 0, notes

        if not gan_ok:
            notes.append(f"Hybrid fallback to 'realistic' CPU engine: {gan_reason}")
        elif audit.count < cfg.min_gan_samples:
            notes.append(
                f"Hybrid fallback to 'realistic': {audit.count} seeds < min_gan_samples={cfg.min_gan_samples}."
            )
        elif cfg.image_size not in (64, 128, 256):
            notes.append(
                f"Hybrid fallback to 'realistic': GAN requires image_size in {{64, 128, 256}}, got {cfg.image_size}."
            )
        return "realistic", 0, cfg.target_per_class, 0, 0, notes

    def run(self) -> Dict:
        """Execute audit, synthesis, quality/structure filtering, export, and telemetry."""
        cfg = self.config
        os.makedirs(cfg.output_dir, exist_ok=True)
        audits = audit_dataset(cfg.input_dir, min_gan_samples=cfg.min_gan_samples)
        if not audits:
            raise ValueError(f"No classes found in {cfg.input_dir}")

        manifest_rows: List[Dict] = []
        class_results: Dict[str, ClassGenerationResult] = {}
        all_evals: List[ImageEvaluation] = []
        contact_samples: Dict[str, Tuple[List[Image.Image], List[Tuple[Image.Image, str]]]] = {}

        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        t_run_start = time.perf_counter_ns()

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

            effective_mode, aug_target, real_target, gan_target, diff_target, notes = self._resolve_class_plan(audit)
            print(
                f"  Effective mode: {effective_mode} "
                f"(aug={aug_target}, realistic={real_target}, gan={gan_target}, diffusion={diff_target})"
            )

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
                max_clipped_ratio=cfg.max_clipped_ratio,
                min_hash_distance=cfg.min_hash_distance,
                min_seed_hash_distance=cfg.min_seed_hash_distance,
            )

            saved_by_source: Dict[str, int] = {"seed": 0, "augment": 0, "realistic": 0, "gan": 0, "diffusion": 0}
            realism_scores: List[float] = []
            class_evals: List[ImageEvaluation] = []
            preview_generated: List[Tuple[Image.Image, str]] = []
            saved_counter = 0

            def save_item(img: Image.Image, source: str, parent: str, metrics_dict: Dict):
                nonlocal saved_counter
                saved_counter += 1
                filename = f"{class_name}_{source}_{saved_counter:05d}.png"
                rel_path = os.path.join(class_name, filename)
                img.save(os.path.join(out_class_dir, filename), format="PNG")
                saved_by_source[source] = saved_by_source.get(source, 0) + 1
                if isinstance(metrics_dict.get("realism_score"), (int, float)):
                    realism_scores.append(float(metrics_dict["realism_score"]))
                manifest_rows.append({
                    "class_name": class_name,
                    "filename": rel_path,
                    "source": source,
                    "parent_image": parent,
                    **metrics_dict,
                })
                if len(preview_generated) < cfg.contact_sheet_samples_per_class:
                    preview_generated.append((img.copy(), source))

            def _metrics_payload(m, ev: Optional[ImageEvaluation] = None) -> Dict:
                return {
                    "dhash": m.dhash_hex,
                    "contrast_std": m.contrast_std,
                    "sharpness": m.sharpness,
                    "clipped_ratio": m.clipped_ratio,
                    "realism_score": m.realism_score,
                    "nearest_seed_distance": m.nearest_seed_distance,
                    "nearest_kept_distance": m.nearest_kept_distance,
                    "ssim_vs_parent": ev.ssim_vs_parent if ev else "",
                    "edge_similarity": ev.edge_similarity if ev else "",
                    "skew_stretch_ratio": ev.skew_stretch_ratio if ev else "",
                    "triage_bucket": ev.triage_bucket if ev else "",
                    "could_skip_diffusion": ev.could_skip_diffusion if ev else "",
                }

            if cfg.include_original_seeds:
                for p, img in zip(audit.valid_paths, seed_images):
                    save_item(img, "seed", os.path.basename(p), {
                        "dhash": "",
                        "contrast_std": "",
                        "sharpness": "",
                        "clipped_ratio": "",
                        "realism_score": "",
                        "nearest_seed_distance": 0,
                        "nearest_kept_distance": "",
                        "ssim_vs_parent": 1.0,
                        "edge_similarity": 1.0,
                        "skew_stretch_ratio": 1.0,
                        "triage_bucket": "seed",
                        "could_skip_diffusion": "",
                    })

            def _run_transform_pool(source_label: str, target_count: int, use_realism: bool):
                if target_count <= 0:
                    return
                max_attempts = max(target_count, target_count * cfg.max_attempts_multiplier)
                attempts = 0
                saved_local = 0
                while saved_local < target_count and attempts < max_attempts:
                    src_idx = attempts % len(seed_images)
                    attempts += 1
                    ref_img = None
                    if use_realism and cfg.enable_tone_transfer and len(seed_images) > 1:
                        ref_offset = 1 + ((attempts // len(seed_images)) + src_idx) % (len(seed_images) - 1)
                        ref_img = seed_images[(src_idx + ref_offset) % len(seed_images)]
                    parent_img = seed_images[src_idx]
                    candidate = augmenter.augment(
                        parent_img,
                        reference_image=ref_img,
                        enable_realism_ops=(use_realism and cfg.enable_realism_ops),
                        enable_tone_transfer=(use_realism and cfg.enable_tone_transfer),
                        tone_transfer_strength=cfg.tone_transfer_strength,
                    )
                    m = qfilter.evaluate(candidate)
                    if m.accepted:
                        ev = evaluate_pair(candidate, parent_img, index=saved_local)
                        class_evals.append(ev)
                        all_evals.append(ev)
                        saved_local += 1
                        save_item(
                            candidate,
                            source_label,
                            os.path.basename(audit.valid_paths[src_idx]),
                            _metrics_payload(m, ev),
                        )
                if saved_local < target_count:
                    notes.append(
                        f"{source_label.capitalize()} reached {saved_local}/{target_count} unique samples after {attempts} attempts. "
                        "Consider adding more seed images or lowering min_hash_distance."
                    )

            _run_transform_pool("augment", aug_target, use_realism=False)
            _run_transform_pool("realistic", real_target, use_realism=True)

            gan_summary_dict = None
            if gan_target > 0:
                gan_train_pool: List[Image.Image] = list(seed_images)
                extra_needed = max(0, len(seed_images) * (cfg.gan_seed_multiplier - 1))
                for i in range(extra_needed):
                    gan_train_pool.append(
                        augmenter.augment(
                            seed_images[i % len(seed_images)],
                            enable_realism_ops=cfg.enable_realism_ops,
                        )
                    )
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
                            save_item(cand, "gan", "latent_z", _metrics_payload(m, None))
                if gan_saved < gan_target:
                    notes.append(f"GAN reached {gan_saved}/{gan_target} accepted samples after {rounds} rounds.")

            diff_summary_dict = None
            if diff_target > 0:
                from .diffusion_backend import resolve_diffusion_mode
                resolved_diff_mode = resolve_diffusion_mode(cfg.diffusion_mode, cfg.lora_path)
                diff_backend = DiffusionImg2ImgBackend(
                    model_id=cfg.diffusion_model_id,
                    lora_path=cfg.lora_path,
                    lora_scale=cfg.lora_scale,
                    strength=cfg.diffusion_strength,
                    guidance_scale=cfg.diffusion_guidance_scale,
                    num_inference_steps=cfg.diffusion_steps,
                    seed=cfg.seed + class_idx * 1009,
                )
                diff_saved = 0
                rounds = 0
                max_rounds = max(2, min(4, cfg.max_attempts_multiplier))
                while diff_saved < diff_target and rounds < max_rounds:
                    rounds += 1
                    deficit = diff_target - diff_saved
                    draw_count = deficit if rounds == 1 else max(deficit, int(deficit * 1.25))
                    if resolved_diff_mode == "txt2img":
                        candidates, diff_summary = diff_backend.generate_txt2img(
                            class_name=class_name,
                            num_images=draw_count,
                            target_size=cfg.image_size,
                            prompt=cfg.diffusion_prompt,
                            negative_prompt=cfg.diffusion_negative_prompt,
                        )
                    else:
                        candidates, diff_summary = diff_backend.generate_from_seeds(
                            class_name=class_name,
                            seed_images=seed_images,
                            num_images=draw_count,
                            target_size=cfg.image_size,
                            prompt=cfg.diffusion_prompt,
                            negative_prompt=cfg.diffusion_negative_prompt,
                        )
                    diff_summary_dict = diff_summary.to_dict()
                    for idx, cand in enumerate(candidates):
                        if diff_saved >= diff_target:
                            break
                        m = qfilter.evaluate(cand)
                        if m.accepted:
                            if resolved_diff_mode == "txt2img":
                                diff_saved += 1
                                save_item(cand, "diffusion", "dreambooth_txt2img", _metrics_payload(m, None))
                            else:
                                parent_idx = idx % len(seed_images)
                                ev = evaluate_pair(cand, seed_images[parent_idx], index=diff_saved)
                                class_evals.append(ev)
                                all_evals.append(ev)
                                diff_saved += 1
                                save_item(
                                    cand,
                                    "diffusion",
                                    os.path.basename(audit.valid_paths[parent_idx]),
                                    _metrics_payload(m, ev),
                                )
                if diff_saved < diff_target:
                    notes.append(f"Diffusion ({resolved_diff_mode}) reached {diff_saved}/{diff_target} accepted samples after {rounds} rounds.")

            contact_samples[class_name] = (
                seed_images[:cfg.contact_sheet_samples_per_class],
                preview_generated,
            )
            avg_realism = round(sum(realism_scores) / len(realism_scores), 1) if realism_scores else None
            cls_eval_summary = summarize_evaluations(class_evals) if class_evals else None

            class_results[class_name] = ClassGenerationResult(
                class_name=class_name,
                seed_count=audit.count,
                effective_mode=effective_mode,
                saved_count=saved_counter,
                target_count=cfg.target_per_class + (audit.count if cfg.include_original_seeds else 0),
                avg_realism_score=avg_realism,
                saved_by_source=saved_by_source,
                filter_stats=qfilter.stats.to_dict(),
                evaluation_summary=cls_eval_summary,
                gan_summary=gan_summary_dict,
                diffusion_summary=diff_summary_dict,
                notes=notes,
            )
            print(
                f"  Saved: {saved_counter} (aug={saved_by_source['augment']}, "
                f"realistic={saved_by_source['realistic']}, gan={saved_by_source['gan']}, "
                f"diff={saved_by_source['diffusion']}, seed={saved_by_source['seed']}) | "
                f"Avg realism: {avg_realism} | Filter accepted {qfilter.stats.accepted}/{qfilter.stats.evaluated}"
            )
            if cls_eval_summary:
                print(
                    f"  Skip-Diffusion eligible: {cls_eval_summary['could_skip_diffusion_count']}/"
                    f"{cls_eval_summary['total_images']} ({cls_eval_summary['could_skip_diffusion_pct']}%)"
                )
            for note in notes:
                print(f"  Note: {note}")

        total_wall_ms = (time.perf_counter_ns() - t_run_start) / 1_000_000.0
        _, peak_bytes = tracemalloc.get_traced_memory()
        if not was_tracing:
            tracemalloc.stop()

        total_generated = sum(r.saved_count for r in class_results.values())
        avg_ms_per_img = round(total_wall_ms / max(1, total_generated), 2)
        throughput = round(total_generated / max(0.001, total_wall_ms / 1000.0), 1)

        # Export manifest.csv
        manifest_path = os.path.join(cfg.output_dir, "manifest.csv")
        fieldnames = [
            "class_name", "filename", "source", "parent_image",
            "dhash", "contrast_std", "sharpness", "clipped_ratio", "realism_score",
            "nearest_seed_distance", "nearest_kept_distance",
            "ssim_vs_parent", "edge_similarity", "skew_stretch_ratio",
            "triage_bucket", "could_skip_diffusion",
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
        diff_ok, diff_reason = is_diffusion_backend_available()
        eval_summary = summarize_evaluations(all_evals) if all_evals else None

        report = {
            "config": cfg.to_dict(),
            "gan_backend_available": gan_ok,
            "gan_backend_status": gan_reason,
            "diffusion_backend_available": diff_ok,
            "diffusion_backend_status": diff_reason,
            "total_generated_images": total_generated,
            "performance": {
                "total_wall_ms": round(total_wall_ms, 1),
                "avg_latency_ms": avg_ms_per_img,
                "avg_latency_us": round(avg_ms_per_img * 1000.0, 1),
                "throughput_img_per_sec": throughput,
                "peak_memory_kb": round(peak_bytes / 1024.0, 1),
                "peak_memory_mb": round(peak_bytes / (1024.0 * 1024.0), 3),
                "compute_device": "gpu" if (diff_ok or gan_ok) else "cpu",
            },
            "evaluation_summary": eval_summary,
            "manifest_path": manifest_path,
            "contact_sheet_path": contact_sheet_path,
            "classes": {k: v.to_dict() for k, v in class_results.items()},
        }

        report_path = os.path.join(cfg.output_dir, "summary_report.json")
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

        print(f"\nDone! Output directory: {cfg.output_dir}")
        print(f"  Performance: {avg_ms_per_img} ms/img | {throughput} img/s | Peak RAM: {report['performance']['peak_memory_mb']} MB")
        return report
