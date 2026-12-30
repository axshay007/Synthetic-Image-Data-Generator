import csv
import json
import os
import random
import tempfile
import unittest
from PIL import Image, ImageDraw

from data_generator.augmenter import DomainAugmenter
from data_generator.config import GeneratorConfig
from data_generator.dataset_manager import audit_dataset
from data_generator.diffusion_backend import build_default_prompt, is_diffusion_backend_available
from data_generator.gan_backend import is_gan_backend_available
from data_generator.pipeline import DataGeneratorPipeline
from data_generator.quality_filter import (
    QualityAndUniquenessFilter,
    compute_clipped_ratio,
    compute_dhash,
    compute_realism_score,
    hamming_distance,
)
from data_generator.realism_ops import (
    apply_camera_jpeg_and_noise,
    apply_color_temperature_shift,
    apply_directional_lighting,
    apply_elastic_mesh_warp,
    apply_vignette,
    transfer_color_tone,
)


def _make_sample_image(color_bg, color_fg, size=(128, 128), shape="ellipse"):
    img = Image.new("RGB", size, color_bg)
    draw = ImageDraw.Draw(img)
    if shape == "ellipse":
        draw.ellipse([28, 40, 100, 88], fill=color_fg)
    else:
        draw.rectangle([30, 30, 98, 98], fill=color_fg)
        draw.ellipse([48, 48, 80, 80], fill=color_bg)
    return img


class TestDataGenerator(unittest.TestCase):
    def test_config_validation(self):
        cfg = GeneratorConfig(mode="realistic", preset="photoreal_medical", target_per_class=10, image_size=64)
        cfg.validate()
        with self.assertRaises(ValueError):
            GeneratorConfig(mode="invalid").validate()
        with self.assertRaises(ValueError):
            GeneratorConfig(mode="gan", image_size=56).validate()
        with self.assertRaises(ValueError):
            GeneratorConfig(gan_ratio=1.5).validate()
        with self.assertRaises(ValueError):
            GeneratorConfig(diffusion_strength=0.95).validate()
        with self.assertRaises(ValueError):
            GeneratorConfig(tone_transfer_strength=1.5).validate()

    def test_audit_flat_and_multiclass_with_corrupt_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            c1 = os.path.join(tmp, "injury")
            os.makedirs(c1)
            _make_sample_image((210, 165, 135), (120, 30, 35)).save(os.path.join(c1, "a.png"))
            with open(os.path.join(c1, "corrupt.jpg"), "wb") as f:
                f.write(b"not an image")
            audits = audit_dataset(tmp)
            self.assertIn("injury", audits)
            self.assertEqual(audits["injury"].count, 1)
            self.assertEqual(len(audits["injury"].corrupt_paths), 1)

        with tempfile.TemporaryDirectory() as tmp:
            _make_sample_image((200, 160, 140), (140, 40, 60)).save(os.path.join(tmp, "one.png"))
            audits = audit_dataset(tmp)
            self.assertIn("default", audits)
            self.assertEqual(audits["default"].count, 1)

    def test_realism_ops_preserve_size_and_mode(self):
        rng = random.Random(7)
        src = _make_sample_image((210, 170, 140), (120, 30, 35))
        ref = _make_sample_image((165, 125, 100), (145, 55, 60))
        for fn in (
            lambda im: apply_elastic_mesh_warp(im, rng),
            lambda im: apply_directional_lighting(im, rng),
            lambda im: apply_color_temperature_shift(im, rng),
            lambda im: apply_vignette(im, rng),
            lambda im: apply_camera_jpeg_and_noise(im, rng),
            lambda im: transfer_color_tone(im, ref, strength=0.5),
        ):
            out = fn(src)
            self.assertEqual(out.mode, "RGB")
            self.assertEqual(out.size, (128, 128))

    def test_augmenter_preserves_size_and_mode(self):
        src = _make_sample_image((210, 170, 140), (120, 30, 35), size=(96, 96))
        ref = _make_sample_image((180, 140, 115), (130, 45, 50), size=(96, 96))
        for preset in ("photoreal_medical", "medical_skin", "general", "strict"):
            aug = DomainAugmenter(preset=preset, target_size=128, seed=7)
            out = aug.augment(
                src,
                reference_image=ref,
                enable_realism_ops=True,
                enable_tone_transfer=True,
            )
            self.assertEqual(out.mode, "RGB")
            self.assertEqual(out.size, (128, 128))

    def test_quality_filter_rejects_flat_clipped_and_duplicates(self):
        seed = _make_sample_image((210, 170, 140), (110, 25, 30))
        qf = QualityAndUniquenessFilter(
            seed_images=[seed],
            min_contrast_std=5.0,
            min_sharpness=1.0,
            max_clipped_ratio=0.25,
            min_hash_distance=2,
            min_seed_hash_distance=1,
        )
        # Blank flat image rejected
        flat = Image.new("RGB", (128, 128), (120, 120, 120))
        self.assertEqual(qf.evaluate(flat).reject_reason, "low_contrast")

        # Overexposed / clipped white-black image rejected
        clipped = Image.new("RGB", (128, 128), (255, 255, 255))
        draw = ImageDraw.Draw(clipped)
        draw.rectangle([0, 0, 64, 128], fill=(0, 0, 0))
        self.assertGreater(compute_clipped_ratio(clipped), 0.9)
        self.assertEqual(qf.evaluate(clipped).reject_reason, "clipped_exposure")

        # Verbatim seed rejected
        self.assertEqual(qf.evaluate(seed.copy()).reject_reason, "near_seed_duplicate")

        # Distinct image accepted once with valid realism score, duplicate rejected second time
        distinct = _make_sample_image((210, 170, 140), (120, 35, 35), shape="ring")
        self.assertGreater(hamming_distance(compute_dhash(seed), compute_dhash(distinct)), 0)
        res = qf.evaluate(distinct)
        self.assertTrue(res.accepted)
        self.assertGreater(res.realism_score, 0.0)
        self.assertLessEqual(res.realism_score, 100.0)
        self.assertEqual(qf.evaluate(distinct.copy()).reject_reason, "duplicate")

        self.assertGreater(compute_realism_score(10.0, 35.0, 0.0, 10), compute_realism_score(1.0, 5.0, 0.5, 0))

    def test_diffusion_prompt_helper(self):
        prompt = build_default_prompt("fungal_infection")
        self.assertIn("fungal infection", prompt)
        custom = build_default_prompt("injury", "macro photo of {class}")
        self.assertEqual(custom, "macro photo of injury")
        ok, msg = is_diffusion_backend_available()
        self.assertIsInstance(ok, bool)
        self.assertIsInstance(msg, str)

    def test_pipeline_end_to_end_hybrid_fallback_to_realistic(self):
        with tempfile.TemporaryDirectory() as tmp:
            in_dir = os.path.join(tmp, "in")
            out_dir = os.path.join(tmp, "out")
            for cls, shape in (("injury", "ellipse"), ("fungal_infection", "ring")):
                cls_dir = os.path.join(in_dir, cls)
                os.makedirs(cls_dir)
                for i in range(6):
                    _make_sample_image(
                        (210 - i * 4, 165 - i * 2, 135),
                        (125 + i * 5, 35 + i * 3, 40),
                        shape=shape,
                    ).save(os.path.join(cls_dir, f"seed_{i}.png"))

            cfg = GeneratorConfig(
                input_dir=in_dir,
                output_dir=out_dir,
                mode="hybrid",
                preset="photoreal_medical",
                target_per_class=12,
                image_size=128,
                enable_realism_ops=True,
                enable_tone_transfer=True,
                min_hash_distance=2,
                min_seed_hash_distance=1,
                seed=99,
            )
            report = DataGeneratorPipeline(cfg).run()

            self.assertEqual(report["total_generated_images"], 24)
            self.assertTrue(os.path.isfile(report["manifest_path"]))
            self.assertTrue(os.path.isfile(report["contact_sheet_path"]))
            self.assertTrue(os.path.isfile(os.path.join(out_dir, "summary_report.json")))

            with open(report["manifest_path"], encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 24)
            self.assertIn("realism_score", rows[0])
            self.assertIn("clipped_ratio", rows[0])

            with open(os.path.join(out_dir, "summary_report.json"), encoding="utf-8") as f:
                loaded = json.load(f)
            self.assertEqual(loaded["classes"]["injury"]["saved_count"], 12)
            self.assertIsNotNone(loaded["classes"]["injury"]["avg_realism_score"])

            gan_ok, _ = is_gan_backend_available()
            diff_ok, _ = is_diffusion_backend_available()
            if not gan_ok and not diff_ok:
                self.assertEqual(loaded["classes"]["injury"]["effective_mode"], "realistic")


if __name__ == "__main__":
    unittest.main()
