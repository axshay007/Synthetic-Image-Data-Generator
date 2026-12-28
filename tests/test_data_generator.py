import csv
import json
import os
import tempfile
import unittest
from PIL import Image, ImageDraw

from data_generator.augmenter import DomainAugmenter
from data_generator.config import GeneratorConfig
from data_generator.dataset_manager import audit_dataset
from data_generator.gan_backend import is_gan_backend_available
from data_generator.pipeline import DataGeneratorPipeline
from data_generator.quality_filter import QualityAndUniquenessFilter, compute_dhash, hamming_distance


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
        cfg = GeneratorConfig(mode="augment", target_per_class=10, image_size=64)
        cfg.validate()
        with self.assertRaises(ValueError):
            GeneratorConfig(mode="invalid").validate()
        with self.assertRaises(ValueError):
            GeneratorConfig(mode="gan", image_size=56).validate()
        with self.assertRaises(ValueError):
            GeneratorConfig(gan_ratio=1.5).validate()

    def test_audit_flat_and_multiclass_with_corrupt_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Multi-class with one corrupt file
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

    def test_augmenter_preserves_size_and_mode(self):
        src = _make_sample_image((210, 170, 140), (120, 30, 35), size=(96, 96))
        for preset in ("medical_skin", "general", "strict"):
            aug = DomainAugmenter(preset=preset, target_size=128, seed=7)
            out = aug.augment(src)
            self.assertEqual(out.mode, "RGB")
            self.assertEqual(out.size, (128, 128))

    def test_quality_filter_rejects_flat_and_duplicates(self):
        seed = _make_sample_image((210, 170, 140), (110, 25, 30))
        qf = QualityAndUniquenessFilter(
            seed_images=[seed],
            min_contrast_std=5.0,
            min_sharpness=1.0,
            min_hash_distance=2,
            min_seed_hash_distance=1,
        )
        # Blank flat image rejected
        flat = Image.new("RGB", (128, 128), (120, 120, 120))
        self.assertEqual(qf.evaluate(flat).reject_reason, "low_contrast")

        # Verbatim seed rejected
        self.assertEqual(qf.evaluate(seed.copy()).reject_reason, "near_seed_duplicate")

        # Distinct image accepted once, duplicate rejected second time
        distinct = _make_sample_image((210, 170, 140), (120, 35, 35), shape="ring")
        self.assertGreater(hamming_distance(compute_dhash(seed), compute_dhash(distinct)), 0)
        self.assertTrue(qf.evaluate(distinct).accepted)
        self.assertEqual(qf.evaluate(distinct.copy()).reject_reason, "duplicate")

    def test_pipeline_end_to_end_hybrid_fallback(self):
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
                preset="medical_skin",
                target_per_class=12,
                image_size=128,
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

            with open(os.path.join(out_dir, "summary_report.json"), encoding="utf-8") as f:
                loaded = json.load(f)
            self.assertEqual(loaded["classes"]["injury"]["saved_count"], 12)
            self.assertEqual(loaded["classes"]["fungal_infection"]["saved_count"], 12)

            gan_ok, _ = is_gan_backend_available()
            if not gan_ok:
                self.assertEqual(loaded["classes"]["injury"]["effective_mode"], "augment")


if __name__ == "__main__":
    unittest.main()
