import unittest
from PIL import Image, ImageDraw

from data_generator.augmenter import DomainAugmenter, PRESETS
from evaluate_dataset import compute_dead_border_metrics, extract_root_parent


class TestDatasetAudit(unittest.TestCase):
    def test_extract_root_parent_strips_keras_and_copy_without_merging_distinct(self):
        self.assertEqual(extract_root_parent("Amy_0_4458.jpeg"), "Amy")
        self.assertEqual(extract_root_parent("Amy - Copy_0_6491.jpeg"), "Amy")
        # Distinct numbered files must stay separate
        self.assertNotEqual(extract_root_parent("2.png"), extract_root_parent("2 (1).jpg"))

    def test_dead_border_catches_tinted_dark_rotation_triangle(self):
        img = Image.new("RGB", (128, 128), (18, 12, 8))  # tinted dark padding triangle
        draw = ImageDraw.Draw(img)
        draw.polygon([(20, 128), (128, 20), (128, 128)], fill=(205, 165, 140))
        metrics = compute_dead_border_metrics(img)
        self.assertGreaterEqual(metrics["flat_dark_tile_pct"], 15.0)
        self.assertGreaterEqual(metrics["flat_dark_corners"], 1)

    def test_photoreal_face_disables_vertical_flip(self):
        self.assertFalse(PRESETS["photoreal_face"].allow_vflip)
        aug = DomainAugmenter(preset="photoreal_face", target_size=64, seed=1)
        src = Image.new("RGB", (64, 64), (200, 160, 140))
        out = aug.augment(src, enable_realism_ops=True)
        self.assertEqual(out.size, (64, 64))


if __name__ == "__main__":
    unittest.main()
