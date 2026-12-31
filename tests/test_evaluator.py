import unittest
from PIL import Image, ImageDraw

from data_generator.evaluator import (
    compute_edge_structure_similarity,
    compute_skew_stretch_ratio,
    compute_ssim,
    evaluate_pair,
    summarize_evaluations,
)


def _make_lesion(size=(128, 128)):
    img = Image.new("RGB", size, (212, 170, 142))
    draw = ImageDraw.Draw(img)
    draw.ellipse([32, 40, 96, 88], fill=(138, 36, 42))
    draw.ellipse([46, 52, 82, 76], fill=(182, 78, 72))
    return img


class TestEvaluator(unittest.TestCase):
    def test_identical_copy_flagged_too_similar(self):
        seed = _make_lesion()
        ev = evaluate_pair(seed.copy(), seed)
        self.assertEqual(ev.ssim_vs_parent, 1.0)
        self.assertEqual(ev.skew_stretch_ratio, 1.0)
        self.assertEqual(ev.dhash_distance_vs_parent, 0)
        self.assertEqual(ev.triage_bucket, "too_similar")
        self.assertFalse(ev.could_skip_diffusion)

    def test_horizontal_stretch_flagged_distorted(self):
        seed = _make_lesion()
        sw = int(seed.size[0] * 1.9)
        stretched = seed.resize((sw, seed.size[1]), Image.Resampling.BICUBIC)
        left = (sw - seed.size[0]) // 2
        cropped = stretched.crop((left, 0, left + seed.size[0], seed.size[1]))

        skew = compute_skew_stretch_ratio(cropped, seed)
        self.assertGreater(skew, 1.4)
        ev = evaluate_pair(cropped, seed)
        self.assertEqual(ev.triage_bucket, "distorted_or_drifted")
        self.assertFalse(ev.could_skip_diffusion)

    def test_valid_photometric_shift_skips_diffusion(self):
        seed = _make_lesion()
        # Realistic slight rotation + off-center crop + exposure shift
        shifted = seed.point(lambda x: max(0, min(255, int(x * 0.88 + 10))))
        shifted = shifted.rotate(8, resample=Image.Resampling.BICUBIC, fillcolor=(200, 160, 134))
        w, h = shifted.size
        shifted = shifted.crop((10, 4, w - 2, h - 10)).resize((w, h), Image.Resampling.BICUBIC)

        self.assertGreater(compute_ssim(shifted, seed), 0.35)
        self.assertGreater(compute_edge_structure_similarity(shifted, seed), 0.25)
        ev = evaluate_pair(shifted, seed)
        self.assertEqual(ev.triage_bucket, "valid_no_diffusion")
        self.assertTrue(ev.could_skip_diffusion)

        summary = summarize_evaluations([ev])
        self.assertEqual(summary["could_skip_diffusion_pct"], 100.0)


if __name__ == "__main__":
    unittest.main()
