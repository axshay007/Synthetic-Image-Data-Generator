import json
import os
import tempfile
import unittest
from PIL import Image, ImageDraw

from data_generator.config import GeneratorConfig
from data_generator.diffusion_backend import (
    build_default_prompt,
    load_lora_metadata,
    resolve_diffusion_mode,
)
from scripts.train_dreambooth_lora import (
    build_dreambooth_prompts,
    clean_training_seeds,
    save_lora_metadata,
)


class TestDiffusionDreamBooth(unittest.TestCase):
    def test_resolve_diffusion_mode(self):
        self.assertEqual(resolve_diffusion_mode("auto", None), "img2img")
        self.assertEqual(resolve_diffusion_mode("auto", "lora_acne"), "txt2img")
        self.assertEqual(resolve_diffusion_mode("txt2img", None), "txt2img")
        self.assertEqual(resolve_diffusion_mode("img2img", "lora_acne"), "img2img")
        with self.assertRaises(ValueError):
            resolve_diffusion_mode("bogus", None)

    def test_dreambooth_prompt_and_lora_metadata_roundtrip(self):
        inst_p, cls_p = build_dreambooth_prompts("sksacne", "facial acne close-up")
        self.assertIn("sksacne", inst_p)
        self.assertNotIn("sksacne", cls_p)

        with tempfile.TemporaryDirectory() as tmp:
            save_lora_metadata(tmp, {
                "trainer": "dreambooth_lora",
                "model_id": "runwayml/stable-diffusion-v1-5",
                "instance_token": "sksacne",
                "instance_prompt": inst_p,
            })
            meta = load_lora_metadata(tmp)
            self.assertEqual(meta["trainer"], "dreambooth_lora")
            self.assertEqual(build_default_prompt("acne", lora_meta=meta), inst_p)
            self.assertEqual(
                build_default_prompt("acne", custom_prompt="photo of {token} {class}", lora_meta=meta),
                "photo of sksacne acne",
            )

    def test_config_validates_diffusion_mode(self):
        GeneratorConfig(mode="diffusion", diffusion_mode="txt2img").validate()
        with self.assertRaises(ValueError):
            GeneratorConfig(mode="diffusion", diffusion_mode="invalid").validate()

    def test_seed_cleaner_rejects_dark_triangles_and_duplicates(self):
        with tempfile.TemporaryDirectory() as tmp:
            # 1. Clean textured image
            clean = Image.new("RGB", (128, 128), (210, 168, 140))
            d = ImageDraw.Draw(clean)
            d.ellipse([28, 28, 100, 100], fill=(165, 62, 68))
            d.ellipse([48, 46, 80, 74], fill=(195, 112, 104))
            clean.save(os.path.join(tmp, "clean_1.png"))

            # 2. Exact duplicate of clean_1
            clean.save(os.path.join(tmp, "clean_1_copy.png"))

            # 3. Pre-rotated black-triangle garbage
            bad = Image.new("RGB", (128, 128), (15, 10, 8))
            bd = ImageDraw.Draw(bad)
            bd.polygon([(35, 128), (128, 35), (128, 128)], fill=(205, 165, 140))
            bad.save(os.path.join(tmp, "rotated_bad.png"))

            kept, report = clean_training_seeds(tmp, resolution=128)
            self.assertEqual(report["total_scanned"], 3)
            self.assertEqual(report["kept_clean"], 1)
            self.assertEqual(report["rejected_count"], 2)
            self.assertEqual(len(kept), 1)

    def test_colab_notebook_is_valid_json(self):
        nb_path = os.path.join(os.path.dirname(__file__), "..", "notebooks", "DreamBooth_LoRA_Colab.ipynb")
        with open(nb_path, encoding="utf-8") as f:
            nb = json.load(f)
        self.assertEqual(nb["nbformat"], 4)
        self.assertGreaterEqual(len(nb["cells"]), 6)
        self.assertEqual(nb["metadata"]["accelerator"], "GPU")


if __name__ == "__main__":
    unittest.main()
