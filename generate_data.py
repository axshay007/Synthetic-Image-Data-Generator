#!/usr/bin/env python3
"""CLI entry point for the Synthetic Image Data Generator.

Examples:
    # Run an instant self-contained demo (creates mock injury & fungal_infection seeds)
    python3 generate_data.py --demo --target_per_class 60

    # Expand your own dataset using CPU-friendly domain augmentation (great for 20->200)
    python3 generate_data.py --input my_data --output expanded_data --mode augment --target_per_class 200

    # Expand 200->2000 using hybrid DiffAugment-GAN + augmentation (requires TensorFlow)
    python3 generate_data.py --input my_data --output expanded_data --mode hybrid --gan_ratio 0.5 --epochs 200 --target_per_class 2000
"""

import argparse
import os
import random
from PIL import Image, ImageDraw, ImageFilter

from data_generator.config import GeneratorConfig, VALID_MODES, VALID_PRESETS
from data_generator.pipeline import DataGeneratorPipeline


def _create_demo_dataset(demo_dir: str, seeds_per_class: int = 12, size: int = 128) -> str:
    """Create clearly distinct synthetic mock images for 'injury' and 'fungal_infection'."""
    rng = random.Random(123)
    for class_name in ("injury", "fungal_infection"):
        cls_dir = os.path.join(demo_dir, class_name)
        os.makedirs(cls_dir, exist_ok=True)
        for i in range(seeds_per_class):
            # Skin-like warm backdrop with subtle tone variation
            base_r = rng.randint(195, 228)
            base_g = rng.randint(150, 185)
            base_b = rng.randint(120, 155)
            img = Image.new("RGB", (size, size), (base_r, base_g, base_b))
            draw = ImageDraw.Draw(img)

            # Subtle background mottling
            for _ in range(18):
                bx = rng.randint(0, size)
                by = rng.randint(0, size)
                br = rng.randint(8, 28)
                delta = rng.randint(-18, 18)
                tone = (
                    max(0, min(255, base_r + delta)),
                    max(0, min(255, base_g + delta)),
                    max(0, min(255, base_b + delta)),
                )
                draw.ellipse([bx - br, by - br, bx + br, by + br], fill=tone)

            cx = size // 2 + rng.randint(-16, 16)
            cy = size // 2 + rng.randint(-16, 16)

            if class_name == "injury":
                # Elongated bruise/abrasion mark
                rx = rng.randint(22, 38)
                ry = rng.randint(8, 16)
                draw.ellipse([cx - rx - 8, cy - ry - 8, cx + rx + 8, cy + ry + 8], fill=(165, 72, 78))
                draw.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=(115, 28, 34))
                # Highlight abrasion streak
                draw.line(
                    [(cx - rx + 6, cy + rng.randint(-3, 3)), (cx + rx - 6, cy + rng.randint(-3, 3))],
                    fill=(195, 58, 52),
                    width=rng.randint(2, 4),
                )
            else:
                # Ring-shaped fungal patch with scaly rim
                r_outer = rng.randint(22, 36)
                r_inner = max(8, r_outer - rng.randint(8, 14))
                draw.ellipse([cx - r_outer, cy - r_outer, cx + r_outer, cy + r_outer], fill=(168, 62, 68))
                draw.ellipse([cx - r_inner, cy - r_inner, cx + r_inner, cy + r_inner], fill=(215, 178, 152))
                for _ in range(14):
                    ang = rng.uniform(0, 6.283)
                    dist = rng.uniform(r_inner, r_outer)
                    px = cx + int(dist * __import__("math").cos(ang))
                    py = cy + int(dist * __import__("math").sin(ang))
                    pr = rng.randint(2, 5)
                    draw.ellipse([px - pr, py - pr, px + pr, py + pr], fill=(230, 198, 185))

            img = img.filter(ImageFilter.GaussianBlur(radius=0.8))
            img.save(os.path.join(cls_dir, f"{class_name}_seed_{i + 1:03d}.png"))

    return demo_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Synthetic Image Data Generator (Augment / DiffAugment-GAN / Hybrid)"
    )
    parser.add_argument("--input", type=str, default="raw_data", help="Input seed dataset folder")
    parser.add_argument("--output", type=str, default="generated_dataset", help="Output dataset folder")
    parser.add_argument("--mode", choices=VALID_MODES, default="hybrid", help="Generation mode")
    parser.add_argument("--preset", choices=VALID_PRESETS, default="photoreal_medical", help="Augmentation preset")
    parser.add_argument("--target_per_class", type=int, default=200, help="Synthetic images to export per class")
    parser.add_argument("--image_size", type=int, default=128, help="Output image width/height in pixels")
    parser.add_argument("--no_realism_ops", action="store_true", help="Disable elastic warp, lighting gradients, WB & ISP noise")
    parser.add_argument("--no_tone_transfer", action="store_true", help="Disable cross-seed skin/lighting tone transfer")
    parser.add_argument("--tone_transfer_strength", type=float, default=0.45, help="Strength of cross-seed tone transfer (0-1)")
    parser.add_argument("--gan_ratio", type=float, default=0.5, help="Fraction of AI-generated images in hybrid mode")
    parser.add_argument("--min_gan_samples", type=int, default=50, help="Minimum seed count to enable GAN in hybrid mode")
    parser.add_argument("--epochs", type=int, default=150, help="GAN training epochs per class")
    parser.add_argument("--batch_size", type=int, default=16, help="GAN mini-batch size")
    parser.add_argument("--latent_dim", type=int, default=128, help="GAN latent vector size")
    parser.add_argument("--no_diffaugment", action="store_true", help="Disable DiffAugment during GAN training")
    parser.add_argument("--save_models", type=str, default=None, help="Directory to save trained GAN weights")
    parser.add_argument("--diffusion_mode", choices=("auto", "txt2img", "img2img"), default="auto", help="Diffusion synthesis mode ('auto' picks txt2img when LoRA is loaded)")
    parser.add_argument("--diffusion_model_id", type=str, default=None, help="Base Hugging Face model ID (e.g. runwayml/stable-diffusion-v1-5 or SDXL)")
    parser.add_argument("--diffusion_prompt", type=str, default=None, help="Custom prompt for diffusion mode (supports {class} and {token})")
    parser.add_argument("--diffusion_strength", type=float, default=0.45, help="Img2Img denoise strength (0.15-0.85)")
    parser.add_argument("--diffusion_steps", type=int, default=28, help="Diffusion inference steps")
    parser.add_argument("--lora_path", type=str, default=None, help="Optional LoRA / DreamBooth+LoRA weights folder")
    parser.add_argument("--lora_scale", type=float, default=0.85, help="LoRA adapter strength (0.4-1.1)")
    parser.add_argument("--min_hash_distance", type=int, default=3, help="Min dHash Hamming distance between kept fakes")
    parser.add_argument("--min_seed_hash_distance", type=int, default=1, help="Min dHash Hamming distance vs raw seeds")
    parser.add_argument("--include_seeds", action="store_true", help="Also copy original seed images into output")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--demo", action="store_true", help="Generate mock injury/fungal_infection seeds and run pipeline")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    input_dir = args.input
    output_dir = args.output
    if args.demo:
        input_dir = os.path.join("demo_workspace", "mock_seeds")
        if output_dir == "generated_dataset":
            output_dir = os.path.join("demo_workspace", "generated_output")
        print(f"Creating demo mock dataset in {input_dir} ...")
        _create_demo_dataset(input_dir, seeds_per_class=12, size=args.image_size)

    cfg = GeneratorConfig(
        input_dir=input_dir,
        output_dir=output_dir,
        save_models_dir=args.save_models,
        mode=args.mode,
        preset=args.preset,
        target_per_class=args.target_per_class,
        image_size=args.image_size,
        seed=args.seed,
        include_original_seeds=args.include_seeds,
        enable_realism_ops=not args.no_realism_ops,
        enable_tone_transfer=not args.no_tone_transfer,
        tone_transfer_strength=args.tone_transfer_strength,
        gan_ratio=args.gan_ratio,
        min_gan_samples=args.min_gan_samples,
        gan_epochs=args.epochs,
        gan_batch_size=args.batch_size,
        latent_dim=args.latent_dim,
        use_diffaugment=not args.no_diffaugment,
        diffusion_mode=args.diffusion_mode,
        diffusion_model_id=args.diffusion_model_id,
        diffusion_prompt=args.diffusion_prompt,
        diffusion_strength=args.diffusion_strength,
        diffusion_steps=args.diffusion_steps,
        lora_path=args.lora_path,
        lora_scale=args.lora_scale,
        min_hash_distance=args.min_hash_distance,
        min_seed_hash_distance=args.min_seed_hash_distance,
    )

    pipeline = DataGeneratorPipeline(cfg)
    pipeline.run()


if __name__ == "__main__":
    main()
