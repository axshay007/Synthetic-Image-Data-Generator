#!/usr/bin/env python3
"""DreamBooth + LoRA Trainer with Prior-Preservation Loss & Seed Cleaning.

Designed for small real-world datasets (20-200 images, e.g. acne, injuries,
fungal infections) on a single 12-16 GB GPU (such as a free Google Colab T4).

Key upgrades over plain LoRA (scripts/train_lora.py):
1. Automatic Seed Quality Gate: filters out dark/black rotation triangles,
   blown-out clipping, blurry shots, and near-duplicate pre-augmented copies
   BEFORE training so the model never learns garbage artifacts.
2. DreamBooth Unique Identifier Token (e.g. 'sksacne') paired with Prior
   Preservation Loss (L_instance + lambda * L_class) to prevent overfitting
   and keep generated faces/skin natural and diverse.
3. Upright-safe defaults (--allow_vflip off by default so portrait/acne faces
   never train upside-down).
4. Min-SNR gamma loss weighting (default 5.0) for sharper, cleaner textures.
5. Saves Diffusers-compatible `pytorch_lora_weights.safetensors` PLUS
   `lora_metadata.json` so `generate_data.py --mode diffusion` auto-loads
   the exact model ID, instance token, and recommended prompt.

Usage (GPU required — see notebooks/DreamBooth_LoRA_Colab.ipynb for free T4):
    pip install -r requirements-diffusion.txt
    python3 scripts/train_dreambooth_lora.py \
        --data_dir my_raw_data/acne \
        --output_dir lora_acne \
        --instance_token sksacne \
        --class_noun "acne skin close-up portrait" \
        --with_prior_preservation \
        --num_class_images 60 \
        --steps 600
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from PIL import Image, ImageOps

# Allow importing repository modules whether executed from root or scripts/
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data_generator.quality_filter import (
    compute_clipped_ratio,
    compute_contrast_std,
    compute_dhash,
    compute_sharpness,
    hamming_distance,
)
from evaluate_dataset import compute_dead_border_metrics, extract_root_parent


SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def clean_training_seeds(
    data_dir: str,
    resolution: int = 512,
    max_dark_tile_pct: float = 12.0,
    max_clipped_ratio: float = 0.22,
    min_sharpness: float = 2.5,
    min_contrast_std: float = 8.0,
    min_hash_distance: int = 4,
) -> Tuple[List[Image.Image], Dict]:
    """Load, audit, deduplicate, and clean seed images before DreamBooth training.

    Prevents pre-rotated black-triangle copies (e.g. Keras `_0_1234.jpeg`) from
    poisoning the learned LoRA weights.
    """
    paths = [
        p for p in sorted(Path(data_dir).rglob("*"))
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS
    ]
    if not paths:
        raise FileNotFoundError(f"No valid images found in {data_dir}")

    kept_images: List[Image.Image] = []
    kept_hashes: List[int] = []
    kept_roots = set()
    rejected: List[Dict[str, str]] = []

    for p in paths:
        try:
            with Image.open(p) as raw:
                img = ImageOps.exif_transpose(raw).convert("RGB")
                # Center-crop to square so aspect ratios are NEVER stretched or skewed
                w, h = img.size
                side = min(w, h)
                left = (w - side) // 2
                top = (h - side) // 2
                img = img.crop((left, top, left + side, top + side))
                img = img.resize((resolution, resolution), Image.Resampling.BICUBIC)
        except Exception as exc:
            rejected.append({"file": p.name, "reason": f"unreadable: {exc}"})
            continue

        dead = compute_dead_border_metrics(img)
        sharp = compute_sharpness(img)
        contrast = compute_contrast_std(img)
        clipped = compute_clipped_ratio(img)
        dh = compute_dhash(img)
        root = extract_root_parent(p.name)

        reason = None
        if dead["black_pct"] >= 18.0 or dead["flat_dark_tile_pct"] >= max_dark_tile_pct or dead["flat_dark_corners"] >= 2:
            reason = f"dark_border_triangle(black={dead['black_pct']:.0f}%,tile={dead['flat_dark_tile_pct']:.0f}%)"
        elif dead["white_pct"] >= 25.0:
            reason = f"white_padding({dead['white_pct']:.0f}%)"
        elif clipped > max_clipped_ratio:
            reason = f"clipped_exposure({clipped * 100:.0f}%)"
        elif sharp < min_sharpness:
            reason = f"too_blurry({sharp:.1f})"
        elif contrast < min_contrast_std:
            reason = f"low_contrast({contrast:.1f})"
        elif any(hamming_distance(dh, kh) < min_hash_distance for kh in kept_hashes):
            reason = "near_duplicate_seed"

        if reason:
            rejected.append({"file": p.name, "reason": reason})
            continue

        kept_images.append(img)
        kept_hashes.append(dh)
        kept_roots.add(root)

    report = {
        "total_scanned": len(paths),
        "kept_clean": len(kept_images),
        "unique_root_parents": len(kept_roots),
        "rejected_count": len(rejected),
        "rejected_sample": rejected[:25],
    }
    return kept_images, report


def build_dreambooth_prompts(
    instance_token: str,
    class_noun: str,
    instance_prompt: Optional[str] = None,
    class_prompt: Optional[str] = None,
) -> Tuple[str, str]:
    """Return canonical (instance_prompt, class_prompt) for DreamBooth + LoRA."""
    tok = instance_token.strip()
    noun = class_noun.strip()
    inst = instance_prompt.strip() if instance_prompt else (
        f"a close-up clinical photograph of {tok} {noun}, natural skin texture, realistic lighting"
    )
    cls = class_prompt.strip() if class_prompt else (
        f"a close-up clinical photograph of {noun}, natural skin texture, realistic lighting"
    )
    return inst, cls


def save_lora_metadata(output_dir: str, metadata: Dict) -> str:
    """Persist adapter metadata alongside weights so generation auto-configures itself."""
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, "lora_metadata.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    return path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train DreamBooth + LoRA with prior preservation on 20-200 clean images")
    p.add_argument("--model_id", type=str, default="runwayml/stable-diffusion-v1-5", help="Base Diffusers model ID")
    p.add_argument("--data_dir", type=str, required=True, help="Folder containing real seed images for one class")
    p.add_argument("--output_dir", type=str, required=True, help="Output folder for LoRA weights & metadata")
    p.add_argument("--instance_token", type=str, default="skscond", help="Unique rare identifier token (e.g. sksacne)")
    p.add_argument("--class_noun", type=str, default="skin condition close-up", help="Generic class description")
    p.add_argument("--instance_prompt", type=str, default=None, help="Override full instance prompt")
    p.add_argument("--class_prompt", type=str, default=None, help="Override full class/prior prompt")

    # Prior preservation (DreamBooth core)
    p.add_argument("--with_prior_preservation", action="store_true", help="Enable DreamBooth prior-preservation loss")
    p.add_argument("--prior_loss_weight", type=float, default=1.0, help="Weight lambda on prior-preservation loss")
    p.add_argument("--num_class_images", type=int, default=60, help="Number of generic class images for prior preservation")
    p.add_argument("--class_data_dir", type=str, default=None, help="Optional folder to cache/supply prior class images")

    # Training hyperparameters (tuned for 12-16 GB GPU / Colab T4)
    p.add_argument("--resolution", type=int, default=512, help="Training resolution (512 for SD 1.5, 1024 for SDXL)")
    p.add_argument("--steps", type=int, default=600, help="Total optimizer steps")
    p.add_argument("--rank", type=int, default=16, help="LoRA rank (8-32 typical; 16 is strong for skin textures)")
    p.add_argument("--lora_alpha", type=int, default=16, help="LoRA scaling alpha")
    p.add_argument("--learning_rate", type=float, default=1e-4, help="UNet LoRA learning rate")
    p.add_argument("--train_text_encoder", action="store_true", help="Also adapt CLIP text encoder with LoRA (good for <30 seeds)")
    p.add_argument("--text_encoder_lr", type=float, default=2e-5, help="Text encoder LoRA learning rate")
    p.add_argument("--gradient_accumulation_steps", type=int, default=2)
    p.add_argument("--snr_gamma", type=float, default=5.0, help="Min-SNR loss weighting gamma (0 disables)")
    p.add_argument("--allow_vflip", action="store_true", help="Allow vertical flips (OFF by default so faces stay upright)")
    p.add_argument("--skip_seed_clean", action="store_true", help="Skip automatic black-triangle/duplicate seed cleaning")
    p.add_argument("--save_sample_grid", action="store_true", help="Generate a 2x2 preview grid after training finishes")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def _compute_snr_weights(timesteps, noise_scheduler, gamma: float, torch_mod):
    alphas_cumprod = noise_scheduler.alphas_cumprod.to(timesteps.device)
    sqrt_alpha = alphas_cumprod[timesteps] ** 0.5
    sqrt_one_minus = (1.0 - alphas_cumprod[timesteps]) ** 0.5
    snr = (sqrt_alpha / sqrt_one_minus) ** 2
    gamma_t = torch_mod.full_like(snr, gamma)
    return torch_mod.minimum(snr, gamma_t) / torch_mod.clamp(snr, min=1e-6)


def _prepare_class_images(
    model_id: str,
    class_prompt: str,
    class_dir: str,
    num_needed: int,
    resolution: int,
    device: str,
    weight_dtype,
    seed: int,
) -> List[Image.Image]:
    """Load existing or generate missing generic prior-preservation class images."""
    os.makedirs(class_dir, exist_ok=True)
    existing_paths = [
        p for p in sorted(Path(class_dir).iterdir())
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS
    ]
    imgs: List[Image.Image] = []
    for p in existing_paths[:num_needed]:
        with Image.open(p) as im:
            imgs.append(im.convert("RGB").resize((resolution, resolution), Image.Resampling.BICUBIC))

    missing = num_needed - len(imgs)
    if missing <= 0:
        print(f"Loaded {len(imgs)} cached prior-preservation class images from {class_dir}")
        return imgs

    import torch
    from diffusers import AutoPipelineForText2Image, DPMSolverMultistepScheduler

    print(f"Generating {missing} prior-preservation class images in {class_dir} ...")
    pipe = AutoPipelineForText2Image.from_pretrained(model_id, torch_dtype=weight_dtype, safety_checker=None)
    try:
        pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    except Exception:
        pass
    pipe = pipe.to(device)
    if hasattr(pipe, "enable_attention_slicing"):
        pipe.enable_attention_slicing()

    for i in range(missing):
        g = torch.Generator(device=device).manual_seed(seed + 10000 + i)
        out = pipe(
            prompt=class_prompt,
            negative_prompt="blurry, cartoon, illustration, watermark, distorted, black border",
            height=resolution,
            width=resolution,
            num_inference_steps=20,
            guidance_scale=6.5,
            generator=g,
        ).images[0].convert("RGB")
        save_path = os.path.join(class_dir, f"prior_{len(imgs):04d}.png")
        out.save(save_path)
        imgs.append(out)
        if (i + 1) % 10 == 0 or i + 1 == missing:
            print(f"  Generated {i + 1}/{missing} prior images")

    del pipe
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return imgs


def main() -> None:
    args = parse_args()

    try:
        import numpy as np
        import torch
        import torch.nn.functional as F
        from diffusers import (
            AutoencoderKL,
            DDPMScheduler,
            StableDiffusionPipeline,
            UNet2DConditionModel,
        )
        from peft import LoraConfig, get_peft_model
        from transformers import CLIPTextModel, CLIPTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "Missing GPU Diffusion dependencies. Run: pip install -r requirements-diffusion.txt"
        ) from exc

    device = "cuda" if torch.cuda.is_available() else (
        "mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu"
    )
    weight_dtype = torch.float16 if device in ("cuda", "mps") else torch.float32
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)

    inst_prompt, cls_prompt = build_dreambooth_prompts(
        args.instance_token, args.class_noun, args.instance_prompt, args.class_prompt
    )
    print(f"=== DreamBooth + LoRA Trainer ({device}) ===")
    print(f"  Instance prompt: {inst_prompt}")
    if args.with_prior_preservation:
        print(f"  Class prompt:    {cls_prompt} (lambda={args.prior_loss_weight})")

    # 1. Load & clean input seed dataset (removes black-triangle Keras dupes!)
    if args.skip_seed_clean:
        paths = [p for p in sorted(Path(args.data_dir).rglob("*")) if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS]
        instance_images = []
        for p in paths:
            with Image.open(p) as im:
                instance_images.append(ImageOps.exif_transpose(im).convert("RGB").resize((args.resolution, args.resolution), Image.Resampling.BICUBIC))
        clean_report = {"total_scanned": len(paths), "kept_clean": len(instance_images), "rejected_count": 0}
    else:
        instance_images, clean_report = clean_training_seeds(args.data_dir, resolution=args.resolution)
        print(
            f"  Seed Audit: kept {clean_report['kept_clean']}/{clean_report['total_scanned']} clean images "
            f"({clean_report['unique_root_parents']} unique base photos, rejected {clean_report['rejected_count']})"
        )
        if not instance_images:
            raise RuntimeError("All seed images were rejected by quality gate! Clean your folder or pass --skip_seed_clean.")

    # 2. Optional DreamBooth prior-preservation class images
    class_images: List[Image.Image] = []
    if args.with_prior_preservation:
        cls_dir = args.class_data_dir or os.path.join(args.output_dir, "_prior_class_images")
        class_images = _prepare_class_images(
            model_id=args.model_id,
            class_prompt=cls_prompt,
            class_dir=cls_dir,
            num_needed=args.num_class_images,
            resolution=args.resolution,
            device=device,
            weight_dtype=weight_dtype,
            seed=args.seed,
        )

    # 3. Load base Stable Diffusion modules
    tokenizer = CLIPTokenizer.from_pretrained(args.model_id, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(args.model_id, subfolder="text_encoder").to(device)
    vae = AutoencoderKL.from_pretrained(args.model_id, subfolder="vae").to(device, dtype=weight_dtype)
    unet = UNet2DConditionModel.from_pretrained(args.model_id, subfolder="unet").to(device)
    noise_scheduler = DDPMScheduler.from_pretrained(args.model_id, subfolder="scheduler")

    vae.requires_grad_(False)
    unet.requires_grad_(False)
    text_encoder.requires_grad_(False)

    if hasattr(unet, "enable_gradient_checkpointing"):
        unet.enable_gradient_checkpointing()

    # 4. Attach LoRA adapters to UNet (and optionally Text Encoder)
    unet_lora_cfg = LoraConfig(
        r=args.rank,
        lora_alpha=args.lora_alpha,
        init_lora_weights="gaussian",
        target_modules=["to_k", "to_q", "to_v", "to_out.0"],
    )
    unet = get_peft_model(unet, unet_lora_cfg)
    params_to_opt = [{"params": [p for p in unet.parameters() if p.requires_grad], "lr": args.learning_rate}]

    if args.train_text_encoder:
        te_lora_cfg = LoraConfig(
            r=max(4, args.rank // 2),
            lora_alpha=max(4, args.lora_alpha // 2),
            init_lora_weights="gaussian",
            target_modules=["q_proj", "k_proj", "v_proj", "out_proj"],
        )
        text_encoder = get_peft_model(text_encoder, te_lora_cfg)
        params_to_opt.append({
            "params": [p for p in text_encoder.parameters() if p.requires_grad],
            "lr": args.text_encoder_lr,
        })

    optimizer = torch.optim.AdamW(params_to_opt, weight_decay=1e-2)

    def _encode_prompt(text: str):
        ids = tokenizer(
            [text],
            padding="max_length",
            max_length=tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        ).input_ids.to(device)
        return ids

    inst_ids = _encode_prompt(inst_prompt)
    cls_ids = _encode_prompt(cls_prompt) if args.with_prior_preservation else None

    def _img_to_latent(pil_img: Image.Image):
        im = pil_img
        if rng.random() < 0.5:
            im = im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        if args.allow_vflip and rng.random() < 0.5:
            im = im.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        arr = (np.asarray(im, dtype=np.float32) / 127.5) - 1.0
        px = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device, dtype=weight_dtype)
        with torch.no_grad():
            return vae.encode(px).latent_dist.sample() * vae.config.scaling_factor

    # 5. Training loop
    started = time.perf_counter()
    unet.train()
    if args.train_text_encoder:
        text_encoder.train()
    optimizer.zero_grad()

    loss_history: List[float] = []
    for step in range(1, args.steps + 1):
        latents = _img_to_latent(rng.choice(instance_images))
        if args.train_text_encoder:
            inst_hidden = text_encoder(inst_ids)[0]
        else:
            with torch.no_grad():
                inst_hidden = text_encoder(inst_ids)[0]

        noise = torch.randn_like(latents)
        t = torch.randint(0, noise_scheduler.config.num_train_timesteps, (1,), device=device).long()
        noisy = noise_scheduler.add_noise(latents, noise, t)
        pred = unet(noisy.float(), t, inst_hidden.float()).sample
        loss_inst = F.mse_loss(pred, noise.float(), reduction="none").mean(dim=(1, 2, 3))
        if args.snr_gamma > 0:
            loss_inst = loss_inst * _compute_snr_weights(t, noise_scheduler, args.snr_gamma, torch)
        loss = loss_inst.mean()

        # DreamBooth prior-preservation branch
        if args.with_prior_preservation and class_images and cls_ids is not None:
            cls_lat = _img_to_latent(rng.choice(class_images))
            if args.train_text_encoder:
                cls_hidden = text_encoder(cls_ids)[0]
            else:
                with torch.no_grad():
                    cls_hidden = text_encoder(cls_ids)[0]
            c_noise = torch.randn_like(cls_lat)
            c_t = torch.randint(0, noise_scheduler.config.num_train_timesteps, (1,), device=device).long()
            c_noisy = noise_scheduler.add_noise(cls_lat, c_noise, c_t)
            c_pred = unet(c_noisy.float(), c_t, cls_hidden.float()).sample
            loss_cls = F.mse_loss(c_pred, c_noise.float(), reduction="none").mean(dim=(1, 2, 3))
            if args.snr_gamma > 0:
                loss_cls = loss_cls * _compute_snr_weights(c_t, noise_scheduler, args.snr_gamma, torch)
            loss = loss + args.prior_loss_weight * loss_cls.mean()

        (loss / args.gradient_accumulation_steps).backward()
        loss_val = float(loss.detach().item())
        loss_history.append(loss_val)

        if step % args.gradient_accumulation_steps == 0 or step == args.steps:
            torch.nn.utils.clip_grad_norm_(unet.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad()

        if step == 1 or step % 50 == 0 or step == args.steps:
            recent = sum(loss_history[-25:]) / len(loss_history[-25:])
            print(f"  Step {step:>4}/{args.steps} | loss={loss_val:.4f} (avg25={recent:.4f})")

    elapsed = round(time.perf_counter() - started, 1)

    # 6. Save PEFT adapter AND Diffusers-compatible LoRA safetensors + metadata
    os.makedirs(args.output_dir, exist_ok=True)
    unet_peft_dir = os.path.join(args.output_dir, "unet_peft")
    unet.save_pretrained(unet_peft_dir)
    if args.train_text_encoder:
        text_encoder.save_pretrained(os.path.join(args.output_dir, "text_encoder_peft"))

    # Also export standard Diffusers single-file weights when utility is available
    diffusers_weights_saved = False
    try:
        from diffusers.utils import convert_state_dict_to_diffusers
        from peft import get_peft_model_state_dict

        unet_lora_layers = convert_state_dict_to_diffusers(get_peft_model_state_dict(unet))
        te_lora_layers = (
            convert_state_dict_to_diffusers(get_peft_model_state_dict(text_encoder))
            if args.train_text_encoder
            else None
        )
        StableDiffusionPipeline.save_lora_weights(
            save_directory=args.output_dir,
            unet_lora_layers=unet_lora_layers,
            text_encoder_lora_layers=te_lora_layers,
        )
        diffusers_weights_saved = True
    except Exception as exc:
        print(f"  Note: PEFT weights saved in {unet_peft_dir} (Diffusers single-file export skipped: {exc})")

    metadata = {
        "trainer": "dreambooth_lora" if args.with_prior_preservation else "lora",
        "model_id": args.model_id,
        "instance_token": args.instance_token,
        "class_noun": args.class_noun,
        "instance_prompt": inst_prompt,
        "class_prompt": cls_prompt if args.with_prior_preservation else None,
        "with_prior_preservation": bool(args.with_prior_preservation),
        "prior_loss_weight": args.prior_loss_weight if args.with_prior_preservation else None,
        "num_class_images": len(class_images),
        "resolution": args.resolution,
        "steps": args.steps,
        "rank": args.rank,
        "lora_alpha": args.lora_alpha,
        "train_text_encoder": bool(args.train_text_encoder),
        "snr_gamma": args.snr_gamma,
        "allow_vflip": bool(args.allow_vflip),
        "diffusers_weights_saved": diffusers_weights_saved,
        "unet_peft_dir": "unet_peft",
        "seed_audit": clean_report,
        "training_seconds": elapsed,
        "final_avg25_loss": round(sum(loss_history[-25:]) / max(1, len(loss_history[-25:])), 4),
    }
    meta_path = save_lora_metadata(args.output_dir, metadata)
    print(f"\nSaved DreamBooth+LoRA adapter to {args.output_dir} ({elapsed}s)")
    print(f"  Metadata: {meta_path}")

    if args.save_sample_grid:
        from data_generator.diffusion_backend import DiffusionImg2ImgBackend
        gen = DiffusionImg2ImgBackend(
            model_id=args.model_id,
            lora_path=args.output_dir,
            strength=0.50,
            seed=args.seed,
        )
        samples, _ = gen.generate_txt2img(
            class_name=args.class_noun,
            num_images=4,
            target_size=args.resolution,
            prompt=inst_prompt,
        )
        grid = Image.new("RGB", (args.resolution * 2, args.resolution * 2))
        for i, im in enumerate(samples):
            grid.paste(im, ((i % 2) * args.resolution, (i // 2) * args.resolution))
        grid_path = os.path.join(args.output_dir, "sample_grid.png")
        grid.save(grid_path)
        print(f"  Sample grid: {grid_path}")


if __name__ == "__main__":
    main()
