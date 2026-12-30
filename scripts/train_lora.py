#!/usr/bin/env python3
"""Minimal LoRA fine-tuning helper for 20-200 domain seed images (GPU required).

Creates a compact `.safetensors` LoRA adapter that captures your specific visual
domain (e.g., injury, fungal_infection) so you can plug it directly into:
  - CLI:        python3 generate_data.py --mode diffusion --lora_path lora_out/
  - Web Studio: Paste `lora_out/` into the LoRA Weights Path field.

Usage (on Colab T4 or any CUDA GPU):
    pip install -r requirements-diffusion.txt
    python3 scripts/train_lora.py \
        --data_dir my_raw_data/injury \
        --output_dir lora_injury \
        --instance_prompt "a clinical close-up photograph of sksinjury lesion" \
        --steps 400
"""

from __future__ import annotations

import argparse
import os
import random
from pathlib import Path
from PIL import Image


SUPPORTED = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def parse_args():
    p = argparse.ArgumentParser(description="Fine-tune a lightweight SD v1.5 LoRA adapter on 20-200 images")
    p.add_argument("--model_id", type=str, default="runwayml/stable-diffusion-v1-5")
    p.add_argument("--data_dir", type=str, required=True, help="Folder of 20-200 real seed images for one class")
    p.add_argument("--output_dir", type=str, required=True, help="Directory to save LoRA weights")
    p.add_argument("--instance_prompt", type=str, required=True, help="Prompt describing the class/domain")
    p.add_argument("--resolution", type=int, default=512)
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--learning_rate", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def load_training_images(data_dir: str, resolution: int):
    paths = [
        p for p in sorted(Path(data_dir).rglob("*"))
        if p.is_file() and p.suffix.lower() in SUPPORTED
    ]
    if not paths:
        raise FileNotFoundError(f"No valid images found in {data_dir}")
    imgs = []
    for path in paths:
        with Image.open(path) as img:
            imgs.append(img.convert("RGB").resize((resolution, resolution), Image.Resampling.BICUBIC))
    return imgs


def main():
    args = parse_args()
    import numpy as np
    import torch
    import torch.nn.functional as F
    from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
    from peft import LoraConfig, get_peft_model
    from transformers import CLIPTextModel, CLIPTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    weight_dtype = torch.float16 if device == "cuda" else torch.float32
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)

    images = load_training_images(args.data_dir, args.resolution)
    print(f"Loaded {len(images)} training images from {args.data_dir} on {device}")

    tokenizer = CLIPTokenizer.from_pretrained(args.model_id, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(args.model_id, subfolder="text_encoder").to(device, dtype=weight_dtype)
    vae = AutoencoderKL.from_pretrained(args.model_id, subfolder="vae").to(device, dtype=weight_dtype)
    unet = UNet2DConditionModel.from_pretrained(args.model_id, subfolder="unet").to(device)
    scheduler = DDPMScheduler.from_pretrained(args.model_id, subfolder="scheduler")

    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)

    lora_cfg = LoraConfig(
        r=args.rank,
        lora_alpha=args.rank,
        init_lora_weights="gaussian",
        target_modules=["to_k", "to_q", "to_v", "to_out.0"],
    )
    unet = get_peft_model(unet, lora_cfg)
    unet.train()

    optimizer = torch.optim.AdamW(unet.parameters(), lr=args.learning_rate)

    tokens = tokenizer(
        [args.instance_prompt],
        padding="max_length",
        max_length=tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    ).input_ids.to(device)
    with torch.no_grad():
        encoder_hidden = text_encoder(tokens)[0]

    for step in range(1, args.steps + 1):
        img = rng.choice(images)
        if rng.random() < 0.5:
            img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        arr = np.asarray(img, dtype=np.float32) / 127.5 - 1.0
        pixel = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device, dtype=weight_dtype)

        with torch.no_grad():
            latents = vae.encode(pixel).latent_dist.sample() * vae.config.scaling_factor

        noise = torch.randn_like(latents)
        timesteps = torch.randint(0, scheduler.config.num_train_timesteps, (1,), device=device).long()
        noisy_latents = scheduler.add_noise(latents, noise, timesteps)

        pred = unet(noisy_latents.float(), timesteps, encoder_hidden.float()).sample
        loss = F.mse_loss(pred, noise.float())

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step == 1 or step % 50 == 0 or step == args.steps:
            print(f"  Step {step:>4}/{args.steps} | loss={float(loss):.4f}")

    os.makedirs(args.output_dir, exist_ok=True)
    unet.save_pretrained(args.output_dir)
    print(f"Saved LoRA adapter to {args.output_dir}")


if __name__ == "__main__":
    main()
