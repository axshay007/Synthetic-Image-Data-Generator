"""Photorealistic Pretrained Diffusion Img2Img + LoRA Backend.

Uses lazy imports for PyTorch and Hugging Face Diffusers so the rest of the
Synthetic Image Data Generator runs cleanly on CPU-only environments without
heavy GPU libraries installed.

Why this backend produces far more realistic images on 20-200 seeds than a
from-scratch DCGAN:
- Pretrained Stable Diffusion already understands human skin texture, natural
  lighting, optics, shadows, and anatomical realism.
- Img2Img denoising (strength ~0.35-0.60) transforms each real seed into a
  brand-new, structurally faithful, photorealistic sample.
- Optional LoRA weights (fine-tuned on your 20-200 images via scripts/train_lora.py)
  lock in domain-specific pathology appearance (e.g., injury, fungal infection).
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass
from typing import List, Optional, Tuple
from PIL import Image


DEFAULT_MODEL_ID = "runwayml/stable-diffusion-v1-5"
DEFAULT_NEGATIVE_PROMPT = (
    "cartoon, illustration, painting, 3d render, cgi, blurry, out of focus, "
    "low quality, watermark, text, logo, artificial border, oversaturated, deformed"
)


def is_diffusion_backend_available() -> Tuple[bool, str]:
    """Return whether PyTorch and Hugging Face Diffusers are installed."""
    missing = []
    for mod in ("torch", "diffusers", "transformers"):
        try:
            __import__(mod)
        except ImportError:
            missing.append(mod)
    if missing:
        return (
            False,
            f"Missing optional Diffusion dependencies: {', '.join(missing)}. "
            "Install via pip install -r requirements-diffusion.txt",
        )
    return True, "Diffusion Img2Img + LoRA backend ready."


def build_default_prompt(class_name: str, custom_prompt: Optional[str] = None) -> str:
    """Construct a photorealistic domain prompt for a class label."""
    if custom_prompt and custom_prompt.strip():
        return custom_prompt.strip().replace("{class}", class_name.replace("_", " "))
    readable = class_name.replace("_", " ").strip()
    return (
        f"realistic close-up clinical photograph of {readable}, natural skin texture, "
        "authentic ambient lighting, sharp focus, DSLR camera photo, unedited"
    )


@dataclass
class DiffusionSummary:
    """Telemetry describing a Diffusion synthesis run for one class."""

    class_name: str
    model_id: str
    prompt: str
    strength: float
    guidance_scale: float
    num_inference_steps: int
    lora_path: Optional[str]
    device: str

    def to_dict(self) -> dict:
        return {
            "class_name": self.class_name,
            "model_id": self.model_id,
            "prompt": self.prompt,
            "strength": self.strength,
            "guidance_scale": self.guidance_scale,
            "num_inference_steps": self.num_inference_steps,
            "lora_loaded": bool(self.lora_path),
            "device": self.device,
        }


class DiffusionImg2ImgBackend:
    """Generate photorealistic variations from seed images via Stable Diffusion Img2Img."""

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        lora_path: Optional[str] = None,
        lora_scale: float = 0.8,
        strength: float = 0.45,
        guidance_scale: float = 7.0,
        num_inference_steps: int = 25,
        seed: int = 42,
    ):
        ok, reason = is_diffusion_backend_available()
        if not ok:
            raise RuntimeError(reason)

        import torch
        from diffusers import AutoPipelineForImage2Image, DPMSolverMultistepScheduler

        self.torch = torch
        self.model_id = model_id
        self.lora_path = lora_path
        self.lora_scale = lora_scale
        self.strength = max(0.15, min(0.85, float(strength)))
        self.guidance_scale = float(guidance_scale)
        self.num_inference_steps = int(num_inference_steps)
        self.seed = seed
        self.rng = random.Random(seed)

        if torch.cuda.is_available():
            self.device = "cuda"
            dtype = torch.float16
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            self.device = "mps"
            dtype = torch.float16
        else:
            self.device = "cpu"
            dtype = torch.float32

        self.pipe = AutoPipelineForImage2Image.from_pretrained(
            model_id,
            torch_dtype=dtype,
            safety_checker=None,
        )
        # Fast, sharp sampler well-suited to low step counts
        try:
            self.pipe.scheduler = DPMSolverMultistepScheduler.from_config(self.pipe.scheduler.config)
        except Exception:
            pass

        if lora_path:
            if not os.path.exists(lora_path):
                raise FileNotFoundError(f"LoRA weights path not found: {lora_path}")
            try:
                self.pipe.load_lora_weights(lora_path)
            except Exception:
                from peft import PeftModel
                self.pipe.unet = PeftModel.from_pretrained(self.pipe.unet, lora_path)
            self.lora_path = lora_path

        self.pipe = self.pipe.to(self.device)
        if hasattr(self.pipe, "enable_attention_slicing"):
            self.pipe.enable_attention_slicing()

    def generate_from_seeds(
        self,
        class_name: str,
        seed_images: List[Image.Image],
        num_images: int,
        target_size: int = 256,
        prompt: Optional[str] = None,
        negative_prompt: Optional[str] = None,
    ) -> Tuple[List[Image.Image], DiffusionSummary]:
        """Generate ``num_images`` photorealistic variants seeded from real examples."""
        if not seed_images or num_images <= 0:
            raise ValueError("seed_images must be non-empty and num_images > 0")

        resolved_prompt = build_default_prompt(class_name, prompt)
        resolved_neg = (negative_prompt or DEFAULT_NEGATIVE_PROMPT).strip()
        # Stable Diffusion v1.5 native canvas is 512px for crisp anatomical textures
        gen_res = 512 if target_size <= 512 else 768

        outputs: List[Image.Image] = []
        kwargs = {}
        if self.lora_path:
            kwargs["cross_attention_kwargs"] = {"scale": self.lora_scale}

        for idx in range(num_images):
            base = seed_images[idx % len(seed_images)].convert("RGB").resize(
                (gen_res, gen_res), Image.Resampling.BICUBIC
            )
            # Slight per-image strength jitter boosts natural diversity
            jitter_strength = max(
                0.20,
                min(0.80, self.strength + self.rng.uniform(-0.08, 0.08)),
            )
            generator = self.torch.Generator(device=self.device).manual_seed(self.seed + idx)
            result = self.pipe(
                prompt=resolved_prompt,
                negative_prompt=resolved_neg,
                image=base,
                strength=jitter_strength,
                guidance_scale=self.guidance_scale,
                num_inference_steps=self.num_inference_steps,
                generator=generator,
                **kwargs,
            ).images[0]

            if result.size != (target_size, target_size):
                result = result.resize((target_size, target_size), Image.Resampling.BICUBIC)
            outputs.append(result.convert("RGB"))

        summary = DiffusionSummary(
            class_name=class_name,
            model_id=self.model_id,
            prompt=resolved_prompt,
            strength=self.strength,
            guidance_scale=self.guidance_scale,
            num_inference_steps=self.num_inference_steps,
            lora_path=self.lora_path,
            device=self.device,
        )
        return outputs, summary
