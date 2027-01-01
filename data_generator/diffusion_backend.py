"""Photorealistic Pretrained Diffusion + LoRA / DreamBooth + LoRA Backend.

Uses lazy imports for PyTorch and Hugging Face Diffusers so the rest of the
Synthetic Image Data Generator runs cleanly on CPU-only environments without
heavy GPU libraries installed.

Supports TWO synthesis modes:
- ``txt2img`` (True novel generation from pure noise using a DreamBooth + LoRA
  adapter — produces brand-new subjects/lesions instead of modified copies.)
- ``img2img`` (Controlled variation seeded from clean real images with denoise
  ``strength=0.35-0.65``.)
- ``auto`` (Uses ``txt2img`` when a LoRA adapter is loaded, else ``img2img``.)

Also auto-reads ``lora_metadata.json`` (written by scripts/train_dreambooth_lora.py)
so the exact base model ID, DreamBooth rare token, and trained prompt apply
automatically without manual re-typing.
"""

from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
from PIL import Image


DEFAULT_MODEL_ID = "runwayml/stable-diffusion-v1-5"
DEFAULT_NEGATIVE_PROMPT = (
    "black border, black triangle, white border, upside down, collage, split screen, "
    "cartoon, illustration, painting, 3d render, cgi, blurry, out of focus, "
    "low quality, watermark, text, logo, oversaturated, deformed, extra limbs"
)
VALID_DIFFUSION_MODES = ("auto", "txt2img", "img2img")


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
    return True, "Diffusion + LoRA / DreamBooth backend ready."


def load_lora_metadata(lora_path: Optional[str]) -> Optional[Dict]:
    """Read lora_metadata.json from a LoRA directory if present."""
    if not lora_path:
        return None
    meta_file = os.path.join(lora_path, "lora_metadata.json") if os.path.isdir(lora_path) else None
    if meta_file and os.path.isfile(meta_file):
        with open(meta_file, encoding="utf-8") as f:
            return json.load(f)
    return None


def resolve_diffusion_mode(requested_mode: str, lora_path: Optional[str]) -> str:
    """Resolve 'auto' to 'txt2img' when a LoRA adapter is supplied, else 'img2img'."""
    mode = (requested_mode or "auto").strip().lower()
    if mode not in VALID_DIFFUSION_MODES:
        raise ValueError(f"diffusion_mode must be one of {VALID_DIFFUSION_MODES}, got '{mode}'")
    if mode == "auto":
        return "txt2img" if lora_path else "img2img"
    return mode


def build_default_prompt(
    class_name: str,
    custom_prompt: Optional[str] = None,
    lora_meta: Optional[Dict] = None,
) -> str:
    """Construct a photorealistic domain prompt (auto-using DreamBooth token when available)."""
    readable = class_name.replace("_", " ").strip()
    if custom_prompt and custom_prompt.strip():
        token = (lora_meta or {}).get("instance_token", "")
        return (
            custom_prompt.strip()
            .replace("{class}", readable)
            .replace("{token}", token)
            .strip()
        )
    if lora_meta and lora_meta.get("instance_prompt"):
        return str(lora_meta["instance_prompt"]).strip()
    return (
        f"realistic close-up clinical photograph of {readable}, natural skin texture, "
        "authentic ambient lighting, sharp focus, DSLR camera photo, upright orientation, unedited"
    )


@dataclass
class DiffusionSummary:
    """Telemetry describing a Diffusion synthesis run for one class."""

    class_name: str
    diffusion_mode: str
    model_id: str
    prompt: str
    strength: Optional[float]
    guidance_scale: float
    num_inference_steps: int
    lora_path: Optional[str]
    trainer: Optional[str]
    device: str

    def to_dict(self) -> dict:
        return {
            "class_name": self.class_name,
            "diffusion_mode": self.diffusion_mode,
            "model_id": self.model_id,
            "prompt": self.prompt,
            "strength": self.strength,
            "guidance_scale": self.guidance_scale,
            "num_inference_steps": self.num_inference_steps,
            "lora_loaded": bool(self.lora_path),
            "trainer": self.trainer,
            "device": self.device,
        }


class DiffusionImg2ImgBackend:
    """Generate photorealistic images via Diffusion + LoRA / DreamBooth + LoRA.

    Supports both true novel ``txt2img`` synthesis and seed-guided ``img2img``.
    """

    def __init__(
        self,
        model_id: Optional[str] = None,
        lora_path: Optional[str] = None,
        lora_scale: float = 0.85,
        strength: float = 0.45,
        guidance_scale: float = 7.0,
        num_inference_steps: int = 28,
        seed: int = 42,
    ):
        ok, reason = is_diffusion_backend_available()
        if not ok:
            raise RuntimeError(reason)

        import torch
        from diffusers import (
            AutoPipelineForImage2Image,
            AutoPipelineForText2Image,
            DPMSolverMultistepScheduler,
        )

        self.torch = torch
        self.AutoPipelineForImage2Image = AutoPipelineForImage2Image
        self.AutoPipelineForText2Image = AutoPipelineForText2Image
        self.DPMSolverMultistepScheduler = DPMSolverMultistepScheduler

        self.lora_meta = load_lora_metadata(lora_path)
        self.model_id = (
            model_id
            or (self.lora_meta or {}).get("model_id")
            or DEFAULT_MODEL_ID
        )
        self.lora_path = lora_path
        self.lora_scale = float(lora_scale)
        self.strength = max(0.15, min(0.85, float(strength)))
        self.guidance_scale = float(guidance_scale)
        self.num_inference_steps = int(num_inference_steps)
        self.seed = seed
        self.rng = random.Random(seed)

        if torch.cuda.is_available():
            self.device = "cuda"
            self.dtype = torch.float16
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            self.device = "mps"
            self.dtype = torch.float16
        else:
            self.device = "cpu"
            self.dtype = torch.float32

        self._txt2img_pipe = None
        self._img2img_pipe = None

    def _attach_lora(self, pipe):
        if not self.lora_path:
            return pipe
        if not os.path.exists(self.lora_path):
            raise FileNotFoundError(f"LoRA weights path not found: {self.lora_path}")

        loaded = False
        # 1. Preferred: standard Diffusers pytorch_lora_weights.safetensors
        try:
            pipe.load_lora_weights(self.lora_path)
            loaded = True
        except Exception:
            loaded = False

        # 2. Fallback: PEFT adapter directories written by train_dreambooth_lora.py
        if not loaded:
            from peft import PeftModel
            unet_dir = os.path.join(self.lora_path, "unet_peft")
            if os.path.isdir(unet_dir):
                pipe.unet = PeftModel.from_pretrained(pipe.unet, unet_dir)
                loaded = True
            elif os.path.isdir(self.lora_path):
                pipe.unet = PeftModel.from_pretrained(pipe.unet, self.lora_path)
                loaded = True
            te_dir = os.path.join(self.lora_path, "text_encoder_peft")
            if os.path.isdir(te_dir) and hasattr(pipe, "text_encoder"):
                pipe.text_encoder = PeftModel.from_pretrained(pipe.text_encoder, te_dir)

        if not loaded:
            raise RuntimeError(f"Could not load LoRA weights from {self.lora_path}")
        return pipe

    def _get_pipe(self, kind: str):
        if kind == "txt2img" and self._txt2img_pipe is not None:
            return self._txt2img_pipe
        if kind == "img2img" and self._img2img_pipe is not None:
            return self._img2img_pipe

        factory = self.AutoPipelineForText2Image if kind == "txt2img" else self.AutoPipelineForImage2Image
        pipe = factory.from_pretrained(self.model_id, torch_dtype=self.dtype, safety_checker=None)
        try:
            pipe.scheduler = self.DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
        except Exception:
            pass
        pipe = self._attach_lora(pipe)
        pipe = pipe.to(self.device)
        if hasattr(pipe, "enable_attention_slicing"):
            pipe.enable_attention_slicing()

        if kind == "txt2img":
            self._txt2img_pipe = pipe
        else:
            self._img2img_pipe = pipe
        return pipe

    def generate_txt2img(
        self,
        class_name: str,
        num_images: int,
        target_size: int = 512,
        prompt: Optional[str] = None,
        negative_prompt: Optional[str] = None,
    ) -> Tuple[List[Image.Image], DiffusionSummary]:
        """Generate brand-new novel images from pure noise (DreamBooth/LoRA txt2img)."""
        if num_images <= 0:
            raise ValueError("num_images must be > 0")

        pipe = self._get_pipe("txt2img")
        resolved_prompt = build_default_prompt(class_name, prompt, self.lora_meta)
        resolved_neg = (negative_prompt or DEFAULT_NEGATIVE_PROMPT).strip()
        is_xl = "xl" in self.model_id.lower()
        gen_res = 1024 if is_xl else (512 if target_size <= 512 else 768)

        kwargs = {"cross_attention_kwargs": {"scale": self.lora_scale}} if self.lora_path else {}
        outputs: List[Image.Image] = []
        for idx in range(num_images):
            g = self.torch.Generator(device=self.device).manual_seed(self.seed + idx)
            # Small guidance jitter improves batch diversity naturally
            cfg_jitter = max(4.5, min(10.0, self.guidance_scale + self.rng.uniform(-0.7, 0.7)))
            try:
                res = pipe(
                    prompt=resolved_prompt,
                    negative_prompt=resolved_neg,
                    height=gen_res,
                    width=gen_res,
                    guidance_scale=cfg_jitter,
                    num_inference_steps=self.num_inference_steps,
                    generator=g,
                    **kwargs,
                ).images[0]
            except TypeError:
                # Some PEFT-wrapped pipelines ignore cross_attention_kwargs
                res = pipe(
                    prompt=resolved_prompt,
                    negative_prompt=resolved_neg,
                    height=gen_res,
                    width=gen_res,
                    guidance_scale=cfg_jitter,
                    num_inference_steps=self.num_inference_steps,
                    generator=g,
                ).images[0]

            if res.size != (target_size, target_size):
                res = res.resize((target_size, target_size), Image.Resampling.BICUBIC)
            outputs.append(res.convert("RGB"))

        summary = DiffusionSummary(
            class_name=class_name,
            diffusion_mode="txt2img",
            model_id=self.model_id,
            prompt=resolved_prompt,
            strength=None,
            guidance_scale=self.guidance_scale,
            num_inference_steps=self.num_inference_steps,
            lora_path=self.lora_path,
            trainer=(self.lora_meta or {}).get("trainer"),
            device=self.device,
        )
        return outputs, summary

    def generate_from_seeds(
        self,
        class_name: str,
        seed_images: List[Image.Image],
        num_images: int,
        target_size: int = 256,
        prompt: Optional[str] = None,
        negative_prompt: Optional[str] = None,
    ) -> Tuple[List[Image.Image], DiffusionSummary]:
        """Generate photorealistic variants seeded from clean real examples (img2img)."""
        if not seed_images or num_images <= 0:
            raise ValueError("seed_images must be non-empty and num_images > 0")

        pipe = self._get_pipe("img2img")
        resolved_prompt = build_default_prompt(class_name, prompt, self.lora_meta)
        resolved_neg = (negative_prompt or DEFAULT_NEGATIVE_PROMPT).strip()
        is_xl = "xl" in self.model_id.lower()
        gen_res = 1024 if is_xl else (512 if target_size <= 512 else 768)

        kwargs = {"cross_attention_kwargs": {"scale": self.lora_scale}} if self.lora_path else {}
        outputs: List[Image.Image] = []
        for idx in range(num_images):
            base = seed_images[idx % len(seed_images)].convert("RGB").resize(
                (gen_res, gen_res), Image.Resampling.BICUBIC
            )
            jitter_strength = max(0.20, min(0.80, self.strength + self.rng.uniform(-0.08, 0.08)))
            g = self.torch.Generator(device=self.device).manual_seed(self.seed + idx)
            try:
                result = pipe(
                    prompt=resolved_prompt,
                    negative_prompt=resolved_neg,
                    image=base,
                    strength=jitter_strength,
                    guidance_scale=self.guidance_scale,
                    num_inference_steps=self.num_inference_steps,
                    generator=g,
                    **kwargs,
                ).images[0]
            except TypeError:
                result = pipe(
                    prompt=resolved_prompt,
                    negative_prompt=resolved_neg,
                    image=base,
                    strength=jitter_strength,
                    guidance_scale=self.guidance_scale,
                    num_inference_steps=self.num_inference_steps,
                    generator=g,
                ).images[0]

            if result.size != (target_size, target_size):
                result = result.resize((target_size, target_size), Image.Resampling.BICUBIC)
            outputs.append(result.convert("RGB"))

        summary = DiffusionSummary(
            class_name=class_name,
            diffusion_mode="img2img",
            model_id=self.model_id,
            prompt=resolved_prompt,
            strength=self.strength,
            guidance_scale=self.guidance_scale,
            num_inference_steps=self.num_inference_steps,
            lora_path=self.lora_path,
            trainer=(self.lora_meta or {}).get("trainer"),
            device=self.device,
        )
        return outputs, summary
