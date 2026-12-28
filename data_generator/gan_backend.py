"""Upgraded Few-Shot GAN Backend (DiffAugment DCGAN + EMA + SLERP).

Uses lazy imports for TensorFlow and NumPy so the rest of the data generator
pipeline (audit, augmentation, quality filtering, export) works cleanly even
in CPU-only environments where TensorFlow is not installed.

Key upgrades over the repository's original 56x56 SGAN models:
1. Configurable power-of-two resolution: 64x64, 128x128, or 256x256.
2. Differentiable Augmentation (DiffAugment: color, translation, cutout)
   applied symmetrically to both real and generated batches inside GradientTape
   so the discriminator cannot memorize small (e.g., 200-image) datasets.
3. One-sided label smoothing (0.9 for real) + logits BCE loss for stability.
4. Exponential Moving Average (EMA) generator weights for cleaner synthesis.
5. Spherical Linear Interpolation (SLERP) latent sampling for smooth variety.
"""

from __future__ import annotations

import os
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from PIL import Image


def is_gan_backend_available() -> Tuple[bool, str]:
    """Return whether TensorFlow and NumPy are installed for GAN training."""
    missing = []
    for mod in ("numpy", "tensorflow"):
        try:
            __import__(mod)
        except ImportError:
            missing.append(mod)
    if missing:
        return False, f"Missing optional GAN dependencies: {', '.join(missing)}. Install via pip install -r requirements.txt"
    return True, "TensorFlow GAN backend ready."


@dataclass
class GANTrainSummary:
    """Training telemetry returned after fitting a per-class DiffAugment GAN."""

    class_name: str
    epochs_run: int
    training_images: int
    image_size: int
    diffaugment_enabled: bool
    d_losses: List[float] = field(default_factory=list)
    g_losses: List[float] = field(default_factory=list)
    saved_weights_path: Optional[str] = None

    def to_dict(self) -> Dict:
        return {
            "class_name": self.class_name,
            "epochs_run": self.epochs_run,
            "training_images": self.training_images,
            "image_size": self.image_size,
            "diffaugment_enabled": self.diffaugment_enabled,
            "final_d_loss": round(self.d_losses[-1], 4) if self.d_losses else None,
            "final_g_loss": round(self.g_losses[-1], 4) if self.g_losses else None,
        }


def _require_tf():
    available, reason = is_gan_backend_available()
    if not available:
        raise RuntimeError(reason)
    import numpy as np
    import tensorflow as tf
    return np, tf


def _diff_brightness(x, tf):
    batch = tf.shape(x)[0]
    delta = tf.random.uniform([batch, 1, 1, 1], minval=-0.25, maxval=0.25, dtype=x.dtype)
    return x + delta


def _diff_saturation(x, tf):
    batch = tf.shape(x)[0]
    mean = tf.reduce_mean(x, axis=3, keepdims=True)
    factor = tf.random.uniform([batch, 1, 1, 1], minval=0.5, maxval=1.5, dtype=x.dtype)
    return (x - mean) * factor + mean


def _diff_contrast(x, tf):
    batch = tf.shape(x)[0]
    mean = tf.reduce_mean(x, axis=[1, 2, 3], keepdims=True)
    factor = tf.random.uniform([batch, 1, 1, 1], minval=0.5, maxval=1.5, dtype=x.dtype)
    return (x - mean) * factor + mean


def _diff_translation(x, tf, ratio: float = 0.125):
    shape = tf.shape(x)
    batch, height, width = shape[0], shape[1], shape[2]
    shift_x = tf.cast(tf.cast(height, tf.float32) * ratio + 0.5, tf.int32)
    shift_y = tf.cast(tf.cast(width, tf.float32) * ratio + 0.5, tf.int32)

    tx = tf.random.uniform([batch, 1], minval=-shift_x, maxval=shift_x + 1, dtype=tf.int32)
    ty = tf.random.uniform([batch, 1], minval=-shift_y, maxval=shift_y + 1, dtype=tf.int32)

    grid_batch, grid_x, grid_y = tf.meshgrid(
        tf.range(batch, dtype=tf.int32),
        tf.range(height, dtype=tf.int32),
        tf.range(width, dtype=tf.int32),
        indexing="ij",
    )
    shifted_x = grid_x + tf.expand_dims(tx, axis=2) + 1
    shifted_y = grid_y + tf.expand_dims(ty, axis=2) + 1
    shifted_x = tf.clip_by_value(shifted_x, 0, height + 1)
    shifted_y = tf.clip_by_value(shifted_y, 0, width + 1)

    padded = tf.pad(x, [[0, 0], [1, 1], [1, 1], [0, 0]])
    indices = tf.stack([grid_batch, shifted_x, shifted_y], axis=-1)
    return tf.gather_nd(padded, indices)


def _diff_cutout(x, tf, ratio: float = 0.35):
    shape = tf.shape(x)
    batch, height, width = shape[0], shape[1], shape[2]
    cut_h = tf.maximum(1, tf.cast(tf.cast(height, tf.float32) * ratio + 0.5, tf.int32))
    cut_w = tf.maximum(1, tf.cast(tf.cast(width, tf.float32) * ratio + 0.5, tf.int32))

    off_x = tf.random.uniform([batch, 1, 1], minval=0, maxval=height + (1 - cut_h % 2), dtype=tf.int32)
    off_y = tf.random.uniform([batch, 1, 1], minval=0, maxval=width + (1 - cut_w % 2), dtype=tf.int32)

    grid_x = tf.reshape(tf.range(height, dtype=tf.int32), [1, height, 1])
    grid_y = tf.reshape(tf.range(width, dtype=tf.int32), [1, 1, width])

    in_x = tf.logical_and(grid_x >= off_x - cut_h // 2, grid_x < off_x + (cut_h - cut_h // 2))
    in_y = tf.logical_and(grid_y >= off_y - cut_w // 2, grid_y < off_y + (cut_w - cut_w // 2))
    mask = 1.0 - tf.cast(tf.logical_and(in_x, in_y), x.dtype)
    return x * tf.expand_dims(mask, axis=-1)


def apply_diffaugment(x, policy: str = "color,translation,cutout"):
    """Apply Differentiable Augmentation pipeline symmetrically to real/fake batches."""
    _, tf = _require_tf()
    out = x
    for step in (p.strip().lower() for p in policy.split(",") if p.strip()):
        if step == "color":
            out = _diff_brightness(out, tf)
            out = _diff_saturation(out, tf)
            out = _diff_contrast(out, tf)
        elif step == "translation":
            out = _diff_translation(out, tf)
        elif step == "cutout":
            out = _diff_cutout(out, tf)
    return out


def build_generator(latent_dim: int = 128, image_size: int = 128):
    """Build progressive DCGAN generator supporting 64, 128, or 256px RGB output."""
    if image_size not in (64, 128, 256):
        raise ValueError(f"Unsupported image_size={image_size}. Use 64, 128, or 256.")
    _, tf = _require_tf()
    layers = tf.keras.layers

    # Number of 2x upsampling stages from 4x4 spatial base
    stages = int(math.log2(image_size)) - 2
    init_filters = min(512, 64 * (2 ** (stages - 1)))

    model = tf.keras.Sequential(name=f"generator_{image_size}")
    model.add(layers.Input(shape=(latent_dim,)))
    model.add(layers.Dense(4 * 4 * init_filters, use_bias=False))
    model.add(layers.BatchNormalization())
    model.add(layers.LeakyReLU(0.2))
    model.add(layers.Reshape((4, 4, init_filters)))

    filters = init_filters
    for _ in range(stages - 1):
        filters = max(32, filters // 2)
        model.add(layers.Conv2DTranspose(filters, (4, 4), strides=(2, 2), padding="same", use_bias=False))
        model.add(layers.BatchNormalization())
        model.add(layers.LeakyReLU(0.2))

    # Final upsampling directly to target resolution with RGB tanh output [-1, 1]
    model.add(layers.Conv2DTranspose(3, (4, 4), strides=(2, 2), padding="same", use_bias=True, activation="tanh"))
    return model


def build_discriminator(image_size: int = 128):
    """Build strided DCGAN discriminator outputting raw logits (no sigmoid)."""
    if image_size not in (64, 128, 256):
        raise ValueError(f"Unsupported image_size={image_size}. Use 64, 128, or 256.")
    _, tf = _require_tf()
    layers = tf.keras.layers

    stages = int(math.log2(image_size)) - 2
    model = tf.keras.Sequential(name=f"discriminator_{image_size}")
    model.add(layers.Input(shape=(image_size, image_size, 3)))

    filters = 64
    for i in range(stages):
        model.add(layers.Conv2D(filters, (4, 4), strides=(2, 2), padding="same", use_bias=(i == 0)))
        if i > 0:
            model.add(layers.LayerNormalization())
        model.add(layers.LeakyReLU(0.2))
        model.add(layers.Dropout(0.3))
        filters = min(512, filters * 2)

    model.add(layers.Flatten())
    model.add(layers.Dense(1))  # Raw logit for BCE(from_logits=True)
    return model


def slerp(val: float, low, high):
    """Spherical linear interpolation between two latent vectors."""
    np, _ = _require_tf()
    low_norm = low / (np.linalg.norm(low) + 1e-8)
    high_norm = high / (np.linalg.norm(high) + 1e-8)
    dot = float(np.clip(np.dot(low_norm, high_norm), -1.0, 1.0))
    omega = math.acos(dot)
    sin_omega = math.sin(omega)
    if abs(sin_omega) < 1e-6:
        return (1.0 - val) * low + val * high
    return (math.sin((1.0 - val) * omega) / sin_omega) * low + (math.sin(val * omega) / sin_omega) * high


class DiffAugmentGANBackend:
    """Per-class DiffAugment DCGAN trainer and synthetic image sampler."""

    def __init__(
        self,
        image_size: int = 128,
        latent_dim: int = 128,
        learning_rate: float = 2e-4,
        ema_decay: float = 0.995,
        use_diffaugment: bool = True,
        diffaugment_policy: str = "color,translation,cutout",
        seed: int = 42,
    ):
        self.np, self.tf = _require_tf()
        self.image_size = image_size
        self.latent_dim = latent_dim
        self.learning_rate = learning_rate
        self.ema_decay = ema_decay
        self.use_diffaugment = use_diffaugment
        self.diffaugment_policy = diffaugment_policy
        self.seed = seed

        self.tf.random.set_seed(seed)
        self.rng = self.np.random.default_rng(seed)

        self.generator = build_generator(latent_dim, image_size)
        self.ema_generator = build_generator(latent_dim, image_size)
        self.ema_generator.set_weights(self.generator.get_weights())
        self.discriminator = build_discriminator(image_size)

        self.g_opt = self.tf.keras.optimizers.Adam(learning_rate, beta_1=0.5, beta_2=0.999)
        self.d_opt = self.tf.keras.optimizers.Adam(learning_rate, beta_1=0.5, beta_2=0.999)
        self.bce = self.tf.keras.losses.BinaryCrossentropy(from_logits=True)

    def _update_ema(self):
        decay = self.ema_decay
        new_weights = [
            decay * ew + (1.0 - decay) * gw
            for ew, gw in zip(self.ema_generator.get_weights(), self.generator.get_weights())
        ]
        self.ema_generator.set_weights(new_weights)

    def _images_to_array(self, images: List[Image.Image]):
        np = self.np
        arr = np.stack([
            np.asarray(img.convert("RGB").resize((self.image_size, self.image_size), Image.Resampling.BICUBIC), dtype=np.float32)
            for img in images
        ], axis=0)
        # Scale [0, 255] -> [-1, 1]
        return (arr - 127.5) / 127.5

    def fit(
        self,
        class_name: str,
        images: List[Image.Image],
        epochs: int = 150,
        batch_size: int = 16,
        save_dir: Optional[str] = None,
    ) -> GANTrainSummary:
        """Train generator and discriminator on one class image pool."""
        tf = self.tf
        data = self._images_to_array(images)
        eff_batch = min(batch_size, len(data))
        dataset = (
            tf.data.Dataset.from_tensor_slices(data)
            .shuffle(buffer_size=len(data), seed=self.seed)
            .batch(eff_batch, drop_remainder=(len(data) > eff_batch))
            .prefetch(tf.data.AUTOTUNE)
        )

        @tf.function
        def train_step(real_batch):
            cur_bs = tf.shape(real_batch)[0]
            noise = tf.random.normal([cur_bs, self.latent_dim])

            # 1. Discriminator update (one-sided label smoothing on real targets)
            with tf.GradientTape() as d_tape:
                fake_batch = self.generator(noise, training=True)
                real_in = apply_diffaugment(real_batch, self.diffaugment_policy) if self.use_diffaugment else real_batch
                fake_in = apply_diffaugment(fake_batch, self.diffaugment_policy) if self.use_diffaugment else fake_batch

                real_logits = self.discriminator(real_in, training=True)
                fake_logits = self.discriminator(fake_in, training=True)
                d_real = self.bce(tf.ones_like(real_logits) * 0.9, real_logits)
                d_fake = self.bce(tf.zeros_like(fake_logits), fake_logits)
                d_loss = d_real + d_fake

            d_grads = d_tape.gradient(d_loss, self.discriminator.trainable_variables)
            self.d_opt.apply_gradients(zip(d_grads, self.discriminator.trainable_variables))

            # 2. Generator update
            noise_g = tf.random.normal([cur_bs, self.latent_dim])
            with tf.GradientTape() as g_tape:
                gen_imgs = self.generator(noise_g, training=True)
                gen_in = apply_diffaugment(gen_imgs, self.diffaugment_policy) if self.use_diffaugment else gen_imgs
                gen_logits = self.discriminator(gen_in, training=False)
                g_loss = self.bce(tf.ones_like(gen_logits), gen_logits)

            g_grads = g_tape.gradient(g_loss, self.generator.trainable_variables)
            self.g_opt.apply_gradients(zip(g_grads, self.generator.trainable_variables))
            return d_loss, g_loss

        summary = GANTrainSummary(
            class_name=class_name,
            epochs_run=epochs,
            training_images=len(data),
            image_size=self.image_size,
            diffaugment_enabled=self.use_diffaugment,
        )

        for epoch in range(epochs):
            d_epoch, g_epoch = [], []
            for batch in dataset:
                d_loss, g_loss = train_step(batch)
                d_epoch.append(float(d_loss))
                g_epoch.append(float(g_loss))
                self._update_ema()

            if d_epoch:
                summary.d_losses.append(sum(d_epoch) / len(d_epoch))
                summary.g_losses.append(sum(g_epoch) / len(g_epoch))

            if (epoch + 1) % max(1, epochs // 10) == 0 or epoch == 0:
                print(
                    f"  [GAN:{class_name}] Epoch {epoch + 1:>4}/{epochs} | "
                    f"D={summary.d_losses[-1]:.4f} | G={summary.g_losses[-1]:.4f}"
                )

        if save_dir:
            class_ckpt_dir = os.path.join(save_dir, class_name)
            os.makedirs(class_ckpt_dir, exist_ok=True)
            ema_path = os.path.join(class_ckpt_dir, "ema_generator.weights.h5")
            disc_path = os.path.join(class_ckpt_dir, "discriminator.weights.h5")
            self.ema_generator.save_weights(ema_path)
            self.discriminator.save_weights(disc_path)
            summary.saved_weights_path = ema_path

        return summary

    def generate(self, num_images: int, slerp_fraction: float = 0.35) -> List[Image.Image]:
        """Generate PIL RGB images using EMA weights and optional SLERP sampling."""
        if num_images <= 0:
            return []
        np = self.np
        n_slerp = int(round(num_images * max(0.0, min(1.0, slerp_fraction))))
        n_rand = num_images - n_slerp

        vectors = []
        if n_rand > 0:
            vectors.append(self.rng.standard_normal((n_rand, self.latent_dim)).astype(np.float32))
        if n_slerp > 0:
            z1 = self.rng.standard_normal((n_slerp, self.latent_dim)).astype(np.float32)
            z2 = self.rng.standard_normal((n_slerp, self.latent_dim)).astype(np.float32)
            interp = np.stack([
                slerp(float(self.rng.uniform(0.15, 0.85)), z1[i], z2[i])
                for i in range(n_slerp)
            ], axis=0).astype(np.float32)
            vectors.append(interp)

        z = np.concatenate(vectors, axis=0)
        batch_size = 32
        outputs: List[Image.Image] = []
        for start in range(0, len(z), batch_size):
            chunk = z[start:start + batch_size]
            preds = self.ema_generator(chunk, training=False).numpy()
            preds = np.clip((preds + 1.0) * 127.5, 0, 255).astype(np.uint8)
            for arr in preds:
                outputs.append(Image.fromarray(arr, mode="RGB"))
        return outputs
