"""Modular Synthetic Image Data Generator package.

Extends the Semi-Supervised GAN repository with a reusable pipeline for
expanding small image datasets (e.g., 20-200 seed images) into larger,
quality-filtered, deduplicated datasets using domain-aware augmentation,
DiffAugment DCGAN training, or hybrid synthesis.
"""

from .config import GeneratorConfig
from .pipeline import DataGeneratorPipeline

__all__ = ["GeneratorConfig", "DataGeneratorPipeline"]
