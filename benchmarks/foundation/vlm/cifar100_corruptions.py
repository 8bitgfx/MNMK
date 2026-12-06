"""Deterministic pixel-level CIFAR-100-C style corruptions and localized taxonomy shift.

Applies real PIL/numpy image corruptions BEFORE CLIP preprocessing (224x224 bicubic + CLIP norm),
so visual encoders genuinely experience pixel-level domain shift.
"""

from __future__ import annotations

import io
from typing import Callable

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter


def corrupt_gaussian_noise(img: Image.Image, rng: np.random.Generator, severity: float = 0.18) -> Image.Image:
    arr = np.asarray(img, dtype=np.float32) / 255.0
    noise = rng.normal(0.0, severity, size=arr.shape).astype(np.float32)
    arr = np.clip(arr + noise, 0.0, 1.0)
    return Image.fromarray((arr * 255.0).astype(np.uint8))


def corrupt_defocus_blur(img: Image.Image, rng: np.random.Generator, radius: float = 2.0) -> Image.Image:
    # Upsample slightly then blur & return so blur is strong on 32x32 CIFAR images
    big = img.resize((64, 64), Image.BICUBIC)
    blurred = big.filter(ImageFilter.GaussianBlur(radius=radius))
    return blurred.resize((32, 32), Image.BILINEAR)


def corrupt_low_contrast(img: Image.Image, rng: np.random.Generator, factor: float = 0.25) -> Image.Image:
    out = ImageEnhance.Contrast(img).enhance(factor)
    out = ImageEnhance.Brightness(out).enhance(1.15)
    return out


def corrupt_pixelate_jpeg(img: Image.Image, rng: np.random.Generator, down: int = 12, quality: int = 15) -> Image.Image:
    small = img.resize((down, down), Image.BOX).resize((32, 32), Image.NEAREST)
    buf = io.BytesIO()
    small.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def corrupt_color_invert_tint(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    """Severe sensor white-balance / night-vision channel shift."""
    arr = np.asarray(img, dtype=np.float32) / 255.0
    # Swap R/B and attenuate green + add slight noise
    shifted = np.stack([arr[..., 2] * 0.85, arr[..., 1] * 0.45, arr[..., 0] * 1.15], axis=-1)
    shifted = np.clip(shifted + 0.05, 0.0, 1.0)
    return Image.fromarray((shifted * 255.0).astype(np.uint8))


CORRUPTIONS: dict[str, Callable[[Image.Image, np.random.Generator], Image.Image]] = {
    "gaussian_noise": corrupt_gaussian_noise,
    "defocus_blur": corrupt_defocus_blur,
    "low_contrast": corrupt_low_contrast,
    "pixelate_jpeg": corrupt_pixelate_jpeg,
    "sensor_tint": corrupt_color_invert_tint,
}


# 10 fine-grained sibling pairs within CIFAR-100 superclasses (20 shifted classes, 80 intact classes)
LOCALIZED_SWAP_PAIRS: list[tuple[str, str]] = [
    ("leopard", "tiger"),
    ("oak_tree", "maple_tree"),
    ("pickup_truck", "bus"),
    ("apple", "orange"),
    ("shark", "whale"),
    ("chair", "couch"),
    ("bee", "beetle"),
    ("rose", "tulip"),
    ("wolf", "fox"),
    ("bridge", "skyscraper"),
]


def build_localized_remap(class_names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Return (remap_array of length C, shifted_class_mask of length C)."""
    name_to_idx = {n: i for i, n in enumerate(class_names)}
    remap = np.arange(len(class_names), dtype=np.int64)
    shifted = np.zeros(len(class_names), dtype=bool)
    for a, b in LOCALIZED_SWAP_PAIRS:
        ia, ib = name_to_idx[a], name_to_idx[b]
        remap[ia] = ib
        remap[ib] = ia
        shifted[ia] = True
        shifted[ib] = True
    return remap, shifted
