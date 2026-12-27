"""Image loading, preprocessing, synthetic sample generation, and quality metrics."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter


def is_power_of_two(n: int) -> bool:
    """Return True if ``n`` is a positive power of two."""
    return n > 0 and (n & (n - 1)) == 0


def load_grayscale_image(source, size: int = 8) -> np.ndarray:
    """Load an image file or path, convert to grayscale, and resize to ``size x size``.

    Parameters
    ----------
    source:
        File path (``str``/``Path``) or file-like object readable by Pillow.
    size:
        Target square image width/height. Must be a power of two.

    Returns
    -------
    np.ndarray
        ``uint8`` array of shape ``(size, size)`` with intensities in ``[0, 255]``.
    """
    if not is_power_of_two(size):
        raise ValueError(f"Image size must be a power of two, got {size}.")

    with Image.open(source) as img:
        gray = img.convert("L")
        if gray.size != (size, size):
            resample = Image.Resampling.BILINEAR if max(gray.size) > size else Image.Resampling.NEAREST
            gray = gray.resize((size, size), resample=resample)
        return np.asarray(gray, dtype=np.uint8)


def resize_grayscale(image: np.ndarray, size: int) -> np.ndarray:
    """Resize a 2D grayscale array to ``(size, size)``."""
    if not is_power_of_two(size):
        raise ValueError(f"Target size must be a power of two, got {size}.")
    if image.ndim != 2:
        raise ValueError(f"Expected a 2D grayscale image, got shape {image.shape}.")
    if image.shape == (size, size):
        return np.clip(image, 0, 255).astype(np.uint8)
    pil_img = Image.fromarray(np.clip(image, 0, 255).astype(np.uint8), mode="L")
    resample = Image.Resampling.NEAREST if max(image.shape) < size else Image.Resampling.BILINEAR
    return np.asarray(pil_img.resize((size, size), resample=resample), dtype=np.uint8)


def quantize_image(image: np.ndarray, bits: int = 8) -> np.ndarray:
    """Quantize an 8-bit grayscale image to ``bits`` intensity bits and rescale to 0..255."""
    if not (1 <= bits <= 8):
        raise ValueError(f"Intensity bit depth must be in [1, 8], got {bits}.")
    levels = (1 << bits) - 1
    q = np.round((image.astype(np.float64) / 255.0) * levels).astype(np.uint8)
    return np.round((q.astype(np.float64) / levels) * 255.0).astype(np.uint8)


def compute_mse(original: np.ndarray, reconstructed: np.ndarray) -> float:
    """Compute Mean Squared Error between two grayscale images."""
    a = original.astype(np.float64)
    b = reconstructed.astype(np.float64)
    return float(np.mean((a - b) ** 2))


def compute_psnr(original: np.ndarray, reconstructed: np.ndarray, max_val: float = 255.0) -> float:
    """Compute Peak Signal-to-Noise Ratio in dB. Returns ``inf`` for exact match."""
    mse = compute_mse(original, reconstructed)
    if mse == 0.0:
        return math.inf
    return float(10.0 * math.log10((max_val ** 2) / mse))


def compute_ssim(original: np.ndarray, reconstructed: np.ndarray, max_val: float = 255.0) -> float:
    """Compute Structural Similarity Index (SSIM) suitable for small and standard images."""
    a = original.astype(np.float64)
    b = reconstructed.astype(np.float64)
    c1 = (0.01 * max_val) ** 2
    c2 = (0.03 * max_val) ** 2

    if min(a.shape) < 7:
        mu_a = float(np.mean(a))
        mu_b = float(np.mean(b))
        var_a = float(np.var(a))
        var_b = float(np.var(b))
        cov_ab = float(np.mean((a - mu_a) * (b - mu_b)))
        num = (2 * mu_a * mu_b + c1) * (2 * cov_ab + c2)
        den = (mu_a ** 2 + mu_b ** 2 + c1) * (var_a + var_b + c2)
        return float(num / den)

    sigma = 1.5
    mu_a = gaussian_filter(a, sigma=sigma)
    mu_b = gaussian_filter(b, sigma=sigma)
    mu_a2 = mu_a ** 2
    mu_b2 = mu_b ** 2
    mu_ab = mu_a * mu_b

    var_a = np.maximum(gaussian_filter(a * a, sigma=sigma) - mu_a2, 0.0)
    var_b = np.maximum(gaussian_filter(b * b, sigma=sigma) - mu_b2, 0.0)
    cov_ab = gaussian_filter(a * b, sigma=sigma) - mu_ab

    num = (2 * mu_ab + c1) * (2 * cov_ab + c2)
    den = (mu_a2 + mu_b2 + c1) * (var_a + var_b + c2)
    return float(np.mean(num / den))


def compute_mae(original: np.ndarray, reconstructed: np.ndarray) -> float:
    """Compute Mean Absolute Error between two grayscale images."""
    return float(np.mean(np.abs(original.astype(np.float64) - reconstructed.astype(np.float64))))


def compute_metrics(original: np.ndarray, reconstructed: np.ndarray) -> Dict[str, float]:
    """Return a dictionary of image reconstruction quality metrics."""
    return {
        "mse": compute_mse(original, reconstructed),
        "mae": compute_mae(original, reconstructed),
        "psnr": compute_psnr(original, reconstructed),
        "ssim": compute_ssim(original, reconstructed),
    }


def make_gradient(size: int = 8) -> np.ndarray:
    """Generate a diagonal grayscale gradient from 0 to 255."""
    y, x = np.indices((size, size))
    grad = (x + y) / max(2 * (size - 1), 1)
    return np.round(grad * 255.0).astype(np.uint8)


def make_checkerboard(size: int = 8) -> np.ndarray:
    """Generate a high-contrast binary checkerboard pattern."""
    y, x = np.indices((size, size))
    return np.where((x + y) % 2 == 0, 235, 25).astype(np.uint8)


def make_cross(size: int = 8) -> np.ndarray:
    """Generate a bright symmetric cross on a dark background."""
    img = np.full((size, size), 20, dtype=np.uint8)
    mid_lo = max(size // 2 - 1, 0)
    mid_hi = min(size // 2 + (1 if size >= 4 else 0), size)
    img[mid_lo:mid_hi, :] = 230
    img[:, mid_lo:mid_hi] = 230
    return img


def make_concentric(size: int = 8) -> np.ndarray:
    """Generate concentric intensity rings centered in the image."""
    y, x = np.indices((size, size))
    c = (size - 1) / 2.0
    dist = np.sqrt((x - c) ** 2 + (y - c) ** 2)
    max_d = max(np.max(dist), 1.0)
    ring = 0.5 * (1.0 + np.cos(2.5 * math.pi * dist / max_d))
    return np.round(ring * 255.0).astype(np.uint8)


def make_asymmetric_l(size: int = 8) -> np.ndarray:
    """Generate an asymmetric L-shape ideal for visualizing flips and transposes."""
    img = np.full((size, size), 15, dtype=np.uint8)
    t = max(1, size // 4)
    img[1 : size - 1, 1 : 1 + t] = 240
    img[size - 1 - t : size - 1, 1 : size - 1] = 165
    img[1 : 1 + t, size - 1 - t : size - 1] = 95
    return img


SAMPLE_GENERATORS = {
    "Cross": make_cross,
    "Diagonal gradient": make_gradient,
    "Checkerboard": make_checkerboard,
    "Concentric rings": make_concentric,
    "Asymmetric L": make_asymmetric_l,
}


def generate_sample_image(name: str, size: int = 8) -> np.ndarray:
    """Return a built-in license-free synthetic grayscale image."""
    if name not in SAMPLE_GENERATORS:
        raise ValueError(f"Unknown sample '{name}'. Choose from {list(SAMPLE_GENERATORS)}.")
    return SAMPLE_GENERATORS[name](size)


def save_sample_images(output_dir: str | Path) -> Dict[str, Path]:
    """Save default synthetic sample images to disk as PNG files."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    specs = [
        ("gradient_2x2.png", make_gradient(2)),
        ("gradient_4x4.png", make_gradient(4)),
        ("checkerboard_4x4.png", make_checkerboard(4)),
        ("cross_8x8.png", make_cross(8)),
        ("concentric_8x8.png", make_concentric(8)),
        ("asymmetric_l_8x8.png", make_asymmetric_l(8)),
        ("concentric_16x16.png", make_concentric(16)),
    ]
    saved: Dict[str, Path] = {}
    for filename, arr in specs:
        path = out / filename
        Image.fromarray(arr, mode="L").save(path)
        saved[filename] = path
    return saved
