"""Noise generators, so the noise-removal option can be tested on the page."""

import numpy as np

from .utils import clip_uint8, to_rgb


def add_salt_pepper_noise(img, amount=0.05, rng=None):
    """Randomly set `amount` of the pixels to 0 (pepper) or 255 (salt)."""
    rng = rng or np.random.default_rng()
    out = img.copy()
    h, w = out.shape[:2]
    count = int(amount * h * w)
    if count <= 0:
        return out
    rows = rng.integers(0, h, count)
    cols = rng.integers(0, w, count)
    salt = rng.random(count) < 0.5
    values = np.where(salt, 255, 0).astype(np.uint8)
    if out.ndim == 3:
        out[rows, cols, :] = values[:, None]
    else:
        out[rows, cols] = values
    return out


def add_gaussian_noise(img, sigma=20.0, rng=None):
    """Add zero-mean Gaussian noise with standard deviation `sigma`."""
    rng = rng or np.random.default_rng()
    noise = rng.normal(0.0, float(sigma), img.shape)
    return clip_uint8(img.astype(np.float64) + noise)


def add_noise(img, kind="salt_pepper", amount=0.05, sigma=20.0):
    """Single entry point used by the web app."""
    if kind == "gaussian":
        return add_gaussian_noise(img, sigma)
    return add_salt_pepper_noise(to_rgb(img) if img.ndim == 3 else img, amount)
