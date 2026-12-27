"""Small helpers shared by every algorithm module.

An image is a NumPy array:
    - grey  -> shape (H, W),   dtype uint8
    - RGB   -> shape (H, W, 3), dtype uint8
"""

import numpy as np
from PIL import Image

# Uploads bigger than this (longest side) are scaled down before processing,
# so the page stays fast. The UI tells the user when that happened.
MAX_SIZE = 800


def to_gray(img):
    """RGB -> grey with the luminance weights from the slides (0.299, 0.587, 0.114).

    A grey image is returned unchanged, so every function can accept both.
    """
    if img.ndim == 2:
        return img.copy()
    r = img[:, :, 0].astype(np.float64)
    g = img[:, :, 1].astype(np.float64)
    b = img[:, :, 2].astype(np.float64)
    return np.clip(np.round(0.299 * r + 0.587 * g + 0.114 * b), 0, 255).astype(np.uint8)


def to_rgb(img):
    """Grey -> 3-channel so the two panels on the page have the same shape."""
    if img.ndim == 3:
        return img
    return np.stack([img, img, img], axis=-1)


def clip_uint8(arr):
    """Round and clip a float result back into a valid 0..255 image."""
    return np.clip(np.round(arr), 0, 255).astype(np.uint8)


def scale_to_uint8(arr, percentile=99.0):
    """Map a float response (edges, high-pass, ...) to 0..255.

    We divide by a high percentile instead of the maximum so one bright pixel
    cannot make the whole picture look black.
    """
    arr = np.abs(arr).astype(np.float64)
    top = np.percentile(arr, percentile)
    if top <= 0:
        top = 1.0
    return clip_uint8(arr / top * 255.0)


def pad_image(img, pad, mode="edge"):
    """Pad a 2D or 3D image by `pad` pixels on every side."""
    if img.ndim == 2:
        return np.pad(img, pad, mode=mode)
    return np.pad(img, ((pad, pad), (pad, pad), (0, 0)), mode=mode)


def convolve2d(img, kernel):
    """Convolve one 2D channel with a small kernel, written out by hand.

    The kernel is flipped (true convolution), then for every kernel position we
    add its weight times the whole shifted image. That is the same thing the
    nested loops in the section do, just done with NumPy slices so it is fast.
    """
    img = img.astype(np.float64)
    kernel = np.asarray(kernel, dtype=np.float64)
    kernel = kernel[::-1, ::-1]  # flip for true convolution
    kh, kw = kernel.shape
    ph, pw = kh // 2, kw // 2
    h, w = img.shape
    padded = np.pad(img, ((ph, ph), (pw, pw)), mode="edge")
    out = np.zeros_like(img)
    for i in range(kh):
        for j in range(kw):
            weight = kernel[i, j]
            if weight != 0:
                out += weight * padded[i:i + h, j:j + w]
    return out


def convolve_image(img, kernel):
    """convolve2d applied to a grey image or to each RGB channel."""
    if img.ndim == 2:
        return convolve2d(img, kernel)
    return np.stack([convolve2d(img[:, :, c], kernel) for c in range(img.shape[2])], axis=-1)


def histogram(img):
    """256-bin histogram of a grey image (used by equalization and stretching)."""
    return np.bincount(img.ravel(), minlength=256).astype(np.float64)


def resize_for_speed(img, max_size):
    """Nearest-neighbour downscale, used by the slow segmentation steps."""
    h, w = img.shape[:2]
    if max(h, w) <= max_size:
        return img, 1.0
    scale = max_size / float(max(h, w))
    new_h, new_w = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    small = Image.fromarray(img).resize((new_w, new_h), Image.NEAREST)
    return np.array(small), scale
