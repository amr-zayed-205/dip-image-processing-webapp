"""Point operations: each output pixel depends only on the same input pixel."""

import numpy as np

from .utils import clip_uint8, histogram, to_gray


def rgb_to_gray(img):
    """Grey = 0.299 R + 0.587 G + 0.114 B (the weights from the lecture)."""
    return to_gray(img)


def threshold_image(img, threshold=128):
    """Black & white: pixel >= threshold becomes 255, the rest becomes 0."""
    gray = to_gray(img)
    return np.where(gray >= threshold, 255, 0).astype(np.uint8)


def brightness_adjust(img, bias=40):
    """Add a constant to every pixel and clip to 0..255 (positive = brighter)."""
    return clip_uint8(img.astype(np.float64) + bias)


def contrast_stretch(img, low_percent=2, high_percent=98):
    """Map the used grey range to the full 0..255 range (contrast stretching).

    The limits are percentiles, not the min and max, so a few stray pixels do
    not decide the whole stretch.
    """
    work = img.astype(np.float64)
    channels = [work] if work.ndim == 2 else [work[:, :, c] for c in range(work.shape[2])]
    out = []
    for ch in channels:
        low = np.percentile(ch, low_percent)
        high = np.percentile(ch, 100 - high_percent)
        if high <= low:
            out.append(ch)
            continue
        out.append((ch - low) / (high - low) * 255.0)
    stacked = np.stack(out, axis=-1) if work.ndim == 3 else out[0]
    return clip_uint8(stacked)


def equalize_channel(gray):
    """Histogram equalization for one 0..255 channel using its CDF as a lookup table."""
    hist = histogram(gray)
    cdf = np.cumsum(hist)
    first = cdf[cdf > 0]
    cdf_min = first[0] if first.size else 0.0
    total = float(gray.size)
    if total - cdf_min <= 0:
        return gray.copy()
    lut = np.round((cdf - cdf_min) / (total - cdf_min) * 255.0)
    lut = np.clip(lut, 0, 255).astype(np.uint8)
    return lut[gray]


def histogram_equalization(img):
    """Equalize the brightness channel only, so the colours stay natural.

    For an RGB photo we equalize Y = 0.299R+0.587G+0.114B and then scale every
    channel by the same factor (new Y / old Y).
    """
    if img.ndim == 2:
        return equalize_channel(img)
    y = to_gray(img).astype(np.float64)
    y_eq = equalize_channel(to_gray(img)).astype(np.float64)
    scale = np.where(y > 0, y_eq / np.maximum(y, 1.0), 1.0)
    return clip_uint8(img.astype(np.float64) * scale[:, :, None])


def gamma_correction(img, gamma=0.5):
    """s = 255 * (r / 255) ** gamma.  gamma < 1 brightens, gamma > 1 darkens."""
    gamma = float(max(gamma, 0.05))
    normalized = img.astype(np.float64) / 255.0
    return clip_uint8(np.power(normalized, gamma) * 255.0)


def invert_image(img):
    """Negative of the image (255 - pixel)."""
    return (255 - img).astype(np.uint8)


def auto_gamma_value(img):
    """Suggested gamma for the "fix dark / bright image" option.

    A dark picture gets gamma < 1 (brighter), a washed-out one gets gamma > 1.
    """
    mean = float(to_gray(img).mean())
    if mean < 90:
        return 0.45
    if mean > 175:
        return 1.8
    return 1.0
