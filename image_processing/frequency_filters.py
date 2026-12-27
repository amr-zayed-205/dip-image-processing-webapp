"""Frequency-domain filters: multiply the FFT of the image by a transfer function H(u, v).

Three families are implemented: ideal, Gaussian and Butterworth, each in a low
pass (smoothing) and a high pass (edges / detail) version.
"""

import numpy as np

from .utils import clip_uint8, to_gray


def _distance_grid(shape):
    """Distance D(u, v) from the centre of the shifted spectrum."""
    h, w = shape
    u = np.arange(h)[:, None] - h // 2
    v = np.arange(w)[None, :] - w // 2
    return np.sqrt(u * u + v * v)


def _apply_filter(channel, transfer):
    """Forward FFT -> shift -> multiply by H -> inverse shift -> inverse FFT."""
    spectrum = np.fft.fftshift(np.fft.fft2(channel.astype(np.float64)))
    filtered = spectrum * transfer
    return np.real(np.fft.ifft2(np.fft.ifftshift(filtered)))


def _filter_image(img, transfer):
    if img.ndim == 2:
        return _apply_filter(img, transfer)
    return np.stack([_apply_filter(img[:, :, c], transfer) for c in range(img.shape[2])], axis=-1)


def ideal_lowpass(img, cutoff=30):
    """Ideal low pass: keep every frequency inside radius D0, remove the rest."""
    d = _distance_grid(img.shape[:2])
    transfer = (d <= cutoff).astype(np.float64)
    return clip_uint8(_filter_image(img, transfer))


def ideal_highpass(img, cutoff=30):
    """Ideal high pass: the opposite of the ideal low pass."""
    d = _distance_grid(img.shape[:2])
    transfer = (d > cutoff).astype(np.float64)
    return clip_uint8(_filter_image(img, transfer))


def gaussian_lowpass(img, cutoff=30):
    """Gaussian low pass: H = exp(-D^2 / (2 * D0^2)), a soft version of the ideal one."""
    d = _distance_grid(img.shape[:2])
    transfer = np.exp(-(d * d) / (2.0 * cutoff * cutoff))
    return clip_uint8(_filter_image(img, transfer))


def gaussian_highpass(img, cutoff=30):
    """Gaussian high pass: H = 1 - exp(-D^2 / (2 * D0^2))."""
    d = _distance_grid(img.shape[:2])
    transfer = 1.0 - np.exp(-(d * d) / (2.0 * cutoff * cutoff))
    return clip_uint8(_filter_image(img, transfer))


def butterworth_lowpass(img, cutoff=30, order=2):
    """Butterworth low pass: H = 1 / (1 + (D / D0)^(2n)). Smooth roll-off, no ringing."""
    d = _distance_grid(img.shape[:2])
    safe = np.maximum(d, 1e-6)
    transfer = 1.0 / (1.0 + (safe / float(cutoff)) ** (2 * int(order)))
    return clip_uint8(_filter_image(img, transfer))


def butterworth_highpass(img, cutoff=30, order=2):
    """Butterworth high pass: H = 1 / (1 + (D0 / D)^(2n))."""
    d = _distance_grid(img.shape[:2])
    safe = np.maximum(d, 1e-6)
    transfer = 1.0 / (1.0 + (float(cutoff) / safe) ** (2 * int(order)))
    return clip_uint8(_filter_image(img, transfer))


def butterworth_sharpen(img, cutoff=30, order=2, gain=1.0):
    """Sharpen with a Butterworth high pass: sharp = img + gain * (img - lowpass(img)).

    Subtracting the low pass leaves only the edges and fine detail; adding that
    back to the original is the classic high-pass sharpening.
    """
    d = _distance_grid(img.shape[:2])
    low_transfer = 1.0 / (1.0 + (np.maximum(d, 1e-6) / float(cutoff)) ** (2 * int(order)))
    smoothed = _filter_image(img, low_transfer)
    detail = img.astype(np.float64) - smoothed
    return clip_uint8(img.astype(np.float64) + gain * detail)


def frequency_spectrum(img):
    """Log magnitude spectrum, just to show what the FFT looks like (used by tests)."""
    gray = to_gray(img).astype(np.float64)
    spectrum = np.abs(np.fft.fftshift(np.fft.fft2(gray)))
    return clip_uint8(np.log1p(spectrum) / np.log1p(spectrum).max() * 255.0)
