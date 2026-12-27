"""Spatial (neighbourhood) filters: smoothing, sharpening, edge detection."""

import numpy as np

from .utils import clip_uint8, convolve_image, scale_to_uint8, to_gray


def _odd(size):
    """Force the window size to an odd number, e.g. 4 -> 5."""
    size = int(size)
    return size if size % 2 == 1 else size + 1


def median_filter(img, size=3):
    """Median filter: replace each pixel by the median of its size x size window.

    Great for salt & pepper noise because a single very dark or very bright
    pixel never wins the vote. Implemented by building every window with
    NumPy and taking the median along the two window axes.
    """
    size = _odd(size)
    if img.ndim == 3:
        return np.stack([median_filter(img[:, :, c], size) for c in range(img.shape[2])], axis=-1)
    pad = size // 2
    padded = np.pad(img, pad, mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, (size, size))
    return np.median(windows, axis=(-2, -1)).astype(np.uint8)


def average_filter(img, size=3):
    """Average (mean) filter: every pixel becomes the mean of its window."""
    size = _odd(size)
    kernel = np.ones((size, size), dtype=np.float64) / (size * size)
    return clip_uint8(convolve_image(img, kernel))


def gaussian_kernel(size=5, sigma=None):
    """Build a Gaussian kernel by hand from the 2D Gaussian formula."""
    size = _odd(size)
    if sigma is None:
        sigma = size / 5.0
    center = size // 2
    kernel = np.zeros((size, size), dtype=np.float64)
    for i in range(size):
        for j in range(size):
            x, y = i - center, j - center
            kernel[i, j] = np.exp(-(x * x + y * y) / (2.0 * sigma * sigma))
    return kernel / kernel.sum()


def gaussian_filter(img, size=5, sigma=None):
    """Gaussian smoothing: weighted average that keeps edges softer than the mean filter."""
    return clip_uint8(convolve_image(img, gaussian_kernel(size, sigma)))


def sobel_kernels():
    """The two 3x3 Sobel kernels (horizontal and vertical derivative)."""
    gx = np.array([[-1, 0, 1],
                   [-2, 0, 2],
                   [-1, 0, 1]], dtype=np.float64)
    gy = np.array([[-1, -2, -1],
                   [0, 0, 0],
                   [1, 2, 1]], dtype=np.float64)
    return gx, gy


def sobel_magnitude(gray):
    """Gradient magnitude sqrt(Gx^2 + Gy^2) as a float array (used by edges and segmentation)."""
    gx_kernel, gy_kernel = sobel_kernels()
    gray = gray.astype(np.float64)
    gx = convolve_image(gray, gx_kernel)
    gy = convolve_image(gray, gy_kernel)
    return np.sqrt(gx * gx + gy * gy)


def sobel_edges(img, percentile=99.0):
    """Detect edges with Sobel, then scale the magnitude to a visible 0..255 image."""
    gray = to_gray(img)
    return scale_to_uint8(sobel_magnitude(gray), percentile)


def laplacian_edges(img, neighbours=8, percentile=99.0):
    """Detect edges with the Laplacian operator.

    neighbours=4 uses [[0,1,0],[1,-4,1],[0,1,0]], neighbours=8 adds the diagonals.
    The result is the absolute value of the response.
    """
    if neighbours == 8:
        kernel = np.array([[-1, -1, -1],
                           [-1, 8, -1],
                           [-1, -1, -1]], dtype=np.float64)
    else:
        kernel = np.array([[0, 1, 0],
                           [1, -4, 1],
                           [0, 1, 0]], dtype=np.float64)
    gray = to_gray(img).astype(np.float64)
    response = convolve_image(gray, kernel)
    return scale_to_uint8(response, percentile)


def unsharp_mask(img, size=5, strength=1.5):
    """Sharpen by adding the high-frequency part: img + strength * (img - blurred)."""
    blurred = gaussian_filter(img, size).astype(np.float64)
    return clip_uint8(img.astype(np.float64) + strength * (img.astype(np.float64) - blurred))
