"""Hand-written image processing algorithms for the DIP course project.

Nothing here calls cv2 or any ready-made filter: every kernel, every loop and
every formula is written out with NumPy so it matches what we did in the lab.
"""

from .point_ops import (
    auto_gamma_value,
    brightness_adjust,
    contrast_stretch,
    gamma_correction,
    histogram_equalization,
    invert_image,
    rgb_to_gray,
    threshold_image,
)
from .spatial_filters import (
    average_filter,
    gaussian_filter,
    gaussian_kernel,
    laplacian_edges,
    median_filter,
    sobel_edges,
    sobel_magnitude,
    unsharp_mask,
)
from .frequency_filters import (
    butterworth_highpass,
    butterworth_lowpass,
    butterworth_sharpen,
    gaussian_highpass,
    gaussian_lowpass,
    ideal_highpass,
    ideal_lowpass,
)
from .segmentation import (
    edge_based_segmentation,
    fill_holes,
    knn_color_segmentation,
    otsu_threshold,
)
from .noise import add_gaussian_noise, add_noise, add_salt_pepper_noise
from .utils import MAX_SIZE, to_gray

__all__ = [
    "auto_gamma_value",
    "brightness_adjust",
    "contrast_stretch",
    "gamma_correction",
    "histogram_equalization",
    "invert_image",
    "rgb_to_gray",
    "threshold_image",
    "average_filter",
    "gaussian_filter",
    "gaussian_kernel",
    "laplacian_edges",
    "median_filter",
    "sobel_edges",
    "sobel_magnitude",
    "unsharp_mask",
    "butterworth_highpass",
    "butterworth_lowpass",
    "butterworth_sharpen",
    "gaussian_highpass",
    "gaussian_lowpass",
    "ideal_highpass",
    "ideal_lowpass",
    "edge_based_segmentation",
    "fill_holes",
    "knn_color_segmentation",
    "otsu_threshold",
    "add_gaussian_noise",
    "add_noise",
    "add_salt_pepper_noise",
    "MAX_SIZE",
    "to_gray",
]
