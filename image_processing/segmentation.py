"""Segmentation: separate the objects from the background."""

import numpy as np

from .spatial_filters import sobel_magnitude
from .utils import clip_uint8, resize_for_speed, to_gray


def otsu_threshold(gray):
    """Otsu's method: the threshold that best separates the two grey populations.

    We try every threshold 0..255, compute the between-class variance and keep
    the best one. Written as a plain loop over the histogram.
    """
    gray = gray.astype(np.uint8)
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    total = hist.sum()
    if total == 0:
        return 128
    levels = np.arange(256, dtype=np.float64)
    weight_bg = np.cumsum(hist)
    weight_fg = total - weight_bg
    sum_total = np.sum(levels * hist)
    cum_sum = np.cumsum(levels * hist)
    mean_bg = np.divide(cum_sum, weight_bg, out=np.zeros_like(cum_sum), where=weight_bg > 0)
    mean_fg = np.divide(sum_total - cum_sum, weight_fg, out=np.zeros_like(cum_sum), where=weight_fg > 0)
    between = weight_bg * weight_fg * (mean_bg - mean_fg) ** 2
    return int(np.argmax(between))


def dilate(binary, iterations=1):
    """Grow white regions by one pixel (8-neighbourhood), used to close gaps in edges."""
    out = binary.astype(bool)
    for _ in range(iterations):
        padded = np.pad(out, 1, mode="constant", constant_values=False)
        grown = out.copy()
        h, w = out.shape
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                grown |= padded[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
        out = grown
    return out


def fill_holes(binary):
    """Fill regions that are enclosed by white but not connected to the border.

    Flood fill the background starting from the image border; every background
    pixel the flood cannot reach is a hole, so we turn it white. The flood uses
    a stack of flat indices, so it visits every pixel once.
    """
    binary = binary.astype(bool)
    h, w = binary.shape
    background = ~binary
    visited = np.zeros((h, w), dtype=bool)
    stack = []

    border = list(range(w)) + list(range((h - 1) * w, h * w))
    border += [r * w for r in range(h)] + [r * w + w - 1 for r in range(h)]
    for index in border:
        row, col = divmod(index, w)
        if background[row, col] and not visited[row, col]:
            visited[row, col] = True
            stack.append(index)

    while stack:
        index = stack.pop()
        row, col = divmod(index, w)
        if row > 0 and background[row - 1, col] and not visited[row - 1, col]:
            visited[row - 1, col] = True
            stack.append(index - w)
        if row < h - 1 and background[row + 1, col] and not visited[row + 1, col]:
            visited[row + 1, col] = True
            stack.append(index + w)
        if col > 0 and background[row, col - 1] and not visited[row, col - 1]:
            visited[row, col - 1] = True
            stack.append(index - 1)
        if col < w - 1 and background[row, col + 1] and not visited[row, col + 1]:
            visited[row, col + 1] = True
            stack.append(index + 1)

    holes = background & ~visited
    return binary | holes


def edge_based_segmentation(img, threshold=None, max_size=520):
    """Edge-based segmentation: Sobel -> threshold -> close gaps -> fill holes.

    The mask is computed on a smaller copy (max 520 px) so the flood fill stays
    fast, then scaled back up to the size of the working image. A threshold of
    0 or None means "choose it automatically with Otsu".
    """
    gray = to_gray(img)
    original_shape = gray.shape
    small, _ = resize_for_speed(gray, max_size)

    magnitude = sobel_magnitude(small)
    top = float(magnitude.max()) or 1.0
    scaled = magnitude / top * 255.0  # bring the response to 0..255 so a slider threshold is meaningful
    level = int(threshold) if threshold else otsu_threshold(scaled.astype(np.uint8))
    edges = scaled >= max(level, 1)

    mask = dilate(edges, iterations=1)  # close the small gaps between edge pixels
    mask = fill_holes(mask)             # every object becomes one solid white region

    if mask.shape != original_shape:
        from PIL import Image
        mask_img = Image.fromarray((mask * 255).astype(np.uint8))
        mask_img = mask_img.resize((original_shape[1], original_shape[0]), Image.NEAREST)
        mask = np.array(mask_img) > 127
    return (mask * 255).astype(np.uint8)


def knn_color_segmentation(img, clusters=3, iterations=10, max_samples=6000):
    """Colour segmentation by clustering: every pixel goes to its nearest centre.

    This is the "KNN colour segmentation" of the section: k centres are picked
    along the sorted brightness order, then each pixel is assigned to the
    nearest centre (nearest-neighbour assignment) and the centres are updated to
    the mean of their pixels. After a few rounds the image has k flat colours,
    which separates the objects by colour.
    """
    rgb = img if img.ndim == 3 else np.stack([img] * 3, axis=-1)
    h, w, _ = rgb.shape
    pixels = rgb.reshape(-1, 3).astype(np.float64)

    step = max(1, pixels.shape[0] // max_samples)
    sample = pixels[::step]
    order = np.argsort(sample.sum(axis=1))
    picks = np.linspace(0, len(sample) - 1, int(clusters)).astype(int)
    centers = sample[order[picks]].copy()

    for _ in range(int(iterations)):
        best = np.full(pixels.shape[0], np.inf)
        labels = np.zeros(pixels.shape[0], dtype=np.int32)
        for index, center in enumerate(centers):
            diff = pixels - center
            distance = np.einsum("ij,ij->i", diff, diff)
            closer = distance < best
            best[closer] = distance[closer]
            labels[closer] = index
        for index in range(len(centers)):
            members = labels == index
            if members.any():
                centers[index] = pixels[members].mean(axis=0)

    segmented = centers[labels].reshape(h, w, 3)
    return clip_uint8(segmented)
