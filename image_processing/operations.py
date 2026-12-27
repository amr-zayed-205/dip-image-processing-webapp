"""The user-facing goals, and the code that decides which algorithm runs.

The page only shows the 12 goals from the assignment. Each goal maps to one or
more of the hand-written algorithms in this package, and every function below
returns the result image plus a short sentence saying what was actually done
(that sentence is printed under the result on the page).
"""

from . import frequency_filters as ff
from . import noise as nz
from . import point_ops as po
from . import segmentation as sg
from . import spatial_filters as sf
from .utils import to_gray

# Slider definitions. The page builds its controls from this dictionary, so a
# new parameter only has to be described once.
PARAMS = {
    "threshold": {"label": "Threshold", "min": 0, "max": 255, "step": 1, "default": 128},
    "bias": {"label": "Brightness change", "min": -120, "max": 120, "step": 1, "default": 45},
    "gamma": {"label": "Gamma (below 1 brightens)", "min": 0.1, "max": 3.0, "step": 0.05, "default": 0.5},
    "stretch": {"label": "Clipping at each end (%)", "min": 0, "max": 10, "step": 1, "default": 2},
    "size": {"label": "Filter size", "min": 3, "max": 9, "step": 2, "default": 3},
    "cutoff": {"label": "Cut-off D0", "min": 5, "max": 150, "step": 1, "default": 30},
    "order": {"label": "Butterworth order n", "min": 1, "max": 5, "step": 1, "default": 2},
    "gain": {"label": "Sharpening strength", "min": 0.2, "max": 4.0, "step": 0.1, "default": 1.0},
    "clusters": {"label": "Number of colour groups (k)", "min": 2, "max": 6, "step": 1, "default": 3},
    "edge_threshold": {"label": "Edge threshold (0 = automatic)", "min": 0, "max": 255, "step": 1, "default": 0},
}

# The 12 rows of the options table, in the same order as the PDF.
OPTIONS = [
    {
        "id": "grayscale",
        "label": "Convert to grayscale",
        "hint": "Colour photo to grey levels",
        "choices": [],
        "params": [],
    },
    {
        "id": "black_white",
        "label": "Black & white",
        "hint": "Binary image with one threshold",
        "choices": [],
        "params": ["threshold"],
    },
    {
        "id": "brightness",
        "label": "Brighter / darker",
        "hint": "Add or remove light",
        "choices": [],
        "params": ["bias"],
    },
    {
        "id": "contrast",
        "label": "Improve contrast",
        "hint": "Stretch or equalize the histogram",
        "choices": [("stretch", "Contrast stretching"), ("equalize", "Histogram equalization")],
        "params": ["stretch"],
    },
    {
        "id": "gamma",
        "label": "Fix dark / bright image",
        "hint": "Gamma correction",
        "choices": [],
        "params": ["gamma"],
    },
    {
        "id": "remove_noise",
        "label": "Remove noise",
        "hint": "Median or average filter",
        "choices": [("median", "Median filter"), ("average", "Average filter")],
        "params": ["size"],
    },
    {
        "id": "blur",
        "label": "Blur / smooth",
        "hint": "Average, Gaussian or Butterworth low pass",
        "choices": [
            ("average", "Average filter"),
            ("gaussian", "Gaussian filter"),
            ("butterworth", "Butterworth low pass (FFT)"),
        ],
        "params": ["size", "cutoff", "order"],
    },
    {
        "id": "edges",
        "label": "Detect edges",
        "hint": "Sobel or Laplacian",
        "choices": [("sobel", "Sobel"), ("laplacian", "Laplacian")],
        "params": [],
    },
    {
        "id": "sharpen",
        "label": "Sharpen",
        "hint": "Butterworth high-pass sharpening",
        "choices": [],
        "params": ["cutoff", "order", "gain"],
    },
    {
        "id": "frequency",
        "label": "Frequency filters",
        "hint": "Ideal / Gaussian low and high pass",
        "choices": [
            ("ideal_low", "Ideal low pass"),
            ("ideal_high", "Ideal high pass"),
            ("gaussian_low", "Gaussian low pass"),
            ("gaussian_high", "Gaussian high pass"),
            ("butterworth_low", "Butterworth low pass"),
            ("butterworth_high", "Butterworth high pass"),
        ],
        "params": ["cutoff", "order"],
    },
    {
        "id": "segmentation",
        "label": "Separate objects",
        "hint": "Edge-based or KNN colour segmentation",
        "choices": [("edges", "Edge-based + hole filling"), ("knn", "KNN colour segmentation")],
        "params": ["edge_threshold", "clusters"],
    },
]

OPTIONS_BY_ID = {option["id"]: option for option in OPTIONS}


def _param(params, key):
    """Read a slider value, falling back to the default when it is missing."""
    value = (params or {}).get(key)
    if value is None or value == "":
        return PARAMS[key]["default"]
    return float(value)


def _show_size(size):
    return "%dx%d" % (int(size), int(size))


def apply_operation(img, op_id, choice=None, params=None):
    """Run one goal on an image.

    Returns (result, description) where description names the algorithm that ran.
    """
    params = params or {}
    option = OPTIONS_BY_ID.get(op_id)
    if option is None:
        raise ValueError("Unknown option: %r" % (op_id,))
    if not choice and option["choices"]:
        choice = option["choices"][0][0]

    if op_id == "grayscale":
        return po.rgb_to_gray(img), "Grayscale conversion: 0.299R + 0.587G + 0.114B"

    if op_id == "black_white":
        threshold = int(_param(params, "threshold"))
        return po.threshold_image(img, threshold), "Thresholding at T = %d" % threshold

    if op_id == "brightness":
        bias = int(_param(params, "bias"))
        word = "added" if bias >= 0 else "removed"
        return po.brightness_adjust(img, bias), "Brightness: %s %d, then clipped to 0-255" % (word, abs(bias))

    if op_id == "contrast":
        if choice == "equalize":
            return po.histogram_equalization(img), "Histogram equalization (CDF lookup table)"
        clip = int(_param(params, "stretch"))
        return po.contrast_stretch(img, clip, clip), (
            "Contrast stretching: %d%%..%d%% of the histogram mapped to 0-255" % (clip, 100 - clip)
        )

    if op_id == "gamma":
        gamma = _param(params, "gamma")
        direction = "brightens" if gamma < 1 else ("darkens" if gamma > 1 else "no change")
        return po.gamma_correction(img, gamma), "Gamma correction, gamma = %.2f (%s)" % (gamma, direction)

    if op_id == "remove_noise":
        size = int(_param(params, "size"))
        if choice == "average":
            return sf.average_filter(img, size), "Average filter %s" % _show_size(size)
        return sf.median_filter(img, size), "Median filter %s" % _show_size(size)

    if op_id == "blur":
        size = int(_param(params, "size"))
        cutoff = _param(params, "cutoff")
        order = int(_param(params, "order"))
        if choice == "gaussian":
            return sf.gaussian_filter(img, size), "Gaussian filter %s (sigma = size / 5)" % _show_size(size)
        if choice == "butterworth":
            return ff.butterworth_lowpass(img, cutoff, order), (
                "Butterworth low pass in the frequency domain (D0 = %d, n = %d)" % (cutoff, order)
            )
        return sf.average_filter(img, size), "Average filter %s" % _show_size(size)

    if op_id == "edges":
        if choice == "laplacian":
            return sf.laplacian_edges(img, neighbours=8), "Laplacian edges (8-neighbour kernel), absolute response"
        return sf.sobel_edges(img), "Sobel edges: magnitude sqrt(Gx^2 + Gy^2)"

    if op_id == "sharpen":
        cutoff = _param(params, "cutoff")
        order = int(_param(params, "order"))
        gain = _param(params, "gain")
        return ff.butterworth_sharpen(img, cutoff, order, gain), (
            "Butterworth high-pass sharpening (D0 = %d, n = %d, gain = %.1f)" % (cutoff, order, gain)
        )

    if op_id == "frequency":
        cutoff = _param(params, "cutoff")
        order = int(_param(params, "order"))
        table = {
            "ideal_low": (ff.ideal_lowpass, "Ideal low pass (D0 = %d)"),
            "ideal_high": (ff.ideal_highpass, "Ideal high pass (D0 = %d)"),
            "gaussian_low": (ff.gaussian_lowpass, "Gaussian low pass (D0 = %d)"),
            "gaussian_high": (ff.gaussian_highpass, "Gaussian high pass (D0 = %d)"),
            "butterworth_low": (ff.butterworth_lowpass, "Butterworth low pass (D0 = %d, n = %d)"),
            "butterworth_high": (ff.butterworth_highpass, "Butterworth high pass (D0 = %d, n = %d)"),
        }
        func, text = table[choice]
        if choice.startswith("butterworth"):
            return func(img, cutoff, order), text % (cutoff, order)
        return func(img, cutoff), text % cutoff

    if op_id == "segmentation":
        if choice == "knn":
            clusters = int(_param(params, "clusters"))
            return sg.knn_color_segmentation(img, clusters), (
                "KNN colour segmentation: %d colour centres, nearest-centre assignment" % clusters
            )
        threshold = int(_param(params, "edge_threshold"))
        label = "Otsu (automatic)" if threshold == 0 else str(threshold)
        return sg.edge_based_segmentation(img, threshold or None), (
            "Edge-based segmentation: Sobel + threshold %s + dilation + hole filling" % label
        )

    raise ValueError("Unknown option: %r" % (op_id,))


def add_noise(img, kind="salt_pepper", amount=0.05, sigma=20.0):
    """Noise button: salt & pepper (for the median filter) or Gaussian."""
    if kind == "gaussian":
        return nz.add_gaussian_noise(img, sigma), "Gaussian noise added (sigma = %d)" % int(sigma)
    return nz.add_salt_pepper_noise(img, amount), "Salt & pepper noise added (%d%% of pixels)" % int(round(amount * 100))
