"""Run every option on a colour and a grayscale image and report what happened.

Usage:  python tools/check_algorithms.py
This is the quick sanity check used while building the project; it does not
need the web server.
"""

import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from image_processing import operations  # noqa: E402
from image_processing.utils import to_gray  # noqa: E402

SAMPLES = ROOT / "samples"


def load(name):
    return np.array(Image.open(SAMPLES / name))


def check(result, source, label, problems):
    if result.dtype != np.uint8:
        problems.append("%s: dtype %s" % (label, result.dtype))
    if result.ndim not in (2, 3):
        problems.append("%s: ndim %d" % (label, result.ndim))
    if result.ndim == 3 and result.shape[2] != 3:
        problems.append("%s: %d channels" % (label, result.shape[2]))
    if result.shape[:2] != source.shape[:2]:
        problems.append("%s: size changed %s -> %s" % (label, source.shape[:2], result.shape[:2]))
    if result.size == 0:
        problems.append("%s: empty result" % label)


def combos():
    for option in operations.OPTIONS:
        choices = option["choices"] or [(None, "default")]
        for value, label in choices:
            yield option["id"], value, label


def main():
    images = {"colour": load("color.png"), "grayscale": load("gray.png")}
    problems = []
    rows = []

    for name, image in images.items():
        for op_id, choice, choice_label in combos():
            label = "%s / %s" % (op_id, choice or "-")
            started = time.time()
            try:
                result, description = operations.apply_operation(image, op_id, choice, {})
            except Exception as exc:  # noqa: BLE001 - we want to see any failure
                problems.append("%s on %s crashed: %s" % (label, name, exc))
                rows.append((name, label, "CRASH", 0, ""))
                continue
            elapsed = (time.time() - started) * 1000
            before = len(problems)
            check(result, image, "%s on %s" % (label, name), problems)
            status = "ok" if len(problems) == before else "BAD"
            rows.append((name, label, status, elapsed, description))

    # tiny and odd inputs must not crash either
    tiny = {
        "1x1 grey": np.full((1, 1), 120, dtype=np.uint8),
        "1x1 colour": np.full((1, 1, 3), 120, dtype=np.uint8),
        "2x3 grey": np.array([[0, 128, 255], [10, 20, 30]], dtype=np.uint8),
        "5x5 colour": np.random.default_rng(0).integers(0, 256, (5, 5, 3), dtype=np.uint8),
        "flat white": np.full((40, 60), 255, dtype=np.uint8),
        "flat black": np.zeros((40, 60), dtype=np.uint8),
    }
    for name, image in tiny.items():
        for op_id, choice, _ in combos():
            label = "%s / %s" % (op_id, choice or "-")
            try:
                result, _ = operations.apply_operation(image, op_id, choice, {})
                check(result, image, "%s on %s" % (label, name), problems)
            except Exception as exc:  # noqa: BLE001
                problems.append("%s on %s crashed: %s" % (label, name, exc))

    print("%-10s %-28s %-6s %8s  %s" % ("image", "option / choice", "state", "ms", "algorithm"))
    print("-" * 110)
    for name, label, status, elapsed, description in rows:
        print("%-10s %-28s %-6s %8.0f  %s" % (name, label, status, elapsed, description))

    print()
    if problems:
        print("PROBLEMS (%d):" % len(problems))
        for item in problems:
            print("  -", item)
        return 1
    print("All %d combinations passed, plus %d tiny/odd input cases." % (len(rows), len(tiny) * 12))
    return 0


if __name__ == "__main__":
    sys.exit(main())
