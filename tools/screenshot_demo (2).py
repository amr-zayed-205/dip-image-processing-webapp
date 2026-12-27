"""Drive the running app in a real browser and save screenshots.

Usage:
    python app.py &                     # or run the server separately
    python tools/screenshot_demo.py     # writes PNGs to the folder below
"""

import os
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("SHOT_DIR", "/downloads/dip-screenshots"))
URL = os.environ.get("APP_URL", "http://127.0.0.1:5000")
CHROME = os.environ.get("CHROME_PATH", "/usr/bin/google-chrome")


def shot(page, name, keep_toast=False):
    page.wait_for_timeout(300)
    page.evaluate("window.scrollTo(0, 0)")
    if not keep_toast:
        page.evaluate("document.getElementById('toast').hidden = true")
    page.wait_for_timeout(150)
    page.screenshot(path=str(OUT / name), full_page=False)
    print("saved", name)


def upload_sample(page, sample):
    page.click("[data-sample='%s']" % sample)
    page.wait_for_selector("#origImg.show", state="visible", timeout=20000)
    page.wait_for_timeout(400)


def choose(page, op_id, choice_label=None):
    page.click(".goal[data-id='%s']" % op_id)
    if choice_label:
        page.click(".pill:has-text('%s')" % choice_label)


def apply(page, chain=False):
    page.click("#chainBtn" if chain else "#applyBtn")
    page.wait_for_selector("#resImg.show", state="visible", timeout=30000)
    page.wait_for_selector("#reportTime:not([hidden])", timeout=30000)
    page.wait_for_timeout(300)


def set_slider(page, index, value):
    page.eval_on_selector_all(
        "#paramRow input[type='range']",
        "(els, args) => { const el = els[args[0]]; el.value = args[1];"
        " el.dispatchEvent(new Event('input', { bubbles: true })); }",
        [index, str(value)],
    )


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=CHROME, args=["--no-sandbox", "--disable-dev-shm-usage"])
        page = browser.new_page(viewport={"width": 1500, "height": 1130}, device_scale_factor=1)
        page.goto(URL, wait_until="networkidle")
        page.wait_for_selector(".goal")
        shot(page, "01-start.png")

        # 1. Sobel edges on the colour sample
        upload_sample(page, "color")
        choose(page, "edges", "Sobel")
        apply(page)
        shot(page, "02-sobel-edges.png")

        # 2. salt & pepper noise, then the median filter that removes it
        upload_sample(page, "color")  # re-uploading resets the result and the chain
        page.select_option("#noiseKind", "salt_pepper")
        page.eval_on_selector("#noiseAmount", "el => { el.value = 8; el.dispatchEvent(new Event('input', {bubbles:true})); }")
        page.click("#noiseBtn")
        page.wait_for_function("document.getElementById('origMeta').textContent.includes('noisy')", timeout=20000)
        choose(page, "remove_noise", "Median filter")
        set_slider(page, 0, 5)
        apply(page)
        shot(page, "03-noise-and-median.png", keep_toast=True)

        # 3. chain: grayscale -> median -> Sobel
        page.click("#resetBtn")
        page.wait_for_timeout(300)
        choose(page, "grayscale")
        apply(page)
        choose(page, "remove_noise", "Median filter")
        set_slider(page, 0, 5)
        apply(page, chain=True)
        choose(page, "edges", "Sobel")
        apply(page, chain=True)
        shot(page, "04-chain.png")

        # 4. sliders: sharpening strength
        page.click("#clearBtn")
        choose(page, "sharpen")
        set_slider(page, 0, 45)
        set_slider(page, 2, 2.0)
        apply(page)
        shot(page, "05-sliders-sharpen.png")

        # 5. KNN colour segmentation
        page.click("#clearBtn")
        choose(page, "segmentation", "KNN colour segmentation")
        set_slider(page, 0, 5)
        apply(page)
        shot(page, "06-segmentation-knn.png")

        # 6. grayscale upload + histogram equalization
        upload_sample(page, "gray")
        choose(page, "contrast", "Histogram equalization")
        apply(page)
        shot(page, "07-grayscale-equalize.png")

        # 7. frequency domain filter (a low pass, so the smoothing is easy to see)
        page.click("#clearBtn")
        choose(page, "frequency", "Gaussian low pass")
        set_slider(page, 0, 18)
        apply(page)
        shot(page, "08-frequency-lowpass.png")

        browser.close()
    print("screenshots in", OUT)


if __name__ == "__main__":
    sys.exit(main())
