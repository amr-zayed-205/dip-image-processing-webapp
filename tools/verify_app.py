"""End-to-end check of the web app: uploads, every option, download, noise, chain.

Usage:  python tools/verify_app.py
It drives the Flask app through its real HTTP routes (Flask test client), so it
tests exactly what the browser talks to.
"""

import io
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import app as webapp  # noqa: E402
from image_processing import operations  # noqa: E402

SAMPLES = ROOT / "samples"
failures = []
checks = 0


def ok(condition, message):
    global checks
    checks += 1
    if not condition:
        failures.append(message)
    return condition


def png_bytes(image):
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="PNG")
    buffer.seek(0)
    return buffer


def upload(client, image, name):
    data = {"image": (png_bytes(image), name)}
    return client.post("/api/upload", data=data, content_type="multipart/form-data")


def main():
    client = webapp.app.test_client()

    page = client.get("/")
    ok(page.status_code == 200, "GET / failed: %s" % page.status_code)
    ok(b"Image Processing Playground" in page.data, "GET / did not render the page title")

    options = client.get("/api/options").get_json()
    ok(len(options["options"]) == 11, "expected 11 options, got %d" % len(options["options"]))

    images = {
        "colour": np.array(Image.open(SAMPLES / "color.png")),
        "grayscale": np.array(Image.open(SAMPLES / "gray.png")),
    }

    for name, image in images.items():
        response = upload(client, image, name + ".png")
        ok(response.status_code == 200, "upload %s failed: %s" % (name, response.get_data(as_text=True)[:200]))
        payload = response.get_json()
        image_id = payload["image_id"]
        ok(payload["meta"]["is_gray"] == (name == "grayscale"), "%s: is_gray flag wrong" % name)
        ok(payload["preview"].startswith("data:image/png;base64,"), "%s: preview missing" % name)
        expect_shape = (payload["meta"]["height"], payload["meta"]["width"])

        print("\n%s image (%dx%d)" % (name, image.shape[1], image.shape[0]))
        for option in options["options"]:
            choices = option["choices"] or [(None, "default")]
            for choice, choice_label in choices:
                steps = [{"op": option["id"], "choice": choice, "params": {}}]
                started = time.time()
                result = client.post("/api/process", json={"image_id": image_id, "steps": steps})
                elapsed = (time.time() - started) * 1000
                good = ok(result.status_code == 200,
                          "%s/%s on %s: HTTP %s %s" % (option["id"], choice, name, result.status_code,
                                                       result.get_data(as_text=True)[:200]))
                if not good:
                    continue
                body = result.get_json()
                ok(body["preview"].startswith("data:image/png;base64,"),
                   "%s/%s: no preview" % (option["id"], choice))
                download = client.get(body["download_url"])
                ok(download.status_code == 200 and download.mimetype == "image/png",
                   "%s/%s: download failed" % (option["id"], choice))
                downloaded = np.array(Image.open(io.BytesIO(download.data)))
                ok(downloaded.shape[:2] == expect_shape,
                   "%s/%s: downloaded size %s expected %s" % (option["id"], choice, downloaded.shape[:2], expect_shape))
                print("  %-14s %-18s %5.0f ms  %s" % (option["id"], str(choice), elapsed, body["steps"][0]))

    # ---- chaining: grayscale -> median -> Sobel edges
    image_id = upload(client, images["colour"], "chain.png").get_json()["image_id"]
    chain = [
        {"op": "grayscale", "choice": None, "params": {}},
        {"op": "remove_noise", "choice": "median", "params": {"size": 5}},
        {"op": "edges", "choice": "sobel", "params": {}},
    ]
    chained = client.post("/api/process", json={"image_id": image_id, "steps": chain})
    ok(chained.status_code == 200, "chain failed: %s" % chained.get_data(as_text=True)[:200])
    body = chained.get_json()
    ok(len(body["steps"]) == 3, "chain reported %d steps" % len(body["steps"]))
    ok(body["converted_to_gray"] is True, "chain did not report the automatic grayscale conversion")

    # ---- noise then median filter
    noisy = client.post("/api/noise", json={"image_id": image_id, "kind": "salt_pepper", "amount": 5})
    ok(noisy.status_code == 200, "noise failed: %s" % noisy.get_data(as_text=True)[:200])
    noisy_id = noisy.get_json()["image_id"]
    cleaned = client.post("/api/process", json={
        "image_id": noisy_id,
        "steps": [{"op": "remove_noise", "choice": "median", "params": {"size": 5}}],
    })
    ok(cleaned.status_code == 200, "median on noisy image failed")

    gaussian = client.post("/api/noise", json={"image_id": image_id, "kind": "gaussian", "amount": 20})
    ok(gaussian.status_code == 200, "gaussian noise failed")

    # ---- bad inputs
    bad = client.post("/api/upload", data={"image": (io.BytesIO(b"not an image at all"), "notes.txt")},
                      content_type="multipart/form-data")
    ok(bad.status_code == 400, "non-image upload returned %s" % bad.status_code)
    ok("could not be read" in bad.get_data(as_text=True), "non-image upload message unclear")

    tiny = upload(client, np.full((2, 2), 128, dtype=np.uint8), "tiny.png")
    ok(tiny.status_code == 200, "2x2 upload failed")
    tiny_id = tiny.get_json()["image_id"]
    tiny_result = client.post("/api/process", json={
        "image_id": tiny_id, "steps": [{"op": "edges", "choice": "sobel", "params": {}}],
    })
    ok(tiny_result.status_code == 200, "2x2 processing failed: %s" % tiny_result.get_data(as_text=True)[:200])

    huge = np.zeros((3000, 4000, 3), dtype=np.uint8)
    huge[:, :2000] = 200
    large = upload(client, huge, "large.png")
    ok(large.status_code == 200, "large upload failed")
    large_meta = large.get_json()["meta"]
    ok(max(large_meta["width"], large_meta["height"]) <= 800, "large image was not scaled down")
    ok(bool(large_meta["downscale_note"]), "large image did not produce a downscale note")

    missing = client.post("/api/process", json={"image_id": "nope-123", "steps": [{"op": "grayscale"}]})
    ok(missing.status_code == 400, "missing image should be a 400, got %s" % missing.status_code)

    empty_chain = client.post("/api/process", json={"image_id": image_id, "steps": []})
    ok(empty_chain.status_code == 400, "empty chain should be a 400, got %s" % empty_chain.status_code)

    print()
    if failures:
        print("FAILURES (%d of %d checks):" % (len(failures), checks))
        for item in failures:
            print("  -", item)
        return 1
    print("All %d checks passed." % checks)
    return 0


if __name__ == "__main__":
    sys.exit(main())
