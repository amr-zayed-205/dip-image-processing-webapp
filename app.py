"""Image Processing Playground - a small Flask web app for the DIP course project.

The user uploads a photo and picks the result they want; this file decides
which of the hand-written algorithms in image_processing/ runs, keeps the
original and the result side by side, and serves the result as a download.

Run it with:  python app.py     (then open http://localhost:5000)
"""

import base64
import io
import os
import tempfile
import time
import uuid
from pathlib import Path

import numpy as np
from flask import Flask, abort, jsonify, render_template, request, send_file
from PIL import Image, UnidentifiedImageError

from image_processing import operations
from image_processing.utils import MAX_SIZE, to_gray

APP_DIR = Path(__file__).resolve().parent
STORE = Path(tempfile.mkdtemp(prefix="dip_playground_"))
SAMPLES = APP_DIR / "samples"
MAX_CHAIN = 10

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024  # 25 MB upload limit


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _error(message, status=400):
    return jsonify({"error": message}), status


def _store_image(array, tag="img"):
    """Save an image array as a PNG in the temp store and return its id."""
    image_id = "%s-%s" % (tag, uuid.uuid4().hex[:12])
    Image.fromarray(array).save(STORE / (image_id + ".png"), format="PNG")
    return image_id


def _load_image(image_id):
    path = STORE / (image_id + ".png")
    if not path.exists():
        raise FileNotFoundError("That image is no longer loaded, please upload it again.")
    with Image.open(path) as pil:
        mode = "L" if pil.mode == "L" else "RGB"
        return np.array(pil.convert(mode))


def _preview(array):
    """PNG data URL used for the <img> tags on the page."""
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _clean_store(max_age_seconds=3 * 60 * 60):
    """Delete files older than a few hours so the temp folder does not grow forever."""
    now = time.time()
    for path in STORE.glob("*.png"):
        try:
            if now - path.stat().st_mtime > max_age_seconds:
                path.unlink()
        except OSError:
            pass


def _read_upload(file_storage):
    """Turn an uploaded file into a uint8 array plus a note about what happened."""
    try:
        pil = Image.open(io.BytesIO(file_storage.read()))
        pil.load()
    except (UnidentifiedImageError, OSError):
        raise ValueError("That file could not be read as an image. Please upload a JPG or PNG file.")

    if getattr(pil, "is_animated", False):
        pil.seek(0)

    if pil.mode in ("RGBA", "LA", "P"):
        # flatten transparency onto white so the result is a normal photo
        pil = pil.convert("RGBA")
        background = Image.new("RGBA", pil.size, (255, 255, 255, 255))
        pil = Image.alpha_composite(background, pil).convert("RGB")
    elif pil.mode == "L":
        pass
    elif pil.mode != "RGB":
        pil = pil.convert("RGB")

    original_width, original_height = pil.size
    if min(original_width, original_height) < 1:
        raise ValueError("That image has no pixels in it.")

    note = None
    if max(pil.size) > MAX_SIZE:
        scale = MAX_SIZE / float(max(pil.size))
        new_size = (max(1, int(round(pil.size[0] * scale))), max(1, int(round(pil.size[1] * scale))))
        pil = pil.resize(new_size, Image.LANCZOS)
        note = "Your %dx%d image was scaled down to %dx%d so processing stays fast." % (
            original_width, original_height, pil.size[0], pil.size[1],
        )

    return np.array(pil), {
        "width": pil.size[0],
        "height": pil.size[1],
        "original_width": original_width,
        "original_height": original_height,
        "is_gray": pil.mode == "L",
        "downscale_note": note,
    }


# --------------------------------------------------------------------------
# routes
# --------------------------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html", max_size=MAX_SIZE)


@app.route("/api/options")
def api_options():
    return jsonify({"options": operations.OPTIONS, "params": operations.PARAMS, "max_size": MAX_SIZE})


@app.route("/api/upload", methods=["POST"])
def api_upload():
    _clean_store()
    file = request.files.get("image")
    if file is None or not file.filename:
        return _error("Choose an image file first.")
    try:
        array, meta = _read_upload(file)
    except ValueError as exc:
        return _error(str(exc))

    image_id = _store_image(array)
    return jsonify({
        "image_id": image_id,
        "preview": _preview(array),
        "meta": meta,
        "name": file.filename,
    })


@app.route("/api/noise", methods=["POST"])
def api_noise():
    payload = request.get_json(silent=True) or {}
    image_id = payload.get("image_id")
    if not image_id:
        return _error("Upload an image first.")
    try:
        array = _load_image(image_id)
    except FileNotFoundError as exc:
        return _error(str(exc))

    kind = payload.get("kind", "salt_pepper")
    amount = float(payload.get("amount", 5)) / 100.0
    amount = min(max(amount, 0.005), 0.5)
    sigma = float(payload.get("sigma", 20))

    noisy, note = operations.add_noise(array, kind, amount, sigma)
    noisy_id = _store_image(noisy, tag="noisy")
    return jsonify({"image_id": noisy_id, "preview": _preview(noisy), "note": note,
                    "meta": {"width": noisy.shape[1], "height": noisy.shape[0],
                             "is_gray": noisy.ndim == 2}})


@app.route("/api/process", methods=["POST"])
def api_process():
    payload = request.get_json(silent=True) or {}
    image_id = payload.get("image_id")
    steps = payload.get("steps") or []
    if not image_id:
        return _error("Upload an image first.")
    if not steps:
        return _error("Pick a result to produce first.")
    if len(steps) > MAX_CHAIN:
        return _error("You can chain up to %d filters." % MAX_CHAIN)

    try:
        array = _load_image(image_id)
    except FileNotFoundError as exc:
        return _error(str(exc))

    input_was_color = array.ndim == 3
    descriptions = []
    started = time.time()
    try:
        for step in steps:
            array, description = operations.apply_operation(
                array, step.get("op"), step.get("choice"), step.get("params") or {}
            )
            descriptions.append(description)
    except (ValueError, KeyError) as exc:
        return _error("Could not run that filter: %s" % exc)
    elapsed_ms = int((time.time() - started) * 1000)

    result_id = _store_image(array)
    converted = input_was_color and array.ndim == 2
    return jsonify({
        "result_id": result_id,
        "preview": _preview(array),
        "steps": descriptions,
        "elapsed_ms": elapsed_ms,
        "converted_to_gray": converted,
        "meta": {"width": array.shape[1], "height": array.shape[0], "is_gray": array.ndim == 2},
        "download_url": "/download/%s" % result_id,
    })


@app.route("/download/<image_id>")
def download(image_id):
    path = STORE / (image_id + ".png")
    if not path.exists():
        abort(404)
    name = request.args.get("name") or ("result-%s.png" % image_id)
    name = "".join(ch for ch in name if ch.isalnum() or ch in "-_. ")[:80] or "result.png"
    return send_file(path, mimetype="image/png", as_attachment=True, download_name=name)


@app.route("/sample/<name>")
def sample(name):
    """Small built-in samples so the page can be tried without a photo."""
    allowed = {path.stem: path for path in SAMPLES.glob("*.png")}
    if name not in allowed:
        abort(404)
    return send_file(allowed[name], mimetype="image/png")


@app.errorhandler(413)
def too_large(_):
    return _error("That file is too large. The limit is 25 MB.", 413)


@app.errorhandler(404)
def not_found(_):
    return _error("Not found.", 404)


@app.errorhandler(500)
def server_error(_):
    return _error("Something went wrong on the server. Check the terminal for the traceback.", 500)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print("Image Processing Playground running on http://localhost:%d" % port)
    app.run(host="127.0.0.1", port=port, debug=False)
