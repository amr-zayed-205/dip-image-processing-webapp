# Image Processing Playground

A small web app for the Digital Image Processing course project.

You upload a photo, you pick the **result** you want ("remove noise", "detect edges", "separate
objects", ...), and the app chooses the algorithm, runs it, and shows the original and the result
side by side with a download button.

Every filter is written by hand with NumPy loops and kernels, the way the algorithms were done in
the sections. There is no OpenCV and no ready-made filter anywhere in the project.

![The app after detecting edges with Sobel](screenshots/02-sobel-edges.png)

---

## What you can ask for

| You choose | What the app runs |
|---|---|
| Convert to grayscale | `0.299 R + 0.587 G + 0.114 B` |
| Black & white | Thresholding, `T` on a slider (default 128) |
| Brighter / darker | Add a bias to every pixel, then clip to 0–255 |
| Improve contrast | Contrast stretching (percentile clip) **or** histogram equalization (CDF lookup table) |
| Fix dark / bright image | Gamma correction, `s = 255 (r/255)^gamma` |
| Remove noise | Median filter **or** average filter, 3×3 to 9×9 |
| Blur / smooth | Average filter, Gaussian filter, or Butterworth low pass in the frequency domain |
| Detect edges | Sobel (`sqrt(Gx² + Gy²)`) **or** Laplacian (8-neighbour kernel) |
| Sharpen | Butterworth high-pass sharpening: `img + gain × (img − lowpass)` |
| Frequency filters | Ideal / Gaussian / Butterworth, low pass and high pass |
| Separate objects | Edge-based segmentation (Sobel → Otsu threshold → dilation → hole filling) **or** KNN colour segmentation (k colour centres) |

RGB and grayscale uploads both work. When a result only makes sense on grey levels (thresholding,
edges, segmentation), the app converts the photo to grayscale automatically and says so under the
result.

## The bonus items

- **Sliders** for the threshold, gamma, brightness, filter size, cut-off `D0`, Butterworth order,
  sharpening strength, number of colour groups and edge threshold. Only the sliders that matter for
  the chosen result are shown.
- **Add noise** button (salt & pepper or Gaussian, with an amount slider), so the median filter has
  something to remove.
- **Chaining**: press *Apply* for a single result, or *Add to chain* to stack filters. Each step runs
  on the output of the one before it, the chain is shown as chips, and any step can be removed.

![Three filters chained](screenshots/04-chain.png)

## Project structure

```
dip-image-processing-webapp/
|-- app.py                     # Flask server: upload, process, download
|-- image_processing/
|   |-- utils.py               # shared helpers: gray conversion, convolution, padding, scaling
|   |-- point_ops.py           # grayscale, threshold, brightness, contrast, equalization, gamma
|   |-- spatial_filters.py     # median, average, Gaussian, Sobel, Laplacian, unsharp mask
|   |-- frequency_filters.py   # ideal / Gaussian / Butterworth low and high pass (FFT)
|   |-- segmentation.py        # Otsu, dilation, hole filling, edge-based and KNN segmentation
|   |-- noise.py               # salt & pepper and Gaussian noise
|   `-- operations.py          # the 11 goals from the assignment -> the functions above
|-- templates/index.html       # the page
|-- static/style.css           # its styling
|-- static/app.js              # upload, sliders, chaining, result panel
|-- samples/                   # two sample images (colour and grayscale)
|-- tools/
|   |-- check_algorithms.py    # runs every algorithm on both images and checks the output
|   |-- verify_app.py          # end-to-end test of the HTTP routes
|   `-- screenshot_demo.py     # drives the app in a browser and saves the screenshots
|-- screenshots/
|-- requirements.txt
`-- README.md
```

## Install and run

You need Python 3.9 or newer.

```bash
# 1. go into the project folder
cd dip-image-processing-webapp

# 2. (recommended) create a virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

# 3. install the three libraries
pip install -r requirements.txt

# 4. start the app
python app.py
```

Open <http://localhost:5000> in the browser. To use another port:

```bash
# Windows (PowerShell)
$env:PORT=8000; python app.py
# macOS / Linux
PORT=8000 python app.py
```

No sample image on hand? Use the two links under the upload box: a colour sample and a grayscale
sample.

## How the page is used

1. Upload a JPG or PNG (or click one of the samples).
2. Pick the result you want from the 11 cards.
3. If the result has more than one algorithm, choose it with the pills (for example *Sobel* or
   *Laplacian*), and move the sliders if you want to change a value.
4. Press **Apply** to see the result, or **Add to chain** to keep stacking filters.
5. Press **Download result** to save the PNG.

## Notes about the implementation

- **Hand-written filters.** Every kernel and every window operation is written out in
  `image_processing/`. `convolve2d()` does the multiply-and-add over the padded image, the median
  filter builds each window with NumPy and takes the median, and the frequency filters build the
  transfer function `H(u, v)` themselves before multiplying the FFT. No `cv2.medianBlur`,
  `cv2.Sobel`, `scipy.ndimage` or `skimage` anywhere.
- **Large images.** Uploads larger than 800 px on the long side are scaled down with Lanczos before
  processing, and the page says so under the result. That keeps the median filter and the flood
  fill fast enough for the lab laptop.
- **Odd inputs.** A non-image file gets a clear message, a 2×2 image and a flat one-colour image are
  processed without crashing, and transparent PNGs are flattened onto white.
- **Segmentation speed.** The edge-based mask is computed on a copy of at most 520 px and then scaled
  back up, because the hole-filling flood fill visits every pixel in Python.
- **The 11 goals.** The options table in the assignment has 11 rows; every row is implemented.

## Tests

Both scripts run without a browser and print what they checked:

```bash
python tools/check_algorithms.py   # every algorithm on a colour and a grayscale image, plus tiny inputs
python tools/verify_app.py         # uploads, all 11 goals, download, noise, chaining, bad input
```

`tools/check_algorithms.py` covers 44 algorithm/choice combinations on two images plus 72 tiny and
odd input cases. `tools/verify_app.py` drives the real HTTP routes (200 checks).

## Requirements

```
flask>=3.0
numpy>=1.26
pillow>=10.0
```

Tested with Python 3.10, Flask 3.1, NumPy 2.2 and Pillow 12 on Linux, and it uses nothing outside the
standard library besides those three packages.
