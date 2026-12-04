# Day 12 – OpenCV Fundamentals & Image Processing Toolkit

Foundations of Computer Vision: how images are stored in OpenCV and how to manipulate them. Includes 8 practice programs, a menu-driven toolkit, a Streamlit web app, and a 5-image challenge run.

## Folder structure

```
Day-12/
├── practice/                 # Coding practice programs (1 file per task)
│   ├── _common.py            # shared paths, MY_NAME, safe show()
│   ├── p01_read_info.py      # dimensions, channels, file size
│   ├── p02_grayscale.py
│   ├── p03_resize.py
│   ├── p04_crop.py
│   ├── p05_rotate.py         # 90 / 180 / 270 (+45 bonus)
│   ├── p06_flip.py
│   ├── p07_draw_text.py      # rectangle, circle, line, polygon, name + date
│   ├── p08_bonus.py          # brightness/contrast, BGR vs RGB, side-by-side
│   └── run_all.py            # runs everything, no windows
├── toolkit/
│   ├── image_ops.py          # ALL reusable operations (single source of truth)
│   ├── toolkit_cli.py        # menu-driven app (with undo / reset)
│   ├── streamlit_app.py      # web UI: upload → operate → preview → download
│   └── challenge.py          # applies every operation to all 5 images
├── sample_images/            # landscape(_2), person(_2), vehicle(_2), object, document
├── output/                   # practice outputs (+ output/toolkit, output/streamlit)
├── challenge_results/<image>/ # 16 outputs per image + contact_sheet.jpg
├── requirements.txt
└── README.md
```

## Setup & run

```bash
pip install -r requirements.txt

python practice/run_all.py                 # all practice programs (or run each p0X file alone)
python practice/p01_read_info.py my.jpg    # any script accepts an image path
python toolkit/toolkit_cli.py              # menu app
streamlit run toolkit/streamlit_app.py     # web app → http://localhost:8501
python toolkit/challenge.py "Your Name"    # challenge task
```

Set your name in `practice/_common.py` (`MY_NAME`). Set `NO_SHOW=1` to skip OpenCV windows.

## Features

**Toolkit (CLI + Streamlit):** load, info, grayscale, resize (exact / keep ratio / scale), rotate (any angle; 90/180/270 lossless), flip (H / V / both), crop (presets or custom), draw shapes (custom color + thickness), add text, brightness/contrast, BGR vs RGB demo, side-by-side comparison, save. The CLI also stacks operations with **undo** and **reset**.

All logic lives in `image_ops.py`; the CLI, Streamlit app, practice scripts and challenge only call it. Each function returns a new image and never modifies its input.

## BGR vs RGB

An image is a NumPy array of shape `(height, width, channels)`. The usual convention is **RGB**: channel 0 = Red, 1 = Green, 2 = Blue. OpenCV stores pixels as **BGR**, so channel 0 is Blue. This dates back to early camera and Windows bitmap formats that used BGR byte order, and OpenCV kept it.

The pixel values are the same; only the order differs. Problems start when you pass an OpenCV image to a library that expects RGB, like matplotlib, PIL or Streamlit. Red and blue get swapped, so a red car shows up blue and skin looks bluish. Run `p08_bonus.py` or see `08_bgr_vs_rgb.jpg` for an example.

```python
rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)   # or bgr[:, :, ::-1]
```

Colors in OpenCV drawing functions are also BGR: `(0, 0, 255)` is **red**.

## Grayscale images & why they're used

A grayscale image has **one channel** (shape `(H, W)`). Each pixel holds a single intensity from 0 (black) to 255 (white). OpenCV computes it as a weighted sum:

`Gray = 0.299·R + 0.587·G + 0.114·B`

Green gets the largest weight because the human eye is most sensitive to green.

Reasons to use grayscale:
- **3x less data**: faster processing and less memory.
- Many algorithms only need **intensity** and **structure**, not color. Examples: edge detection (Canny), thresholding, contours, feature detectors (SIFT/ORB), Haar face detection and OCR on documents.
- It **removes color variation** caused by lighting, which makes shapes and texture easier to analyze.
- Many classic CV pipelines expect single-channel input.

## OpenCV functions used

| Function | Purpose |
|---|---|
| `cv2.imread`, `cv2.imwrite` | read / save images |
| `cv2.imshow`, `cv2.waitKey`, `cv2.destroyAllWindows` | display windows |
| `img.shape`, `img.dtype`, `img.nbytes` | properties (H, W, C) |
| `cv2.cvtColor` (`BGR2GRAY`, `BGR2RGB`, `RGB2BGR`, `GRAY2BGR`) | color conversion |
| `cv2.resize` (`INTER_AREA`, `INTER_CUBIC`) | resizing |
| NumPy slicing `img[y1:y2, x1:x2]` | cropping |
| `cv2.rotate`, `cv2.getRotationMatrix2D`, `cv2.warpAffine` | rotation |
| `cv2.flip` | flipping |
| `cv2.rectangle`, `cv2.circle`, `cv2.line`, `cv2.polylines`, `cv2.fillPoly`, `cv2.ellipse` | drawing |
| `cv2.putText`, `cv2.getTextSize` | text |
| `cv2.convertScaleAbs` | brightness / contrast |
| `cv2.copyMakeBorder`, `np.hstack`, `np.vstack` | comparisons / contact sheets |

## Challenges faced & solutions

1. **`imread` fails silently.** It returns `None` instead of raising an error, and the crash only shows up later as `'NoneType' has no attribute 'shape'`. Fix: `load_image()` checks for `None` and raises a clear `FileNotFoundError`.
2. **Streamlit shows images as RGB, OpenCV uses BGR.** Without care, red and blue come out swapped. Fix: decode uploads with `cv2.imdecode` (gives BGR) and display with `st.image(..., channels="BGR")`.
3. **Drawing on grayscale images.** A 2-D image can't hold a color, so colored shapes showed up gray. Fix: `ensure_bgr()` converts the image back to 3 channels before drawing.
4. **Rotating by angles other than 90° cut off the corners.** Fix: compute a larger canvas from `|cos|` and `|sin|` and shift the rotation matrix to its center. 90/180/270 use `cv2.rotate`, which loses no data.
5. **Resizing stretched images.** Fix: when only width or only height is given, calculate the other side to keep the aspect ratio. Use `INTER_AREA` for shrinking (less aliasing) and `INTER_CUBIC` for enlarging.
6. **Crops outside the image** returned empty arrays. Fix: clamp the coordinates to the image size and raise an error if the region ends up empty.
7. **Text overflowed small images.** Fix: start the font scale from the image width and shrink it with `cv2.getTextSize` until the text fits. Add a dark background box so the text stays readable on any image.
8. **Drawing changed the original image.** NumPy arrays are passed by reference, so editing one edited the other. Fix: every function works on `.copy()`.
9. **Large photos (2400 px+) made outputs heavy and windows bigger than the screen.** Fix: downscaled the samples to 1600 px, and the CLI preview caps the height at 600 px.
10. **No display on servers** (`cv2.imshow` crashes). Fix: `NO_SHOW=1` skips windows, and display errors are caught.

## Challenge results

`challenge_results/<image>/` has one folder per sample image (all 5 required categories plus 3 extras). Each contains 16 numbered outputs: original, grayscale, 2 resizes, 3 rotations, 2 flips, 2 crops, shapes, text, brightness/contrast, BGR vs RGB, and side-by-side. Each folder also has a `contact_sheet.jpg` grid of all 16.

| Category | File(s) | Source |
|---|---|---|
| Landscape | `landscape.jpg`, `landscape_2.jpg` | Unsplash: Bailey Zindel, Jonny Gios |
| Person | `person.jpg`, `person_2.jpg` | Unsplash: Vicky Hladynets, Jennifer Marquez |
| Vehicle | `vehicle.jpg`, `vehicle_2.jpg` | Unsplash: Joey Banks, Cody Chew |
| Object | `object.jpg` (dog holding a tulip) | Unsplash: Richard Brutyo |
| Document | `document.jpg` | generated with `sample_images/generate_samples.py` |

Photos were downscaled to a maximum side of 1600 px to keep the repo small. `challenge.py` processes every image in `sample_images/`, so to add more, drop them in and rerun it.

## Demo video

📹 `demo.mp4` / link: _add here_ (3–5 min: CLI walkthrough → Streamlit app → challenge results)
