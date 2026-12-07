# Day 15 – Contours & Shape Detection (OpenCV + Streamlit)

Find objects in an image with **contours**, measure them (area, perimeter, bounding box, enclosing circle), and classify them as **Circle, Square, Rectangle, Triangle, Pentagon, Hexagon, Octagon, Polygon** — wrapped in a **Streamlit** app.

## Folder structure

```
Day-15/
├── app.py                  # Mini project – Streamlit Shape Detection System
├── contour_detection.py    # Coding practice – contours step by step
├── shape_detection.py      # Shape detection logic + Challenge Task batch runner
├── make_dataset.py         # Generates the 12-image dataset
├── requirements.txt
├── input_images/           # 12 input images
└── output_images/
    ├── <image_name>/       # Challenge Task output, one folder per image
    │   ├── 1_original.png
    │   ├── 2_contours.png
    │   └── 3_shapes.png    # final result with labels, area, perimeter
    └── practice/<image_name>/
        ├── 1_gray.png  2_threshold.png  3_all_contours.png
        └── 4_area_perimeter.png  5_bounding_rect.png  6_min_enclosing_circle.png
```

## How to run

```bash
pip install -r requirements.txt

python make_dataset.py         # (optional) rebuild input_images/
python contour_detection.py    # coding practice outputs -> output_images/practice/
python shape_detection.py      # challenge task outputs  -> output_images/<image>/
streamlit run app.py           # the app, opens at http://localhost:8501
```

Both scripts also accept specific files: `python shape_detection.py my_photo.jpg`

### Using the app
1. Sidebar → **Upload** your own image or choose one from the **Sample dataset**.
2. Tune **ε (approximation)** and **min object area** if needed.
3. See the labeled result, the pipeline steps (grayscale → mask → contours), a count per shape, and a measurements table.
4. Download the labeled image, contour image, or a CSV of measurements.

---

## What are contours?

A **contour** is a curve joining all the continuous boundary points of an object that share the same color or intensity. In OpenCV it's stored as a NumPy array of `(x, y)` points tracing the outline of a white region in a binary image. Once you have an object's outline you can measure it, simplify it into a polygon, and figure out what shape it is.

| Concept | OpenCV function | What it gives |
|---|---|---|
| Find contours | `cv2.findContours(binary, mode, method)` | List of outlines |
| Draw contours | `cv2.drawContours(img, contours, -1, color, thickness)` | Outlines drawn on the image |
| Area | `cv2.contourArea(c)` | Pixels enclosed (px²) |
| Perimeter | `cv2.arcLength(c, True)` | Outline length (px) |
| Bounding rectangle | `cv2.boundingRect(c)` | Upright box `x, y, w, h` |
| Rotated rectangle | `cv2.minAreaRect(c)` | Tightest box, any angle |
| Min enclosing circle | `cv2.minEnclosingCircle(c)` | Center + radius |
| Polygon approximation | `cv2.approxPolyDP(c, ε, True)` | Simplified outline → vertex count |

- `RETR_EXTERNAL` keeps only the outer outline of each object (ignores holes), which is what we want for counting shapes.
- `CHAIN_APPROX_SIMPLE` stores only the corner points of straight segments, saving memory.

## How contour detection works (pipeline)

1. **Read** the image (BGR).
2. **Grayscale** – `cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)`.
3. **Blur** – `GaussianBlur` removes noise so it doesn't turn into tiny fake contours.
4. **Threshold** – turn the image into black & white. `findContours` looks for **white objects on a black background**, so if the background is bright the threshold is inverted (`THRESH_BINARY_INV`). **Otsu** picks the threshold value automatically.
5. **Find contours** – `cv2.findContours(...)`.
6. **Filter** – drop contours with a tiny area (noise).
7. **Measure & draw** – area, perimeter, bounding rect, enclosing circle.

In the final detector (`shape_detection.py`) step 4 is upgraded: instead of grayscale brightness, every pixel's **color distance from the background color** (median of the border pixels, in LAB color space) is thresholded with Otsu, followed by morphological open/close. This works on dark, colored, gradient and noisy backgrounds where plain grayscale thresholding fails.

## How shapes are classified

For each contour: `approx = cv2.approxPolyDP(c, 0.02 * perimeter, True)` → count the vertices.

| Vertices / rule | Shape |
|---|---|
| 3 | **Triangle** |
| 4, aspect ratio ≤ 1.10 | **Square** |
| 4, aspect ratio > 1.10 | **Rectangle** |
| 4, but fills < 85% of its box | Quadrilateral (rhombus, kite, trapezium) |
| 5 | **Pentagon** |
| 6 | **Hexagon** |
| 8 and polygon matches the contour | **Octagon** |
| circularity `4πA/P²` > 0.88 (fitted ellipse axis ratio ≤ 1.2) | **Circle** |
| round but stretched | Ellipse |
| anything else | **Polygon** |

Aspect ratio uses `minAreaRect`, not `boundingRect`, so a **rotated square is still a square**.

## Results (Challenge Task – 12 images)

| # | Image | What it tests | Shapes found |
|---|---|---|---|
| 1 | 01_basic_white | One of each, white bg | Circle, Rectangle, Square, Triangle, Pentagon |
| 2 | 02_dark_background | Dark bg (no inversion needed) | Circle, Triangle, Square, Hexagon, Rectangle |
| 3 | 03_colored_background | Blue bg | Square, Circle, Triangle, Rectangle |
| 4 | 04_rotated_shapes | Rotation | Square, Rectangle, Triangle, Pentagon |
| 5 | 05_circles_sizes | 7 circles, sizes 35–120 px radius | 7 × Circle |
| 6 | 06_squares_vs_rectangles | Square vs rectangle | 3 × Square, 3 × Rectangle |
| 7 | 07_triangles | Equilateral, right, scalene, inverted | 5 × Triangle |
| 8 | 08_polygons | 5, 6, 8 sides | 2 × Pentagon, 2 × Hexagon, Octagon |
| 9 | 09_gradient_background | Uneven background | Circle, Square, Triangle, Rectangle, Hexagon |
| 10 | 10_noisy_photo_like | Noise + blur + uneven light | Circle, Rectangle, Triangle, Square |
| 11 | 11_hollow_outlines | Outline-only shapes | Circle, Rectangle, Square, Triangle, Hexagon |
| 12 | 12_small_mixed | Small image, tiny shapes | 2 × Circle, Rectangle, Triangle, 2 × Square |

**61 / 61 shapes classified correctly.**

## Challenges faced

- **Background color.** Grayscale thresholding broke when a shape and the background had similar brightness (e.g. yellow circle on a light background). Fixed by thresholding color distance from the background in LAB space.
- **Dark vs light background.** `findContours` needs white objects on black. Fixed by sampling the image border and inverting the threshold when the background is bright.
- **Gradient / uneven lighting.** One global background color didn't fit; built a per-column background model from the top and bottom border rows.
- **Noise.** Noisy images created dozens of tiny contours. Gaussian blur + morphological opening + a minimum-area filter removed them.
- **Circle vs octagon.** A circle simplified by `approxPolyDP` also gives ~8 vertices, and a regular octagon is very round (circularity ≈ 0.95). Fixed by checking how well the simplified polygon covers the original contour: ~1.0 for a real octagon, lower for a circle.
- **Rotated squares.** `boundingRect` of a 30°-rotated square isn't square-shaped. Using `minAreaRect` fixed it.
- **Hollow shapes.** `RETR_EXTERNAL` takes only the outer border, so outline-only shapes are still detected once rather than twice (inner + outer edge).
- **Choosing ε.** Too small → noisy outlines get extra vertices; too large → pentagons collapse into squares. 2% of the perimeter worked best, and it's a slider in the app.

## Where shape detection is used

- **Manufacturing QC** – checking that parts, holes and cut-outs have the right shape and size.
- **Robotics / sorting** – picking and sorting objects on a conveyor by shape.
- **Traffic sign recognition** – triangles (warning), octagons (stop), circles (regulatory).
- **Document scanning** – finding the 4-corner page outline to crop and straighten it.
- **Medical imaging** – measuring cells, tumors and other regions by area and perimeter.
- **OMR / forms** – detecting filled bubbles and boxes on answer sheets.
- **AR & games** – detecting markers and shapes drawn on paper.

## Screen recording

📹 `Day-15-demo.mp4` (3–5 min): runs both scripts, then walks through the Streamlit app with an uploaded image and the sample dataset.
