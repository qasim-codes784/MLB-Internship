# Day 13 – Image Transformations & Image Enhancement

Geometric transformations and enhancement filters with OpenCV, plus a **Streamlit** Document Image Enhancement Tool that straightens a tilted document photo and cleans it up. The pipeline is scored with OCR on 12 document images.

## Files

| File | Purpose |
|---|---|
| `01_image_transformations.py` | Practice 1-5: translation, rotation, scaling, affine, perspective (straightens a tilted document) |
| `02_image_enhancement.py` | Practice 6-9: brightness, contrast, Gaussian / median / bilateral filters, sharpening |
| `03_document_enhancer.py` | Mini project, batch mode: runs the pipeline on every document, saves each step, builds the challenge comparisons |
| `04_evaluate.py` | Scores the pipeline: corner detection error and an OCR ablation (which step matters most) |
| `doc_pipeline.py` | The pipeline itself, shared by the scripts and the app |
| `app.py` | Streamlit app: upload a document photo, tune every step, download the result |
| `make_dataset.py` | Generates the 12 tilted document photos (see Dataset) |
| `viz.py` | Helper that saves labelled image grids |
| `dataset/documents/` | 12 input document photos |
| `dataset/sample_photos/` | 6 normal photos used for the practice scripts |
| `my_documents/` | Put your own document photos here, script 03 picks them up |
| `outputs/transformations/` | Practice 1-5 results and grids |
| `outputs/enhancement/` | Practice 6-9 results, `filter_psnr.csv`, `enhancement_metrics.csv` |
| `outputs/documents/` | For every document: detected outline, corrected, enhanced, `_steps.png`, plus `summary.csv` |
| `outputs/challenge/` | Challenge task: 5 tilted documents, original / corrected / enhanced, `challenge_all.png` |
| `outputs/evaluation/` | `corner_detection_error.csv`, `ocr_scores.csv`, `ablation_summary.csv`, `ablation.png` |

## How to Run

```
pip install -r requirements.txt
python 01_image_transformations.py
python 02_image_enhancement.py
python 03_document_enhancer.py
python 04_evaluate.py
streamlit run app.py
```

The app opens at http://localhost:8501. `04_evaluate.py` is optional: it needs `pytesseract` and the Tesseract program (on Windows, install it from the UB-Mannheim build). Without them it still prints the corner detection error. `make_dataset.py` only needs to be run again if you want to rebuild the dataset.

## Image Transformations

Every transformation moves pixels to new positions using a matrix. Affine transforms use a 2x3 matrix (`cv2.warpAffine`) and perspective transforms use a 3x3 matrix (`cv2.warpPerspective`).

| Transformation | How | Matrix / function | Real-world use |
|---|---|---|---|
| **Translation** | Shift every pixel by (tx, ty) | `[[1,0,tx],[0,1,ty]]` | Data augmentation, aligning frames, image stabilisation |
| **Rotation** | Turn around the centre by an angle | `cv2.getRotationMatrix2D` | Fixing scanned page orientation, augmentation, deskewing |
| **Scaling** | Make the image bigger or smaller | `cv2.resize` | Resizing to a model's input size (640x640 for YOLO), thumbnails |
| **Affine** | 3 point pairs; lines stay straight and parallel lines stay parallel | `cv2.getAffineTransform` | Shear correction, face alignment, augmentation |
| **Perspective** | 4 point pairs; parallel lines may meet (3D tilt) | `cv2.getPerspectiveTransform` | Document scanning, number plates, bird's-eye road view |

Notes from the practice script:

- **Rotation** with a normal `warpAffine` cuts off the corners. `rotate_bound` enlarges the canvas so nothing is lost, and `cv2.rotate` for 90 degree steps is lossless.
- **Scaling:** `INTER_AREA` is best for shrinking. Upscaling a 0.25x copy back by 4x gave PSNR 25.4 dB with nearest, 27.1 dB with linear and 27.6 dB with cubic interpolation, so cubic keeps the most detail. Resizing to 640x640 ignores the aspect ratio and stretches the image.
- **Perspective:** the 4 corners of the document are found automatically (next section) and mapped to a flat rectangle, which gives a top-down view.

## Image Enhancement

| Technique | What it does | Purpose |
|---|---|---|
| **Brightness** | `new = old + beta` (`cv2.convertScaleAbs` clips at 0 and 255) | Fix dark or over-exposed photos. Plain numpy `uint8` addition would wrap 250 + 10 round to 4 |
| **Contrast** | `new = alpha * old + beta`, histogram equalisation, CLAHE | Spread the grey levels so dark and light parts separate. CLAHE works on small tiles, so it fixes uneven photos without blowing out bright areas |
| **Gaussian blur** | Weighted average of neighbours | Smooths fine random (Gaussian) noise, but also blurs edges |
| **Median blur** | Replaces each pixel with the median of its neighbours | Removes salt-and-pepper specks completely and keeps edges |
| **Bilateral filter** | Averages only neighbours with a similar colour | Smooths flat areas while keeping edges sharp, but it is slow |
| **Sharpening** | Kernel `[[0,-1,0],[-1,5,-1],[0,-1,0]]` or unsharp mask | Boosts edges so text and details look crisp |

Noise reduction measured with PSNR against the clean photo (higher is better):

| Noise | Noisy input | Gaussian 5x5 | Median 5 | Bilateral d9 |
|---|---|---|---|---|
| Gaussian noise | 23.5 dB | 31.1 dB | 31.0 dB | **32.9 dB** |
| Salt and pepper | 16.1 dB | 25.7 dB | **33.8 dB** | 16.1 dB |

The right filter depends on the noise. Bilateral wins on fine grain but does nothing for salt-and-pepper, because a white speck has no "similar" neighbours to average with. Median is the only one that removes the specks.

## Document Image Enhancement Tool

`doc_pipeline.py` runs these steps in order:

1. **Find the page and correct the perspective.** Canny edges and an Otsu threshold are tried, the largest contour is simplified to 4 corners (`approxPolyDP`), the corners are ordered (top-left, top-right, bottom-right, bottom-left) and warped to a flat rectangle. The output size comes from the measured side lengths, so the page keeps its proportions.
2. **Convert to grayscale.**
3. **Reduce noise** with a 3x3 median filter (Gaussian, bilateral and a combination are selectable in the app).
4. **Fix brightness and contrast.** Shadow removal: dilation erases the text, a large median blur gives a map of the paper and the light, and dividing the image by this map makes the paper evenly white. Then a percentile contrast stretch makes faint grey text dark. Manual brightness (beta) and contrast (alpha) sliders and optional CLAHE are in the app.
5. **Sharpen** with an unsharp mask.

Optional scan mode turns the result into pure black and white with an adaptive threshold.

The **Streamlit app** has the photo with the detected page outline and the enhanced result side by side, a sidebar to switch every step on or off and tune it, metrics (contrast, paper brightness, output size), a panel with every intermediate step and a download button. If no page is found it shows a warning and enhances the whole image. (The task mentioned Gradio. This one uses Streamlit, as in Day 12.)

## Dataset

12 document photos in `dataset/documents/`: invoices, letters, receipts, forms, reports and lined notes. Each is tilted by a random perspective (2.6 to 15.9 degrees) and degraded in a different way: dark exposure, low light, washed-out, low contrast, a soft shadow, heavy sensor noise or salt-and-pepper specks, on wood, grey or dark desks.

The photos are generated by `make_dataset.py` (a page is rendered, warped onto a desk and degraded). I did this because the clean page and the exact corners are then known, which makes real scoring possible. The clean pages are in `dataset/clean_pages/` and the corners in `dataset/corners.json`. Real phone photos can go in `my_documents/`, and both script 03 and the app work on them the same way.

## Results

**Corner detection:** the page was found in all 12 photos. Average corner error was 2.3 px on 1200x1600 photos, and the worst corner was 5.6 px off.

**Before and after** (`outputs/documents/summary.csv`): contrast (standard deviation) went up on every image, for example 17.1 to 46.0 on the low-contrast form and 13.9 to 39.2 on the washed-out notes. The paper level (90th percentile) went from 122 to 253 on the low-light invoice and from 158 to 255 on the dark letter, so every page ends up evenly white.

**Challenge task:** the 5 most tilted documents in `outputs/challenge/` (`challenge_all.png` has all of them):

| Document | Tilt | OCR match, raw photo | OCR match, final |
|---|---|---|---|
| 11_report_tilted (with shadow) | 15.9° | 45.3 % | 100.0 % |
| 08_letter_steep | 14.8° | 61.5 % | 100.0 % |
| 10_form_lowcontrast | 10.7° | 86.7 % | 98.1 % |
| 03_receipt_skewed (with shadow) | 9.6° | 73.7 % | 100.0 % |
| 02_letter_dark | 9.3° | 83.9 % | 100.0 % |

## Which Transformation Had the Biggest Impact?

To measure document quality, `04_evaluate.py` runs Tesseract OCR on each result and compares the text with OCR of the clean page (100 % = same text). Then each step is switched off one at a time:

| Version | Average OCR match (12 docs) | Change |
|---|---|---|
| Raw photo (grayscale only) | 80.1 % | -18.3 |
| **Full pipeline** | **98.4 %** | 0 |
| No perspective correction | 70.4 % | **-28.0** |
| No brightness fix (shadow removal) | 94.4 % | -4.0 |
| No noise reduction | 95.6 % | -2.8 |
| No sharpening | 98.2 % | -0.2 |
| No contrast stretch | 99.0 % | +0.6 |
| Full pipeline + CLAHE | 98.5 % | +0.1 |

- **Perspective correction had by far the biggest impact.** Without it the score drops 28 points, even below the raw photo, because the desk around the page confuses the shadow removal and the contrast stretch, and tilted text lines are hard to read.
- **Shadow removal matters on lit and shadowed pages.** Without it, the shadowed report fell from 100 % to 78.4 % and the shadowed receipt to 86.4 %.
- **Noise reduction matters on noisy pages.** Without it, the noisy receipt fell from 98.6 % to 63.9 %, because the specks are read as dots and commas.
- **Contrast stretch and sharpening make the page look much better but barely change OCR.** Tesseract binarises the image itself, so it already copes with grey text. They are kept for human readers.
- **CLAHE was switched off by default.** On a clean white page it boosts the paper grain into a texture. In a search over the defaults it helped some images and hurt others, and median filtering without CLAHE was the most reliable combination.

## Challenges

- **Shadows broke corner detection.** On two photos the Otsu mask was cut in half by a shadow, and its bounding rectangle was bigger than the real page, so it won. Fixed by always preferring a real 4-corner outline over the rectangle guess. The corner error dropped from 72.7 px and 50.0 px to about 2 px.
- **Shadow removal hollowed out bold areas.** The chart bars turned into outlines because they were wider than the dilation kernel and got treated as shadow. Fixed by scaling the kernel with the page size.
- **Faint text stayed faint.** Division keeps the text-to-paper ratio, so light grey text on the low-contrast form stayed light and its OCR score was only 54 % at first. Adding the percentile contrast stretch fixed it.
- **Some filters hurt.** A bilateral filter with a strong setting blurred low-contrast text, and CLAHE amplified paper grain. Defaults were chosen from the OCR scores, not by eye.
- **Desk pixels on the edge.** A thin dark line remained along the page border after warping, so the result is trimmed by 0.6 %.
- **Limits:** the pipeline needs the whole page in the frame and a visible edge between page and desk. A white page on a white table, folded or curved pages, or a hand covering a corner will not be detected well.

## Key Lessons

- Translation, rotation, scaling and affine are 2x3 matrices. Perspective needs a 3x3 matrix and 4 points.
- Geometry comes first: straightening the document improved quality more than any filter.
- Choose the noise filter for the type of noise: median for specks, bilateral or Gaussian for grain.
- Measure before you tune. Some changes that look better (CLAHE, strong sharpening) do not help the next step in the pipeline.
- Good preprocessing makes a model's job (OCR here) much easier, which is why it comes before AI models in computer vision.
