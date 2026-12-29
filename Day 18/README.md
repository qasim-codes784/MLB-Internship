# Day 18 · Image Feature Matching System

Compare two images in Streamlit. The app locates distinctive points, connects likely correspondences and displays separate counts for each image and for accepted matches.

![Motorcycle stereo pair with the 50 closest accepted matches](results/01_motorcycle/matches.jpg)

## Run on Windows

Extract the ZIP. Open the folder that contains **app.py** and **requirements.txt**. Type `powershell` into the File Explorer address bar and press Enter. This opens the terminal in the correct folder even if Windows created another folder during extraction.

Run these commands once using PowerShell with Conda enabled.

```powershell
conda create -n day18 python=3.12 -y
conda activate day18
python -m pip install -r requirements.txt
if ($LASTEXITCODE -eq 0) { python -m streamlit run app.py }
```

For later runs, open PowerShell in the same folder and run

```powershell
conda activate day18
python -m streamlit run app.py
```

Open [localhost:8501](http://localhost:8501) or the URL printed by Streamlit. Press Ctrl+C to stop. No OCR models or GPU are needed. The app runs locally and does not publish uploads.

1. Start with **Motorcycle**. Switch between Matches, ORB keypoints, Harris corners and Originals.
2. Select **Upload images** to compare two overlapping views. Use PNG, JPG or WebP up to 12 MB and 24 megapixels each. Analysis runs automatically. The long side is capped at 1,000 pixels.
3. Lower the distance ratio to reject ambiguous matches. The display slider limits drawn lines while keeping the full match count. Download the drawing as PNG.

## How detection works

An image feature is a recognizable local pattern such as a window corner, letter or textured patch. A keypoint records its location and may include size and orientation. A descriptor encodes the surrounding pattern so it can be compared with another patch.

| Method | How it works | When to use it |
| --- | --- | --- |
| Harris corner detection | Measures how much intensity changes when a small window shifts in two directions. A corner changes strongly in both. | Find corners for tracking or alignment at a similar scale. Harris alone provides no descriptor. |
| SIFT (Scale-Invariant Feature Transform) | Finds extrema across scales and describes local gradient orientations. | Useful for substantial scale or viewpoint changes when extra computation is acceptable. Compare standard SIFT descriptors by Euclidean distance. |
| ORB (Oriented FAST and Rotated BRIEF) | Finds FAST points across a scale pyramid, ranks them by Harris response by default, estimates orientation and computes binary intensity comparisons. | Fast CPU matching for related views and moderate rotations. Very smooth areas, heavy blur and repeated patterns remain difficult. |

This project implements Harris and ORB. SIFT is included in the conceptual comparison. Harris uses a 2-pixel block, Sobel aperture 3 and k = 0.04. A 1% relative threshold and 7 × 7 local maximum filter isolate peaks. Each connected peak gets one point. ORB targets up to 1,200 features per image. Images under 64 pixels on the shorter side skip ORB.

## Matching and filtering

Brute force compares each ORB descriptor against every candidate in the other image. Hamming distance counts differing bits. K-nearest neighbors (KNN) returns the two closest candidates here. A match passes if the best distance is below 0.75 times the second-best distance. The same test must pass in reverse, with both points selecting each other. These mutual matches are sorted by distance.

For example, distances 20 and 40 pass the first test because 20 < 30. Distances 35 and 40 fail. Match counts alone cannot prove that two images show the same scene. Image stitching, object recognition, alignment, augmented reality and visual localization often need a further geometric check such as RANSAC.

## Practice and results

Run `python practice.py` to regenerate [summary.csv](results/summary.csv) and 50 JPEGs under [results](results). Each folder includes Harris and ORB overlays for both inputs plus up to 50 match lines. [features.py](features.py) contains the shared detection and matching functions. [app.py](app.py) provides the interactive controls.

| Pair | Change | ORB A | ORB B | Good | Within 5 px / checked |
| --- | --- | ---: | ---: | ---: | ---: |
| Motorcycle | Stereo cameras | 1200 | 1200 | 245 | 194 / 202 |
| Coffee | Rotation | 1150 | 1144 | 585 | 581 / 585 |
| Camera | Zoom | 1200 | 1200 | 299 | 299 / 299 |
| Cat | Lower light and contrast | 965 | 187 | 170 | 170 / 170 |
| Rocket | Perspective | 829 | 903 | 193 | 192 / 193 |
| Astronaut | Rotation and scale | 1200 | 1200 | 536 | 534 / 536 |
| Coins | Blur | 1166 | 563 | 372 | 372 / 372 |
| Brick | Horizontal shift | 1200 | 1200 | 339 | 324 / 339 |
| Grass | Rotation and zoom | 1200 | 1200 | 416 | 410 / 416 |
| Text | Middle covered | 517 | 279 | 185 | 185 / 185 |

**Harris vs ORB.** Across 20 images, the median Harris detection time including peak filtering was 4.25 ms. ORB detection took 3.51 ms. Each image used one warm-up and nine timed runs with one OpenCV thread. The summary reports per-image medians. Timings exclude descriptor computation, matching, drawing and file access. Hardware and settings affect these results.

Harris found 290 corners on the sharp coin image and 83 after blur. ORB dropped from 1,166 to 563. On grass, Harris returned 3,262 points while ORB reached its 1,200 target. The detectors use different thresholds and limits, so a larger count alone does not establish quality. ORB also supplies descriptors for matching.

**Location check.** Of 3,340 accepted matches, 3,297 had a known target location and 3,261 landed within five pixels. For nine controlled pairs the reference is the transformation matrix in [manifest.json](pairs/manifest.json). For the stereo pair the expected point is (x − disparity, y), using the nearest source pixel. The reference map lacked valid depth for 43 matches. The location test is for evaluation only. Real photos may give different results.

## Dataset credits

All 20 inputs are included. Pair 1 uses two real views from the [Middlebury 2014 stereo benchmark](https://vision.middlebury.edu/stereo/data/scenes2014/) via scikit-image. Credit to D. Scharstein et al., *High-resolution stereo datasets with subpixel-accurate ground truth*, GCPR 2014. Pairs 2–10 each use a different [scikit-image sample](https://scikit-image.org/docs/stable/api/skimage.data.html) and a programmatically transformed second view.

Coffee by Rachel Michetti, camera by Lav Varshney, Chelsea by Stefan van der Walt, brick from CC0Textures and grass by linolafett are CC0. The rocket is from SpaceX, astronaut from NASA, coins from the Brooklyn Museum and text from Wikimedia Commons (Corner.png). See the linked sample documentation for individual sources.

Optional dataset regeneration overwrites the input pairs. Install `python -m pip install scikit-image==0.26.0`, then run `python make_pairs.py`. The app and practice script use the bundled files directly.
