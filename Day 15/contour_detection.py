"""
Day 15 - Coding Practice: Contours in OpenCV

Steps (one output image per step, saved to output_images/practice/<image>/):
  1. Read image + convert to grayscale
  2. Apply thresholding
  3. Detect contours
  4. Draw all contours
  5. Area + perimeter of each contour (printed + written on image)
  6. Bounding rectangle around each object
  7. Minimum enclosing circle around each object

Run:
  python contour_detection.py                        # all images in input_images/
  python contour_detection.py input_images/01_basic_white.png
"""
import os
import sys
import glob
import cv2
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
IN_DIR = os.path.join(BASE, "input_images")
OUT_DIR = os.path.join(BASE, "output_images", "practice")
MIN_AREA = 300  # ignore specks of noise smaller than this (px^2)


def process(path):
    name = os.path.splitext(os.path.basename(path))[0]
    out = os.path.join(OUT_DIR, name)
    os.makedirs(out, exist_ok=True)

    # 1. read + grayscale
    img = cv2.imread(path)
    if img is None:
        print(f"[skip] cannot read {path}")
        return
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    cv2.imwrite(os.path.join(out, "1_gray.png"), gray)

    # 2. threshold
    # Blur first to kill noise, then Otsu picks the threshold automatically.
    # If the background is bright, objects are darker -> invert so objects are white
    # (findContours looks for WHITE objects on a BLACK background).
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    border = np.concatenate([blur[0], blur[-1], blur[:, 0], blur[:, -1]])
    mode = cv2.THRESH_BINARY_INV if border.mean() > 127 else cv2.THRESH_BINARY
    t, thresh = cv2.threshold(blur, 0, 255, mode + cv2.THRESH_OTSU)
    cv2.imwrite(os.path.join(out, "2_threshold.png"), thresh)

    # 3. find contours (RETR_EXTERNAL = outer boundaries only)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = [c for c in contours if cv2.contourArea(c) >= MIN_AREA]

    # 4. draw all contours
    drawn = img.copy()
    cv2.drawContours(drawn, contours, -1, (0, 255, 0), 3)
    cv2.imwrite(os.path.join(out, "3_all_contours.png"), drawn)

    # 5. area + perimeter
    measured = img.copy()
    cv2.drawContours(measured, contours, -1, (0, 255, 0), 2)
    print(f"\n{name}  (Otsu threshold = {t:.0f}, objects = {len(contours)})")
    print(f"  {'#':>2}  {'area':>10}  {'perimeter':>10}")
    for i, c in enumerate(contours, 1):
        area = cv2.contourArea(c)
        peri = cv2.arcLength(c, True)
        print(f"  {i:>2}  {area:>10.0f}  {peri:>10.1f}")
        M = cv2.moments(c)
        cx, cy = int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])
        label = f"#{i} A={area:.0f} P={peri:.0f}"
        cv2.putText(measured, label, (cx - 60, cy), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(measured, label, (cx - 60, cy), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(os.path.join(out, "4_area_perimeter.png"), measured)

    # 6. bounding rectangle (upright) + rotated min-area rect for comparison
    boxed = img.copy()
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        cv2.rectangle(boxed, (x, y), (x + w, y + h), (0, 0, 255), 2)
        rot = np.int32(cv2.boxPoints(cv2.minAreaRect(c)))
        cv2.drawContours(boxed, [rot], 0, (255, 0, 255), 1)
    cv2.imwrite(os.path.join(out, "5_bounding_rect.png"), boxed)

    # 7. minimum enclosing circle
    circ = img.copy()
    for c in contours:
        (x, y), r = cv2.minEnclosingCircle(c)
        cv2.circle(circ, (int(x), int(y)), int(r), (255, 0, 0), 2)
        cv2.circle(circ, (int(x), int(y)), 3, (0, 0, 255), -1)
    cv2.imwrite(os.path.join(out, "6_min_enclosing_circle.png"), circ)


if __name__ == "__main__":
    paths = sys.argv[1:] or sorted(glob.glob(os.path.join(IN_DIR, "*.*")))
    for p in paths:
        process(p)
    print(f"\nSaved to {OUT_DIR}")
