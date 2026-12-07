"""
Day 15 - Shape Detection (core logic + Challenge Task batch runner)

detect_shapes(img) -> (contour_img, labeled_img, results)
  Detects Circle, Ellipse, Square, Rectangle, Triangle, Pentagon, Hexagon,
  Quadrilateral and Polygon, with area and perimeter for each.

Run (Challenge Task - saves original / contours / final for every image):
  python shape_detection.py                  # all images in input_images/
  python shape_detection.py some_image.jpg
Output: output_images/<image_name>/{1_original, 2_contours, 3_shapes}.png
"""
import os
import sys
import glob
import cv2
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
IN_DIR = os.path.join(BASE, "input_images")
OUT_DIR = os.path.join(BASE, "output_images")

COLORS = {  # BGR per shape type
    "Circle": (0, 0, 255), "Ellipse": (0, 120, 255), "Square": (255, 0, 0),
    "Rectangle": (255, 140, 0), "Triangle": (0, 180, 0), "Pentagon": (180, 0, 180),
    "Hexagon": (0, 200, 200), "Octagon": (120, 60, 0), "Quadrilateral": (128, 0, 128), "Polygon": (90, 90, 90),
}


# ---------------------------------------------------------------- segmentation
def make_mask(img):
    """
    Foreground mask that works on any background color.
    Background color = median of the border pixels (in LAB, closer to human
    color perception). Each pixel's distance from that color is thresholded
    with Otsu -> shapes become white, background black. Plain grayscale
    thresholding fails when a shape and the background have similar brightness
    (e.g. yellow on light blue); color distance doesn't.
    """
    blur = cv2.GaussianBlur(img, (5, 5), 0)
    lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB).astype(np.float32)

    border = np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])
    bg = np.median(border, axis=0)
    dist = np.linalg.norm(lab - bg, axis=2)

    # remove slow illumination changes (gradients) using the border rows/cols
    top, bottom = lab[0].mean(0), lab[-1].mean(0)
    if np.linalg.norm(top - bottom) > 15 or border.std(0).max() > 15:
        # per-column background model from top and bottom border
        col_bg = (lab[:3].mean(0) + lab[-3:].mean(0)) / 2      # (W, 3)
        dist = np.linalg.norm(lab - col_bg[None, :, :], axis=2)

    dist = cv2.normalize(dist, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, mask = cv2.threshold(dist, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)    # remove specks
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)   # fill small gaps
    return mask


# ---------------------------------------------------------------- classification
def classify(c, epsilon_ratio=0.02):
    area = cv2.contourArea(c)
    peri = cv2.arcLength(c, True)
    approx = cv2.approxPolyDP(c, epsilon_ratio * peri, True)
    v = len(approx)
    circularity = 4 * np.pi * area / (peri * peri)  # 1.0 = perfect circle

    if v == 3:
        return "Triangle", approx
    if v == 4:
        (_, _), (w, h), _ = cv2.minAreaRect(c)      # rotation-proof width/height
        ar = max(w, h) / max(min(w, h), 1)
        extent = area / max(w * h, 1)               # how much of the box is filled
        if extent < 0.85:
            return "Quadrilateral", approx          # rhombus / kite / trapezium
        return ("Square" if ar <= 1.10 else "Rectangle"), approx
    # a regular octagon is also very "round" (circularity ~0.95), so first ask:
    # does the simplified polygon cover the contour almost exactly? A real
    # polygon -> yes (~1.0). A circle approximated by 8-12 points -> no (~0.9).
    poly_fit = cv2.contourArea(approx) / max(area, 1)
    if 6 < v <= 10 and poly_fit > 0.97:
        return ("Octagon" if v == 8 else "Polygon"), approx
    if circularity > 0.80 and v > 6 or circularity > 0.88:
        # round: circle vs ellipse by fitted axis ratio
        if len(c) >= 5:
            (_, _), (MA, ma), _ = cv2.fitEllipse(c)
            if max(MA, ma) / max(min(MA, ma), 1) > 1.20:
                return "Ellipse", approx
        return "Circle", approx
    if v == 5:
        return "Pentagon", approx
    if v == 6:
        return "Hexagon", approx
    return "Polygon", approx


# ---------------------------------------------------------------- drawing
def put_label(img, text, org, color, scale=0.5):
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x, y = org
    x = int(np.clip(x, 2, img.shape[1] - tw - 2))
    y = int(np.clip(y, th + 4, img.shape[0] - 4))
    cv2.rectangle(img, (x - 2, y - th - 4), (x + tw + 2, y + base), color, -1)
    cv2.putText(img, text, (x, y - 2), cv2.FONT_HERSHEY_SIMPLEX, scale,
                (255, 255, 255), 1, cv2.LINE_AA)


# ---------------------------------------------------------------- main API
def detect_shapes(img, min_area_ratio=0.001, epsilon_ratio=0.02):
    """img: BGR uint8. Returns (contour_img, labeled_img, results list)."""
    mask = make_mask(img)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = max(150, min_area_ratio * img.shape[0] * img.shape[1])
    contours = [c for c in contours if cv2.contourArea(c) >= min_area]
    # sort top-to-bottom, left-to-right so numbering is readable
    contours.sort(key=lambda c: (cv2.boundingRect(c)[1] // 80, cv2.boundingRect(c)[0]))

    contour_img = img.copy()
    cv2.drawContours(contour_img, contours, -1, (0, 255, 0), 3)

    labeled = img.copy()
    results = []
    scale = max(0.4, min(img.shape[:2]) / 1000)
    for i, c in enumerate(contours, 1):
        shape, approx = classify(c, epsilon_ratio)
        area = cv2.contourArea(c)
        peri = cv2.arcLength(c, True)
        color = COLORS[shape]
        x, y, w, h = cv2.boundingRect(c)
        M = cv2.moments(c)
        cx, cy = int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])

        cv2.drawContours(labeled, [c], -1, color, 3)
        cv2.rectangle(labeled, (x, y), (x + w, y + h), (200, 200, 200), 1)
        cv2.circle(labeled, (cx, cy), 4, (0, 0, 0), -1)
        put_label(labeled, f"{i}. {shape}", (cx - 40, cy - 8), color, scale + 0.1)
        put_label(labeled, f"A:{area:.0f} P:{peri:.0f}", (cx - 40, cy + 22),
                  (40, 40, 40), scale)

        results.append({"#": i, "Shape": shape, "Vertices": len(approx),
                        "Area (px²)": round(area), "Perimeter (px)": round(peri, 1),
                        "Center": (cx, cy)})
    return contour_img, labeled, results


def run_challenge(paths):
    for p in paths:
        img = cv2.imread(p)
        if img is None:
            print(f"[skip] cannot read {p}")
            continue
        name = os.path.splitext(os.path.basename(p))[0]
        out = os.path.join(OUT_DIR, name)
        os.makedirs(out, exist_ok=True)
        contour_img, labeled, res = detect_shapes(img)
        cv2.imwrite(os.path.join(out, "1_original.png"), img)
        cv2.imwrite(os.path.join(out, "2_contours.png"), contour_img)
        cv2.imwrite(os.path.join(out, "3_shapes.png"), labeled)
        print(f"\n{name}: {len(res)} shapes")
        for r in res:
            print(f"  {r['#']:>2}. {r['Shape']:<13} area={r['Area (px²)']:>7}  "
                  f"perimeter={r['Perimeter (px)']:>7}")


if __name__ == "__main__":
    paths = sys.argv[1:] or sorted(glob.glob(os.path.join(IN_DIR, "*.*")))
    run_challenge(paths)
    print(f"\nSaved to {OUT_DIR}")
