"""Day 14 - Morphological Operations.

Erosion, Dilation, Opening, Closing, Gradient, Top Hat, Black Hat.
Applied to (a) a binary edge map and (b) the grayscale image, so you can
see both the "clean up a mask" use and the "extract features" use.

Usage:  python morphological_operations.py [image_path]
"""
import os
import sys
import cv2
import numpy as np

IMG = sys.argv[1] if len(sys.argv) > 1 else "input_images/05_phone_shadow.jpg"
OUT = "outputs/morphology"
os.makedirs(OUT, exist_ok=True)

img = cv2.imread(IMG)
if img is None:
    sys.exit(f"Could not read {IMG}")

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
blur = cv2.GaussianBlur(gray, (5, 5), 0)
edges = cv2.Canny(blur, 50, 150)
# Otsu binary (inverted -> text/ink is white) for the binary demos
_, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
big_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))

ops = {
    "erosion":   lambda x, k: cv2.erode(x, k, iterations=1),
    "dilation":  lambda x, k: cv2.dilate(x, k, iterations=1),
    "opening":   lambda x, k: cv2.morphologyEx(x, cv2.MORPH_OPEN, k),
    "closing":   lambda x, k: cv2.morphologyEx(x, cv2.MORPH_CLOSE, k),
    "gradient":  lambda x, k: cv2.morphologyEx(x, cv2.MORPH_GRADIENT, k),
    "tophat":    lambda x, k: cv2.morphologyEx(x, cv2.MORPH_TOPHAT, k),
    "blackhat":  lambda x, k: cv2.morphologyEx(x, cv2.MORPH_BLACKHAT, k),
}

cv2.imwrite(f"{OUT}/0_edges_canny.jpg", edges)
cv2.imwrite(f"{OUT}/0_binary_otsu.jpg", binary)
cv2.imwrite(f"{OUT}/0_gray.jpg", gray)

edge_results, gray_results = {}, {}
for name, fn in ops.items():
    # edges: classic mask cleanup; gray: top/black hat need a larger kernel to be meaningful
    edge_results[name] = fn(edges, kernel)
    gray_results[name] = fn(gray, big_kernel if name in ("tophat", "blackhat") else kernel)
    cv2.imwrite(f"{OUT}/edges_{name}.jpg", edge_results[name])
    cv2.imwrite(f"{OUT}/gray_{name}.jpg", gray_results[name])


def labeled(im, text, w=320):
    im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR) if im.ndim == 2 else im
    h = int(im.shape[0] * w / im.shape[1])
    im = cv2.resize(im, (w, h))
    cv2.rectangle(im, (0, 0), (w, 30), (30, 30, 30), -1)
    cv2.putText(im, text, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    return im


def grid(before, before_name, results, prefix):
    tiles = [labeled(before, f"BEFORE: {before_name}")] + [labeled(v, f"{prefix}{k}") for k, v in results.items()]
    rows = [np.hstack(tiles[i:i + 4]) for i in range(0, 8, 4)]
    return np.vstack(rows)


cv2.imwrite(f"{OUT}/comparison_on_edges.jpg", grid(edges, "Canny edges", edge_results, ""))
cv2.imwrite(f"{OUT}/comparison_on_gray.jpg", grid(gray, "Grayscale", gray_results, ""))

print(f"Saved morphology results to {OUT}/")
for name in ops:
    print(f"{name:9s} edge pixels: {np.count_nonzero(edge_results[name]):7d}  (before: {np.count_nonzero(edges)})")
