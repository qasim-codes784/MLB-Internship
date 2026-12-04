"""Day 14 - Edge Detection: Sobel vs Laplacian vs Canny.

Usage:  python edge_detection.py [image_path]
Saves results + a side-by-side comparison in outputs/edge_detection/.
"""
import os
import sys
import cv2
import numpy as np

IMG = sys.argv[1] if len(sys.argv) > 1 else "input_images/05_phone_shadow.jpg"
OUT = "outputs/edge_detection"
os.makedirs(OUT, exist_ok=True)

img = cv2.imread(IMG)
if img is None:
    sys.exit(f"Could not read {IMG}")

# 1. Grayscale
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# 2. Gaussian blur (removes noise so edge detectors don't fire on grain)
blur = cv2.GaussianBlur(gray, (5, 5), 0)

# 3a. Sobel - first derivative in x and y, combined into gradient magnitude
sobel_x = cv2.Sobel(blur, cv2.CV_64F, 1, 0, ksize=3)
sobel_y = cv2.Sobel(blur, cv2.CV_64F, 0, 1, ksize=3)
sobel = cv2.convertScaleAbs(cv2.magnitude(sobel_x, sobel_y))

# 3b. Laplacian - second derivative, all directions at once
laplacian = cv2.convertScaleAbs(cv2.Laplacian(blur, cv2.CV_64F, ksize=3))

# 3c. Canny - gradient + non-max suppression + hysteresis thresholds
canny_fixed = cv2.Canny(blur, 50, 150)
v = np.median(blur)
lo, hi = int(max(0, 0.67 * v)), int(min(255, 1.33 * v))
canny_auto = cv2.Canny(blur, lo, hi)

stages = {
    "1_gray": gray,
    "2_gaussian_blur": blur,
    "3_sobel_x": cv2.convertScaleAbs(sobel_x),
    "4_sobel_y": cv2.convertScaleAbs(sobel_y),
    "5_sobel_magnitude": sobel,
    "6_laplacian": laplacian,
    "7_canny_50_150": canny_fixed,
    f"8_canny_auto_{lo}_{hi}": canny_auto,
}
for name, im in stages.items():
    cv2.imwrite(f"{OUT}/{name}.jpg", im)


def labeled(im, text, w=420):
    im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR) if im.ndim == 2 else im
    h = int(im.shape[0] * w / im.shape[1])
    im = cv2.resize(im, (w, h))
    cv2.rectangle(im, (0, 0), (w, 34), (30, 30, 30), -1)
    cv2.putText(im, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    return im


row1 = np.hstack([labeled(img, "Original"), labeled(gray, "Grayscale"), labeled(blur, "Gaussian Blur")])
row2 = np.hstack([labeled(sobel, "Sobel"), labeled(laplacian, "Laplacian"), labeled(canny_auto, "Canny (auto)")])
cv2.imwrite(f"{OUT}/comparison.jpg", np.vstack([row1, row2]))

print(f"Saved {len(stages) + 1} images to {OUT}/")
print(f"Canny auto thresholds: {lo}, {hi}")
print("Edge pixels -> Sobel(>50): %d | Laplacian(>20): %d | Canny: %d" % (
    (sobel > 50).sum(), (laplacian > 20).sum(), (canny_auto > 0).sum()))
