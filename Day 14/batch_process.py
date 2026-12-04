"""Day 14 Challenge Task - process every document in input_images/.

For each image saves (outputs/challenge/<name>/):
  1_original.jpg  2_edges.jpg  3_morphology.jpg  4_boundary.jpg  (+ 5_warped.jpg bonus)
Plus outputs/challenge/summary_grid.jpg and results.csv.
"""
import csv
import glob
import os
import cv2
import numpy as np
from doc_detector import detect_document

OUT = "outputs/challenge"
os.makedirs(OUT, exist_ok=True)


def tile(im, text, w=260):
    im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR) if im.ndim == 2 else im
    im = cv2.resize(im, (w, int(im.shape[0] * w / im.shape[1])))
    im = cv2.resize(im, (w, int(w * 4 / 3)))
    cv2.rectangle(im, (0, 0), (w, 26), (30, 30, 30), -1)
    cv2.putText(im, text, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    return im


rows, report = [], []
files = sorted(glob.glob("input_images/*.jpg") + glob.glob("input_images/*.png") + glob.glob("input_images/*.jpeg"))
for path in files:
    name = os.path.splitext(os.path.basename(path))[0]
    img = cv2.imread(path)
    r = detect_document(img)
    d = os.path.join(OUT, name)
    os.makedirs(d, exist_ok=True)
    cv2.imwrite(f"{d}/1_original.jpg", img)
    cv2.imwrite(f"{d}/2_edges.jpg", r["edges"])
    cv2.imwrite(f"{d}/3_morphology.jpg", r["morph"])
    cv2.imwrite(f"{d}/4_boundary.jpg", r["result"])
    if r["warped"] is not None:
        cv2.imwrite(f"{d}/5_warped.jpg", r["warped"])

    found = r["quad"] is not None
    area = cv2.contourArea(r["quad"]) / (img.shape[0] * img.shape[1]) * 100 if found else 0
    report.append([name, "YES" if found else "NO", r["method"], *r["canny_thresholds"], f"{area:.1f}"])
    rows.append(np.hstack([tile(img, name[:30]), tile(r["edges"], "Canny edges"),
                           tile(r["morph"], "Morph close"), tile(r["result"], "Boundary")]))
    print(f"{name:28s} found={found!s:5s} {r['method']:24s} doc={area:.1f}% of frame")

cv2.imwrite(f"{OUT}/summary_grid.jpg", np.vstack(rows))
with open(f"{OUT}/results.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["image", "detected", "method", "canny_low", "canny_high", "doc_area_pct"])
    w.writerows(report)
print(f"\n{sum(r[1] == 'YES' for r in report)}/{len(report)} documents detected -> {OUT}/")
