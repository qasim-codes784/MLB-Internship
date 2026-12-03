"""
Mini project, batch mode: run the document enhancement pipeline on every
image in dataset/documents/ (plus my_documents/ if you add your own photos).

Saves for each image:
    outputs/documents/<name>_1_detected.jpg   page outline found on the photo
    outputs/documents/<name>_2_corrected.jpg  after the perspective transform
    outputs/documents/<name>_3_enhanced.jpg   final grayscale result
    outputs/documents/<name>_steps.png        every stage side by side

Challenge task: the 5 most tilted documents get an
original | perspective-corrected | enhanced comparison in outputs/challenge/.
"""

import glob
import os

import cv2
import numpy as np
import pandas as pd

from doc_pipeline import Settings, enhance_document, quality_metrics, to_gray
from viz import imwrite, save_grid

IN_DIRS = [os.path.join("dataset", "documents"), "my_documents"]
OUT = os.path.join("outputs", "documents")
CHALLENGE = os.path.join("outputs", "challenge")
os.makedirs(OUT, exist_ok=True)
os.makedirs(CHALLENGE, exist_ok=True)


def tilt_degrees(corners):
    """Average angle by which the 4 page edges are off horizontal/vertical."""
    tl, tr, br, bl = corners
    angles = []
    for a, b, horizontal in [(tl, tr, True), (bl, br, True), (tl, bl, False), (tr, br, False)]:
        dx, dy = b - a
        ang = np.degrees(np.arctan2(dy, dx)) if horizontal else np.degrees(np.arctan2(dx, dy))
        angles.append(abs(ang))
    return float(np.mean(angles))


def main():
    paths = sorted(p for d in IN_DIRS for ext in ("*.jpg", "*.jpeg", "*.png")
                   for p in glob.glob(os.path.join(d, ext)))
    print(f"Found {len(paths)} document images")
    settings = Settings()
    rows, results = [], {}

    for path in paths:
        name = os.path.splitext(os.path.basename(path))[0]
        image = cv2.imread(path)
        stages, corners = enhance_document(image, settings)

        imwrite(os.path.join(OUT, f"{name}_1_detected.jpg"), stages["detected"])
        imwrite(os.path.join(OUT, f"{name}_2_corrected.jpg"), stages["corrected"])
        imwrite(os.path.join(OUT, f"{name}_3_enhanced.jpg"), stages["final"])
        save_grid([stages[k] for k in ("detected", "corrected", "gray", "denoised", "brightness_contrast", "sharpened")],
                  ["1 page detected", "2 perspective corrected", "3 grayscale",
                   "4 noise reduced (median)", "5 shadow removed + contrast", "6 sharpened (final)"],
                  os.path.join(OUT, f"{name}_steps.png"), cols=6, size=2.6, suptitle=name)

        before = quality_metrics(to_gray(stages["corrected"]))
        after = quality_metrics(stages["final"])
        tilt = tilt_degrees(corners) if corners is not None else np.nan
        rows.append({
            "image": name,
            "page_found": corners is not None,
            "tilt_deg": round(tilt, 1),
            "output_size": f"{stages['final'].shape[1]}x{stages['final'].shape[0]}",
            "contrast_before": round(before["contrast"], 1),
            "contrast_after": round(after["contrast"], 1),
            "paper_level_before": round(float(np.percentile(to_gray(stages["corrected"]), 90)), 1),
            "paper_level_after": round(float(np.percentile(stages["final"], 90)), 1),
        })
        results[name] = stages
        print(f"  {name:24s} page found: {corners is not None}  tilt: {tilt:5.1f} deg")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "summary.csv"), index=False)
    print("\n", df.to_string(index=False))

    # ---------------------------------------------------------- challenge task
    top5 = df[df.page_found].sort_values("tilt_deg", ascending=False).head(5)
    grid_imgs, grid_titles = [], []
    for _, r in top5.iterrows():
        st = results[r.image]
        imgs = [st["original"], st["corrected"], st["final"]]
        titles = [f"original (tilt {r.tilt_deg} deg)", "perspective corrected", "final enhanced"]
        save_grid(imgs, titles, os.path.join(CHALLENGE, f"{r.image}_comparison.png"),
                  cols=3, size=4, suptitle=r.image)
        for k, im in zip(("1_original", "2_corrected", "3_enhanced"), imgs):
            imwrite(os.path.join(CHALLENGE, f"{r.image}_{k}.jpg"), im)
        grid_imgs += imgs
        grid_titles += [f"{r.image}\noriginal", "perspective corrected", "final enhanced"]
    save_grid(grid_imgs, grid_titles, os.path.join(CHALLENGE, "challenge_all.png"), cols=3, size=3.4,
              suptitle="Challenge: 5 most tilted documents, before and after")
    top5.to_csv(os.path.join(CHALLENGE, "challenge_summary.csv"), index=False)
    print("\nChallenge images:", ", ".join(top5.image))


if __name__ == "__main__":
    main()
