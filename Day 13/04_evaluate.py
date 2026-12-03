"""
Measures which step helps document quality the most.

Quality here = how much of the text OCR (Tesseract) can read back.
For every photo we OCR the clean original page once as the reference,
then OCR the photo after different versions of the pipeline and compare
the two texts (character similarity, 0-100 %).

Ablation: the full pipeline is run again with one step switched off at a
time. The step whose removal drops the score the most had the biggest
impact.

Needs Tesseract installed (optional for the rest of the project):
    Windows: https://github.com/UB-Mannheim/tesseract/wiki  then  pip install pytesseract
"""

import difflib
import glob
import json
import os
import re
from dataclasses import replace

import cv2
import numpy as np
import pandas as pd

from doc_pipeline import Settings, enhance_document, find_document_corners, order_points, to_gray

try:
    import pytesseract
except ImportError:
    pytesseract = None

DOC_DIR = os.path.join("dataset", "documents")
CLEAN_DIR = os.path.join("dataset", "clean_pages")
OUT_DIR = os.path.join("outputs", "evaluation")

BASE = Settings()
VARIANTS = {
    "Raw photo (grayscale only)": None,
    "Full pipeline": BASE,
    "No perspective correction": replace(BASE, correct_perspective=False),
    "No noise reduction": replace(BASE, denoise="None"),
    "No brightness fix (shadow removal)": replace(BASE, remove_shadows=False),
    "No contrast stretch": replace(BASE, auto_contrast=False),
    "No sharpening": replace(BASE, sharpen=0.0),
    "Full pipeline + CLAHE": replace(BASE, clahe=True),
}


def normalise(text):
    return re.sub(r"\s+", " ", text.lower()).strip()


def ocr(gray):
    return normalise(pytesseract.image_to_string(gray, config="--psm 6"))


def similarity(a, b):
    return 100.0 * difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


def corner_errors():
    path = os.path.join("dataset", "corners.json")
    if not os.path.exists(path):
        return None
    truth = json.load(open(path))
    rows = []
    for name, pts in truth.items():
        found = find_document_corners(cv2.imread(os.path.join(DOC_DIR, name)))
        if found is None:
            rows.append({"image": name, "mean_error_px": np.nan, "max_error_px": np.nan})
            continue
        err = np.linalg.norm(found - order_points(np.array(pts)), axis=1)
        rows.append({"image": name, "mean_error_px": round(err.mean(), 1), "max_error_px": round(err.max(), 1)})
    return pd.DataFrame(rows)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    ce = corner_errors()
    if ce is not None:
        ce.to_csv(os.path.join(OUT_DIR, "corner_detection_error.csv"), index=False)
        print("Corner detection error (photo is 1200x1600 px):")
        print(ce.to_string(index=False))
        print(f"Average error: {ce['mean_error_px'].mean():.1f} px\n")

    if pytesseract is None:
        print("pytesseract not installed: OCR ablation skipped.")
        return

    rows = []
    for path in sorted(glob.glob(os.path.join(DOC_DIR, "*.jpg"))):
        name = os.path.basename(path)
        clean = os.path.join(CLEAN_DIR, name.replace(".jpg", ".png"))
        if not os.path.exists(clean):
            continue  # your own photos have no reference page
        reference = ocr(to_gray(cv2.imread(clean)))
        image = cv2.imread(path)
        row = {"image": name}
        for label, settings in VARIANTS.items():
            out = to_gray(image) if settings is None else enhance_document(image, settings)[0]["final"]
            row[label] = round(similarity(ocr(out), reference), 1)
        rows.append(row)
        print(name, {k: row[k] for k in list(VARIANTS)[:2]})

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT_DIR, "ocr_scores.csv"), index=False)

    mean = df[list(VARIANTS)].mean().round(1)
    full = mean["Full pipeline"]
    summary = pd.DataFrame({"OCR match %": mean, "Change vs full pipeline": (mean - full).round(1)})
    summary.to_csv(os.path.join(OUT_DIR, "ablation_summary.csv"))
    print("\nAverage OCR text match over", len(df), "documents:")
    print(summary.to_string())

    # bar chart
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 4.2))
    colors = ["#9aa0a6" if "Raw" in k else "#1a73e8" if k == "Full pipeline" else
              "#7e57c2" if "+" in k else "#e8710a" for k in mean.index]
    ax.barh(mean.index[::-1], mean.values[::-1], color=colors[::-1])
    for i, v in enumerate(mean.values[::-1]):
        ax.text(v + 0.8, i, f"{v:.1f}", va="center", fontsize=9)
    ax.set_xlim(0, 105)
    ax.set_xlabel("OCR text match with the clean page (%)")
    ax.set_title("Ablation: switch one step off (orange) or add CLAHE (purple)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "ablation.png"), dpi=130)
    print("Saved", os.path.join(OUT_DIR, "ablation.png"))


if __name__ == "__main__":
    main()
