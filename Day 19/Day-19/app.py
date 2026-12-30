"""Run from this directory with python -m streamlit run app.py."""

import csv
from pathlib import Path

import cv2 as cv
import numpy as np
import streamlit as st
from PIL import Image, ImageOps

from segmentation import METHODS, cutout, iou, segment, watershed

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Segmentation Studio", layout="wide", page_icon="◩")


def load_rgb(path):
    with Image.open(path) as img:
        if img.width * img.height > 24_000_000 or min(img.size) < 8:
            raise ValueError(
                "Use an image between 8 pixels per side and 24 megapixels."
            )
        img = ImageOps.exif_transpose(img)
        if not isinstance(path, Path):
            img.thumbnail((1600, 1600))
        rgba = img.convert("RGBA")
        paper = Image.new("RGB", img.size, "white")
        paper.paste(rgba, mask=rgba.getchannel("A"))
        return np.array(paper)


def png(img):
    if img.ndim == 3:
        img = cv.cvtColor(
            img, cv.COLOR_RGBA2BGRA if img.shape[-1] == 4 else cv.COLOR_RGB2BGR
        )
    return cv.imencode(".png", img)[1].tobytes()


def preview(rgba):
    y, x = np.indices(rgba.shape[:2])
    board = np.where((x // 16 + y // 16) % 2, 216, 239).astype(np.uint8)
    return np.where(rgba[:, :, 3:] > 0, rgba[:, :, :3], board[:, :, None])


with (ROOT / "samples.csv").open(encoding="utf8") as file:
    rows = {row["sample"]: row for row in csv.DictReader(file)}
with st.sidebar:
    st.caption("DAY 19   /   COMPUTER VISION")
    st.header("Image source")
    mode = st.radio(
        "Source", ["Examples", "Upload"], horizontal=True, label_visibility="collapsed"
    )
    truth = None
    if mode == "Examples":
        group = st.radio(
            "Dataset",
            ["Document scans", "Fruits-360", "Other photos", "Controlled examples"],
        )
        categories = {
            "Document scans": "handwritten scan",
            "Fruits-360": "produce photo",
            "Other photos": "photograph",
        }
        available = [
            k
            for k, r in rows.items()
            if (
                r["lighting"] == categories[group]
                if group in categories
                else r["lighting"] not in categories.values()
            )
        ]
        name = st.selectbox(
            "Sample",
            available,
            index=3 if group == "Controlled examples" else 0,
            format_func=lambda s: s.replace("_", " ").title(),
        )
        default = rows[name]["target"]
        path = ROOT / "images" / f"{name}.jpg"
        ref = ROOT / "labels" / f"{name}.png"
        st.caption(
            rows[name]["lighting"].capitalize()
            + " · "
            + ("Labeled sample" if ref.exists() else "Unlabeled photo")
        )
    else:
        path = st.file_uploader(
            "Upload a photo or scan", type=["jpg", "jpeg", "png", "webp"]
        )
        name = "upload"
        default = "Object"
    st.divider()
    choices = ["Ink", "Page", "Object"]
    target = st.radio(
        "Keep",
        choices,
        index=choices.index(default),
        horizontal=True,
        key=f"target_{name}",
    )
    st.caption(
        {
            "Ink": "Preserve text and fine marks.",
            "Page": "Fill the largest outline to keep the entire sheet.",
            "Object": "Keep the largest connected shape, including its holes.",
        }[target]
    )
    direction = st.selectbox("Foreground tone", ["Auto", "Dark", "Light"])
    with st.expander("Threshold settings"):
        threshold = st.slider("Binary cutoff", 0, 255, 127)
        window = st.slider("Adaptive window (pixels)", 3, 151, 35, step=2)
        offset = st.slider("Adaptive offset", 1, 40, 8)
    st.caption("Try Touching Discs to see watershed separate adjacent objects.")

st.title("Document & Object Segmentation")
st.write("Compare three masks, choose what to keep and download a transparent PNG.")
if path is None:
    st.info(
        "Choose an image in the sidebar to start. Use a JPG, PNG or WebP up to 12 MB."
    )
    st.stop()
try:
    rgb = load_rgb(path)
except (OSError, ValueError, Image.DecompressionBombError):
    st.error(
        "Choose a valid image with at least 8 pixels per side and at most 24 megapixels."
    )
    st.stop()
gray, raw, masks, level, tone = segment(
    rgb, target, direction, threshold, window, offset
)
if mode == "Examples" and ref.exists() and target == default:
    truth = cv.imread(str(ref), cv.IMREAD_GRAYSCALE)
scores = {key: iou(m, truth) for key, m in masks.items()} if truth is not None else {}
suggested = (
    max(scores, key=scores.get)
    if scores
    else ("Adaptive" if target == "Ink" else "Otsu")
)
selection = st.radio("Result to save", ["Suggested", *METHODS], horizontal=True)
method = suggested if selection == "Suggested" else selection
mask = masks[method]
rgba = cutout(rgb, mask)
portion = np.count_nonzero(mask) / mask.size
a, b = st.columns(2)
a.image(
    rgb, caption=f"Original · {gray.shape[1]} × {gray.shape[0]} px", width="stretch"
)
b.image(
    preview(rgba),
    caption=f"{method} · {portion:.1%} kept · checkerboard indicates transparency",
    width="stretch",
)
if portion == 0 or portion == 1:
    st.warning(
        "This mask selects everything or nothing. Change the foreground tone, method or cutoff."
    )
left, right = st.columns(2)
stem = f"{name}_{method.lower()}"
left.download_button(
    "Download cutout PNG",
    png(rgba),
    stem + "_cutout.png",
    "image/png",
    type="primary",
    width="stretch",
    on_click="ignore",
)
right.download_button(
    "Download mask PNG",
    png(mask),
    stem + "_mask.png",
    "image/png",
    width="stretch",
    on_click="ignore",
)
st.subheader("Compare methods")
if scores:
    st.caption(
        f"Suggested uses the highest overlap with the reference mask. IoU measures intersection divided by union. Foreground tone is {tone.lower()}."
    )
else:
    st.caption(
        f"No reference mask for this image and target. {suggested} is a starting point. Inspect all three and choose the best visually. Foreground tone is {tone.lower()}."
    )
tabs = st.tabs(["Final masks", "Raw thresholds", "Grayscale", "Watershed"])
for tab, values in zip(tabs[:2], [masks, raw]):
    with tab:
        for col, key, desc in zip(
            st.columns(3),
            METHODS,
            [f"Cutoff {threshold}", f"{window} px window", f"Cutoff {level}"],
        ):
            col.markdown(f"**{key}** · {desc}")
            col.image(values[key], width="stretch")
            if values is masks:
                hint = (
                    f"IoU {scores[key]:.2%}"
                    if scores
                    else f"{np.count_nonzero(values[key]) / mask.size:.1%} kept"
                )
                col.caption(hint)
if truth is not None:
    with st.expander("Compare with the reference mask"):
        left_ref, right_ref = st.columns(2)
        left_ref.image(truth, caption="Reference", width="stretch")
        right_ref.image(
            mask, caption=f"{method} · IoU {scores[method]:.2%}", width="stretch"
        )
with tabs[2]:
    st.image(
        gray,
        caption="Intensity from 0 (black) to 255 (white)",
        width=min(gray.shape[1], 760),
    )
with tabs[3]:
    st.write(
        "Watershed grows regions from interior peaks. Use a solid mask with touching objects. The estimated region count can vary with shape."
    )
    if st.button("Run watershed"):
        view, n = watershed(rgb, mask)
        st.image(
            view,
            caption=f"{n} foreground regions · white lines mark boundaries",
            width=min(gray.shape[1], 760),
        )
        st.download_button(
            "Download watershed PNG",
            png(view),
            stem + "_watershed.png",
            "image/png",
            on_click="ignore",
        )
