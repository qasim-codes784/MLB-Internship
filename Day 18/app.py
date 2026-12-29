"""Launch with python -m streamlit run app.py."""

import json
from pathlib import Path

import cv2 as cv
import numpy as np
import streamlit as st
from PIL import Image, ImageOps

from features import analyze, draw, overlay

st.set_page_config(page_title="Feature Matcher", page_icon="🔎", layout="wide")
PAIRS = Path(__file__).resolve().parent / "pairs"
manifest = json.loads((PAIRS / "manifest.json").read_text())


def read_image(source):
    with Image.open(source) as im:
        if im.width * im.height > 24000000:
            raise ValueError("Please use an image under 24 megapixels.")
        im = ImageOps.exif_transpose(im)
        flat = Image.new("RGB", im.size, "white")
        rgba = im.convert("RGBA")
        flat.paste(rgba, mask=rgba.getchannel("A"))
        return np.asarray(flat)


with st.sidebar:
    st.caption("DAY 18   /   COMPUTER VISION")
    st.header("Image pair")
    source = st.radio(
        "Input",
        ["Sample pair", "Upload images"],
        horizontal=True,
        label_visibility="collapsed",
    )
    if source == "Sample pair":
        sample = st.selectbox(
            "Scene", list(manifest), format_func=lambda s: s.replace("_", "  ").title()
        )
        st.caption(manifest[sample]["change"])
        sources = [PAIRS / sample / f"{side}.png" for side in "ab"]
    else:
        sources = [
            st.file_uploader(f"Image {side}", type=["jpg", "jpeg", "png", "webp"])
            for side in "AB"
        ]
    st.divider()
    st.subheader("Match settings")
    ratio = st.slider(
        "Distance ratio",
        0.5,
        0.95,
        0.75,
        0.05,
        help="Lower values reject more ambiguous matches in both directions.",
    )
    limit = st.slider("Lines to display", 5, 150, 35, 5)
    st.caption(
        "The line limit changes the drawing only. Counts include every match that passed the filter."
    )
    st.markdown(
        "**Try this**  \nCompare Coffee with Brick, then lower the ratio to see which connections remain."
    )

st.title("Image Feature Matcher")
st.write("Compare two views with ORB and explore where Harris detects corners.")
if any(s is None for s in sources):
    st.info("Upload image A and image B in the sidebar to compare them automatically.")
    st.stop()
try:
    images, kps, good, corners = analyze(*map(read_image, sources), ratio=ratio)
except (ValueError, OSError, Image.DecompressionBombError, cv.error):
    st.error(
        "Choose two readable JPG, PNG or WebP files, each up to 12 MB and 24 megapixels."
    )
    st.stop()

for column, title, count in zip(
    st.columns(3),
    ["Image A · ORB keypoints", "Image B · ORB keypoints", "Good matches"],
    [len(kps[0]), len(kps[1]), len(good)],
):
    column.metric(title, f"{count:,}", border=True)
matches, orb_view, harris_view, original = st.tabs(
    ["Matches", "ORB keypoints", "Harris corners", "Originals"]
)
with matches:
    if not good:
        st.warning(
            "No matches passed. Try two overlapping, detailed views or increase the ratio."
        )
    else:
        st.caption(
            f"Showing {min(limit, len(good))} of {len(good)} matches, ordered by Hamming distance. Each line joins a pair of corresponding points."
        )
    canvas = draw(images, kps, good, limit)
    st.image(canvas, width="stretch")
    st.download_button(
        "Download match image",
        cv.imencode(".png", cv.cvtColor(canvas, cv.COLOR_RGB2BGR))[1].tobytes(),
        "matches.png",
        "image/png",
        on_click="ignore",
    )
for tab, sets, color, label in [
    (orb_view, kps, (0, 245, 180), "ORB keypoints"),
    (harris_view, corners, (255, 89, 40), "Harris corners"),
    (original, None, None, ""),
]:
    with tab:
        for i, col in enumerate(st.columns(2)):
            caption = "Image " + "AB"[i]
            pic = images[i]
            if sets is not None:
                pic = overlay(pic, sets[i], color)
                caption += f" · {len(sets[i]):,} {label}"
            col.image(pic, caption=caption, width="stretch")
st.caption(
    "A good match passes a two-way nearest-neighbor test. Repeated patterns can still produce false matches."
)
