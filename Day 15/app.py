"""
Day 15 - Mini Project: Shape Detection System (Streamlit)

Run:
    pip install -r requirements.txt
    streamlit run app.py
"""
import os
import glob
from collections import Counter

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from shape_detection import detect_shapes, make_mask, COLORS

BASE = os.path.dirname(os.path.abspath(__file__))
SAMPLES = sorted(glob.glob(os.path.join(BASE, "input_images", "*.png")))

st.set_page_config(page_title="Shape Detection System", page_icon="🔷", layout="wide")
st.title("🔷 Shape Detection System")
st.caption("OpenCV contours → polygon approximation → shape label, area and perimeter")


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("1. Load an image")
    source = st.radio("Source", ["Upload", "Sample dataset"], horizontal=True)
    img = None
    if source == "Upload":
        f = st.file_uploader("PNG / JPG / BMP / WEBP", type=["png", "jpg", "jpeg", "bmp", "webp"])
        if f is not None:
            img = cv2.imdecode(np.frombuffer(f.read(), np.uint8), cv2.IMREAD_COLOR)
            name = os.path.splitext(f.name)[0]
    else:
        if SAMPLES:
            pick = st.selectbox("Sample", SAMPLES, format_func=os.path.basename)
            img = cv2.imread(pick)
            name = os.path.splitext(os.path.basename(pick))[0]
        else:
            st.warning("No samples found. Run `python make_dataset.py` first.")

    st.header("2. Tune detection")
    eps = st.slider("Approximation ε (% of perimeter)", 0.5, 5.0, 2.0, 0.1,
                    help="Higher = fewer vertices. Too high turns pentagons into squares.") / 100
    min_area = st.slider("Min object area (% of image)", 0.0, 2.0, 0.1, 0.05,
                         help="Contours smaller than this are treated as noise.") / 100

    st.header("Detects")
    st.markdown(" · ".join(COLORS.keys()))

if img is None:
    st.info("⬅️ Upload an image or pick a sample from the sidebar.")
    st.stop()

# cap huge phone photos so processing stays fast
h, w = img.shape[:2]
if max(h, w) > 1600:
    s = 1600 / max(h, w)
    img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------- detection
contour_img, labeled, results = detect_shapes(img, min_area_ratio=min_area, epsilon_ratio=eps)
mask = make_mask(img)
rgb = lambda im: cv2.cvtColor(im, cv2.COLOR_BGR2RGB)

counts = Counter(r["Shape"] for r in results)
cols = st.columns(max(2, len(counts) + 1))
cols[0].metric("Total shapes", len(results))
for c, (shape, n) in zip(cols[1:], counts.most_common()):
    c.metric(shape, n)

tab_final, tab_steps = st.tabs(["✅ Final result", "🔍 Pipeline steps"])

with tab_final:
    left, right = st.columns(2)
    left.image(rgb(img), caption="Original")
    right.image(rgb(labeled), caption="Detected shapes (label, area A, perimeter P)")

with tab_steps:
    a, b, c = st.columns(3)
    a.image(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), caption="1. Grayscale")
    b.image(mask, caption="2. Threshold mask (shapes = white)")
    c.image(rgb(contour_img), caption="3. Contours")

st.subheader("Measurements")
if results:
    df = pd.DataFrame(results)
    df["Center"] = df["Center"].astype(str)
    st.dataframe(df, hide_index=True)
else:
    st.warning("No shapes found. Try lowering the min area or using an image with more contrast.")

# ---------------------------------------------------------------- downloads
st.subheader("Download")
d1, d2, d3 = st.columns(3)
d1.download_button("Labeled image (PNG)", cv2.imencode(".png", labeled)[1].tobytes(),
                   f"{name}_shapes.png", "image/png")
d2.download_button("Contours image (PNG)", cv2.imencode(".png", contour_img)[1].tobytes(),
                   f"{name}_contours.png", "image/png")
if results:
    d3.download_button("Measurements (CSV)", df.to_csv(index=False).encode(),
                       f"{name}_shapes.csv", "text/csv")
