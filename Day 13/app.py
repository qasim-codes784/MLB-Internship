"""
Document Image Enhancement Tool (Streamlit)

    streamlit run app.py

Upload a photo of a document (or pick a sample). The app finds the page,
straightens it, converts it to grayscale, removes noise and shadows, fixes
brightness and contrast, sharpens it and lets you download the result.
"""

import glob
import os

import cv2
import numpy as np
import streamlit as st

from doc_pipeline import DENOISE_OPTIONS, Settings, enhance_document, quality_metrics, to_gray

SAMPLE_DIR = os.path.join("dataset", "documents")

st.set_page_config(page_title="Document Enhancer", page_icon="📄", layout="wide")


def rgb(img):
    """OpenCV keeps BGR, Streamlit expects RGB."""
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img.ndim == 3 else img


@st.cache_data(show_spinner=False)
def run_pipeline(img_bytes, settings_items):
    image = cv2.imdecode(np.frombuffer(img_bytes, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return None, None
    return enhance_document(image, Settings(**dict(settings_items)))


# ------------------------------------------------------------ sidebar
st.sidebar.header("1 · Image")
samples = sorted(glob.glob(os.path.join(SAMPLE_DIR, "*.jpg")))
uploaded = st.sidebar.file_uploader("Upload a document photo", type=["jpg", "jpeg", "png", "bmp", "webp"])
sample_name = st.sidebar.selectbox(
    "...or pick a sample", [os.path.basename(p) for p in samples], disabled=uploaded is not None
)

st.sidebar.header("2 · Pipeline")
correct = st.sidebar.toggle("Perspective correction", value=True)
denoise = st.sidebar.selectbox("Noise reduction", DENOISE_OPTIONS, index=DENOISE_OPTIONS.index("Median"))
shadows = st.sidebar.toggle("Remove shadows (even brightness)", value=True)
auto_c = st.sidebar.toggle("Auto contrast stretch", value=True)
brightness = st.sidebar.slider("Brightness (beta)", -100, 100, 0, 5)
contrast = st.sidebar.slider("Contrast (alpha)", 0.5, 3.0, 1.0, 0.1)
clahe = st.sidebar.toggle("CLAHE (local contrast)", value=False,
                          help="Helps uneven photos, but boosts paper grain on clean scans")
sharp = st.sidebar.slider("Sharpen amount", 0.0, 3.0, 1.0, 0.25)
scan = st.sidebar.toggle("Scan mode (black and white)", value=False)

# a tuple of pairs is hashable, so st.cache_data can reuse results
settings = (("correct_perspective", correct), ("denoise", denoise), ("remove_shadows", shadows),
            ("auto_contrast", auto_c), ("brightness", brightness), ("contrast", contrast),
            ("clahe", clahe), ("sharpen", sharp), ("scan_mode", scan))

# ------------------------------------------------------------ main
st.title("📄 Document Image Enhancement Tool")
st.caption("Perspective correction → grayscale → noise reduction → brightness & contrast → sharpening")

if uploaded is not None:
    data, label = uploaded.getvalue(), uploaded.name
elif samples:
    path = os.path.join(SAMPLE_DIR, sample_name)
    data, label = open(path, "rb").read(), sample_name
else:
    st.info("Upload a document photo to start.")
    st.stop()

with st.spinner("Enhancing..."):
    stages, corners = run_pipeline(data, settings)
if stages is None:
    st.error("Could not read this file as an image.")
    st.stop()

if correct and corners is None:
    st.warning("No page outline found, so the perspective was not corrected. "
               "Try a photo with the whole page visible on a darker background.")

left, right = st.columns(2)
left.subheader("Original")
left.image(rgb(stages["detected"]), caption=f"{label} (green = detected page)")
right.subheader("Enhanced")
right.image(stages["final"], caption="Final result")

ok, png = cv2.imencode(".png", stages["final"])
right.download_button("⬇ Download enhanced image", png.tobytes(),
                      file_name=os.path.splitext(label)[0] + "_enhanced.png", mime="image/png")

# metrics
b, a = quality_metrics(to_gray(stages["corrected"])), quality_metrics(stages["final"])
m1, m2, m3 = st.columns(3)
m1.metric("Contrast (std)", f"{a['contrast']:.1f}", f"{a['contrast'] - b['contrast']:+.1f}")
m2.metric("Paper brightness (90th pct)", f"{np.percentile(stages['final'], 90):.0f}",
          f"{np.percentile(stages['final'], 90) - np.percentile(to_gray(stages['corrected']), 90):+.0f}")
m3.metric("Output size", f"{stages['final'].shape[1]}×{stages['final'].shape[0]}")

with st.expander("See every step", expanded=False):
    steps = [("corrected", "1 · Perspective corrected"), ("gray", "2 · Grayscale"),
             ("denoised", f"3 · Noise reduced ({denoise})"),
             ("brightness_contrast", "4 · Brightness & contrast"), ("sharpened", "5 · Sharpened")]
    cols = st.columns(len(steps))
    for col, (key, title) in zip(cols, steps):
        col.image(rgb(stages[key]), caption=title)
