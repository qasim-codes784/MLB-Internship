"""Day 14 - Document Boundary Detection Tool (Streamlit).

Run:  streamlit run app.py
"""
import glob
import os
import cv2
import numpy as np
import streamlit as st
from doc_detector import detect_document

st.set_page_config(page_title="Document Boundary Detector", page_icon="📄", layout="wide")
st.title("📄 Document Boundary Detection Tool")
st.caption("Grayscale → Gaussian Blur → Canny → Morphology → Largest Contour → Boundary")


def rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img.ndim == 3 else img


# ---------- Sidebar: input + parameters ----------
with st.sidebar:
    st.header("1. Input")
    uploaded = st.file_uploader("Upload a document image", type=["jpg", "jpeg", "png"])
    samples = sorted(glob.glob("input_images/*.jpg") + glob.glob("input_images/*.png"))
    sample = st.selectbox("...or pick a sample", ["—"] + [os.path.basename(s) for s in samples])

    st.header("2. Parameters")
    blur_k = st.slider("Gaussian blur kernel", 1, 15, 5, step=2)
    use_clahe = st.checkbox("CLAHE (fix shadows / uneven light)", True)
    auto = st.checkbox("Auto Canny thresholds (+ fallbacks)", True)
    lo, hi = (None, None)
    if not auto:
        lo, hi = st.slider("Canny thresholds (low, high)", 0, 255, (50, 150))
    morph_op = st.selectbox("Morphological operation", ["close", "dilate", "open", "none"])
    morph_k = st.slider("Morph kernel size", 1, 15, 5, step=2)
    morph_it = st.slider("Morph iterations", 1, 5, 2)
    min_area = st.slider("Min document area (% of image)", 5, 80, 15) / 100

# ---------- Load image ----------
img = None
if uploaded is not None:
    img = cv2.imdecode(np.frombuffer(uploaded.read(), np.uint8), cv2.IMREAD_COLOR)
elif sample != "—":
    img = cv2.imread(os.path.join("input_images", sample))

if img is None:
    st.info("Upload an image or pick a sample from the sidebar.")
    st.stop()

r = detect_document(img, blur_ksize=blur_k, canny_low=lo, canny_high=hi, morph_op=morph_op,
                    morph_ksize=morph_k, morph_iter=morph_it, use_clahe=use_clahe, min_area_ratio=min_area)

# ---------- Status ----------
c1, c2, c3 = st.columns(3)
c1.metric("Document found", "Yes ✅" if r["quad"] is not None else "No ❌")
c2.metric("Canny thresholds", f"{r['canny_thresholds'][0]} / {r['canny_thresholds'][1]}")
c3.metric("Method", r["method"])

# ---------- Pipeline stages ----------
st.subheader("Pipeline")
cols = st.columns(4)
for col, (title, im) in zip(cols, [("1. Original", rgb(img)), ("2. Grayscale", r["gray"]),
                                   ("3. Gaussian Blur", r["blurred"]), ("4. Canny Edges", r["edges"])]):
    col.image(im, caption=title, use_container_width=True)

cols = st.columns(3)
cols[0].image(r["morph"], caption=f"5. Morphology ({morph_op})", use_container_width=True)
cols[1].image(rgb(r["result"]), caption="6. Detected Boundary", use_container_width=True)
if r["warped"] is not None:
    cols[2].image(rgb(r["warped"]), caption="Bonus: Perspective-corrected scan", use_container_width=True)

# ---------- Final output + download ----------
st.subheader("Final Output")
st.image(rgb(r["result"]), use_container_width=True)
ok, buf = cv2.imencode(".jpg", r["result"])
st.download_button("⬇️ Download result", buf.tobytes(), "detected_boundary.jpg", "image/jpeg")
if r["warped"] is not None:
    ok, buf2 = cv2.imencode(".jpg", r["warped"])
    st.download_button("⬇️ Download scanned (warped) document", buf2.tobytes(), "scanned.jpg", "image/jpeg")

if r["quad"] is not None:
    with st.expander("Corner coordinates"):
        st.write(r["quad"].reshape(4, 2).tolist())
