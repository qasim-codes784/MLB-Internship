"""Run with python -m streamlit run app.py."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from threading import Lock

import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

from reader import MODES, extract

st.set_page_config(page_title="Document Reader", page_icon="📄", layout="wide")
ROOT = Path(__file__).resolve().parent


@st.cache_resource
def inference_lock():
    return Lock()


st.caption("DAY 17   /   ENGLISH OCR")
st.title("Document Reader")
st.write(
    "Upload a scan or photo, or try a sample. Check the text against the original before downloading."
)
left, right = st.columns(2, gap="large")
with left:
    st.subheader("Original image")
    upload = st.file_uploader(
        "Choose an image",
        type=["png", "jpg", "jpeg", "webp"],
        label_visibility="collapsed",
    )
    if upload is None:
        sample = st.selectbox(
            "Sample image",
            sorted((ROOT / "images").glob("*.png")),
            format_func=lambda p: p.stem[3:].replace("_", " ").title(),
        )
        data = sample.read_bytes()
        name = sample.stem
    else:
        data = upload.getvalue()
        name = Path(upload.name).stem
    try:
        image = Image.open(BytesIO(data))
        if image.width * image.height > 25000000:
            st.error("Please resize the image to 25 megapixels or less.")
            st.stop()
        image = ImageOps.exif_transpose(image)
        image.load()
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        st.error("Unable to read this image. Try another PNG, JPEG or WebP file.")
        st.stop()
    st.image(image, width="content")
    st.caption(f"{image.width} × {image.height} pixels")
with right:
    st.subheader("Extracted text")
    mode = st.radio("Image processing", MODES, index=1, horizontal=True)
    st.caption(
        "Enhanced boosts contrast and sharpens edges. Try Grayscale if words move out of order."
    )
    key = (sha256(data).hexdigest(), mode)
    if st.session_state.get("source") != key:
        st.session_state.pop("output", None)
        st.session_state.source = key
    if st.button("Extract text", type="primary", width="stretch"):
        with st.spinner("Reading English text…"), inference_lock():
            st.session_state.output = extract(image, mode)
    text = st.session_state.get("output")
    if text is None:
        st.info("Select Extract text to read the image.")
    elif text.strip():
        st.text_area("Recognition result", text, height=275, disabled=True)
        st.download_button(
            "Download .txt",
            text.encode("utf-8"),
            file_name=f"{name}.txt",
            mime="text/plain",
            width="stretch",
            on_click="ignore",
        )
    else:
        st.warning("No text found. Try a closer crop or a different processing mode.")
