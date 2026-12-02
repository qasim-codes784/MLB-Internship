"""
Image Processing Toolkit - Streamlit web app.
Run:  streamlit run toolkit/streamlit_app.py   ->  opens http://localhost:8501

Upload bytes are decoded with cv2.imdecode, which already gives BGR, so OpenCV
functions work on it directly. For display we pass channels="BGR" to st.image.
"""
import os
import sys
import time

import cv2
import numpy as np
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import image_ops as ops  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT = os.path.join(ROOT, "output", "streamlit")

OPERATIONS = ["Grayscale", "Resize", "Rotate", "Flip", "Crop", "Draw Shapes",
              "Add Text", "Brightness / Contrast", "BGR vs RGB"]


def hex_to_bgr(color):
    """st.color_picker gives '#rrggbb'. OpenCV wants (B, G, R)."""
    color = (color or "#00ff00").lstrip("#")
    r, g, b = int(color[0:2], 16), int(color[2:4], 16), int(color[4:6], 16)
    return (b, g, r)


def decode_upload(data):
    """Bytes from st.file_uploader -> BGR numpy array (None if not an image)."""
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


def apply_operation(bgr, operation, p):
    """Run one operation on a BGR image. p = dict of control values."""
    if operation == "Grayscale":
        return ops.to_grayscale(bgr)
    if operation == "Resize":
        if p["keep_ratio"]:
            return ops.resize_image(bgr, width=int(p["width"]))
        return ops.resize_image(bgr, width=int(p["width"]), height=int(p["height"]))
    if operation == "Rotate":
        return ops.rotate_image(bgr, int(p["angle"]))
    if operation == "Flip":
        return ops.flip_image(bgr, p["flip_mode"].lower())
    if operation == "Crop":
        H, W = bgr.shape[:2]  # sliders are percentages, so they work for any image size
        return ops.crop_image(bgr, W * p["cx"] / 100, H * p["cy"] / 100,
                              W * p["cw"] / 100, H * p["ch"] / 100)
    if operation == "Draw Shapes":
        return ops.draw_shapes(bgr, [s.lower() for s in p["shapes"]],
                               hex_to_bgr(p["color"]), int(p["thickness"]))
    if operation == "Add Text":
        return ops.add_text(bgr, p["text"] or ops.signature_text("Your Name"),
                            color=hex_to_bgr(p["color"]))
    if operation == "Brightness / Contrast":
        return ops.adjust_brightness_contrast(bgr, p["brightness"], p["contrast"])
    if operation == "BGR vs RGB":
        return ops.bgr_vs_rgb_demo(bgr)
    return bgr


def show(img, caption):
    """Grayscale (2-D) shows as-is; color images are BGR."""
    if img.ndim == 2:
        st.image(img, caption=caption)
    else:
        st.image(img, caption=caption, channels="BGR")


def main():
    st.set_page_config(page_title="Image Processing Toolkit", layout="wide")
    st.title("Image Processing Toolkit")
    st.caption("Upload → pick an operation → tweak → **Apply** → download.")

    left, right = st.columns(2)

    with left:
        upload = st.file_uploader("Upload image", type=["jpg", "jpeg", "png", "bmp", "webp"])
        operation = st.selectbox("Operation", OPERATIONS)

        # Only the controls the chosen operation needs (defaults match the old app)
        p = {}
        if operation == "Resize":
            p["width"] = st.slider("Width", 16, 3000, 640)
            p["height"] = st.slider("Height", 16, 3000, 480)
            p["keep_ratio"] = st.checkbox("Keep aspect ratio (ignores height)", value=True)
        elif operation == "Rotate":
            p["angle"] = st.slider("Angle (clockwise). 90/180/270 are lossless", 0, 360, 90)
        elif operation == "Flip":
            p["flip_mode"] = st.radio("Flip", ["Horizontal", "Vertical", "Both"], horizontal=True)
        elif operation == "Crop":
            p["cx"] = st.slider("X start (%)", 0, 99, 25)
            p["cy"] = st.slider("Y start (%)", 0, 99, 25)
            p["cw"] = st.slider("Width (%)", 1, 100, 50)
            p["ch"] = st.slider("Height (%)", 1, 100, 50)
        elif operation == "Draw Shapes":
            all_shapes = ["Rectangle", "Circle", "Line", "Polygon"]
            p["shapes"] = st.multiselect("Shapes", all_shapes, default=all_shapes)
            p["thickness"] = st.slider("Thickness", 1, 20, 3)
        elif operation == "Brightness / Contrast":
            p["brightness"] = st.slider("Brightness", -100, 100, 30)
            p["contrast"] = st.slider("Contrast", 0.5, 3.0, 1.2, step=0.05)

        if operation in ("Draw Shapes", "Add Text"):
            p["color"] = st.color_picker("Color", "#00ff00")
        if operation == "Add Text":
            p["text"] = st.text_input("Text", ops.signature_text("Your Name"))

        apply = st.button("Apply", type="primary")

        if upload is not None:
            bgr = decode_upload(upload.getvalue())
            if bgr is None:
                st.error("Couldn't read that file as an image.")
                return
            show(bgr, f"Original — {bgr.shape[1]}x{bgr.shape[0]}")

    with right:
        if not apply:
            st.info("Results show up here after you hit **Apply**.")
            return
        if upload is None:
            st.error("Upload an image first.")
            return

        try:
            out = apply_operation(bgr, operation, p)
        except ValueError as e:
            st.error(str(e))
            return

        show(out, "Processed preview")
        show(ops.side_by_side(bgr, out, ("Original", operation)), "Original vs processed")

        os.makedirs(OUTPUT, exist_ok=True)
        fname = os.path.join(OUTPUT, f"{operation.split()[0].lower()}_{int(time.time())}.png")
        ops.save_image(out, fname)  # also saved server-side

        ok, buf = cv2.imencode(".png", out)
        if ok:
            st.download_button("Download processed image", buf.tobytes(),
                               file_name=os.path.basename(fname), mime="image/png")

        h, w = out.shape[:2]
        ch = 1 if out.ndim == 2 else out.shape[2]
        st.markdown(f"**{operation}** → {w}x{h}, {ch} channel(s). "
                    f"Saved to `{os.path.relpath(fname, ROOT)}`")


if __name__ == "__main__":
    main()
