"""
image_ops.py - reusable OpenCV image operations.

Every function takes a NumPy image (BGR, as OpenCV loads it) and returns a NEW
image. Nothing here touches the original, so operations can be chained safely.
Used by: practice scripts, toolkit_cli.py, streamlit_app.py, challenge.py
"""
import os
from datetime import date

import cv2
import numpy as np


# ---------------------------------------------------------------- I/O + info
def load_image(path):
    """Read an image from disk (BGR). Raises instead of silently returning None."""
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return img


def save_image(img, path):
    """Save an image, creating the parent folder if needed."""
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    params = [cv2.IMWRITE_JPEG_QUALITY, 85] if path.lower().endswith((".jpg", ".jpeg")) else []
    if not cv2.imwrite(path, img, params):
        raise IOError(f"Could not write image: {path}")
    return path


def image_info(img, path=None):
    """Height, width, channels, dtype, pixel count and (if path given) file size."""
    h, w = img.shape[:2]
    channels = 1 if img.ndim == 2 else img.shape[2]
    info = {
        "height": h,
        "width": w,
        "channels": channels,
        "dtype": str(img.dtype),
        "total_pixels": h * w,
        "memory_bytes": img.nbytes,  # size once decoded in RAM
    }
    if path and os.path.exists(path):
        size = os.path.getsize(path)  # size on disk (compressed)
        info["file_size_bytes"] = size
        info["file_size_kb"] = round(size / 1024, 2)
    return info


def ensure_bgr(img):
    """Make grayscale (2-D) images 3-channel so colored drawings/text work on them."""
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img


# ---------------------------------------------------------------- color
def to_grayscale(img):
    """BGR -> single channel gray (weighted: 0.299R + 0.587G + 0.114B)."""
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def bgr_to_rgb(img):
    """Swap channel order B<->R. Needed before handing images to matplotlib/Streamlit/PIL."""
    return cv2.cvtColor(ensure_bgr(img), cv2.COLOR_BGR2RGB)


def adjust_brightness_contrast(img, brightness=0, contrast=1.0):
    """new_pixel = contrast * pixel + brightness, clipped to 0-255.
    brightness: -100..100, contrast: 0.5..3.0"""
    return cv2.convertScaleAbs(img, alpha=float(contrast), beta=float(brightness))


# ---------------------------------------------------------------- geometry
def resize_image(img, width=None, height=None, scale=None):
    """Resize by exact size, by one side (keeps aspect ratio), or by scale factor."""
    h, w = img.shape[:2]
    if scale is not None:
        new_w, new_h = int(w * scale), int(h * scale)
    elif width and height:
        new_w, new_h = int(width), int(height)
    elif width:
        new_w, new_h = int(width), int(h * width / w)
    elif height:
        new_w, new_h = int(w * height / h), int(height)
    else:
        return img.copy()
    new_w, new_h = max(1, new_w), max(1, new_h)
    # INTER_AREA is best for shrinking, INTER_CUBIC for enlarging
    interp = cv2.INTER_AREA if new_w * new_h < w * h else cv2.INTER_CUBIC
    return cv2.resize(img, (new_w, new_h), interpolation=interp)


def crop_image(img, x, y, w, h):
    """Crop with NumPy slicing img[y:y+h, x:x+w]. Coordinates are clamped to the image."""
    H, W = img.shape[:2]
    x1, y1 = max(0, int(x)), max(0, int(y))
    x2, y2 = min(W, int(x + w)), min(H, int(y + h))
    if x2 <= x1 or y2 <= y1:
        raise ValueError("Crop region is outside the image")
    return img[y1:y2, x1:x2].copy()


def crop_named_region(img, region="center"):
    """Handy presets: center, top_left, top_right, bottom_left, bottom_right."""
    H, W = img.shape[:2]
    hw, hh = W // 2, H // 2
    regions = {
        "center": (W // 4, H // 4, hw, hh),
        "top_left": (0, 0, hw, hh),
        "top_right": (hw, 0, W - hw, hh),
        "bottom_left": (0, hh, hw, H - hh),
        "bottom_right": (hw, hh, W - hw, H - hh),
    }
    return crop_image(img, *regions[region])


_ROTATIONS = {
    90: cv2.ROTATE_90_CLOCKWISE,
    180: cv2.ROTATE_180,
    270: cv2.ROTATE_90_COUNTERCLOCKWISE,
}


def rotate_image(img, angle):
    """90/180/270 use the lossless cv2.rotate. Any other angle uses an affine warp
    with an enlarged canvas so corners are not cut off. Angle is clockwise."""
    angle = int(angle) % 360
    if angle == 0:
        return img.copy()
    if angle in _ROTATIONS:
        return cv2.rotate(img, _ROTATIONS[angle])
    h, w = img.shape[:2]
    center = (w / 2, h / 2)
    M = cv2.getRotationMatrix2D(center, -angle, 1.0)  # OpenCV: positive = counter-clockwise
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    new_w, new_h = int(h * sin + w * cos), int(h * cos + w * sin)
    M[0, 2] += new_w / 2 - center[0]
    M[1, 2] += new_h / 2 - center[1]
    return cv2.warpAffine(img, M, (new_w, new_h))


_FLIPS = {"horizontal": 1, "vertical": 0, "both": -1}


def flip_image(img, mode="horizontal"):
    """horizontal = mirror left/right (1), vertical = upside down (0), both = (-1)."""
    return cv2.flip(img, _FLIPS[mode])


# ---------------------------------------------------------------- drawing
def draw_shapes(img, shapes=("rectangle", "circle", "line", "polygon"),
                color=(0, 255, 0), thickness=3):
    """Draw shapes positioned relative to image size, so it works on any resolution."""
    out = ensure_bgr(img).copy()
    H, W = out.shape[:2]
    t = max(1, int(thickness))
    if "rectangle" in shapes:
        cv2.rectangle(out, (int(W * .08), int(H * .08)), (int(W * .40), int(H * .40)), color, t)
    if "circle" in shapes:
        cv2.circle(out, (int(W * .70), int(H * .28)), int(min(W, H) * .16), color, t)
    if "line" in shapes:
        cv2.line(out, (int(W * .05), int(H * .92)), (int(W * .95), int(H * .55)), color, t)
    if "polygon" in shapes:
        pts = np.array([[W * .25, H * .55], [W * .40, H * .62], [W * .36, H * .85],
                        [W * .14, H * .85], [W * .10, H * .62]], np.int32).reshape(-1, 1, 2)
        cv2.polylines(out, [pts], isClosed=True, color=color, thickness=t)
    return out


def add_text(img, text, position=None, color=(255, 255, 255), font_scale=None,
             thickness=2, background=True):
    """Put text on the image. Font scale auto-fits the width; optional dark box behind it."""
    out = ensure_bgr(img).copy()
    H, W = out.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    if font_scale is None:
        font_scale = max(0.4, W / 900)
        # shrink until the text fits inside 90% of the width
        while font_scale > 0.3 and cv2.getTextSize(text, font, font_scale, thickness)[0][0] > W * .9:
            font_scale -= 0.05
    (tw, th), base = cv2.getTextSize(text, font, font_scale, thickness)
    x, y = position if position else (int(W * .03), H - int(H * .04))
    if background:
        cv2.rectangle(out, (x - 6, y - th - 8), (x + tw + 6, y + base + 4), (0, 0, 0), -1)
    cv2.putText(out, text, (x, y), font, font_scale, color, thickness, cv2.LINE_AA)
    return out


def signature_text(name):
    return f"{name} | {date.today().strftime('%d %b %Y')}"


# ---------------------------------------------------------------- comparison
def side_by_side(original, processed, labels=("Original", "Processed")):
    """Put two images next to each other at the same height, each with a label."""
    a, b = ensure_bgr(original), ensure_bgr(processed)
    h = min(a.shape[0], b.shape[0], 600)
    a, b = resize_image(a, height=h), resize_image(b, height=h)
    gap = np.full((h, 10, 3), 255, np.uint8)
    combo = np.hstack([a, gap, b])
    combo = add_text(combo, labels[0], position=(10, 30), font_scale=0.8)
    combo = add_text(combo, labels[1], position=(a.shape[1] + 20, 30), font_scale=0.8)
    return combo


def bgr_vs_rgb_demo(img):
    """Shows what goes wrong when a BGR array is treated as RGB (red and blue swap)."""
    wrong = img[:, :, ::-1].copy()  # what you'd see if BGR is displayed as RGB
    return side_by_side(img, wrong, ("Correct (BGR read as BGR)", "Wrong (BGR shown as RGB)"))
