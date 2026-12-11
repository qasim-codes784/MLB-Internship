"""Image preprocessing, enhancement and the classical CV building blocks.

Everything here is plain OpenCV: CLAHE contrast enhancement, denoising,
perspective warping of a slot to a flat patch, Canny edges, morphology and
contour extraction.
"""
from __future__ import annotations

import cv2
import numpy as np


def enhance(img: np.ndarray, clip: float = 2.0, grid: int = 8) -> np.ndarray:
    """Equalise lighting: CLAHE on the L channel of LAB, then a light denoise.

    Parking lots mix hard shadows and bright sun, so global histogram
    equalisation blows out the sunny half. CLAHE works per tile instead.
    """
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid)).apply(l)
    out = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)
    return cv2.bilateralFilter(out, d=5, sigmaColor=40, sigmaSpace=5)


def to_gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def edges(gray: np.ndarray, sigma: float = 0.33) -> np.ndarray:
    """Canny with thresholds picked from the median intensity (auto-Canny)."""
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    v = float(np.median(blur))
    lo = int(max(10, (1.0 - sigma) * v))
    hi = int(min(255, max(lo + 30, (1.0 + sigma) * v)))
    return cv2.Canny(blur, lo, hi)


def morph_close_open(mask: np.ndarray, close_k: int = 5, open_k: int = 3) -> np.ndarray:
    """Close joins broken car outlines into blobs, open removes speckle."""
    k1 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k))
    k2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_k, open_k))
    m = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k1, iterations=2)
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, k2)


def paint_mask(img: np.ndarray) -> np.ndarray:
    """Bright, unsaturated, thin structures = painted slot lines.

    White top-hat keeps thin bright marks and drops big bright car roofs.
    """
    gray = to_gray(img)
    sat = cv2.cvtColor(img, cv2.COLOR_BGR2HLS)[..., 2]
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT,
                              cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11)))
    m = ((tophat > 35) & (sat < 70)).astype(np.uint8) * 255
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))


def warp_quad(img: np.ndarray, quad: np.ndarray, size=(48, 96)) -> np.ndarray:
    """Perspective-warp a 4-point slot polygon to a fixed upright rectangle.

    The first edge of the quad (p0->p1) is the slot's front/width edge, so
    the output is width x depth regardless of camera angle.
    """
    w, h = size
    dst = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    M = cv2.getPerspectiveTransform(np.float32(quad), dst)
    return cv2.warpPerspective(img, M, (w, h), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE)


def inset_quad(quad: np.ndarray, ratio: float = 0.15) -> np.ndarray:
    """Shrink a polygon toward its centroid so painted borders stay out."""
    q = np.float32(quad)
    c = q.mean(axis=0)
    return c + (q - c) * (1.0 - ratio)
