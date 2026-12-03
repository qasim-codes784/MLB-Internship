"""
Document enhancement pipeline shared by 03_document_enhancer.py,
04_evaluate.py and app.py.

Steps:
    1. find the 4 page corners and correct the perspective
    2. convert to grayscale
    3. reduce noise (median, Gaussian or bilateral)
    4. even out brightness (shadow removal) and fix contrast
    5. sharpen
"""

from dataclasses import dataclass

import cv2
import numpy as np


# ----------------------------------------------------------- settings
@dataclass
class Settings:
    correct_perspective: bool = True
    denoise: str = "Median"              # "None", "Gaussian", "Median", "Bilateral", "Median + Bilateral"
    remove_shadows: bool = True          # brightness normalisation against the page background
    brightness: int = 0                  # beta added to every pixel, -100..100
    auto_contrast: bool = True           # percentile contrast stretch
    contrast: float = 1.0                # alpha multiplier, 0.5..3.0
    clahe: bool = False                  # local contrast (CLAHE); off by default, it boosts paper grain
    sharpen: float = 1.0                 # 0 = off, 1 = normal, 2 = strong
    scan_mode: bool = False              # black and white output (adaptive threshold)


DENOISE_OPTIONS = ["None", "Gaussian", "Median", "Bilateral", "Median + Bilateral"]


# ----------------------------------------------------------- perspective
def order_points(pts):
    """Return the corners as top-left, top-right, bottom-right, bottom-left."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()  # y - x
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)],
                     pts[np.argmax(s)], pts[np.argmax(d)]], dtype=np.float32)


def _quad_from_contour(cnt):
    """Return (quad, exact). exact=False means a rotated-rectangle fallback was used."""
    peri = cv2.arcLength(cnt, True)
    for eps in (0.02, 0.03, 0.04, 0.05):
        approx = cv2.approxPolyDP(cnt, eps * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            return approx.reshape(4, 2), True
    # fallback: the smallest rotated rectangle around the contour
    return cv2.boxPoints(cv2.minAreaRect(cnt)), False


def find_document_corners(image, min_area_ratio=0.15):
    """
    Detect the page in a photo. Returns 4 ordered corners in the coordinates
    of the input image, or None if no page-sized shape was found.

    Two masks are tried: Canny edges (works on most backgrounds) and an Otsu
    threshold (works when the page is much brighter than the desk).
    """
    h, w = image.shape[:2]
    scale = 800.0 / max(h, w)
    small = cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    area_min = min_area_ratio * small.shape[0] * small.shape[1]

    edges = cv2.Canny(gray, 40, 120)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=2)

    _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    otsu = cv2.morphologyEx(otsu, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))

    # Candidates: (exact 4-corner shape?, area, quad). A real 4-corner outline
    # always beats a rotated-rectangle guess, because a shadow can cut the
    # page into an odd shape whose bounding box is larger than the page.
    candidates = []
    for mask in (edges, otsu):
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:5]:
            area = cv2.contourArea(c)
            # skip tiny shapes and the frame border itself
            if area < area_min or area > 0.98 * small.shape[0] * small.shape[1]:
                continue
            quad, exact = _quad_from_contour(c)
            candidates.append((exact, cv2.contourArea(quad.astype(np.float32)), quad))
            break  # the largest valid contour of each mask is enough
    if not candidates:
        return None
    best = max(candidates, key=lambda t: (t[0], t[1]))[2]
    return order_points(best / scale)


def warp_document(image, corners):
    """Four-point perspective transform: map the page corners to a flat rectangle."""
    tl, tr, br, bl = order_points(corners)
    width = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
    height = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
    dst = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], np.float32)
    M = cv2.getPerspectiveTransform(np.array([tl, tr, br, bl], np.float32), dst)
    flat = cv2.warpPerspective(image, M, (width, height), flags=cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_REPLICATE)
    # trim a thin strip so no desk pixels survive along the page edge
    m = max(2, int(0.006 * min(width, height)))
    return flat[m:-m, m:-m]


def draw_corners(image, corners, color=(0, 220, 0)):
    out = image.copy()
    thick = max(2, image.shape[1] // 250)
    if corners is not None:
        pts = corners.astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(out, [pts], True, color, thick)
        for p in corners.astype(int):
            cv2.circle(out, tuple(p), thick * 4, (0, 0, 255), -1)
    return out


# ----------------------------------------------------------- enhancement
def to_gray(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image.copy()


def reduce_noise(gray, method):
    if method == "Gaussian":
        return cv2.GaussianBlur(gray, (5, 5), 0)
    if method == "Median":
        return cv2.medianBlur(gray, 3)
    if method == "Bilateral":
        return cv2.bilateralFilter(gray, 9, 50, 50)
    if method == "Median + Bilateral":
        return cv2.bilateralFilter(cv2.medianBlur(gray, 3), 9, 50, 50)
    return gray


def remove_shadows(gray):
    """
    Divide the image by an estimate of its background (paper + light).
    Dilation erases the dark text, a large median blur gives the smooth
    lighting map, and division makes the paper evenly white again.
    """
    # The dilation must be wider than the thickest dark element (bold titles,
    # chart bars), otherwise those get treated as "shadow" and turn hollow.
    side = min(gray.shape)
    d = max(7, side // 35)
    k = max(21, (side // 10) | 1)
    background = cv2.dilate(gray, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d)))
    background = cv2.medianBlur(background, k)
    norm = cv2.divide(gray, background, scale=255)
    return norm


def auto_contrast(gray, low_pct=0.5, high_pct=99.0):
    """
    Contrast stretch: the darkest 0.5 % of pixels become black and the
    brightest 1 % become white, everything in between is spread linearly.
    Faint grey text turns properly dark.
    """
    lo, hi = np.percentile(gray, [low_pct, high_pct])
    if hi - lo < 1:
        return gray
    out = (gray.astype(np.float32) - lo) * (255.0 / (hi - lo))
    return np.clip(out, 0, 255).astype(np.uint8)


def adjust_brightness_contrast(gray, alpha=1.0, beta=0):
    """new_pixel = alpha * pixel + beta, clipped to 0..255."""
    return cv2.convertScaleAbs(gray, alpha=alpha, beta=beta)


def apply_clahe(gray, clip=1.5, tiles=8):
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles, tiles)).apply(gray)


def sharpen(gray, amount=1.0):
    """Unsharp mask: original + amount * (original - blurred)."""
    if amount <= 0:
        return gray
    blurred = cv2.GaussianBlur(gray, (0, 0), 1.5)
    return cv2.addWeighted(gray, 1 + amount, blurred, -amount, 0)


def scan_bw(gray):
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY, 31, 15)


def enhance_document(image, s=Settings()):
    """
    Run the full pipeline. Returns a dict of every intermediate stage
    (useful for the app and the comparison figures) plus the detected corners.
    """
    stages = {"original": image}
    corners = find_document_corners(image) if s.correct_perspective else None
    stages["detected"] = draw_corners(image, corners)
    flat = warp_document(image, corners) if corners is not None else image
    stages["corrected"] = flat

    gray = to_gray(flat)
    stages["gray"] = gray

    den = reduce_noise(gray, s.denoise)
    stages["denoised"] = den

    bright = remove_shadows(den) if s.remove_shadows else den
    if s.auto_contrast:
        bright = auto_contrast(bright)
    bright = adjust_brightness_contrast(bright, s.contrast, s.brightness)
    if s.clahe:
        bright = apply_clahe(bright)
    stages["brightness_contrast"] = bright

    sharp = sharpen(bright, s.sharpen)
    stages["sharpened"] = sharp

    final = scan_bw(sharp) if s.scan_mode else sharp
    stages["final"] = final
    return stages, corners


# ----------------------------------------------------------- quality metrics
def quality_metrics(gray):
    """Simple no-reference numbers used in the README tables."""
    gray = to_gray(gray)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    # noise estimate: std of the difference from a median-filtered copy
    noise = float(np.std(gray.astype(np.float32) - cv2.medianBlur(gray, 3).astype(np.float32)))
    return {
        "brightness": float(gray.mean()),
        "contrast": float(gray.std()),
        "sharpness": float(lap.var()),
        "noise": noise,
    }
