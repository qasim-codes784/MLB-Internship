"""Core pipeline for the Document Boundary Detection Tool (Day 14).

Shared by app.py (Streamlit UI) and batch_process.py (challenge task).
"""
import cv2
import numpy as np


def to_gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def resize_for_processing(img, max_side=1000):
    """Shrink big phone photos so thresholds behave the same on every image."""
    h, w = img.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale < 1.0:
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return img, scale


def auto_canny(gray, sigma=0.33):
    """Pick Canny thresholds from the image median (works across lighting conditions)."""
    v = np.median(gray)
    lower = int(max(0, (1.0 - sigma) * v))
    upper = int(min(255, (1.0 + sigma) * v))
    return cv2.Canny(gray, lower, upper), (lower, upper)


def order_points(pts):
    """Return corners as top-left, top-right, bottom-right, bottom-left."""
    pts = pts.reshape(4, 2).astype("float32")
    rect = np.zeros((4, 2), dtype="float32")
    s, d = pts.sum(axis=1), np.diff(pts, axis=1).ravel()
    rect[0], rect[2] = pts[np.argmin(s)], pts[np.argmax(s)]
    rect[1], rect[3] = pts[np.argmin(d)], pts[np.argmax(d)]
    return rect


def four_point_warp(img, pts):
    """Bonus: top-down 'scanned' view of the detected document."""
    rect = order_points(pts)
    tl, tr, br, bl = rect
    w = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
    h = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype="float32")
    M = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(img, M, (w, h))


def _otsu_edges(blurred):
    """Fallback edge map: binarise page vs background, then take the outline."""
    _, th = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return cv2.morphologyEx(th, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))


def _find_quad(morph, img_area, min_area_ratio):
    """Largest contour -> 4-point polygon (approxPolyDP), else minAreaRect fallback."""
    contours, _ = cv2.findContours(morph, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5]
    for c in contours:
        if cv2.contourArea(c) < min_area_ratio * img_area:
            break
        peri = cv2.arcLength(c, True)
        for eps in (0.02, 0.03, 0.04, 0.05):
            approx = cv2.approxPolyDP(c, eps * peri, True)
            if len(approx) == 4 and cv2.isContourConvex(approx):
                return approx, f"approxPolyDP eps={eps}"
    if contours and cv2.contourArea(contours[0]) >= min_area_ratio * img_area:
        box = cv2.boxPoints(cv2.minAreaRect(contours[0]))
        return box.reshape(4, 1, 2).astype(np.int32), "minAreaRect fallback"
    return None, None


def detect_document(
    img,
    blur_ksize=5,
    canny_low=None,
    canny_high=None,
    morph_op="close",
    morph_ksize=5,
    morph_iter=2,
    use_clahe=True,
    min_area_ratio=0.15,
):
    """Run the full pipeline. Returns a dict with every intermediate stage.

    canny_low / canny_high = None -> automatic thresholds with a fallback chain:
        auto (median) Canny -> low fixed Canny (20, 60) -> Otsu threshold outline.
    morph_op: 'close' | 'dilate' | 'open' | 'none'
    """
    small, scale = resize_for_processing(img)
    gray = to_gray(small)

    # CLAHE evens out shadows / uneven lighting before edge detection
    if use_clahe:
        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)

    k = blur_ksize if blur_ksize % 2 == 1 else blur_ksize + 1
    blurred = cv2.GaussianBlur(gray, (k, k), 0)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (morph_ksize, morph_ksize))
    ops = {
        "close": lambda e: cv2.morphologyEx(e, cv2.MORPH_CLOSE, kernel, iterations=morph_iter),
        "dilate": lambda e: cv2.dilate(e, kernel, iterations=morph_iter),
        "open": lambda e: cv2.morphologyEx(e, cv2.MORPH_OPEN, kernel, iterations=morph_iter),
        "none": lambda e: e.copy(),
    }
    img_area = small.shape[0] * small.shape[1]

    if canny_low is None or canny_high is None:
        auto_edges, auto_thr = auto_canny(blurred)
        strategies = [
            ("auto Canny", lambda: auto_edges, auto_thr),
            ("low Canny", lambda: cv2.Canny(blurred, 20, 60), (20, 60)),
            ("Otsu", lambda: _otsu_edges(blurred), ("otsu", "otsu")),
        ]
    else:
        strategies = [("manual Canny", lambda: cv2.Canny(blurred, canny_low, canny_high),
                       (canny_low, canny_high))]

    first, quad, method = None, None, "not found"
    for label, make_edges, thr in strategies:
        edges = make_edges()
        morph = ops[morph_op](edges)
        if first is None:
            first = (edges, morph, thr)
        quad, how = _find_quad(morph, img_area, min_area_ratio)
        if quad is not None:
            method = f"{label} + {how}"
            break
    if quad is None:
        edges, morph, thr = first

    result = img.copy()
    quad_full = None
    if quad is not None:
        quad_full = (quad.astype("float32") / scale).astype(np.int32)
        thick = max(3, int(max(img.shape[:2]) / 250))
        cv2.drawContours(result, [quad_full], -1, (0, 255, 0), thick)
        for (x, y) in quad_full.reshape(4, 2):
            cv2.circle(result, (int(x), int(y)), thick * 3, (0, 0, 255), -1)

    return {
        "gray": gray,
        "blurred": blurred,
        "edges": edges,
        "morph": morph,
        "result": result,
        "quad": quad_full,
        "warped": four_point_warp(img, quad_full) if quad_full is not None else None,
        "canny_thresholds": thr,
        "method": method,
    }
