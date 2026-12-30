"""OpenCV segmentation. Input is RGB. Masks use white for selected pixels."""

import cv2 as cv
import numpy as np

METHODS = ("Binary", "Adaptive", "Otsu")


def polarity(gray, target):
    if target != "Object":
        return "Dark" if target == "Ink" else "Light"
    edge = np.concatenate(
        [gray[:6].ravel(), gray[-6:].ravel(), gray[:, :6].ravel(), gray[:, -6:].ravel()]
    )
    return "Light" if np.median(edge) < 128 else "Dark"


def cleanup(mask, target):
    if target == "Ink":
        return mask
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5))
    closed = cv.morphologyEx(mask, cv.MORPH_CLOSE, kernel)
    if target == "Page":
        contours, _ = cv.findContours(closed, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        filled = np.zeros_like(mask)
        if contours:
            cv.drawContours(filled, [max(contours, key=cv.contourArea)], -1, 255, -1)
        return filled
    count, labels, stats, _ = cv.connectedComponentsWithStats(closed)
    if count <= 1:
        return closed
    biggest = 1 + np.argmax(stats[1:, cv.CC_STAT_AREA])
    return (labels == biggest).astype("uint8") * 255


def segment(rgb, target="Object", direction="Auto", threshold=127, window=35, offset=8):
    gray = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
    direction = polarity(gray, target) if direction == "Auto" else direction
    flag = cv.THRESH_BINARY_INV if direction == "Dark" else cv.THRESH_BINARY
    _, binary = cv.threshold(gray, threshold, 255, flag)
    # Light objects need a value above local mean + offset.
    adaptive = cv.adaptiveThreshold(
        gray,
        255,
        cv.ADAPTIVE_THRESH_GAUSSIAN_C,
        flag,
        window,
        offset if direction == "Dark" else -offset,
    )
    level, otsu = cv.threshold(gray, 0, 255, flag | cv.THRESH_OTSU)
    raw = dict(zip(METHODS, (binary, adaptive, otsu)))
    masks = {method: cleanup(m, target) for method, m in raw.items()}
    return gray, raw, masks, int(level), direction


def watershed(rgb, mask):
    """Seed separate regions at peaks of distance from the mask boundary."""
    if not np.any(mask) or np.all(mask):
        return rgb.copy(), 0
    dist = cv.distanceTransform(mask, cv.DIST_L2, 5)
    size = max(5, int(dist.max() * 0.65) * 2 + 1)
    peaks = (
        (dist >= cv.dilate(dist, np.ones((size, size), np.uint8)))
        & (dist > 0.35 * dist.max())
    ).astype(np.uint8)
    # Grow the peak seeds before flooding to reduce sensitivity to JPEG noise.
    radius = min(101, max(1, int(dist.max() * 0.70)))
    peaks = (cv.distanceTransform(1 - peaks, cv.DIST_L2, 5) <= radius).astype(np.uint8)
    peaks[mask == 0] = 0
    _, markers = cv.connectedComponents(peaks)
    markers = markers + 1
    markers[(peaks == 0) & (mask > 0)] = 0
    cv.watershed(cv.GaussianBlur(rgb, (5, 5), 0), markers)
    result = rgb.copy()
    colors = np.array([[33, 199, 173], [255, 166, 61], [126, 120, 255], [224, 65, 116]])
    inside = (markers > 1) & (mask > 0)
    result[inside] = (
        0.36 * rgb[inside] + 0.64 * colors[(markers[inside] - 2) % len(colors)]
    )
    result[(markers == -1) & (mask > 0)] = (255, 255, 255)
    return result, len(np.unique(markers[inside]))


def iou(mask, truth):
    union = np.count_nonzero((mask > 0) | (truth > 0))
    return np.count_nonzero((mask > 0) & (truth > 0)) / union if union else 1.0


def cutout(rgb, mask):
    return np.dstack((cv.bitwise_and(rgb, rgb, mask=mask), mask))
