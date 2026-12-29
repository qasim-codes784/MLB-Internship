"""RGB images at the boundaries, single-channel arrays for detection."""

import cv2 as cv
import numpy as np

LIMIT = 1200


def resize(rgb):
    if rgb is None or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Choose two RGB images.")
    scale = min(1, 1000 / max(rgb.shape[:2]))
    if scale < 1:
        h, w = rgb.shape[:2]
        rgb = cv.resize(
            rgb,
            (max(1, round(w * scale)), max(1, round(h * scale))),
            interpolation=cv.INTER_AREA,
        )
    return np.ascontiguousarray(rgb)


def harris(gray):
    response = cv.cornerHarris(np.float32(gray), 2, 3, 0.04)
    if response.max() <= 0:
        return []
    peaks = (response > 0.01 * response.max()) & (
        response == cv.dilate(response, np.ones((7, 7), np.uint8))
    )
    _, _, _, centers = cv.connectedComponentsWithStats(peaks.astype(np.uint8))
    return [cv.KeyPoint(float(x), float(y), 6) for x, y in centers[1:]]


def orb(gray, describe=True):
    if min(gray.shape) < 64:
        return [], None
    detector = cv.ORB_create(nfeatures=LIMIT)
    if describe:
        return detector.detectAndCompute(gray, None)
    return detector.detect(gray, None), None


def good_matches(a, b, ratio=0.75):
    if a is None or b is None or len(a) < 2 or len(b) < 2:
        return []
    bf = cv.BFMatcher(cv.NORM_HAMMING)

    def passed(x, y):
        return [m for m, n in bf.knnMatch(x, y, k=2) if m.distance < ratio * n.distance]

    reverse = {(m.trainIdx, m.queryIdx) for m in passed(b, a)}
    return sorted(
        [m for m in passed(a, b) if (m.queryIdx, m.trainIdx) in reverse],
        key=lambda m: m.distance,
    )


def overlay(img, kps, color):
    return cv.drawKeypoints(
        img, kps, None, color=color, flags=cv.DRAW_MATCHES_FLAGS_DEFAULT
    )


def draw(images, kps, good, limit=50):
    a, b = images
    h = max(a.shape[0], b.shape[0])
    offset = a.shape[1] + 32
    out = np.full((h, offset + b.shape[1], 3), (15, 24, 40), np.uint8)
    out[: a.shape[0], : a.shape[1]] = a
    out[: b.shape[0], offset:] = b
    for i, m in enumerate(good[:limit]):
        p = tuple(round(v) for v in kps[0][m.queryIdx].pt)
        x, y = kps[1][m.trainIdx].pt
        q = (round(x) + offset, round(y))
        c = [(73, 255, 201), (255, 205, 74), (122, 215, 255)][i % 3]
        cv.line(out, p, q, c, 1, cv.LINE_AA)
        for point in (p, q):
            cv.circle(out, point, 4, (9, 19, 33), -1, cv.LINE_AA)
            cv.circle(out, point, 3, c, -1, cv.LINE_AA)
    return out


def analyze(a, b, ratio=0.75):
    images = [resize(a), resize(b)]
    gray = [cv.cvtColor(img, cv.COLOR_RGB2GRAY) for img in images]
    points, desc = zip(*(orb(g) for g in gray))
    return images, points, good_matches(*desc, ratio), [harris(g) for g in gray]
