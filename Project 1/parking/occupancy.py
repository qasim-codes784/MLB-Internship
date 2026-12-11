"""Per-slot occupancy decision: classical CV features fused with YOLO.

Classical evidence (works with no model at all):
  * edge density    - cars are full of edges, asphalt is not (Canny)
  * blob coverage   - edges closed by morphology into one solid contour
  * texture         - grey-level std of the perspective-warped slot patch
  * colour distance - LAB distance from the lot's own asphalt colour
  * reference diff  - change vs an empty-lot frame, when one is given

YOLO evidence: how much of the slot polygon a vehicle box covers, plus
whether the box's centre falls in the slot.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import cv2
import numpy as np

from . import preprocess as pp
from .slots import Slot


@dataclass
class SlotResult:
    id: int
    occupied: bool
    score: float          # 0..1 final confidence that the slot is occupied
    classical: float      # 0..1 classical-only score
    yolo: float           # 0..1 YOLO coverage (or -1 when YOLO is off)
    edge_density: float
    blob_ratio: float
    texture: float
    color_dist: float
    ref_diff: float

    def to_dict(self):
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in asdict(self).items()}


class FrameMaps:
    """Whole-frame maps computed once and sampled per slot.

    Every classical feature is measured *relative to this lot's own asphalt*
    (pixels outside all slots), so the same thresholds work for a sunny
    aerial view and a cloudy CCTV view.
    """

    def __init__(self, img: np.ndarray, slots: list[Slot], reference: np.ndarray | None):
        self.enh = pp.enhance(img)
        self.gray = pp.to_gray(self.enh)
        self.lab = cv2.cvtColor(self.enh, cv2.COLOR_BGR2LAB).astype(np.float32)
        paint = cv2.dilate(pp.paint_mask(img), np.ones((5, 5), np.uint8))

        g = cv2.GaussianBlur(pp.to_gray(img), (3, 3), 0).astype(np.float32)
        mu = cv2.blur(g, (9, 9))
        # coefficient of variation (std / mean): shadows scale both, so it cancels out
        self.local_std = np.sqrt(np.maximum(cv2.blur(g * g, (9, 9)) - mu * mu, 0)) / (mu + 10.0)

        e = cv2.Canny(cv2.GaussianBlur(pp.to_gray(img), (5, 5), 0), 60, 150)
        e[paint > 0] = 0                               # painted lines are not cars
        self.edges = e
        self.closed = pp.morph_close_open(e, close_k=5, open_k=3)

        # asphalt = pixels outside every slot, away from paint
        outside = np.full(img.shape[:2], 255, np.uint8)
        for s in slots:
            cv2.fillConvexPoly(outside, np.int32(s.poly), 0)
        outside[paint > 0] = 0
        sel = outside > 0 if (outside > 0).sum() > 500 else np.ones(img.shape[:2], bool)
        self.asphalt = np.median(self.lab[sel], axis=0)
        # keep only asphalt-coloured outside pixels for the baselines (drops grass/trees)
        close = np.linalg.norm(self.lab[..., 1:] - self.asphalt[1:], axis=-1) < 8
        base = sel & close if (sel & close).sum() > 500 else sel
        self.std_base = float(np.median(self.local_std[base])) + 1e-3
        self.edge_base = float((self.edges[base] > 0).mean()) + 0.01

        self.ref_gray = self.ref_diff = None
        if reference is not None:
            ref = cv2.resize(reference, (img.shape[1], img.shape[0]))
            self.ref_gray = pp.to_gray(pp.enhance(ref))
            self.ref_diff = cv2.GaussianBlur(cv2.absdiff(self.gray, self.ref_gray), (5, 5), 0)


def _poly_roi(shape, poly):
    """Bounding-box slice of a polygon plus its mask inside that box.

    Working on the slot's own crop (not a full-frame mask) keeps per-slot cost
    tiny, which matters for 400+ slots on 1080p video frames.
    """
    H, W = shape[:2]
    q = np.int32(np.round(poly))
    x0, y0 = max(0, q[:, 0].min()), max(0, q[:, 1].min())
    x1, y1 = min(W, q[:, 0].max() + 1), min(H, q[:, 1].max() + 1)
    if x1 <= x0 or y1 <= y0:
        return (slice(0, 1), slice(0, 1)), np.zeros((1, 1), bool)
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillConvexPoly(m, q - [x0, y0], 255)
    return (slice(y0, y1), slice(x0, x1)), m > 0


def classical_features(maps: FrameMaps, slot: Slot) -> dict:
    inner = pp.inset_quad(slot.poly, 0.12)
    roi, m = _poly_roi(maps.gray.shape, inner)
    if not m.any():
        m[...] = True
    area = max(1, int(m.sum()))

    # 1) edges vs the asphalt's own edge level
    edge_density = float((maps.edges[roi][m] > 0).mean()) / maps.edge_base

    # 2) largest morphologically-closed contour, as a share of the slot
    blob = cv2.bitwise_and(maps.closed[roi], m.astype(np.uint8) * 255)
    cnts, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    blob_ratio = 0.0
    if cnts:
        hull = cv2.convexHull(max(cnts, key=cv2.contourArea))
        blob_ratio = min(1.0, cv2.contourArea(hull) / area)

    # 3) texture: share of pixels much busier than plain asphalt
    texture = float((maps.local_std[roi][m] > 6.0 * maps.std_base).mean())

    # 4) colour: share of pixels whose chroma or brightness is far from asphalt
    lab = maps.lab[roi][m]
    chroma = np.linalg.norm(lab[:, 1:] - maps.asphalt[1:], axis=1)
    light = np.abs(lab[:, 0] - maps.asphalt[0])
    color_dist = float(((chroma > 15) | (light > 70)).mean())

    ref_diff = -1.0
    if maps.ref_diff is not None:
        ref_diff = float((maps.ref_diff[roi][m] > 30).mean())
    return dict(edge_density=edge_density, blob_ratio=blob_ratio, texture=texture,
                color_dist=color_dist, ref_diff=ref_diff)


def classical_score(f: dict) -> float:
    s = (0.45 * min(1.0, f["texture"] / 0.30)
         + 0.35 * min(1.0, f["color_dist"] / 0.60)
         + 0.10 * min(1.0, f["edge_density"] / 3.0)
         + 0.10 * f["blob_ratio"])
    if f["ref_diff"] >= 0:                      # an empty reference is strong evidence
        s = 0.4 * s + 0.6 * min(1.0, f["ref_diff"] / 0.35)
    return float(np.clip(s, 0, 1))


def yolo_coverage(slot: Slot, boxes: np.ndarray, footprint: float = 0.5) -> float:
    """How strongly YOLO says this slot holds a vehicle (0..1).

    In oblique CCTV views a car's box also covers the slot behind it (roof
    and windows stick up in the image), so only the bottom part of each box,
    its ground footprint, is compared with the slot polygon.
    """
    if boxes is None or len(boxes) == 0:
        return 0.0
    poly = np.float32(slot.poly)
    best = 0.0
    for x0, y0, x1, y1 in boxes:
        fy0 = y1 - footprint * (y1 - y0)
        rect = np.float32([[x0, fy0], [x1, fy0], [x1, y1], [x0, y1]])
        inter, _ = cv2.intersectConvexConvex(poly, rect)
        foot_area = max((x1 - x0) * (y1 - fy0), 1.0)
        cov = inter / max(1.0, min(slot.area, foot_area))     # intersection over the smaller
        centre = (float((x0 + x1) / 2), float((fy0 + y1) / 2))
        if cv2.pointPolygonTest(poly.reshape(-1, 1, 2), centre, False) >= 0:
            cov += 0.25
        best = max(best, cov)
    return float(min(1.0, best))


def texture_split(textures, lo: float = 0.35, hi: float = 0.75) -> float:
    """Otsu split of the per-slot texture values of one frame.

    A big top-down lot has hundreds of slots, so their texture values form two
    clear groups (bare bays vs cars). The split adapts the classical score to
    this camera's resolution, paving and painted symbols. Clamped so a lot
    that is almost all full or all empty cannot drag it to an extreme.
    """
    t = np.clip(np.float32(textures) * 255, 0, 255).astype(np.uint8).reshape(-1, 1)
    if len(t) < 20:
        return 0.5 * (lo + hi)
    otsu, _ = cv2.threshold(t, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return float(np.clip(otsu / 255.0, lo, hi))


def adaptive_score(f: dict, split: float) -> float:
    """Classical score around a per-camera texture split (see texture_split)."""
    s = 0.5 + (f["texture"] - split) / 0.4
    s = 0.85 * s + 0.15 * min(1.0, f["edge_density"] / 3.0)
    if f["ref_diff"] >= 0:
        s = 0.4 * s + 0.6 * min(1.0, f["ref_diff"] / 0.35)
    return float(np.clip(s, 0, 1))


def decide(maps: FrameMaps, slots: list[Slot], boxes: np.ndarray | None,
           mode: str = "hybrid", thr: float = 0.5,
           tex_split: float | None = None) -> list[SlotResult]:
    """tex_split: use the adaptive texture score (video / big aerial lots)."""
    out = []
    for s in slots:
        f = classical_features(maps, s)
        c = classical_score(f) if tex_split is None else adaptive_score(f, tex_split)
        y = yolo_coverage(s, boxes) if boxes is not None else -1.0
        if mode == "classical" or y < 0:
            score = c
        elif mode == "yolo":
            score = y
        else:  # hybrid: YOLO leads, classical CV breaks ties and rescues misses
            score = 0.65 * y + 0.35 * c
            if y < 0.2 and c > 0.75:            # strong classical evidence, missed box
                score = max(score, c - 0.15)
        out.append(SlotResult(s.id, score >= thr, score, c, y, **f))
    return out
