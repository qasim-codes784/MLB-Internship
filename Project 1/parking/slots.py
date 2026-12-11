"""Parking-slot geometry: load/save, PKLot XML import, row templates, auto mode.

A slot is a 4-point polygon in image pixels, ordered so that p0->p1 is the
slot's width edge and p1->p2 runs along its depth. Every slot file stores
the image size it was drawn on, so it can be rescaled to any frame size.
"""
from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Slot:
    id: int
    poly: np.ndarray                      # (4, 2) float32
    gt_occupied: bool | None = None       # from PKLot XML when available
    meta: dict = field(default_factory=dict)

    @property
    def area(self) -> float:
        return float(cv2.contourArea(np.float32(self.poly)))

    @property
    def center(self) -> np.ndarray:
        return np.float32(self.poly).mean(axis=0)


# ----------------------------------------------------------------- I/O

def save_slots(slots: list[Slot], path: str | Path, image_size: tuple[int, int],
               source: str = "") -> None:
    data = {
        "image_size": list(image_size),           # [w, h]
        "source": source,
        "slots": [{"id": s.id, "poly": np.round(s.poly, 1).tolist(),
                   **({"gt_occupied": s.gt_occupied} if s.gt_occupied is not None else {})}
                  for s in slots],
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=1))


def load_slots(path: str | Path, target_size: tuple[int, int] | None = None) -> list[Slot]:
    data = json.loads(Path(path).read_text())
    slots = [Slot(d["id"], np.float32(d["poly"]), d.get("gt_occupied")) for d in data["slots"]]
    if target_size and tuple(data.get("image_size", target_size)) != tuple(target_size):
        sx = target_size[0] / data["image_size"][0]
        sy = target_size[1] / data["image_size"][1]
        for s in slots:
            s.poly = s.poly * np.float32([sx, sy])
    return slots


# ----------------------------------------------------- PKLot ground truth

def order_quad(pts: np.ndarray) -> np.ndarray:
    """Order 4 points so p0->p1 is the shorter (width) side."""
    pts = np.float32(pts)
    c = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    pts = pts[np.argsort(ang)]
    if np.linalg.norm(pts[0] - pts[1]) > np.linalg.norm(pts[1] - pts[2]):
        pts = np.roll(pts, -1, axis=0)
    return pts


def from_pklot_xml(path: str | Path) -> list[Slot]:
    """PKLot / CNRPark-style XML: <space id occupied><contour><point x y/>..."""
    root = ET.parse(path).getroot()
    slots = []
    for sp in root.iter("space"):
        pts = [(float(p.get("x")), float(p.get("y"))) for p in sp.iter("point")]
        if len(pts) < 4:
            rr = sp.find("rotatedRect")
            if rr is None:
                continue
            c, s, a = rr.find("center"), rr.find("size"), rr.find("angle")
            box = cv2.boxPoints(((float(c.get("x")), float(c.get("y"))),
                                 (float(s.get("w")), float(s.get("h"))), float(a.get("d"))))
            pts = box.tolist()
        if len(pts) > 4:   # reduce any contour to its min-area rectangle
            pts = cv2.boxPoints(cv2.minAreaRect(np.float32(pts))).tolist()
        occ = sp.get("occupied")
        slots.append(Slot(int(sp.get("id", len(slots) + 1)), order_quad(np.float32(pts)),
                          None if occ is None else occ == "1"))
    return slots


# ------------------------------------------------------- row templates

def _quad_to_slots(quad, n, start_id, cuts=None):
    """Split a row quad into n slots via a homography (perspective-correct).

    quad = [near_start, near_end, far_end, far_start]. `cuts` optionally
    gives explicit separator fractions (0..1) along the row.
    """
    quad = np.float32(quad)
    H = cv2.getPerspectiveTransform(np.float32([[0, 0], [1, 0], [1, 1], [0, 1]]), quad)
    ts = cuts if cuts is not None else np.linspace(0, 1, n + 1)
    out = []
    for i in range(len(ts) - 1):
        u = np.float32([[[ts[i], 0], [ts[i + 1], 0], [ts[i + 1], 1], [ts[i], 1]]])
        poly = cv2.perspectiveTransform(u, H)[0]
        out.append(Slot(start_id + i, poly))
    return out


def from_rows(spec: dict) -> list[Slot]:
    """Build slots from a row template (see data/slots/*_rows.json).

    Each row is either
      {"quad": [[x,y]*4], "n": 12}                 equal slots in world space
      {"near": [[x,y]...], "far": [[x,y]...]}      explicit separators
    """
    slots: list[Slot] = []
    for row in spec["rows"]:
        sid = len(slots) + 1
        if "near" in row:
            near, far = np.float32(row["near"]), np.float32(row["far"])
            for i in range(len(near) - 1):
                slots.append(Slot(sid + i, np.float32([near[i], near[i + 1], far[i + 1], far[i]])))
        else:
            slots += _quad_to_slots(row["quad"], int(row["n"]), sid, row.get("cuts"))
    return slots


# -------------------------------------------- automatic (from vehicles)

def from_vehicles(boxes: np.ndarray, img_shape, min_gap_ratio: float = 0.8) -> list[Slot]:
    """Infer slots from a busy frame: every parked car marks a slot, and gaps
    inside a row that are wide enough for a car become empty slots.

    boxes: (N, 4) xyxy vehicle boxes. Rows are found by clustering box
    centres along the axis perpendicular to the dominant row direction,
    so it works for horizontal rows (aerial) and vertical columns (CCTV).
    """
    if len(boxes) == 0:
        return []
    b = np.float32(boxes)
    cx, cy = (b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2
    w, h = b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]
    horizontal_rows = np.median(w) <= np.median(h)    # cars side by side along x
    key = cy if horizontal_rows else cx
    tol = 0.6 * float(np.median(h if horizontal_rows else w))

    order = np.argsort(key)
    rows, cur = [], [order[0]]
    for i in order[1:]:
        if key[i] - np.mean(key[cur]) <= tol:
            cur.append(i)
        else:
            rows.append(cur)
            cur = [i]
    rows.append(cur)

    slots: list[Slot] = []
    H, W = img_shape[:2]
    for r in rows:
        r = sorted(r, key=lambda i: cx[i] if horizontal_rows else cy[i])
        rb = b[r]
        boxes_out = [rb[0]]
        for prev, nxt in zip(rb[:-1], rb[1:]):
            if horizontal_rows:
                pitch = float(np.mean([prev[2] - prev[0], nxt[2] - nxt[0]]))
                gap = nxt[0] - prev[2]
                k = int(gap // pitch) if gap >= min_gap_ratio * pitch else 0
                y0, y1 = min(prev[1], nxt[1]), max(prev[3], nxt[3])
                for j in range(k):
                    x0 = prev[2] + j * gap / k
                    boxes_out.append(np.float32([x0, y0, x0 + gap / k, y1]))
            else:
                pitch = float(np.mean([prev[3] - prev[1], nxt[3] - nxt[1]]))
                gap = nxt[1] - prev[3]
                k = int(gap // pitch) if gap >= min_gap_ratio * pitch else 0
                x0, x1 = min(prev[0], nxt[0]), max(prev[2], nxt[2])
                for j in range(k):
                    y0 = prev[3] + j * gap / k
                    boxes_out.append(np.float32([x0, y0, x1, y0 + gap / k]))
            boxes_out.append(nxt)
        for bb in boxes_out:
            x0, y0, x1, y1 = np.clip(bb, 0, [W, H, W, H])
            slots.append(Slot(len(slots) + 1, np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])))
    return slots


def evaluate_against_gt(slots: list[Slot], pred: list[bool]) -> dict | None:
    """Accuracy / precision / recall against PKLot occupied flags, if present."""
    pairs = [(s.gt_occupied, p) for s, p in zip(slots, pred) if s.gt_occupied is not None]
    if not pairs:
        return None
    gt, pr = np.array(pairs, dtype=bool).T
    tp, tn = int((gt & pr).sum()), int((~gt & ~pr).sum())
    fp, fn = int((~gt & pr).sum()), int((gt & ~pr).sum())
    n = len(pairs)
    return {"n": n, "accuracy": (tp + tn) / n,
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0,
            "tp": tp, "tn": tn, "fp": fp, "fn": fn}


# ------------------------------------- automatic (from painted line markings)

def line_segments(img: np.ndarray, min_len: int = 25) -> np.ndarray:
    """Vertical painted separators in a top-down view, as (x, y0, y1) rows.

    White top-hat (bright, thin) + low saturation keeps paint and drops cars;
    an opening with a tall 1-px kernel keeps only the vertical strokes.
    """
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    sat = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 1]
    th = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)))
    m = ((th > 40) & (sat < 50)).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 18)))
    n, _, st, _ = cv2.connectedComponentsWithStats(m)
    keep = [(st[i, 0] + st[i, 2] / 2, st[i, 1], st[i, 1] + st[i, 3])
            for i in range(1, n) if st[i, 3] >= min_len and st[i, 2] <= 6]
    return np.float32(keep).reshape(-1, 3)


def _fit_grid(xs: np.ndarray, pitch: float) -> list[tuple[float, float]]:
    """Fit evenly spaced separators x = a + p*i to the detected strokes.

    Painted bays form a regular grid, so the fit searches pitch (+-15% of the
    guess) and phase for the grid that the most strokes sit on. Strokes off
    the grid (bright car edges) are ignored and lines hidden under cars are
    filled in. A least-squares fit on the inliers gives the final grid.
    """
    best = (-1, pitch, 0.0)
    for p in np.linspace(0.85 * pitch, 1.15 * pitch, 31):
        for ph in np.linspace(0, p, 40, endpoint=False):
            r = (xs - ph) / p
            n = int((np.abs(r - np.round(r)) < 0.12).sum())
            if n > best[0]:
                best = (n, p, ph)
    _, p, ph = best
    r = (xs - ph) / p
    ok = np.abs(r - np.round(r)) < 0.12
    if ok.sum() < 2:
        return []
    idx = np.round(r[ok])
    p, a = np.polyfit(idx, xs[ok], 1) if len(np.unique(idx)) >= 2 else (p, ph)
    return [(a + i * p, a + (i + 1) * p) for i in range(int(idx.min()), int(idx.max()))]


def from_line_markings(img: np.ndarray, spec: dict, aspect: float = 2.1) -> list[Slot]:
    """Slots of a top-down lot from its painted separator lines.

    `spec` lists rough parking blocks: {"box": [x0, y0, x1, y1], "rows": 2}.
    Only the block outlines are hand-drawn; every separator inside a block
    is found in the image. Gaps between neighbouring lines become slots; a
    gap k slot-widths wide (a line hidden under a car) becomes k slots, and
    a gap that is no multiple of the slot width (walkway, planter) is skipped.
    "rows": 2 splits back-to-back rows along the depth. The first pitch
    guess is depth / aspect (bay depth : width), so bright car edges between
    two lines cannot halve the pitch. Separators are
    snapped to an evenly spaced grid (see _fit_grid).
    """
    segs = line_segments(img)
    slots: list[Slot] = []
    for blk in spec["blocks"]:
        x0, y0, x1, y1 = map(float, blk["box"])
        rows = int(blk.get("rows", 1))
        ov = np.minimum(segs[:, 2], y1) - np.maximum(segs[:, 1], y0)
        inb = (segs[:, 0] >= x0) & (segs[:, 0] <= x1) & (ov > 0.4 * (segs[:, 2] - segs[:, 1]))
        xs = np.sort(segs[inb, 0])
        if len(xs) < 2:
            continue
        xs = xs[np.r_[True, np.diff(xs) > 6]]          # merge split strokes
        depth = (y1 - y0) / rows
        cells = _fit_grid(xs, blk.get("slot_width", depth / aspect))
        hr = (y1 - y0) / rows
        for r in range(rows):
            ya, yb = y0 + r * hr, y0 + (r + 1) * hr
            for xa, xb in cells:
                slots.append(Slot(len(slots) + 1,
                                  np.float32([[xa, ya], [xb, ya], [xb, yb], [xa, yb]])))
    return slots
