"""Drawing: coloured slot overlays, vehicle boxes, stats panel, debug montage."""
from __future__ import annotations

import cv2
import numpy as np

GREEN, RED, CYAN, WHITE, BLACK = (60, 200, 60), (40, 40, 230), (255, 200, 0), (255, 255, 255), (0, 0, 0)


def annotate(img, slots, results, boxes=None, title="", show_ids=True):
    out = img.copy()
    overlay = img.copy()
    for s, r in zip(slots, results):
        col = RED if r.occupied else GREEN
        cv2.fillPoly(overlay, [np.int32(s.poly)], col)
    out = cv2.addWeighted(overlay, 0.35, out, 0.65, 0)
    for s, r in zip(slots, results):
        col = RED if r.occupied else GREEN
        cv2.polylines(out, [np.int32(s.poly)], True, col, 1 if s.area < 1500 else 2, cv2.LINE_AA)
        if show_ids and s.area > 900:
            c = tuple(np.int32(s.center))
            cv2.putText(out, str(s.id), c, cv2.FONT_HERSHEY_SIMPLEX, 0.35, WHITE, 1, cv2.LINE_AA)
    if boxes is not None:
        for x0, y0, x1, y1 in np.int32(boxes):
            cv2.rectangle(out, (x0, y0), (x1, y1), CYAN, 1, cv2.LINE_AA)
    return stats_panel(out, results, title)


def stats(results) -> dict:
    total = len(results)
    occ = sum(r.occupied for r in results)
    return {"total": total, "occupied": occ, "vacant": total - occ,
            "occupancy_rate": round(occ / total, 4) if total else 0.0}


def stats_panel(img, results, title=""):
    """Append a stats bar under the image (never covers any slot)."""
    st = stats(results)
    w = img.shape[1]
    bar = np.full((64, w, 3), 24, np.uint8)
    f = cv2.FONT_HERSHEY_SIMPLEX
    if title:
        cv2.putText(bar, title, (10, 20), f, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.putText(bar, f"Occupied {st['occupied']}", (10, 44), f, 0.6, RED, 2, cv2.LINE_AA)
    cv2.putText(bar, f"Vacant {st['vacant']}", (int(w * 0.30), 44), f, 0.6, GREEN, 2, cv2.LINE_AA)
    cv2.putText(bar, f"Total {st['total']}  {st['occupancy_rate'] * 100:.1f}% full",
                (int(w * 0.55), 44), f, 0.55, WHITE, 1, cv2.LINE_AA)
    bx, bw = 10, w - 20
    cv2.rectangle(bar, (bx, 54), (bx + bw, 60), GREEN, -1)
    cv2.rectangle(bar, (bx, 54), (bx + int(bw * st["occupancy_rate"]), 60), RED, -1)
    return np.vstack([img, bar])


def debug_montage(maps, img, slots, results, boxes=None):
    """2x3 grid showing each pipeline stage, for the README / report."""
    def lab(im, text):
        im = im if im.ndim == 3 else cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
        im = im.copy()
        cv2.rectangle(im, (0, 0), (im.shape[1], 24), BLACK, -1)
        cv2.putText(im, text, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1, cv2.LINE_AA)
        return im

    from .preprocess import paint_mask
    contours = img.copy()
    cnts, _ = cv2.findContours(maps.closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = [c for c in cnts if cv2.contourArea(c) > 60]
    cv2.drawContours(contours, cnts, -1, (0, 255, 255), 1)
    slots_only = img.copy()
    for s in slots:
        cv2.polylines(slots_only, [np.int32(s.poly)], True, (255, 255, 0), 1)
    if boxes is not None:
        for x0, y0, x1, y1 in np.int32(boxes):
            cv2.rectangle(slots_only, (x0, y0), (x1, y1), (0, 140, 255), 1)
    tiles = [lab(maps.enh, "1. CLAHE + bilateral"), lab(maps.edges, "2. Canny (paint removed)"),
             lab(maps.closed, "3. Morph close/open"), lab(contours, "4. Contours"),
             lab(slots_only, "5. Slots + YOLO boxes" if boxes is not None else "5. Slot polygons"),
             lab(annotate(img, slots, results, boxes, show_ids=False), "6. Decision")]
    tiles = [cv2.resize(t[:img.shape[0]], (480, int(480 * img.shape[0] / img.shape[1]))) for t in tiles]
    return np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])])
