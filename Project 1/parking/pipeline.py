"""End-to-end analysis of one image."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .occupancy import FrameMaps, decide
from .slots import Slot, evaluate_against_gt
from .visualize import annotate, debug_montage, stats


def analyze_image(img: np.ndarray, slots: list[Slot], detector=None,
                  reference: np.ndarray | None = None, mode: str = "hybrid",
                  thr: float = 0.5, title: str = ""):
    boxes = None
    if detector is not None and mode != "classical":
        boxes, _, _ = detector.detect(img)
    maps = FrameMaps(img, slots, reference)
    results = decide(maps, slots, boxes, mode=mode if boxes is not None else "classical", thr=thr)
    report = {"stats": stats(results), "mode": mode if boxes is not None else "classical",
              "vehicles_detected": None if boxes is None else int(len(boxes)),
              "slots": [r.to_dict() for r in results]}
    ev = evaluate_against_gt(slots, [r.occupied for r in results])
    if ev:
        report["ground_truth_eval"] = ev
    vis = annotate(img, slots, results, boxes, title=title)
    dbg = debug_montage(maps, img, slots, results, boxes)
    return vis, dbg, report


def list_images(path: str | Path) -> list[Path]:
    p = Path(path)
    if p.is_file():
        return [p]
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    return sorted(f for f in p.iterdir() if f.suffix.lower() in exts)
