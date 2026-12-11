"""Video analysis: slot occupancy on every Nth frame of a (nearly) fixed camera.

Drones and pole cameras drift and sway, so a slot map drawn on one frame
slides off the bays a few seconds later. Each analysed frame is aligned to the
calibration frame (ORB features + RANSAC homography) and the slot polygons are
moved with the camera. Per-slot scores are smoothed over time (EMA plus
hysteresis), so a person walking past or a one-frame miss does not flip a slot.

Moving-camera footage (e.g. a drone flying along a road) has no fixed slots;
`count_vehicles` just detects and counts vehicles per frame with YOLO.
"""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np

from .occupancy import FrameMaps, classical_features, decide, texture_split
from .slots import Slot
from .visualize import CYAN, WHITE, annotate, stats

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".webm"}


def is_video(path) -> bool:
    return Path(path).suffix.lower() in VIDEO_EXTS


def read_frame(path, t: float = 0.0) -> np.ndarray | None:
    """One frame of a video at time t (seconds)."""
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None


class Stabilizer:
    """Maps the calibration frame onto the current frame (homography)."""

    def __init__(self, ref: np.ndarray, width: int = 960):
        self.scale = width / ref.shape[1]
        self.orb = cv2.ORB_create(3000)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.kp, self.des = self.orb.detectAndCompute(self._small(ref), None)
        self.H = np.eye(3, dtype=np.float32)

    def _small(self, img):
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return cv2.resize(g, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)

    def update(self, frame: np.ndarray) -> np.ndarray:
        kp, des = self.orb.detectAndCompute(self._small(frame), None)
        if des is None or self.des is None:
            return self.H
        pairs = self.bf.knnMatch(self.des, des, k=2)
        good = [m for m, *n in pairs if n and m.distance < 0.75 * n[0].distance]
        if len(good) < 30:
            return self.H                         # keep the last good transform
        src = np.float32([self.kp[m.queryIdx].pt for m in good]) / self.scale
        dst = np.float32([kp[m.trainIdx].pt for m in good]) / self.scale
        H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
        if H is not None and inl.sum() >= 20:
            self.H = H.astype(np.float32)
        return self.H


def _moved(slots: list[Slot], H: np.ndarray) -> list[Slot]:
    out = []
    for s in slots:
        p = cv2.perspectiveTransform(s.poly.reshape(-1, 1, 2).astype(np.float32), H)
        out.append(Slot(s.id, p.reshape(-1, 2), s.gt_occupied, s.meta))
    return out


def _writer(path: Path, fps: float, size):
    path.parent.mkdir(parents=True, exist_ok=True)
    return cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)


def _show(win: str, frame: np.ndarray) -> bool:
    """Show a frame; return False when the user presses q or Esc."""
    h, w = frame.shape[:2]
    f = min(1.0, 1280 / w, 800 / h)
    cv2.imshow(win, cv2.resize(frame, None, fx=f, fy=f) if f < 1 else frame)
    return cv2.waitKey(1) & 0xFF not in (ord("q"), 27)


def analyze_video(path, slots: list[Slot], slot_size, detector=None, mode="hybrid",
                  thr=0.5, stride=5, alpha=0.4, hyst=0.08, stabilize=True,
                  out_dir="outputs", show=False, max_seconds=None, tex_split=None):
    """Annotate a fixed-camera parking video and log occupancy over time.

    stride: analyse every Nth frame (frames in between reuse the last result).
    alpha:  EMA weight of the newest score.  hyst: hysteresis band around thr.
    tex_split: texture level between an empty bay and a car; None learns it
    from the first frame (Otsu over all slots).
    """
    path, out = Path(path), Path(out_dir)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise SystemExit(f"[error] cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # slot maps are stored at the calibration size; rescale to this video
    sx, sy = W / slot_size[0], H / slot_size[1]
    base = [Slot(s.id, s.poly * np.float32([sx, sy]), s.gt_occupied) for s in slots]

    ok, first = cap.read()
    if not ok:
        raise SystemExit(f"[error] empty video: {path}")
    stab = Stabilizer(first) if stabilize else None
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    vid_out = out / "video" / f"{path.stem}_annotated.mp4"
    wr = None
    ema = np.zeros(len(base), np.float32)
    occ = np.zeros(len(base), bool)
    timeline, last_results, cur, boxes = [], None, base, None
    i, t0 = 0, time.perf_counter()
    limit = int(max_seconds * fps) if max_seconds else None
    while True:
        ok, frame = cap.read()
        if not ok or (limit and i >= limit):
            break
        if i % stride == 0:
            if stab is not None:
                cur = _moved(base, stab.update(frame))
            boxes = None
            if detector is not None and mode != "classical":
                boxes, _, _ = detector.detect(frame)
            maps = FrameMaps(frame, cur, None)
            if tex_split is None:
                tex_split = texture_split([classical_features(maps, s)["texture"] for s in cur])
                print(f"  texture split learned from first frame: {tex_split:.2f}")
            res = decide(maps, cur, boxes, mode=mode if boxes is not None else "classical",
                         thr=thr, tex_split=tex_split)
            sc = np.float32([r.score for r in res])
            ema = sc if last_results is None else alpha * sc + (1 - alpha) * ema
            occ = np.where(ema >= thr + hyst, True, np.where(ema <= thr - hyst, False, occ))
            if last_results is None:
                occ = ema >= thr
            for r, o, e in zip(res, occ, ema):
                r.occupied, r.score = bool(o), float(e)
            last_results = res
            st = stats(res)
            timeline.append({"frame": i, "time_s": round(i / fps, 2), **st})
            print(f"\r  frame {i:>5}/{total}  occupied {st['occupied']:>4}  "
                  f"vacant {st['vacant']:>4}  {st['occupancy_rate'] * 100:5.1f}%", end="")
        vis = annotate(frame, cur, last_results, boxes,
                       title=f"{path.name}  t={i / fps:5.1f}s", show_ids=False)
        if wr is None:
            wr = _writer(vid_out, fps, (vis.shape[1], vis.shape[0]))
        wr.write(vis)
        if show and not _show("Parking occupancy (q to quit)", vis):
            break
        i += 1
    cap.release()
    if wr is not None:
        wr.release()
    if show:
        cv2.destroyAllWindows()
    print()
    return _save_timeline(out, path.stem, timeline, vid_out, time.perf_counter() - t0, i)


def count_vehicles(path, detector, stride=2, out_dir="outputs", show=False, max_seconds=None):
    """Moving camera: detect and count vehicles per frame (no slot map)."""
    from .detector import VEHICLE_CLASSES
    path, out = Path(path), Path(out_dir)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise SystemExit(f"[error] cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    vid_out = out / "video" / f"{path.stem}_vehicles.mp4"
    wr, timeline, i, t0 = None, [], 0, time.perf_counter()
    boxes, cls = np.zeros((0, 4)), np.zeros(0, int)
    limit = int(max_seconds * fps) if max_seconds else None
    while True:
        ok, frame = cap.read()
        if not ok or (limit and i >= limit):
            break
        if i % stride == 0:
            boxes, _, cls = detector.detect(frame)
            counts = {n: int((cls == c).sum()) for c, n in VEHICLE_CLASSES.items()}
            timeline.append({"frame": i, "time_s": round(i / fps, 2),
                             "vehicles": int(len(boxes)), **counts})
            print(f"\r  frame {i:>5}/{total}  vehicles {len(boxes):>4}", end="")
        vis = frame.copy()
        for (x0, y0, x1, y1), c in zip(np.int32(boxes), cls):
            cv2.rectangle(vis, (x0, y0), (x1, y1), CYAN, 2, cv2.LINE_AA)
            cv2.putText(vis, VEHICLE_CLASSES.get(int(c), "?"), (x0, max(12, y0 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, CYAN, 1, cv2.LINE_AA)
        bar = np.full((50, vis.shape[1], 3), 24, np.uint8)
        cv2.putText(bar, f"{path.name}  t={i / fps:5.1f}s   vehicles in view: {len(boxes)}",
                    (10, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.8, WHITE, 2, cv2.LINE_AA)
        vis = np.vstack([vis, bar])
        if wr is None:
            wr = _writer(vid_out, fps, (vis.shape[1], vis.shape[0]))
        wr.write(vis)
        if show and not _show("Vehicle count (q to quit)", vis):
            break
        i += 1
    cap.release()
    if wr is not None:
        wr.release()
    if show:
        cv2.destroyAllWindows()
    print()
    return _save_timeline(out, path.stem, timeline, vid_out, time.perf_counter() - t0, i)


def _save_timeline(out: Path, stem: str, timeline: list, vid_out: Path, secs: float, frames: int):
    rep = out / "reports"
    rep.mkdir(parents=True, exist_ok=True)
    (rep / f"{stem}_timeline.json").write_text(json.dumps(timeline, indent=1))
    if timeline:
        with open(rep / f"{stem}_timeline.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(timeline[0]))
            w.writeheader()
            w.writerows(timeline)
    print(f"[ok] {frames} frames in {secs:.0f}s -> {vid_out}\n"
          f"     timeline -> {rep / (stem + '_timeline.csv')}")
    return timeline
