"""YOLO vehicle detection (Ultralytics) with optional tiling for top-down lots.

Small cars in a wide aerial shot are only ~20 px across, which is below what
a 640-px YOLO input resolves well. `tiles=2` splits the frame into 2x2
overlapping crops, runs YOLO on each at full input size, and merges the
boxes with NMS.
"""
from __future__ import annotations

import numpy as np
import cv2

VEHICLE_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


class VehicleDetector:
    def __init__(self, weights: str = "yolov8n.pt", conf: float = 0.2,
                 imgsz: int = 960, tiles: int = 1, device: str | None = None):
        try:
            from ultralytics import YOLO
        except ImportError as e:  # pragma: no cover
            raise RuntimeError("ultralytics is not installed: pip install ultralytics") from e
        self.model = YOLO(weights)          # downloads the weights on first use
        self.conf, self.imgsz, self.tiles, self.device = conf, imgsz, tiles, device

    def _run(self, img: np.ndarray):
        res = self.model.predict(img, conf=self.conf, imgsz=self.imgsz,
                                 classes=list(VEHICLE_CLASSES), verbose=False,
                                 device=self.device)[0]
        if res.boxes is None or len(res.boxes) == 0:
            return np.zeros((0, 4), np.float32), np.zeros(0), np.zeros(0, int)
        return (res.boxes.xyxy.cpu().numpy().astype(np.float32),
                res.boxes.conf.cpu().numpy(),
                res.boxes.cls.cpu().numpy().astype(int))

    def detect(self, img: np.ndarray):
        """Return (boxes xyxy, scores, class ids) in original image pixels."""
        if self.tiles <= 1:
            return self._run(img)
        H, W = img.shape[:2]
        n, ov = self.tiles, 0.2
        tw, th = int(W / (n - (n - 1) * ov)), int(H / (n - (n - 1) * ov))
        all_b, all_s, all_c = [], [], []
        for iy in range(n):
            for ix in range(n):
                x0 = min(int(ix * tw * (1 - ov)), W - tw)
                y0 = min(int(iy * th * (1 - ov)), H - th)
                b, s, c = self._run(img[y0:y0 + th, x0:x0 + tw])
                if len(b):
                    all_b.append(b + np.float32([x0, y0, x0, y0]))
                    all_s.append(s)
                    all_c.append(c)
        b, s, c = self._run(img)                 # full frame catches big/split cars
        if len(b):
            all_b.append(b); all_s.append(s); all_c.append(c)
        if not all_b:
            return np.zeros((0, 4), np.float32), np.zeros(0), np.zeros(0, int)
        b, s, c = np.concatenate(all_b), np.concatenate(all_s), np.concatenate(all_c)
        xywh = np.c_[b[:, :2], b[:, 2:] - b[:, :2]].tolist()
        keep = np.array(cv2.dnn.NMSBoxes(xywh, s.tolist(), self.conf, 0.45)).reshape(-1)
        return b[keep], s[keep], c[keep]


def try_detector(**kw) -> VehicleDetector | None:
    """Build the detector, or return None (classical-only mode) with a warning."""
    try:
        return VehicleDetector(**kw)
    except Exception as e:  # missing package, no internet for weights, etc.
        print(f"[warn] YOLO unavailable ({e}); falling back to classical CV only.")
        return None
