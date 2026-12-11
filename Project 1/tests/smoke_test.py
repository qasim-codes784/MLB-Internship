"""Offline smoke test: runs the full hybrid pipeline with a fake YOLO
(hand-placed boxes on the CCTV sample), so the fusion logic can be checked
without downloading weights.   python tests/smoke_test.py
"""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from parking import slots as S                      # noqa: E402
from parking.pipeline import analyze_image          # noqa: E402

BOXES = np.float32([
    [85, 128, 180, 188], [20, 213, 150, 292], [0, 258, 130, 332], [0, 308, 148, 420],
    [0, 478, 92, 622], [375, 92, 460, 118], [380, 103, 465, 135], [372, 118, 465, 160],
    [390, 140, 495, 180], [393, 165, 515, 225], [428, 195, 535, 258], [445, 232, 570, 290],
    [447, 268, 595, 358], [490, 323, 640, 425], [508, 392, 640, 510], [550, 475, 640, 612]])
TRUTH = {1: 0, 2: 1, 3: 0, 4: 1, 5: 1, 6: 1, 7: 0, 8: 1, **{i: 1 for i in range(9, 20)}}


class FakeDetector:
    def detect(self, img):
        return BOXES, np.ones(len(BOXES)), np.full(len(BOXES), 2)


img = cv2.imread(str(ROOT / "data/samples/cctv/cctv_1008.jpg"))
slots = S.load_slots(ROOT / "data/slots/cctv_slots.json", (img.shape[1], img.shape[0]))
vis, dbg, rep = analyze_image(img, slots, FakeDetector(), mode="hybrid", title="smoke test")
pred = {s["id"]: int(s["occupied"]) for s in rep["slots"]}
wrong = [i for i in TRUTH if pred[i] != TRUTH[i]]
print("stats:", rep["stats"], "| wrong slots:", wrong or "none")
assert vis.shape[0] > img.shape[0] and dbg.size > 0
assert len(wrong) <= 1, f"too many errors: {wrong}"
print("smoke test passed")
