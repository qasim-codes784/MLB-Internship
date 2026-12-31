"""Verify the real, bundled batch output (not a mock detector)."""
import csv
import json
import unittest
from collections import Counter
from pathlib import Path

import cv2
import imageio_ffmpeg
import subprocess

ROOT = Path(__file__).resolve().parents[1]


class BatchOutputTests(unittest.TestCase):
    def test_all_input_output_pairs(self):
        inputs = sorted((ROOT / "sample_inputs").glob("*.mp4"))
        self.assertGreaterEqual(len(inputs), 5)
        batch = json.loads((ROOT / "outputs" / "batch_summary.json").read_text())
        self.assertEqual(len(batch), len(inputs))
        self.assertEqual({i["input"] for i in batch}, {p.name for p in inputs})
        for input_file in inputs:
            with self.subTest(video=input_file.name):
                base = ROOT / "outputs" / (input_file.stem + "_tracked")
                report = json.loads(base.with_suffix(".json").read_text())
                with base.with_suffix(".csv").open(newline="") as f:
                    rows = list(csv.DictReader(f))
                pairs = [(int(r["frame"]), int(r["track_id"])) for r in rows]
                self.assertEqual(len(pairs), len(set(pairs)), "duplicate active ID in a frame")
                self.assertEqual(len({t for _, t in pairs}), report["unique_ids"])
                self.assertEqual(sum(report["unique_by_class"].values()), report["unique_ids"])
                self.assertGreater(report["unique_ids"], 0)
                count_by_id = Counter(t for _, t in pairs)
                self.assertEqual(count_by_id, {tr["id"]: tr["detections"] for tr in report["tracks"]})
                self.assertTrue(all(0 <= float(r["confidence"]) <= 1 for r in rows))

                source = cv2.VideoCapture(str(input_file))
                output = cv2.VideoCapture(str(base.with_suffix(".mp4")))
                try:
                    self.assertTrue(source.isOpened() and output.isOpened())
                    frames = int(source.get(cv2.CAP_PROP_FRAME_COUNT))
                    fps = source.get(cv2.CAP_PROP_FPS)
                    self.assertTrue(10 <= frames / fps <= 30)
                    self.assertEqual(int(output.get(cv2.CAP_PROP_FRAME_COUNT)), frames)
                    self.assertEqual(report["frames"], frames)
                    self.assertAlmostEqual(output.get(cv2.CAP_PROP_FPS), fps, places=2)
                    self.assertTrue(output.read()[0])
                    output.set(cv2.CAP_PROP_POS_FRAMES, frames - 1)
                    self.assertTrue(output.read()[0], "last frame not decodable")
                finally:
                    source.release()
                    output.release()
                # Decode all output frames; ffmpeg exits nonzero on errors.
                subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error",
                                "-xerror", "-i", str(base.with_suffix(".mp4")),
                                "-f", "null", "-"], check=True, capture_output=True)

    def test_classroom_person_ids_persist(self):
        report = json.loads((ROOT / "outputs" / "01_classroom_tracked.json").read_text())
        people = [tr for tr in report["tracks"] if tr["class"] == "person"]
        self.assertEqual(len(people), 4)
        self.assertTrue(all(tr["first_frame"] == 1 and tr["last_frame"] == report["frames"]
                            and tr["detections"] == report["frames"] for tr in people))


    def test_observed_crossing_pair(self):
        # These are the IDs in the bundled reference output, not ground truth.
        with (ROOT / "outputs" / "06_pedestrian_crossing_tracked.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        centers = {(int(r["frame"]), int(r["track_id"])):
                   (int(r["x1"]) + int(r["x2"])) / 2 for r in rows if r["class"] == "person"}
        self.assertGreaterEqual(sum(all((frame, i) in centers for i in (28, 39))
                                    for frame in range(116, 150)), 33)
        self.assertLess(centers[116, 28], centers[116, 39])
        self.assertGreater(centers[149, 28], centers[149, 39])


if __name__ == "__main__":
    unittest.main()
