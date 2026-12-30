import csv
import unittest

import cv2 as cv
import numpy as np

from practice import ROOT
from segmentation import cutout, iou, segment, watershed


class SegmentationTests(unittest.TestCase):
    def test_all_examples(self):
        with (ROOT / "samples.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 38)
        for row in rows:
            key = row["sample"]
            rgb = cv.cvtColor(
                cv.imread(str(ROOT / "images" / f"{key}.jpg")), cv.COLOR_BGR2RGB
            )
            gray, raw, masks, _, _ = segment(rgb, row["target"])
            self.assertEqual(gray.shape, rgb.shape[:2])
            for m in [*raw.values(), *masks.values()]:
                self.assertTrue(np.all((m == 0) | (m == 255)))
                self.assertTrue(np.array_equal(cutout(rgb, m)[:, :, 3], m))
            if row["lighting"] == "handwritten scan":
                ref = cv.imread(str(ROOT / "labels" / f"{key}.png"), 0)
                self.assertEqual(gray.shape, ref.shape)
                self.assertGreater(iou(masks["Otsu"], ref), 0.55)
            if key == "12_touching_discs":
                self.assertEqual(watershed(rgb, masks["Otsu"])[1], 3)
            if key == "04_invoice":
                ref = cv.imread(str(ROOT / "labels" / f"{key}.png"), 0)
                self.assertGreater(iou(masks["Adaptive"], ref), 0.95)

    def test_page_and_hole(self):
        rgb = np.zeros((180, 180, 3), np.uint8)
        rgb[20:160, 20:160] = 255
        rgb[60:110, 60:110] = 0
        self.assertEqual(segment(rgb, "Page")[2]["Binary"][80, 80], 255)
        self.assertEqual(segment(rgb, "Object")[2]["Binary"][80, 80], 0)

    def test_blank(self):
        a = np.full((80, 80, 3), 255, np.uint8)
        for mask in segment(a, "Ink")[2].values():
            self.assertFalse(mask.any())
            self.assertEqual(watershed(a, mask)[1], 0)
        self.assertEqual(iou(mask, mask), 1)


if __name__ == "__main__":
    unittest.main()
