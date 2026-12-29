import unittest

import cv2 as cv
import numpy as np

from features import analyze, draw, good_matches, harris


class FeatureTests(unittest.TestCase):
    def test_blank(self):
        a = np.zeros((128, 128, 3), np.uint8)
        images, points, good, corners = analyze(a, a[:12])
        self.assertFalse(good)
        self.assertFalse(any(corners))
        self.assertEqual(draw(images, points, good).shape, (128, 288, 3))

    def test_square(self):
        img = np.zeros((120, 120), np.uint8)
        cv.rectangle(img, (30, 30), (90, 90), 255, -1)
        self.assertEqual(len(harris(img)), 4)

    def test_ties(self):
        a = np.zeros((3, 32), np.uint8)
        self.assertFalse(good_matches(a, a))
        self.assertFalse(good_matches(a, a[:1]))

    def test_repeat(self):
        a = np.random.default_rng(18).integers(0, 256, (240, 320, 3), dtype=np.uint8)
        _, points, good, _ = analyze(a, a)
        self.assertGreater(len(good), 100)
        self.assertTrue(all(m.distance == 0 for m in good))
        self.assertEqual(len({m.trainIdx for m in good}), len(good))
        self.assertLessEqual(len(good), len(points[0]))


if __name__ == "__main__":
    unittest.main()
