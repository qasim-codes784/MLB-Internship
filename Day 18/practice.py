"""Run all pairs, save illustrations and measure CPU detection time."""

import csv
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import cv2 as cv
import numpy as np

from features import analyze, draw, harris, orb, overlay

ROOT = Path(__file__).resolve().parent
PAIRS = ROOT / "pairs"


def timed(fn, g):
    fn(g)
    times = []
    for _ in range(9):
        start = perf_counter()
        fn(g)
        times.append(1000 * (perf_counter() - start))
    return round(median(times), 3)


def write(path, rgb):
    if not cv.imwrite(str(path), cv.cvtColor(rgb, cv.COLOR_RGB2BGR)):
        raise OSError(path)


def main():
    cv.setNumThreads(1)
    output = ROOT / "results"
    output.mkdir(exist_ok=True)
    manifest = json.loads((PAIRS / "manifest.json").read_text())
    with (output / "summary.csv").open("w", newline="", encoding="utf8") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "pair",
                "change",
                "harris_a",
                "harris_b",
                "orb_a",
                "orb_b",
                "good_matches",
                "checked",
                "within_5px",
                "harris_ms_a",
                "harris_ms_b",
                "orb_ms_a",
                "orb_ms_b",
            ]
        )
        for name, info in manifest.items():
            raw = [
                cv.cvtColor(
                    cv.imread(str(PAIRS / name / f"{side}.png")), cv.COLOR_BGR2RGB
                )
                for side in "ab"
            ]
            images, kps, good, corners = analyze(*raw)
            folder = output / name
            folder.mkdir(exist_ok=True)
            write(folder / "matches.jpg", draw(images, kps, good))
            for side, img, k, c in zip("ab", images, kps, corners):
                write(folder / f"orb_{side}.jpg", overlay(img, k, (0, 245, 180)))
                write(folder / f"harris_{side}.jpg", overlay(img, c, (255, 89, 40)))
            checked = len(good)
            if info["matrix"] is not None:
                assert all(x.shape == y.shape for x, y in zip(raw, images))
                correct = 0
                for m in good:
                    p = np.array(info["matrix"]) @ [*kps[0][m.queryIdx].pt, 1]
                    correct += int(
                        np.linalg.norm(p[:2] / p[2] - kps[1][m.trainIdx].pt) <= 5
                    )
            else:
                with np.load(PAIRS / name / "disparity.npz") as archive:
                    disparity = archive["disparity"]
                correct = 0
                for m in good:
                    x, y = kps[0][m.queryIdx].pt
                    d = disparity[round(y), round(x)]
                    if not np.isfinite(d):
                        checked -= 1
                        continue
                    expected = np.array([x - d, y])
                    correct += int(
                        np.linalg.norm(expected - kps[1][m.trainIdx].pt) <= 5
                    )
            gray = [cv.cvtColor(im, cv.COLOR_RGB2GRAY) for im in images]
            times = [
                timed(fn, g) for fn in (harris, lambda x: orb(x, False)) for g in gray
            ]
            writer.writerow(
                [
                    name,
                    info["change"],
                    *map(len, corners),
                    *map(len, kps),
                    len(good),
                    checked,
                    correct,
                    *times,
                ]
            )


if __name__ == "__main__":
    main()
