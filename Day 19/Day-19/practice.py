"""Generate raw thresholds, cleaned masks and best cutouts for the sample set."""

import csv
from pathlib import Path

import cv2 as cv

from segmentation import METHODS, cutout, iou, segment, watershed

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"


def save(path, img):
    if not cv.imwrite(str(path), img):
        raise OSError(path)


def main():
    OUT.mkdir(exist_ok=True)
    with (
        (ROOT / "samples.csv").open(encoding="utf8") as source,
        (OUT / "scores.csv").open("w", newline="", encoding="utf8") as result,
    ):
        table = csv.writer(result)
        table.writerow(
            [
                "sample",
                "target",
                "lighting",
                "foreground",
                "otsu_level",
                *METHODS,
                "selection",
                "basis",
            ]
        )
        for sample, target, lighting in list(csv.reader(source))[1:]:
            folder = OUT / sample
            folder.mkdir(exist_ok=True)
            rgb = cv.cvtColor(
                cv.imread(str(ROOT / "images" / f"{sample}.jpg")), cv.COLOR_BGR2RGB
            )
            gray, raw, masks, level, side = segment(rgb, target)
            save(folder / "gray.png", gray)
            for name in METHODS:
                save(folder / f"{name.lower()}_raw.png", raw[name])
                save(folder / f"{name.lower()}_mask.png", masks[name])
            path = ROOT / "labels" / f"{sample}.png"
            if path.exists():
                truth = cv.imread(str(path), cv.IMREAD_GRAYSCALE)
                scores = {m: iou(masks[m], truth) for m in METHODS}
                best = max(scores, key=scores.get)
                values = [round(s, 6) for s in scores.values()]
                basis = "Max IoU"
            else:
                best = "Otsu"
                basis = "Preview only"
                values = [""] * 3
            save(
                folder / "selected.png",
                cv.cvtColor(cutout(rgb, masks[best]), cv.COLOR_RGBA2BGRA),
            )
            if sample == "12_touching_discs":
                overlay, count = watershed(rgb, masks[best])
                print("Watershed regions:", count)
                save(folder / "watershed.png", cv.cvtColor(overlay, cv.COLOR_RGB2BGR))
            table.writerow(
                [sample, target, lighting, side, level, *values, best, basis]
            )


if __name__ == "__main__":
    main()
