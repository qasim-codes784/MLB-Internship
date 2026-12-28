"""Compare the same labeled inputs in three modes and save unedited OCR."""

import csv
import json
from pathlib import Path

from PIL import Image

from reader import MODES, extract

ROOT = Path(__file__).resolve().parent


def distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        row = [i]
        for j, y in enumerate(b, 1):
            row.append(min(row[-1] + 1, prev[j] + 1, prev[j - 1] + (x != y)))
        prev = row
    return prev[-1]


def normalize(s):
    return " ".join(s.casefold().split())


def main():
    refs = json.loads((ROOT / "references.json").read_text(encoding="utf8"))
    totals = [0] * len(MODES)
    length = 0
    with (ROOT / "results.csv").open("w", newline="", encoding="utf8") as file:
        writer = csv.writer(file)
        writer.writerow(["sample", "characters", *MODES])
        for key, ref in refs.items():
            expected = normalize(ref)
            length += len(expected)
            scores = []
            with Image.open(ROOT / "images" / f"{key}.png") as image:
                for i, mode in enumerate(MODES):
                    folder = ROOT / "extracted" / mode.lower()
                    folder.mkdir(parents=True, exist_ok=True)
                    result = extract(image, mode)
                    (folder / f"{key}.txt").write_text(result, encoding="utf8")
                    edits = distance(expected, normalize(result))
                    totals[i] += edits
                    scores.append(f"{100 * edits / len(expected):.2f}")
            writer.writerow([key, len(expected), *scores])
            print(key, *scores, flush=True)
        writer.writerow(
            ["Overall", length, *[f"{100 * n / length:.2f}" for n in totals]]
        )


if __name__ == "__main__":
    main()
