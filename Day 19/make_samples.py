"""Create 15 controlled, labeled scenes plus three optional scikit-image examples."""

import csv
from pathlib import Path

import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parent
H, W = 480, 720
y, x = np.mgrid[:H, :W]
rng = np.random.default_rng(19)


def write(path, arr):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv.imwrite(str(path), arr):
        raise OSError(path)


def document(i):
    page = np.full((H, W, 3), (224, 242, 249), np.uint8)
    ink = np.zeros((H, W), np.uint8)
    heading, lines = [
        (
            "FIELD NOTES",
            [
                "North trail  /  06:30",
                "Distance: 8.2 km",
                "Wind: light from the east",
                "Check the ridge before noon.",
            ],
        ),
        (
            "PINE MARKET",
            [
                "Order 1642      12 May",
                "Coffee          4.50",
                "Oat bread       3.00",
                "Total           7.50",
            ],
        ),
        (
            "LIBRARY CARD",
            [
                "Member: A. Khan",
                "Card no. 4092",
                "Issued: March 2026",
                "Return books within 14 days.",
            ],
        ),
        (
            "STUDIO INVOICE",
            [
                "Print run     125.00",
                "Delivery       18.00",
                "Discount        5.00",
                "Amount due    138.00",
            ],
        ),
        (
            "TRAIN TICKET",
            [
                "Central to Parkside",
                "Coach C    Seat 12A",
                "Departs  09:45",
                "Arrives  11:20",
            ],
        ),
        (
            "WORKSHOP",
            [
                "Introduction to robotics",
                "Session 03   /   Room 7",
                "Bring a pencil and notebook.",
                "Doors open at 10 AM.",
            ],
        ),
        (
            "TRAVEL LOG",
            [
                "Tuesday  /  14 April",
                "Old town to East Pier",
                "Four stops along the river",
                "Last ferry at 6 pm",
            ],
        ),
        (
            "ORDER 407",
            [
                "Item            Qty",
                "Glass jars       20",
                "Linen labels     60",
                "Dispatch on Friday",
            ],
        ),
    ][i]
    cv.rectangle(ink, (59, 68), (82, 91), 255, -1)
    cv.putText(ink, heading, (103, 95), 0, 1.36, 255, 3)
    cv.line(ink, (60, 128), (655, 128), 255, 2)
    for j, line in enumerate(lines):
        cv.putText(ink, line, (62, 193 + 60 * j), 0, 1.02, 255, 2)
    cv.line(ink, (60, 420), (655, 420), 255, 1)
    page[ink > 0] = (141, 134, 130) if i == 2 else (66, 46, 27)
    if i < 6:
        return page, ink
    paper = np.zeros_like(ink)
    cv.rectangle(paper, (38, 32), (682, 450), 255, -1)
    page[paper == 0] = (70, 63, 55)
    M = cv.getRotationMatrix2D((360, 240), 4 if i == 6 else -5, 0.91)
    return cv.warpAffine(page, M, (W, H), borderValue=(70, 63, 55)), cv.warpAffine(
        paper, M, (W, H), flags=cv.INTER_NEAREST
    )


def object_scene(i):
    mask = np.zeros((H, W), np.uint8)
    canvas = np.full((H, W, 3), (223, 236, 242), np.uint8)
    if i == 8:
        cv.circle(mask, (335, 245), 150, 255, -1)
        cv.circle(mask, (335, 245), 56, 0, -1)
    if i == 9:
        cv.rectangle(mask, (266, 180), (454, 352), 255, -1)
        cv.ellipse(mask, (360, 350), (94, 41), 0, 0, 360, 255, -1)
        cv.ellipse(mask, (360, 181), (94, 55), 0, 0, 360, 255, -1)
        cv.rectangle(mask, (321, 66), (399, 175), 255, -1)
        cv.rectangle(mask, (312, 60), (408, 94), 255, -1)
    if i == 10:
        cv.ellipse(mask, (350, 230), (210, 86), -32, 0, 360, 255, -1)
        cv.line(mask, (112, 380), (282, 275), 255, 13)
    if i == 11:
        for center in [(238, 257), (392, 206), (502, 306)]:
            cv.circle(mask, center, 89, 255, -1)
    if i == 12:
        cv.rectangle(mask, (165, 141), (555, 340), 255, -1)
        cv.circle(mask, (500, 194), 21, 0, -1)
    if i == 13:
        cv.circle(mask, (246, 230), 116, 255, -1)
        cv.circle(mask, (246, 230), 56, 0, -1)
        cv.rectangle(mask, (332, 204), (583, 256), 255, -1)
        for px in [464, 548]:
            cv.rectangle(mask, (px, 245), (px + 35, 303), 255, -1)
    if i == 14:
        canvas[:] = (58, 43, 38)
        cv.ellipse(mask, (350, 180), (82, 118), 0, 0, 360, 255, -1)
        cv.line(mask, (350, 230), (350, 411), 255, 32)
    color = [
        (82, 53, 32),
        (124, 78, 18),
        (59, 100, 33),
        (25, 76, 180),
        (132, 144, 150),
        (88, 57, 34),
        (200, 228, 243),
    ][i - 8]
    canvas[mask > 0] = color
    if i == 9:
        cv.rectangle(canvas, (278, 218), (442, 298), (149, 119, 61), -1)
    if i == 10:
        cv.line(canvas, (170, 344), (514, 127), (83, 135, 84), 3)
    return canvas, mask


def main():
    names = [
        "field_notes",
        "receipt",
        "library_card",
        "invoice",
        "ticket",
        "workshop",
        "travel_log",
        "order",
        "ring",
        "bottle",
        "leaf",
        "touching_discs",
        "tag",
        "key",
        "spoon",
    ]
    lighting = [
        "even",
        "gradient",
        "faint ink",
        "shadow",
        "gradient",
        "shadow",
        "even",
        "shadow",
        "even",
        "gradient",
        "shadow",
        "even",
        "low contrast",
        "shadow",
        "dark background",
    ]
    rows = []
    for i, (name, light) in enumerate(zip(names, lighting)):
        frame, mask = document(i) if i < 8 else object_scene(i)
        if light == "gradient":
            gain = 0.32 + 0.72 * (x / W) ** 1.3
        elif light == "shadow":
            gain = 1 - 0.60 * np.clip((x + y * 0.56 - 305) / 85, 0, 1) * np.clip(
                (644 - x - y * 0.56) / 85, 0, 1
            )
        else:
            gain = np.ones_like(x, float)
        noise = rng.normal(0, 1.7, (H, W, 1))
        img = np.clip(frame * gain[..., None] + noise, 0, 255).astype("uint8")
        key = f"{i + 1:02}_{name}"
        write(ROOT / "images" / f"{key}.jpg", img)
        write(ROOT / "labels" / f"{key}.png", mask)
        rows.append([key, ("Ink" if i < 6 else "Page" if i < 8 else "Object"), light])
    from skimage import data

    for name, arr, mode in [
        ("coffee", data.coffee(), "Object"),
        ("coins", data.coins(), "Object"),
        ("camera", data.camera(), "Object"),
    ]:
        if arr.ndim == 3:
            arr = cv.cvtColor(arr, cv.COLOR_RGB2BGR)
        key = f"{len(rows) + 1:02}_{name}"
        write(ROOT / "images" / f"{key}.jpg", arr)
        rows.append([key, mode, "photograph"])
    with (ROOT / "real_sources.csv").open(encoding="utf8") as inputs:
        rows.extend(row[:3] for row in list(csv.reader(inputs))[1:])
    with (ROOT / "samples.csv").open("w", newline="", encoding="utf8") as f:
        csv.writer(f).writerows([["sample", "target", "lighting"], *rows])


if __name__ == "__main__":
    main()
