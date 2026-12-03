"""
Builds the document dataset for Day 13.

Creates 12 camera-style photos of documents: a clean page is rendered,
placed on a desk background, tilted with a random perspective warp, and
then degraded (uneven lighting, shadow, dark or washed-out exposure,
sensor noise, slight blur, JPEG compression).

The true page corners of every photo are saved in corners.json and the
clean page in clean_pages/, so the pipeline can be scored.

Replace or add your own phone photos in dataset/documents/ at any time.
"""

import json
import os
import random

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT_DIR = os.path.join("dataset", "documents")
PAGE_W, PAGE_H = 850, 1100
PHOTO_W, PHOTO_H = 1200, 1600
FONT_DIR = "/usr/share/fonts/truetype/dejavu"

random.seed(13)
np.random.seed(13)


def font(size, bold=False, serif=False, mono=False):
    if mono:
        name = "DejaVuSansMono-Bold.ttf" if bold else "DejaVuSansMono.ttf"
    elif serif:
        name = "DejaVuSerif-Bold.ttf" if bold else "DejaVuSerif.ttf"
    else:
        name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    path = os.path.join(FONT_DIR, name)
    try:
        return ImageFont.truetype(path, size)
    except OSError:
        return ImageFont.load_default()


LOREM = (
    "The committee reviewed the quarterly figures and agreed that the new "
    "process reduced waiting time for most requests. Further checks will be "
    "carried out next month, and every department is asked to submit its "
    "updated records before the deadline. Any questions about this notice "
    "should be sent to the office in writing so that a clear record is kept."
).split()


def paragraph(draw, x, y, width, f, lines=5, gap=8):
    words = LOREM[:]
    for _ in range(lines):
        random.shuffle(words)
        line = ""
        for w in words:
            test = (line + " " + w).strip()
            if draw.textlength(test, font=f) > width:
                break
            line = test
        draw.text((x, y), line, fill=(25, 25, 25), font=f)
        y += f.size + gap
    return y + 14


# ---------------------------------------------------------------- page types
def page_invoice(d, i):
    d.text((60, 50), "INVOICE", fill=(20, 40, 90), font=font(46, bold=True))
    d.text((560, 62), f"No. INV-2026-{100 + i}", fill=(30, 30, 30), font=font(20))
    d.text((60, 130), "Bill to: Ahmed Traders, Lahore", fill=(30, 30, 30), font=font(20))
    d.text((60, 160), f"Date: 0{1 + i % 9}/11/2026", fill=(30, 30, 30), font=font(20))
    y = 230
    d.rectangle((60, y, 790, y + 40), fill=(220, 225, 235))
    for x, t in [(70, "Item"), (420, "Qty"), (520, "Price"), (660, "Total")]:
        d.text((x, y + 9), t, fill=(20, 20, 20), font=font(20, bold=True))
    total = 0
    for r in range(9):
        y += 48
        q, p = random.randint(1, 9), random.randint(150, 2400)
        total += q * p
        for x, t in [(70, f"Product item {r + 1}"), (420, str(q)), (520, f"{p:,}"), (660, f"{q * p:,}")]:
            d.text((x, y + 9), t, fill=(30, 30, 30), font=font(19))
        d.line((60, y + 44, 790, y + 44), fill=(190, 190, 190), width=1)
    d.text((520, y + 80), f"Grand total: Rs {total:,}", fill=(10, 10, 10), font=font(22, bold=True))
    paragraph(d, 60, y + 160, 730, font(17), lines=4)


def page_letter(d, i):
    d.text((60, 60), "Department of Computer Science", fill=(20, 20, 20), font=font(28, bold=True, serif=True))
    d.line((60, 105, 790, 105), fill=(40, 40, 40), width=3)
    d.text((60, 130), f"Ref: CS/{2026}/{40 + i}", fill=(30, 30, 30), font=font(19, serif=True))
    d.text((60, 190), "Subject: Notice regarding lab schedule", fill=(10, 10, 10), font=font(22, bold=True, serif=True))
    y = 250
    for _ in range(4):
        y = paragraph(d, 60, y, 730, font(19, serif=True), lines=6)
    d.text((560, y + 40), "Head of Department", fill=(20, 20, 20), font=font(20, serif=True))


def page_receipt(d, i):
    d.text((250, 50), "CITY MART", fill=(10, 10, 10), font=font(44, bold=True, mono=True))
    d.text((235, 110), "Main Boulevard, Karachi", fill=(30, 30, 30), font=font(20, mono=True))
    y = 180
    d.text((80, y), "-" * 46, fill=(40, 40, 40), font=font(20, mono=True))
    total = 0
    for r in range(14):
        y += 40
        p = random.randint(40, 990)
        total += p
        d.text((80, y), f"ITEM {r + 1:02d} GROCERY", fill=(20, 20, 20), font=font(21, mono=True))
        d.text((640, y), f"{p:>6}", fill=(20, 20, 20), font=font(21, mono=True))
    y += 50
    d.text((80, y), "-" * 46, fill=(40, 40, 40), font=font(20, mono=True))
    d.text((80, y + 40), "TOTAL", fill=(0, 0, 0), font=font(26, bold=True, mono=True))
    d.text((600, y + 40), f"{total:>7}", fill=(0, 0, 0), font=font(26, bold=True, mono=True))
    d.text((230, y + 110), "THANK YOU, COME AGAIN", fill=(20, 20, 20), font=font(21, mono=True))


def page_form(d, i):
    d.text((60, 50), "Student Registration Form", fill=(10, 10, 10), font=font(36, bold=True))
    y = 140
    for label in ["Full name", "Father's name", "Roll number", "Program", "Semester",
                  "Email", "Phone", "Address", "City", "Signature"]:
        d.text((60, y), label, fill=(20, 20, 20), font=font(21))
        d.rectangle((300, y - 6, 790, y + 32), outline=(60, 60, 60), width=2)
        y += 70
    d.text((60, y + 10), "Declaration", fill=(10, 10, 10), font=font(24, bold=True))
    paragraph(d, 60, y + 50, 730, font(17), lines=5)


def page_report(d, i):
    d.text((60, 50), f"Weekly Report - Week {i + 1}", fill=(10, 10, 10), font=font(34, bold=True))
    y = paragraph(d, 60, 120, 730, font(18), lines=5)
    # simple bar chart
    base = y + 260
    d.line((80, base, 780, base), fill=(30, 30, 30), width=2)
    d.line((80, y, 80, base), fill=(30, 30, 30), width=2)
    for k in range(7):
        h = random.randint(50, 230)
        d.rectangle((110 + k * 95, base - h, 170 + k * 95, base), fill=(70, 90, 140))
        d.text((118 + k * 95, base + 8), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][k],
               fill=(30, 30, 30), font=font(17))
    paragraph(d, 60, base + 50, 730, font(18), lines=8)


def page_notes(d, i):
    for k in range(26):
        d.line((40, 110 + k * 37, 810, 110 + k * 37), fill=(170, 200, 230), width=1)
    d.line((110, 0, 110, PAGE_H), fill=(230, 140, 140), width=2)
    d.text((130, 45), "Image Processing - Lecture Notes", fill=(20, 30, 110), font=font(28, bold=True))
    topics = ["Translation shifts every pixel", "Rotation uses a 2x3 matrix",
              "Scaling: INTER_AREA to shrink", "Affine keeps lines parallel",
              "Perspective needs 4 points", "Gaussian blur smooths noise",
              "Median blur removes salt and pepper", "Bilateral keeps edges sharp",
              "Sharpen kernel boosts edges", "CLAHE improves local contrast"]
    for k, t in enumerate(topics):
        d.text((130, 118 + k * 74), f"{k + 1}. {t}", fill=(20, 30, 110), font=font(22))


PAGE_TYPES = [page_invoice, page_letter, page_receipt, page_form, page_report, page_notes]


def render_page(i):
    page = Image.new("RGB", (PAGE_W, PAGE_H), (250, 249, 244))
    PAGE_TYPES[i % len(PAGE_TYPES)](ImageDraw.Draw(page), i)
    return cv2.cvtColor(np.array(page), cv2.COLOR_RGB2BGR)


# ---------------------------------------------------------------- photo look
def desk_background(kind):
    h, w = PHOTO_H, PHOTO_W
    if kind == "wood":
        x = np.linspace(0, 1, w)[None, :]
        y = np.linspace(0, 1, h)[:, None]
        grain = np.sin((x * 40 + np.sin(y * 9) * 1.5) * np.pi) * 0.5 + 0.5
        base = np.stack([60 + 40 * grain, 95 + 45 * grain, 140 + 50 * grain], -1)
    elif kind == "dark":
        base = np.full((h, w, 3), (45, 45, 50), np.float32)
    else:  # fabric / grey table
        base = np.full((h, w, 3), (120, 125, 118), np.float32)
    base = base + np.random.normal(0, 6, (h, w, 3))
    return np.clip(base, 0, 255).astype(np.float32)


def random_corners(strength):
    """Page corners in the photo: centred quad, then each corner jittered."""
    cx, cy = PHOTO_W / 2, PHOTO_H / 2
    sw = PAGE_W * random.uniform(0.95, 1.15) / 2
    sh = PAGE_H * random.uniform(0.95, 1.15) / 2
    pts = np.array([[cx - sw, cy - sh], [cx + sw, cy - sh], [cx + sw, cy + sh], [cx - sw, cy + sh]])
    ang = np.deg2rad(random.uniform(-14, 14))
    rot = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    pts = (pts - [cx, cy]) @ rot.T + [cx, cy]
    pts += np.random.uniform(-strength, strength, pts.shape)
    pts[:, 0] = np.clip(pts[:, 0], 30, PHOTO_W - 30)
    pts[:, 1] = np.clip(pts[:, 1], 30, PHOTO_H - 30)
    return pts.astype(np.float32)


def make_photo(page, corners, bg_kind, exposure, contrast, noise_sigma, shadow):
    src = np.float32([[0, 0], [PAGE_W, 0], [PAGE_W, PAGE_H], [0, PAGE_H]])
    M = cv2.getPerspectiveTransform(src, corners)
    warped = cv2.warpPerspective(page, M, (PHOTO_W, PHOTO_H)).astype(np.float32)
    mask = cv2.warpPerspective(np.ones((PAGE_H, PAGE_W), np.float32), M, (PHOTO_W, PHOTO_H))
    mask = cv2.GaussianBlur(mask, (3, 3), 0)[..., None]

    bg = desk_background(bg_kind)
    photo = warped * mask + bg * (1 - mask)

    # uneven light: a soft gradient from one side
    gx = np.linspace(random.uniform(0.75, 1.0), random.uniform(0.95, 1.1), PHOTO_W)[None, :]
    gy = np.linspace(random.uniform(0.85, 1.05), random.uniform(0.8, 1.0), PHOTO_H)[:, None]
    photo *= (gx * gy)[..., None]

    if shadow:  # soft phone/hand shadow over one area
        sh = np.ones((PHOTO_H, PHOTO_W), np.float32)
        cx, cy = random.randint(200, 1000), random.randint(300, 1300)
        cv2.ellipse(sh, (cx, cy), (random.randint(250, 450), random.randint(300, 600)),
                    random.randint(0, 180), 0, 360, 0.55, -1)
        photo *= cv2.GaussianBlur(sh, (0, 0), 70)[..., None]

    photo = (photo - 128) * contrast + 128 + exposure
    photo += np.random.normal(0, noise_sigma, photo.shape)
    photo = np.clip(photo, 0, 255).astype(np.uint8)
    photo = cv2.GaussianBlur(photo, (3, 3), 0.8)
    # salt and pepper specks on a few images (dust / sensor)
    return photo


# Each entry: name, tilt strength, background, exposure, contrast, noise, shadow, salt-and-pepper
SPECS = [
    ("01_invoice_tilted",   90, "wood",   -10, 0.90, 8,  False, 0.000),
    ("02_letter_dark",      70, "dark",   -55, 0.80, 10, False, 0.000),
    ("03_receipt_skewed",  120, "grey",     0, 0.85, 9,  True,  0.000),
    ("04_form_noisy",       80, "wood",     5, 0.90, 18, False, 0.004),
    ("05_report_shadow",   100, "grey",   -15, 0.90, 8,  True,  0.000),
    ("06_notes_washed",     60, "dark",    45, 0.60, 7,  False, 0.000),
    ("07_invoice_lowlight", 110, "grey",  -70, 0.75, 14, False, 0.000),
    ("08_letter_steep",    140, "wood",    -5, 0.90, 8,  False, 0.000),
    ("09_receipt_noisy",    85, "dark",     0, 0.85, 20, False, 0.006),
    ("10_form_lowcontrast", 95, "grey",    25, 0.55, 8,  False, 0.000),
    ("11_report_tilted",   125, "dark",   -20, 0.90, 10, True,  0.000),
    ("12_notes_skewed",    105, "wood",   -30, 0.85, 12, False, 0.000),
]


def add_salt_pepper(img, amount):
    if amount <= 0:
        return img
    out = img.copy()
    n = int(amount * img.shape[0] * img.shape[1])
    ys, xs = np.random.randint(0, img.shape[0], n), np.random.randint(0, img.shape[1], n)
    out[ys[: n // 2], xs[: n // 2]] = 255
    out[ys[n // 2:], xs[n // 2:]] = 0
    return out


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    clean_dir = os.path.join("dataset", "clean_pages")
    os.makedirs(clean_dir, exist_ok=True)
    truth = {}
    for i, (name, tilt, bg, expo, con, noise, shadow, sp) in enumerate(SPECS):
        page = render_page(i)
        # the untouched page, used only to score the pipeline in 04_evaluate.py
        cv2.imwrite(os.path.join(clean_dir, name + ".png"), page)
        corners = random_corners(tilt)
        photo = make_photo(page, corners, bg, expo, con, noise, shadow)
        photo = add_salt_pepper(photo, sp)
        path = os.path.join(OUT_DIR, name + ".jpg")
        cv2.imwrite(path, photo, [cv2.IMWRITE_JPEG_QUALITY, 85])
        truth[name + ".jpg"] = corners.round(1).tolist()
        print("saved", path)
    with open(os.path.join("dataset", "corners.json"), "w") as f:
        json.dump(truth, f, indent=1)
    print(f"{len(SPECS)} document photos written to {OUT_DIR}")


if __name__ == "__main__":
    main()
