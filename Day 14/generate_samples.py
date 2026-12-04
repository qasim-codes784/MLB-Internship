"""Generates 12 realistic test document photos covering all required conditions:
straight scans, phone photos, tilted, shadows/uneven lighting, slight blur.

(Swap/add your own phone photos in input_images/ - every script picks them up.)
"""
import os
import cv2
import numpy as np

OUT = "input_images"
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(14)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def make_page(w=850, h=1100, kind="letter"):
    page = np.full((h, w, 3), 250, np.uint8)
    page = (page - rng.integers(0, 6, (h, w, 1))).astype(np.uint8)  # paper grain
    cv2.putText(page, {"letter": "OFFICIAL LETTER", "invoice": "INVOICE #2026-114",
                       "form": "APPLICATION FORM", "report": "LAB REPORT"}[kind],
                (70, 120), FONT, 1.5, (20, 20, 20), 3)
    cv2.line(page, (70, 145), (w - 70, 145), (40, 40, 40), 2)
    y = 200
    if kind in ("invoice", "form"):
        for r in range(9):
            for c in range(4):
                x0 = 70 + c * (w - 140) // 4
                cv2.rectangle(page, (x0, y + r * 50), (x0 + (w - 140) // 4, y + 50 + r * 50), (60, 60, 60), 1)
                cv2.putText(page, f"{rng.integers(10, 999)}", (x0 + 15, y + 35 + r * 50), FONT, 0.6, (30, 30, 30), 1)
        y += 500
    while y < h - 100:
        n = rng.integers(25, 48)
        words = " ".join("".join(chr(rng.integers(97, 123)) for _ in range(rng.integers(2, 8))) for _ in range(n))
        cv2.putText(page, words[: (w - 140) // 11], (70, y), FONT, 0.55, (35, 35, 35), 1)
        y += 32 if rng.random() > 0.15 else 60
    return page


def background(h, w, style):
    if style == "wood":
        base = np.zeros((h, w, 3), np.float32)
        base[:] = (40, 75, 120)
        stripes = (np.sin(np.linspace(0, 60, w))[None, :] * 15 + rng.normal(0, 8, (h, w))).astype(np.float32)
        return np.clip(base + stripes[..., None], 0, 255).astype(np.uint8)
    if style == "dark":
        return np.clip(rng.normal(55, 10, (h, w, 3)), 0, 255).astype(np.uint8)
    if style == "scanner":
        return np.full((h, w, 3), 200, np.uint8)
    # fabric / grey desk
    b = np.clip(rng.normal(120, 18, (h, w, 3)), 0, 255).astype(np.uint8)
    return cv2.GaussianBlur(b, (3, 3), 0)


def place(page, bg, corners):
    h, w = page.shape[:2]
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    M = cv2.getPerspectiveTransform(src, np.float32(corners))
    H, W = bg.shape[:2]
    warped = cv2.warpPerspective(page, M, (W, H))
    mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), M, (W, H))
    # soft drop shadow under the page
    sh = cv2.GaussianBlur(np.roll(mask, (12, 12), (0, 1)), (41, 41), 0)[..., None] / 255.0
    out = (bg * (1 - 0.45 * sh)).astype(np.uint8)
    m = mask[..., None] / 255.0
    return (warped * m + out * (1 - m)).astype(np.uint8)


def shadow(img, strength=0.55, kind="diag"):
    H, W = img.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    if kind == "diag":
        g = np.clip((xx / W + yy / H) - 0.6, 0, 1)
    elif kind == "blob":  # hand/phone shadow
        g = np.exp(-(((xx - W * 0.75) / (W * 0.25)) ** 2 + ((yy - H * 0.3) / (H * 0.3)) ** 2))
    else:  # vignette / lamp
        g = np.sqrt(((xx - W * 0.3) / W) ** 2 + ((yy - H * 0.2) / H) ** 2) * 1.4
    g = np.clip(g, 0, 1)
    return np.clip(img * (1 - strength * g[..., None]), 0, 255).astype(np.uint8)


def finish(img, blur=0, noise=4, name=""):
    if blur:
        img = cv2.GaussianBlur(img, (blur, blur), 0)
    img = np.clip(img + rng.normal(0, noise, img.shape), 0, 255).astype(np.uint8)
    cv2.imwrite(f"{OUT}/{name}.jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])


W, H = 1200, 1600
specs = [
    # name, page kind, bg, corners, shadow, blur
    ("01_scan_straight", "letter", "scanner", [[60, 60], [1140, 60], [1140, 1540], [60, 1540]], None, 0),
    ("02_scan_invoice", "invoice", "scanner", [[80, 90], [1120, 90], [1120, 1500], [80, 1500]], None, 0),
    ("03_phone_desk", "letter", "fabric", [[230, 260], [990, 220], [1040, 1300], [180, 1340]], None, 0),
    ("04_phone_wood", "form", "wood", [[200, 180], [1010, 240], [960, 1390], [150, 1330]], None, 0),
    ("05_phone_shadow", "report", "wood", [[240, 200], [980, 230], [1000, 1320], [200, 1360]], "blob", 0),
    ("06_tilted_15deg", "invoice", "fabric", None, None, 0),
    ("07_tilted_perspective", "letter", "dark", [[330, 230], [930, 300], [1080, 1380], [120, 1300]], None, 0),
    ("08_uneven_lighting", "form", "fabric", [[180, 200], [1020, 170], [1050, 1380], [160, 1420]], "vignette", 0),
    ("09_diagonal_shadow", "letter", "dark", [[220, 230], [990, 210], [1010, 1370], [190, 1390]], "diag", 0),
    ("10_slightly_blurred", "report", "wood", [[210, 210], [1000, 250], [980, 1370], [190, 1340]], None, 9),
    ("11_blur_and_shadow", "invoice", "fabric", [[260, 160], [1030, 260], [930, 1420], [130, 1310]], "diag", 7),
    ("12_tilted_low_contrast", "form", "scanner", None, "vignette", 3),
]

for name, kind, bgs, corners, sh, bl in specs:
    page = make_page(kind=kind)
    if corners is None:  # rotate a centered rectangle
        ang = np.deg2rad(15 if "15" in name else -22)
        c, s = np.cos(ang), np.sin(ang)
        rect = np.float32([[-380, -500], [380, -500], [380, 500], [-380, 500]])
        corners = rect @ np.float32([[c, s], [-s, c]]) + [W / 2, H / 2]
    img = place(page, background(H, W, bgs), corners)
    if sh:
        img = shadow(img, 0.6 if sh != "vignette" else 0.5, sh)
    finish(img, blur=bl, name=name)
    print("wrote", name)
