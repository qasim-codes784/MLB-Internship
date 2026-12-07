"""
Generates the Day-15 dataset: 12 images with different shapes, sizes,
colors and backgrounds (plain, dark, colored, gradient, noisy, blurred).

Run:  python make_dataset.py
"""
import os
import cv2
import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "input_images")
rng = np.random.default_rng(15)


# ---------- drawing helpers ----------
def rect_pts(cx, cy, w, h, angle=0):
    box = cv2.boxPoints(((cx, cy), (w, h), angle))
    return np.int32(box)


def regular_poly(cx, cy, r, n, rot=0):
    a = np.deg2rad(rot) + np.arange(n) * 2 * np.pi / n - np.pi / 2
    return np.int32(np.stack([cx + r * np.cos(a), cy + r * np.sin(a)], 1))


def tri(cx, cy, r, rot=0):
    return regular_poly(cx, cy, r, 3, rot)


def fill(img, pts, color, hollow=False):
    if hollow:
        cv2.polylines(img, [pts], True, color, 6, cv2.LINE_AA)
    else:
        cv2.fillPoly(img, [pts], color, cv2.LINE_AA)


def circle(img, c, r, color, hollow=False):
    cv2.circle(img, c, r, color, 6 if hollow else -1, cv2.LINE_AA)


def canvas(w, h, color):
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = color
    return img


def gradient(w, h, c1, c2):
    t = np.linspace(0, 1, w)[None, :, None]
    row = (np.array(c1) * (1 - t) + np.array(c2) * t).astype(np.uint8)
    return np.repeat(row, h, axis=0)


def noise(img, sigma):
    n = rng.normal(0, sigma, img.shape)
    return np.clip(img.astype(np.float32) + n, 0, 255).astype(np.uint8)


# BGR colors
RED, GREEN, BLUE = (40, 40, 220), (60, 170, 60), (200, 90, 30)
YELLOW, PURPLE, ORANGE = (30, 210, 240), (160, 60, 140), (20, 130, 245)
BLACK, WHITE, GREY = (20, 20, 20), (245, 245, 245), (120, 120, 120)


def build():
    imgs = {}

    # 01 basic: white bg, one of each
    im = canvas(800, 600, WHITE)
    circle(im, (150, 150), 90, RED)
    fill(im, rect_pts(420, 150, 240, 130), BLUE)
    fill(im, rect_pts(660, 160, 150, 150), GREEN)
    fill(im, tri(200, 430, 120), ORANGE)
    fill(im, regular_poly(520, 430, 110, 5), PURPLE)
    imgs["01_basic_white"] = im

    # 02 dark background
    im = canvas(700, 500, (25, 25, 25))
    circle(im, (130, 130), 80, YELLOW)
    fill(im, tri(360, 140, 100, 0), (230, 230, 230))
    fill(im, rect_pts(570, 140, 160, 160), RED)
    fill(im, regular_poly(200, 370, 90, 6), GREEN)
    fill(im, rect_pts(480, 370, 280, 120), BLUE)
    imgs["02_dark_background"] = im

    # 03 colored background
    im = canvas(800, 600, (180, 120, 40))
    circle(im, (600, 160), 110, YELLOW)
    fill(im, rect_pts(200, 160, 200, 200), WHITE)
    fill(im, tri(200, 440, 130, 180), ORANGE)
    fill(im, rect_pts(560, 440, 300, 140), RED)
    imgs["03_colored_background"] = im

    # 04 rotated shapes
    im = canvas(800, 600, WHITE)
    fill(im, rect_pts(180, 170, 180, 180, 30), RED)
    fill(im, rect_pts(500, 170, 300, 120, -20), BLUE)
    fill(im, tri(200, 440, 120, 40), GREEN)
    fill(im, regular_poly(560, 430, 110, 5, 20), PURPLE)
    imgs["04_rotated_shapes"] = im

    # 05 many circles, different sizes
    im = canvas(900, 600, (235, 240, 245))
    for c, r, col in [((120, 120), 80, RED), ((340, 140), 50, BLUE),
                      ((520, 130), 100, GREEN), ((760, 140), 35, ORANGE),
                      ((200, 420), 120, PURPLE), ((520, 430), 70, YELLOW),
                      ((760, 440), 95, BLACK)]:
        circle(im, c, r, col)
    imgs["05_circles_sizes"] = im

    # 06 squares vs rectangles
    im = canvas(800, 500, WHITE)
    fill(im, rect_pts(120, 130, 150, 150), BLUE)
    fill(im, rect_pts(370, 130, 260, 120), GREEN)
    fill(im, rect_pts(640, 130, 100, 100), RED)
    fill(im, rect_pts(160, 370, 220, 90), ORANGE)
    fill(im, rect_pts(430, 370, 140, 140), PURPLE)
    fill(im, rect_pts(670, 370, 90, 200), BLACK)
    imgs["06_squares_vs_rectangles"] = im

    # 07 triangles of all kinds
    im = canvas(800, 500, (250, 250, 250))
    fill(im, tri(140, 150, 110), RED)
    fill(im, np.int32([[300, 60], [300, 240], [520, 240]]), BLUE)   # right
    fill(im, np.int32([[580, 230], [780, 230], [620, 70]]), GREEN)  # scalene
    fill(im, tri(220, 380, 100, 180), PURPLE)
    fill(im, np.int32([[420, 450], [740, 450], [580, 330]]), ORANGE)  # obtuse-ish
    imgs["07_triangles"] = im

    # 08 polygons
    im = canvas(800, 600, WHITE)
    fill(im, regular_poly(150, 160, 110, 5), RED)
    fill(im, regular_poly(400, 160, 110, 6), BLUE)
    fill(im, regular_poly(650, 160, 110, 8), GREEN)
    fill(im, regular_poly(260, 440, 120, 6, 30), ORANGE)
    fill(im, regular_poly(560, 440, 120, 5, 36), PURPLE)
    imgs["08_polygons"] = im

    # 09 gradient background
    im = gradient(800, 600, (255, 230, 200), (90, 60, 40))
    circle(im, (160, 160), 100, RED)
    fill(im, rect_pts(450, 160, 160, 160), YELLOW)
    fill(im, tri(680, 170, 100), WHITE)
    fill(im, rect_pts(300, 440, 320, 140), GREEN)
    fill(im, regular_poly(640, 440, 110, 6), ORANGE)
    imgs["09_gradient_background"] = im

    # 10 noisy, "photo-like" (noise + blur + lighting)
    im = canvas(800, 600, (215, 215, 210))
    circle(im, (170, 170), 110, BLUE)
    fill(im, rect_pts(470, 170, 240, 150, 10), RED)
    fill(im, tri(220, 450, 120), GREEN)
    fill(im, rect_pts(560, 440, 170, 170), BLACK)
    light = gradient(800, 600, (40, 40, 40), (0, 0, 0))
    im = cv2.subtract(im, light)
    im = cv2.GaussianBlur(noise(im, 18), (5, 5), 0)
    imgs["10_noisy_photo_like"] = im

    # 11 hollow (outline) shapes
    im = canvas(800, 500, WHITE)
    circle(im, (140, 140), 90, BLACK, hollow=True)
    fill(im, rect_pts(400, 140, 220, 130), BLUE, hollow=True)
    fill(im, rect_pts(660, 140, 150, 150), RED, hollow=True)
    fill(im, tri(220, 370, 110), GREEN, hollow=True)
    fill(im, regular_poly(560, 370, 110, 6), PURPLE, hollow=True)
    imgs["11_hollow_outlines"] = im

    # 12 small image, mixed tiny + large
    im = canvas(500, 400, (60, 40, 70))
    circle(im, (110, 110), 70, (200, 230, 255))
    circle(im, (235, 55), 25, YELLOW)
    fill(im, rect_pts(360, 120, 150, 100), (120, 220, 120))
    fill(im, tri(120, 300, 80), ORANGE)
    fill(im, rect_pts(340, 300, 90, 90), (240, 240, 240))
    fill(im, rect_pts(460, 330, 40, 40), RED)
    imgs["12_small_mixed"] = im

    return imgs


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for name, im in build().items():
        cv2.imwrite(os.path.join(OUT, name + ".png"), im)
        print("saved", name)
