"""
Generates the synthetic DOCUMENT sample with pure OpenCV drawing.
(The other samples are real Unsplash photos; the other drawing functions are kept for reference.)
Run:  python sample_images/generate_samples.py
"""
import os
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(12)


def vgrad(h, w, top, bottom):
    t = np.linspace(0, 1, h)[:, None, None]
    g = (1 - t) * np.array(top) + t * np.array(bottom)
    return np.repeat(g, w, axis=1).astype(np.uint8)


def landscape(w=1280, h=800):
    img = vgrad(h, w, (235, 170, 90), (200, 225, 255))             # sky (BGR)
    cv2.circle(img, (1020, 170), 70, (120, 230, 255), -1, cv2.LINE_AA)  # sun
    for y, col in [(470, (110, 95, 90)), (540, (80, 110, 70))]:     # mountains
        xs = np.linspace(0, w, 9)
        pts = [[0, h]] + [[int(x), int(y - rng.integers(60, 260))] for x in xs] + [[w, h]]
        cv2.fillPoly(img, [np.array(pts, np.int32)], col, cv2.LINE_AA)
    img[620:] = vgrad(h - 620, w, (60, 150, 70), (30, 90, 40))       # grass
    cv2.ellipse(img, (420, 700), (260, 40), 0, 0, 360, (170, 120, 60), -1, cv2.LINE_AA)  # lake
    for x in range(60, w, 140):                                     # trees
        base = 640 + int(rng.integers(-10, 20))
        cv2.rectangle(img, (x - 6, base - 20), (x + 6, base + 25), (30, 60, 90), -1)
        cv2.fillPoly(img, [np.array([[x - 40, base - 10], [x + 40, base - 10], [x, base - 110]])],
                     (40, 110, 40), cv2.LINE_AA)
    return img


def person(w=800, h=1000):
    img = vgrad(h, w, (210, 200, 190), (150, 140, 130))
    skin, shirt = (140, 175, 225), (150, 80, 40)
    cv2.ellipse(img, (400, 1000), (300, 260), 0, 180, 360, shirt, -1, cv2.LINE_AA)  # shoulders
    cv2.rectangle(img, (360, 600), (440, 760), skin, -1)                            # neck
    cv2.ellipse(img, (400, 470), (150, 190), 0, 0, 360, skin, -1, cv2.LINE_AA)       # face
    cv2.ellipse(img, (400, 360), (165, 120), 0, 180, 360, (30, 30, 40), -1, cv2.LINE_AA)  # hair
    for ex in (340, 460):
        cv2.ellipse(img, (ex, 470), (26, 14), 0, 0, 360, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(img, (ex, 470), 9, (50, 40, 30), -1, cv2.LINE_AA)
        cv2.line(img, (ex - 30, 435), (ex + 30, 430), (30, 30, 40), 6, cv2.LINE_AA)
    cv2.line(img, (400, 490), (390, 545), (100, 130, 190), 4, cv2.LINE_AA)
    cv2.ellipse(img, (400, 580), (55, 22), 0, 10, 170, (60, 60, 170), 6, cv2.LINE_AA)  # smile
    return img


def vehicle(w=1200, h=700):
    img = vgrad(h, w, (230, 215, 200), (190, 190, 190))
    img[520:] = (70, 70, 70)
    for x in range(0, w, 120):
        cv2.rectangle(img, (x, 600), (x + 60, 612), (230, 230, 230), -1)
    body = (40, 40, 200)
    cv2.rectangle(img, (220, 360), (980, 500), body, -1)
    cv2.fillPoly(img, [np.array([[360, 360], [450, 250], [760, 250], [860, 360]])], body, cv2.LINE_AA)
    cv2.fillPoly(img, [np.array([[385, 355], [460, 268], [595, 268], [595, 355]])], (230, 200, 160), cv2.LINE_AA)
    cv2.fillPoly(img, [np.array([[610, 355], [610, 268], [750, 268], [830, 355]])], (230, 200, 160), cv2.LINE_AA)
    cv2.rectangle(img, (950, 390), (985, 420), (120, 230, 255), -1)   # headlight
    cv2.rectangle(img, (215, 390), (240, 420), (50, 50, 255), -1)     # tail light
    for cx in (370, 830):
        cv2.circle(img, (cx, 500), 75, (25, 25, 25), -1, cv2.LINE_AA)
        cv2.circle(img, (cx, 500), 35, (180, 180, 180), -1, cv2.LINE_AA)
    return img


def document(w=850, h=1100):
    img = np.full((h, w, 3), (205, 200, 195), np.uint8)
    page = np.full((h - 80, w - 100, 3), 250, np.uint8)
    img[40:h - 40, 50:w - 50] = page
    f = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(img, "INVOICE #2026-1202", (100, 140), f, 1.3, (30, 30, 30), 3, cv2.LINE_AA)
    cv2.line(img, (100, 170), (750, 170), (60, 60, 60), 2)
    y = 230
    for i in range(14):
        n = int(rng.integers(8, 13))
        words = " ".join("lorem"[: rng.integers(3, 6)] + "ipsum"[: rng.integers(2, 5)] for _ in range(n))
        cv2.putText(img, words[:52], (100, y), f, 0.7, (70, 70, 70), 1, cv2.LINE_AA)
        y += 45
    cv2.rectangle(img, (100, 900), (750, 990), (60, 60, 60), 2)
    cv2.putText(img, "TOTAL:  PKR 48,500", (130, 960), f, 1.1, (20, 20, 160), 2, cv2.LINE_AA)
    return img


def obj(w=900, h=900):
    img = vgrad(h, w, (200, 230, 245), (120, 160, 190))
    cv2.ellipse(img, (450, 760), (260, 45), 0, 0, 360, (80, 110, 140), -1, cv2.LINE_AA)  # shadow
    mug = (60, 140, 230)
    cv2.rectangle(img, (280, 330), (580, 740), mug, -1)
    cv2.ellipse(img, (430, 740), (150, 35), 0, 0, 180, mug, -1, cv2.LINE_AA)
    cv2.ellipse(img, (430, 330), (150, 35), 0, 0, 360, (40, 90, 160), -1, cv2.LINE_AA)
    cv2.ellipse(img, (430, 332), (135, 26), 0, 0, 360, (30, 60, 90), -1, cv2.LINE_AA)    # coffee
    cv2.ellipse(img, (590, 520), (95, 120), 0, -90, 90, mug, 35, cv2.LINE_AA)            # handle
    cv2.rectangle(img, (310, 360), (335, 700), (140, 200, 250), -1)                      # highlight
    for x in (380, 440, 500):                                                            # steam
        pts = np.array([[x + int(15 * np.sin(t / 15)), 300 - t] for t in range(0, 160, 4)], np.int32)
        cv2.polylines(img, [pts], False, (245, 245, 245), 5, cv2.LINE_AA)
    return img


if __name__ == "__main__":
    for name, fn in [("document", document)]:
        path = os.path.join(HERE, f"{name}.jpg")
        cv2.imwrite(path, fn(), [cv2.IMWRITE_JPEG_QUALITY, 92])
        print("saved", path)
