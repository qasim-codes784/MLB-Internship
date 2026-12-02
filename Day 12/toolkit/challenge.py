"""
Challenge task: apply EVERY toolkit operation to every sample image (5 categories + extras).
Run:  python toolkit/challenge.py [your name]
Result: challenge_results/<image>/NN_operation.jpg  +  <image>/contact_sheet.jpg
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import image_ops as ops  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAMPLES = os.path.join(ROOT, "sample_images")
RESULTS = os.path.join(ROOT, "challenge_results")
# every .jpg/.png in sample_images (landscape, person, vehicle, document, object + extras)
IMAGES = sorted(os.path.splitext(f)[0] for f in os.listdir(SAMPLES)
                if f.lower().endswith((".jpg", ".jpeg", ".png")))
NAME = sys.argv[1] if len(sys.argv) > 1 else "Your Name"


def pipeline(img):
    """Ordered list of (filename, label, result) for one image."""
    return [
        ("00_original", "Original", img),
        ("01_grayscale", "Grayscale", ops.to_grayscale(img)),
        ("02_resize_half", "Resize 0.5x", ops.resize_image(img, scale=0.5)),
        ("03_resize_400w", "Resize 400w", ops.resize_image(img, width=400)),
        ("04_rotate_90", "Rotate 90", ops.rotate_image(img, 90)),
        ("05_rotate_180", "Rotate 180", ops.rotate_image(img, 180)),
        ("06_rotate_270", "Rotate 270", ops.rotate_image(img, 270)),
        ("07_flip_horizontal", "Flip H", ops.flip_image(img, "horizontal")),
        ("08_flip_vertical", "Flip V", ops.flip_image(img, "vertical")),
        ("09_crop_center", "Crop center", ops.crop_named_region(img, "center")),
        ("10_crop_top_left", "Crop top-left", ops.crop_named_region(img, "top_left")),
        ("11_shapes", "Shapes", ops.draw_shapes(img)),
        ("12_text", "Text", ops.add_text(img, ops.signature_text(NAME))),
        ("13_brightness_contrast", "Bright/Contrast", ops.adjust_brightness_contrast(img, 15, 1.15)),
        ("14_bgr_vs_rgb", "BGR vs RGB", ops.bgr_vs_rgb_demo(img)),
        ("15_side_by_side", "Side by side", ops.side_by_side(img, ops.to_grayscale(img))),
    ]


def contact_sheet(results, cols=4, cell=260):
    """Grid of every result with labels - one image to eyeball everything."""
    tiles = []
    for _, label, im in results:
        im = ops.ensure_bgr(im)
        h, w = im.shape[:2]
        s = cell / max(h, w)
        im = cv2.resize(im, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
        tile = np.full((cell + 30, cell, 3), 245, np.uint8)
        y0, x0 = 30 + (cell - im.shape[0]) // 2, (cell - im.shape[1]) // 2
        tile[y0:y0 + im.shape[0], x0:x0 + im.shape[1]] = im
        cv2.putText(tile, label, (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (30, 30, 30), 1, cv2.LINE_AA)
        tiles.append(cv2.copyMakeBorder(tile, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=(255, 255, 255)))
    while len(tiles) % cols:
        tiles.append(np.full_like(tiles[0], 255))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    return np.vstack(rows)


if __name__ == "__main__":
    for name in IMAGES:
        src = os.path.join(SAMPLES, f"{name}.jpg")
        img = ops.load_image(src)
        out_dir = os.path.join(RESULTS, name)
        results = pipeline(img)
        for fname, _, im in results:
            ops.save_image(im, os.path.join(out_dir, f"{fname}.jpg"))
        ops.save_image(contact_sheet(results), os.path.join(out_dir, "contact_sheet.jpg"))
        info = ops.image_info(img, src)
        print(f"{name:10s} {info['width']}x{info['height']}  -> {len(results)} outputs + contact sheet")
    print("Done. See challenge_results/")
