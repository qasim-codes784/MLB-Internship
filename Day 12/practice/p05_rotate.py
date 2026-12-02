"""5. Rotate the image by 90, 180 and 270 degrees (plus an arbitrary 45 bonus)."""
import os
from _common import image_path, show, OUTPUT
from image_ops import load_image, rotate_image, save_image

img = load_image(image_path())
for angle in (90, 180, 270, 45):
    out = rotate_image(img, angle)
    save_image(out, os.path.join(OUTPUT, f"05_rotate_{angle}.jpg"))
    print(f"{angle:3d} deg -> {out.shape[1]}x{out.shape[0]}  (90/270 swap width & height)")
show("Rotated 90", rotate_image(img, 90))
