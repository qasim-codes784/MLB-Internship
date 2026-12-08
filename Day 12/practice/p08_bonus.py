"""Bonus: brightness/contrast, BGR vs RGB, side-by-side comparison."""
import os
from _common import image_path, show, OUTPUT
from image_ops import (load_image, save_image, adjust_brightness_contrast,
                       bgr_vs_rgb_demo, side_by_side, bgr_to_rgb)

img = load_image(image_path())
bright = adjust_brightness_contrast(img, brightness=50, contrast=1.0)
contrast = adjust_brightness_contrast(img, brightness=0, contrast=1.6)
dark = adjust_brightness_contrast(img, brightness=-60, contrast=0.8)
for name, out in [("brighter", bright), ("high_contrast", contrast), ("darker", dark)]:
    save_image(out, os.path.join(OUTPUT, f"08_{name}.jpg"))

save_image(side_by_side(img, contrast, ("Original", "Contrast x1.6")), os.path.join(OUTPUT, "08_side_by_side.jpg"))
save_image(bgr_vs_rgb_demo(img), os.path.join(OUTPUT, "08_bgr_vs_rgb.jpg"))

b, g, r = img[0, 0]
print(f"Pixel (0,0) as BGR: B={b} G={g} R={r}")
print(f"Same pixel as RGB : {bgr_to_rgb(img)[0, 0]}  <- R and B swapped")
show("BGR vs RGB", bgr_vs_rgb_demo(img))
