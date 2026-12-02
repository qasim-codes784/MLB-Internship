"""4. Crop different regions of an image (cropping = NumPy slicing img[y1:y2, x1:x2])."""
import os
from _common import image_path, show, OUTPUT
from image_ops import load_image, crop_named_region, crop_image, save_image

img = load_image(image_path())
for region in ["center", "top_left", "top_right", "bottom_left", "bottom_right"]:
    out = crop_named_region(img, region)
    save_image(out, os.path.join(OUTPUT, f"04_crop_{region}.jpg"))
    print(f"{region:13s} -> {out.shape[1]}x{out.shape[0]}")

custom = crop_image(img, x=100, y=50, w=300, h=200)   # custom box
save_image(custom, os.path.join(OUTPUT, "04_crop_custom.jpg"))
show("Center crop", crop_named_region(img, "center"))
