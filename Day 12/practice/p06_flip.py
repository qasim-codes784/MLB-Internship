"""6. Flip the image horizontally and vertically.  cv2.flip codes: 1=horizontal, 0=vertical, -1=both"""
import os
from _common import image_path, show, OUTPUT
from image_ops import load_image, flip_image, save_image

img = load_image(image_path())
for mode in ("horizontal", "vertical", "both"):
    save_image(flip_image(img, mode), os.path.join(OUTPUT, f"06_flip_{mode}.jpg"))
    print("saved flip:", mode)
show("Horizontal flip", flip_image(img, "horizontal"))
