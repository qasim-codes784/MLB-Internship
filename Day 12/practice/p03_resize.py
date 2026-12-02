"""3. Resize an image to different resolutions."""
import os
from _common import image_path, show, OUTPUT
from image_ops import load_image, resize_image, save_image

img = load_image(image_path())
h, w = img.shape[:2]
jobs = {
    "640x480_stretched": dict(width=640, height=480),   # ignores aspect ratio
    "width_320_aspect": dict(width=320),                # keeps aspect ratio
    "half_scale": dict(scale=0.5),
    "double_scale": dict(scale=2.0),
    "thumbnail_150": dict(width=150),
}
print(f"Original: {w}x{h}")
for name, kw in jobs.items():
    out = resize_image(img, **kw)
    save_image(out, os.path.join(OUTPUT, f"03_resize_{name}.jpg"))
    print(f"{name:20s} -> {out.shape[1]}x{out.shape[0]}")
show("Half scale", resize_image(img, scale=0.5))
