"""2. Convert a color image to grayscale."""
import os
from _common import image_path, show, OUTPUT
from image_ops import load_image, to_grayscale, save_image, side_by_side

img = load_image(image_path())
gray = to_grayscale(img)            # cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
print("Color shape:", img.shape, "| Gray shape:", gray.shape, "(single channel)")

save_image(gray, os.path.join(OUTPUT, "02_grayscale.jpg"))
save_image(side_by_side(img, gray, ("Color", "Grayscale")), os.path.join(OUTPUT, "02_color_vs_gray.jpg"))
show("Grayscale", gray)
