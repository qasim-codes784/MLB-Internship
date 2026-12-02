"""7. Draw rectangle, circle, line, polygon + add your name and today's date."""
import os
from datetime import date

import cv2
import numpy as np
from _common import image_path, show, OUTPUT, MY_NAME
from image_ops import load_image, save_image, add_text, signature_text

img = load_image(image_path())
canvas = img.copy()                 # never draw on the original
H, W = canvas.shape[:2]

# Colors are (B, G, R)!  (0,0,255) is RED, not blue.
cv2.rectangle(canvas, (50, 50), (W // 3, H // 3), (0, 255, 0), 4)          # green box
cv2.circle(canvas, (W * 2 // 3, H // 3), min(W, H) // 7, (0, 0, 255), 4)   # red circle
cv2.circle(canvas, (W * 2 // 3, H // 3), 8, (0, 0, 255), -1)               # thickness -1 = filled
cv2.line(canvas, (0, H - 40), (W, H // 2), (255, 0, 0), 4)                 # blue line
pts = np.array([[W // 4, H // 2], [W // 3, H * 3 // 5], [W // 4, H * 7 // 10],
                [W // 8, H * 7 // 10], [W // 12, H * 3 // 5]], np.int32).reshape(-1, 1, 2)
cv2.polylines(canvas, [pts], True, (0, 255, 255), 4)                       # yellow polygon

cv2.putText(canvas, "Day 12 - OpenCV", (60, 110), cv2.FONT_HERSHEY_SIMPLEX, 1.2,
            (255, 255, 255), 3, cv2.LINE_AA)
canvas = add_text(canvas, signature_text(MY_NAME))   # name + today's date, bottom-left

save_image(canvas, os.path.join(OUTPUT, "07_shapes_and_text.jpg"))
print("Drew 4 shapes + text dated", date.today())
show("Shapes + text", canvas)
