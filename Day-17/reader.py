from functools import lru_cache

import cv2
import easyocr
import numpy as np
import torch
from PIL import Image, ImageOps

MODES = ("Original", "Grayscale", "Enhanced")


@lru_cache(maxsize=1)
def model():
    torch.set_num_threads(3)
    return easyocr.Reader(["en"], gpu=False, verbose=False)


def prepare(image, mode):
    rgb = ImageOps.exif_transpose(image).convert("RGBA")
    paper = Image.new("RGB", rgb.size, "white")
    paper.paste(rgb, mask=rgb.getchannel("A"))
    paper.thumbnail((2400, 2400))
    bgr = cv2.cvtColor(np.asarray(paper), cv2.COLOR_RGB2BGR)
    if mode == "Original":
        return bgr
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if mode == "Grayscale":
        return gray
    if mode != "Enhanced":
        raise ValueError("Unknown processing mode")
    if max(gray.shape) <= 1200:
        gray = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
    return cv2.addWeighted(gray, 1.6, cv2.GaussianBlur(gray, (0, 0), 1.2), -0.6, 0)


def extract(image, mode):
    pixels = prepare(image, mode)
    return "\n".join(model().readtext(pixels, detail=0, workers=0))
