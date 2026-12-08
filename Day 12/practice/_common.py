"""Shared setup for the practice scripts: paths, your name, and a safe show()."""
import os
import sys

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "toolkit"))

OUTPUT = os.path.join(ROOT, "output")
DEFAULT_IMAGE = os.path.join(ROOT, "sample_images", "landscape.jpg")
MY_NAME = "Your Name"   # <-- put your name here

# Set NO_SHOW=1 to skip windows (headless servers / CI)
SHOW = os.environ.get("NO_SHOW") != "1"


def image_path():
    """First CLI argument or the default sample image."""
    return sys.argv[1] if len(sys.argv) > 1 else DEFAULT_IMAGE


def show(title, img):
    """cv2.imshow + waitKey, skipped when there's no display."""
    if not SHOW:
        return
    try:
        cv2.imshow(title, img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    except cv2.error:
        print("(no display available - skipping window)")
