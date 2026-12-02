"""
Image Processing Toolkit - menu-driven CLI.
Run:  python toolkit/toolkit_cli.py
Operations stack on the current image; Undo steps back; Reset returns to original.
"""
import os
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import image_ops as ops  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT = os.path.join(ROOT, "output", "toolkit")

MENU = """
========== IMAGE PROCESSING TOOLKIT ==========
 1. Load image            9. Add custom text
 2. Show image info      10. Brightness / contrast
 3. Grayscale            11. BGR vs RGB demo
 4. Resize               12. Side-by-side preview
 5. Rotate               13. Save processed image
 6. Flip                 14. Undo last step
 7. Crop                 15. Reset to original
 8. Draw shapes           0. Exit
==============================================="""


class Toolkit:
    def __init__(self):
        self.path = None
        self.original = None
        self.current = None
        self.history = []   # previous versions, for undo
        self.steps = []     # names of applied operations, used in the save filename

    # ---------- helpers
    def need_image(self):
        if self.current is None:
            print("! Load an image first (option 1).")
            return False
        return True

    def apply(self, name, new_img):
        self.history.append(self.current)
        self.current = new_img
        self.steps.append(name)
        h, w = new_img.shape[:2]
        print(f"OK {name} -> {w}x{h}")
        self.preview(name)

    def preview(self, title="Preview"):
        if os.environ.get("NO_SHOW") == "1":
            return
        try:
            cv2.imshow(title, ops.resize_image(self.current, height=600)
                       if self.current.shape[0] > 600 else self.current)
            print("(press any key on the image window to continue)")
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        except cv2.error:
            pass  # headless: no window

    # ---------- operations
    def load(self):
        path = ask("Image path", os.path.join(ROOT, "sample_images", "landscape.jpg"))
        try:
            self.original = ops.load_image(path)
        except FileNotFoundError as e:
            print("!", e)
            return
        self.path, self.current = path, self.original.copy()
        self.history, self.steps = [], []
        print("Loaded", path)
        self.info()

    def info(self):
        for k, v in ops.image_info(self.current, self.path if not self.steps else None).items():
            print(f"  {k:16s}: {v}")

    def resize(self):
        mode = ask("Resize by [1] width x height  [2] width only (keep ratio)  [3] scale", "3")
        if mode == "1":
            out = ops.resize_image(self.current, width=ask_int("Width", 640), height=ask_int("Height", 480))
        elif mode == "2":
            out = ops.resize_image(self.current, width=ask_int("Width", 640))
        else:
            out = ops.resize_image(self.current, scale=ask_float("Scale (e.g. 0.5, 2)", 0.5))
        self.apply("resize", out)

    def rotate(self):
        angle = ask_int("Angle clockwise (90/180/270 or any)", 90)
        self.apply(f"rot{angle}", ops.rotate_image(self.current, angle))

    def flip(self):
        mode = {"1": "horizontal", "2": "vertical", "3": "both"}.get(
            ask("[1] horizontal  [2] vertical  [3] both", "1"), "horizontal")
        self.apply(f"flip_{mode}", ops.flip_image(self.current, mode))

    def crop(self):
        h, w = self.current.shape[:2]
        print(f"Image is {w}x{h}. Presets: center, top_left, top_right, bottom_left, bottom_right")
        choice = ask("Preset name or 'custom'", "center")
        try:
            if choice == "custom":
                out = ops.crop_image(self.current, ask_int("x", 0), ask_int("y", 0),
                                     ask_int("width", w // 2), ask_int("height", h // 2))
            else:
                out = ops.crop_named_region(self.current, choice)
        except (ValueError, KeyError) as e:
            print("! Bad crop:", e)
            return
        self.apply("crop", out)

    def shapes(self):
        picked = ask("Shapes (comma list): rectangle,circle,line,polygon", "rectangle,circle,line,polygon")
        shapes = [s.strip() for s in picked.split(",")]
        b, g, r = (ask_int(c, d) for c, d in (("Blue 0-255", 0), ("Green 0-255", 255), ("Red 0-255", 0)))
        self.apply("shapes", ops.draw_shapes(self.current, shapes, (b, g, r), ask_int("Thickness", 3)))

    def text(self):
        txt = ask("Text", ops.signature_text("Your Name"))
        self.apply("text", ops.add_text(self.current, txt))

    def brightness(self):
        b = ask_int("Brightness (-100..100)", 30)
        c = ask_float("Contrast (0.5..3.0)", 1.2)
        self.apply("bc", ops.adjust_brightness_contrast(self.current, b, c))

    def bgr_rgb(self):
        demo = ops.bgr_vs_rgb_demo(ops.ensure_bgr(self.current))
        path = ops.save_image(demo, os.path.join(OUTPUT, "bgr_vs_rgb.jpg"))
        print("Saved demo:", path)
        self._show_temp("BGR vs RGB", demo)

    def compare(self):
        combo = ops.side_by_side(self.original, self.current)
        path = ops.save_image(combo, os.path.join(OUTPUT, "side_by_side.jpg"))
        print("Saved comparison:", path)
        self._show_temp("Original vs Processed", combo)

    def save(self):
        base = os.path.splitext(os.path.basename(self.path))[0]
        default = os.path.join(OUTPUT, f"{base}_{'_'.join(self.steps) or 'copy'}.jpg")
        print("Saved:", ops.save_image(self.current, ask("Save as", default)))

    def undo(self):
        if not self.history:
            print("Nothing to undo.")
            return
        self.current = self.history.pop()
        print("Undid:", self.steps.pop())

    def reset(self):
        self.current, self.history, self.steps = self.original.copy(), [], []
        print("Back to original.")

    def _show_temp(self, title, img):
        cur, self.current = self.current, img
        self.preview(title)
        self.current = cur

    def gray(self):
        self.apply("gray", ops.to_grayscale(self.current))

    # ---------- loop
    def run(self):
        actions = {
            "2": self.info, "3": self.gray, "4": self.resize, "5": self.rotate, "6": self.flip,
            "7": self.crop, "8": self.shapes, "9": self.text, "10": self.brightness,
            "11": self.bgr_rgb, "12": self.compare, "13": self.save, "14": self.undo, "15": self.reset,
        }
        while True:
            print(MENU)
            if self.current is not None:
                print(f" Current: {os.path.basename(self.path)} | steps: {' > '.join(self.steps) or 'none'}")
            choice = input("Choose: ").strip()
            if choice == "0":
                print("Bye.")
                break
            if choice == "1":
                self.load()
            elif choice in actions:
                if self.need_image():
                    actions[choice]()
            else:
                print("! Invalid option.")


# ---------- input helpers (Enter = default)
def ask(prompt, default):
    val = input(f"{prompt} [{default}]: ").strip()
    return val or str(default)


def ask_int(prompt, default):
    while True:
        try:
            return int(ask(prompt, default))
        except ValueError:
            print("! Enter a whole number.")


def ask_float(prompt, default):
    while True:
        try:
            return float(ask(prompt, default))
        except ValueError:
            print("! Enter a number.")


if __name__ == "__main__":
    Toolkit().run()
