"""
Practice 1-5: image transformations with OpenCV.

    1. Translation   - shift horizontally and vertically
    2. Rotation      - several angles, with and without cropping
    3. Scaling       - up and down, different interpolations
    4. Affine        - 3 point pairs -> 2x3 matrix (shear / skew)
    5. Perspective   - 4 point pairs -> 3x3 matrix, straighten a tilted document

Every result goes to outputs/transformations/.
"""

import os

import cv2
import numpy as np

from doc_pipeline import draw_corners, find_document_corners, warp_document
from viz import imwrite, save_grid

OUT = os.path.join("outputs", "transformations")
os.makedirs(OUT, exist_ok=True)

img = cv2.imread(os.path.join("dataset", "sample_photos", "mustang.jpg"))
h, w = img.shape[:2]
print(f"Input image: {w}x{h}")


def save(name, image):
    imwrite(os.path.join(OUT, name), image)


# ------------------------------------------------------------ 1. translation
def translate(image, tx, ty):
    """M = [[1, 0, tx], [0, 1, ty]] moves every pixel by (tx, ty)."""
    M = np.float32([[1, 0, tx], [0, 1, ty]])
    return cv2.warpAffine(image, M, (image.shape[1], image.shape[0]))


shifts = {"right 150": (150, 0), "left 150": (-150, 0), "down 100": (0, 100),
          "up 100": (0, -100), "right 150 + down 100": (150, 100)}
results = [img]
for label, (tx, ty) in shifts.items():
    out = translate(img, tx, ty)
    save(f"translate_{tx}_{ty}.jpg", out)
    results.append(out)
save_grid(results, ["original"] + list(shifts), os.path.join(OUT, "1_translation.png"),
          cols=3, suptitle="Translation")


# ------------------------------------------------------------ 2. rotation
def rotate(image, angle, scale=1.0):
    """Rotate around the centre. Corners that leave the frame are cut off."""
    M = cv2.getRotationMatrix2D((image.shape[1] / 2, image.shape[0] / 2), angle, scale)
    return cv2.warpAffine(image, M, (image.shape[1], image.shape[0]))


def rotate_bound(image, angle):
    """Rotate and enlarge the canvas so nothing is cut off."""
    (hh, ww) = image.shape[:2]
    M = cv2.getRotationMatrix2D((ww / 2, hh / 2), angle, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(hh * sin + ww * cos), int(hh * cos + ww * sin)
    M[0, 2] += nw / 2 - ww / 2
    M[1, 2] += nh / 2 - hh / 2
    return cv2.warpAffine(image, M, (nw, nh))


results, titles = [img], ["original"]
for angle in (15, 45, 90, -30, 180):
    out = rotate(img, angle)
    save(f"rotate_{angle}.jpg", out)
    results.append(out)
    titles.append(f"{angle} deg")
bound = rotate_bound(img, 45)
save("rotate_45_no_crop.jpg", bound)
results.append(bound)
titles.append("45 deg, canvas enlarged")
results.append(cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE))
titles.append("cv2.rotate 90 (lossless)")
save_grid(results, titles, os.path.join(OUT, "2_rotation.png"), cols=4, suptitle="Rotation")


# ------------------------------------------------------------ 3. scaling
small = cv2.resize(img, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
half = cv2.resize(img, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
fixed = cv2.resize(img, (640, 640))  # ignores the aspect ratio on purpose
save("scale_0.25.jpg", small)
save("scale_0.5.jpg", half)
save("scale_640x640_stretched.jpg", fixed)

# upscale the small copy back by 4x with 3 interpolations and compare a crop
ups = {}
for name, flag in [("nearest", cv2.INTER_NEAREST), ("linear", cv2.INTER_LINEAR), ("cubic", cv2.INTER_CUBIC)]:
    ups[name] = cv2.resize(small, (w, h), interpolation=flag)
    save(f"scale_up_4x_{name}.jpg", ups[name])
y0, x0 = int(h * 0.42), int(w * 0.38)  # crop around the headlight
crop = lambda im: im[y0:y0 + 160, x0:x0 + 220]  # noqa: E731
psnr = {k: cv2.PSNR(img, v) for k, v in ups.items()}
for k, v in psnr.items():
    print(f"upscale 4x {k:8s}: PSNR vs original = {v:.2f} dB")
save_grid([img, half, small, fixed, crop(img)] + [crop(v) for v in ups.values()],
          [f"original {w}x{h}", f"0.5x {half.shape[1]}x{half.shape[0]}",
           f"0.25x {small.shape[1]}x{small.shape[0]}", "640x640 (stretched)", "original crop"]
          + [f"4x up, {k} ({psnr[k]:.1f} dB)" for k in ups],
          os.path.join(OUT, "3_scaling.png"), cols=4, suptitle="Scaling (note: grid cells are resized for display)")


# ------------------------------------------------------------ 4. affine
# Three points before and after. Parallel lines stay parallel.
src = np.float32([[0, 0], [w - 1, 0], [0, h - 1]])
affines = {
    "shear right": np.float32([[0, 0], [w - 1, 0], [w * 0.25, h - 1]]),
    "squeeze + tilt": np.float32([[w * 0.1, h * 0.15], [w * 0.85, h * 0.05], [w * 0.2, h * 0.9]]),
    "mirror": np.float32([[w - 1, 0], [0, 0], [w - 1, h - 1]]),
}
results, titles = [img], ["original"]
for label, dst in affines.items():
    M = cv2.getAffineTransform(src, dst)
    out = cv2.warpAffine(img, M, (w, h))
    vis = out.copy()
    for p in dst.astype(int):
        cv2.circle(vis, tuple(p), 10, (0, 0, 255), -1)
    save(f"affine_{label.replace(' ', '_').replace('+', 'and')}.jpg", out)
    results.append(vis)
    titles.append(label)
    print(f"affine '{label}' matrix:\n{np.round(M, 3)}")
save_grid(results, titles, os.path.join(OUT, "4_affine.png"), cols=4,
          suptitle="Affine (red dots = where the 3 source corners went)")


# ------------------------------------------------------------ 5. perspective
doc = cv2.imread(os.path.join("dataset", "documents", "08_letter_steep.jpg"))
corners = find_document_corners(doc)  # automatic, see doc_pipeline.py
print("document corners (TL, TR, BR, BL):\n", corners.round(1))
flat = warp_document(doc, corners)
save("perspective_input_with_corners.jpg", draw_corners(doc, corners))
save("perspective_straightened.jpg", flat)

# perspective also works the other way: "tilt" a flat image into a scene
dst = np.float32([[w * 0.2, h * 0.1], [w * 0.8, h * 0.2], [w * 0.95, h * 0.95], [w * 0.05, h * 0.8]])
M = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), dst)
tilted = cv2.warpPerspective(img, M, (w, h))
save("perspective_tilt_photo.jpg", tilted)
print("perspective matrix (3x3):\n", np.round(M, 4))

save_grid([draw_corners(doc, corners), flat, tilted],
          ["tilted document + detected corners", "straightened (top-down view)", "photo tilted into 3D"],
          os.path.join(OUT, "5_perspective.png"), cols=3, size=4, suptitle="Perspective transform")

print("Done. Results in", OUT)
