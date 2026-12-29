"""Optional dataset regeneration. Requires scikit-image 0.26.0."""

import json
from pathlib import Path

import cv2 as cv
import numpy as np
from skimage import data

ROOT = Path(__file__).resolve().parent / "pairs"


def save(folder, a, b):
    folder.mkdir(parents=True, exist_ok=True)
    for label, img in zip("ab", (a, b)):
        if img.ndim == 3:
            img = cv.cvtColor(img, cv.COLOR_RGB2BGR)
        if not cv.imwrite(str(folder / f"{label}.png"), img):
            raise OSError(folder)


def main():
    a, b, disparity = data.stereo_motorcycle()
    save(ROOT / "01_motorcycle", a, b)
    np.savez_compressed(ROOT / "01_motorcycle" / "disparity.npz", disparity=disparity)
    info = {
        "01_motorcycle": {"change": "Left and right stereo cameras", "matrix": None}
    }
    cases = [
        ("coffee", 26, 1, "26 degree rotation"),
        ("camera", 0, 1.35, "35 percent zoom"),
        ("chelsea", 0, 1, "Reduced light and contrast"),
        ("rocket", 0, 1, "Perspective change"),
        ("astronaut", -18, 0.83, "Rotation and reduced scale"),
        ("coins", 0, 1, "Gaussian blur, sigma 1.6"),
        ("brick", 0, 1, "Horizontal shift by 22 percent"),
        ("grass", 34, 1.2, "Rotation and zoom"),
        ("text", 0, 1, "Partial occlusion"),
    ]
    for i, (name, angle, scale, desc) in enumerate(cases, 2):
        a = getattr(data, name)()
        h, w = a.shape[:2]
        H = np.eye(3)
        H[:2] = cv.getRotationMatrix2D((w / 2, h / 2), angle, scale)
        if name == "brick":
            H[0, 2] = round(0.22 * w)
        if name == "rocket":
            H = cv.getPerspectiveTransform(
                np.float32([[0, 0], [w, 0], [w, h], [0, h]]),
                np.float32(
                    [[0.13 * w, 0.06 * h], [0.91 * w, 0.14 * h], [w, h], [0, 0.92 * h]]
                ),
            )
        b = cv.warpPerspective(a, H, (w, h), borderMode=cv.BORDER_REPLICATE)
        if name == "chelsea":
            b = cv.convertScaleAbs(b, alpha=0.55, beta=5)
        if name == "coins":
            b = cv.GaussianBlur(b, (0, 0), 1.6)
        if name == "text":
            b[:, w // 3 : 2 * w // 3] = 200
        key = f"{i:02}_{name}"
        save(ROOT / key, a, b)
        info[key] = {"change": desc, "matrix": H.tolist()}
    (ROOT / "manifest.json").write_text(
        json.dumps(info, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
