"""
Practice 6-9: image enhancement with OpenCV.

    6. Brightness up and down     (beta in  new = alpha * old + beta)
    7. Contrast                   (alpha, histogram equalisation, CLAHE)
    8. Gaussian, median and bilateral filters on two kinds of noise
    9. Sharpening                 (3x3 kernel and unsharp mask)

Results and a metrics table go to outputs/enhancement/.
"""

import os

import cv2
import numpy as np
import pandas as pd

from doc_pipeline import quality_metrics
from viz import imwrite, save_grid

OUT = os.path.join("outputs", "enhancement")
os.makedirs(OUT, exist_ok=True)
PHOTOS = os.path.join("dataset", "sample_photos")
rng = np.random.default_rng(13)
rows = []


def save(name, image):
    imwrite(os.path.join(OUT, name), image)


def log(step, label, image):
    m = quality_metrics(image)
    rows.append({"step": step, "version": label, **{k: round(v, 1) for k, v in m.items()}})


# ------------------------------------------------------------ 6. brightness
valley = cv2.imread(os.path.join(PHOTOS, "valley.jpg"))
bright = {"original": valley}
for beta in (-80, -40, 40, 80):
    # convertScaleAbs clips to 0..255, plain numpy uint8 addition would wrap around
    bright[f"beta {beta:+d}"] = cv2.convertScaleAbs(valley, alpha=1.0, beta=beta)
# HSV method: change only V, so colours keep their hue
hsv = cv2.cvtColor(valley, cv2.COLOR_BGR2HSV)
hsv[..., 2] = cv2.add(hsv[..., 2], 60)
bright["HSV V +60"] = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
for k, v in bright.items():
    save(f"brightness_{k.replace(' ', '_').replace('+', 'plus')}.jpg", v)
    log("brightness", k, v)
save_grid(list(bright.values()), list(bright), os.path.join(OUT, "6_brightness.png"), cols=3,
          suptitle="Brightness: new = old + beta")

# ------------------------------------------------------------ 7. contrast
lake = cv2.imread(os.path.join(PHOTOS, "lake.jpg"))
flat = cv2.convertScaleAbs(lake, alpha=0.45, beta=75)  # make a dull, low-contrast copy
contrast = {"low-contrast input": flat}
for alpha in (1.5, 2.2):
    contrast[f"alpha {alpha}"] = cv2.convertScaleAbs(flat, alpha=alpha, beta=-128 * (alpha - 1))
ycc = cv2.cvtColor(flat, cv2.COLOR_BGR2YCrCb)
eq = ycc.copy()
eq[..., 0] = cv2.equalizeHist(ycc[..., 0])
contrast["histogram equalisation"] = cv2.cvtColor(eq, cv2.COLOR_YCrCb2BGR)
cl = ycc.copy()
cl[..., 0] = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(ycc[..., 0])
contrast["CLAHE"] = cv2.cvtColor(cl, cv2.COLOR_YCrCb2BGR)
contrast["original"] = lake
for k, v in contrast.items():
    save(f"contrast_{k.replace(' ', '_')}.jpg", v)
    log("contrast", k, v)
save_grid(list(contrast.values()), list(contrast), os.path.join(OUT, "7_contrast.png"), cols=6, size=2.6,
          suptitle="Contrast: alpha stretch vs equalisation vs CLAHE (alpha stretch keeps mid-grey fixed)")

# ------------------------------------------------------------ 8. blur / denoise
portrait = cv2.imread(os.path.join(PHOTOS, "portrait.jpg"))
clean = portrait
gauss_noisy = np.clip(clean.astype(np.float32) + rng.normal(0, 20, clean.shape), 0, 255).astype(np.uint8)
sp_noisy = clean.copy()
mask = rng.random(clean.shape[:2])
sp_noisy[mask < 0.03] = 0
sp_noisy[mask > 0.97] = 255

filters = {
    "Gaussian 5x5": lambda im: cv2.GaussianBlur(im, (5, 5), 0),
    "Median 5": lambda im: cv2.medianBlur(im, 5),
    "Bilateral d9": lambda im: cv2.bilateralFilter(im, 9, 75, 75),
}
psnr_rows = []
for noise_name, noisy in [("gaussian noise", gauss_noisy), ("salt and pepper", sp_noisy)]:
    imgs, titles = [noisy], [f"{noise_name} ({cv2.PSNR(clean, noisy):.1f} dB)"]
    row = {"noise": noise_name, "noisy input": round(cv2.PSNR(clean, noisy), 2)}
    for fname, f in filters.items():
        out = f(noisy)
        p = cv2.PSNR(clean, out)
        row[fname] = round(p, 2)
        imgs.append(out)
        titles.append(f"{fname} ({p:.1f} dB)")
        save(f"blur_{noise_name.replace(' ', '_')}_{fname.split()[0].lower()}.jpg", out)
    psnr_rows.append(row)
    # zoomed crop around the face so the difference is visible
    crop = lambda im: im[230:530, 180:480]  # noqa: E731
    save_grid([crop(i) for i in imgs], titles,
              os.path.join(OUT, f"8_filters_{noise_name.replace(' ', '_')}.png"), cols=4,
              suptitle=f"Noise reduction on {noise_name} (PSNR vs clean, higher is better)")
psnr = pd.DataFrame(psnr_rows)
psnr.to_csv(os.path.join(OUT, "filter_psnr.csv"), index=False)
print("\nFilter PSNR (dB):\n", psnr.to_string(index=False))

# ------------------------------------------------------------ 9. sharpening
dog = cv2.imread(os.path.join(PHOTOS, "dog.jpg"))
soft = cv2.GaussianBlur(dog, (0, 0), 1.6)  # pretend the photo is slightly out of focus
kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], np.float32)
strong = np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]], np.float32)
sharp = {
    "soft input": soft,
    "kernel [0,-1,0 / -1,5,-1]": cv2.filter2D(soft, -1, kernel),
    "kernel 9 centre (strong)": cv2.filter2D(soft, -1, strong),
    "unsharp mask 1.5": cv2.addWeighted(soft, 2.5, cv2.GaussianBlur(soft, (0, 0), 2), -1.5, 0),
    "original": dog,
}
for k, v in sharp.items():
    save(f"sharpen_{k.split()[0]}_{k.split()[-1].strip('()')}.jpg", v)
    log("sharpening", k, v)
crop = lambda im: im[230:450, 160:440]  # noqa: E731
save_grid([crop(v) for v in sharp.values()], list(sharp), os.path.join(OUT, "9_sharpening.png"),
          cols=5, size=2.8, suptitle="Sharpening (crop of the face)")

df = pd.DataFrame(rows)
df.to_csv(os.path.join(OUT, "enhancement_metrics.csv"), index=False)
print("\nMetrics (brightness = mean, contrast = std, sharpness = Laplacian variance):")
print(df.to_string(index=False))
print("\nDone. Results in", OUT)
