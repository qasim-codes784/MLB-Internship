"""
Day 16 - Build the 3 input videos from the Traffic Vehicles Object Detection dataset.

The dataset ships frames (images) + per-frame CSV stats, not video files.
A video is just frames played at a fixed FPS, so this script turns each
dataset frame into a 30-second clip with a smooth dashcam-style camera move
(zoom / pan / small shake), written with cv2.VideoWriter at 50-60 FPS.

    video1_traffic_clean.mp4     00_1.png   60 FPS  zoom-in toward the car (daylight, clean)
    video2_traffic_lowlight.mp4  00_16.png  50 FPS  pan, darkened + sensor noise (dusk camera)
    video3_traffic_busy.mp4      00_76.png  60 FPS  lateral pan across a busy roadside

Usage:
    python make_dataset_videos.py
    python make_dataset_videos.py --seconds 45 --size 1280x720
"""

import argparse
import os

import cv2
import numpy as np

from h264 import compress

IMG_DIR = os.path.join("dataset", "images")
OUT_DIR = os.path.join("videos", "input")
rng = np.random.default_rng(16)

# name, image, fps, motion, look
CLIPS = [
    ("video1_traffic_clean", "00_1.png", 60, "zoom_in", "clean"),
    ("video2_traffic_lowlight", "00_16.png", 50, "pan_right", "lowlight"),
    ("video3_traffic_busy", "00_76.png", 60, "pan_left", "clean"),
]


def ease(t):
    """Smooth 0 -> 1 -> 0 over t in [0, 1] (camera moves out and back)."""
    return 0.5 - 0.5 * np.cos(2 * np.pi * t)


def load(name):
    img = cv2.imread(os.path.join(IMG_DIR, name))
    if img is None:
        raise FileNotFoundError(os.path.join(IMG_DIR, name))
    if name == "00_16.png":            # crop off the "Activate Windows" watermark
        img = img[:668]
    return img


def camera(img, t, motion, W, H):
    """Return one W x H frame: the image seen through a moving virtual camera."""
    h, w = img.shape[:2]
    cover = max(W / w, H / h)          # scale so the image fills the frame
    e = ease(t)
    if motion == "zoom_in":
        z, fx, fy = 1.05 + 0.25 * e, 0.5, 0.7 + 0.25 * e      # push toward the car
    elif motion == "pan_right":
        z, fx, fy = 1.2, 0.2 + 0.6 * e, 0.95
    else:  # pan_left
        z, fx, fy = 1.15 + 0.1 * e, 0.8 - 0.6 * e, 0.85
    s = cover * z
    # tiny handheld shake
    jx, jy = np.sin(t * 97) * 1.5, np.cos(t * 83) * 1.5
    # place point (fx, fy) of the scaled image so the crop stays inside it
    tx = -(fx * (w * s - W)) + jx
    ty = -(fy * (h * s - H)) + jy
    M = np.float32([[s, 0, tx], [0, s, ty]])
    return cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REFLECT)


def lowlight(frame):
    """Dusk camera: darker, blue cast, per-frame sensor noise."""
    f = frame.astype(np.float32) / 255.0
    f = np.power(f, 1.8) * 0.75                         # darken (gamma)
    f[..., 0] *= 1.15                                   # slight blue tint (BGR)
    f = f * 255 + rng.normal(0, 9, f.shape)             # sensor noise
    return np.clip(f, 0, 255).astype(np.uint8)


def make(name, image, fps, motion, look, seconds, W, H):
    img = load(image)
    path = os.path.join(OUT_DIR, f"{name}.mp4")
    wr = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    if not wr.isOpened():
        raise IOError(f"Could not create {path}")
    n = int(fps * seconds)
    for i in range(n):
        frame = camera(img, i / n, motion, W, H)
        if look == "lowlight":
            frame = lowlight(frame)
        wr.write(frame)
    wr.release()
    codec = "h264" if compress(path) else "mp4v"
    print(f"{path:<45} {W}x{H}  {fps} FPS  {n} frames  {seconds}s  [{codec}]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=30)
    ap.add_argument("--size", default="854x480", help="WxH of the output videos")
    a = ap.parse_args()
    W, H = map(int, a.size.lower().split("x"))
    os.makedirs(OUT_DIR, exist_ok=True)
    for clip in CLIPS:
        make(*clip, a.seconds, W, H)


if __name__ == "__main__":
    main()
