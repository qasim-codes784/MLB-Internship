"""
Day 16 - Challenge Task
Processes every video in videos/input/, saves each processed version to
videos/output/, saves a side-by-side comparison frame (PNG), and prints a
comparison table.

Usage:
    python challenge_three_videos.py               # headless batch
    python challenge_three_videos.py --display     # watch each one play
"""

import argparse
import glob
import os

import cv2
import numpy as np

from video_processing import process_frame, process_video, side_by_side

IN_DIR = os.path.join("videos", "input")
OUT_DIR = os.path.join("videos", "output")


def save_comparison_png(src, out_png):
    """Grab the middle frame and save Original | Edges as a PNG."""
    cap = cv2.VideoCapture(src)
    mid = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) // 2
    cap.set(cv2.CAP_PROP_POS_FRAMES, mid)
    ok, frame = cap.read()
    cap.release()
    if ok:
        _, _, edges = process_frame(frame)
        cv2.imwrite(out_png, side_by_side(frame, edges))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--display", action="store_true")
    a = ap.parse_args()

    videos = sorted(glob.glob(os.path.join(IN_DIR, "*.mp4")) +
                    glob.glob(os.path.join(IN_DIR, "*.avi")) +
                    glob.glob(os.path.join(IN_DIR, "*.mov")))
    if not videos:
        raise SystemExit(f"No videos found in {IN_DIR}")

    os.makedirs(OUT_DIR, exist_ok=True)
    rows = []
    for src in videos:
        name = os.path.splitext(os.path.basename(src))[0]
        dst = os.path.join(OUT_DIR, f"{name}_processed.mp4")
        r = process_video(src, dst, display=a.display)
        save_comparison_png(src, os.path.join(OUT_DIR, f"{name}_comparison.png"))
        rows.append((name, r))

    print("\n" + "=" * 78)
    print(f"{'Video':<22}{'Res':>11}{'FPS':>7}{'Frames':>8}{'Sec':>7}{'Edge %':>9}{'Proc FPS':>11}")
    print("-" * 78)
    for name, r in rows:
        print(f"{name:<22}{str(r['width'])+'x'+str(r['height']):>11}{r['fps']:>7.1f}{r['total_frames']:>8}"
              f"{r['duration_s']:>7.1f}{r['avg_edge_density_pct']:>9.2f}{r['processing_fps']:>11.1f}")
    print("=" * 78)


if __name__ == "__main__":
    main()
