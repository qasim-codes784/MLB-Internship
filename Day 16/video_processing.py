"""
Day 16 - Video Processing with OpenCV
Reads a video, prints its properties, runs a grayscale -> Gaussian blur -> Canny
pipeline on every frame, shows original vs processed side by side, and saves
the processed video.

Usage:
    python video_processing.py videos/input/video1.mp4
    python video_processing.py videos/input/video1.mp4 -o videos/output/video1_edges.mp4
    python video_processing.py videos/input/video1.mp4 --no-display      # headless
    python video_processing.py videos/input/video1.mp4 --low 50 --high 150 --blur 5

Keys while playing:  q = quit,  p = pause/resume
"""

import argparse
import os
import time

import cv2
import numpy as np

from h264 import compress


# ---------------------------------------------------------------- helpers
def get_video_properties(cap):
    """Return FPS, width, height, total frames and duration of an open capture."""
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0  # some files report 0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total / fps if fps else 0
    return {"fps": fps, "width": width, "height": height,
            "total_frames": total, "duration_s": duration}


def print_properties(path, props):
    print(f"\n=== {os.path.basename(path)} ===")
    print(f"FPS          : {props['fps']:.2f}")
    print(f"Width        : {props['width']} px")
    print(f"Height       : {props['height']} px")
    print(f"Total frames : {props['total_frames']}")
    print(f"Duration     : {props['duration_s']:.2f} s")


def process_frame(frame, blur_ksize=5, low=50, high=150):
    """Grayscale -> Gaussian blur -> Canny. Returns (gray, blurred, edges)."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (blur_ksize, blur_ksize), 0)
    edges = cv2.Canny(blurred, low, high)
    return gray, blurred, edges


def label(img, text):
    out = img.copy()
    cv2.rectangle(out, (0, 0), (len(text) * 11 + 12, 28), (0, 0, 0), -1)
    cv2.putText(out, text, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (255, 255, 255), 1, cv2.LINE_AA)
    return out


def side_by_side(original, edges, max_width=1280):
    """Original | Edges in one window, scaled down if too wide."""
    edges_bgr = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    combo = np.hstack([label(original, "Original"), label(edges_bgr, "Canny Edges")])
    if combo.shape[1] > max_width:
        scale = max_width / combo.shape[1]
        combo = cv2.resize(combo, None, fx=scale, fy=scale)
    return combo


# ---------------------------------------------------------------- main loop
def process_video(src, dst, blur=5, low=50, high=150, display=True):
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise IOError(f"Could not open video: {src}")

    props = get_video_properties(cap)
    print_properties(src, props)

    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    # isColor=False -> we write single-channel edge frames directly
    writer = cv2.VideoWriter(dst, fourcc, props["fps"],
                             (props["width"], props["height"]), isColor=False)
    if not writer.isOpened():
        raise IOError(f"Could not create output video: {dst}")

    frame_ms = 1000 / props["fps"]     # time budget per frame (16.7 ms at 60 FPS)
    n, edge_density, t0, paused = 0, 0.0, time.time(), False
    live_fps, fps_t, fps_n = 0.0, time.time(), 0

    while True:
        tick = time.time()
        if not paused:
            ok, frame = cap.read()
            if not ok:                       # end of video
                break
            _, _, edges = process_frame(frame, blur, low, high)
            writer.write(edges)
            edge_density += np.count_nonzero(edges) / edges.size
            n += 1

        if display:
            fps_n += 1
            if time.time() - fps_t >= 1:
                live_fps, fps_t, fps_n = fps_n / (time.time() - fps_t), time.time(), 0
            view = side_by_side(frame, edges)
            cv2.putText(view, f"source {props['fps']:.0f} FPS | playing {live_fps:.0f} FPS",
                        (10, view.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 255, 0), 2, cv2.LINE_AA)
            cv2.imshow("Day 16 - Video Processing (q: quit, p: pause)", view)
            # wait only for what's left of the frame budget -> real-time playback
            spent = (time.time() - tick) * 1000
            key = cv2.waitKey(max(1, int(frame_ms - spent))) & 0xFF
            if key == ord("q"):
                break
            if key == ord("p"):
                paused = not paused

    cap.release()
    writer.release()
    if display:
        cv2.destroyAllWindows()

    elapsed = time.time() - t0
    stats = {
        "frames_processed": n,
        "processing_fps": n / elapsed if elapsed else 0,
        "avg_edge_density_pct": 100 * edge_density / n if n else 0,
    }
    compress(dst)
    print(f"Processed    : {n} frames  ->  {dst}")
    print(f"Avg edge px  : {stats['avg_edge_density_pct']:.2f}% of each frame")
    return {**props, **stats}


def odd(v):
    v = int(v)
    if v < 1 or v % 2 == 0:
        raise argparse.ArgumentTypeError("blur kernel must be a positive odd number")
    return v


def main():
    ap = argparse.ArgumentParser(description="Grayscale + Gaussian blur + Canny on a video")
    ap.add_argument("input", help="path to input video")
    ap.add_argument("-o", "--output", help="output path (default: videos/output/<name>_processed.mp4)")
    ap.add_argument("--blur", type=odd, default=5, help="Gaussian kernel size (odd)")
    ap.add_argument("--low", type=int, default=50, help="Canny low threshold")
    ap.add_argument("--high", type=int, default=150, help="Canny high threshold")
    ap.add_argument("--no-display", action="store_true", help="don't open a window")
    a = ap.parse_args()

    name = os.path.splitext(os.path.basename(a.input))[0]
    out = a.output or os.path.join("videos", "output", f"{name}_processed.mp4")
    process_video(a.input, out, a.blur, a.low, a.high, display=not a.no_display)


if __name__ == "__main__":
    main()
