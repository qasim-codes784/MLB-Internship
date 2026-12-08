"""
Day 16 - Real-Time Webcam Processing
Captures the webcam, runs grayscale -> Gaussian blur -> Canny on every frame,
shows original and processed live, and saves the processed stream.

Usage:
    python webcam_processing.py                 # camera 0, saves to videos/output/webcam_processed.mp4
    python webcam_processing.py --camera 1
    python webcam_processing.py --save-original # also keep the raw feed

Keys:  q = quit,  r = start/stop recording,  m = cycle view (edges / gray / blur)
Trackbars let you tune blur size and Canny thresholds live.
"""

import argparse
import os
import platform
import time

import cv2
import numpy as np

from h264 import compress

WIN = "Day 16 - Webcam (q: quit, r: record, m: mode)"
MODES = ["edges", "gray", "blur"]


def open_camera(index):
    # DirectShow opens much faster on Windows than the default MSMF backend
    backend = cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_ANY
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        raise IOError(f"Could not open camera {index}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 60)      # ask for 60; most laptop cams give 30
    return cap


def nothing(_):
    pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("-o", "--output", default=os.path.join("videos", "output", "webcam_processed.mp4"))
    ap.add_argument("--save-original", action="store_true")
    a = ap.parse_args()

    cap = open_camera(a.camera)
    ok, frame = cap.read()
    if not ok:
        raise IOError("Camera opened but returned no frame")
    h, w = frame.shape[:2]

    # Webcams often report a wrong/zero FPS, so measure it instead
    t, n = time.time(), 0
    while n < 20 and cap.read()[0]:
        n += 1
    fps = max(5.0, min(60.0, n / (time.time() - t)))
    print(f"Camera {a.camera}: {w}x{h} @ ~{fps:.1f} FPS (measured)")

    cv2.namedWindow(WIN)
    cv2.createTrackbar("Blur", WIN, 2, 10, nothing)   # kernel = 2*v+1
    cv2.createTrackbar("Low", WIN, 50, 255, nothing)
    cv2.createTrackbar("High", WIN, 150, 255, nothing)

    os.makedirs(os.path.dirname(a.output) or ".", exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = raw_writer = None
    recording, mode = True, 0          # record from the start
    frames_saved, fps_t, fps_n, live_fps = 0, time.time(), 0, 0.0

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Lost camera feed")
            break
        frame = cv2.flip(frame, 1)     # mirror view feels natural

        k = 2 * cv2.getTrackbarPos("Blur", WIN) + 1
        low, high = cv2.getTrackbarPos("Low", WIN), cv2.getTrackbarPos("High", WIN)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (k, k), 0)
        edges = cv2.Canny(blur, low, high)
        processed = {"edges": edges, "gray": gray, "blur": blur}[MODES[mode]]

        if recording:
            if writer is None:
                writer = cv2.VideoWriter(a.output, fourcc, fps, (w, h), isColor=False)
                if a.save_original:
                    raw_path = a.output.replace(".mp4", "_original.mp4")
                    raw_writer = cv2.VideoWriter(raw_path, fourcc, fps, (w, h))
            writer.write(processed)
            if raw_writer:
                raw_writer.write(frame)
            frames_saved += 1

        # live FPS counter
        fps_n += 1
        if time.time() - fps_t >= 1:
            live_fps, fps_t, fps_n = fps_n / (time.time() - fps_t), time.time(), 0

        view = np.hstack([frame, cv2.cvtColor(processed, cv2.COLOR_GRAY2BGR)])
        info = f"{MODES[mode]} | blur {k} | canny {low}-{high} | {live_fps:.0f} FPS"
        cv2.putText(view, info, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        if recording:
            cv2.circle(view, (view.shape[1] - 25, 22), 9, (0, 0, 255), -1)
        cv2.imshow(WIN, view)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("r"):
            recording = not recording
            print("Recording", "ON" if recording else "PAUSED")
        if key == ord("m"):
            mode = (mode + 1) % len(MODES)

    cap.release()
    for wr in (writer, raw_writer):
        if wr:
            wr.release()
    compress(a.output)
    if a.save_original:
        compress(a.output.replace(".mp4", "_original.mp4"))
    cv2.destroyAllWindows()
    print(f"Saved {frames_saved} frames -> {a.output}")


if __name__ == "__main__":
    main()
