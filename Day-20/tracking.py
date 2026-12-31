"""YOLO video tracking engine and batch CLI. One fresh tracker per video."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import threading
import time
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Callable

import cv2
import imageio_ffmpeg
import numpy as np
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = ROOT / "weights" / "yolo11n.pt"
TRACKERS = {
    "BoT-SORT + ReID": ROOT / "trackers" / "botsort_reid.yaml",
    "ByteTrack": ROOT / "trackers" / "bytetrack.yaml",
}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
# Ultralytics' track ID allocator is process-global. Serialize jobs so that
# separate user sessions can't reset the allocator during an active run.
INFERENCE_LOCK = threading.Lock()
Progress = Callable[[int, int, int], None]


def _color(track_id: int) -> tuple[int, int, int]:
    """Stable, distinct BGR color for an ID, independent of detection class."""
    hue = (track_id * 47) % 180
    value = np.uint8([[[hue, 205, 245]]])
    return tuple(int(v) for v in cv2.cvtColor(value, cv2.COLOR_HSV2BGR)[0, 0])


def _draw(frame, box, track_id, history, trails):
    """Draw the box and path first; labels are placed in a separate pass."""
    x1, y1, x2, y2 = box
    color = _color(track_id)
    if trails and len(history) > 1:
        points = np.asarray(history, dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(frame, [points], False, color, 2, cv2.LINE_AA)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)


def _draw_labels(frame, labels):
    """Place compact labels around boxes, avoiding other labels where possible."""
    h, w = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(.33, min(w / 1700, .65))
    thickness = 1
    occupied = [(0, 0, min(w, 390), 32)]  # reserve the counter
    for box, track_id, label, confidence in sorted(labels, key=lambda item: -item[3]):
        x1, y1, x2, y2 = box
        color = _color(track_id)
        text = f"ID {track_id} {label} {confidence:.2f}"
        (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
        lw, lh = tw + 8, th + baseline + 8
        candidates = []
        for yy in [y1-lh, y1, y2+2, y1-lh*2, y1+lh, y2+lh, y1-lh*3, y1+lh*2]:
            for xx in [x1, (x1+x2-lw)//2, x2-lw, x2+2, x1-lw-2]:
                lx = max(0, min(xx, w-lw))
                ly = max(0, min(yy, h-lh))
                r = (lx, ly, lx+lw, ly+lh)
                overlap = sum(max(0,min(r[2],q[2])-max(r[0],q[0])) *
                              max(0,min(r[3],q[3])-max(r[1],q[1])) for q in occupied)
                distance = abs(lx-x1)+abs(ly-(y1-lh))
                candidates.append((overlap, distance, r))
        _, _, r = min(candidates)
        lx, ly, rx, ry = r
        occupied.append(r)
        if abs(lx-x1)+abs(ry-y1)>lh*2:
            cv2.line(frame,(x1,y1),(lx,ry),color,1,cv2.LINE_AA)
        cv2.rectangle(frame,(lx,ly),(rx,ry),color,-1)
        cv2.putText(frame,text,(lx+4,ly+th+3),font,scale,(12,18,24),
                    thickness,cv2.LINE_AA)


def _encoder(path: Path, width: int, height: int, fps: float):
    # Bundled ffmpeg eliminates browser-incompatible OpenCV mp4v output.
    exe = imageio_ffmpeg.get_ffmpeg_exe()
    return subprocess.Popen(
        [exe, "-hide_banner", "-loglevel", "error", "-y",
         "-f", "rawvideo", "-pixel_format", "bgr24",
         "-video_size", f"{width}x{height}", "-framerate", str(fps),
         "-i", "-", "-an", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
         "-threads", "2", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)],
        stdin=subprocess.PIPE, stderr=subprocess.PIPE,
    )


def track_video(
    input_path: str | Path,
    output_path: str | Path,
    *,
    model_path: str | Path = DEFAULT_MODEL,
    tracker: str = "BoT-SORT + ReID",
    confidence: float = 0.10,
    imgsz: int = 640,
    device: str = "cpu",
    trails: bool = True,
    progress: Progress | None = None,
) -> dict:
    """Save annotated H.264 video, per-frame CSV and JSON summary.

    Confidence is the detector's minimum threshold; 0.10 preserves ByteTrack's
    low-confidence associations. Only assigned tracker IDs count.
    """
    source, destination = Path(input_path), Path(output_path)
    if not source.is_file():
        raise FileNotFoundError(f"Video not found: {source}")
    if source.resolve() == destination.resolve():
        raise ValueError("Input and output must be different files.")
    if destination.suffix.lower() != ".mp4":
        raise ValueError("Output must use the .mp4 extension.")
    if tracker not in TRACKERS:
        raise ValueError(f"Choose a tracker from {list(TRACKERS)}")
    if not 0.01 <= confidence <= 0.95:
        raise ValueError("Confidence must be between 0.01 and 0.95.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with INFERENCE_LOCK:
        return _process(source, destination, model_path, tracker, confidence,
                        imgsz, device, trails, progress)


def _process(source, destination, model_path, tracker, confidence, imgsz,
             device, trails, progress):
    start = time.perf_counter()
    cap = cv2.VideoCapture(str(source))
    writer = None
    frames = 0
    counts = defaultdict(Counter)
    first_seen, last_seen = {}, {}
    histories = defaultdict(lambda: deque(maxlen=30))
    max_active = 0
    tmp = destination.with_name(destination.stem + ".part.mp4")
    csv_path = destination.with_suffix(".csv")
    csv_tmp = csv_path.with_suffix(".csv.part")
    report_path = destination.with_suffix(".json")
    report_tmp = report_path.with_suffix(".json.part")
    try:
        if not cap.isOpened():
            raise ValueError("Unable to open this video. Try an MP4 (H.264) file.")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            fps = 25.0
        total_frames = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        ok, frame = cap.read()
        if not ok or frame is None:
            raise ValueError("This video has no readable frames.")
        height, width = frame.shape[:2]
        if device == "cpu":
            torch.set_num_threads(min(4, os.cpu_count() or 1))
        # Fresh YOLO instance avoids carrying tracks from earlier uploads.
        model = YOLO(str(model_path), task="detect")
        writer = _encoder(tmp, width, height, fps)
        with csv_tmp.open("w", newline="", encoding="utf-8") as file:
            log = csv.writer(file)
            log.writerow(["frame", "time_seconds", "track_id", "class", "confidence",
                          "x1", "y1", "x2", "y2"])
            while ok and frame is not None:
                frames += 1
                result = model.track(
                    frame, persist=True, tracker=str(TRACKERS[tracker]),
                    conf=confidence, imgsz=imgsz, device=device, verbose=False,
                )[0]
                boxes = result.boxes
                active = set()
                labels = []
                if boxes is not None and boxes.id is not None:
                    for xyxy, raw_id, cls, conf in zip(
                        boxes.xyxy.cpu().numpy(), boxes.id.int().cpu().tolist(),
                        boxes.cls.int().cpu().tolist(), boxes.conf.cpu().tolist()
                    ):
                        track_id = int(raw_id)
                        label = str(result.names[int(cls)])
                        x1, y1, x2, y2 = np.rint(xyxy).astype(int)
                        coords = (int(np.clip(x1, 0, width-1)), int(np.clip(y1, 0, height-1)),
                                  int(np.clip(x2, 0, width-1)), int(np.clip(y2, 0, height-1)))
                        if track_id in last_seen and frames - last_seen[track_id] > 1:
                            histories[track_id].clear()  # no misleading line across a gap
                        histories[track_id].append(((coords[0]+coords[2])//2,
                                                     (coords[1]+coords[3])//2))
                        counts[track_id][label] += 1
                        first_seen.setdefault(track_id, frames)
                        last_seen[track_id] = frames
                        active.add(track_id)
                        log.writerow([frames, f"{(frames-1)/fps:.3f}", track_id, label,
                                      f"{conf:.4f}", *coords])
                        _draw(frame, coords, track_id, histories[track_id], trails)
                        labels.append((coords, track_id, label, conf))
                _draw_labels(frame, labels)
                max_active = max(max_active, len(active))
                hud = f"Unique IDs: {len(counts)}   |   Active: {len(active)}"
                (tw, th), base = cv2.getTextSize(hud, cv2.FONT_HERSHEY_SIMPLEX, .55, 1)
                cv2.rectangle(frame, (5, 5), (min(width-1, tw+17), th+base+15),
                              (22, 35, 40), -1)
                cv2.putText(frame, hud, (10, th+9), cv2.FONT_HERSHEY_SIMPLEX,
                            .55, (255, 255, 255), 1, cv2.LINE_AA)
                if frame.shape[:2] != (height, width):
                    raise ValueError("Frame size changed unexpectedly during processing.")
                writer.stdin.write(frame.tobytes())
                if progress and (frames == 1 or frames % 5 == 0):
                    progress(frames, total_frames, len(counts))
                ok, frame = cap.read()
        writer.stdin.close()
        err = writer.stderr.read()
        if writer.wait() != 0:
            raise RuntimeError(f"Video encoding failed: {err.decode(errors='replace')}")
        if frames == 0 or not tmp.is_file() or tmp.stat().st_size == 0:
            raise RuntimeError("No video output was produced.")
        # Count every ID once; use its most frequent class, even if class flickers.
        per_class = Counter(v.most_common(1)[0][0] for v in counts.values())
        summary = {
            "input": source.name, "output": destination.name,
            "model": Path(model_path).name, "tracker": tracker,
            "min_detection_confidence": confidence, "inference_size": imgsz,
            "frames": frames, "fps": round(fps, 4), "duration_seconds": round(frames/fps, 3),
            "unique_ids": len(counts), "peak_active_ids": max_active,
            "unique_by_class": dict(sorted(per_class.items())),
            "processing_seconds": round(time.perf_counter()-start, 2),
            "tracks": [
                {"id": i, "class": counts[i].most_common(1)[0][0],
                 "first_frame": first_seen[i], "last_frame": last_seen[i],
                 "detections": sum(counts[i].values())}
                for i in sorted(counts)
            ],
        }
        report_tmp.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        tmp.replace(destination)
        csv_tmp.replace(csv_path)
        report_tmp.replace(report_path)
        if progress:
            progress(frames, total_frames or frames, len(counts))
        return summary
    finally:
        cap.release()
        if writer is not None:
            if writer.stdin and not writer.stdin.closed:
                writer.stdin.close()
            if writer.poll() is None:
                writer.kill()
                writer.wait()
            if writer.stderr:
                writer.stderr.close()
        for partial in (tmp, csv_tmp, report_tmp):
            partial.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description="Run YOLO object tracking on one or more videos.")
    parser.add_argument("inputs", nargs="+", help="Video file(s) or a folder of videos")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--model", default=str(DEFAULT_MODEL), help="Trusted local YOLO detection weights")
    parser.add_argument("--tracker", choices=["botsort", "bytetrack"], default="botsort")
    parser.add_argument("--confidence", type=float, default=.10)
    parser.add_argument("--imgsz", type=int, choices=[320, 416, 512, 640, 960], default=640)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--no-trails", action="store_true")
    args = parser.parse_args()
    sources = []
    for item in args.inputs:
        p = Path(item)
        sources.extend(sorted(f for f in p.iterdir() if f.suffix.lower() in VIDEO_EXTS) if p.is_dir() else [p])
    if not sources:
        parser.error("No input videos found.")
    if len({s.stem for s in sources}) != len(sources):
        parser.error("Input filenames must have distinct stems.")
    reports = []
    for source in sources:
        print(f"Tracking {source.name}...", flush=True)
        result = track_video(
            source, args.output_dir / f"{source.stem}_tracked.mp4",
            model_path=args.model, tracker="BoT-SORT + ReID" if args.tracker == "botsort" else "ByteTrack",
            confidence=args.confidence, imgsz=args.imgsz, device=args.device,
            trails=not args.no_trails,
        )
        reports.append({k: v for k, v in result.items() if k != "tracks"})
        print(f"  {result['frames']} frames | {result['unique_ids']} unique IDs | "
              f"{result['processing_seconds']}s", flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "batch_summary.json").write_text(json.dumps(reports, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
