"""Smart Parking Lot Occupancy Analyzer - command line entry point.

  python main.py calibrate --image IMG --out SLOTS.json  (--rows ROWS.json | --gt PKLOT.xml | --auto)
  python main.py analyze   --input IMG_OR_DIR --slots SLOTS.json [--reference EMPTY.jpg]
  python main.py video     --input VIDEO.mp4 --slots SLOTS.json [--show]   (fixed camera)
  python main.py video     --input VIDEO.mp4 --count-only [--show]         (moving camera)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from parking import slots as S
from parking.detector import try_detector
from parking.pipeline import analyze_image, list_images
from parking import video as V


def imread(path) -> np.ndarray:
    img = cv2.imread(str(path))
    if img is None:
        sys.exit(f"[error] cannot read image: {path}")
    return img


def cmd_calibrate(a):
    if V.is_video(a.image):                       # calibrate on one video frame
        img = V.read_frame(a.image, a.time)
        if img is None:
            sys.exit(f"[error] cannot read a frame at {a.time}s from {a.image}")
        frame_png = Path(a.out).with_name(Path(a.out).stem + "_frame.png")
        frame_png.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(frame_png), img)
    else:
        img = imread(a.image)
    h, w = img.shape[:2]
    if a.lines:
        spec = json.loads(Path(a.lines).read_text())
        if tuple(spec.get("image_size", (w, h))) != (w, h):
            sys.exit(f"[error] {a.lines} was drawn for {spec['image_size']}, frame is {[w, h]}")
        slots, src = S.from_line_markings(img, spec), f"lines:{Path(a.lines).name}"
    elif a.gt:
        slots, src = S.from_pklot_xml(a.gt), f"pklot-xml:{Path(a.gt).name}"
    elif a.rows:
        slots, src = S.from_rows(json.loads(Path(a.rows).read_text())), f"rows:{Path(a.rows).name}"
    else:  # --auto
        det = try_detector(weights=a.weights, conf=a.conf, imgsz=a.imgsz, tiles=a.tiles)
        if det is None:
            sys.exit("[error] --auto needs YOLO. Use --rows or --gt instead.")
        boxes, _, _ = det.detect(img)
        slots, src = S.from_vehicles(boxes, img.shape), "auto:yolo-rows"
    S.save_slots(slots, a.out, (w, h), source=src)

    prev = img.copy()
    for s in slots:
        cv2.polylines(prev, [np.int32(s.poly)], True, (255, 255, 0), 1, cv2.LINE_AA)
        if s.area > 900:
            cv2.putText(prev, str(s.id), tuple(np.int32(s.center)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.35, (255, 255, 255), 1, cv2.LINE_AA)
    pv = Path(a.out).with_name(Path(a.out).stem + "_preview.png")
    cv2.imwrite(str(pv), prev)
    print(f"[ok] {len(slots)} slots ({src}) -> {a.out}\n     preview -> {pv}")


def cmd_analyze(a):
    images = list_images(a.input)
    if not images:
        sys.exit(f"[error] no images in {a.input}")
    out = Path(a.out)
    (out / "annotated").mkdir(parents=True, exist_ok=True)
    (out / "debug").mkdir(parents=True, exist_ok=True)
    (out / "reports").mkdir(parents=True, exist_ok=True)

    ref = imread(a.reference) if a.reference else None
    det = None if a.mode == "classical" else try_detector(
        weights=a.weights, conf=a.conf, imgsz=a.imgsz, tiles=a.tiles)

    summary = []
    print(f"{'image':<34}{'mode':<11}{'slots':>6}{'occ':>6}{'free':>6}{'rate':>8}{'ms':>7}")
    for p in images:
        img = imread(p)
        slots = S.load_slots(a.slots, target_size=(img.shape[1], img.shape[0]))
        t = time.perf_counter()
        vis, dbg, rep = analyze_image(img, slots, det, ref, a.mode, a.thr, title=p.stem)
        ms = (time.perf_counter() - t) * 1000
        cv2.imwrite(str(out / "annotated" / f"{p.stem}_annotated.png"), vis)
        cv2.imwrite(str(out / "debug" / f"{p.stem}_pipeline.png"), dbg)
        rep.update(image=p.name, ms=round(ms, 1))
        (out / "reports" / f"{p.stem}.json").write_text(json.dumps(rep, indent=1))
        st = rep["stats"]
        print(f"{p.name[:33]:<34}{rep['mode']:<11}{st['total']:>6}{st['occupied']:>6}"
              f"{st['vacant']:>6}{st['occupancy_rate'] * 100:>7.1f}%{ms:>7.0f}")
        if "ground_truth_eval" in rep:
            print(f"   vs ground truth: acc {rep['ground_truth_eval']['accuracy']:.3f}")
        summary.append({"image": p.name, **st, "mode": rep["mode"]})
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"[ok] results in {out}/ (annotated/, debug/, reports/, summary.json)")


def cmd_video(a):
    if a.count_only:
        det = try_detector(weights=a.weights, conf=a.conf, imgsz=a.imgsz, tiles=a.tiles)
        if det is None:
            sys.exit("[error] --count-only needs YOLO: pip install ultralytics")
        V.count_vehicles(a.input, det, stride=a.stride, out_dir=a.out, show=a.show,
                         max_seconds=a.seconds)
        return
    if not a.slots:
        sys.exit("[error] give --slots SLOTS.json (or use --count-only for a moving camera)")
    data = json.loads(Path(a.slots).read_text())
    slots = S.load_slots(a.slots)
    det = None if a.mode == "classical" else try_detector(
        weights=a.weights, conf=a.conf, imgsz=a.imgsz, tiles=a.tiles)
    print(f"[video] {a.input}: {len(slots)} slots, mode={a.mode if det else 'classical'}, "
          f"every {a.stride} frame(s), stabilize={not a.no_stabilize}")
    V.analyze_video(a.input, slots, data["image_size"], det, a.mode, a.thr, a.stride,
                    stabilize=not a.no_stabilize, out_dir=a.out, show=a.show,
                    max_seconds=a.seconds, tex_split=a.tex_split)


def build_parser():
    ap = argparse.ArgumentParser(description="Smart Parking Lot Occupancy Analyzer")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def yolo_args(p):
        p.add_argument("--weights", default="yolov8n.pt", help="Ultralytics weights")
        p.add_argument("--conf", type=float, default=0.2)
        p.add_argument("--imgsz", type=int, default=960)
        p.add_argument("--tiles", type=int, default=1, help="2 = 2x2 tiling for aerial views")

    c = sub.add_parser("calibrate", help="build the slot map for one camera")
    c.add_argument("--image", required=True, help="image, or a video (uses the frame at --time)")
    c.add_argument("--time", type=float, default=0.0, help="seconds into the video")
    c.add_argument("--out", required=True)
    g = c.add_mutually_exclusive_group(required=True)
    g.add_argument("--rows", help="row template JSON (see data/slots/*_rows.json)")
    g.add_argument("--gt", help="PKLot/CNRPark XML annotation")
    g.add_argument("--auto", action="store_true", help="infer slots from YOLO on a busy frame")
    g.add_argument("--lines", help="block outlines JSON; bays found from painted lines (top-down)")
    yolo_args(c)
    c.set_defaults(fn=cmd_calibrate)

    z = sub.add_parser("analyze", help="classify every slot in image(s)")
    z.add_argument("--input", required=True, help="image file or folder")
    z.add_argument("--slots", required=True, help="slot JSON from calibrate")
    z.add_argument("--reference", help="optional empty-lot frame from the same camera")
    z.add_argument("--mode", choices=["hybrid", "yolo", "classical"], default="hybrid")
    z.add_argument("--thr", type=float, default=0.5, help="occupied if score >= thr")
    z.add_argument("--out", default="outputs")
    yolo_args(z)
    z.set_defaults(fn=cmd_analyze)

    v = sub.add_parser("video", help="annotate a parking video and log occupancy over time")
    v.add_argument("--input", required=True, help="video file (.mp4, .avi, .mov, ...)")
    v.add_argument("--slots", help="slot JSON from calibrate (fixed camera)")
    v.add_argument("--count-only", action="store_true",
                   help="moving camera: just detect and count vehicles (needs YOLO)")
    v.add_argument("--mode", choices=["hybrid", "yolo", "classical"], default="hybrid")
    v.add_argument("--thr", type=float, default=0.5)
    v.add_argument("--stride", type=int, default=5, help="analyse every Nth frame")
    v.add_argument("--seconds", type=float, help="only process the first N seconds")
    v.add_argument("--tex-split", type=float,
                   help="texture level between empty bay and car (default: learned)")
    v.add_argument("--no-stabilize", action="store_true", help="camera is bolted down")
    v.add_argument("--show", action="store_true", help="live preview window (q to quit)")
    v.add_argument("--out", default="outputs")
    yolo_args(v)
    v.set_defaults(fn=cmd_video)
    return ap


if __name__ == "__main__":
    args = build_parser().parse_args()
    args.fn(args)
