"""Train YOLO11n on the Vehicles dataset, then play real-time detection on a video.

Put this file in the extracted cars_dectede folder (next to SampleVideo_LowQuality.mp4)
and run:  python train_and_run.py
Second run skips training and goes straight to the video.
"""
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "No_Apply_Grayscale" / "No_Apply_Grayscale" / "Vehicles_Detection.v8i.yolov8"
VIDEO = ROOT / "SampleVideo_LowQuality.mp4"   # swap to Sample_Video_HighQuality.mp4 if you want
WEIGHTS = ROOT / "runs" / "vehicles" / "weights" / "best.pt"
EPOCHS = 50


def fixed_yaml() -> Path:
    """Roboflow's data.yaml uses ../ paths that break on Windows, so write absolute ones."""
    yaml_path = ROOT / "vehicles_data.yaml"
    yaml_path.write_text(
        f"train: {(DATA / 'train' / 'images').as_posix()}\n"
        f"val: {(DATA / 'valid' / 'images').as_posix()}\n"
        f"test: {(DATA / 'test' / 'images').as_posix()}\n"
        "nc: 5\n"
        "names: ['Bus', 'Car', 'Motorcycle', 'Pickup', 'Truck']\n"
    )
    return yaml_path


def train() -> Path:
    model = YOLO("yolo11n.pt")
    model.train(
        data=str(fixed_yaml()),
        epochs=EPOCHS,
        imgsz=640,
        batch=16,
        device=0,          # your RTX 4050
        workers=0,         # avoids Windows multiprocessing errors
        project=str(ROOT / "runs"),
        name="vehicles",
        exist_ok=True,
    )
    return WEIGHTS


def play(weights: Path) -> None:
    model = YOLO(str(weights))
    cap = cv2.VideoCapture(str(VIDEO))
    if not cap.isOpened():
        raise SystemExit(f"Can't open video: {VIDEO}")

    prev = time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        result = model.predict(frame, conf=0.25, device=0, verbose=False)[0]
        annotated = result.plot()

        now = time.time()
        fps = 1 / max(now - prev, 1e-6)
        prev = now
        cv2.putText(annotated, f"FPS {fps:.0f} | vehicles {len(result.boxes)}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        cv2.imshow("Vehicle detection (q to quit)", annotated)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    weights = WEIGHTS if WEIGHTS.exists() else train()
    print(f"Using model: {weights}")
    play(weights)
