import csv
from pathlib import Path
from collections import Counter
from ultralytics import YOLO

BASE = Path(__file__).resolve().parent
SAMPLES = BASE / "sample_inputs"
MY_IMAGES = BASE / "my_images"
OUT_DIR = BASE / "outputs" / "practice"
OUT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def list_images(folder):
    return sorted(p for p in folder.glob("*") if p.suffix.lower() in IMAGE_TYPES)


print("=" * 60)
print("PRACTICE 1: PRE-TRAINED YOLO11")
print("=" * 60)

model = YOLO("yolo11n.pt")

print("\nMODEL INFORMATION")
print("Task            :", model.task)
print("Number of classes:", len(model.names))
print("First 10 classes :", list(model.names.values())[:10])
model.info()

samples = list_images(SAMPLES)
print("\nSample images found:", len(samples))

print("\nDETECTION ON ONE IMAGE")
single = model.predict(source=str(samples[0]), conf=0.25, save=True, project=str(OUT_DIR), name="single", exist_ok=True, verbose=False)
result = single[0]
print("Image            :", samples[0].name)
print("Image size       :", result.orig_shape[1], "x", result.orig_shape[0])
print("Objects detected :", len(result.boxes))
print(f"{'Class':<14}{'Confidence':<12}{'Box (x1, y1, x2, y2) in pixels':<34}{'YOLO format (x_center, y_center, w, h)'}")
for box in result.boxes[:10]:
    x1, y1, x2, y2 = [round(float(v)) for v in box.xyxy[0]]
    xc, yc, w, h = [round(float(v), 4) for v in box.xywhn[0]]
    print(f"{model.names[int(box.cls)]:<14}{float(box.conf):<12.2f}{str((x1, y1, x2, y2)):<34}{(xc, yc, w, h)}")
print("Saved to         :", result.save_dir)

print("\nDETECTION ON MULTIPLE IMAGES")
multiple = model.predict(source=[str(p) for p in samples], conf=0.25, save=True, project=str(OUT_DIR), name="multiple", exist_ok=True, verbose=False)
for path, res in zip(samples, multiple):
    classes = Counter(model.names[int(c)] for c in res.boxes.cls)
    print(f"{path.name:<26}{len(res.boxes):>3} objects  {dict(classes)}")
print("Saved to         :", multiple[0].save_dir)

print("\n" + "=" * 60)
print("PRACTICE 2: TEST ON YOUR OWN IMAGES")
print("=" * 60)

MY_IMAGES.mkdir(exist_ok=True)
my_files = list_images(MY_IMAGES)
if my_files:
    print("Using images from my_images/:", len(my_files))
else:
    my_files = samples
    print("my_images/ is empty, so the sample images are used instead.")
    print("Put your own photos in the my_images folder and run this script again.")

own = model.predict(source=[str(p) for p in my_files], conf=0.25, save=True, project=str(OUT_DIR), name="my_images_results", exist_ok=True, verbose=False)

rows = []
for path, res in zip(my_files, own):
    for box in res.boxes:
        x1, y1, x2, y2 = [round(float(v), 1) for v in box.xyxy[0]]
        rows.append([path.name, model.names[int(box.cls)], round(float(box.conf), 3), x1, y1, x2, y2])

csv_path = OUT_DIR / "detections_table.csv"
with open(csv_path, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["image", "class", "confidence", "x1", "y1", "x2", "y2"])
    writer.writerows(rows)

print("\nOBSERVATIONS")
print(f"{'Image':<26}{'Objects':<9}{'Mean conf':<11}{'Max conf':<10}{'Min conf'}")
for path, res in zip(my_files, own):
    conf = [float(c) for c in res.boxes.conf]
    if conf:
        print(f"{path.name:<26}{len(conf):<9}{sum(conf) / len(conf):<11.2f}{max(conf):<10.2f}{min(conf):.2f}")
    else:
        print(f"{path.name:<26}0")

all_classes = Counter(r[1] for r in rows)
print("\nObjects per class:", dict(all_classes.most_common()))

print("\nEFFECT OF THE CONFIDENCE THRESHOLD")
print(f"{'Threshold':<12}{'Objects kept'}")
for threshold in (0.25, 0.5, 0.7):
    kept = sum(1 for r in rows if r[2] >= threshold)
    print(f"{threshold:<12}{kept}")

print("\nResult images saved in:", OUT_DIR)
print("Detections table saved to:", csv_path)
