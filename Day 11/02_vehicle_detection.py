import csv
from pathlib import Path
from collections import Counter

import numpy as np
import yaml
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw
from ultralytics import YOLO

BASE = Path(__file__).resolve().parent
DATASET_DIR = BASE / "dataset"
SPLIT = "test"
OUT_DIR = BASE / "outputs" / "detections"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CONF = 0.25
IOU_MATCH = 0.5
COCO_TO_DATASET = {"bus": "Bus", "car": "Car", "motorcycle": "Motorcycle", "truck": "Truck"}
COLORS = {"Bus": "#E45756", "Car": "#4C78A8", "Motorcycle": "#F58518", "Pickup": "#54A24B", "Truck": "#B279A2"}

print("=" * 60)
print("VEHICLE DETECTION WITH A PRE-TRAINED YOLO11 MODEL")
print("=" * 60)

with open(DATASET_DIR / "data.yaml") as f:
    data_cfg = yaml.safe_load(f)
class_names = data_cfg["names"]
print("\nDataset         :", data_cfg.get("roboflow", {}).get("project", "Vehicles Detection"))
print("Classes         :", class_names)

print("\nDATASET SPLITS FOUND")
for split in ("train", "valid", "test"):
    images = list((DATASET_DIR / split / "images").glob("*.jpg"))
    if images:
        counts = Counter()
        for label_file in (DATASET_DIR / split / "labels").glob("*.txt"):
            for line in label_file.read_text().splitlines():
                if line.strip():
                    counts[class_names[int(line.split()[0])]] += 1
        print(f"{split:<6}{len(images):>4} images  {sum(counts.values()):>4} boxes  {dict(counts)}")

images = sorted((DATASET_DIR / SPLIT / "images").glob("*.jpg"))
print(f"\nRunning inference on the '{SPLIT}' split: {len(images)} images")


def read_ground_truth(image_path):
    label_path = DATASET_DIR / SPLIT / "labels" / (image_path.stem + ".txt")
    width, height = Image.open(image_path).size
    boxes = []
    for line in label_path.read_text().splitlines():
        if not line.strip():
            continue
        cls, xc, yc, w, h = line.split()
        xc, yc, w, h = float(xc) * width, float(yc) * height, float(w) * width, float(h) * height
        boxes.append((class_names[int(cls)], np.array([xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2])))
    return boxes


def iou_matrix(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


model = YOLO("yolo11n.pt")
raw = model.predict(source=[str(p) for p in images], conf=0.10, verbose=False)

predictions = []
for res in raw:
    items = []
    for box, cls, conf in zip(res.boxes.xyxy.numpy(), res.boxes.cls.numpy(), res.boxes.conf.numpy()):
        name = model.names[int(cls)]
        if name in COCO_TO_DATASET:
            items.append((name, float(conf), box))
    predictions.append(items)

ground_truth = [read_ground_truth(p) for p in images]


def evaluate(threshold):
    matched_gt = 0
    total_gt = 0
    total_pred = 0
    matched_pred = 0
    class_match = Counter()
    class_total = Counter()
    pairs = Counter()
    for gt, preds in zip(ground_truth, predictions):
        preds = [p for p in preds if p[1] >= threshold]
        total_gt += len(gt)
        total_pred += len(preds)
        for g in gt:
            class_total[g[0]] += 1
        if not gt or not preds:
            continue
        ious = iou_matrix(np.array([g[1] for g in gt]), np.array([p[2] for p in preds]))
        used_g, used_p = set(), set()
        for flat in np.argsort(-ious, axis=None):
            gi, pi = divmod(int(flat), len(preds))
            if ious[gi, pi] < IOU_MATCH:
                break
            if gi in used_g or pi in used_p:
                continue
            used_g.add(gi)
            used_p.add(pi)
            class_match[gt[gi][0]] += 1
            pairs[(gt[gi][0], COCO_TO_DATASET[preds[pi][0]])] += 1
        matched_gt += len(used_g)
        matched_pred += len(used_p)
    return {
        "recall": matched_gt / max(total_gt, 1),
        "precision": matched_pred / max(total_pred, 1),
        "total_gt": total_gt,
        "total_pred": total_pred,
        "matched": matched_gt,
        "class_match": class_match,
        "class_total": class_total,
        "pairs": pairs,
    }


print("\n" + "=" * 60)
print("SAVING OUTPUT IMAGES WITH BOUNDING BOXES")
print("=" * 60)

annotated = YOLO("yolo11n.pt").predict(source=[str(p) for p in images], conf=CONF, verbose=False)
rows = []
for path, res in zip(images, annotated):
    Image.fromarray(res.plot()[..., ::-1]).save(OUT_DIR / f"{path.stem[:10]}_detected.jpg")
    for box in res.boxes:
        x1, y1, x2, y2 = [round(float(v), 1) for v in box.xyxy[0]]
        rows.append([path.name, model.names[int(box.cls)], round(float(box.conf), 3), x1, y1, x2, y2])
print("Annotated images saved:", len(annotated), "in", OUT_DIR)

with open(OUT_DIR / "detections.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["image", "class", "confidence", "x1", "y1", "x2", "y2"])
    writer.writerows(rows)

print("\n" + "=" * 60)
print("ANALYSIS OF THE PREDICTIONS")
print("=" * 60)
print(f"Images processed         : {len(images)}")
print(f"Total detections (>={CONF}) : {len(rows)}")
print("Detections per COCO class:", dict(Counter(r[1] for r in rows).most_common()))
vehicle_conf = [r[2] for r in rows if r[1] in COCO_TO_DATASET]
print(f"Mean confidence (vehicles): {np.mean(vehicle_conf):.2f}")

gt_counts = Counter(g[0] for gt in ground_truth for g in gt)
print("Ground truth boxes       :", dict(gt_counts))

print("\nVEHICLE DETECTION QUALITY BY CONFIDENCE THRESHOLD (IoU >= 0.5, class ignored)")
print(f"{'Threshold':<12}{'Predicted':<11}{'Matched':<9}{'Precision':<11}{'Recall'}")
curve = []
for threshold in (0.10, 0.25, 0.40, 0.50, 0.70):
    r = evaluate(threshold)
    curve.append((threshold, r["precision"], r["recall"]))
    print(f"{threshold:<12}{r['total_pred']:<11}{r['matched']:<9}{r['precision']:<11.2f}{r['recall']:.2f}")

main = evaluate(CONF)
print(f"\nRECALL PER GROUND TRUTH CLASS AT CONFIDENCE {CONF}")
print(f"{'Class':<14}{'Boxes':<8}{'Found':<8}{'Recall'}")
for name in class_names:
    total = main["class_total"][name]
    found = main["class_match"][name]
    print(f"{name:<14}{total:<8}{found:<8}{found / max(total, 1):.2f}")

print("\nHOW FOUND OBJECTS WERE LABELLED BY THE MODEL (ground truth -> COCO class)")
for gt_name in class_names:
    labelled = {pred: n for (g, pred), n in main["pairs"].items() if g == gt_name}
    if labelled:
        print(f"{gt_name:<14}-> {labelled}")

fig, ax = plt.subplots(figsize=(8, 5))
labels = list(class_names)
x = np.arange(len(labels))
detected = Counter(COCO_TO_DATASET[r[1]] for r in rows if r[1] in COCO_TO_DATASET)
ax.bar(x - 0.2, [gt_counts[n] for n in labels], 0.4, label="Ground truth boxes", color="#4C78A8")
ax.bar(x + 0.2, [detected[n] for n in labels], 0.4, label=f"YOLO11n detections (conf >= {CONF})", color="#F58518")
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylabel("Number of objects")
ax.set_title("Ground Truth vs Detections on the Test Images")
ax.legend()
plt.tight_layout()
plt.savefig(OUT_DIR / "class_counts.png", dpi=150)

fig, ax = plt.subplots(figsize=(7, 5))
ax.plot([c[0] for c in curve], [c[1] for c in curve], marker="o", label="Precision", color="#4C78A8")
ax.plot([c[0] for c in curve], [c[2] for c in curve], marker="o", label="Recall", color="#E45756")
ax.set_xlabel("Confidence threshold")
ax.set_ylabel("Score")
ax.set_ylim(0, 1.05)
ax.set_title("Precision and Recall vs Confidence Threshold")
ax.grid(alpha=0.3)
ax.legend()
plt.tight_layout()
plt.savefig(OUT_DIR / "precision_recall_vs_confidence.png", dpi=150)


def draw_ground_truth(image_path):
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    for name, (x1, y1, x2, y2) in read_ground_truth(image_path):
        draw.rectangle([x1, y1, x2, y2], outline=COLORS[name], width=2)
        draw.text((x1 + 2, max(y1 - 11, 0)), name, fill=COLORS[name])
    return image


show = images[:6]
fig, axes = plt.subplots(len(show), 2, figsize=(10, 4.6 * len(show)))
for i, (path, res) in enumerate(zip(show, annotated[:6])):
    axes[i, 0].imshow(draw_ground_truth(path))
    axes[i, 0].set_title(f"Ground truth ({len(read_ground_truth(path))} boxes)")
    axes[i, 1].imshow(res.plot()[..., ::-1])
    axes[i, 1].set_title(f"YOLO11n prediction ({len(res.boxes)} boxes)")
    axes[i, 0].axis("off")
    axes[i, 1].axis("off")
plt.tight_layout()
plt.savefig(OUT_DIR / "comparison_grid.png", dpi=110)

print("\nSaved in:", OUT_DIR)
print("  annotated images, detections.csv, class_counts.png,")
print("  precision_recall_vs_confidence.png, comparison_grid.png")
