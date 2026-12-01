# Day 11 – Object Detection with YOLO11

Pre-trained YOLO11 inference on the Vehicles Detection dataset (Roboflow, YOLOv8 format), plus a Gradio app. No training is done today.

## Files

| File | Purpose |
|---|---|
| `01_yolo_practice.py` | Practice 1 and 2: load YOLO11, detect on one image and on many images, save results, test on your own images, observe objects, confidence scores and boxes |
| `02_vehicle_detection.py` | Mini project: run YOLO11 on the dataset, save annotated images, compare with the ground truth, analyse the predictions |
| `app.py` | Gradio app: upload an image and see the detected objects with bounding boxes |
| `dataset/` | Test split of the dataset (13 images and YOLO labels) and `data.yaml` |
| `sample_inputs/` | 5 input images used for the practice script and the app examples |
| `my_images/` | Put your own photos here for Practice 2 |
| `outputs/practice/` | Annotated images and `detections_table.csv` from the practice script |
| `outputs/detections/` | Annotated test images, `detections.csv`, `comparison_grid.png`, `class_counts.png`, `precision_recall_vs_confidence.png` |

## How to Run

```
pip install -r requirements.txt
python 01_yolo_practice.py
python 02_vehicle_detection.py
python app.py
```

The first run downloads `yolo11n.pt` (about 5.6 MB) automatically. `app.py` prints a local address (http://127.0.0.1:7860). Open it in your browser.

## What is Object Detection?

Object detection finds **what** objects are in an image and **where** they are. For every object the model returns:

- a **bounding box** (the rectangle around the object),
- a **class label** (for example car or bus),
- a **confidence score** (0 to 1, how sure the model is).

An image can contain many objects of different classes, and each one gets its own box.

## Image Classification vs Object Detection

| | Image classification | Object detection |
|---|---|---|
| Question | What is in this image? | What objects are here, and where? |
| Output | One label for the whole image | A box, a label and a confidence score for each object |
| Objects per image | Assumes one main object | Any number of objects |
| Example | "This is a street" | "12 cars, 1 bus and 1 truck at these positions" |

Real-world uses: self-driving cars, traffic monitoring, helmet and safety checks, face mask detection, retail shelf checks, medical imaging and security cameras.

## What is YOLO?

YOLO (You Only Look Once) is a family of object detection models that look at the whole image once and predict all boxes, classes and confidence scores in a single forward pass. This makes it very fast, so it is popular for real-time use such as video and edge devices. This project uses **YOLO11n**, the smallest YOLO11 model (2.6 million parameters, 6.7 GFLOPs), pre-trained on the COCO dataset (80 classes).

**Workflow:** collect and label images, train the model, evaluate it (mAP, precision, recall), then run inference on new images. **Training** updates the model's weights from labelled data. **Inference** uses the trained model to make predictions and changes nothing, and today is inference only.

**YOLO annotation format:** one `.txt` file per image, one line per object:

```
class_id x_center y_center width height
```

All four numbers are normalised between 0 and 1 (divided by the image width or height). Example from this dataset: `1 0.4414 0.4625 0.0258 0.05` is class 1 (Car) near the middle of the image, very small.

**Evaluation metrics:** a prediction counts as correct if its class is right and its box overlaps the real box enough (IoU, intersection over union, usually 0.5). **Precision** is the share of predicted boxes that are correct. **Recall** is the share of real objects that were found. **mAP** (mean average precision) averages the precision over all recall levels and all classes, and mAP50 uses IoU 0.5.

## Dataset

**Vehicles Detection** from Roboflow Universe (workspace `hana-v8gbl`, project `vehicles_detection-gvrhr`, version 8, YOLOv8 format). The images are 640 x 640 frames from traffic cameras.

| Split | Images | Boxes | Boxes per class |
|---|---|---|---|
| Train | 102 | 2,069 | Car 1,527, Motorcycle 281, Pickup 190, Truck 47, Bus 24 |
| Valid | 28 | 563 | Car 398, Motorcycle 92, Pickup 59, Truck 8, Bus 6 |
| Test | 13 | 254 | Car 179, Motorcycle 38, Pickup 29, Bus 5, Truck 3 |

Classes: Bus, Car, Motorcycle, Pickup, Truck. Only the test split is kept in this folder, and the detection runs use those 13 images.

## What Objects Were Detected?

The pre-trained model knows the 80 COCO classes. On the 13 test images at confidence 0.25 it made 160 detections: **car 139, truck 12, bus 5, person 3, traffic light 1**. The mean confidence of the vehicle detections was 0.53. The model detected no motorcycles.

On the 5 practice images it found 55 objects (car 51, bus 2, truck 1, traffic light 1).

## Observations

Quality of vehicle detection on the test images (a detection is correct when it overlaps a real vehicle box with IoU of at least 0.5, class ignored):

| Confidence threshold | Predicted | Matched | Precision | Recall |
|---|---|---|---|---|
| 0.10 | 234 | 141 | 0.60 | 0.56 |
| 0.25 | 156 | 120 | 0.77 | 0.47 |
| 0.40 | 113 | 96 | 0.85 | 0.38 |
| 0.50 | 86 | 76 | 0.88 | 0.30 |
| 0.70 | 23 | 20 | 0.87 | 0.08 |

Recall per real class at confidence 0.25:

| Class | Real boxes | Found | Recall |
|---|---|---|---|
| Car | 179 | 102 | 0.57 |
| Pickup | 29 | 16 | 0.55 |
| Truck | 3 | 2 | 0.67 |
| Bus | 5 | 0 | 0.00 |
| Motorcycle | 38 | 0 | 0.00 |

- **The confidence threshold is a trade-off.** Raising it from 0.25 to 0.5 raises precision (0.77 to 0.88) but lowers recall (0.47 to 0.30). At 0.7 almost nothing is found.
- **The model finds about half of the vehicles.** In `comparison_grid.png` most of the misses are small vehicles far from the camera, while the large vehicles near the camera are found with confidence of 0.6 to 0.85. The small nano model works best on larger objects.
- **Pickup is not a COCO class.** The model labelled the pickups it found as car (11), truck (4) or bus (1). A model trained on this dataset would learn the Pickup class.
- **Motorcycles were not found.** None of the 38 motorcycle boxes matched, and the model predicted no motorcycles, only 3 false "person" boxes. The 5 "bus" detections landed on cars and a pickup, not on the 5 real buses. With only 5 buses and 13 images, treat the bus result as a small-sample observation.
- **Some false detections happen.** The model predicted 3 people and 1 traffic light, which are not vehicles.
- **Conclusion:** a general pre-trained model can find the common, larger vehicles, but it cannot reproduce this dataset's own classes (Pickup, Motorcycle) or detect tiny objects. This is why the next session trains a custom YOLO model on the dataset.

The precision and recall here come from my own simple IoU matching on 13 images. They are not the official mAP, which needs a model trained on the dataset's class list.

## Gradio App

`app.py` loads YOLO11n once when it starts. The user uploads an image and can set a **confidence threshold** with a slider. When the user submits, the `detect` function:

1. runs `model.predict` on the image with that threshold,
2. draws the boxes, class labels and confidence scores on a copy of the image with `result.plot()`,
3. counts the objects per class and returns a short summary.

Gradio shows the annotated image and the summary next to the input. If nothing is found, it shows a message that suggests lowering the threshold. The sample images are included as clickable examples.

## Key Lessons

- Object detection returns a box, a label and a confidence score for every object, not just one label per image.
- The confidence threshold controls the trade-off between false alarms and missed objects.
- A pre-trained model only knows the classes it was trained on, so a custom dataset needs custom training.
- Small objects are hard for small models, and a larger model or a higher image size would help.
