# Smart Parking Lot Occupancy Analyzer

## Project overview
A computer vision system that takes parking lot images, finds every parking slot, decides whether each one is **occupied** or **vacant**, and draws the result: red = occupied, green = vacant, plus an occupancy bar (occupied / vacant / total / % full).

Two kinds of evidence go into each decision:
- **YOLO (Ultralytics YOLOv8)** finds the vehicles (car, motorcycle, bus, truck) and checks which slot each one sits in.
- **Classical OpenCV** (CLAHE, Canny edges, morphology, contours, texture and colour cues) scores every slot independently. This backs YOLO up when it misses a car, and the system still runs with no model at all.

## Dataset used
- **PKLot** (UFPR / PUCPR, Federal University of Paraná): https://web.inf.ufpr.br/vri/databases/parking-lot-database/
- Roboflow export of PKLot: https://public.roboflow.com/object-detection/pklot
- The CCTV sample frames (`ESTACIONAMENTO I`, 2020) come from a Roboflow parking-lot dataset export.

`data/samples/` holds the sample inputs: 2 CCTV frames and 2 aerial (PKLot-style) frames.

`data/videos/` holds two drone clips:
- `drone_parking.mp4`: 30 s top-down hover over a large lot (433 bays). The original was 4K; it is stored at 1080p to keep the project small. Slot map: `data/slots/drone_slots.json`.
- `beach_road.mp4`: 13 s oblique flight along a beach road with roadside parking. The camera moves forward the whole time, so there is no fixed slot map; this clip uses vehicle counting (`--count-only`).

## Project workflow
```
image ─► preprocessing ─► slot map ─► vehicle detection ─► per-slot features ─► decision ─► visualisation + stats
```
1. **Calibration (once per camera)** `python main.py calibrate`
   - `--rows`: a row template. Each row is a quad split into N slots with a **homography**, so the slots stay correct under perspective. Rows can also list explicit separator points.
   - `--gt`: import slot polygons from **PKLot/CNRPark XML** files.
   - `--lines`: for top-down lots. You outline each parking block once (`data/slots/drone_blocks.json`); the bays inside are found from the painted separator lines, snapped to an evenly spaced grid so lines hidden under cars are filled in. `--image` can be a video (frame at `--time`).
   - `--auto`: run YOLO on a busy frame, group the cars into rows, and turn every car-sized gap in a row into an empty slot.
2. **Preprocessing:** CLAHE on the LAB L channel to even out sun and shadow, then a bilateral filter to denoise.
3. **Image transformation:** each slot polygon is perspective-warped into an upright patch and shrunk by 12% so the painted borders stay out.
4. **Edge detection:** Canny, with painted lines masked out first (white top-hat + low-saturation mask).
5. **Morphological operations:** close/open joins broken car outlines into solid blobs.
6. **Contour detection:** the convex hull of the largest closed contour, as a share of the slot area.
7. **YOLO object detection:** vehicle boxes. `--tiles 2` runs 2×2 overlapping tiles merged with NMS, for small cars in aerial views.
8. **Geometric analysis and decision:** polygon–box intersection (`cv2.intersectConvexConvex`) using only the box's ground footprint (bottom half), since in oblique CCTV views a car's roof overlaps the slot behind it. Point-in-polygon test for the box centre. A weighted fusion of the YOLO and classical scores, then a threshold.
9. **Video:** each analysed frame is aligned to the calibration frame (ORB features + RANSAC homography), so the slot map follows a drifting drone. Slot scores are smoothed over time (EMA + hysteresis) so a person walking past does not flip a slot. For big top-down lots the classical score uses a texture split learned from the first frame (Otsu over all slots), so painted symbols and lighter paving are not mistaken for cars.
10. **Output:** an annotated image, a 6-panel pipeline montage, a per-slot JSON report and `summary.json`.

Every classical feature is measured **relative to the lot's own asphalt** (pixels outside all slots). Texture uses the coefficient of variation (std/mean), so shadows cancel out.

## Technologies used
Python 3.10+, OpenCV, NumPy, Ultralytics YOLOv8 (PyTorch).

## Project structure
```
Project1/
├── main.py                   # CLI: calibrate / analyze
├── parking/
│   ├── preprocess.py         # CLAHE, Canny, morphology, paint mask, perspective warp
│   ├── slots.py              # slot I/O, row templates (homography), PKLot XML, auto mode
│   ├── detector.py           # YOLOv8 wrapper + tiling + NMS
│   ├── occupancy.py          # classical features, YOLO coverage, fusion
│   ├── visualize.py          # overlays, stats bar, pipeline montage
│   └── pipeline.py           # one-image analysis
├── data/
│   ├── samples/cctv/         # sample input images
│   ├── samples/aerial/
│   ├── videos/               # drone_parking.mp4, beach_road.mp4
│   └── slots/                # row templates, slot maps, calibration previews
├── tests/smoke_test.py       # offline check of the full hybrid pipeline
├── outputs/                  # annotated/, debug/, reports/, summary.json
├── requirements.txt
└── README.md
```

## Results
Outputs are written to `outputs/`:
- `annotated/*_annotated.png`: final result, red/green slots, YOLO boxes in cyan, stats bar
- `debug/*_pipeline.png`: CLAHE → Canny → morphology → contours → slots + boxes → decision
- `video/*_annotated.mp4` (slots) and `video/*_vehicles.mp4` (counting): annotated videos
- `reports/*_timeline.csv` / `.json`: occupancy (or vehicle count) over time
- `reports/*.json`: per-slot scores and features; `summary.json`: occupancy for each image

Notes from the samples:
- **CCTV (19 slots):** classical-only mode gets 18/19 slots right. The one miss is a slot next to the kerb and grass, where the extra texture looks like a car. The offline smoke test (hybrid fusion fed hand-placed boxes) gets 19/19, so YOLO evidence should fix that miss.
- **Aerial (227 slots):** classical-only mode handles the shaded rows well but over-counts in bright sun, where painted lines and glare add texture. This is the case where YOLO (with `--tiles 2`) earns its place.
- **Drone video (433 bays, classical only):** about 64% full; the map stays on the bays for the whole 30 s thanks to stabilisation. Remaining errors are mostly bays with hatched paint and bays half-covered by a neighbour's overhang; hybrid mode with YOLO (`--tiles 2`) should fix most of them.
- If a frame has PKLot XML ground truth, `analyze` also prints accuracy, precision and recall.

## Challenges faced
- **Perspective and 3D overhang:** in the CCTV view a car's roof covers the slot behind it. Fixed with homography-based slot maps and footprint-only box matching.
- **Hard shadows:** half of the aerial lot is in shadow. Handled with CLAHE, the std/mean texture measure and asphalt-relative baselines.
- **Painted lines and stains** look like edges. A top-hat paint mask removes the lines before Canny, and polygon inset keeps the borders out.
- **Small vehicles in aerial views:** a 640-px YOLO input under-detects ~20-px cars. Tiling + NMS helps.
- **No universal slot detector:** cars hide the line markings, so slots are calibrated once per camera, which is also how real deployments work.

## Future improvements
- Fine-tune YOLO on PKLot/CNRPark top-down crops (COCO weights are trained on street-level cars).
- A small CNN slot classifier (empty/occupied patches from PKLot) to replace the hand-tuned classical score.
- Temporal smoothing across video frames to stop flicker from people walking past.
- Automatic slot discovery from line markings over several frames (a median background image).
- A live dashboard (Streamlit) and an occupancy history API.

## How to run (Windows PowerShell)
```powershell
# 1) Go to the project (unzip first if it's still a .zip)
cd $HOME\Downloads\Project1

# 2) Virtual env + deps
python -m venv .venv
Set-ExecutionPolicy -Scope Process Bypass
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 3) Calibrate slot maps (already included in data/slots/, rerun to rebuild)
python main.py calibrate --image data/samples/cctv/cctv_1008.jpg     --rows data/slots/cctv_rows.json   --out data/slots/cctv_slots.json
python main.py calibrate --image data/samples/aerial/aerial_1529.jpg --rows data/slots/aerial_rows.json --out data/slots/aerial_slots.json

# 4) Analyze (hybrid YOLO + OpenCV; yolov8n.pt downloads on the first run)
python main.py analyze --input data/samples/cctv   --slots data/slots/cctv_slots.json
python main.py analyze --input data/samples/aerial --slots data/slots/aerial_slots.json --tiles 2 --weights yolov8s.pt

# Optional
python main.py analyze --input data/samples/cctv --slots data/slots/cctv_slots.json --mode classical   # OpenCV only
python main.py analyze --input <dir> --slots <json> --reference <empty_lot.jpg>                       # add empty-frame differencing
python main.py calibrate --image <frame.jpg> --gt <frame.xml> --out <slots.json>                      # PKLot XML ground truth
python main.py calibrate --image <busy_frame.jpg> --auto --out <slots.json>                           # infer slots from YOLO
python tests/smoke_test.py                                                                            # offline sanity check
```

### Videos
```powershell
# Drone over the parking lot (fixed view): slot occupancy on every 5th frame
python main.py video --input data/videos/drone_parking.mp4 --slots data/slots/drone_slots.json --tiles 2 --weights yolov8s.pt --show

# Same, OpenCV only (no YOLO, faster, ~2 min on a laptop)
python main.py video --input data/videos/drone_parking.mp4 --slots data/slots/drone_slots.json --mode classical --show

# Beach road (moving drone): count vehicles per frame (needs YOLO)
python main.py video --input data/videos/beach_road.mp4 --count-only --weights yolov8s.pt --show

# Useful flags: --seconds 5 (quick test)  --stride 10 (faster)  --no-stabilize (fixed CCTV camera)

# Rebuild the drone slot map (only if you change drone_blocks.json)
python main.py calibrate --image data/videos/drone_parking.mp4 --time 0 --lines data/slots/drone_blocks.json --out data/slots/drone_slots.json
```
`--show` opens a live window (press **q** to stop). Results land in `outputs/video/` and `outputs/reports/`. If the output .mp4 won't play in the Windows player, open it in VLC.

To use your own video: grab a frame (`calibrate --image your.mp4 --time 0 ...` saves it as `*_frame.png`), outline the blocks in a JSON like `drone_blocks.json` (or a row template for an angled CCTV view), calibrate, then run `video`.

Note: the two sample videos are not stored in this repository because of their size. Put drone_parking.mp4 and beach_road.mp4 in data/videos/ before running the video command.
