# Day 20 — Smart Object Tracking System

A **Streamlit** application and command-line script for multi-object video tracking with pretrained Ultralytics YOLO11n. Upload an MP4 or choose an included clip, run tracking, and download the processed H.264 video, per-frame CSV and JSON summary.

## Project structure

```text
Day-20/
├── app.py                  # Streamlit application
├── tracking.py             # Tracking engine and batch CLI
├── requirements.txt        # Tested Python dependencies
├── packages.txt            # Linux system libraries for Streamlit Cloud
├── .streamlit/config.toml  # Theme and upload settings
├── trackers/               # BoT-SORT + ReID and ByteTrack configs
├── weights/                # Pretrained YOLO11n weights and source notice
├── sample_inputs/          # Six 10–30-second input MP4s and attribution
├── outputs/                # Six tracked MP4s, CSVs, JSON reports, batch summary
├── tests/                  # Streamlit and output-validation tests
├── README.md
└── LICENSE
```

## What is object tracking?

Object tracking links detections of an object across consecutive video frames to maintain a persistent ID and follow its motion. **Multi-object tracking (MOT)** performs this association for many objects at once. Examples include traffic monitoring, pedestrian counting, sports analysis, and warehouse monitoring.

| Object detection | Object tracking |
|---|---|
| Finds objects in one frame | Links observations across frames |
| Returns a box, class and confidence | Adds an ID and a movement history |
| Does not remember previous frames | Maintains tracker state over time |
| Counting every detection can count one object repeatedly | Counting distinct assigned IDs avoids counting each frame as a new object |

## Which tracking algorithm did I use?

The default is **BoT-SORT with Re-Identification (ReID)**. It uses motion prediction, bounding-box association, camera-motion compensation and object appearance features to help associate detections between frames. The project enables its native appearance features with `with_reid: True` and keeps lost tracks in a buffer of 60 frames for short-term recovery.

**ByteTrack** is also available from the settings. It associates detections in two stages, using lower-confidence boxes to recover already-tracked objects that become partially obscured. It is a lightweight alternative that does not use appearance embeddings.

Each video starts with a fresh YOLO model/tracker. During a video, `model.track(frame, persist=True, ...)` retains tracking state across frames. Each assigned ID is inserted into a set-like dictionary once; the total counts unique IDs across the video, not every detection. The class summary uses the most frequently predicted class for each ID. Labels display the current-frame class, ID and confidence. The CSV provides the original per-frame predictions.

Technical references: [Ultralytics tracking documentation](https://docs.ultralytics.com/modes/track/), [BoT-SORT paper](https://arxiv.org/abs/2206.14651), [ByteTrack paper](https://arxiv.org/abs/2110.06864).

## Run the application

1. Install Python **3.12** (tested). Python 3.11 is also a reasonable choice.
2. Open a terminal in the extracted `Day-20` folder.

```bash
python -m venv .venv
```

Activate the environment:

- Windows PowerShell: `.venv\Scripts\Activate.ps1`
- macOS/Linux: `source .venv/bin/activate`

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local address printed in the terminal (normally http://localhost:8501). Choose **Upload video** or **Try sample video**, adjust tracking settings if desired, and select **Run object tracking**. The results include:

- A stable color per assigned ID and bounding boxes with confidence scores.
- Movement trails, cumulative unique-ID count and current active count.
- Processed video playback, overall count, count by class, and individual track statistics.
- Downloads for the MP4, CSV (one row per tracked detection) and JSON summary.

The default YOLO11n weights are included, so the model itself does not need to download at launch. Only select trusted local model weights. The supplied model recognizes its COCO classes, not arbitrary custom classes. On a CPU, 10–30-second clips are recommended. The web app accepts files up to 200 MB and stores working files temporarily; download the results to keep them. Output video is intentionally silent and encoded in browser-friendly H.264.

## Run coding practice in batch

From the project folder, reproduce the included six processed videos:

```bash
python tracking.py sample_inputs --imgsz 512
```

Choose ByteTrack or another trusted local detection model:

```bash
python tracking.py sample_inputs/05_bottles.mp4 --tracker bytetrack --output-dir results_bytetrack --imgsz 512
python tracking.py my_video.mp4 --model path/to/your_best.pt --imgsz 640 --output-dir custom_results
```

## Actual sample results

These results were generated using YOLO11n, BoT-SORT + ReID, CPU, 512-pixel inference size, and minimum detection confidence 0.10.

| Sample | Duration | Frames | Unique assigned IDs | Peak simultaneous IDs |
|---|---:|---:|---:|---:|
| Classroom | 12 s | 144 | 25 | 22 |
| Pedestrian hallway | 15 s | 180 | 3 | 3 |
| Mixed traffic | 25 s | 300 | 11 | 4 |
| Warehouse workers | 15 s | 180 | 5 | 3 |
| Bottles | 12 s | 144 | 6 | 5 |
| Outdoor pedestrian crossing | 18 s | 180 | 26 | 12 |

These values count tracker-assigned IDs, **not ground-truth counts**. The videos were resized/trimmed and muted. See [sample attribution and original sources](sample_inputs/SOURCES.md). Every corresponding MP4/CSV/JSON is included in `outputs/`.

### ID consistency observations

- In the classroom clip, IDs 1–4 represented four people and appeared in all 144 frames.
- In the warehouse clip, the two nearby workers retained IDs 7 and 9 while moving through the marked zone. The left worker was briefly misclassified, even though the tracking ID persisted.
- In the outdoor crossing clip, the pedestrians labeled **ID 28** and **ID 39** moved in opposite directions and crossed horizontally. Both were visible together in 33 of 34 frames in the interval 116–149; the same IDs were recovered after the brief missed detection. Their box centers changed from x=482 and x=751.5 at frame 116 to x=757 and x=474.5 at frame 149, respectively. The annotated video shows the same IDs before, during and after this crossing.
- The crowded crossing clip also generated short-lived IDs, and very small objects or longer occlusions can cause fragmented tracks. This is not a claim of zero ID switches on every object.

### Challenges faced

- **Occlusion and similar appearance:** Objects can block one another. ReID and the lost-track buffer help, but complete occlusion or long exits can create a new ID.
- **False detections and class flicker:** Some overhead views, helmets and small objects were given incorrect COCO labels. One overhead car test clip was excluded from the final dataset after severe misclassification. The mixed-traffic and warehouse clips still contain a few false detections; those are preserved in the reports rather than hidden.
- **Crowded scenes:** Labels can overlap, so the renderer attempts to place compact labels in nearby non-overlapping positions.
- **CPU speed and browser compatibility:** A small pretrained model and configurable resolution keep processing practical; FFmpeg writes H.264 MP4 rather than a browser-incompatible video codec.

A tracker cannot guarantee perfect object identity through all possible crossings, complete occlusions or exits/re-entries. These samples have no manual ground-truth identity labels, so ID-switch rate, IDF1 and MOTA were not measured.

## Verification

```bash
python -m unittest discover -s tests -v
```

Tests confirm that the Streamlit app processes a real selected sample and exposes the result/download controls; that all six output videos decode, match the input frame counts and FPS, and have JSON counts consistent with their CSV logs; and that selected reference IDs persist during classroom and crossing tests. The ID-specific assertions describe the included reference outputs; rerunning detection on another platform may produce different assigned IDs.

## Publish: GitHub and Streamlit Community Cloud

**Status:** the project is built and locally tested. A public repository and deployment have not been created because GitHub authentication was not available. Do not submit a placeholder URL.

### 1. GitHub repository

Create a new public repository named `Day-20` in your GitHub account, then upload the **contents** of the extracted folder (including hidden `.streamlit` and `.gitignore` files). Or use the GitHub CLI:

```bash
gh auth login
git init -b main
git add .
git commit -m "Day 20: Smart Object Tracking System"
gh repo create Day-20 --public --source=. --remote=origin --push
```

Copy the repository's actual URL from GitHub.

### 2. Streamlit public URL

1. Open [Streamlit Community Cloud](https://share.streamlit.io/), sign in and connect GitHub.
2. Select **Create app**, then choose your GitHub repository and `main` branch.
3. Set the entrypoint to **app.py**; under Advanced settings select Python 3.12.
4. Deploy and wait for dependencies to install. Test by choosing an included video and running tracking.
5. Copy the actual public `streamlit.app` URL after successful deployment.

The exact deployment instructions are available in [Streamlit's documentation](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy).

## License and credits

Project source and the bundled YOLO11n model follow GNU AGPL-3.0; see `LICENSE` and `weights/SOURCE.md`. Sample media licenses and source credits are separate: see `sample_inputs/SOURCES.md` and the included license notices. Output videos are annotated derivatives of the respective inputs.
