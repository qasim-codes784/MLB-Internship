# Day 16 – Video Processing with OpenCV

A video is just a sequence of images (frames). This day's work reads videos and webcam streams frame by frame, runs an image-processing pipeline on each frame, displays the result live, and saves it as a new video. All test videos come from the **Traffic Vehicles Object Detection** dataset and run at **50–60 FPS**.

## Folder structure

```
Day-16/
├── video_processing.py        # recorded video → properties, live preview, processed output
├── webcam_processing.py       # live webcam → real-time processing + recording
├── challenge_three_videos.py  # batch-processes all 3 videos + comparison table/PNGs
├── make_dataset_videos.py     # builds the 3 input videos (50/60 FPS) from dataset frames
├── dataset_analysis.py        # summary + chart of the dataset's per-frame CSV
├── h264.py                    # optional ffmpeg re-encode (keeps files small)
├── dataset/
│   ├── images/                # dataset frames: 00_1.png, 00_16.png, 00_76.png
│   ├── csv/                   # vehicle_data_with_speed.csv, scaled_vehicle_data.csv
│   └── dataset_overview.png
├── videos/
│   ├── input/                 # original videos
│   └── output/                # processed videos + side-by-side comparison PNGs
└── README.md
```

## How to run

```powershell
pip install opencv-python numpy pandas matplotlib

python make_dataset_videos.py                                    # build the 3 input clips
python video_processing.py videos/input/video1_traffic_clean.mp4 # one video, live preview
python challenge_three_videos.py                                 # all 3 videos (challenge task)
python webcam_processing.py                                      # webcam
python dataset_analysis.py                                       # dataset CSV summary
```

| Script | Keys |
|---|---|
| `video_processing.py` | `q` quit · `p` pause |
| `webcam_processing.py` | `q` quit · `r` start/stop recording · `m` switch view (edges/gray/blur) · trackbars for blur and Canny thresholds |

Useful flags: `--blur 7 --low 30 --high 100` to tune, `--no-display` to run headless, `--save-original` (webcam) to keep the raw feed, `--seconds 45 --size 1280x720` (dataset videos).

ffmpeg is optional. If it's installed, saved videos are re-encoded to H.264. If not, they stay as OpenCV's `mp4v` (they still play, but the files are much bigger).

## Dataset

**Traffic Vehicles Object Detection** (Indian road scenes: cars, trucks, buses, bikes).

- `dataset/images/`: three dataset frames: a hatchback at a junction (`00_1`), two sedans under power lines (`00_16`), and a hatchback passing a roadside stall (`00_76`).
- `dataset/csv/vehicle_data_with_speed.csv`: 1,800 rows, one per frame, with per-class counts, average speed and time-to-cross. `scaled_vehicle_data.csv` is the same data normalised to 0–1.

`dataset_analysis.py` works out the FPS from the CSV itself (`Time_To_Cross_sec` grows by 0.0333 s per row → **30 FPS**, 60 s of footage), average speed **45 km/h** (30–60), and mostly trucks and buses.

The dataset contains frames, not video files, so `make_dataset_videos.py` turns each frame into a **30-second clip** with a smooth dashcam-style camera move (zoom / pan / slight shake), written with `cv2.VideoWriter`:

| Input video | Frame | FPS | Frames | Motion / look |
|---|---|---|---|---|
| `video1_traffic_clean.mp4` | `00_1` | **60** | 1800 | slow zoom toward the car, daylight |
| `video2_traffic_lowlight.mp4` | `00_16` | **50** | 1500 | pan, darkened + blue cast + per-frame sensor noise |
| `video3_traffic_busy.mp4` | `00_76` | **60** | 1800 | lateral pan across a busy roadside |

All three are 854×480. To use real footage instead, drop any `.mp4/.avi/.mov` into `videos/input/` and run `challenge_three_videos.py` again.

## 1. How OpenCV reads videos

`cv2.VideoCapture(source)` opens a video file (path) or a camera (index `0`, `1`, …). It uses a backend (FFmpeg for files, DirectShow/MSMF on Windows webcams) to decode the compressed stream.

```python
cap = cv2.VideoCapture("video.mp4")
while True:
    ok, frame = cap.read()     # ok = False when the video ends
    if not ok:
        break
    # frame is a BGR NumPy array (H x W x 3), so any image technique works on it
cap.release()
```

Each `cap.read()` decodes **one** frame. Properties come from `cap.get()`:

| Property | Constant | video1 value |
|---|---|---|
| FPS | `cv2.CAP_PROP_FPS` | 60.0 |
| Width | `cv2.CAP_PROP_FRAME_WIDTH` | 854 |
| Height | `cv2.CAP_PROP_FRAME_HEIGHT` | 480 |
| Total frames | `cv2.CAP_PROP_FRAME_COUNT` | 1800 |

Saving uses `cv2.VideoWriter(path, fourcc, fps, (width, height), isColor)` with codec `mp4v`. The frame size given to the writer must exactly match the frames written, or the file comes out empty.

## 2. What FPS means

**FPS (frames per second)** is how many frames are shown each second. Duration = frames ÷ FPS:

- `video1`: 1800 frames ÷ 60 FPS = **30 s**
- `video2`: 1500 frames ÷ 50 FPS = **30 s**
- the dataset CSV: 1800 frames ÷ 30 FPS = 60 s. The same 1800 frames at 60 FPS last only 30 s, so a higher FPS means smoother motion, not more content.

FPS matters in three places:
- **Playback:** to play in real time, every frame must take `1000 / fps` ms in total. That's **16.7 ms at 60 FPS** and **20 ms at 50 FPS**. A plain `waitKey(16)` is too slow because processing time adds on top, so the script measures how long each frame took and only waits for the time left. The window shows `source 60 FPS | playing 60 FPS` live.
- **Saving:** the writer's FPS must match the source, or the output plays too fast or too slow. All outputs keep their 60/50 FPS.
- **Real-time budget:** the pipeline runs at ~250–300 FPS headless, well above 60, so it keeps up live with plenty of headroom.

There are two different FPS numbers: the **video FPS** stored in the file, and the **processing FPS**, which is how fast the code actually gets through frames (printed by the scripts).

## 3. Processing techniques applied

Every frame goes through the same pipeline:

```
BGR frame → Grayscale → Gaussian Blur (5×5) → Canny (50, 150) → save
```

1. **Grayscale** (`cv2.cvtColor`): Canny works on intensity, and a single channel is 3× less data.
2. **Gaussian Blur** (`cv2.GaussianBlur`): smooths noise so it isn't detected as edges.
3. **Canny Edge Detection** (`cv2.Canny`): finds intensity gradients, thins them, and keeps strong edges (> 150) plus weak edges (50–150) only when they connect to strong ones.

The processed video is saved single-channel (`isColor=False`), and the original and processed frames are shown side by side while it plays.

## 4. Challenge task: 3 videos compared

| Video | Res | FPS | Frames | Edge % (no blur) | Edge % (with blur) | Noise removed | Processing FPS* |
|---|---|---|---|---|---|---|---|
| `video1_traffic_clean` | 854×480 | 60 | 1800 | 7.88 | **4.97** | 37% | ~294 |
| `video2_traffic_lowlight` | 854×480 | 50 | 1500 | 8.88 | **3.61** | 59% | ~282 |
| `video3_traffic_busy` | 854×480 | 60 | 1800 | 9.98 | **6.27** | 37% | ~256 |

*Edge % = share of each frame's pixels marked as edges, averaged over the video. Processing FPS was measured headless and depends on the machine.*

Side-by-side frames are in `videos/output/*_comparison.png`.

**Observations**
- **Clean (video1):** the best result. The car body, rear window, tail lights and even the number plate `HR30K 2344` come out as clean outlines. The pedestrian and the street lights are also clear. The tree leaves produce a cloud of small, broken edges, which is texture rather than an object.
- **Low-light (video2):** this one shows why blur matters most. Without blur it has the **most** edge pixels, even though the image is darker, because sensor noise looks like edges to Canny. The 5×5 blur removes **59%** of them, far more than for the other two videos. The two sedans and the poles survive, but low-contrast details (the dark car's interior, the leaves) fade out because darkness lowers the gradients below the threshold.
- **Busy roadside (video3):** the most edges even after blur (6.3%) because the detail is *real*: the striped curb, the stall's wooden planks, the fence and the car all have strong structure. It's also the slowest to process, since more edge pixels mean more work in Canny's hysteresis step.
- **Motion:** at 60 FPS the edges move smoothly from frame to frame. The 50 FPS clip looks almost the same to the eye, but the per-frame noise in it makes the edges "boil" (flicker) where the blur can't fully suppress it.
- **Overall:** one set of parameters doesn't suit every video. Clean scenes need little blur, noisy or low-light scenes need more, and busy scenes need higher thresholds to drop texture. That's why the webcam script has live trackbars. For traffic monitoring, edges are a cheap way to isolate vehicle shapes before detection or tracking.

## 5. Challenges faced

- **The dataset has frames, not videos:** I had to build the video myself with `VideoWriter`, choosing the FPS (50/60), duration and camera motion. That made it clear that a "video" is nothing more than frames plus a frame rate.
- **Hitting real-time at 60 FPS:** `waitKey(1000/fps)` plays slower than real time because processing time adds on top of the wait. I fixed it by timing each frame and waiting only for what's left of the 16.7 ms budget.
- **Huge output files:** OpenCV's `mp4v` codec wrote the noisy 50 FPS clip as **104 MB** (154 MB with heavier noise), which is over GitHub's 100 MB limit. Random noise can't be compressed. Re-encoding to H.264 with ffmpeg (`h264.py`) cut it to **4.4 MB**.
- **Edge videos are also heavy:** thin white lines that change every frame are hard to compress, so the processed videos (21–35 MB) are bigger than the inputs (2–4 MB).
- **Empty output files:** `VideoWriter` fails silently if the frame size or channel count doesn't match. I fixed it by passing the exact source size and `isColor=False` for single-channel edge frames, and the scripts check `writer.isOpened()`.
- **Wrong FPS from webcams:** many webcams report `0` or a fixed `30`. The script asks the camera for 60 FPS, then **measures** the real rate over 20 frames and uses that for the writer, so recordings play at the correct speed. Most laptop webcams top out at 30 FPS.
- **Slow webcam startup on Windows:** the default MSMF backend takes seconds to open. `cv2.CAP_DSHOW` opens it almost instantly.
- **Watermark in a dataset frame:** `00_16.png` had an "Activate Windows" overlay in the corner, which would have produced fake edges, so it is cropped off before building the video.
- **End of video:** `cap.read()` returns `ok = False` at the end. The loop must check it, or the next step crashes on a `None` frame.

## Screen recording

`screen_recording.mp4` (3–5 min): running `video_processing.py` on each video with the live FPS overlay, the challenge batch table, and `webcam_processing.py` with the trackbars.

Note: the video files are not stored in this repository because of their size. Run make_dataset_videos.py to build the input videos, then run challenge_three_videos.py.
