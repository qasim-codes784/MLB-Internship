"""Smart Object Tracking System — Streamlit entry point."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import time

import streamlit as st

from tracking import ROOT, TRACKERS, VIDEO_EXTS, track_video

st.set_page_config(
    page_title="Smart Object Tracking System",
    page_icon="🎯",
    layout="wide",
)
st.title("Smart Object Tracking System")
st.caption("Day 20  ·  YOLO11 video tracking")
st.write("Upload a video or try a sample. Track multiple objects with persistent IDs, view confidence scores and download the annotated video.")

SAMPLES = sorted((ROOT / "sample_inputs").glob("*.mp4"))
DISPLAY_NAMES = {
    "01_classroom": "Classroom • seated and moving people",
    "02_pedestrian_hallway": "Hallway • pedestrians",
    "03_mixed_traffic": "Mixed traffic • people, bicycle and car",
    "04_workers_crossing": "Warehouse • nearby workers",
    "05_bottles": "Tabletop • bottles",
    "06_pedestrian_crossing": "Outdoor crossing • pedestrians",
}

with st.sidebar:
    st.header("Tracking settings")
    tracker = st.selectbox(
        "Tracking algorithm", list(TRACKERS),
        help="BoT-SORT + ReID uses appearance and motion clues. ByteTrack is a faster alternative.",
    )
    confidence = st.slider(
        "Minimum detection confidence", .05, .90, .10, .05,
        help="A low threshold lets the tracker use weaker detections during partial occlusion. New tracks still require stronger evidence.",
    )
    resolution = st.select_slider("Inference resolution", options=[320, 416, 512, 640], value=512)
    trails = st.checkbox("Show movement trails", True)
    st.divider()
    st.caption("Pretrained YOLO11n • COCO object classes • CPU inference")
    st.caption("IDs are scoped to each video. Complete occlusion, re-entry and look-alike objects may cause ID switches.")

st.subheader("1 · Choose a video")
mode = st.radio("Video source", ["Upload video", "Try sample video"], horizontal=True, label_visibility="collapsed")
source_path = None
uploaded = None
if mode == "Upload video":
    uploaded = st.file_uploader(
        "Select a video", type=sorted(ext.lstrip(".") for ext in VIDEO_EXTS),
        help="MP4 recommended. Short clips of 10–30 seconds work best on CPU.",
    )
    if uploaded is not None:
        st.video(uploaded)
else:
    if SAMPLES:
        chosen = st.selectbox("Sample clip", [p.name for p in SAMPLES],
                              format_func=lambda name: DISPLAY_NAMES.get(Path(name).stem, name),
                              key="sample_clip")
        source_path = ROOT / "sample_inputs" / chosen
        st.video(str(source_path))
    else:
        st.warning("No sample clips are present. Upload a video instead.")

if st.button("Run object tracking", type="primary", disabled=(uploaded is None and source_path is None)):
    st.session_state.pop("tracking_result", None)
    progress_bar = st.progress(0.0, text="Loading model and initializing tracker…")
    status = st.empty()
    wall_start = time.monotonic()
    def update(frame, total, unique):
        fraction = min(frame / total, .99) if total else .0
        progress_bar.progress(fraction, text=f"Processing frame {frame:,}" + (f" of {total:,}" if total else ""))
        status.caption(f"{unique} unique IDs detected • {time.monotonic()-wall_start:.0f} s elapsed")
    try:
        with TemporaryDirectory(prefix="day20-") as folder:
            temp = Path(folder)
            if uploaded is not None:
                name = Path(uploaded.name).name
                if Path(name).suffix.lower() not in VIDEO_EXTS:
                    raise ValueError("Unsupported video type.")
                if uploaded.size > 200 * 1024 * 1024:
                    raise ValueError("Upload a video smaller than 200 MB.")
                # Avoid unsafe filename paths. Only the validated suffix is needed.
                source_path = temp / ("upload" + Path(name).suffix.lower())
                source_path.write_bytes(uploaded.getvalue())
            else:
                name = source_path.name
            destination = temp / "tracked.mp4"
            summary = track_video(source_path, destination, tracker=tracker, confidence=confidence,
                                  imgsz=resolution, trails=trails, progress=update)
            summary["input"] = name
            output_name = f"{Path(name).stem}_tracked"
            summary["output"] = output_name + ".mp4"
            st.session_state["tracking_result"] = {
                "summary": summary, "video": destination.read_bytes(),
                "csv": destination.with_suffix(".csv").read_bytes(),
                "json": json.dumps(summary, indent=2).encode("utf-8"),
                "name": output_name,
            }
        progress_bar.progress(1.0, text="Tracking complete")
        status.empty()
    except Exception as exc:
        progress_bar.empty()
        status.empty()
        st.error(f"Tracking could not finish: {exc}")

if "tracking_result" in st.session_state:
    data = st.session_state["tracking_result"]
    summary = data["summary"]
    st.divider()
    st.subheader("2 · Tracking results")
    st.caption(f"{summary['input']} • {summary['tracker']} • {summary['model']}")
    a, b, c, d = st.columns(4)
    a.metric("Unique objects (IDs)", summary["unique_ids"])
    b.metric("Peak simultaneous IDs", summary["peak_active_ids"])
    c.metric("Frames processed", summary["frames"])
    d.metric("Video duration", f"{summary['duration_seconds']:.1f} s")
    st.video(data["video"], format="video/mp4")
    col1, col2, col3 = st.columns(3)
    col1.download_button("Download tracked video", data["video"], data["name"]+".mp4", "video/mp4")
    col2.download_button("Download tracking CSV", data["csv"], data["name"]+".csv", "text/csv")
    col3.download_button("Download summary JSON", data["json"], data["name"]+".json", "application/json")
    st.subheader("Unique objects by class")
    if summary["unique_by_class"]:
        st.dataframe(
            [{"Object": k, "Unique IDs": v} for k, v in summary["unique_by_class"].items()],
            hide_index=True,
        )
    else:
        st.info("No confirmed tracks were found. Try a lower threshold or a higher resolution.")
    with st.expander("Inspect individual tracking IDs"):
        if summary["tracks"]:
            st.dataframe(summary["tracks"], hide_index=True)
        else:
            st.caption("No confirmed tracks.")
    st.caption(f"Processing took {summary['processing_seconds']:.1f} seconds. Output is silent H.264 MP4.")
    st.caption("The total counts assigned tracker IDs, not verified real-world identities.")
