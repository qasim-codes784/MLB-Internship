from pathlib import Path
from collections import Counter

import gradio as gr
from PIL import Image
from ultralytics import YOLO

BASE = Path(__file__).resolve().parent
model = YOLO("yolo11n.pt")


def detect(image, confidence):
    if image is None:
        return None, "Upload an image to start."
    result = model.predict(image, conf=confidence, verbose=False)[0]
    annotated = Image.fromarray(result.plot()[..., ::-1])
    counts = Counter(model.names[int(c)] for c in result.boxes.cls)
    if not counts:
        return annotated, "No objects detected. Try lowering the confidence threshold."
    lines = [f"**{len(result.boxes)} objects detected**", ""]
    for name, n in counts.most_common():
        scores = [float(c) for c, k in zip(result.boxes.conf, result.boxes.cls) if model.names[int(k)] == name]
        lines.append(f"- {name}: {n} (average confidence {sum(scores) / len(scores):.2f})")
    return annotated, "\n".join(lines)


example_files = sorted((BASE / "sample_inputs").glob("*.jpg"))

demo = gr.Interface(
    fn=detect,
    inputs=[
        gr.Image(type="pil", label="Input image"),
        gr.Slider(0.05, 0.95, value=0.25, step=0.05, label="Confidence threshold"),
    ],
    outputs=[
        gr.Image(type="pil", label="Detected objects"),
        gr.Markdown(label="Summary"),
    ],
    examples=[[str(p), 0.25] for p in example_files],
    cache_examples=False,
    title="Object Detection with YOLO11",
    description="Upload an image and the pre-trained YOLO11n model draws a bounding box, class label and confidence score around every object it finds.",
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
