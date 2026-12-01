from ultralytics import YOLO
YOLO('yolo11n.pt').predict(source=r'C:\Day 11\sample_inputs', save=True, conf=0.25, project=r'C:\Day 11\output', name='image_detections', exist_ok=True)
