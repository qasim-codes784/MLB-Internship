from ultralytics import YOLO
YOLO('yolo11n.pt').predict(source=r'C:\Users\shahq\OneDrive\Desktop\traffic video .mp4', save=True, conf=0.25, vid_stride=5, project=r'C:\Day 11\output', name='video_high', exist_ok=True)
