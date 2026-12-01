from ultralytics import YOLO

model = YOLO('yolo11n.pt')
# classes=[2, 7] filters strictly to Car (2) and Truck/Pickup (7)
model.predict(
    source=r'C:\Users\shahq\Downloads\DHA_Phase6_Lahore_Convoy.mp4',
    save=True,
    conf=0.25,
    classes=[2, 7],
    vid_stride=2,
    project=r'C:\Day 11\output',
    name='vehicle_video',
    exist_ok=True
)
