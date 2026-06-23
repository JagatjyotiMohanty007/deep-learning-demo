from ultralytics import YOLO
import cv2

model = YOLO("yolo11n.pt")

results = model.predict(
    source="test.jpg",
    conf=0.25,
    save=True
)

print("Detection Complete")