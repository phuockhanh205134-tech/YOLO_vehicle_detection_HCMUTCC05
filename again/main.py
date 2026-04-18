from ultralytics import YOLO

# Load a pretrained YOLOv11 model
model = YOLO('yolo11n.pt')

# Train the model
model.train(data='data.yaml', epochs=100, imgsz=640)