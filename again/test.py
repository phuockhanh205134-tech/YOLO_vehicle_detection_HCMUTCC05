import cv2
from ultralytics import YOLO

# 1. Load the YOLOv11 Nano model
model = YOLO("yolo11n.pt") 

# 2. Open your video file
video_path = "TRAFFIC TEST.mp4" 
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print(f"Error: Could not open video file {video_path}")
    exit()

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    # 3. Run Tracking
    # device=0 uses GPU. If you still have CUDA issues, change to device='cpu'
    results = model.track(frame, persist=True, classes=[2, 3, 5, 7], device=0)

    # 4. Process results
    for r in results:
        if r.boxes is None:
            continue
            
        # Get data: xyxy coordinates, IDs, confidence scores, and class labels
        boxes = r.boxes.xyxy.cpu().numpy()
        confs = r.boxes.conf.cpu().numpy()
        clss = r.boxes.cls.cpu().numpy()
        ids = r.boxes.id.cpu().numpy() if r.boxes.id is not None else []

        for i, box in enumerate(boxes):
            x1, y1, x2, y2 = box
            conf = confs[i]
            cls_name = model.names[int(clss[i])]
            
            # CALCULATE BOTTOM CENTER (The 'Ground Point')
            cx = int((x1 + x2) / 2)
            cy = int(y2) 

            # Define the label: "Car ID:1 0.85"
            obj_id = int(ids[i]) if len(ids) > 0 else "N/A"
            label = f"{cls_name} ID:{obj_id} {conf:.2f}"

            # --- DRAWING ---
            # 1. Draw Bounding Box (Green)
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
            
            # 2. Draw Label Background & Text
            cv2.putText(frame, label, (int(x1), int(y1) - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
            # 3. Draw Ground Point (Red Circle)
            cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)

    # 5. Display the output
    cv2.imshow("YOLOv11 Traffic: ID + Confidence", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
