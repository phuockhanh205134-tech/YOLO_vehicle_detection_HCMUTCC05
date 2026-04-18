import cv2
import numpy as np
from ultralytics import YOLO

# 1. LOAD YOUR BRAINS
model = YOLO("runs/detect/vehicle_model_v1/weights/best.pt")
# Ensure M is the 10-point matrix you calculated earlier
# M, _ = cv2.findHomography(pts_src, pts_dst, cv2.RANSAC, 5.0)

# 2. GRID SETTINGS
GRID_ROWS = 20
GRID_COLS = 10
BEV_WIDTH, BEV_HEIGHT = 500, 1000 # Same as your pts_dst

def get_grid_matrix(detections):
    # Initialize an empty matrix (20x10 zeros)
    matrix = np.zeros((GRID_ROWS, GRID_COLS), dtype=int)
    
    for det in detections:
        # Transform the ground point (cx, cy) using your Homography M
        # point = np.array([[[cx, cy]]], dtype=np.float32)
        # transformed = cv2.perspectiveTransform(point, M)
        # tx, ty = transformed[0][0][0], transformed[0][0][1]
        
        # Determine which cell the vehicle is in
        col = int(tx / (BEV_WIDTH / GRID_COLS))
        row = int(ty / (BEV_HEIGHT / GRID_ROWS))
        
        # Mark as occupied if within bounds
        if 0 <= col < GRID_COLS and 0 <= row < GRID_ROWS:
            matrix[row, col] = 1
            
    return matrix

# --- MAIN LOOP ---
cap = cv2.VideoCapture("TRAFFIC TEST.mp4")
while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break

    results = model.track(frame, persist=True, device=0, conf=0.5)
    
    # Process detections to get your RL State
    # (Extract cx, cy ground points from 'results' first)
    # current_state = get_grid_matrix(all_transformed_points)
    
    # PRINT THE MATRIX (This is what the bot reads!)
    # print(current_state)