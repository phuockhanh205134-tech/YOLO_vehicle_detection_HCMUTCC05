"""
Real-video inference pipeline.

Connects the existing YOLO detection + homography pipeline to the trained
RL policy for live traffic signal control decisions.

Pipeline: Camera → YOLO → Homography → 20x10 Grid → DQN Policy → Decision

Usage:
    python inference.py
    python inference.py --video TRAFFIC_TEST2.mp4 --model rl_checkpoints/dqn_best.pt
"""

import os
import sys
import time
import argparse
import cv2
import numpy as np
import torch

from config import (
    GRID_ROWS, GRID_COLS, BEV_WIDTH, BEV_HEIGHT,
    HOMOGRAPHY_SRC, HOMOGRAPHY_DST,
    PHASE_NAMES, APPROACH_ZONES, INTERSECTION_ROWS,
    STATE_DIM, NUM_STATE_CHANNELS, EXTRA_STATE_DIM,
    YOLO_MODEL_PATH, VIDEO_PATH, MODEL_SAVE_DIR,
)
from rl.dqn_agent import DQNAgent
from explainability.decision_logger import DecisionLogger


def build_homography():
    """Compute the homography matrix from calibration points."""
    M, _ = cv2.findHomography(HOMOGRAPHY_SRC, HOMOGRAPHY_DST, cv2.RANSAC, 5.0)
    return M


def transform_point(x, y, M):
    """Transform a single point from video coordinates to BEV coordinates."""
    point = np.array([[[x, y]]], dtype=np.float32)
    transformed = cv2.perspectiveTransform(point, M)
    return transformed[0][0][0], transformed[0][0][1]


def point_to_grid_cell(tx, ty):
    """Convert BEV coordinates to grid cell (row, col)."""
    col = int(tx / (BEV_WIDTH / GRID_COLS))
    row = int(ty / (BEV_HEIGHT / GRID_ROWS))
    col = max(0, min(col, GRID_COLS - 1))
    row = max(0, min(row, GRID_ROWS - 1))
    return row, col


def build_occupancy_grid(detections, M):
    """Build the 20x10 occupancy grid from YOLO detections.
    
    Args:
        detections: List of (cx, cy) ground points from YOLO.
        M:          Homography matrix.
        
    Returns:
        presence_grid: Binary 20x10 grid.
        wait_grid:     Placeholder waiting times (zeros for now).
    """
    presence = np.zeros((GRID_ROWS, GRID_COLS), dtype=np.float32)
    
    for cx, cy in detections:
        tx, ty = transform_point(cx, cy, M)
        
        # Only map points within BEV bounds
        if 0 <= tx < BEV_WIDTH and 0 <= ty < BEV_HEIGHT:
            row, col = point_to_grid_cell(tx, ty)
            presence[row, col] = 1.0
    
    # Wait grid is estimated from consecutive frames (simplified: zeros here)
    wait = np.zeros((GRID_ROWS, GRID_COLS), dtype=np.float32)
    
    return presence, wait


def build_state_vector(presence, wait, current_phase, phase_timer, queue_lengths):
    """Build the full state vector matching the training format.
    
    Returns:
        Array of shape (STATE_DIM,) = 405.
    """
    # Flatten grids
    presence_flat = presence.flatten()
    wait_flat = wait.flatten()
    
    # Phase one-hot
    phase_onehot = np.zeros(len(PHASE_NAMES), dtype=np.float32)
    phase_onehot[current_phase] = 1.0
    
    # Normalized phase timer
    phase_time = np.array([min(phase_timer / 30.0, 1.0)], dtype=np.float32)
    
    # Normalized queue lengths
    approach_names = list(APPROACH_ZONES.keys())
    queues = np.array(
        [min(queue_lengths.get(name, 0) / 10.0, 1.0) for name in approach_names],
        dtype=np.float32,
    )
    
    return np.concatenate([presence_flat, wait_flat, phase_onehot, phase_time, queues])


def count_queue_per_direction(presence):
    """Estimate queue lengths from the occupancy grid.
    
    DIR_A: vehicles in top half (rows 0-9)
    DIR_B: vehicles in bottom half (rows 10-19)
    """
    return {
        "DIR_A": int(presence[:10, :].sum()),
        "DIR_B": int(presence[10:, :].sum()),
    }


def draw_grid_overlay(frame, presence, current_phase, cell_size=25):
    """Draw the occupancy grid as an overlay on the frame.
    
    Args:
        frame:         Video frame to draw on.
        presence:      20x10 binary occupancy grid.
        current_phase: Current signal phase index.
        cell_size:     Size of each grid cell in pixels.
    """
    grid_w = GRID_COLS * cell_size
    grid_h = GRID_ROWS * cell_size
    
    # Position grid in the top-right corner
    offset_x = frame.shape[1] - grid_w - 20
    offset_y = 20
    
    # Semi-transparent background
    overlay = frame.copy()
    cv2.rectangle(overlay,
                  (offset_x - 5, offset_y - 5),
                  (offset_x + grid_w + 5, offset_y + grid_h + 5),
                  (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
    
    intersection_start, intersection_end = INTERSECTION_ROWS
    
    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):
            x1 = offset_x + c * cell_size
            y1 = offset_y + r * cell_size
            x2 = x1 + cell_size
            y2 = y1 + cell_size
            
            if presence[r, c] > 0:
                # Vehicle present — bright color
                color = (0, 255, 0) if r < 10 else (255, 165, 0)
                cv2.rectangle(frame, (x1+1, y1+1), (x2-1, y2-1), color, -1)
            elif intersection_start <= r <= intersection_end:
                # Intersection zone
                phase_color = (0, 120, 0) if current_phase == 0 else (0, 0, 120)
                cv2.rectangle(frame, (x1+1, y1+1), (x2-1, y2-1), phase_color, -1)
            
            # Grid lines
            cv2.rectangle(frame, (x1, y1), (x2, y2), (60, 60, 60), 1)
    
    # Label
    label = f"Phase: {PHASE_NAMES[current_phase]}"
    cv2.putText(frame, label,
                (offset_x, offset_y - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    return frame


def draw_signal_indicator(frame, current_phase, queue_lengths):
    """Draw a traffic signal indicator on the frame."""
    x, y = 20, 20
    
    # Signal box
    cv2.rectangle(frame, (x, y), (x + 200, y + 100), (0, 0, 0), -1)
    cv2.rectangle(frame, (x, y), (x + 200, y + 100), (255, 255, 255), 2)
    
    # Phase indicator
    phase_name = PHASE_NAMES[current_phase]
    cv2.putText(frame, f"Signal: {phase_name}",
                (x + 10, y + 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    # Queue info
    for i, (dir_name, count) in enumerate(queue_lengths.items()):
        color = (0, 255, 0) if (
            (current_phase == 0 and dir_name == "DIR_A") or
            (current_phase == 1 and dir_name == "DIR_B")
        ) else (0, 0, 255)
        cv2.putText(frame, f"{dir_name}: {count} vehicles",
                    (x + 10, y + 50 + i * 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
    
    return frame


def run_inference(args):
    """Main inference loop: video → YOLO → grid → RL → decisions."""
    print("=" * 60)
    print("  RL Traffic Signal Control - Live Inference")
    print("=" * 60)
    
    # 1. Load YOLO model
    try:
        from ultralytics import YOLO
        yolo_model = YOLO(args.yolo_model)
        print(f"\n  [OK] YOLO model loaded: {args.yolo_model}")
    except Exception as e:
        print(f"\n  [ERR] Failed to load YOLO model: {e}")
        return
    
    # 2. Load RL agent
    agent = DQNAgent(device=args.device)
    if os.path.exists(args.rl_model):
        agent.load(args.rl_model)
        print(f"  [OK] RL model loaded: {args.rl_model}")
    else:
        print(f"  [WARN] No RL model found at {args.rl_model}")
        print(f"     Running with random policy (train first with train_rl.py)")
    
    # 3. Build homography
    M = build_homography()
    print(f"  [OK] Homography matrix computed")
    
    # 4. Open video
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(f"  [ERR] Cannot open video: {args.video}")
        return
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"  [OK] Video opened: {args.video} ({total_frames} frames, {fps:.1f} FPS)")
    
    # 5. Initialize decision logger
    logger = DecisionLogger(verbose=args.verbose)
    
    # Signal state
    current_phase = 0
    phase_timer = 0
    frame_count = 0
    decision_interval = int(fps * 2)  # Make RL decision every 2 seconds
    
    print(f"\n  [START] Starting inference (decision every {decision_interval} frames)...")
    print(f"     Press 'q' to quit\n")
    
    device = 'cpu' if not torch.cuda.is_available() else 0
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        
        # Run YOLO detection
        results = yolo_model.track(frame, persist=True, device=device, conf=0.5, verbose=False)
        
        # Extract ground points from detections
        ground_points = []
        if results[0].boxes is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            for box in boxes:
                cx = (box[0] + box[2]) / 2
                cy = box[3]  # Bottom center = ground point
                ground_points.append((cx, cy))
            
            # Draw YOLO boxes on frame
            for box in boxes:
                cv2.rectangle(frame,
                              (int(box[0]), int(box[1])),
                              (int(box[2]), int(box[3])),
                              (0, 255, 0), 2)
                # Ground point
                cx, cy = int((box[0] + box[2]) / 2), int(box[3])
                cv2.circle(frame, (cx, cy), 4, (0, 0, 255), -1)
        
        # Build occupancy grid
        presence, wait = build_occupancy_grid(ground_points, M)
        queue_lengths = count_queue_per_direction(presence)
        
        # Make RL decision at intervals
        if frame_count % decision_interval == 0:
            prev_phase_name = PHASE_NAMES[current_phase]
            
            # Build state vector
            state = build_state_vector(
                presence, wait, current_phase, phase_timer, queue_lengths
            )
            
            # Get Q-values and action
            q_values = agent.get_q_values(state)
            action = int(np.argmax(q_values))
            
            # Apply action
            if action != current_phase:
                current_phase = action
                phase_timer = 0
            else:
                phase_timer += 1
            
            # Log decision
            logger.log_decision(
                step=frame_count,
                prev_phase=prev_phase_name,
                new_phase=PHASE_NAMES[current_phase],
                action=action,
                q_values=q_values,
                epsilon=agent.epsilon,
                queue_lengths=queue_lengths,
                total_queue=sum(queue_lengths.values()),
                grid_snapshot=presence.astype(np.int32),
                was_random=False,
            )
        
        # Draw overlays
        frame = draw_grid_overlay(frame, presence, current_phase)
        frame = draw_signal_indicator(frame, current_phase, queue_lengths)
        
        # FPS counter
        cv2.putText(frame, f"Frame: {frame_count}/{total_frames}",
                    (20, frame.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        cv2.imshow("RL Traffic Signal Control", frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    
    # Save decision log
    logger.save()
    
    # Print statistics
    stats = logger.get_statistics()
    print(f"\n  [STATS] Inference Statistics:")
    print(f"     Total frames:    {frame_count}")
    print(f"     Total decisions: {stats.get('total_decisions', 0)}")
    print(f"     Phase switches:  {stats.get('phase_switches', 0)}")
    print(f"     Avg queue:       {stats.get('avg_queue_at_decision', 0):.1f}")
    print(f"     Phase dist:      {stats.get('phase_distribution', {})}")


def parse_args():
    parser = argparse.ArgumentParser(description="RL Traffic Signal Inference")
    parser.add_argument("--video", type=str, default=VIDEO_PATH,
                        help="Path to traffic video")
    parser.add_argument("--yolo-model", type=str, default=YOLO_MODEL_PATH,
                        help="Path to YOLO model weights")
    parser.add_argument("--rl-model", type=str,
                        default=os.path.join(MODEL_SAVE_DIR, "dqn_best.pt"),
                        help="Path to trained RL checkpoint")
    parser.add_argument("--device", type=str, default=None,
                        help="Device: 'cuda' or 'cpu'")
    parser.add_argument("--verbose", action="store_true", default=True,
                        help="Print decisions to console")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_inference(args)
