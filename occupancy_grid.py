"""
Updated occupancy grid module.

Fully wired pipeline: YOLO detection → homography transform → 20x10 grid.
This is the bridge between the perception layer and the RL state representation.

Usage:
    # As a module
    from occupancy_grid import OccupancyGridBuilder
    builder = OccupancyGridBuilder(homography_matrix=M)
    grid = builder.from_detections(results)
    
    # As a standalone test
    python occupancy_grid.py
"""

import cv2
import numpy as np
from config import (
    GRID_ROWS, GRID_COLS, BEV_WIDTH, BEV_HEIGHT,
    HOMOGRAPHY_SRC, HOMOGRAPHY_DST,
    INTERSECTION_ROWS,
)


class OccupancyGridBuilder:
    """Converts YOLO detections into a 20x10 occupancy grid via homography.
    
    Pipeline:
    1. Extract ground points (bottom-center) from YOLO bounding boxes
    2. Transform points using homography (perspective → BEV)
    3. Map BEV coordinates to grid cells
    4. Return binary occupancy matrix
    
    The resulting grid is the compact, non-overlapping state representation
    used by the RL agent for traffic signal control.
    """
    
    def __init__(self, homography_matrix=None):
        """Initialize the grid builder.
        
        Args:
            homography_matrix: Pre-computed 3x3 homography matrix.
                               If None, computed from default calibration points.
        """
        if homography_matrix is not None:
            self.M = homography_matrix
        else:
            self.M, _ = cv2.findHomography(
                HOMOGRAPHY_SRC, HOMOGRAPHY_DST, cv2.RANSAC, 5.0
            )
        
        self.cell_w = BEV_WIDTH / GRID_COLS
        self.cell_h = BEV_HEIGHT / GRID_ROWS
    
    def transform_point(self, video_x, video_y):
        """Transform a video coordinate to BEV coordinate.
        
        Args:
            video_x, video_y: Pixel coordinates in the original video frame.
            
        Returns:
            (bev_x, bev_y): Coordinates in the bird's-eye-view space.
        """
        point = np.array([[[video_x, video_y]]], dtype=np.float32)
        transformed = cv2.perspectiveTransform(point, self.M)
        return float(transformed[0][0][0]), float(transformed[0][0][1])
    
    def bev_to_grid(self, bev_x, bev_y):
        """Convert BEV coordinates to grid cell indices.
        
        Args:
            bev_x, bev_y: Coordinates in BEV space.
            
        Returns:
            (row, col): Grid cell indices, or None if out of bounds.
        """
        col = int(bev_x / self.cell_w)
        row = int(bev_y / self.cell_h)
        
        if 0 <= col < GRID_COLS and 0 <= row < GRID_ROWS:
            return row, col
        return None
    
    def from_detections(self, yolo_results):
        """Build occupancy grid from YOLO tracking results.
        
        Args:
            yolo_results: Ultralytics YOLO results object.
            
        Returns:
            grid:          Binary occupancy matrix (GRID_ROWS x GRID_COLS).
            ground_points: List of (video_x, video_y, bev_x, bev_y, row, col) tuples.
        """
        grid = np.zeros((GRID_ROWS, GRID_COLS), dtype=np.int32)
        ground_points = []
        
        for r in yolo_results:
            if r.boxes is None:
                continue
            
            boxes = r.boxes.xyxy.cpu().numpy()
            ids = r.boxes.id.cpu().numpy() if r.boxes.id is not None else range(len(boxes))
            
            for i, box in enumerate(boxes):
                x1, y1, x2, y2 = box
                
                # Ground point: bottom-center of bounding box
                cx = (x1 + x2) / 2
                cy = y2  # Bottom edge = where the vehicle touches the ground
                
                # Transform to BEV
                bev_x, bev_y = self.transform_point(cx, cy)
                
                # Map to grid cell
                cell = self.bev_to_grid(bev_x, bev_y)
                if cell is not None:
                    row, col = cell
                    grid[row, col] = 1
                    
                    obj_id = int(ids[i]) if hasattr(ids, '__getitem__') else i
                    ground_points.append((cx, cy, bev_x, bev_y, row, col, obj_id))
        
        return grid, ground_points
    
    def from_ground_points(self, points_list):
        """Build occupancy grid from a list of (x, y) ground points.
        
        Args:
            points_list: List of (video_x, video_y) tuples.
            
        Returns:
            Binary occupancy matrix (GRID_ROWS x GRID_COLS).
        """
        grid = np.zeros((GRID_ROWS, GRID_COLS), dtype=np.int32)
        
        for cx, cy in points_list:
            bev_x, bev_y = self.transform_point(cx, cy)
            cell = self.bev_to_grid(bev_x, bev_y)
            if cell is not None:
                row, col = cell
                grid[row, col] = 1
        
        return grid
    
    def visualize_grid(self, grid, cell_size=30, show_intersection=True):
        """Create a visual image of the occupancy grid.
        
        Args:
            grid:              Occupancy matrix to visualize.
            cell_size:         Size of each cell in pixels.
            show_intersection: Highlight the intersection zone.
            
        Returns:
            BGR image of the grid visualization.
        """
        img_h = GRID_ROWS * cell_size
        img_w = GRID_COLS * cell_size
        img = np.zeros((img_h, img_w, 3), dtype=np.uint8) + 30  # Dark gray bg
        
        intersection_start, intersection_end = INTERSECTION_ROWS
        
        for r in range(GRID_ROWS):
            for c in range(GRID_COLS):
                x1, y1 = c * cell_size, r * cell_size
                x2, y2 = x1 + cell_size, y1 + cell_size
                
                if grid[r, c] > 0:
                    # Vehicle — green if top half (DIR_A), orange if bottom (DIR_B)
                    color = (0, 200, 80) if r < 10 else (0, 140, 255)
                    cv2.rectangle(img, (x1+2, y1+2), (x2-2, y2-2), color, -1)
                elif show_intersection and intersection_start <= r <= intersection_end:
                    # Intersection zone — dark highlight
                    cv2.rectangle(img, (x1+1, y1+1), (x2-1, y2-1), (60, 60, 80), -1)
                
                # Grid lines
                cv2.rectangle(img, (x1, y1), (x2, y2), (50, 50, 50), 1)
        
        # Add labels
        cv2.putText(img, "DIR_A", (5, 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 200, 80), 1)
        cv2.putText(img, "DIR_B", (5, img_h - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 140, 255), 1)
        
        return img
    
    def print_grid(self, grid):
        """Print the grid as ASCII text for debugging."""
        intersection_start, intersection_end = INTERSECTION_ROWS
        
        print(f"{'-' * (GRID_COLS * 3 + 2)}")
        for r in range(GRID_ROWS):
            chars = []
            for c in range(GRID_COLS):
                if grid[r, c] > 0:
                    chars.append(" X ")
                elif intersection_start <= r <= intersection_end:
                    chars.append(" # ")
                else:
                    chars.append(" . ")
            print(f"|{''.join(chars)}| {r:>2d}")
        print(f"{'-' * (GRID_COLS * 3 + 2)}")


# --- STANDALONE TEST ---
if __name__ == "__main__":
    import torch
    from ultralytics import YOLO
    
    # Load model
    model_path = "runs/detect/vehicle_model_v114/weights/best.pt"
    print(f"Loading YOLO model: {model_path}")
    model = YOLO(model_path)
    
    # Initialize grid builder
    builder = OccupancyGridBuilder()
    
    # Open video
    cap = cv2.VideoCapture("TRAFFIC_TEST.mp4")
    device = 'cpu' if not torch.cuda.is_available() else 0
    
    print("Running occupancy grid test... Press 'q' to quit.")
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        # Run YOLO
        results = model.track(frame, persist=True, device=device, conf=0.5, verbose=False)
        
        # Build grid
        grid, points = builder.from_detections(results)
        
        # Visualize
        grid_img = builder.visualize_grid(grid, cell_size=30)
        
        # Draw ground points on original frame
        for cx, cy, bev_x, bev_y, row, col, obj_id in points:
            cv2.circle(frame, (int(cx), int(cy)), 5, (0, 0, 255), -1)
            cv2.putText(frame, f"({row},{col})", (int(cx)+8, int(cy)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 0), 1)
        
        # Show both views
        cv2.imshow("Original + Detections", frame)
        cv2.imshow("Occupancy Grid (20x10)", grid_img)
        
        # Print grid every 30 frames
        if int(cap.get(cv2.CAP_PROP_POS_FRAMES)) % 30 == 0:
            builder.print_grid(grid)
            print(f"  Vehicles detected: {len(points)}")
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()