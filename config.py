"""
Central configuration for the RL Traffic Light Control System.

This system uses a compact 20x10 occupancy grid as the RL state representation.
The intersection is a curved 2-way road with 2 signal phases.
"""

import numpy as np

# =============================================================================
# GRID & BEV (Bird's Eye View) SETTINGS
# =============================================================================
GRID_ROWS = 20          # Number of rows in the occupancy grid
GRID_COLS = 10          # Number of columns in the occupancy grid
BEV_WIDTH = 500         # BEV image width in pixels
BEV_HEIGHT = 1000       # BEV image height in pixels

# Cell dimensions (derived)
CELL_WIDTH = BEV_WIDTH / GRID_COLS    # 50 px per cell
CELL_HEIGHT = BEV_HEIGHT / GRID_ROWS  # 50 px per cell

# =============================================================================
# HOMOGRAPHY CALIBRATION POINTS (from forming_matrix.py)
# =============================================================================
HOMOGRAPHY_SRC = np.array([
    (526, 6), (480, 274), (338, 497), (52, 822), (1532, 790),
    (1526, 396), (1200, 526), (975, 227), (785, 71), (695, 8)
], dtype=np.float32)

HOMOGRAPHY_DST = np.array([
    [0, 0], [0, 250], [0, 500], [0, 1000],
    [500, 1000], [500, 500], [500, 250],
    [500, 0], [250, 0], [100, 0]
], dtype=np.float32)

# =============================================================================
# INTERSECTION LAYOUT — 2-Way Curved Road
# =============================================================================
# Direction A: vehicles approaching from grid rows 0..9  (top half)
# Direction B: vehicles approaching from grid rows 10..19 (bottom half)
NUM_PHASES = 2
PHASE_NAMES = ["DIR_A_GREEN", "DIR_B_GREEN"]

# Grid regions for each approach direction
# Each direction is defined by the grid rows it occupies
APPROACH_ZONES = {
    "DIR_A": {
        "rows": (0, 9),      # rows 0-9 (top half of grid)
        "spawn_row": 0,      # vehicles enter at row 0
        "exit_row": 19,      # vehicles exit toward row 19
        "direction": 1,      # +1 = moving down
    },
    "DIR_B": {
        "rows": (10, 19),    # rows 10-19 (bottom half of grid)
        "spawn_row": 19,     # vehicles enter at row 19
        "exit_row": 0,       # vehicles exit toward row 0
        "direction": -1,     # -1 = moving up
    },
}

# The intersection zone (where conflicts happen) — middle rows
INTERSECTION_ROWS = (8, 11)  # rows 8-11 are the conflict zone

# =============================================================================
# SIGNAL TIMING CONSTRAINTS
# =============================================================================
MIN_GREEN_TIME = 5          # Minimum green duration (simulation steps)
YELLOW_DURATION = 2         # Yellow phase duration (simulation steps)
MAX_GREEN_TIME = 30         # Maximum green duration before forced switch

# =============================================================================
# SIMULATION SETTINGS
# =============================================================================
EPISODE_LENGTH = 500        # Steps per episode (~5 min of traffic)
VEHICLE_SPEED = 1           # Cells per step (when moving)
MAX_VEHICLES = 40           # Max simultaneous vehicles in grid

# Vehicle spawn rates (probability per step per lane)
SPAWN_RATE_LOW = 0.05       # Low traffic
SPAWN_RATE_MEDIUM = 0.10    # Medium traffic
SPAWN_RATE_HIGH = 0.20      # High traffic (rush hour)
DEFAULT_SPAWN_RATE = SPAWN_RATE_MEDIUM

# =============================================================================
# RL HYPERPARAMETERS
# =============================================================================
LEARNING_RATE = 1e-3
GAMMA = 0.99                # Discount factor
EPSILON_START = 1.0         # Initial exploration rate
EPSILON_END = 0.01          # Final exploration rate
EPSILON_DECAY = 50000       # Steps over which epsilon decays
BATCH_SIZE = 64
REPLAY_BUFFER_SIZE = 50000
TARGET_UPDATE_TAU = 0.005   # Soft update coefficient
HIDDEN_DIM_1 = 128          # First hidden layer size
HIDDEN_DIM_2 = 64           # Second hidden layer size

# Training
NUM_EPISODES = 2000         # Total training episodes
SAVE_INTERVAL = 100         # Save checkpoint every N episodes
LOG_INTERVAL = 10           # Print metrics every N episodes

# =============================================================================
# STATE REPRESENTATION
# =============================================================================
# State channels in the occupancy grid:
#   Channel 0: Vehicle presence (0 or 1)
#   Channel 1: Normalized waiting time per cell (0.0 - 1.0)
NUM_STATE_CHANNELS = 2

# Additional state features appended to flattened grid:
# - Current phase (one-hot, size NUM_PHASES)
# - Time in current phase (normalized, size 1)
# - Queue lengths per direction (size NUM_PHASES)
EXTRA_STATE_DIM = NUM_PHASES + 1 + NUM_PHASES  # = 2 + 1 + 2 = 5

# Total state dimension = GRID_ROWS * GRID_COLS * NUM_STATE_CHANNELS + EXTRA_STATE_DIM
STATE_DIM = GRID_ROWS * GRID_COLS * NUM_STATE_CHANNELS + EXTRA_STATE_DIM  # = 405
ACTION_DIM = NUM_PHASES  # = 2

# =============================================================================
# REWARD FUNCTION WEIGHTS
# =============================================================================
REWARD_QUEUE_WEIGHT = -0.25       # Penalty per queued vehicle
REWARD_THROUGHPUT_WEIGHT = 1.0    # Reward per vehicle that exits
REWARD_WAIT_WEIGHT = -0.01        # Penalty per unit waiting time
REWARD_SWITCH_PENALTY = -2.0      # Penalty for switching phases
REWARD_EMERGENCY_PENALTY = -5.0   # Penalty if queue exceeds threshold
QUEUE_EMERGENCY_THRESHOLD = 8     # Queue length trigger for emergency

# =============================================================================
# PATHS
# =============================================================================
MODEL_SAVE_DIR = "rl_checkpoints"
TRAINING_LOG_PATH = "training_metrics.csv"
YOLO_MODEL_PATH = "runs/detect/vehicle_model_v114/weights/best.pt"
VIDEO_PATH = "TRAFFIC_TEST.mp4"
