"""
Gymnasium-compatible traffic simulation environment.

This environment simulates traffic flow on a 2-way curved road intersection
using a 20x10 occupancy grid. Vehicles spawn at grid edges, travel through
the intersection, and exit. The RL agent controls the signal phase to
minimize total waiting time and maximize throughput.

State:  Multi-channel 20x10 grid + intersection features (dim=405)
Action: Discrete(2) — select which direction gets green
Reward: Queue penalty + throughput bonus + waiting time penalty + switch penalty
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import random

from config import (
    GRID_ROWS, GRID_COLS, NUM_STATE_CHANNELS, EXTRA_STATE_DIM,
    STATE_DIM, ACTION_DIM, EPISODE_LENGTH, MAX_VEHICLES,
    DEFAULT_SPAWN_RATE, APPROACH_ZONES, INTERSECTION_ROWS,
    REWARD_QUEUE_WEIGHT, REWARD_THROUGHPUT_WEIGHT,
    REWARD_WAIT_WEIGHT, REWARD_SWITCH_PENALTY,
    REWARD_EMERGENCY_PENALTY, QUEUE_EMERGENCY_THRESHOLD,
)
from simulation.vehicle import Vehicle
from simulation.intersection import Intersection


class TrafficEnv(gym.Env):
    """Custom Gymnasium environment for grid-based traffic simulation.
    
    Simulates a 2-direction intersection on a 20x10 grid.
    The RL agent selects signal phases to optimize traffic flow.
    
    Key properties:
    - Compact state: flattened multi-channel grid + intersection features
    - Non-overlapping vehicles: each cell holds at most 1 vehicle
    - Explainable: state is a human-readable grid you can print
    """
    
    metadata = {"render_modes": ["human", "ansi"]}
    
    def __init__(
        self,
        spawn_rate: float = DEFAULT_SPAWN_RATE,
        episode_length: int = EPISODE_LENGTH,
        render_mode: str = None,
        random_seed: int = None,
    ):
        """Initialize the traffic environment.
        
        Args:
            spawn_rate:     Probability of spawning a vehicle per direction per step.
            episode_length: Maximum steps per episode.
            render_mode:    "human" for visual output, "ansi" for text grid.
            random_seed:    Optional seed for reproducibility.
        """
        super().__init__()
        
        self.spawn_rate = spawn_rate
        self.episode_length = episode_length
        self.render_mode = render_mode
        
        if random_seed is not None:
            random.seed(random_seed)
            np.random.seed(random_seed)
        
        # Gymnasium spaces
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(STATE_DIM,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(ACTION_DIM)
        
        # Internal state
        self.grid = np.zeros((GRID_ROWS, GRID_COLS), dtype=np.int32)
        self.wait_grid = np.zeros((GRID_ROWS, GRID_COLS), dtype=np.float32)
        self.vehicles = {}          # id -> Vehicle
        self.intersection = Intersection()
        self.step_count = 0
        self.next_vehicle_id = 1
        
        # Metrics for logging
        self.episode_reward = 0.0
        self.episode_throughput = 0
        self.episode_total_wait = 0
    
    def reset(self, seed=None, options=None):
        """Reset the environment for a new episode.
        
        Returns:
            observation: Initial state vector.
            info:        Empty dict (Gymnasium convention).
        """
        super().reset(seed=seed)
        
        self.grid = np.zeros((GRID_ROWS, GRID_COLS), dtype=np.int32)
        self.wait_grid = np.zeros((GRID_ROWS, GRID_COLS), dtype=np.float32)
        self.vehicles = {}
        self.intersection.reset()
        self.step_count = 0
        self.next_vehicle_id = 1
        self.episode_reward = 0.0
        self.episode_throughput = 0
        self.episode_total_wait = 0
        
        # Spawn some initial vehicles
        for _ in range(5):
            self._spawn_vehicles()
        
        return self._get_observation(), {}
    
    def step(self, action: int):
        """Execute one simulation step.
        
        Args:
            action: Signal phase to activate (0 = DIR_A green, 1 = DIR_B green).
            
        Returns:
            observation: New state vector after the step.
            reward:      Scalar reward for this step.
            terminated:  Whether the episode ended (always False, use truncated).
            truncated:   Whether the episode hit the max step limit.
            info:        Dict with metrics for logging.
        """
        prev_phase = self.intersection.current_phase
        
        # 1. Apply RL action to the intersection controller
        self.intersection.apply_action(action)
        
        # 2. Move vehicles
        exited = self._move_vehicles()
        
        # 3. Spawn new vehicles
        self._spawn_vehicles()
        
        # 4. Update intersection state
        self.intersection.tick()
        self.intersection.update_queues(
            list(self.vehicles.values()), self.grid
        )
        
        # 5. Update waiting time grid
        self._update_wait_grid()
        
        # 6. Calculate reward
        reward = self._calculate_reward(
            exited=exited,
            phase_switched=(action != prev_phase and self.intersection.can_switch()),
        )
        
        # 7. Advance step counter
        self.step_count += 1
        self.episode_reward += reward
        self.episode_throughput += exited
        self.episode_total_wait += self.intersection.get_total_waiting_time(
            list(self.vehicles.values())
        )
        
        # 8. Check termination
        terminated = False
        truncated = self.step_count >= self.episode_length
        
        # 9. Build info dict
        info = {
            "step": self.step_count,
            "throughput": exited,
            "total_throughput": self.episode_throughput,
            "queue_lengths": self.intersection.get_queue_lengths(),
            "total_queue": self.intersection.get_total_queue(),
            "phase": self.intersection.current_phase_name,
            "phase_switches": self.intersection.phase_switches,
            "num_vehicles": len([v for v in self.vehicles.values() if v.active]),
        }
        
        return self._get_observation(), reward, terminated, truncated, info
    
    def _get_observation(self) -> np.ndarray:
        """Build the full state vector from grid + intersection features.
        
        Returns:
            Flattened array of shape (STATE_DIM,):
            - Channel 0: vehicle presence (binary), flattened (200 values)
            - Channel 1: normalized waiting times, flattened (200 values)
            - Intersection features (5 values)
            Total = 405
        """
        # Channel 0: binary vehicle presence
        presence = (self.grid > 0).astype(np.float32).flatten()
        
        # Channel 1: normalized waiting time (cap at 20 steps)
        wait_norm = np.clip(self.wait_grid / 20.0, 0.0, 1.0).flatten()
        
        # Intersection features
        intersection_features = self.intersection.get_state_features()
        
        return np.concatenate([presence, wait_norm, intersection_features])
    
    def _move_vehicles(self) -> int:
        """Move all active vehicles. Returns count of vehicles that exited."""
        exited_count = 0
        green_dirs = self.intersection.green_directions
        
        # Sort vehicles by their distance to the intersection (closest first)
        # This prevents vehicles further back from "jumping" over stopped ones
        active_vehicles = [v for v in self.vehicles.values() if v.active]
        
        # Process vehicles closest to intersection first
        intersection_mid = (INTERSECTION_ROWS[0] + INTERSECTION_ROWS[1]) / 2
        active_vehicles.sort(
            key=lambda v: abs(v.row - intersection_mid)
        )
        
        for vehicle in active_vehicles:
            if vehicle.can_move(self.grid, green_dirs):
                result = vehicle.move(self.grid)
                if result == "exited":
                    exited_count += 1
                    self.intersection.record_exit()
            else:
                vehicle.wait()
        
        # Clean up exited vehicles
        self.vehicles = {
            vid: v for vid, v in self.vehicles.items() if v.active
        }
        
        return exited_count
    
    def _spawn_vehicles(self):
        """Attempt to spawn new vehicles at grid edges."""
        if len(self.vehicles) >= MAX_VEHICLES:
            return
        
        for approach_name, zone in APPROACH_ZONES.items():
            if random.random() < self.spawn_rate:
                vehicle = Vehicle.spawn(
                    vehicle_id=self.next_vehicle_id,
                    approach=approach_name,
                    grid=self.grid,
                    config_zones=zone,
                )
                if vehicle is not None:
                    self.vehicles[vehicle.id] = vehicle
                    self.next_vehicle_id += 1
    
    def _update_wait_grid(self):
        """Update the waiting time grid from current vehicle states."""
        self.wait_grid = np.zeros((GRID_ROWS, GRID_COLS), dtype=np.float32)
        for v in self.vehicles.values():
            if v.active and v.waiting_time > 0:
                self.wait_grid[v.row, v.col] = v.waiting_time
    
    def _calculate_reward(self, exited: int, phase_switched: bool) -> float:
        """Calculate the reward signal for this step.
        
        Reward components:
        1. Queue penalty: penalize each queued vehicle
        2. Throughput bonus: reward each vehicle that exited
        3. Waiting time penalty: penalize cumulative delay
        4. Switch penalty: discourage excessive phase switching
        5. Emergency penalty: extra penalty if any queue is dangerously long
        
        Args:
            exited:         Number of vehicles that exited this step.
            phase_switched: Whether the agent switched the phase this step.
            
        Returns:
            Scalar reward value.
        """
        queue_lengths = self.intersection.get_queue_lengths()
        total_queue = sum(queue_lengths.values())
        total_wait = self.intersection.get_total_waiting_time(
            list(self.vehicles.values())
        )
        
        reward = 0.0
        
        # 1. Queue penalty
        reward += REWARD_QUEUE_WEIGHT * total_queue
        
        # 2. Throughput bonus
        reward += REWARD_THROUGHPUT_WEIGHT * exited
        
        # 3. Waiting time penalty
        reward += REWARD_WAIT_WEIGHT * total_wait
        
        # 4. Switch penalty
        if phase_switched:
            reward += REWARD_SWITCH_PENALTY
        
        # 5. Emergency penalty (any direction has a very long queue)
        for q in queue_lengths.values():
            if q >= QUEUE_EMERGENCY_THRESHOLD:
                reward += REWARD_EMERGENCY_PENALTY
        
        return reward
    
    def render(self):
        """Render the current state.
        
        In 'ansi' mode, prints the grid as text with symbols:
            .  = empty cell
            ▼  = vehicle moving down (DIR_A)
            ▲  = vehicle moving up (DIR_B)
            ██ = intersection zone
        """
        if self.render_mode == "ansi":
            return self._render_ansi()
        elif self.render_mode == "human":
            self._render_human()
    
    def _render_ansi(self) -> str:
        """Render grid as ASCII text."""
        intersection_start, intersection_end = INTERSECTION_ROWS
        lines = []
        lines.append(f"Step: {self.step_count}  Phase: {self.intersection.current_phase_name}")
        lines.append(f"Queue: {self.intersection.get_queue_lengths()}")
        lines.append(f"Throughput: {self.episode_throughput}")
        lines.append("-" * (GRID_COLS * 3 + 2))
        
        for r in range(GRID_ROWS):
            row_chars = []
            for c in range(GRID_COLS):
                if self.grid[r, c] > 0:
                    # Find the vehicle to determine direction
                    vid = self.grid[r, c]
                    if vid in self.vehicles:
                        v = self.vehicles[vid]
                        row_chars.append(" v " if v.direction == 1 else " ^ ")
                    else:
                        row_chars.append(" ? ")
                elif intersection_start <= r <= intersection_end:
                    row_chars.append(" # ")  # Intersection zone
                else:
                    row_chars.append(" . ")  # Empty
            
            line = f"|{''.join(row_chars)}|"
            lines.append(line)
        
        lines.append("-" * (GRID_COLS * 3 + 2))
        output = "\n".join(lines)
        print(output)
        return output
    
    def _render_human(self):
        """Render grid visually using OpenCV (optional)."""
        try:
            import cv2
            cell_px = 30
            img_h = GRID_ROWS * cell_px
            img_w = GRID_COLS * cell_px
            img = np.zeros((img_h, img_w, 3), dtype=np.uint8)
            
            intersection_start, intersection_end = INTERSECTION_ROWS
            
            for r in range(GRID_ROWS):
                for c in range(GRID_COLS):
                    x1, y1 = c * cell_px, r * cell_px
                    x2, y2 = x1 + cell_px, y1 + cell_px
                    
                    if self.grid[r, c] > 0:
                        vid = self.grid[r, c]
                        if vid in self.vehicles:
                            v = self.vehicles[vid]
                            color = (0, 200, 0) if v.approach == "DIR_A" else (200, 100, 0)
                            if v.waiting_time > 0:
                                color = (0, 0, 200)  # Red if waiting
                        else:
                            color = (128, 128, 128)
                        cv2.rectangle(img, (x1+1, y1+1), (x2-1, y2-1), color, -1)
                    elif intersection_start <= r <= intersection_end:
                        # Intersection zone
                        phase_color = (
                            (0, 100, 0) if "DIR_A" in self.intersection.green_directions
                            else (0, 0, 100)
                        )
                        cv2.rectangle(img, (x1, y1), (x2, y2), phase_color, -1)
                    
                    # Grid lines
                    cv2.rectangle(img, (x1, y1), (x2, y2), (40, 40, 40), 1)
            
            # Add text overlay
            info = f"Step:{self.step_count} Phase:{self.intersection.current_phase_name}"
            cv2.putText(img, info, (5, img_h - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            
            cv2.imshow("Traffic Simulation", img)
            cv2.waitKey(1)
        except ImportError:
            # Fall back to ANSI if cv2 not available
            self._render_ansi()
    
    def get_grid_snapshot(self) -> np.ndarray:
        """Return a copy of the current occupancy grid (for logging)."""
        return (self.grid > 0).astype(np.int32).copy()
    
    def close(self):
        """Clean up resources."""
        try:
            import cv2
            cv2.destroyAllWindows()
        except ImportError:
            pass
