"""
Vehicle model for the grid-based traffic simulation.

Each vehicle occupies exactly one cell in the 20x10 grid,
moves at a configurable speed (cells/step), and tracks its own waiting time.
"""

import random
from dataclasses import dataclass, field


@dataclass
class Vehicle:
    """A single vehicle in the traffic grid simulation.
    
    Attributes:
        id:          Unique identifier for this vehicle.
        row:         Current row position in the grid (0 = top, 19 = bottom).
        col:         Current column position in the grid (0 = left, 9 = right).
        direction:   Movement direction: +1 = moving down (Dir A), -1 = moving up (Dir B).
        approach:    Which approach the vehicle belongs to: "DIR_A" or "DIR_B".
        speed:       Movement speed in cells per step (default 1).
        waiting_time: Number of steps this vehicle has been stopped (queued).
        total_wait:  Cumulative waiting time since entering the grid.
        active:      Whether the vehicle is still in the simulation.
        turn:        Turn intention: "straight", "left", "right" (for future use).
    """
    id: int
    row: int
    col: int
    direction: int            # +1 = downward, -1 = upward
    approach: str             # "DIR_A" or "DIR_B"
    speed: int = 1
    waiting_time: int = 0     # Current consecutive wait
    total_wait: int = 0       # Cumulative wait over lifetime
    active: bool = True
    turn: str = "straight"

    def can_move(self, grid, green_directions: set) -> bool:
        """Check if this vehicle can advance one cell.
        
        A vehicle can move if:
        1. Its direction has a green light (or it's not in the intersection zone)
        2. The next cell is empty
        3. It hasn't left the grid
        
        Args:
            grid:             Current 2D occupancy grid (GRID_ROWS x GRID_COLS).
            green_directions: Set of approach names that currently have green.
            
        Returns:
            True if the vehicle can move forward.
        """
        next_row = self.row + self.direction * self.speed
        
        # Check grid bounds
        if next_row < 0 or next_row >= grid.shape[0]:
            return True  # Will exit the grid — allowed
        
        # Check if next cell is occupied
        if grid[next_row, self.col] != 0:
            return False
        
        # Check signal: if vehicle is approaching the intersection zone,
        # it must have a green light to enter
        from config import INTERSECTION_ROWS
        intersection_start, intersection_end = INTERSECTION_ROWS
        
        # Vehicle is about to enter the intersection
        entering_intersection = False
        if self.direction == 1:  # Moving down (DIR_A)
            entering_intersection = (
                self.row < intersection_start and next_row >= intersection_start
            )
        else:  # Moving up (DIR_B)
            entering_intersection = (
                self.row > intersection_end and next_row <= intersection_end
            )
        
        if entering_intersection and self.approach not in green_directions:
            return False  # Red light — must stop
        
        return True

    def move(self, grid) -> str:
        """Move the vehicle one step in its direction.
        
        Args:
            grid: Current 2D occupancy grid (modified in-place).
            
        Returns:
            "moved"  — vehicle advanced one cell
            "exited" — vehicle left the grid (throughput +1)
        """
        # Clear current position
        grid[self.row, self.col] = 0
        
        next_row = self.row + self.direction * self.speed
        
        # Check if vehicle exits the grid
        if next_row < 0 or next_row >= grid.shape[0]:
            self.active = False
            return "exited"
        
        # Move to next cell
        self.row = next_row
        grid[self.row, self.col] = self.id
        self.waiting_time = 0  # Reset consecutive wait
        return "moved"

    def wait(self):
        """Increment waiting counters (vehicle is stopped)."""
        self.waiting_time += 1
        self.total_wait += 1

    @staticmethod
    def spawn(vehicle_id: int, approach: str, grid, config_zones: dict) -> "Vehicle":
        """Attempt to spawn a new vehicle at the edge of the grid.
        
        Args:
            vehicle_id:   Unique ID for the new vehicle.
            approach:     "DIR_A" or "DIR_B".
            grid:         Current occupancy grid.
            config_zones: APPROACH_ZONES config dict for the approach.
            
        Returns:
            A new Vehicle if a spawn cell is available, else None.
        """
        spawn_row = config_zones["spawn_row"]
        direction = config_zones["direction"]
        
        # Find available columns at the spawn row
        available_cols = [
            c for c in range(grid.shape[1]) if grid[spawn_row, c] == 0
        ]
        
        if not available_cols:
            return None  # No room to spawn
        
        col = random.choice(available_cols)
        vehicle = Vehicle(
            id=vehicle_id,
            row=spawn_row,
            col=col,
            direction=direction,
            approach=approach,
        )
        grid[spawn_row, col] = vehicle_id
        return vehicle
