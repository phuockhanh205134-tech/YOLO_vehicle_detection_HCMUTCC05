"""
Intersection controller for the traffic simulation.

Manages signal phases, timing constraints, and queue tracking
for a 2-way curved road intersection.
"""

import numpy as np
from config import (
    NUM_PHASES, PHASE_NAMES, APPROACH_ZONES,
    INTERSECTION_ROWS, MIN_GREEN_TIME, YELLOW_DURATION,
    MAX_GREEN_TIME, GRID_ROWS, GRID_COLS,
)


class Intersection:
    """Traffic signal controller for a 2-direction intersection.
    
    Manages:
    - Current signal phase (which direction has green)
    - Phase timing constraints (min/max green, yellow transitions)
    - Queue length tracking per approach
    - Throughput counting
    """
    
    def __init__(self):
        self.current_phase = 0            # Index into PHASE_NAMES
        self.phase_timer = 0              # Steps in current phase
        self.yellow_active = False        # Whether yellow transition is active
        self.yellow_timer = 0             # Steps remaining in yellow
        self.total_throughput = 0         # Vehicles that exited this episode
        self.step_throughput = 0          # Vehicles that exited this step
        self.phase_switches = 0           # Number of phase switches this episode
        self._queue_lengths = {name: 0 for name in APPROACH_ZONES}
        
    def reset(self):
        """Reset the intersection to initial state."""
        self.current_phase = 0
        self.phase_timer = 0
        self.yellow_active = False
        self.yellow_timer = 0
        self.total_throughput = 0
        self.step_throughput = 0
        self.phase_switches = 0
        self._queue_lengths = {name: 0 for name in APPROACH_ZONES}
    
    @property
    def green_directions(self) -> set:
        """Return set of approach names that currently have green.
        
        During yellow transitions, NO direction has green (all-red safety).
        """
        if self.yellow_active:
            return set()  # All red during yellow
        
        # Phase 0 → DIR_A green, Phase 1 → DIR_B green
        approach_names = list(APPROACH_ZONES.keys())
        return {approach_names[self.current_phase]}
    
    @property
    def current_phase_name(self) -> str:
        """Human-readable name of the current phase."""
        if self.yellow_active:
            return "YELLOW"
        return PHASE_NAMES[self.current_phase]
    
    def can_switch(self) -> bool:
        """Check if a phase switch is allowed (min green time met, no active yellow)."""
        return (
            not self.yellow_active
            and self.phase_timer >= MIN_GREEN_TIME
        )
    
    def must_switch(self) -> bool:
        """Check if phase has exceeded max green time."""
        return (
            not self.yellow_active
            and self.phase_timer >= MAX_GREEN_TIME
        )
    
    def apply_action(self, action: int):
        """Apply an RL action to the intersection.
        
        Args:
            action: The desired phase index (0 or 1).
                    If same as current phase, extends green.
                    If different, initiates yellow transition.
        """
        if self.yellow_active:
            # Currently in yellow transition — cannot change action
            return
        
        if action == self.current_phase:
            # Keep current phase — no switch
            self.phase_timer += 1
            return
        
        if not self.can_switch():
            # Min green time not met — force keep current phase
            self.phase_timer += 1
            return
        
        # Initiate phase switch via yellow transition
        self.yellow_active = True
        self.yellow_timer = YELLOW_DURATION
        self._next_phase = action
        self.phase_switches += 1
    
    def tick(self):
        """Advance the intersection by one simulation step.
        
        Handles yellow timer countdown and phase transitions.
        """
        if self.yellow_active:
            self.yellow_timer -= 1
            if self.yellow_timer <= 0:
                # Yellow complete — switch to new phase
                self.yellow_active = False
                self.current_phase = self._next_phase
                self.phase_timer = 0
        else:
            self.phase_timer += 1
            
            # Force switch if max green exceeded
            if self.must_switch():
                next_phase = (self.current_phase + 1) % NUM_PHASES
                self.yellow_active = True
                self.yellow_timer = YELLOW_DURATION
                self._next_phase = next_phase
                self.phase_switches += 1
        
        # Reset per-step throughput counter
        self.step_throughput = 0
    
    def record_exit(self):
        """Record a vehicle exiting the intersection."""
        self.total_throughput += 1
        self.step_throughput += 1
    
    def update_queues(self, vehicles: list, grid: np.ndarray):
        """Update queue length measurements from current vehicle positions.
        
        A vehicle is "queued" if it is stopped (waiting_time > 0) in its approach zone.
        
        Args:
            vehicles: List of active Vehicle objects.
            grid:     Current occupancy grid.
        """
        self._queue_lengths = {name: 0 for name in APPROACH_ZONES}
        
        for v in vehicles:
            if not v.active:
                continue
            if v.waiting_time > 0:
                self._queue_lengths[v.approach] += 1
    
    def get_queue_lengths(self) -> dict:
        """Return queue lengths per approach direction."""
        return self._queue_lengths.copy()
    
    def get_total_queue(self) -> int:
        """Return total queue length across all approaches."""
        return sum(self._queue_lengths.values())
    
    def get_total_waiting_time(self, vehicles: list) -> int:
        """Return sum of all vehicles' current waiting times."""
        return sum(v.waiting_time for v in vehicles if v.active)
    
    def get_state_features(self) -> np.ndarray:
        """Return intersection state as a feature vector for the RL agent.
        
        Returns:
            Array of shape (EXTRA_STATE_DIM,) containing:
            - One-hot encoded current phase (size NUM_PHASES)
            - Normalized time in current phase (size 1)
            - Queue lengths per direction (size NUM_PHASES)
        """
        # One-hot phase
        phase_onehot = np.zeros(NUM_PHASES, dtype=np.float32)
        if not self.yellow_active:
            phase_onehot[self.current_phase] = 1.0
        
        # Normalized phase timer (0 to 1, capped at MAX_GREEN_TIME)
        phase_time_norm = np.array(
            [min(self.phase_timer / MAX_GREEN_TIME, 1.0)],
            dtype=np.float32,
        )
        
        # Queue lengths (normalized by a reasonable max, e.g. 10)
        approach_names = list(APPROACH_ZONES.keys())
        queues = np.array(
            [min(self._queue_lengths.get(name, 0) / 10.0, 1.0) for name in approach_names],
            dtype=np.float32,
        )
        
        return np.concatenate([phase_onehot, phase_time_norm, queues])
