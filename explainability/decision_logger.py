"""
Explainability: Decision Logger

Logs every RL signal decision with full context:
- Grid snapshot
- Queue lengths per direction
- Q-values for all actions
- Chosen action and reason
- Phase transition

This makes the RL agent's behavior fully transparent and auditable.
"""

import os
import json
import datetime
import numpy as np
from typing import Optional

from config import PHASE_NAMES, APPROACH_ZONES, ACTION_DIM


class DecisionLogger:
    """Logs traffic signal decisions with context for explainability.
    
    Each decision is stored as a structured record that can be:
    - Printed to console in real-time
    - Saved to a JSON log file for analysis
    - Displayed in the web dashboard
    
    Example log entry:
        [T=00:42] Phase: DIR_A_GREEN -> DIR_B_GREEN
          Reason: DIR_A_queue=2, DIR_B_queue=7
          Q-values: [DIR_A_GREEN: 0.23, DIR_B_GREEN: 0.87]
          Action: DIR_B_GREEN (highest Q-value, ε=0.01)
    """
    
    def __init__(self, log_dir: str = "decision_logs", verbose: bool = True):
        """Initialize the decision logger.
        
        Args:
            log_dir: Directory to save log files.
            verbose: Whether to print decisions to console.
        """
        self.log_dir = log_dir
        self.verbose = verbose
        self.decisions = []
        self.session_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        
        os.makedirs(log_dir, exist_ok=True)
    
    def log_decision(
        self,
        step: int,
        prev_phase: str,
        new_phase: str,
        action: int,
        q_values: np.ndarray,
        epsilon: float,
        queue_lengths: dict,
        total_queue: int,
        grid_snapshot: Optional[np.ndarray] = None,
        was_random: bool = False,
    ):
        """Log a single signal phase decision.
        
        Args:
            step:           Current simulation/video step.
            prev_phase:     Previous phase name.
            new_phase:      New phase name after action.
            action:         Chosen action index.
            q_values:       Q-values for all actions.
            epsilon:        Current exploration rate.
            queue_lengths:  Queue length per direction.
            total_queue:    Total vehicles queued.
            grid_snapshot:  Optional 2D grid state.
            was_random:     Whether the action was randomly selected (exploration).
        """
        # Determine the reason for the decision
        if was_random:
            reason = f"Random exploration (ε={epsilon:.3f})"
        else:
            best_action = int(np.argmax(q_values))
            q_diff = q_values[best_action] - np.min(q_values)
            reason = (
                f"Greedy selection - Q-value advantage: {q_diff:.3f} "
                f"(eps={epsilon:.3f})"
            )
        
        # Build queue summary
        queue_summary = ", ".join(
            f"{name}_queue={count}" for name, count in queue_lengths.items()
        )
        
        # Build Q-value summary
        q_summary = ", ".join(
            f"{PHASE_NAMES[i]}: {q_values[i]:.3f}" for i in range(ACTION_DIM)
        )
        
        decision = {
            "step": step,
            "timestamp": datetime.datetime.now().isoformat(),
            "prev_phase": prev_phase,
            "new_phase": new_phase,
            "action": action,
            "action_name": PHASE_NAMES[action] if action < len(PHASE_NAMES) else "UNKNOWN",
            "q_values": q_values.tolist(),
            "epsilon": epsilon,
            "queue_lengths": queue_lengths,
            "total_queue": total_queue,
            "reason": reason,
            "was_random": was_random,
        }
        
        if grid_snapshot is not None:
            decision["grid"] = grid_snapshot.tolist()
        
        self.decisions.append(decision)
        
        # Console output
        if self.verbose:
            phase_changed = prev_phase != new_phase
            if phase_changed:
                print(f"\n  [SIGNAL] [Step {step:>5d}] Phase: {prev_phase} -> {new_phase}")
                print(f"     Queues: {queue_summary}")
                print(f"     Q-values: [{q_summary}]")
                print(f"     Reason: {reason}")
            # Only log keeps (no phase change) at lower frequency
            elif step % 50 == 0:
                print(
                    f"  [WAIT] [Step {step:>5d}] Holding {new_phase} | "
                    f"Queue: {total_queue} | Q: [{q_summary}]"
                )
    
    def get_recent_decisions(self, n: int = 10) -> list:
        """Return the N most recent decisions."""
        return self.decisions[-n:]
    
    def get_phase_switches(self) -> list:
        """Return only decisions where the phase actually changed."""
        switches = []
        for d in self.decisions:
            if d["prev_phase"] != d["new_phase"]:
                switches.append(d)
        return switches
    
    def get_statistics(self) -> dict:
        """Compute summary statistics over all logged decisions."""
        if not self.decisions:
            return {}
        
        total = len(self.decisions)
        switches = len(self.get_phase_switches())
        random_count = sum(1 for d in self.decisions if d["was_random"])
        
        # Phase distribution
        phase_counts = {}
        for d in self.decisions:
            phase = d["new_phase"]
            phase_counts[phase] = phase_counts.get(phase, 0) + 1
        
        # Average queue at decision points
        avg_queue = np.mean([d["total_queue"] for d in self.decisions])
        
        return {
            "total_decisions": total,
            "phase_switches": switches,
            "switch_rate": switches / max(total, 1),
            "random_actions": random_count,
            "random_rate": random_count / max(total, 1),
            "phase_distribution": phase_counts,
            "avg_queue_at_decision": float(avg_queue),
        }
    
    def save(self, filepath: str = None):
        """Save all decisions to a JSON file.
        
        Args:
            filepath: Output path. If None, uses default in log_dir.
        """
        if filepath is None:
            filepath = os.path.join(
                self.log_dir, f"decisions_{self.session_id}.json"
            )
        
        output = {
            "session_id": self.session_id,
            "total_decisions": len(self.decisions),
            "statistics": self.get_statistics(),
            "decisions": self.decisions,
        }
        
        with open(filepath, "w") as f:
            json.dump(output, f, indent=2)
        
        print(f"  [LOG] Decision log saved: {filepath}")
    
    def clear(self):
        """Clear all stored decisions."""
        self.decisions = []
