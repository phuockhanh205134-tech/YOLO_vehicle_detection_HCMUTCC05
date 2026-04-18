"""
Explainability: Rule Extractor

Extracts human-readable IF-THEN rules from the trained DQN policy
by approximating the neural network with a decision tree.

This transforms the "black box" neural network into transparent,
interpretable decision rules that can be audited and understood.

Example output:
    IF DIR_B_queue > 5 AND DIR_A_queue <= 2 AND phase_timer > 0.4:
        -> ACTION: DIR_B_GREEN (confidence: 92.3%)
    
    IF DIR_A_queue > 4 AND DIR_B_queue <= 3:
        -> ACTION: DIR_A_GREEN (confidence: 88.7%)
"""

import os
import numpy as np
from typing import Optional

from config import (
    STATE_DIM, ACTION_DIM, GRID_ROWS, GRID_COLS,
    NUM_STATE_CHANNELS, EXTRA_STATE_DIM, PHASE_NAMES,
    NUM_PHASES, APPROACH_ZONES,
)


class RuleExtractor:
    """Extract interpretable rules from a trained DQN agent.
    
    Approach:
    1. Generate many synthetic states by sampling the state space
    2. Query the DQN for the greedy action on each state
    3. Fit a decision tree to approximate the DQN's policy
    4. Extract rules from the decision tree paths
    
    The resulting rules are human-readable and directly explain
    WHY the agent makes each decision.
    """
    
    def __init__(self, agent, num_samples: int = 10000):
        """Initialize the rule extractor.
        
        Args:
            agent:       Trained DQNAgent instance.
            num_samples: Number of synthetic states to generate.
        """
        self.agent = agent
        self.num_samples = num_samples
        self.rules = []
        self.feature_names = self._build_feature_names()
    
    def _build_feature_names(self) -> list:
        """Build human-readable names for each state feature.
        
        The state vector is:
        - [0..199]:   Vehicle presence grid (20x10), flattened
        - [200..399]: Waiting time grid (20x10), flattened
        - [400]:      Phase one-hot: DIR_A_GREEN
        - [401]:      Phase one-hot: DIR_B_GREEN
        - [402]:      Phase timer (normalized)
        - [403]:      DIR_A queue (normalized)
        - [404]:      DIR_B queue (normalized)
        """
        names = []
        
        # Grid presence features
        for r in range(GRID_ROWS):
            for c in range(GRID_COLS):
                names.append(f"presence_r{r}_c{c}")
        
        # Grid wait features
        for r in range(GRID_ROWS):
            for c in range(GRID_COLS):
                names.append(f"wait_r{r}_c{c}")
        
        # Intersection features
        names.append("phase_DIR_A_GREEN")
        names.append("phase_DIR_B_GREEN")
        names.append("phase_timer")
        names.append("queue_DIR_A")
        names.append("queue_DIR_B")
        
        return names
    
    def _generate_synthetic_states(self) -> np.ndarray:
        """Generate diverse synthetic states for rule extraction.
        
        Creates states that cover a wide range of traffic scenarios:
        - Different vehicle densities (sparse to congested)
        - Different queue imbalances
        - Different phase timings
        
        Returns:
            Array of shape (num_samples, STATE_DIM).
        """
        states = []
        
        for _ in range(self.num_samples):
            # Random vehicle density (0 to 30% of cells)
            density = np.random.uniform(0, 0.3)
            presence = (np.random.random(GRID_ROWS * GRID_COLS) < density).astype(np.float32)
            
            # Random waiting times (only where vehicles are present)
            wait = presence * np.random.uniform(0, 1.0, GRID_ROWS * GRID_COLS).astype(np.float32)
            
            # Random intersection features
            phase = np.zeros(NUM_PHASES, dtype=np.float32)
            phase[np.random.randint(NUM_PHASES)] = 1.0
            
            phase_timer = np.array([np.random.uniform(0, 1.0)], dtype=np.float32)
            
            queue_a = np.array([np.random.uniform(0, 1.0)], dtype=np.float32)
            queue_b = np.array([np.random.uniform(0, 1.0)], dtype=np.float32)
            
            state = np.concatenate([presence, wait, phase, phase_timer, queue_a, queue_b])
            states.append(state)
        
        return np.array(states)
    
    def _generate_focused_features(self, states: np.ndarray) -> np.ndarray:
        """Extract high-level features from raw states for interpretable rules.
        
        Instead of using all 405 raw features, we extract meaningful aggregates:
        - Total vehicle count
        - Vehicle count per direction (top half vs bottom half)
        - Average waiting time per direction
        - Queue length per direction (from state metadata)
        - Current phase
        - Phase timer
        
        Returns:
            Array of shape (num_samples, num_focused_features).
        """
        focused = []
        grid_size = GRID_ROWS * GRID_COLS
        
        for state in states:
            presence = state[:grid_size].reshape(GRID_ROWS, GRID_COLS)
            waits = state[grid_size:2*grid_size].reshape(GRID_ROWS, GRID_COLS)
            extra = state[2*grid_size:]
            
            # Aggregate features
            total_vehicles = presence.sum()
            dir_a_vehicles = presence[:10, :].sum()  # Top half
            dir_b_vehicles = presence[10:, :].sum()   # Bottom half
            
            dir_a_avg_wait = waits[:10, :].sum() / max(dir_a_vehicles, 1)
            dir_b_avg_wait = waits[10:, :].sum() / max(dir_b_vehicles, 1)
            
            # Intersection zone density (rows 8-11)
            intersection_density = presence[8:12, :].sum()
            
            # From extras
            phase_a = extra[0]
            phase_b = extra[1]
            phase_timer = extra[2]
            queue_a = extra[3]
            queue_b = extra[4]
            
            # Queue imbalance
            queue_imbalance = queue_a - queue_b
            
            focused.append([
                total_vehicles,
                dir_a_vehicles,
                dir_b_vehicles,
                dir_a_avg_wait,
                dir_b_avg_wait,
                intersection_density,
                phase_a,
                phase_b,
                phase_timer,
                queue_a,
                queue_b,
                queue_imbalance,
            ])
        
        return np.array(focused)
    
    def extract_rules(self, max_depth: int = 5, min_samples_leaf: int = 50) -> list:
        """Extract decision rules from the trained DQN.
        
        Args:
            max_depth:        Maximum depth of the decision tree approximation.
            min_samples_leaf: Minimum samples per leaf node.
            
        Returns:
            List of rule dicts with conditions and action.
        """
        try:
            from sklearn.tree import DecisionTreeClassifier
        except ImportError:
            print("  [WARN]  scikit-learn not installed. Install with: pip install scikit-learn")
            print("   Falling back to threshold-based rule extraction.")
            return self._extract_threshold_rules()
        
        print("  [SEARCH] Generating synthetic states...")
        states = self._generate_synthetic_states()
        
        print("  [BRAIN] Querying DQN for actions...")
        actions = []
        for state in states:
            action = self.agent.select_action(state, training=False)
            actions.append(action)
        actions = np.array(actions)
        
        print("  [STATS] Extracting focused features...")
        focused_features = self._generate_focused_features(states)
        focused_names = [
            "total_vehicles", "dir_a_vehicles", "dir_b_vehicles",
            "dir_a_avg_wait", "dir_b_avg_wait", "intersection_density",
            "phase_is_DIR_A", "phase_is_DIR_B", "phase_timer",
            "queue_DIR_A", "queue_DIR_B", "queue_imbalance",
        ]
        
        print("  [TREE] Fitting decision tree approximation...")
        tree = DecisionTreeClassifier(
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            random_state=42,
        )
        tree.fit(focused_features, actions)
        
        # Accuracy of approximation
        accuracy = tree.score(focused_features, actions)
        print(f"  [OK] Decision tree accuracy: {accuracy:.1%}")
        print(f"     (How well the tree approximates the neural network)")
        
        # Extract rules from tree paths
        self.rules = self._tree_to_rules(tree, focused_names)
        
        return self.rules
    
    def _tree_to_rules(self, tree, feature_names: list) -> list:
        """Convert a scikit-learn decision tree to a list of IF-THEN rules."""
        from sklearn.tree import _tree
        
        tree_ = tree.tree_
        rules = []
        
        def recurse(node, conditions):
            if tree_.feature[node] != _tree.TREE_UNDEFINED:
                # Internal node - split
                feat_name = feature_names[tree_.feature[node]]
                threshold = tree_.threshold[node]
                
                # Left child: feature <= threshold
                recurse(
                    tree_.children_left[node],
                    conditions + [f"{feat_name} <= {threshold:.3f}"]
                )
                
                # Right child: feature > threshold
                recurse(
                    tree_.children_right[node],
                    conditions + [f"{feat_name} > {threshold:.3f}"]
                )
            else:
                # Leaf node - decision
                class_counts = tree_.value[node][0]
                total = class_counts.sum()
                action = int(np.argmax(class_counts))
                confidence = class_counts[action] / total
                
                rule = {
                    "conditions": conditions,
                    "action": action,
                    "action_name": PHASE_NAMES[action],
                    "confidence": float(confidence),
                    "samples": int(total),
                }
                rules.append(rule)
        
        recurse(0, [])
        
        # Sort by confidence (highest first)
        rules.sort(key=lambda r: r["confidence"], reverse=True)
        
        return rules
    
    def _extract_threshold_rules(self) -> list:
        """Fallback rule extraction without scikit-learn.
        
        Uses simple threshold analysis on queue-based features.
        """
        print("  [SEARCH] Extracting threshold-based rules...")
        rules = []
        
        # Test various queue imbalance scenarios
        test_scenarios = [
            ("DIR_A heavily congested", {"queue_a": 0.8, "queue_b": 0.2}),
            ("DIR_B heavily congested", {"queue_a": 0.2, "queue_b": 0.8}),
            ("Balanced traffic", {"queue_a": 0.5, "queue_b": 0.5}),
            ("DIR_A slightly more", {"queue_a": 0.6, "queue_b": 0.4}),
            ("DIR_B slightly more", {"queue_a": 0.4, "queue_b": 0.6}),
            ("Both empty", {"queue_a": 0.1, "queue_b": 0.1}),
            ("Both full", {"queue_a": 0.9, "queue_b": 0.9}),
        ]
        
        for scenario_name, queues in test_scenarios:
            # Build a representative state
            state = np.zeros(STATE_DIM, dtype=np.float32)
            
            # Set queue values in the extra features
            grid_size = GRID_ROWS * GRID_COLS
            state[2*grid_size + 3] = queues["queue_a"]
            state[2*grid_size + 4] = queues["queue_b"]
            
            # Sprinkle some vehicles proportional to queues
            for r in range(10):
                for c in range(GRID_COLS):
                    if np.random.random() < queues["queue_a"] * 0.3:
                        state[r * GRID_COLS + c] = 1.0
            for r in range(10, 20):
                for c in range(GRID_COLS):
                    if np.random.random() < queues["queue_b"] * 0.3:
                        state[r * GRID_COLS + c] = 1.0
            
            q_values = self.agent.get_q_values(state)
            action = int(np.argmax(q_values))
            
            rules.append({
                "conditions": [
                    f"Scenario: {scenario_name}",
                    f"queue_DIR_A ~= {queues['queue_a']:.1f}",
                    f"queue_DIR_B ~= {queues['queue_b']:.1f}",
                ],
                "action": action,
                "action_name": PHASE_NAMES[action],
                "q_values": q_values.tolist(),
                "confidence": float(np.max(q_values) - np.min(q_values)),
                "samples": 1,
            })
        
        self.rules = rules
        return rules
    
    def format_rules_markdown(self) -> str:
        """Format extracted rules as a markdown document.
        
        Returns:
            Markdown string with all rules formatted as IF-THEN blocks.
        """
        if not self.rules:
            return "No rules extracted yet. Run extract_rules() first."
        
        lines = [
            "# Extracted Traffic Signal Control Rules",
            "",
            "These rules approximate the neural network's policy as human-readable logic.",
            "",
            "---",
            "",
        ]
        
        for i, rule in enumerate(self.rules, 1):
            lines.append(f"### Rule {i} (confidence: {rule['confidence']:.1%}, "
                        f"samples: {rule['samples']})")
            lines.append("```")
            lines.append("IF")
            for j, cond in enumerate(rule["conditions"]):
                prefix = "   " if j == 0 else "   AND "
                lines.append(f"{prefix}{cond}")
            lines.append(f"THEN -> {rule['action_name']}")
            lines.append("```")
            lines.append("")
        
        return "\n".join(lines)
    
    def save_rules(self, filepath: str = "extracted_rules.md"):
        """Save formatted rules to a markdown file."""
        md = self.format_rules_markdown()
        with open(filepath, "w") as f:
            f.write(md)
        print(f"  [DOC] Rules saved to: {filepath}")
    
    def print_rules(self, top_n: int = 10):
        """Print the top-N most confident rules to console."""
        if not self.rules:
            print("  No rules extracted yet.")
            return
        
        print(f"\n  [RULES] Top {min(top_n, len(self.rules))} Decision Rules:")
        print("  " + "-" * 56)
        
        for i, rule in enumerate(self.rules[:top_n], 1):
            action_name = rule["action_name"]
            confidence = rule["confidence"]
            
            print(f"\n  Rule {i} -> {action_name} (conf: {confidence:.1%})")
            for cond in rule["conditions"]:
                print(f"    IF {cond}")
