"""
DQN Agent for traffic signal control.

A compact Deep Q-Network agent (~46K parameters) that maps the
20x10 occupancy grid state to Q-values for each signal phase action.

Architecture:
    Input (405) → Linear(128) → ReLU → Linear(64) → ReLU → Linear(2)

Features:
- Epsilon-greedy exploration with linear decay
- Target network with soft updates
- Experience replay for stable off-policy learning
- Model save/load for deployment
"""

import os
import math
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from config import (
    STATE_DIM, ACTION_DIM,
    LEARNING_RATE, GAMMA,
    EPSILON_START, EPSILON_END, EPSILON_DECAY,
    BATCH_SIZE, REPLAY_BUFFER_SIZE,
    TARGET_UPDATE_TAU,
    HIDDEN_DIM_1, HIDDEN_DIM_2,
    MODEL_SAVE_DIR,
)
from rl.replay_buffer import ReplayBuffer


class QNetwork(nn.Module):
    """Small feedforward Q-network.
    
    Maps flattened state (grid + features) to Q-values for each action.
    Intentionally compact for fast inference and explainability.
    """
    
    def __init__(self, state_dim: int, action_dim: int):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(state_dim, HIDDEN_DIM_1),
            nn.ReLU(),
            nn.Linear(HIDDEN_DIM_1, HIDDEN_DIM_2),
            nn.ReLU(),
            nn.Linear(HIDDEN_DIM_2, action_dim),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: state → Q-values.
        
        Args:
            x: Batch of state vectors, shape (batch, STATE_DIM).
            
        Returns:
            Q-values for each action, shape (batch, ACTION_DIM).
        """
        return self.network(x)


class DQNAgent:
    """Deep Q-Network agent for traffic signal control.
    
    Uses:
    - Online network for action selection
    - Target network for stable Q-value targets
    - Experience replay buffer for off-policy training
    - Epsilon-greedy exploration with linear decay
    """
    
    def __init__(self, device: str = None):
        """Initialize the DQN agent.
        
        Args:
            device: "cuda" or "cpu". Auto-detects if None.
        """
        if device is None:
            self.device = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )
        else:
            self.device = torch.device(device)
        
        # Networks
        self.online_net = QNetwork(STATE_DIM, ACTION_DIM).to(self.device)
        self.target_net = QNetwork(STATE_DIM, ACTION_DIM).to(self.device)
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()  # Target net is never trained directly
        
        # Optimizer
        self.optimizer = optim.Adam(
            self.online_net.parameters(), lr=LEARNING_RATE
        )
        
        # Replay buffer
        self.replay_buffer = ReplayBuffer(REPLAY_BUFFER_SIZE)
        
        # Exploration
        self.epsilon = EPSILON_START
        self.steps_done = 0
        
        # Loss function
        self.loss_fn = nn.SmoothL1Loss()  # Huber loss - more robust than MSE
        
        # Track training metrics
        self.training_losses = []
        
        print(f"DQN Agent initialized on {self.device}")
        print(f"  Online network parameters: {self._count_params():,}")
        print(f"  State dim: {STATE_DIM}, Action dim: {ACTION_DIM}")
    
    def _count_params(self) -> int:
        """Count total trainable parameters."""
        return sum(p.numel() for p in self.online_net.parameters() if p.requires_grad)
    
    def select_action(self, state: np.ndarray, training: bool = True) -> int:
        """Select an action using epsilon-greedy policy.
        
        Args:
            state:    Current state observation.
            training: If True, uses epsilon-greedy. If False, pure greedy.
            
        Returns:
            Selected action index (0 or 1 for 2-phase signal).
        """
        if training:
            # Linear epsilon decay
            self.epsilon = EPSILON_END + (EPSILON_START - EPSILON_END) * \
                math.exp(-1.0 * self.steps_done / EPSILON_DECAY)
            self.steps_done += 1
            
            # Explore
            if np.random.random() < self.epsilon:
                return np.random.randint(ACTION_DIM)
        
        # Exploit: select action with highest Q-value
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.online_net(state_tensor)
            return q_values.argmax(dim=1).item()
    
    def get_q_values(self, state: np.ndarray) -> np.ndarray:
        """Get Q-values for all actions (for explainability).
        
        Args:
            state: Current state observation.
            
        Returns:
            Array of Q-values, shape (ACTION_DIM,).
        """
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.online_net(state_tensor)
            return q_values.cpu().numpy().flatten()
    
    def store_transition(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ):
        """Store a transition in the replay buffer."""
        self.replay_buffer.push(state, action, reward, next_state, done)
    
    def train_step(self) -> float:
        """Perform one training step using a batch from the replay buffer.
        
        Returns:
            Loss value for this step, or 0.0 if buffer is not ready.
        """
        if not self.replay_buffer.is_ready(BATCH_SIZE):
            return 0.0
        
        # Sample batch
        states, actions, rewards, next_states, dones = \
            self.replay_buffer.sample(BATCH_SIZE)
        
        # Convert to tensors
        states_t = torch.FloatTensor(states).to(self.device)
        actions_t = torch.LongTensor(actions).to(self.device)
        rewards_t = torch.FloatTensor(rewards).to(self.device)
        next_states_t = torch.FloatTensor(next_states).to(self.device)
        dones_t = torch.FloatTensor(dones).to(self.device)
        
        # Current Q-values: Q(s, a) for the actions actually taken
        current_q = self.online_net(states_t).gather(1, actions_t.unsqueeze(1)).squeeze(1)
        
        # Target Q-values: r + gamma * max_a' Q_target(s', a')
        with torch.no_grad():
            next_q_max = self.target_net(next_states_t).max(dim=1)[0]
            target_q = rewards_t + GAMMA * next_q_max * (1.0 - dones_t)
        
        # Compute loss and backpropagate
        loss = self.loss_fn(current_q, target_q)
        
        self.optimizer.zero_grad()
        loss.backward()
        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(self.online_net.parameters(), max_norm=1.0)
        self.optimizer.step()
        
        # Soft update target network
        self._soft_update_target()
        
        loss_val = loss.item()
        self.training_losses.append(loss_val)
        return loss_val
    
    def _soft_update_target(self):
        """Soft update target network: theta_target <- tau*theta_online + (1-tau)*theta_target."""
        for target_param, online_param in zip(
            self.target_net.parameters(), self.online_net.parameters()
        ):
            target_param.data.copy_(
                TARGET_UPDATE_TAU * online_param.data +
                (1.0 - TARGET_UPDATE_TAU) * target_param.data
            )
    
    def save(self, filepath: str = None, episode: int = 0):
        """Save the agent's state to disk.
        
        Args:
            filepath: Path to save the checkpoint. If None, uses default.
            episode:  Current episode number (for filename).
        """
        if filepath is None:
            os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
            filepath = os.path.join(MODEL_SAVE_DIR, f"dqn_ep{episode}.pt")
        
        torch.save({
            "online_net": self.online_net.state_dict(),
            "target_net": self.target_net.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "epsilon": self.epsilon,
            "steps_done": self.steps_done,
            "episode": episode,
        }, filepath)
        print(f"  [SAVED] Checkpoint saved: {filepath}")
    
    def load(self, filepath: str):
        """Load the agent's state from disk.
        
        Args:
            filepath: Path to the checkpoint file.
        """
        checkpoint = torch.load(filepath, map_location=self.device)
        self.online_net.load_state_dict(checkpoint["online_net"])
        self.target_net.load_state_dict(checkpoint["target_net"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.epsilon = checkpoint.get("epsilon", EPSILON_END)
        self.steps_done = checkpoint.get("steps_done", 0)
        print(f"  [LOADED] Checkpoint loaded: {filepath}")
        print(f"     Epsilon: {self.epsilon:.4f}, Steps: {self.steps_done}")
