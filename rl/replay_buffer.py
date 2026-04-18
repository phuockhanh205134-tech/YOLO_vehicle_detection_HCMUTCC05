"""
Experience replay buffer for DQN training.

Stores transitions (state, action, reward, next_state, done)
and provides random batch sampling for off-policy learning.
"""

import random
from collections import deque
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np


@dataclass
class Transition:
    """A single experience transition."""
    state: np.ndarray
    action: int
    reward: float
    next_state: np.ndarray
    done: bool


class ReplayBuffer:
    """Fixed-size circular replay buffer for DQN experience replay.
    
    Stores transitions and allows random batch sampling for training.
    Uses a deque for O(1) appends and automatic eviction of oldest entries.
    
    Attributes:
        capacity: Maximum number of transitions to store.
        buffer:   Internal deque holding Transition objects.
    """
    
    def __init__(self, capacity: int):
        """Initialize the replay buffer.
        
        Args:
            capacity: Maximum number of transitions to store.
        """
        self.capacity = capacity
        self.buffer = deque(maxlen=capacity)
    
    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ):
        """Add a transition to the buffer.
        
        Args:
            state:      Current state observation.
            action:     Action taken.
            reward:     Reward received.
            next_state: Next state observation.
            done:       Whether the episode ended.
        """
        self.buffer.append(Transition(
            state=state,
            action=action,
            reward=reward,
            next_state=next_state,
            done=done,
        ))
    
    def sample(self, batch_size: int) -> Tuple[np.ndarray, ...]:
        """Sample a random batch of transitions.
        
        Args:
            batch_size: Number of transitions to sample.
            
        Returns:
            Tuple of (states, actions, rewards, next_states, dones)
            where each element is a numpy array with batch_size rows.
        """
        transitions = random.sample(self.buffer, batch_size)
        
        states = np.array([t.state for t in transitions], dtype=np.float32)
        actions = np.array([t.action for t in transitions], dtype=np.int64)
        rewards = np.array([t.reward for t in transitions], dtype=np.float32)
        next_states = np.array([t.next_state for t in transitions], dtype=np.float32)
        dones = np.array([t.done for t in transitions], dtype=np.float32)
        
        return states, actions, rewards, next_states, dones
    
    def __len__(self) -> int:
        """Return the current number of stored transitions."""
        return len(self.buffer)
    
    def is_ready(self, batch_size: int) -> bool:
        """Check if enough transitions are stored for a batch."""
        return len(self.buffer) >= batch_size
