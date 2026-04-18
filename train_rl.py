"""
Training script for the DQN traffic signal control agent.

Trains the agent in the custom grid-based traffic simulation environment.
Logs metrics to CSV and saves model checkpoints periodically.

Usage:
    python train_rl.py
    python train_rl.py --episodes 5000 --spawn-rate 0.15
"""

import os
import sys
import csv
import time
import argparse
import numpy as np

from config import (
    NUM_EPISODES, SAVE_INTERVAL, LOG_INTERVAL,
    EPISODE_LENGTH, DEFAULT_SPAWN_RATE,
    MODEL_SAVE_DIR, TRAINING_LOG_PATH,
)
from simulation.traffic_env import TrafficEnv
from rl.dqn_agent import DQNAgent


def parse_args():
    parser = argparse.ArgumentParser(description="Train DQN for traffic signal control")
    parser.add_argument("--episodes", type=int, default=NUM_EPISODES,
                        help=f"Number of training episodes (default: {NUM_EPISODES})")
    parser.add_argument("--spawn-rate", type=float, default=DEFAULT_SPAWN_RATE,
                        help=f"Vehicle spawn rate (default: {DEFAULT_SPAWN_RATE})")
    parser.add_argument("--render", action="store_true",
                        help="Render the simulation during training (slow)")
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to checkpoint to resume training from")
    parser.add_argument("--device", type=str, default=None,
                        help="Device: 'cuda' or 'cpu' (auto-detect if omitted)")
    return parser.parse_args()


def train(args):
    """Main training loop."""
    print("=" * 60)
    print("  RL Traffic Signal Control - DQN Training")
    print("=" * 60)
    
    # Create environment
    render_mode = "human" if args.render else None
    env = TrafficEnv(
        spawn_rate=args.spawn_rate,
        episode_length=EPISODE_LENGTH,
        render_mode=render_mode,
    )
    print(f"\n[ENV] Environment created:")
    print(f"   State dim:  {env.observation_space.shape[0]}")
    print(f"   Action dim: {env.action_space.n}")
    print(f"   Episode length: {EPISODE_LENGTH} steps")
    print(f"   Spawn rate: {args.spawn_rate}")
    
    # Create agent
    agent = DQNAgent(device=args.device)
    
    # Resume from checkpoint if specified
    start_episode = 0
    if args.resume:
        agent.load(args.resume)
        # Extract episode number from filename if possible
        try:
            ep_str = args.resume.split("ep")[1].split(".")[0]
            start_episode = int(ep_str)
        except (IndexError, ValueError):
            pass
        print(f"   Resuming from episode {start_episode}")
    
    # Prepare CSV logger
    os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
    csv_file = open(TRAINING_LOG_PATH, "w", newline="")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow([
        "episode", "reward", "throughput", "avg_queue",
        "total_wait", "phase_switches", "epsilon", "loss",
        "duration_sec",
    ])
    
    # Fixed-time baseline for comparison (alternates every 15 steps)
    baseline_rewards = []
    
    # Training metrics accumulators
    recent_rewards = []
    recent_throughputs = []
    best_avg_reward = -float("inf")
    
    print(f"\n[START] Starting training for {args.episodes} episodes...\n")
    training_start = time.time()
    
    for episode in range(start_episode, start_episode + args.episodes):
        ep_start = time.time()
        state, _ = env.reset()
        
        episode_reward = 0.0
        episode_loss = 0.0
        loss_count = 0
        
        for step in range(EPISODE_LENGTH):
            # Select action
            action = agent.select_action(state, training=True)
            
            # Step environment
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            # Store transition
            agent.store_transition(state, action, reward, next_state, done)
            
            # Train
            loss = agent.train_step()
            if loss > 0:
                episode_loss += loss
                loss_count += 1
            
            # Render if requested
            if args.render:
                env.render()
            
            episode_reward += reward
            state = next_state
            
            if done:
                break
        
        ep_duration = time.time() - ep_start
        avg_loss = episode_loss / max(loss_count, 1)
        
        # Collect metrics
        queue_info = info.get("queue_lengths", {})
        avg_queue = sum(queue_info.values()) / max(len(queue_info), 1)
        
        recent_rewards.append(episode_reward)
        recent_throughputs.append(env.episode_throughput)
        
        # Log to CSV
        csv_writer.writerow([
            episode,
            f"{episode_reward:.2f}",
            env.episode_throughput,
            f"{avg_queue:.2f}",
            env.episode_total_wait,
            info.get("phase_switches", 0),
            f"{agent.epsilon:.4f}",
            f"{avg_loss:.6f}",
            f"{ep_duration:.2f}",
        ])
        csv_file.flush()
        
        # Print progress
        if (episode + 1) % LOG_INTERVAL == 0:
            avg_r = np.mean(recent_rewards[-LOG_INTERVAL:])
            avg_t = np.mean(recent_throughputs[-LOG_INTERVAL:])
            
            elapsed = time.time() - training_start
            eps_per_sec = (episode - start_episode + 1) / elapsed
            eta = (args.episodes - (episode - start_episode + 1)) / max(eps_per_sec, 0.01)
            
            print(
                f"  Ep {episode+1:>5d}/{start_episode + args.episodes} | "
                f"Reward: {avg_r:>8.1f} | "
                f"Throughput: {avg_t:>5.1f} | "
                f"Queue: {avg_queue:>4.1f} | "
                f"eps: {agent.epsilon:.3f} | "
                f"Loss: {avg_loss:.4f} | "
                f"ETA: {eta/60:.1f}min"
            )
        
        # Save checkpoint
        if (episode + 1) % SAVE_INTERVAL == 0:
            agent.save(episode=episode + 1)
            
            # Check if this is the best model
            avg_recent = np.mean(recent_rewards[-SAVE_INTERVAL:])
            if avg_recent > best_avg_reward:
                best_avg_reward = avg_recent
                best_path = os.path.join(MODEL_SAVE_DIR, "dqn_best.pt")
                agent.save(filepath=best_path, episode=episode + 1)
                print(f"  [BEST] New best model! Avg reward: {avg_recent:.1f}")
    
    # Final save
    agent.save(episode=start_episode + args.episodes)
    best_path = os.path.join(MODEL_SAVE_DIR, "dqn_best.pt")
    if not os.path.exists(best_path):
        agent.save(filepath=best_path, episode=start_episode + args.episodes)
    
    csv_file.close()
    
    total_time = time.time() - training_start
    print("\n" + "=" * 60)
    print(f"  [DONE] Training complete!")
    print(f"  Total time:      {total_time/60:.1f} minutes")
    print(f"  Best avg reward: {best_avg_reward:.1f}")
    print(f"  Final epsilon:   {agent.epsilon:.4f}")
    print(f"  Checkpoints:     {MODEL_SAVE_DIR}/")
    print(f"  Metrics log:     {TRAINING_LOG_PATH}")
    print("=" * 60)
    
    env.close()
    return agent


def run_baseline(num_episodes: int = 100, spawn_rate: float = DEFAULT_SPAWN_RATE):
    """Run a fixed-time baseline for comparison.
    
    The baseline alternates phases every 15 steps (simple timer).
    """
    print("\n[BASELINE] Running fixed-time baseline...")
    env = TrafficEnv(spawn_rate=spawn_rate, episode_length=EPISODE_LENGTH)
    
    rewards = []
    throughputs = []
    
    for ep in range(num_episodes):
        state, _ = env.reset()
        ep_reward = 0.0
        
        for step in range(EPISODE_LENGTH):
            # Fixed-time: alternate every 15 steps
            action = (step // 15) % 2
            _, reward, _, truncated, info = env.step(action)
            ep_reward += reward
            if truncated:
                break
        
        rewards.append(ep_reward)
        throughputs.append(env.episode_throughput)
    
    env.close()
    
    print(f"  Baseline avg reward:     {np.mean(rewards):.1f} +/- {np.std(rewards):.1f}")
    print(f"  Baseline avg throughput: {np.mean(throughputs):.1f} +/- {np.std(throughputs):.1f}")
    
    return np.mean(rewards), np.mean(throughputs)


if __name__ == "__main__":
    args = parse_args()
    
    # Run baseline first for comparison
    baseline_reward, baseline_throughput = run_baseline(
        num_episodes=50, spawn_rate=args.spawn_rate
    )
    
    # Train the agent
    agent = train(args)
    
    print(f"\n[RESULT] Improvement over fixed-time baseline:")
    print(f"   (Check training_metrics.csv and run plot_training.py for full analysis)")
