"""
Plot training metrics from the training CSV log.

Generates publication-quality plots showing:
- Episode reward curve (with smoothing)
- Throughput over training
- Queue length reduction
- Epsilon decay
- Loss curve

Usage:
    python plot_training.py
    python plot_training.py --log training_metrics.csv --output Report_Final_Assets
"""

import os
import argparse
import csv
import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")  # Non-interactive backend
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    print("⚠️  matplotlib not installed. Install with: pip install matplotlib")

from config import TRAINING_LOG_PATH


def smooth(values, window=20):
    """Apply moving average smoothing."""
    if len(values) < window:
        return values
    return np.convolve(values, np.ones(window) / window, mode="valid")


def load_metrics(filepath):
    """Load training metrics from CSV."""
    data = {
        "episode": [], "reward": [], "throughput": [],
        "avg_queue": [], "total_wait": [], "phase_switches": [],
        "epsilon": [], "loss": [], "duration_sec": [],
    }
    
    with open(filepath, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            for key in data:
                try:
                    data[key].append(float(row[key]))
                except (ValueError, KeyError):
                    data[key].append(0.0)
    
    return {k: np.array(v) for k, v in data.items()}


def plot_all(data, output_dir):
    """Generate all training plots."""
    os.makedirs(output_dir, exist_ok=True)
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle("RL Traffic Signal Control — Training Progress", fontsize=16, fontweight="bold")
    
    # 1. Reward curve
    ax = axes[0, 0]
    ax.plot(data["episode"], data["reward"], alpha=0.2, color="blue", label="Raw")
    if len(data["reward"]) > 20:
        smoothed = smooth(data["reward"], 20)
        ax.plot(data["episode"][:len(smoothed)], smoothed,
                color="blue", linewidth=2, label="Smoothed (w=20)")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Total Reward")
    ax.set_title("Episode Reward")
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 2. Throughput
    ax = axes[0, 1]
    ax.plot(data["episode"], data["throughput"], alpha=0.2, color="green")
    if len(data["throughput"]) > 20:
        smoothed = smooth(data["throughput"], 20)
        ax.plot(data["episode"][:len(smoothed)], smoothed,
                color="green", linewidth=2)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Vehicles Passed")
    ax.set_title("Throughput")
    ax.grid(True, alpha=0.3)
    
    # 3. Queue Length
    ax = axes[0, 2]
    ax.plot(data["episode"], data["avg_queue"], alpha=0.2, color="red")
    if len(data["avg_queue"]) > 20:
        smoothed = smooth(data["avg_queue"], 20)
        ax.plot(data["episode"][:len(smoothed)], smoothed,
                color="red", linewidth=2)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Avg Queue Length")
    ax.set_title("Queue Length (lower is better)")
    ax.grid(True, alpha=0.3)
    
    # 4. Epsilon Decay
    ax = axes[1, 0]
    ax.plot(data["episode"], data["epsilon"], color="purple", linewidth=2)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Epsilon")
    ax.set_title("Exploration Rate (ε)")
    ax.grid(True, alpha=0.3)
    
    # 5. Loss
    ax = axes[1, 1]
    loss_nonzero = data["loss"][data["loss"] > 0]
    episodes_nonzero = data["episode"][data["loss"] > 0]
    if len(loss_nonzero) > 0:
        ax.plot(episodes_nonzero, loss_nonzero, alpha=0.2, color="orange")
        if len(loss_nonzero) > 20:
            smoothed = smooth(loss_nonzero, 20)
            ax.plot(episodes_nonzero[:len(smoothed)], smoothed,
                    color="orange", linewidth=2)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Loss")
    ax.set_title("Training Loss")
    ax.grid(True, alpha=0.3)
    
    # 6. Phase Switches
    ax = axes[1, 2]
    ax.plot(data["episode"], data["phase_switches"], alpha=0.3, color="teal")
    if len(data["phase_switches"]) > 20:
        smoothed = smooth(data["phase_switches"], 20)
        ax.plot(data["episode"][:len(smoothed)], smoothed,
                color="teal", linewidth=2)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Switches per Episode")
    ax.set_title("Phase Switching Frequency")
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save
    plot_path = os.path.join(output_dir, "RL_Training_Progress.png")
    fig.savefig(plot_path, dpi=150, bbox_inches="tight")
    print(f"  📊 Training plot saved: {plot_path}")
    plt.close(fig)
    
    # Also save individual plots
    for name, key, color in [
        ("Reward", "reward", "blue"),
        ("Throughput", "throughput", "green"),
        ("Queue", "avg_queue", "red"),
    ]:
        fig2, ax2 = plt.subplots(figsize=(8, 5))
        ax2.plot(data["episode"], data[key], alpha=0.15, color=color)
        if len(data[key]) > 20:
            smoothed = smooth(data[key], 20)
            ax2.plot(data["episode"][:len(smoothed)], smoothed,
                    color=color, linewidth=2)
        ax2.set_xlabel("Episode")
        ax2.set_ylabel(name)
        ax2.set_title(f"RL Training — {name}")
        ax2.grid(True, alpha=0.3)
        
        path = os.path.join(output_dir, f"RL_{name}_Curve.png")
        fig2.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig2)
        print(f"  📊 {name} plot saved: {path}")


def main():
    parser = argparse.ArgumentParser(description="Plot RL training metrics")
    parser.add_argument("--log", type=str, default=TRAINING_LOG_PATH,
                        help="Path to training_metrics.csv")
    parser.add_argument("--output", type=str, default="Report_Final_Assets",
                        help="Output directory for plots")
    args = parser.parse_args()
    
    if not HAS_MATPLOTLIB:
        print("Cannot generate plots without matplotlib.")
        return
    
    if not os.path.exists(args.log):
        print(f"Training log not found: {args.log}")
        print("Run train_rl.py first to generate training metrics.")
        return
    
    print("📊 Loading training metrics...")
    data = load_metrics(args.log)
    print(f"   Found {len(data['episode'])} episodes")
    
    plot_all(data, args.output)
    print("\n✅ All plots generated!")


if __name__ == "__main__":
    main()
