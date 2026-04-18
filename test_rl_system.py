"""Quick verification test for the RL traffic system."""
from simulation.traffic_env import TrafficEnv
from rl.dqn_agent import DQNAgent

# Test 1: Environment
print("=" * 50)
print("TEST 1: Environment")
env = TrafficEnv(render_mode="ansi")
obs, info = env.reset()
print(f"  State dim: {obs.shape}")
print(f"  State range: [{obs.min():.2f}, {obs.max():.2f}]")
print(f"  Action space: {env.action_space}")

total_r = 0
for i in range(30):
    obs, r, t, tr, info = env.step(env.action_space.sample())
    total_r += r

print(f"  30-step total reward: {total_r:.2f}")
print(f"  Vehicles: {info['num_vehicles']}")
print(f"  Phase: {info['phase']}")
print(f"  Throughput: {info['total_throughput']}")
env.render()
env.close()
print("  [OK] Environment OK\n")

# Test 2: DQN Agent
print("TEST 2: DQN Agent")
agent = DQNAgent()
obs, _ = env.reset()
action = agent.select_action(obs, training=True)
print(f"  Selected action: {action}")
q_vals = agent.get_q_values(obs)
print(f"  Q-values: {q_vals}")

# Store some transitions and train
env2 = TrafficEnv()
obs, _ = env2.reset()
for i in range(100):
    action = agent.select_action(obs, training=True)
    next_obs, reward, terminated, truncated, info = env2.step(action)
    agent.store_transition(obs, action, reward, next_obs, terminated or truncated)
    loss = agent.train_step()
    obs = next_obs
    if terminated or truncated:
        obs, _ = env2.reset()

print(f"  Buffer size: {len(agent.replay_buffer)}")
print(f"  Epsilon: {agent.epsilon:.4f}")
print(f"  [OK] DQN Agent OK\n")

env2.close()
print("=" * 50)
print("ALL TESTS PASSED")
