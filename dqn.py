import os
import matplotlib.pyplot as plt
from sumo_rl import SumoEnvironment
from stable_baselines3 import DQN

# 1. Set your SUMO_HOME path
os.environ['SUMO_HOME'] = r"D:\AAA_sem_06\AI\SUMO"

# 2. Define the Environment
# We use 'diff-waiting-time' as the reward to penalize the agent for long queues
env = SumoEnvironment(
    net_file='network.net.xml',
    route_file='routes.rou.xml',
    use_gui=True,                # Set to False for faster training, True for demo
    num_seconds=3600,
    delta_time=5,                # Agent makes a decision every 5 seconds
    single_agent=True,
    reward_fn='diff-waiting-time'
)

# 3. Create the DQN Agent
# MlpPolicy is ideal for processing vector-based traffic data
model = DQN(
    "MlpPolicy",
    env,
    learning_rate=0.001,
    buffer_size=10000,
    exploration_fraction=0.1,    # 10% of time spent on random exploration
    verbose=1
)

# 4. Train and Save
print("Starting Training...")
model.learn(total_timesteps=10000)
model.save("dqn_traffic_model")
print("Training Complete. Model Saved.")

# 5. Run a 'Test' loop to see the final performance
obs, _ = env.reset()
done = False
total_reward = 0

while not done:
    action, _states = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)
    total_reward += reward
    done = terminated or truncated

print(f"Final Test Total Reward: {total_reward}")
env.close()