import os
from sumo_rl import SumoEnvironment
from stable_baselines3 import DQN

# 1. Environment Setup
env = SumoEnvironment(
    net_file='network.net.xml',
    route_file='routes.rou.xml',
    use_gui=True,                # Set to False to speed up training significantly
    num_seconds=3600,
    delta_time=5,
    single_agent=True,
    reward_fn='queue'             # Changed for faster convergence
)

# 2. Load or Create Model
model_path = "dqn_traffic_model_2"

if os.path.exists(model_path + ".zip"):
    print("Continuing training from saved model...")
    model = DQN.load(model_path, env=env)
else:
    print("Starting fresh training...")
    model = DQN(
        "MlpPolicy",
        env,
        learning_rate=0.0005,      # Lower learning rate for more stable training
        buffer_size=50000,
        exploration_fraction=0.2, # Agent explores for 20% of the total time
        verbose=1
    )

# 3. Training with higher budget
# Increase this to 50000 for a significant improvement
model.learn(total_timesteps=50000)

# 4. Save the improved intelligence
model.save(model_path)
print(f"Improved model saved to {model_path}")

env.close()