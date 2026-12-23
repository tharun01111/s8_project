
from stable_baselines3.common.env_checker import check_env
from traffic_env import TrafficEnv

env = TrafficEnv(use_gui=False)

print("Validating reinforcement learning environment...")

try:
    check_env(env, warn=True)

    print("\nEnvironment validation successful!")

finally:
    env.close()
