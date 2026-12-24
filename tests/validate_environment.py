
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from stable_baselines3.common.env_checker import check_env
from src.environment.traffic_env import TrafficEnv

env = TrafficEnv(use_gui=False)

print("Validating reinforcement learning environment...")

try:
    check_env(env, warn=True)

    print("\nEnvironment validation successful!")

finally:
    env.close()
