import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.environment.traffic_env import TrafficEnv
from src.utils.paths import HIGH_SUMO_CONFIG

env = TrafficEnv(
    config_file=HIGH_SUMO_CONFIG
)

observation, info = env.reset(seed=42)

print("High traffic environment started!")
print("Initial observation:", observation)

for i in range(10):
    observation, reward, terminated, truncated, info = env.step(1)

    print(
        f"Step {i + 1}: "
        f"Reward = {reward:.2f}, "
        f"Terminated = {terminated}"
    )

    if terminated or truncated:
        break

env.close()

print("High traffic environment test completed.")