
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.environment.traffic_env import TrafficEnv

env = TrafficEnv(use_gui=True)

try:

    observation, info = env.reset()

    print("\nTesting traffic signal timing...\n")

    print("Initial phase:", env.phase)
    print("Initial green time:", env.elapsed_green)

    # Request an early switch.
    # The environment should wait until minimum green is satisfied.

    observation, reward, terminated, truncated, info = env.step(2)

    print("\nAfter requesting an early switch:")
    print("Phase:", info["phase"])
    print("Green time:", info["elapsed_green"])
    print("Simulation time:", info["simulation_time"])

    # Continue green until the maximum green limit.

    while env.elapsed_green < env.max_green:

        observation, reward, terminated, truncated, info = env.step(3)

        print(
            "Phase:", info["phase"],
            "| Green:", info["elapsed_green"],
            "| Time:", info["simulation_time"]
        )

        if terminated or truncated:
            break

    print("\nSignal timing test completed.")

finally:
    env.close()
