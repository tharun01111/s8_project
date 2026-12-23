
from traffic_env import TrafficEnv
import numpy as np

# Set True to watch the simulation.
# Set False for faster headless testing.

env = TrafficEnv(use_gui=True)

try:

    print("Resetting traffic environment...")

    observation, info = env.reset()

    print("\nEnvironment initialized!")

    print("Initial observation:", observation)

    print("Observation shape:", observation.shape)

    print("Action space:", env.action_space)

    print("\nStarting random action test...\n")

    for step in range(10):

        # Choose a random action for testing

        action = env.action_space.sample()

        observation, reward, terminated, truncated, info = (
            env.step(action)
        )

        print("--------------------------------")

        print("Step:", step + 1)

        print("Action:", action)

        print("Observation:", np.round(observation, 3))

        print("Reward:", round(reward, 3))

        print("Queue:", round(info["queue"], 2))

        print(
            "Average waiting:",
            round(info["waiting_time"], 2)
        )

        print("Current phase:", info["phase"])

        print(
            "Simulation time:",
            info["simulation_time"]
        )

        if terminated or truncated:
            print("Episode finished!")
            break

finally:

    env.close()

    print("\nEnvironment test completed!")
