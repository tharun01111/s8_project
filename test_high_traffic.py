from traffic_env import TrafficEnv

env = TrafficEnv(
    config_file="simulation/simulation_high.sumocfg"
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