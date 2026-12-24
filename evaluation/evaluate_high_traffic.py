
import sys
import csv
import statistics
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.environment.traffic_env import TrafficEnv
from src.agents.dqn_agent import DQNAgent
from src.utils.paths import (
    EVALUATION_RESULTS_DIR,
    HIGH_SUMO_CONFIG,
    NORMAL_MODEL_PATH,
)


# ----------------------------------------
# CONFIGURATION
# ----------------------------------------

BASE_DIR = PROJECT_ROOT

MODEL_PATH = NORMAL_MODEL_PATH

HIGH_CONFIG = HIGH_SUMO_CONFIG

RESULTS_DIR = EVALUATION_RESULTS_DIR

DETAIL_PATH = RESULTS_DIR / "high_traffic_details.csv"

SUMMARY_PATH = RESULTS_DIR / "high_traffic_summary.csv"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [11, 22, 33, 44, 55]

STATE_SIZE = 10
ACTION_SIZE = 4


# ----------------------------------------
# LOAD TRAINED DQN
# ----------------------------------------

if not MODEL_PATH.exists():
    raise FileNotFoundError(str(MODEL_PATH))

agent = DQNAgent(
    state_size=STATE_SIZE,
    action_size=ACTION_SIZE
)

agent.load(MODEL_PATH)


# ----------------------------------------
# RUN ONE EXPERIMENT
# ----------------------------------------

def run_experiment(controller, seed):

    env = TrafficEnv(
        use_gui=False,
        config_file=HIGH_CONFIG
    )

    try:

        state, info = env.reset(seed=seed)

        total_reward = 0
        done = False

        # Fixed-time controller:
        # Two 10-second green actions, then switch.

        fixed_actions = [1, 1, 2]
        fixed_index = 0

        while not done:

            if controller == "fixed":

                action = fixed_actions[fixed_index]

                fixed_index = (
                    fixed_index + 1
                ) % len(fixed_actions)

            elif controller == "dqn":

                action = agent.select_action(
                    state,
                    explore=False
                )

            else:

                raise ValueError(
                    "Unknown controller: " + controller
                )

            next_state, reward, terminated, truncated, info = (
                env.step(action)
            )

            total_reward += reward

            done = terminated or truncated

            state = next_state

        metrics = env.get_episode_metrics()

        return {
            "controller": controller,
            "seed": seed,
            "total_reward": total_reward,
            "average_queue": metrics["average_queue"],
            "average_waiting": metrics["average_waiting"],
            "throughput": metrics["throughput"],
            "simulation_seconds": metrics["simulation_seconds"]
        }

    finally:

        env.close()


# ----------------------------------------
# RUN FIVE-SEED EVALUATION
# ----------------------------------------

all_results = []

for seed in SEEDS:

    print("\n================================")
    print("HIGH-TRAFFIC SEED:", seed)
    print("================================")

    for controller in ["fixed", "dqn"]:

        print("\nController:", controller)

        result = run_experiment(controller, seed)

        all_results.append(result)

        print(
            f"Queue: {result['average_queue']:.3f} | "
            f"Waiting: {result['average_waiting']:.3f} | "
            f"Throughput: {result['throughput']} | "
            f"Reward: {result['total_reward']:.2f}"
        )


# ----------------------------------------
# SAVE INDIVIDUAL RESULTS
# ----------------------------------------

with open(
    DETAIL_PATH,
    "w",
    newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "controller",
            "seed",
            "total_reward",
            "average_queue",
            "average_waiting",
            "throughput",
            "simulation_seconds"
        ]
    )

    writer.writeheader()
    writer.writerows(all_results)


# ----------------------------------------
# CALCULATE MEAN AND STANDARD DEVIATION
# ----------------------------------------

summary = {}

for controller in ["fixed", "dqn"]:

    rows = [
        result for result in all_results
        if result["controller"] == controller
    ]

    summary[controller] = {}

    for metric in [
        "average_queue",
        "average_waiting",
        "throughput",
        "total_reward"
    ]:

        values = [row[metric] for row in rows]

        summary[controller][metric] = {
            "mean": statistics.mean(values),
            "std": statistics.stdev(values)
        }


# ----------------------------------------
# DISPLAY COMPARISON
# ----------------------------------------

print("\n\n========== HIGH-TRAFFIC RESULTS ==========\n")

print(
    f"{'Metric':<23}"
    f"{'Fixed-Time':>20}"
    f"{'DQN':>20}"
)

print("-" * 63)

for metric, label in [
    ("average_queue", "Average queue"),
    ("average_waiting", "Average waiting"),
    ("throughput", "Throughput"),
    ("total_reward", "Total reward")
]:

    fixed = summary["fixed"][metric]
    dqn = summary["dqn"][metric]

    print(
        f"{label:<23}"
        f"{fixed['mean']:>12.3f} ± {fixed['std']:<6.3f}"
        f"{dqn['mean']:>12.3f} ± {dqn['std']:<6.3f}"
    )


# ----------------------------------------
# CALCULATE IMPROVEMENTS
# ----------------------------------------

for metric, label in [
    ("average_queue", "Queue reduction"),
    ("average_waiting", "Waiting-time reduction")
]:

    fixed_mean = summary["fixed"][metric]["mean"]
    dqn_mean = summary["dqn"][metric]["mean"]

    improvement = (
        (fixed_mean - dqn_mean) /
        max(abs(fixed_mean), 1e-9)
    ) * 100

    print(f"\n{label}: {improvement:.2f}%")


# Throughput improvement

fixed_throughput = summary["fixed"]["throughput"]["mean"]
dqn_throughput = summary["dqn"]["throughput"]["mean"]

throughput_improvement = (
    (dqn_throughput - fixed_throughput) /
    max(abs(fixed_throughput), 1e-9)
) * 100

print(
    f"Throughput improvement: "
    f"{throughput_improvement:.2f}%"
)


# ----------------------------------------
# SAVE SUMMARY
# ----------------------------------------

with open(
    SUMMARY_PATH,
    "w",
    newline=""
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "Controller",
        "Metric",
        "Mean",
        "Standard Deviation"
    ])

    for controller in ["fixed", "dqn"]:

        for metric, values in summary[controller].items():

            writer.writerow([
                controller,
                metric,
                values["mean"],
                values["std"]
            ])


print("\nDetailed results saved to:")
print(DETAIL_PATH)

print("\nSummary saved to:")
print(SUMMARY_PATH)

print("\nHigh-traffic evaluation completed!")
