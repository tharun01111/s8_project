
import argparse
import sys
import csv
import statistics
from collections import Counter
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.environment.traffic_env import TrafficEnv
from src.agents.dqn_agent import DQNAgent
from src.agents.duration_aware_dqn_agent import (
    DurationAwareDQNAgent
)

from src.utils.paths import (
    EVALUATION_RESULTS_DIR,
    HIGH_MODEL_PATH,
    NORMAL_MODEL_PATH,
    NORMAL_SUMO_CONFIG,
    MODELS_DIR
)


# ----------------------------------------
# CONFIGURATION
# ----------------------------------------

NORMAL_MODEL = NORMAL_MODEL_PATH
HIGH_MODEL = HIGH_MODEL_PATH

DURATION_AWARE_MODEL = (
    MODELS_DIR / "duration_aware_dqn_model.pth"
)

RANDOMIZED_MODEL = (
    MODELS_DIR / "dqn_randomized_model.pth"
)

NORMAL_CONFIG = NORMAL_SUMO_CONFIG

BENCHMARK_SEEDS = [2001, 2002, 2003, 2004, 2005]

parser = argparse.ArgumentParser(
    description="Evaluate five controllers on normal traffic."
)
parser.add_argument(
    "--debug",
    action="store_true",
    help="Run seed 2001 only and write outputs to results/evaluation/debug_runs/."
)
args = parser.parse_args()

RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S")

if args.debug:
    SEEDS = [2001]
    RESULTS_DIR = (
        EVALUATION_RESULTS_DIR
        / "debug_runs"
        / f"five_controller_normal_debug_{RUN_ID}"
    )
else:
    SEEDS = BENCHMARK_SEEDS
    RESULTS_DIR = (
        EVALUATION_RESULTS_DIR
        / f"five_controller_normal_{RUN_ID}"
    )

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DETAIL_PATH = (
    RESULTS_DIR / "five_controller_normal_details.csv"
)

SUMMARY_PATH = (
    RESULTS_DIR / "five_controller_normal_summary.csv"
)

STATE_SIZE = 10
ACTION_SIZE = 4


# ----------------------------------------
# VERIFY MODELS
# ----------------------------------------

model_paths = [
    NORMAL_MODEL,
    HIGH_MODEL,
    DURATION_AWARE_MODEL,
    RANDOMIZED_MODEL
]

for path in model_paths:

    if not path.exists():
        raise FileNotFoundError(
            "Model not found: " + str(path)
        )


# ----------------------------------------
# LOAD DQN MODELS
# ----------------------------------------

print("Loading original normal DQN...")

normal_agent = DQNAgent(
    state_size=STATE_SIZE,
    action_size=ACTION_SIZE
)

normal_agent.load(NORMAL_MODEL)


print("\nLoading high-traffic DQN...")

high_agent = DQNAgent(
    state_size=STATE_SIZE,
    action_size=ACTION_SIZE
)

high_agent.load(HIGH_MODEL)


print("\nLoading duration-aware DQN...")

duration_agent = DurationAwareDQNAgent(
    state_size=STATE_SIZE,
    action_size=ACTION_SIZE
)

duration_agent.load(DURATION_AWARE_MODEL)


print("\nLoading randomized DQN...")

randomized_agent = DQNAgent(
    state_size=STATE_SIZE,
    action_size=ACTION_SIZE
)

randomized_agent.load(RANDOMIZED_MODEL)


# ----------------------------------------
# RUN ONE EXPERIMENT
# ----------------------------------------

def run_experiment(controller, seed, action_counter=None):

    # Use the same undiscounted evaluation environment
    # for every controller.
    env = TrafficEnv(
        use_gui=False,
        config_file=NORMAL_CONFIG,
        discounted_rewards=False
    )

    try:

        state, info = env.reset(seed=seed)

        total_reward = 0.0
        done = False

        fixed_actions = [1, 1, 2]
        fixed_index = 0

        while not done:

            if controller == "fixed":

                action = fixed_actions[fixed_index]

                fixed_index = (
                    fixed_index + 1
                ) % len(fixed_actions)

            elif controller == "normal_dqn":

                action = normal_agent.select_action(
                    state,
                    explore=False
                )

            elif controller == "high_dqn":

                action = high_agent.select_action(
                    state,
                    explore=False
                )

            elif controller == "duration_aware_dqn":

                action = duration_agent.select_action(
                    state,
                    explore=False
                )

            elif controller == "randomized_dqn":

                action = randomized_agent.select_action(
                    state,
                    explore=False
                )

            else:

                raise ValueError(
                    "Unknown controller: " + controller
                )

            if action_counter is not None:
                action_counter[action] += 1

            (
                next_state,
                reward,
                terminated,
                truncated,
                info
            ) = env.step(action)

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

controllers = [
    "fixed",
    "normal_dqn",
    "high_dqn",
    "duration_aware_dqn",
    "randomized_dqn"
]

for seed in SEEDS:

    print("\n================================")
    print("EVALUATION SEED:", seed)
    print("================================")

    action_counts = {
        controller: Counter()
        for controller in controllers
    }

    for controller in controllers:

        print("\nController:", controller)

        result = run_experiment(
            controller,
            seed,
            action_counter=action_counts[controller]
        )

        all_results.append(result)

        print(
            f"Queue: {result['average_queue']:.3f} | "
            f"Waiting: {result['average_waiting']:.3f} | "
            f"Throughput: {result['throughput']} | "
            f"Reward: {result['total_reward']:.2f}"
        )

    print("\nACTION DISTRIBUTION")

    for controller, counts in action_counts.items():
        print(f"\n{controller}")
        for action in range(4):
            print(f"Action {action}: {counts[action]}")


# ----------------------------------------
# SAVE INDIVIDUAL RESULTS
# ----------------------------------------

with open(DETAIL_PATH, "w", newline="") as file:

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
# CALCULATE SUMMARY
# ----------------------------------------

summary = {}

for controller in controllers:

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
            "std": (
                statistics.stdev(values)
                if len(values) > 1 else 0.0
            )
        }


# ----------------------------------------
# DISPLAY RESULTS
# ----------------------------------------

print("\n========== FIVE CONTROLLER RESULTS ==========\n")

print(
    f"{'Metric':<23}"
    f"{'Fixed':>17}"
    f"{'Normal DQN':>19}"
    f"{'High DQN':>19}"
    f"{'Duration DQN':>19}"
    f"{'Randomized DQN':>19}"
)

print("-" * 116)

metric_labels = [
    ("average_queue", "Average queue"),
    ("average_waiting", "Average waiting"),
    ("throughput", "Throughput"),
    ("total_reward", "Total reward")
]

for metric, label in metric_labels:

    print(f"\n{label}")

    for controller in controllers:

        values = summary[controller][metric]

        print(
            f"{controller:<23}"
            f"{values['mean']:>10.3f} "
            f"± {values['std']:.3f}"
        )


# ----------------------------------------
# CALCULATE IMPROVEMENT OVER FIXED-TIME
# ----------------------------------------

print("\n========== IMPROVEMENT OVER FIXED-TIME ==========")

for controller in controllers[1:]:

    print("\nController:", controller)

    for metric, label in [
        ("average_queue", "Queue reduction"),
        ("average_waiting", "Waiting reduction")
    ]:

        fixed = summary["fixed"][metric]["mean"]
        current = summary[controller][metric]["mean"]

        improvement = (
            (fixed - current)
            / max(abs(fixed), 1e-9)
        ) * 100

        print(f"{label}: {improvement:.2f}%")


# ----------------------------------------
# SAVE SUMMARY CSV
# ----------------------------------------

with open(SUMMARY_PATH, "w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow([
        "Controller",
        "Metric",
        "Mean",
        "Standard Deviation"
    ])

    for controller in controllers:

        for metric, values in summary[controller].items():

            writer.writerow([
                controller,
                metric,
                values["mean"],
                values["std"]
            ])


print("\nDetailed results saved:", DETAIL_PATH)
print("Summary saved:", SUMMARY_PATH)

print("\nFive-controller evaluation completed!")
