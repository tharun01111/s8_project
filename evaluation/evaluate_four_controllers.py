
import sys
import csv
import statistics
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
    HIGH_SUMO_CONFIG,
    NORMAL_MODEL_PATH,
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

HIGH_CONFIG = HIGH_SUMO_CONFIG

RESULTS_DIR = EVALUATION_RESULTS_DIR
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DETAIL_PATH = (
    RESULTS_DIR / "four_controller_details.csv"
)

SUMMARY_PATH = (
    RESULTS_DIR / "four_controller_summary.csv"
)

SEEDS = [11, 22, 33, 44, 55]

STATE_SIZE = 10
ACTION_SIZE = 4


# ----------------------------------------
# VERIFY MODELS
# ----------------------------------------

model_paths = [
    NORMAL_MODEL,
    HIGH_MODEL,
    DURATION_AWARE_MODEL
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


# ----------------------------------------
# RUN ONE EXPERIMENT
# ----------------------------------------

def run_experiment(controller, seed):

    # Use the same undiscounted evaluation environment
    # for every controller.
    env = TrafficEnv(
        use_gui=False,
        config_file=HIGH_CONFIG,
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

            else:

                raise ValueError(
                    "Unknown controller: " + controller
                )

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
    "duration_aware_dqn"
]

for seed in SEEDS:

    print("\n================================")
    print("EVALUATION SEED:", seed)
    print("================================")

    for controller in controllers:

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
            "std": statistics.stdev(values)
        }


# ----------------------------------------
# DISPLAY RESULTS
# ----------------------------------------

print("\n========== FOUR CONTROLLER RESULTS ==========\n")

print(
    f"{'Metric':<23}"
    f"{'Fixed':>17}"
    f"{'Normal DQN':>19}"
    f"{'High DQN':>19}"
    f"{'Duration DQN':>19}"
)

print("-" * 97)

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

print("\nFour-controller evaluation completed!")
