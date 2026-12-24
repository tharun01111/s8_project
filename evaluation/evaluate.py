
import sys
import csv
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.environment.traffic_env import TrafficEnv
from src.agents.dqn_agent import DQNAgent
from src.utils.paths import EVALUATION_RESULTS_DIR, NORMAL_MODEL_PATH


# ----------------------------------------
# CONFIGURATION
# ----------------------------------------

BASE_DIR = PROJECT_ROOT

MODEL_PATH = NORMAL_MODEL_PATH

RESULTS_DIR = EVALUATION_RESULTS_DIR

CSV_PATH = RESULTS_DIR / "evaluation_results.csv"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

STATE_SIZE = 10
ACTION_SIZE = 4

SEED = 42


# ----------------------------------------
# RUN ONE EXPERIMENT
# ----------------------------------------

def run_experiment(controller):

    env = TrafficEnv(use_gui=False)

    try:

        state, info = env.reset(seed=SEED)

        total_reward = 0

        queue_sum = 0
        waiting_sum = 0
        total_seconds = 0

        action_count = 0
        done = False

        # Fixed-time controller uses:
        # 10 seconds + 10 seconds + switch

        fixed_actions = [1, 1, 2]
        fixed_index = 0

        previous_time = info["simulation_time"]

        while not done:

            # Select controller action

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

                raise ValueError("Unknown controller")

            # Execute action

            next_state, reward, terminated, truncated, info = (
                env.step(action)
            )

            done = terminated or truncated

            # Actual simulated duration of this action

            current_time = info["simulation_time"]

            duration = current_time - previous_time

            # Weight action-level averages by actual duration

            queue_sum += info["queue"] * duration

            waiting_sum += info["waiting_time"] * duration

            total_seconds += duration

            total_reward += reward

            action_count += 1

            state = next_state

            previous_time = current_time

        # Calculate per-second averages

        average_queue = queue_sum / max(total_seconds, 1)

        average_waiting = waiting_sum / max(total_seconds, 1)

        return {
            "controller": controller,
            "total_reward": total_reward,
            "average_queue": average_queue,
            "average_waiting": average_waiting,
            "simulation_seconds": total_seconds,
            "actions": action_count
        }

    finally:

        env.close()


# ----------------------------------------
# LOAD TRAINED DQN MODEL
# ----------------------------------------

if not MODEL_PATH.exists():

    raise FileNotFoundError(
        "Trained DQN model not found: " + str(MODEL_PATH)
    )

agent = DQNAgent(
    state_size=STATE_SIZE,
    action_size=ACTION_SIZE
)

agent.load(MODEL_PATH)

# ----------------------------------------
# EVALUATE BOTH CONTROLLERS
# ----------------------------------------

print("\nStarting fixed-time evaluation...\n")

fixed_results = run_experiment("fixed")

print("\nStarting trained DQN evaluation...\n")

dqn_results = run_experiment("dqn")


# ----------------------------------------
# DISPLAY RESULTS
# ----------------------------------------

print("\n========== EVALUATION RESULTS ==========\n")

print(
    f"{'Metric':<25}"
    f"{'Fixed-Time':>15}"
    f"{'DQN':>15}"
)

print("-" * 55)

print(
    f"{'Average Queue':<25}"
    f"{fixed_results['average_queue']:>15.3f}"
    f"{dqn_results['average_queue']:>15.3f}"
)

print(
    f"{'Average Waiting':<25}"
    f"{fixed_results['average_waiting']:>15.3f}"
    f"{dqn_results['average_waiting']:>15.3f}"
)

print(
    f"{'Total Reward':<25}"
    f"{fixed_results['total_reward']:>15.2f}"
    f"{dqn_results['total_reward']:>15.2f}"
)

print(
    f"{'Actions':<25}"
    f"{fixed_results['actions']:>15}"
    f"{dqn_results['actions']:>15}"
)

print("\n========================================")


# ----------------------------------------
# CALCULATE IMPROVEMENT
# ----------------------------------------

queue_improvement = (
    (fixed_results["average_queue"] -
     dqn_results["average_queue"])
    / max(fixed_results["average_queue"], 1e-9)
) * 100

waiting_improvement = (
    (fixed_results["average_waiting"] -
     dqn_results["average_waiting"])
    / max(fixed_results["average_waiting"], 1e-9)
) * 100

print("\nDQN PERFORMANCE IMPROVEMENT")

print(f"Queue reduction: {queue_improvement:.2f}%")

print(f"Waiting time reduction: {waiting_improvement:.2f}%")


# ----------------------------------------
# SAVE RESULTS
# ----------------------------------------

with open(
    CSV_PATH,
    mode="w",
    newline=""
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "Controller",
        "Total Reward",
        "Average Queue",
        "Average Waiting Time",
        "Simulation Seconds",
        "Actions"
    ])

    for result in [fixed_results, dqn_results]:

        writer.writerow([
            result["controller"],
            result["total_reward"],
            result["average_queue"],
            result["average_waiting"],
            result["simulation_seconds"],
            result["actions"]
        ])

print("\nEvaluation results saved to:")
print(CSV_PATH)
