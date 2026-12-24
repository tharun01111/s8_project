
import sys
import csv
import statistics
from pathlib import Path

import traci

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.environment.traffic_env import TrafficEnv
from src.agents.dqn_agent import DQNAgent
from src.utils.paths import (
    DIAGNOSTICS_RESULTS_DIR,
    HIGH_MODEL_PATH,
    HIGH_SUMO_CONFIG,
    NORMAL_MODEL_PATH,
)


# ----------------------------------------
# CONFIGURATION
# ----------------------------------------

BASE_DIR = PROJECT_ROOT

NORMAL_MODEL = NORMAL_MODEL_PATH

HIGH_MODEL = HIGH_MODEL_PATH

HIGH_CONFIG = HIGH_SUMO_CONFIG

RESULTS_DIR = DIAGNOSTICS_RESULTS_DIR
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DETAIL_PATH = RESULTS_DIR / "directional_details.csv"

SUMMARY_PATH = RESULTS_DIR / "directional_summary.csv"

SEEDS = [11, 22, 33, 44, 55]

STATE_SIZE = 10
ACTION_SIZE = 4

DIRECTIONS = ["north", "south", "east", "west"]


# ----------------------------------------
# DIAGNOSTIC ENVIRONMENT
# ----------------------------------------

class DirectionalTrafficEnv(TrafficEnv):

    def reset(self, seed=None, options=None):

        # Reset diagnostic measurements before SUMO starts.
        self.direction_queue_sum = {
            direction: 0.0 for direction in DIRECTIONS
        }

        self.direction_vehicle_sum = {
            direction: 0.0 for direction in DIRECTIONS
        }

        self.direction_waiting_sum = {
            direction: 0.0 for direction in DIRECTIONS
        }

        self.direction_vehicle_seconds = {
            direction: 0 for direction in DIRECTIONS
        }

        self.direction_queue_cap_seconds = {
            direction: 0 for direction in DIRECTIONS
        }

        self.direction_vehicle_cap_seconds = {
            direction: 0 for direction in DIRECTIONS
        }

        self.direction_sample_seconds = {
            direction: 0 for direction in DIRECTIONS
        }

        self._last_diagnostic_time = None

        # Track actual observations supplied to the agents.
        self.observation_samples = 0

        self.queue_observation_cap = {
            direction: 0 for direction in DIRECTIONS
        }

        self.vehicle_observation_cap = {
            direction: 0 for direction in DIRECTIONS
        }

        return super().reset(seed=seed, options=options)

    def get_traffic_metrics(self):

        metrics = super().get_traffic_metrics()

        current_time = traci.simulation.getTime()

        # Avoid counting repeated metric calls at the same
        # simulation time (for example, get_observation()).
        if current_time == self._last_diagnostic_time:
            return metrics

        self._last_diagnostic_time = current_time

        for index, direction in enumerate(DIRECTIONS):

            lane = self.incoming_lanes[direction]

            queue = metrics["queues"][index]
            vehicle_count = metrics["vehicles"][index]

            vehicle_ids = traci.lane.getLastStepVehicleIDs(lane)

            waiting_sum = sum(
                traci.vehicle.getWaitingTime(vehicle_id)
                for vehicle_id in vehicle_ids
            )

            self.direction_queue_sum[direction] += queue

            self.direction_vehicle_sum[direction] += vehicle_count

            self.direction_waiting_sum[direction] += waiting_sum

            self.direction_vehicle_seconds[direction] += vehicle_count

            self.direction_sample_seconds[direction] += 1

            # Check whether raw values reach the normalization cap.
            if queue >= 30:
                self.direction_queue_cap_seconds[direction] += 1

            if vehicle_count >= 30:
                self.direction_vehicle_cap_seconds[direction] += 1

        return metrics

    def get_observation(self):

        observation = super().get_observation()

        self.observation_samples += 1

        for index, direction in enumerate(DIRECTIONS):

            # Observation indices 0-3: normalized queues.
            if observation[index] >= 1.0:
                self.queue_observation_cap[direction] += 1

            # Observation indices 4-7: normalized vehicle counts.
            if observation[index + 4] >= 1.0:
                self.vehicle_observation_cap[direction] += 1

        return observation

    def get_directional_metrics(self):

        results = []

        for direction in DIRECTIONS:

            seconds = max(
                self.direction_sample_seconds[direction], 1
            )

            vehicle_seconds = self.direction_vehicle_seconds[direction]

            # Vehicle-time weighted mean of current waiting times.
            if vehicle_seconds > 0:
                mean_waiting = (
                    self.direction_waiting_sum[direction]
                    / vehicle_seconds
                )
            else:
                mean_waiting = 0.0

            results.append({

                "direction": direction,

                "average_queue": (
                    self.direction_queue_sum[direction] / seconds
                ),

                "average_vehicles": (
                    self.direction_vehicle_sum[direction] / seconds
                ),

                "mean_current_waiting": mean_waiting,

                "queue_30plus_seconds_pct": (
                    self.direction_queue_cap_seconds[direction]
                    / seconds * 100
                ),

                "vehicles_30plus_seconds_pct": (
                    self.direction_vehicle_cap_seconds[direction]
                    / seconds * 100
                ),

                "queue_observation_cap_pct": (
                    self.queue_observation_cap[direction]
                    / max(self.observation_samples, 1) * 100
                ),

                "vehicle_observation_cap_pct": (
                    self.vehicle_observation_cap[direction]
                    / max(self.observation_samples, 1) * 100
                ),

                "vehicle_seconds": vehicle_seconds,

                "sample_seconds": seconds
            })

        return results


# ----------------------------------------
# VERIFY MODELS
# ----------------------------------------

for path in [NORMAL_MODEL, HIGH_MODEL]:

    if not path.exists():
        raise FileNotFoundError(
            "Model not found: " + str(path)
        )


# ----------------------------------------
# LOAD BOTH DQN MODELS
# ----------------------------------------

normal_agent = DQNAgent(
    state_size=STATE_SIZE,
    action_size=ACTION_SIZE
)

normal_agent.load(NORMAL_MODEL)


high_agent = DQNAgent(
    state_size=STATE_SIZE,
    action_size=ACTION_SIZE
)

high_agent.load(HIGH_MODEL)


# ----------------------------------------
# RUN ONE EXPERIMENT
# ----------------------------------------

def run_experiment(controller, seed):

    env = DirectionalTrafficEnv(
        use_gui=False,
        config_file=HIGH_CONFIG
    )

    try:

        state, info = env.reset(seed=seed)

        total_reward = 0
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

        episode_metrics = env.get_episode_metrics()

        directional_metrics = env.get_directional_metrics()

        return {
            "controller": controller,
            "seed": seed,
            "total_reward": total_reward,
            "average_queue": episode_metrics["average_queue"],
            "average_waiting": episode_metrics["average_waiting"],
            "throughput": episode_metrics["throughput"],
            "simulation_seconds": episode_metrics["simulation_seconds"],
            "directional_metrics": directional_metrics
        }

    finally:

        env.close()


# ----------------------------------------
# RUN FIVE-SEED EVALUATION
# ----------------------------------------

all_results = []
directional_results = []

controllers = [
    "fixed",
    "normal_dqn",
    "high_dqn"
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
            f"Throughput: {result['throughput']}"
        )

        for direction_result in result["directional_metrics"]:

            row = {
                "controller": controller,
                "seed": seed,
                **direction_result
            }

            directional_results.append(row)

            print(
                f"  {direction_result['direction'].upper():<6} "
                f"Queue: {direction_result['average_queue']:.2f} | "
                f"Vehicles: {direction_result['average_vehicles']:.2f} | "
                f"Waiting: {direction_result['mean_current_waiting']:.2f} | "
                f"Queue cap: {direction_result['queue_observation_cap_pct']:.1f}% | "
                f"Vehicle cap: {direction_result['vehicle_observation_cap_pct']:.1f}%"
            )


# ----------------------------------------
# SAVE DIRECTIONAL DETAILS
# ----------------------------------------

with open(DETAIL_PATH, "w", newline="") as file:

    fieldnames = [
        "controller",
        "seed",
        "direction",
        "average_queue",
        "average_vehicles",
        "mean_current_waiting",
        "queue_30plus_seconds_pct",
        "vehicles_30plus_seconds_pct",
        "queue_observation_cap_pct",
        "vehicle_observation_cap_pct",
        "vehicle_seconds",
        "sample_seconds"
    ]

    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames
    )

    writer.writeheader()
    writer.writerows(directional_results)


# ----------------------------------------
# CALCULATE DIRECTIONAL SUMMARY
# ----------------------------------------

summary_rows = []

for controller in controllers:

    for direction in DIRECTIONS:

        rows = [
            row for row in directional_results
            if (
                row["controller"] == controller
                and row["direction"] == direction
            )
        ]

        for metric in [
            "average_queue",
            "average_vehicles",
            "mean_current_waiting",
            "queue_observation_cap_pct",
            "vehicle_observation_cap_pct"
        ]:

            values = [row[metric] for row in rows]

            summary_rows.append({

                "controller": controller,
                "direction": direction,
                "metric": metric,
                "mean": statistics.mean(values),
                "std": (
                    statistics.stdev(values)
                    if len(values) > 1 else 0.0
                )
            })


# ----------------------------------------
# SAVE DIRECTIONAL SUMMARY
# ----------------------------------------

with open(SUMMARY_PATH, "w", newline="") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "controller",
            "direction",
            "metric",
            "mean",
            "std"
        ]
    )

    writer.writeheader()
    writer.writerows(summary_rows)


# ----------------------------------------
# FINAL OUTPUT
# ----------------------------------------

print("\n========================================")
print("DIRECTIONAL DIAGNOSTIC COMPLETED")
print("========================================")

print("\nDetailed results:", DETAIL_PATH)
print("Directional summary:", SUMMARY_PATH)

print("\nAll original models and evaluation files remain unchanged.")
