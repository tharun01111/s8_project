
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


# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = PROJECT_ROOT

NORMAL_MODEL = NORMAL_MODEL_PATH

HIGH_MODEL = HIGH_MODEL_PATH

HIGH_CONFIG = HIGH_SUMO_CONFIG

RESULTS_DIR = DIAGNOSTICS_RESULTS_DIR
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DETAIL_PATH = RESULTS_DIR / "vehicle_flow_details.csv"

SUMMARY_PATH = RESULTS_DIR / "vehicle_flow_summary.csv"

SEEDS = [11, 22, 33, 44, 55]

CONTROLLERS = ["fixed", "normal_dqn", "high_dqn"]

DIRECTIONS = {
    "north": {
        "incoming": "north_in",
        "outgoing": "south_out"
    },
    "south": {
        "incoming": "south_in",
        "outgoing": "north_out"
    },
    "east": {
        "incoming": "east_in",
        "outgoing": "west_out"
    },
    "west": {
        "incoming": "west_in",
        "outgoing": "east_out"
    }
}

STATE_SIZE = 10
ACTION_SIZE = 4


# ==========================================
# DIAGNOSTIC ENVIRONMENT
# ==========================================

class VehicleFlowEnv(TrafficEnv):

    def reset(self, seed=None, options=None):

        self.vehicle_records = {}

        self.direction_data = {
            direction: {
                "entered": 0,
                "crossed": 0,
                "travel_times": [],
                "stopped_seconds": [],
                "total_stopped_seconds": 0.0,
                "still_on_approach": 0
            }
            for direction in DIRECTIONS
        }

        self.last_record_time = None

        observation, info = super().reset(
            seed=seed,
            options=options
        )

        # Base reset advances SUMO once.
        # Capture vehicles after that first step.

        self.record_vehicle_states()

        return observation, info

    def record_vehicle_states(self):

        current_time = traci.simulation.getTime()

        if self.last_record_time is None:
            delta_time = 0.0
        else:
            delta_time = current_time - self.last_record_time

        self.last_record_time = current_time

        active_ids = traci.vehicle.getIDList()

        for vehicle_id in active_ids:

            road_id = traci.vehicle.getRoadID(vehicle_id)

            # ----------------------------------
            # FIRST OBSERVATION ON AN APPROACH
            # ----------------------------------

            if vehicle_id not in self.vehicle_records:

                for direction, roads in DIRECTIONS.items():

                    if road_id == roads["incoming"]:

                        self.vehicle_records[vehicle_id] = {
                            "direction": direction,
                            "start_time": current_time,
                            "stopped_seconds": 0.0,
                            "crossed": False
                        }

                        self.direction_data[direction]["entered"] += 1

                        break

            # ----------------------------------
            # TRACK EXISTING VEHICLES
            # ----------------------------------

            if vehicle_id not in self.vehicle_records:
                continue

            record = self.vehicle_records[vehicle_id]

            direction = record["direction"]

            if record["crossed"]:
                continue

            roads = DIRECTIONS[direction]

            # Count stopped time while on incoming road.

            if road_id == roads["incoming"]:

                speed = traci.vehicle.getSpeed(vehicle_id)

                if speed < 0.1:

                    record["stopped_seconds"] += delta_time

            # ----------------------------------
            # DETECT INTERSECTION CROSSING
            # ----------------------------------

            if road_id == roads["outgoing"]:

                record["crossed"] = True

                travel_time = (
                    current_time - record["start_time"]
                )

                stopped_time = record["stopped_seconds"]

                data = self.direction_data[direction]

                data["crossed"] += 1

                data["travel_times"].append(travel_time)

                data["stopped_seconds"].append(stopped_time)

                data["total_stopped_seconds"] += stopped_time

    def advance_simulation(self, duration):

        queue_sum = 0
        waiting_sum = 0
        steps = 0

        for _ in range(duration):

            if traci.simulation.getTime() >= self.simulation_end:
                break

            traci.simulationStep()

            self.simulation_steps += 1

            # Record vehicle movements after each SUMO step.

            self.record_vehicle_states()

            metrics = self.get_traffic_metrics()

            queue_sum += metrics["total_queue"]
            waiting_sum += metrics["average_waiting"]

            self.episode_queue_sum += metrics["total_queue"]
            self.episode_waiting_sum += metrics["average_waiting"]

            self.episode_seconds += 1

            self.episode_throughput += len(
                traci.simulation.getArrivedIDList()
            )

            steps += 1

        return queue_sum, waiting_sum, steps

    def get_vehicle_flow_metrics(self):

        # Count vehicles physically remaining on incoming roads.

        for direction, roads in DIRECTIONS.items():

            lane = roads["incoming"] + "_0"

            self.direction_data[direction][
                "still_on_approach"
            ] = traci.lane.getLastStepVehicleNumber(lane)

        results = []

        for direction, data in self.direction_data.items():

            entered = data["entered"]
            crossed = data["crossed"]

            travel_times = data["travel_times"]
            stopped_times = data["stopped_seconds"]

            results.append({

                "direction": direction,

                "entered": entered,

                "crossed": crossed,

                "entered_not_crossed": entered - crossed,

                "still_on_approach": data["still_on_approach"],

                "crossing_rate_pct": (
                    crossed / entered * 100
                    if entered > 0 else 0.0
                ),

                "average_approach_to_cross_seconds": (
                    statistics.mean(travel_times)
                    if travel_times else 0.0
                ),

                "average_stopped_seconds": (
                    statistics.mean(stopped_times)
                    if stopped_times else 0.0
                ),

                "total_stopped_seconds": (
                    data["total_stopped_seconds"]
                )

            })

        return results


# ==========================================
# LOAD MODELS
# ==========================================

for path in [NORMAL_MODEL, HIGH_MODEL]:

    if not path.exists():

        raise FileNotFoundError(
            "Model not found: " + str(path)
        )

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


# ==========================================
# RUN ONE EXPERIMENT
# ==========================================

def run_experiment(controller, seed):

    env = VehicleFlowEnv(
        use_gui=False,
        config_file=HIGH_CONFIG
    )

    try:

        state, info = env.reset(seed=seed)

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

            done = terminated or truncated

            state = next_state

        return env.get_vehicle_flow_metrics()

    finally:

        env.close()


# ==========================================
# RUN ALL EXPERIMENTS
# ==========================================

all_results = []

for seed in SEEDS:

    print("\n================================")
    print("SEED:", seed)
    print("================================")

    for controller in CONTROLLERS:

        print("\nController:", controller)

        directional_results = run_experiment(
            controller,
            seed
        )

        for result in directional_results:

            row = {
                "controller": controller,
                "seed": seed,
                **result
            }

            all_results.append(row)

            print(
                f"{result['direction']:<7} | "
                f"Entered: {result['entered']:>4} | "
                f"Crossed: {result['crossed']:>4} | "
                f"Remaining: {result['still_on_approach']:>3} | "
                f"Crossing rate: {result['crossing_rate_pct']:.1f}%"
            )

            print(
                f"         Average approach-to-cross: "
                f"{result['average_approach_to_cross_seconds']:.2f}s | "
                f"Stopped: {result['average_stopped_seconds']:.2f}s"
            )


# ==========================================
# SAVE DETAILED RESULTS
# ==========================================

fieldnames = [
    "controller",
    "seed",
    "direction",
    "entered",
    "crossed",
    "entered_not_crossed",
    "still_on_approach",
    "crossing_rate_pct",
    "average_approach_to_cross_seconds",
    "average_stopped_seconds",
    "total_stopped_seconds"
]

with open(DETAIL_PATH, "w", newline="") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames
    )

    writer.writeheader()
    writer.writerows(all_results)


# ==========================================
# AGGREGATE SUMMARY
# ==========================================

METRICS = [
    "entered",
    "crossed",
    "entered_not_crossed",
    "still_on_approach",
    "crossing_rate_pct",
    "average_approach_to_cross_seconds",
    "average_stopped_seconds",
    "total_stopped_seconds"
]

summary = []

for controller in CONTROLLERS:

    for direction in DIRECTIONS:

        rows = [
            row for row in all_results
            if row["controller"] == controller
            and row["direction"] == direction
        ]

        for metric in METRICS:

            values = [
                row[metric] for row in rows
            ]

            summary.append({

                "controller": controller,

                "direction": direction,

                "metric": metric,

                "mean": statistics.mean(values),

                "std": (
                    statistics.stdev(values)
                    if len(values) > 1 else 0.0
                )

            })


# ==========================================
# SAVE SUMMARY
# ==========================================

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
    writer.writerows(summary)


# ==========================================
# FINAL OUTPUT
# ==========================================

print("\n==========================================")
print("VEHICLE FLOW DIAGNOSTIC COMPLETED")
print("==========================================")

print("\nDetailed results:", DETAIL_PATH)

print("Summary results:", SUMMARY_PATH)
