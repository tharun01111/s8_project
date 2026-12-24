
import sys
import csv
import statistics
from pathlib import Path

import numpy as np
import torch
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

ACTION_PATH = RESULTS_DIR / "action_diagnostics.csv"

PHASE_PATH = RESULTS_DIR / "phase_discharge_diagnostics.csv"

CROSSING_PATH = RESULTS_DIR / "directional_discharge_diagnostics.csv"

SEEDS = [11, 22, 33, 44, 55]

CONTROLLERS = ["fixed", "normal_dqn", "high_dqn"]

DIRECTIONS = ["north", "south", "east", "west"]

INCOMING = {
    "north": "north_in",
    "south": "south_in",
    "east": "east_in",
    "west": "west_in"
}

OUTGOING = {
    "north": "south_out",
    "south": "north_out",
    "east": "west_out",
    "west": "east_out"
}

STATE_SIZE = 10
ACTION_SIZE = 4

ACTION_NAMES = {
    0: "Continue 5 sec",
    1: "Continue 10 sec",
    2: "Request switch",
    3: "Continue 15 sec"
}


# ==========================================
# DIAGNOSTIC ENVIRONMENT
# ==========================================

class ActionDiagnosticEnv(TrafficEnv):

    def reset(self, seed=None, options=None):

        self.active_action = None

        self.action_records = []

        self.vehicle_tracks = {}

        self.crossing_totals = {
            d: 0 for d in DIRECTIONS
        }

        self.phase_stats = {
            phase: {
                "seconds": 0,
                "queue_sum": {
                    d: 0.0 for d in DIRECTIONS
                },
                "crossings": {
                    d: 0 for d in DIRECTIONS
                }
            }
            for phase in ["NS", "EW", "TRANSITION"]
        }

        observation, info = super().reset(
            seed=seed,
            options=options
        )

        # Capture vehicles present after initial simulation step.
        metrics = self.get_traffic_metrics()
        self.record_diagnostics(metrics, 0)

        return observation, info

    def record_diagnostics(self, metrics, delta_time):

        # ----------------------------------
        # IDENTIFY ACTUAL SIGNAL STATE
        # ----------------------------------

        state = traci.trafficlight.getRedYellowGreenState(
            self.tls_id
        )

        ns_green = any(
            state[index] in ("G", "g")
            for index in self.vertical_links
        )

        ew_green = any(
            state[index] in ("G", "g")
            for index in self.horizontal_links
        )

        if ns_green:
            active_phase = "NS"

        elif ew_green:
            active_phase = "EW"

        else:
            active_phase = "TRANSITION"

        # ----------------------------------
        # RECORD QUEUE BY PHASE
        # ----------------------------------

        if delta_time > 0:

            phase_data = self.phase_stats[active_phase]

            phase_data["seconds"] += delta_time

            for index, direction in enumerate(DIRECTIONS):

                phase_data["queue_sum"][direction] += (
                    metrics["queues"][index] * delta_time
                )

        # ----------------------------------
        # TRACK VEHICLES AND CROSSINGS
        # ----------------------------------

        current_time = traci.simulation.getTime()

        active_ids = traci.vehicle.getIDList()

        for vehicle_id in active_ids:

            road_id = traci.vehicle.getRoadID(vehicle_id)

            # First observation on an incoming road.

            if vehicle_id not in self.vehicle_tracks:

                for direction in DIRECTIONS:

                    if road_id == INCOMING[direction]:

                        self.vehicle_tracks[vehicle_id] = {
                            "direction": direction,
                            "crossed": False,
                            "start_time": current_time
                        }

                        break

            if vehicle_id not in self.vehicle_tracks:
                continue

            record = self.vehicle_tracks[vehicle_id]

            if record["crossed"]:
                continue

            direction = record["direction"]

            # Detect actual crossing onto the outgoing road.

            if road_id == OUTGOING[direction]:

                record["crossed"] = True

                self.crossing_totals[direction] += 1

                self.phase_stats[active_phase][
                    "crossings"
                ][direction] += 1

    # --------------------------------------
    # RECORD EVERY SIMULATION SECOND
    # --------------------------------------

    def advance_simulation(self, duration):

        queue_sum = 0
        waiting_sum = 0
        steps = 0

        for _ in range(duration):

            if traci.simulation.getTime() >= self.simulation_end:
                break

            traci.simulationStep()

            self.simulation_steps += 1

            metrics = self.get_traffic_metrics()

            self.record_diagnostics(metrics, 1)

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

    # --------------------------------------
    # RECORD EACH AGENT ACTION
    # --------------------------------------

    def step(self, action):

        action = int(action)

        start_time = traci.simulation.getTime()

        start_phase = self.phase
        start_green = self.elapsed_green

        start_queues = self.get_traffic_metrics()["queues"]

        start_crossings = dict(self.crossing_totals)

        result = super().step(action)

        observation, reward, terminated, truncated, info = result

        end_time = traci.simulation.getTime()

        end_queues = self.get_traffic_metrics()["queues"]

        row = {
            "controller": self.controller_name,
            "seed": self.current_seed,
            "action_number": len(self.action_records) + 1,
            "action": action,
            "action_name": ACTION_NAMES[action],
            "start_time": start_time,
            "end_time": end_time,
            "duration_seconds": end_time - start_time,
            "phase_before": start_phase,
            "phase_after": self.phase,
            "green_elapsed_before": start_green,
            "green_elapsed_after": self.elapsed_green,
            "reward": reward
        }

        for i, direction in enumerate(DIRECTIONS):

            row[f"{direction}_queue_before"] = start_queues[i]

            row[f"{direction}_queue_after"] = end_queues[i]

            row[f"{direction}_queue_change"] = (
                end_queues[i] - start_queues[i]
            )

            row[f"{direction}_crossings"] = (
                self.crossing_totals[direction]
                - start_crossings[direction]
            )

        self.action_records.append(row)

        return result

    # --------------------------------------
    # RETURN PHASE RESULTS
    # --------------------------------------

    def get_phase_results(self):

        results = []

        for phase, data in self.phase_stats.items():

            seconds = data["seconds"]

            for direction in DIRECTIONS:

                results.append({
                    "phase": phase,
                    "direction": direction,
                    "phase_seconds": seconds,
                    "average_queue_during_phase": (
                        data["queue_sum"][direction] / seconds
                        if seconds > 0 else 0
                    ),
                    "crossings_during_phase": (
                        data["crossings"][direction]
                    )
                })

        return results

    # --------------------------------------
    # RETURN CROSSING RESULTS
    # --------------------------------------

    def get_crossing_results(self):

        results = []

        for direction in DIRECTIONS:

            results.append({
                "direction": direction,
                "crossed": self.crossing_totals[direction]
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
# GET Q-VALUES
# ==========================================

def get_q_values(agent, state):

    state_tensor = torch.as_tensor(
        np.asarray(state, dtype=np.float32),
        dtype=torch.float32,
        device=agent.device
    ).unsqueeze(0)

    with torch.no_grad():

        values = agent.policy_network(state_tensor)

    return values.squeeze(0).cpu().numpy().tolist()


# ==========================================
# RUN ONE EXPERIMENT
# ==========================================

def run_experiment(controller, seed):

    env = ActionDiagnosticEnv(
        use_gui=False,
        config_file=HIGH_CONFIG
    )

    try:

        env.controller_name = controller
        env.current_seed = seed

        state, info = env.reset(seed=seed)

        done = False

        fixed_actions = [1, 1, 2]
        fixed_index = 0

        action_rows = []

        while not done:

            if controller == "fixed":

                action = fixed_actions[fixed_index]

                q_values = [None, None, None, None]

                fixed_index = (
                    fixed_index + 1
                ) % len(fixed_actions)

            elif controller == "normal_dqn":

                q_values = get_q_values(
                    normal_agent,
                    state
                )

                action = normal_agent.select_action(
                    state,
                    explore=False
                )

            elif controller == "high_dqn":

                q_values = get_q_values(
                    high_agent,
                    state
                )

                action = high_agent.select_action(
                    state,
                    explore=False
                )

            else:

                raise ValueError(
                    "Unknown controller: " + controller
                )

            previous_record_count = len(env.action_records)

            next_state, reward, terminated, truncated, info = (
                env.step(action)
            )

            # Add Q-values to the action record.

            record = env.action_records[previous_record_count]

            for i in range(ACTION_SIZE):

                record[f"q_value_{i}"] = q_values[i]

            done = terminated or truncated

            state = next_state

        return (
            env.action_records,
            env.get_phase_results(),
            env.get_crossing_results()
        )

    finally:

        env.close()


# ==========================================
# RUN ALL EXPERIMENTS
# ==========================================

all_actions = []
all_phases = []
all_crossings = []

for seed in SEEDS:

    print("\n================================")
    print("SEED:", seed)
    print("================================")

    for controller in CONTROLLERS:

        print("\nController:", controller)

        actions, phases, crossings = run_experiment(
            controller,
            seed
        )

        for row in actions:

            all_actions.append(row)

        for row in phases:

            all_phases.append({
                "controller": controller,
                "seed": seed,
                **row
            })

        for row in crossings:

            all_crossings.append({
                "controller": controller,
                "seed": seed,
                **row
            })

        print("Actions recorded:", len(actions))

        print("Crossings:", {
            row["direction"]: row["crossed"]
            for row in crossings
        })


# ==========================================
# SAVE ACTION DETAILS
# ==========================================

action_fields = [
    "controller",
    "seed",
    "action_number",
    "action",
    "action_name",
    "start_time",
    "end_time",
    "duration_seconds",
    "phase_before",
    "phase_after",
    "green_elapsed_before",
    "green_elapsed_after",
    "reward",
    "q_value_0",
    "q_value_1",
    "q_value_2",
    "q_value_3"
]

for direction in DIRECTIONS:

    action_fields.extend([
        f"{direction}_queue_before",
        f"{direction}_queue_after",
        f"{direction}_queue_change",
        f"{direction}_crossings"
    ])

with open(ACTION_PATH, "w", newline="") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=action_fields
    )

    writer.writeheader()
    writer.writerows(all_actions)


# ==========================================
# SAVE PHASE DETAILS
# ==========================================

with open(PHASE_PATH, "w", newline="") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "controller",
            "seed",
            "phase",
            "direction",
            "phase_seconds",
            "average_queue_during_phase",
            "crossings_during_phase"
        ]
    )

    writer.writeheader()
    writer.writerows(all_phases)


# ==========================================
# SAVE DIRECTIONAL CROSSINGS
# ==========================================

with open(CROSSING_PATH, "w", newline="") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "controller",
            "seed",
            "direction",
            "crossed"
        ]
    )

    writer.writeheader()
    writer.writerows(all_crossings)


# ==========================================
# ACTION SUMMARY
# ==========================================

print("\n==========================================")
print("ACTION FREQUENCY SUMMARY")
print("==========================================")

for controller in CONTROLLERS:

    print("\nController:", controller)

    rows = [
        row for row in all_actions
        if row["controller"] == controller
    ]

    for action in range(ACTION_SIZE):

        selected = [
            row for row in rows
            if row["action"] == action
        ]

        print(
            f"Action {action} ({ACTION_NAMES[action]}): "
            f"{len(selected)} selections"
        )

print("\n==========================================")
print("DIAGNOSTIC COMPLETED")
print("==========================================")

print("Action details:", ACTION_PATH)
print("Phase details:", PHASE_PATH)
print("Directional crossings:", CROSSING_PATH)
