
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

DETAIL_PATH = RESULTS_DIR / "signal_phase_details.csv"

SUMMARY_PATH = RESULTS_DIR / "signal_phase_summary.csv"

SEEDS = [11, 22, 33, 44, 55]

STATE_SIZE = 10
ACTION_SIZE = 4

CONTROLLERS = ["fixed", "normal_dqn", "high_dqn"]


# ==========================================
# DIAGNOSTIC ENVIRONMENT
# ==========================================

class SignalDiagnosticEnv(TrafficEnv):

    def reset(self, seed=None, options=None):

        # Reset diagnostic counters before SUMO starts.

        self.ns_green_seconds = 0
        self.ew_green_seconds = 0
        self.transition_seconds = 0

        self.phase_switches = 0
        self.last_green_phase = None

        self.ns_red_streak = 0
        self.ew_red_streak = 0

        self.max_ns_red_seconds = 0
        self.max_ew_red_seconds = 0

        self.signal_samples = 0

        observation, info = super().reset(
            seed=seed,
            options=options
        )

        # The base reset advances SUMO once.
        # Record that first simulation second.

        self.record_signal_time()

        return observation, info

    def record_signal_time(self):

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

        self.signal_samples += 1

        if ns_green:

            self.ns_green_seconds += 1

            self.ns_red_streak = 0
            self.ew_red_streak += 1

            self.max_ew_red_seconds = max(
                self.max_ew_red_seconds,
                self.ew_red_streak
            )

            if self.last_green_phase not in (None, 0):
                self.phase_switches += 1

            self.last_green_phase = 0

        elif ew_green:

            self.ew_green_seconds += 1

            self.ew_red_streak = 0
            self.ns_red_streak += 1

            self.max_ns_red_seconds = max(
                self.max_ns_red_seconds,
                self.ns_red_streak
            )

            if self.last_green_phase not in (None, 1):
                self.phase_switches += 1

            self.last_green_phase = 1

        else:

            # Yellow or all-red transition.

            self.transition_seconds += 1

            self.ns_red_streak += 1
            self.ew_red_streak += 1

            self.max_ns_red_seconds = max(
                self.max_ns_red_seconds,
                self.ns_red_streak
            )

            self.max_ew_red_seconds = max(
                self.max_ew_red_seconds,
                self.ew_red_streak
            )

    def advance_simulation(self, duration):

        queue_sum = 0
        waiting_sum = 0
        steps = 0

        for _ in range(duration):

            if traci.simulation.getTime() >= self.simulation_end:
                break

            traci.simulationStep()

            self.simulation_steps += 1

            # Record the actual signal state after each second.

            self.record_signal_time()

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

    def get_signal_metrics(self):

        total = max(self.signal_samples, 1)

        return {
            "ns_green_seconds": self.ns_green_seconds,
            "ew_green_seconds": self.ew_green_seconds,
            "transition_seconds": self.transition_seconds,

            "ns_green_pct": (
                self.ns_green_seconds / total * 100
            ),

            "ew_green_pct": (
                self.ew_green_seconds / total * 100
            ),

            "transition_pct": (
                self.transition_seconds / total * 100
            ),

            "phase_switches": self.phase_switches,

            "max_ns_red_seconds": self.max_ns_red_seconds,
            "max_ew_red_seconds": self.max_ew_red_seconds,

            "signal_samples": self.signal_samples
        }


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

    env = SignalDiagnosticEnv(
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

        signal_metrics = env.get_signal_metrics()

        return {
            "controller": controller,
            "seed": seed,
            "total_reward": total_reward,
            **signal_metrics
        }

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

        result = run_experiment(
            controller,
            seed
        )

        all_results.append(result)

        print(
            f"NS Green: {result['ns_green_seconds']} sec | "
            f"EW Green: {result['ew_green_seconds']} sec | "
            f"Transitions: {result['transition_seconds']} sec"
        )

        print(
            f"NS %: {result['ns_green_pct']:.2f} | "
            f"EW %: {result['ew_green_pct']:.2f} | "
            f"Switches: {result['phase_switches']}"
        )

        print(
            f"Max NS red: {result['max_ns_red_seconds']} sec | "
            f"Max EW red: {result['max_ew_red_seconds']} sec"
        )


# ==========================================
# SAVE DETAILED RESULTS
# ==========================================

fieldnames = list(all_results[0].keys())

with open(DETAIL_PATH, "w", newline="") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames
    )

    writer.writeheader()
    writer.writerows(all_results)


# ==========================================
# CALCULATE SUMMARY
# ==========================================

metrics = [
    "ns_green_seconds",
    "ew_green_seconds",
    "transition_seconds",
    "ns_green_pct",
    "ew_green_pct",
    "transition_pct",
    "phase_switches",
    "max_ns_red_seconds",
    "max_ew_red_seconds"
]

summary = []

for controller in CONTROLLERS:

    rows = [
        row for row in all_results
        if row["controller"] == controller
    ]

    for metric in metrics:

        values = [
            row[metric] for row in rows
        ]

        summary.append({
            "controller": controller,
            "metric": metric,
            "mean": statistics.mean(values),
            "std": statistics.stdev(values)
        })


# ==========================================
# SAVE SUMMARY
# ==========================================

with open(SUMMARY_PATH, "w", newline="") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "controller",
            "metric",
            "mean",
            "std"
        ]
    )

    writer.writeheader()
    writer.writerows(summary)


# ==========================================
# PRINT FINAL SUMMARY
# ==========================================

print("\n==========================================")
print("SIGNAL PHASE DIAGNOSTIC SUMMARY")
print("==========================================")

for controller in CONTROLLERS:

    print("\nController:", controller)

    controller_rows = [
        row for row in summary
        if row["controller"] == controller
    ]

    for row in controller_rows:

        print(
            f"{row['metric']:<25} "
            f"{row['mean']:>10.2f} ± {row['std']:.2f}"
        )


print("\nDetailed results:", DETAIL_PATH)
print("Summary results:", SUMMARY_PATH)

print("\nSignal phase diagnostic completed!")
