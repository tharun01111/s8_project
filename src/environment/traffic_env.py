
import os
from pathlib import Path

import numpy as np
import gymnasium as gym
from gymnasium import spaces
import traci

from src.utils.paths import (
    NORMAL_SUMO_CONFIG,
    PROJECT_ROOT,
    resolve_project_path
)


class TrafficEnv(gym.Env):

    metadata = {"render_modes": []}

    # ====================================
    # INITIALIZATION
    # ====================================

    def __init__(
        self,
        use_gui=False,
        config_file=None,
        discounted_rewards=False,
        gamma_per_second=(0.99 ** (1 / 10))
    ):

        super().__init__()

        # Project directory
        self.project_dir = str(PROJECT_ROOT)

        # SUMO configuration
        self.sumo_home = os.environ.get(
            "SUMO_HOME",
            r"C:\Program Files\SUMO"
        )

        self.sumo_binary = str(
            Path(self.sumo_home)
            / "bin"
            / ("sumo-gui.exe" if use_gui else "sumo.exe")
        )

        # Resolve SUMO configuration path
        resolved_config = (
            NORMAL_SUMO_CONFIG
            if config_file is None
            else resolve_project_path(config_file)
        )

        self.config_file = str(resolved_config)

        # Validate SUMO executable
        if not os.path.exists(self.sumo_binary):
            raise FileNotFoundError(
                "SUMO executable not found: " + self.sumo_binary
            )

        # Validate SUMO configuration
        if not os.path.exists(self.config_file):
            raise FileNotFoundError(
                "SUMO configuration not found: " + self.config_file
            )

        self.use_gui = use_gui
        self.discounted_rewards = discounted_rewards
        self.gamma_per_second = gamma_per_second
        self.simulation_end = 1200

        # Traffic monitoring
        self.incoming_lanes = {
            "north": "north_in_0",
            "south": "south_in_0",
            "east": "east_in_0",
            "west": "west_in_0"
        }

        # Action space
        self.action_space = spaces.Discrete(4)

        # Observation space
        self.observation_space = spaces.Box(
            low=0,
            high=1,
            shape=(10,),
            dtype=np.float32
        )

        # Traffic signal timing
        self.min_green = 10
        self.max_green = 60

        self.yellow_duration = 3
        self.all_red_duration = 1

        self.green_durations = {
            0: 5,
            1: 10,
            2: 0,
            3: 15
        }

        self.connected = False

    # ====================================
    # 1. START SIMULATION
    # ====================================

    def reset(self, seed=None, options=None):

        super().reset(seed=seed)

        self.close()

        command = [
            self.sumo_binary,
            "-c", self.config_file,
            "--seed", str(seed if seed is not None else 42),
            "--no-step-log", "true",
            "--duration-log.disable", "true"
        ]

        if self.use_gui:
            command.extend(["--delay", "100"])

        traci.start(command, numRetries=10)

        self.connected = True
        self.simulation_steps = 0

        # Episode-level performance statistics
        self.episode_queue_sum = 0.0
        self.episode_waiting_sum = 0.0
        self.episode_seconds = 0
        self.episode_throughput = 0

        self.elapsed_green = 0

        # Identify traffic light
        traffic_lights = traci.trafficlight.getIDList()

        if not traffic_lights:
            self.close()
            raise RuntimeError("No traffic light found!")

        self.tls_id = traffic_lights[0]

        controlled_links = (
            traci.trafficlight.getControlledLinks(self.tls_id)
        )

        self.horizontal_links = []
        self.vertical_links = []

        # Identify signal groups
        for index, link_group in enumerate(controlled_links):

            for connection in link_group:

                incoming_lane = connection[0]
                incoming_edge = incoming_lane.rsplit("_", 1)[0]

                if incoming_edge in ["west_in", "east_in"]:

                    self.horizontal_links.append(index)
                    break

                elif incoming_edge in ["north_in", "south_in"]:

                    self.vertical_links.append(index)
                    break

        self.horizontal_links = sorted(
            set(self.horizontal_links)
        )

        self.vertical_links = sorted(
            set(self.vertical_links)
        )

        if not self.horizontal_links or not self.vertical_links:
            self.close()
            raise RuntimeError(
                "Could not identify traffic signal groups."
            )

        # Begin with North-South green
        self.phase = 0

        self.set_signal(self.vertical_links)

        traci.simulationStep()

        self.simulation_steps += 1
        self.elapsed_green = 1

        # Record initial simulation measurements
        metrics = self.get_traffic_metrics()

        self.episode_queue_sum += metrics["total_queue"]
        self.episode_waiting_sum += metrics["average_waiting"]
        self.episode_seconds += 1

        self.episode_throughput += len(
            traci.simulation.getArrivedIDList()
        )

        observation = self.get_observation()

        info = {
            "simulation_time": traci.simulation.getTime()
        }

        return observation, info

    # ====================================
    # 2. CONTROL TRAFFIC SIGNAL
    # ====================================

    def set_signal(self, green_links):

        total_links = len(
            traci.trafficlight.getControlledLinks(self.tls_id)
        )

        state = ["r"] * total_links

        for index in green_links:
            state[index] = "G"

        traci.trafficlight.setRedYellowGreenState(
            self.tls_id,
            "".join(state)
        )

    def set_yellow(self, green_links):

        total_links = len(
            traci.trafficlight.getControlledLinks(self.tls_id)
        )

        state = ["r"] * total_links

        for index in green_links:
            state[index] = "y"

        traci.trafficlight.setRedYellowGreenState(
            self.tls_id,
            "".join(state)
        )

    def get_current_links(self):

        if self.phase == 0:
            return self.vertical_links

        return self.horizontal_links

    def get_other_links(self):

        if self.phase == 0:
            return self.horizontal_links

        return self.vertical_links

    # ====================================
    # 3. COLLECT TRAFFIC INFORMATION
    # ====================================

    def get_traffic_metrics(self):

        total_queue = 0
        total_waiting = 0
        vehicle_count = 0

        queues = []
        vehicles = []

        for direction, lane in self.incoming_lanes.items():

            count = traci.lane.getLastStepVehicleNumber(lane)

            queue = traci.lane.getLastStepHaltingNumber(lane)

            vehicle_ids = traci.lane.getLastStepVehicleIDs(lane)

            waiting = sum(
                traci.vehicle.getWaitingTime(vehicle_id)
                for vehicle_id in vehicle_ids
            )

            queues.append(queue)
            vehicles.append(count)

            total_queue += queue
            total_waiting += waiting
            vehicle_count += count

        if vehicle_count > 0:
            average_waiting = total_waiting / vehicle_count
        else:
            average_waiting = 0

        return {
            "queues": queues,
            "vehicles": vehicles,
            "total_queue": total_queue,
            "total_waiting": total_waiting,
            "average_waiting": average_waiting
        }

    # ====================================
    # 4. CREATE OBSERVATION
    # ====================================

    def get_observation(self):

        metrics = self.get_traffic_metrics()

        queues = np.array(
            metrics["queues"],
            dtype=np.float32
        )

        vehicles = np.array(
            metrics["vehicles"],
            dtype=np.float32
        )

        # Normalize traffic measurements
        queues = np.clip(queues / 30.0, 0, 1)
        vehicles = np.clip(vehicles / 30.0, 0, 1)

        phase_value = float(self.phase)

        elapsed_value = min(
            self.elapsed_green / self.max_green,
            1.0
        )

        observation = np.concatenate([
            queues,
            vehicles,
            np.array([
                phase_value,
                elapsed_value
            ], dtype=np.float32)
        ])

        return observation.astype(np.float32)

    # ====================================
    # 5. ADVANCE SIMULATION
    # ====================================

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

            queue_sum += metrics["total_queue"]
            waiting_sum += metrics["average_waiting"]

            # Accumulate per-second discounted reward for the
            # duration-aware experiment.
            if self.discounted_rewards and hasattr(self, "_step_reward"):

                per_second_reward = -(
                    metrics["total_queue"]
                    + 0.1 * metrics["average_waiting"]
                )

                self._step_reward += (
                    (self.gamma_per_second ** self._step_elapsed_seconds)
                    * per_second_reward
                )

                self._step_elapsed_seconds += 1

            # Record episode-level measurements
            self.episode_queue_sum += metrics["total_queue"]
            self.episode_waiting_sum += metrics["average_waiting"]
            self.episode_seconds += 1

            # Count completed vehicle journeys
            self.episode_throughput += len(
                traci.simulation.getArrivedIDList()
            )

            steps += 1

        return queue_sum, waiting_sum, steps

    # ====================================
    # 6. SWITCH TRAFFIC DIRECTION
    # ====================================

    def switch_direction(self):

        queue_sum = 0
        waiting_sum = 0
        total_steps = 0

        current_links = self.get_current_links()
        other_links = self.get_other_links()

        # Yellow transition
        self.set_yellow(current_links)

        q, w, steps = self.advance_simulation(
            self.yellow_duration
        )

        queue_sum += q
        waiting_sum += w
        total_steps += steps

        if traci.simulation.getTime() >= self.simulation_end:
            return queue_sum, waiting_sum, total_steps

        # All-red clearance
        total_links = len(
            traci.trafficlight.getControlledLinks(self.tls_id)
        )

        traci.trafficlight.setRedYellowGreenState(
            self.tls_id,
            "r" * total_links
        )

        q, w, steps = self.advance_simulation(
            self.all_red_duration
        )

        queue_sum += q
        waiting_sum += w
        total_steps += steps

        if traci.simulation.getTime() >= self.simulation_end:
            return queue_sum, waiting_sum, total_steps

        # Switch direction
        self.phase = 1 - self.phase
        self.elapsed_green = 0

        self.set_signal(other_links)

        return queue_sum, waiting_sum, total_steps

    # ====================================
    # 7. EXECUTE ACTION
    # ====================================

    def step(self, action):

        action = int(action)

        if not self.action_space.contains(action):
            raise ValueError("Invalid traffic action!")

        # Reset reward and duration counters for this decision.
        self._step_reward = 0.0
        self._step_elapsed_seconds = 0

        queue_total = 0
        waiting_total = 0
        elapsed_total = 0

        # --------------------------------
        # REQUEST TO SWITCH DIRECTION
        # --------------------------------

        if action == 2:

            # Enforce minimum green time
            if self.elapsed_green < self.min_green:

                remaining_green = (
                    self.min_green - self.elapsed_green
                )

                q, w, steps = self.advance_simulation(
                    remaining_green
                )

                queue_total += q
                waiting_total += w
                elapsed_total += steps

                self.elapsed_green += steps

            # Switch only if simulation is still running
            if traci.simulation.getTime() < self.simulation_end:

                q, w, steps = self.switch_direction()

                queue_total += q
                waiting_total += w
                elapsed_total += steps

        # --------------------------------
        # CONTINUE CURRENT GREEN
        # --------------------------------

        else:

            requested_duration = self.green_durations[action]

            remaining_green = max(
                0,
                self.max_green - self.elapsed_green
            )

            actual_duration = min(
                requested_duration,
                remaining_green
            )

            q, w, steps = self.advance_simulation(
                actual_duration
            )

            queue_total += q
            waiting_total += w
            elapsed_total += steps

            self.elapsed_green += steps

            # Automatically switch at maximum green
            if (
                self.elapsed_green >= self.max_green
                and traci.simulation.getTime() < self.simulation_end
            ):

                q, w, steps = self.switch_direction()

                queue_total += q
                waiting_total += w
                elapsed_total += steps

        # --------------------------------
        # CALCULATE REWARD
        # --------------------------------

        average_queue = queue_total / max(elapsed_total, 1)

        average_waiting = waiting_total / max(elapsed_total, 1)

        # Penalize congestion over actual simulated duration
        if self.discounted_rewards:
            reward = self._step_reward
        else:
            reward = -(queue_total + 0.1 * waiting_total)

        # --------------------------------
        # RETURN OBSERVATION
        # --------------------------------

        observation = self.get_observation()

        terminated = False

        truncated = (
            traci.simulation.getTime() >= self.simulation_end
        )

        info = {
            "queue": average_queue,
            "waiting_time": average_waiting,
            "phase": self.phase,
            "elapsed_green": self.elapsed_green,
            "duration_seconds": elapsed_total,
            "simulation_time": traci.simulation.getTime()
        }

        return (
            observation,
            float(reward),
            terminated,
            truncated,
            info
        )

    # ====================================
    # 8. EPISODE METRICS
    # ====================================

    def get_episode_metrics(self):

        seconds = max(self.episode_seconds, 1)

        return {
            "average_queue": (
                self.episode_queue_sum / seconds
            ),

            "average_waiting": (
                self.episode_waiting_sum / seconds
            ),

            "throughput": self.episode_throughput,

            "simulation_seconds": self.episode_seconds
        }

    # ====================================
    # 9. CLOSE SIMULATION
    # ====================================

    def close(self):

        if self.connected:

            try:
                traci.close()
            except Exception:
                pass

            self.connected = False
