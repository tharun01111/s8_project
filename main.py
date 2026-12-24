import os
from pathlib import Path
import traci
from src.environment.traffic_monitor import TrafficMonitor
from src.utils.paths import NORMAL_SUMO_CONFIG

# ==========================================
# 1. SUMO CONFIGURATION
# ==========================================

SUMO_HOME = Path(os.environ.get("SUMO_HOME", r"C:\Program Files\SUMO"))

SUMO_GUI = str(SUMO_HOME / "bin" / "sumo-gui.exe")

SUMO_CONFIG = str(NORMAL_SUMO_CONFIG)

SIMULATION_END = 900
GREEN_TIME = 20
YELLOW_TIME = 3
ALL_RED_TIME = 1


# ==========================================
# 2. START SUMO
# ==========================================

sumo_command = [
    SUMO_GUI,
    "-c", SUMO_CONFIG,
    "--delay", "100"
]

print("Starting traffic simulation...")

traci.start(sumo_command)

print("Connected to SUMO successfully!")

monitor = TrafficMonitor()

try:

    # ======================================
    # 3. IDENTIFY TRAFFIC LIGHT
    # ======================================

    traffic_lights = traci.trafficlight.getIDList()

    if len(traffic_lights) == 0:
        raise RuntimeError("No traffic light found!")

    tls_id = traffic_lights[0]

    print("Traffic Light ID:", tls_id)

    controlled_links = (
        traci.trafficlight.getControlledLinks(tls_id)
    )

    horizontal_links = []
    vertical_links = []

    for index, link_group in enumerate(controlled_links):

        for connection in link_group:

            incoming_lane = connection[0]
            incoming_edge = incoming_lane.rsplit("_", 1)[0]

            if incoming_edge in ["west_in", "east_in"]:
                horizontal_links.append(index)
                break

            elif incoming_edge in ["north_in", "south_in"]:
                vertical_links.append(index)
                break

    horizontal_links = sorted(set(horizontal_links))
    vertical_links = sorted(set(vertical_links))

    print("Horizontal signal indices:", horizontal_links)
    print("Vertical signal indices:", vertical_links)

    if not horizontal_links or not vertical_links:
        raise RuntimeError("Could not identify signal directions!")

    if set(horizontal_links) & set(vertical_links):
        raise RuntimeError("Signal groups overlap!")

    total_links = len(controlled_links)

    # ======================================
    # 4. CREATE SIGNAL STATES
    # ======================================

    def create_signal_state(green_links):

        state = ["r"] * total_links

        for index in green_links:
            state[index] = "G"

        return "".join(state)

    def create_yellow_state(green_links):

        state = ["r"] * total_links

        for index in green_links:
            state[index] = "y"

        return "".join(state)

    horizontal_green = create_signal_state(horizontal_links)
    horizontal_yellow = create_yellow_state(horizontal_links)

    vertical_green = create_signal_state(vertical_links)
    vertical_yellow = create_yellow_state(vertical_links)

    all_red = "r" * total_links

    # ======================================
    # 5. MONITOR TRAFFIC
    # ======================================

    def show_traffic():

        horizontal_queue = (
            traci.lane.getLastStepHaltingNumber("west_in_0")
            +
            traci.lane.getLastStepHaltingNumber("east_in_0")
        )

        vertical_queue = (
            traci.lane.getLastStepHaltingNumber("north_in_0")
            +
            traci.lane.getLastStepHaltingNumber("south_in_0")
        )

        total_vehicles = len(traci.vehicle.getIDList())

        print(
            f"Time: {traci.simulation.getTime():.0f}s | "
            f"Horizontal Queue: {horizontal_queue} | "
            f"Vertical Queue: {vertical_queue} | "
            f"Vehicles: {total_vehicles}"
        )

    # ======================================
    # 6. SIMULATION STEP
    # ======================================

    def simulation_step():

        traci.simulationStep()
        monitor.update()

    # ======================================
    # 7. RUN A SIGNAL PHASE
    # ======================================

    def run_signal_phase(state, duration):

        traci.trafficlight.setRedYellowGreenState(
            tls_id, state
        )

        for second in range(duration):

            if traci.simulation.getTime() >= SIMULATION_END:
                return

            simulation_step()

    # ======================================
    # 8. MAIN TRAFFIC CONTROL LOOP
    # ======================================

    while traci.simulation.getTime() < SIMULATION_END:

        # North-South traffic gets green
        print("\nNORTH-SOUTH: GREEN")

        run_signal_phase(vertical_green, GREEN_TIME)

        if traci.simulation.getTime() >= SIMULATION_END:
            break

        print("NORTH-SOUTH: YELLOW")

        run_signal_phase(vertical_yellow, YELLOW_TIME)

        print("ALL DIRECTIONS: RED")

        run_signal_phase(all_red, ALL_RED_TIME)

        show_traffic()

        if traci.simulation.getTime() >= SIMULATION_END:
            break

        # East-West traffic gets green
        print("\nEAST-WEST: GREEN")

        run_signal_phase(horizontal_green, GREEN_TIME)

        if traci.simulation.getTime() >= SIMULATION_END:
            break

        print("EAST-WEST: YELLOW")

        run_signal_phase(horizontal_yellow, YELLOW_TIME)

        print("ALL DIRECTIONS: RED")

        run_signal_phase(all_red, ALL_RED_TIME)

        show_traffic()

finally:

    monitor.save_results()

    traci.close()

    print("\nTraffic simulation completed!")