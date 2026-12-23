import os
import csv
import traci


class TrafficMonitor:

    def __init__(self):

        # Incoming roads
        self.incoming_lanes = {
            "north": "north_in_0",
            "south": "south_in_0",
            "east": "east_in_0",
            "west": "west_in_0"
        }

        # Incoming-to-outgoing straight movements
        self.crossing_routes = {
            "north_in": "south_out",
            "south_in": "north_out",
            "east_in": "west_out",
            "west_in": "east_out"
        }

        # Remember the last external road of each vehicle
        self.previous_edges = {}

        self.total_throughput = 0
        self.interval_throughput = 0

        self.rows = []

        self.sample_interval = 5

        self.base_dir = os.path.dirname(
            os.path.abspath(__file__)
        )

        self.results_dir = os.path.join(
            self.base_dir,
            "results"
        )

        os.makedirs(self.results_dir, exist_ok=True)

    # --------------------------------
    # 1. COUNT VEHICLES AND QUEUES
    # --------------------------------

    def collect_traffic_data(self):

        data = {}

        all_vehicles = set()

        total_queue = 0
        total_waiting = 0

        for direction, lane in self.incoming_lanes.items():

            vehicle_ids = traci.lane.getLastStepVehicleIDs(lane)

            all_vehicles.update(vehicle_ids)

            vehicle_count = len(vehicle_ids)

            queue_length = (
                traci.lane.getLastStepHaltingNumber(lane)
            )

            waiting_time = sum(
                traci.vehicle.getWaitingTime(vehicle_id)
                for vehicle_id in vehicle_ids
            )

            data[direction + "_vehicles"] = vehicle_count

            data[direction + "_queue"] = queue_length

            data[direction + "_waiting"] = round(
                waiting_time, 2
            )

            total_queue += queue_length
            total_waiting += waiting_time

        # Average waiting time of vehicles
        # currently on the incoming roads

        if all_vehicles:

            average_waiting = (
                total_waiting / len(all_vehicles)
            )

        else:

            average_waiting = 0

        data["total_vehicles"] = len(all_vehicles)

        data["total_queue"] = total_queue

        data["total_waiting"] = round(total_waiting, 2)

        data["average_waiting"] = round(
            average_waiting, 2
        )

        return data

    # --------------------------------
    # 2. COUNT INTERSECTION CROSSINGS
    # --------------------------------

    def count_crossings(self):

        current_vehicles = traci.vehicle.getIDList()

        outgoing_edges = set(
            self.crossing_routes.values()
        )

        for vehicle_id in current_vehicles:

            current_edge = traci.vehicle.getRoadID(
                vehicle_id
            )

            # Ignore internal junction edges
            if current_edge.startswith(":"):
                continue

            previous_edge = self.previous_edges.get(
                vehicle_id
            )

            if previous_edge is not None:

                expected_outgoing = self.crossing_routes.get(
                    previous_edge
                )

                if current_edge in outgoing_edges:

                    if current_edge == expected_outgoing:

                        self.interval_throughput += 1

                        self.total_throughput += 1

            self.previous_edges[vehicle_id] = current_edge

        # Remove vehicles that have left the simulation

        active_vehicles = set(current_vehicles)

        self.previous_edges = {
            vehicle_id: edge
            for vehicle_id, edge in self.previous_edges.items()
            if vehicle_id in active_vehicles
        }

    # --------------------------------
    # 3. UPDATE MONITOR EVERY STEP
    # --------------------------------

    def update(self):

        self.count_crossings()

        current_time = int(traci.simulation.getTime())

        if current_time % self.sample_interval == 0:

            data = self.collect_traffic_data()

            data["time"] = current_time

            data["interval_throughput"] = (
                self.interval_throughput
            )

            data["total_throughput"] = (
                self.total_throughput
            )

            self.rows.append(data)

            print(
                f"\nTime: {current_time}s"
                f" | Vehicles: {data['total_vehicles']}"
                f" | Queue: {data['total_queue']}"
                f" | Avg Wait: {data['average_waiting']}s"
                f" | Throughput: {self.total_throughput}"
            )

            self.interval_throughput = 0

    # --------------------------------
    # 4. EXPORT DATA TO CSV
    # --------------------------------

    def save_results(self):

        if not self.rows:
            print("No monitoring data collected.")
            return

        filename = os.path.join(
            self.results_dir,
            "traffic_data.csv"
        )

        fieldnames = list(self.rows[0].keys())

        with open(
            filename,
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=fieldnames
            )

            writer.writeheader()
            writer.writerows(self.rows)

        print("\nTraffic data saved successfully!")
        print("File location:", filename)
        print("Total records:", len(self.rows))
        print("Total vehicles served:", self.total_throughput)