import os
import traci

SUMO_HOME = r"C:\Program Files\SUMO"

SUMO_GUI = os.path.join(
    SUMO_HOME, "bin", "sumo-gui.exe"
)

SUMO_CONFIG = os.path.join(
    os.path.dirname(__file__),
    "simulation",
    "simulation.sumocfg"
)

print("Checking SUMO GUI:", os.path.exists(SUMO_GUI))
print("Checking config:", os.path.exists(SUMO_CONFIG))

sumo_command = [
    SUMO_GUI,
    "-c", SUMO_CONFIG,
    "--delay", "100"
]

print("\nStarting SUMO with TraCI...")

try:

    traci.start(
        sumo_command,
        numRetries=10,
        verbose=True
    )

    print("\nCONNECTED SUCCESSFULLY!")

    for i in range(20):

        traci.simulationStep()

        print(
            "Time:", traci.simulation.getTime(),
            "| Vehicles:", len(traci.vehicle.getIDList())
        )

    print("\nClosing simulation...")

    traci.close()

    print("Test completed!")

except Exception as e:

    print("\nERROR:", repr(e))

    try:
        traci.close()
    except Exception:
        pass