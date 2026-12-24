import os
import sys
from pathlib import Path
import traci

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.paths import NORMAL_SUMO_CONFIG

SUMO_HOME = Path(os.environ.get("SUMO_HOME", r"C:\Program Files\SUMO"))

SUMO_GUI = SUMO_HOME / "bin" / "sumo-gui.exe"

SUMO_CONFIG = NORMAL_SUMO_CONFIG

print("Checking SUMO GUI:", SUMO_GUI.exists())
print("Checking config:", SUMO_CONFIG.exists())

sumo_command = [
    str(SUMO_GUI),
    "-c", str(SUMO_CONFIG),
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