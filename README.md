# Deep Q-Network and PPO for Adaptive Traffic Signal Control

An adaptive traffic signal control project built with **SUMO**, **TraCI**, **Gymnasium**, and **PyTorch**.  
It provides a four-way signalized intersection simulation, a custom Gymnasium reinforcement learning environment, Deep Q-Network (DQN) training pipelines for normal and high-traffic demand, controller evaluation benchmarks, and fine-grained diagnostic experiments.

> **Note:** Existing trained checkpoints and evaluation CSV datasets are preserved under `models/` and `results/`.

## Technology Stack

- **Python** 3.10+ (developed with Python 3.13)
- **Simulation:** Eclipse SUMO & TraCI
- **RL Environment:** Gymnasium, Stable-Baselines3 (environment checking)
- **Deep Learning:** PyTorch, NumPy
- **Data Storage:** CSV logs & PyTorch `.pth` checkpoints

## Project Structure

```text
Adaptive-Traffic-Control/
├── simulation/
│   ├── network/                  # SUMO node, edge, connection, and compiled net XMLs
│   │   ├── nodes.nod.xml
│   │   ├── edges.edg.xml
│   │   ├── connections.con.xml
│   │   └── intersection.net.xml
│   ├── routes/                   # Traffic demand route definitions
│   │   ├── routes.rou.xml        # Normal traffic (500 veh/h per direction)
│   │   └── routes_high.rou.xml   # High traffic (1000 veh/h per direction)
│   └── configs/                  # SUMO configuration files
│       ├── simulation.sumocfg
│       └── simulation_high.sumocfg
│
├── src/
│   ├── agents/
│   │   └── dqn_agent.py          # QNetwork and DQNAgent implementation
│   ├── environment/
│   │   ├── traffic_env.py        # Gymnasium-compatible SUMO TrafficEnv
│   │   └── traffic_monitor.py    # Fixed-time simulation metrics logger
│   └── utils/
│       └── paths.py              # Centralized pathlib-based project paths
│
├── training/
│   ├── train_dqn.py              # Train DQN under normal traffic
│   └── train_dqn_high_traffic.py # Train DQN under high traffic (seeded)
│
├── evaluation/
│   ├── evaluate.py               # Fixed-time vs. DQN (single seed, normal traffic)
│   ├── evaluate_multi_seed.py    # Fixed-time vs. DQN (5 seeds, normal traffic)
│   ├── evaluate_high_traffic.py  # Fixed-time vs. DQN (5 seeds, high traffic)
│   └── evaluate_three_controllers.py # Fixed vs. Normal DQN vs. High DQN (5 seeds)
│
├── diagnostics/
│   ├── evaluate_action_diagnostics.py   # Per-action logs, Q-values, phase discharge
│   ├── evaluate_directional_metrics.py  # Per-direction queues, waits, cap checks
│   ├── evaluate_signal_phases.py        # Green durations, switches, max red streaks
│   └── evaluate_vehicle_flow.py         # Approach-to-cross tracking & stopped time
│
├── tests/
│   ├── validate_environment.py   # Stable-Baselines3 check_env validation
│   ├── test_traci.py             # SUMO GUI + TraCI connectivity test
│   ├── test_environment.py       # Interactive random-action test (GUI)
│   ├── test_high_traffic.py      # Headless high-traffic smoke test
│   └── test_signal_timing.py     # Min/max green constraint test (GUI)
│
├── models/
│   ├── dqn_traffic_model.pth
│   └── dqn_high_traffic_model.pth
│
├── results/
│   ├── training/                 # Training curves (CSV)
│   ├── evaluation/               # Controller comparison & baseline monitor CSVs
│   └── diagnostics/              # Detailed diagnostic experiment CSVs
│
├── docs/                         # Project documentation (reserved)
├── main.py                       # Fixed-time baseline simulation with SUMO GUI
├── requirements.txt
├── .gitignore
└── README.md
```

## Setup

### 1. Install SUMO

Install **Eclipse SUMO** and ensure the `SUMO_HOME` environment variable points to the installation directory (for example, `C:\Program Files\SUMO` on Windows).  
Scripts fall back to `C:\Program Files\SUMO` if `SUMO_HOME` is not set.

### 2. Create a Virtual Environment & Install Dependencies

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

On macOS / Linux:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Running the Project

All commands below should be run from the repository root directory. Scripts resolve paths relative to the project root using `pathlib.Path`, so both direct execution (`python folder/script.py`) and module execution (`python -m folder.script`) work.

### Main Fixed-Time Simulation (SUMO GUI)

```powershell
python main.py
```

Logs monitoring metrics to `results/evaluation/traffic_data.csv`.

### Training

Train the normal-traffic DQN (100 episodes):

```powershell
python training/train_dqn.py
```

- Output model: `models/dqn_traffic_model.pth`
- Output log: `results/training/dqn_training.csv`

Train the high-traffic DQN (100 episodes with varied seeds):

```powershell
python training/train_dqn_high_traffic.py
```

- Output model: `models/dqn_high_traffic_model.pth`
- Output log: `results/training/dqn_high_traffic_training.csv`

### Evaluation

```powershell
# Single-seed comparison (normal traffic)
python evaluation/evaluate.py

# Five-seed comparison (normal traffic)
python evaluation/evaluate_multi_seed.py

# Five-seed comparison (high traffic, normal-trained DQN vs. fixed-time)
python evaluation/evaluate_high_traffic.py

# Three-controller comparison (fixed-time vs. normal DQN vs. high-traffic DQN)
python evaluation/evaluate_three_controllers.py
```

Results are written to `results/evaluation/`.

### Diagnostic Experiments

Each diagnostic script runs 15 simulations (5 seeds × 3 controllers) and saves detailed and summary CSVs to `results/diagnostics/`:

```powershell
python diagnostics/evaluate_directional_metrics.py
python diagnostics/evaluate_signal_phases.py
python diagnostics/evaluate_vehicle_flow.py
python diagnostics/evaluate_action_diagnostics.py
```

### Tests & Validation

```powershell
# Headless Gymnasium/SB3 compliance check
python tests/validate_environment.py

# Headless high-traffic environment smoke test
python tests/test_high_traffic.py

# Interactive SUMO GUI tests
python tests/test_traci.py
python tests/test_environment.py
python tests/test_signal_timing.py
```

## Where Models & Results Are Stored

| Artifact Type | Location |
|---|---|
| Trained DQN checkpoints (`.pth`) | `models/` |
| Training metrics | `results/training/` |
| Evaluation & baseline monitor CSVs | `results/evaluation/` |
| Diagnostic experiment CSVs | `results/diagnostics/` |

## License

This repository is preserved for academic and research use.
