"""Centralized project-root-based path definitions using pathlib."""

from pathlib import Path

# Project root: .../Adaptive-Traffic-Control
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Simulation assets
SIMULATION_DIR = PROJECT_ROOT / "simulation"
NETWORK_DIR = SIMULATION_DIR / "network"
ROUTES_DIR = SIMULATION_DIR / "routes"
CONFIGS_DIR = SIMULATION_DIR / "configs"

NORMAL_SUMO_CONFIG = CONFIGS_DIR / "simulation.sumocfg"
HIGH_SUMO_CONFIG = CONFIGS_DIR / "simulation_high.sumocfg"

# Trained model checkpoints
MODELS_DIR = PROJECT_ROOT / "models"
NORMAL_MODEL_PATH = MODELS_DIR / "dqn_traffic_model.pth"
HIGH_MODEL_PATH = MODELS_DIR / "dqn_high_traffic_model.pth"

# Experiment result directories
RESULTS_DIR = PROJECT_ROOT / "results"
TRAINING_RESULTS_DIR = RESULTS_DIR / "training"
EVALUATION_RESULTS_DIR = RESULTS_DIR / "evaluation"
DIAGNOSTICS_RESULTS_DIR = RESULTS_DIR / "diagnostics"

# Documentation
DOCS_DIR = PROJECT_ROOT / "docs"


def resolve_project_path(path_value):
    """Resolve a relative path against PROJECT_ROOT while preserving absolute paths."""
    candidate = Path(path_value)
    if candidate.is_absolute():
        return candidate
    return PROJECT_ROOT / candidate
