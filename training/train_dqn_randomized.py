
import sys
import csv
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.environment.traffic_env import TrafficEnv
from src.agents.dqn_agent import DQNAgent

from src.utils.paths import (
    MODELS_DIR,
    TRAINING_RESULTS_DIR
)


# ----------------------------------------
# CONFIGURATION
# ----------------------------------------

EPISODES = 100

STATE_SIZE = 10
ACTION_SIZE = 4

BASE_SEED = 42
FIRST_SUMO_SEED = 1000

RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S")

# Save future runs separately from historical models and CSVs.
RUN_RESULTS_DIR = (
    TRAINING_RESULTS_DIR / f"dqn_randomized_{RUN_ID}"
)
RUN_MODELS_DIR = (
    MODELS_DIR / "runs" / f"dqn_randomized_{RUN_ID}"
)

MODEL_PATH = RUN_MODELS_DIR / "dqn_randomized_model.pth"

CSV_PATH = (
    RUN_RESULTS_DIR / "dqn_randomized_training.csv"
)

RUN_MODELS_DIR.mkdir(parents=True, exist_ok=True)
RUN_RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ----------------------------------------
# REPRODUCIBILITY
# ----------------------------------------

random.seed(BASE_SEED)
np.random.seed(BASE_SEED)
torch.manual_seed(BASE_SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(BASE_SEED)


# ----------------------------------------
# INITIALIZE ENVIRONMENT AND AGENT
# ----------------------------------------

env = TrafficEnv(use_gui=False)

agent = DQNAgent(
    state_size=STATE_SIZE,
    action_size=ACTION_SIZE
)


# ----------------------------------------
# TRAINING
# ----------------------------------------

try:

    with open(CSV_PATH, "w", newline="") as file:

        writer = csv.writer(file)

        writer.writerow([
            "Episode",
            "SUMO Seed",
            "Total Reward",
            "Average Queue",
            "Average Waiting Time",
            "Throughput",
            "Simulation Seconds",
            "Actions",
            "Epsilon",
            "Average Loss"
        ])

        for episode in range(1, EPISODES + 1):

            # Give every episode a different SUMO traffic seed.
            sumo_seed = FIRST_SUMO_SEED + episode

            state, info = env.reset(seed=sumo_seed)

            total_reward = 0.0
            losses = []
            steps = 0
            done = False

            while not done:

                action = agent.select_action(
                    state,
                    explore=True
                )

                (
                    next_state,
                    reward,
                    terminated,
                    truncated,
                    info
                ) = env.step(action)

                done = terminated or truncated

                # Bootstrap through time-limit truncation
                agent.remember(
                    state,
                    action,
                    reward,
                    next_state,
                    terminated
                )

                loss = agent.train()

                if loss is not None:
                    losses.append(loss)

                total_reward += reward
                steps += 1

                state = next_state

            # Obtain episode statistics accumulated per simulation second.
            metrics = env.get_episode_metrics()

            average_queue = metrics["average_queue"]
            average_waiting = metrics["average_waiting"]
            throughput = metrics["throughput"]
            simulation_seconds = metrics["simulation_seconds"]

            average_loss = (
                float(np.mean(losses))
                if losses else 0.0
            )

            agent.decay_epsilon()

            writer.writerow([
                episode,
                sumo_seed,
                total_reward,
                average_queue,
                average_waiting,
                throughput,
                simulation_seconds,
                steps,
                agent.epsilon,
                average_loss
            ])

            file.flush()

            print(
                f"Episode {episode}/{EPISODES} | "
                f"Seed: {sumo_seed} | "
                f"Queue: {average_queue:.3f} | "
                f"Waiting: {average_waiting:.3f} | "
                f"Throughput: {throughput} | "
                f"Reward: {total_reward:.2f} | "
                f"Loss: {average_loss:.4f} | "
                f"Epsilon: {agent.epsilon:.3f}"
            )

            # Save separately from the original model.
            if episode % 10 == 0:
                agent.save(MODEL_PATH)

    print("\nRandomised DQN training completed!")

    agent.save(MODEL_PATH)

    print("Training results:", CSV_PATH)
    print("Trained model:", MODEL_PATH)

finally:
    env.close()
