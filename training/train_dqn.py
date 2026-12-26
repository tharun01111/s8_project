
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
from src.utils.paths import MODELS_DIR, TRAINING_RESULTS_DIR


# ----------------------------------------
# CONFIGURATION
# ----------------------------------------

EPISODES = 100

STATE_SIZE = 10
ACTION_SIZE = 4

BASE_SEED = 42
FIRST_SUMO_SEED = 1000

RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S")

BASE_DIR = PROJECT_ROOT

RESULTS_DIR = TRAINING_RESULTS_DIR / f"dqn_normal_{RUN_ID}"
RUN_MODELS_DIR = MODELS_DIR / "runs" / f"dqn_normal_{RUN_ID}"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
RUN_MODELS_DIR.mkdir(parents=True, exist_ok=True)

CSV_PATH = RESULTS_DIR / "dqn_training.csv"

MODEL_PATH = RUN_MODELS_DIR / "dqn_traffic_model.pth"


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

    with open(
        CSV_PATH,
        mode="w",
        newline=""
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "Episode",
            "SUMO Seed",
            "Total Reward",
            "Average Queue",
            "Average Waiting Time",
            "Throughput",
            "Simulation Seconds",
            "Steps",
            "Epsilon",
            "Average Loss"
        ])

        for episode in range(1, EPISODES + 1):

            sumo_seed = FIRST_SUMO_SEED + episode

            state, info = env.reset(seed=sumo_seed)

            total_reward = 0.0

            losses = []

            steps = 0

            done = False

            while not done:

                # Select action

                action = agent.select_action(
                    state,
                    explore=True
                )

                # Execute action in SUMO

                next_state, reward, terminated, truncated, info = (
                    env.step(action)
                )

                done = terminated or truncated

                # Store experience (bootstrap through time-limit truncation)

                agent.remember(
                    state,
                    action,
                    reward,
                    next_state,
                    terminated
                )

                # Train DQN

                loss = agent.train()

                if loss is not None:
                    losses.append(loss)

                # Update statistics

                total_reward += reward

                steps += 1

                state = next_state

            # Decay exploration after each episode

            agent.decay_epsilon()

            # Get true per-second episode metrics

            metrics = env.get_episode_metrics()

            average_queue = metrics["average_queue"]
            average_waiting = metrics["average_waiting"]
            throughput = metrics["throughput"]
            simulation_seconds = metrics["simulation_seconds"]

            average_loss = (
                float(np.mean(losses))
                if losses else 0.0
            )

            # Save episode results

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
                f"Reward: {total_reward:.2f} | "
                f"Queue: {average_queue:.2f} | "
                f"Waiting: {average_waiting:.2f} | "
                f"Throughput: {throughput} | "
                f"Loss: {average_loss:.4f} | "
                f"Epsilon: {agent.epsilon:.3f}"
            )

            # Save model periodically

            if episode % 10 == 0:

                agent.save(MODEL_PATH)

    print("\nDQN training completed!")

    agent.save(MODEL_PATH)

finally:

    env.close()
