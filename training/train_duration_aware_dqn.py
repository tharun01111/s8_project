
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
from src.agents.duration_aware_dqn_agent import (
    DurationAwareDQNAgent
)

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

GAMMA_PER_SECOND = 0.99 ** (1 / 10)

BASE_SEED = 42
FIRST_SUMO_SEED = 1000

RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S")

RUN_RESULTS_DIR = (
    TRAINING_RESULTS_DIR / f"duration_aware_dqn_{RUN_ID}"
)
RUN_MODELS_DIR = (
    MODELS_DIR / "runs" / f"duration_aware_dqn_{RUN_ID}"
)

RUN_MODELS_DIR.mkdir(parents=True, exist_ok=True)
RUN_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

CSV_PATH = (
    RUN_RESULTS_DIR
    / "duration_aware_dqn_training.csv"
)

MODEL_PATH = (
    RUN_MODELS_DIR
    / "duration_aware_dqn_model.pth"
)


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

env = TrafficEnv(
    use_gui=False,
    discounted_rewards=True,
    gamma_per_second=GAMMA_PER_SECOND
)

agent = DurationAwareDQNAgent(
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
            "Steps",
            "Simulated Seconds",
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

                duration = info["duration_seconds"]

                if duration <= 0:
                    raise RuntimeError(
                        "Environment returned a zero-duration action."
                    )

                # Bootstrap through time-limit truncation
                agent.remember(
                    state,
                    action,
                    reward,
                    next_state,
                    terminated,
                    duration
                )

                loss = agent.train()

                if loss is not None:
                    losses.append(loss)

                total_reward += reward

                steps += 1

                state = next_state

            agent.decay_epsilon()

            # Get true per-second episode metrics
            metrics = env.get_episode_metrics()

            average_queue = metrics["average_queue"]
            average_waiting = metrics["average_waiting"]
            throughput = metrics["throughput"]
            simulated_seconds = metrics["simulation_seconds"]

            average_loss = (
                float(np.mean(losses))
                if losses else 0.0
            )

            writer.writerow([
                episode,
                sumo_seed,
                total_reward,
                average_queue,
                average_waiting,
                throughput,
                steps,
                simulated_seconds,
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
                f"Steps: {steps} | "
                f"Seconds: {simulated_seconds} | "
                f"Loss: {average_loss:.4f} | "
                f"Epsilon: {agent.epsilon:.3f}"
            )

            if episode % 10 == 0:
                agent.save(MODEL_PATH)

    print("\nDuration-aware DQN training completed!")

    agent.save(MODEL_PATH)

finally:
    env.close()
