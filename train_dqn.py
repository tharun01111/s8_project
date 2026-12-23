
import os
import csv
import numpy as np

from traffic_env import TrafficEnv
from dqn_agent import DQNAgent


# ----------------------------------------
# CONFIGURATION
# ----------------------------------------

EPISODES = 100

STATE_SIZE = 10
ACTION_SIZE = 4

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RESULTS_DIR = os.path.join(BASE_DIR, "results")
MODELS_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

CSV_PATH = os.path.join(
    RESULTS_DIR,
    "dqn_training.csv"
)

MODEL_PATH = os.path.join(
    MODELS_DIR,
    "dqn_traffic_model.pth"
)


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
            "Total Reward",
            "Average Queue",
            "Average Waiting Time",
            "Steps",
            "Epsilon",
            "Average Loss"
        ])

        for episode in range(1, EPISODES + 1):

            state, info = env.reset()

            total_reward = 0

            queue_values = []
            waiting_values = []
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

                # Store experience

                agent.remember(
                    state,
                    action,
                    reward,
                    next_state,
                    done
                )

                # Train DQN

                loss = agent.train()

                if loss is not None:
                    losses.append(loss)

                # Update statistics

                total_reward += reward

                queue_values.append(info["queue"])

                waiting_values.append(
                    info["waiting_time"]
                )

                steps += 1

                state = next_state

            # Decay exploration after each episode

            agent.decay_epsilon()

            average_queue = (
                np.mean(queue_values)
                if queue_values else 0
            )

            average_waiting = (
                np.mean(waiting_values)
                if waiting_values else 0
            )

            average_loss = (
                np.mean(losses)
                if losses else 0
            )

            # Save episode results

            writer.writerow([
                episode,
                total_reward,
                average_queue,
                average_waiting,
                steps,
                agent.epsilon,
                average_loss
            ])

            file.flush()

            print(
                f"Episode {episode}/{EPISODES} | "
                f"Reward: {total_reward:.2f} | "
                f"Queue: {average_queue:.2f} | "
                f"Waiting: {average_waiting:.2f} | "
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
