
import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


# ----------------------------------------
# NEURAL NETWORK
# ----------------------------------------

class QNetwork(nn.Module):

    def __init__(self, state_size, action_size):

        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(state_size, 128),
            nn.ReLU(),

            nn.Linear(128, 128),
            nn.ReLU(),

            nn.Linear(128, action_size)
        )

    def forward(self, state):
        return self.network(state)


# ----------------------------------------
# DQN AGENT
# ----------------------------------------

class DQNAgent:

    def __init__(self, state_size, action_size):

        self.state_size = state_size
        self.action_size = action_size

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        print("DQN device:", self.device)

        # Learning parameters

        self.gamma = 0.99
        self.learning_rate = 0.001

        self.epsilon = 1.0
        self.epsilon_min = 0.05
        self.epsilon_decay = 0.97

        self.batch_size = 64
        self.memory_size = 50000

        # Replay memory

        self.memory = deque(maxlen=self.memory_size)

        # Main network

        self.policy_network = QNetwork(
            state_size,
            action_size
        ).to(self.device)

        # Target network

        self.target_network = QNetwork(
            state_size,
            action_size
        ).to(self.device)

        self.target_network.load_state_dict(
            self.policy_network.state_dict()
        )

        self.target_network.eval()

        # Optimizer

        self.optimizer = optim.Adam(
            self.policy_network.parameters(),
            lr=self.learning_rate
        )

        self.loss_function = nn.SmoothL1Loss()

        self.training_steps = 0

        self.target_update_frequency = 250

    # ------------------------------------
    # SELECT ACTION
    # ------------------------------------

    def select_action(self, state, explore=True):

        # Exploration: choose a random action

        if explore and random.random() < self.epsilon:
            return random.randrange(self.action_size)

        # Exploitation: choose the best predicted action

        state_tensor = torch.as_tensor(
            np.asarray(state, dtype=np.float32),
            dtype=torch.float32,
            device=self.device
        ).unsqueeze(0)

        with torch.no_grad():

            q_values = self.policy_network(state_tensor)

            action = torch.argmax(
                q_values,
                dim=1
            ).item()

        return action

    # ------------------------------------
    # STORE EXPERIENCE
    # ------------------------------------

    def remember(
        self,
        state,
        action,
        reward,
        next_state,
        done
    ):

        self.memory.append((
            np.asarray(state, dtype=np.float32),
            int(action),
            float(reward),
            np.asarray(next_state, dtype=np.float32),
            bool(done)
        ))

    # ------------------------------------
    # TRAIN NETWORK
    # ------------------------------------

    def train(self):

        if len(self.memory) < self.batch_size:
            return None

        batch = random.sample(
            self.memory,
            self.batch_size
        )

        states, actions, rewards, next_states, dones = zip(*batch)

        states = torch.as_tensor(
            np.asarray(states),
            dtype=torch.float32,
            device=self.device
        )

        actions = torch.as_tensor(
            actions,
            dtype=torch.long,
            device=self.device
        ).unsqueeze(1)

        rewards = torch.as_tensor(
            rewards,
            dtype=torch.float32,
            device=self.device
        ).unsqueeze(1)

        next_states = torch.as_tensor(
            np.asarray(next_states),
            dtype=torch.float32,
            device=self.device
        )

        dones = torch.as_tensor(
            dones,
            dtype=torch.float32,
            device=self.device
        ).unsqueeze(1)

        # Current Q-values

        current_q_values = self.policy_network(
            states
        ).gather(1, actions)

        # Target Q-values

        with torch.no_grad():

            next_q_values = self.target_network(
                next_states
            ).max(dim=1, keepdim=True)[0]

            target_q_values = (
                rewards +
                self.gamma * next_q_values * (1 - dones)
            )

        # Calculate loss

        loss = self.loss_function(
            current_q_values,
            target_q_values
        )

        # Update policy network

        self.optimizer.zero_grad()

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            self.policy_network.parameters(),
            max_norm=10.0
        )

        self.optimizer.step()

        self.training_steps += 1

        # Update target network periodically

        if (
            self.training_steps %
            self.target_update_frequency == 0
        ):

            self.target_network.load_state_dict(
                self.policy_network.state_dict()
            )

        return loss.item()

    # ------------------------------------
    # REDUCE EXPLORATION
    # ------------------------------------

    def decay_epsilon(self):

        self.epsilon = max(
            self.epsilon_min,
            self.epsilon * self.epsilon_decay
        )

    # ------------------------------------
    # SAVE MODEL
    # ------------------------------------

    def save(self, path):

        torch.save(
            {
                "policy_network": self.policy_network.state_dict(),
                "target_network": self.target_network.state_dict(),
                "epsilon": self.epsilon
            },
            path
        )

        print("Model saved:", path)

    # ------------------------------------
    # LOAD MODEL
    # ------------------------------------

    def load(self, path):

        checkpoint = torch.load(
            path,
            map_location=self.device,
            weights_only=True
        )

        self.policy_network.load_state_dict(
            checkpoint["policy_network"]
        )

        self.target_network.load_state_dict(
            checkpoint["target_network"]
        )

        self.epsilon = checkpoint.get(
            "epsilon",
            self.epsilon_min
        )
