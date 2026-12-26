"""Proximal Policy Optimization (PPO) agent implemented from scratch in PyTorch.

Supports both standard fixed-discount PPO and duration-aware (SMDP) PPO for
variable-duration traffic signal control actions.
"""

import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical


def _init_orthogonal(layer, gain):
    """Apply orthogonal initialization to a linear layer with zero bias."""
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.constant_(layer.bias, 0.0)
    return layer


# ----------------------------------------
# ACTOR AND CRITIC NETWORKS
# ----------------------------------------

class ActorNetwork(nn.Module):
    """Policy network mapping state observations to action logits."""

    def __init__(self, state_size, action_size, hidden_size=128):
        super().__init__()

        self.network = nn.Sequential(
            _init_orthogonal(nn.Linear(state_size, hidden_size), gain=math.sqrt(2)),
            nn.Tanh(),
            _init_orthogonal(nn.Linear(hidden_size, hidden_size), gain=math.sqrt(2)),
            nn.Tanh(),
            _init_orthogonal(nn.Linear(hidden_size, action_size), gain=0.01),
        )

    def forward(self, state):
        return self.network(state)

    def get_probs(self, state):
        logits = self.forward(state)
        return torch.softmax(logits, dim=-1)


class CriticNetwork(nn.Module):
    """Value network mapping state observations to scalar state-value estimates."""

    def __init__(self, state_size, hidden_size=128):
        super().__init__()

        self.network = nn.Sequential(
            _init_orthogonal(nn.Linear(state_size, hidden_size), gain=math.sqrt(2)),
            nn.Tanh(),
            _init_orthogonal(nn.Linear(hidden_size, hidden_size), gain=math.sqrt(2)),
            nn.Tanh(),
            _init_orthogonal(nn.Linear(hidden_size, 1), gain=1.0),
        )

    def forward(self, state):
        return self.network(state)


# ----------------------------------------
# ROLLOUT BUFFER WITH SMDP-GAE
# ----------------------------------------

class RolloutBuffer:
    """On-policy rollout buffer storing per-transition SMDP metadata."""

    def __init__(self):
        self.clear()

    def clear(self):
        self.states = []
        self.actions = []
        self.log_probs = []
        self.rewards = []
        self.values = []
        self.next_values = []
        self.terminateds = []
        self.episode_ends = []
        self.durations = []

    def __len__(self):
        return len(self.states)

    def add(
        self,
        state,
        action,
        log_prob,
        reward,
        value,
        next_value,
        terminated,
        episode_end,
        duration_seconds,
    ):
        if duration_seconds <= 0:
            raise ValueError(
                f"Action duration must be positive, got {duration_seconds}."
            )

        self.states.append(np.asarray(state, dtype=np.float32))
        self.actions.append(int(action))
        self.log_probs.append(float(log_prob))
        self.rewards.append(float(reward))
        self.values.append(float(value))
        self.next_values.append(float(next_value))
        self.terminateds.append(bool(terminated))
        self.episode_ends.append(bool(episode_end or terminated))
        self.durations.append(int(duration_seconds))

    def compute_gae(
        self,
        gamma_per_second=(0.99 ** (1 / 10)),
        gae_lambda=0.95,
        duration_aware=True,
        fixed_gamma=0.99,
    ):
        """Compute Generalized Advantage Estimation (GAE) and value targets.

        Bootstrap masking uses ``terminated`` only (allowing critic bootstrap
        at time-limit truncations), while advantage recursion resets whenever
        ``episode_end`` is True (preventing cross-episode leakage).
        """
        n = len(self.states)
        if n == 0:
            raise ValueError("Cannot compute GAE on an empty rollout buffer.")

        advantages = np.zeros(n, dtype=np.float32)
        returns = np.zeros(n, dtype=np.float32)

        gae = 0.0
        for t in reversed(range(n)):
            if duration_aware:
                gamma_t = gamma_per_second ** self.durations[t]
            else:
                gamma_t = fixed_gamma

            non_terminal = 0.0 if self.terminateds[t] else 1.0
            non_boundary = 0.0 if self.episode_ends[t] else 1.0

            delta = (
                self.rewards[t]
                + gamma_t * non_terminal * self.next_values[t]
                - self.values[t]
            )
            gae = delta + gamma_t * gae_lambda * non_boundary * gae

            advantages[t] = gae
            returns[t] = gae + self.values[t]

        # Safe normalization across rollout batch (no NaN/Inf on small batches).
        if n > 1:
            adv_mean = float(advantages.mean())
            adv_std = float(advantages.std())
            if adv_std > 1e-8:
                normalized_advantages = (advantages - adv_mean) / (adv_std + 1e-8)
            else:
                normalized_advantages = advantages - adv_mean
        else:
            normalized_advantages = advantages.copy()

        return advantages, normalized_advantages, returns

    def get_minibatches(self, normalized_advantages, returns, batch_size, device):
        """Yield shuffled mini-batches of rollout tensors on the target device."""
        n = len(self.states)
        if n == 0:
            return

        states_t = torch.as_tensor(
            np.asarray(self.states, dtype=np.float32),
            dtype=torch.float32,
            device=device,
        )
        actions_t = torch.as_tensor(
            np.asarray(self.actions, dtype=np.int64),
            dtype=torch.long,
            device=device,
        )
        old_log_probs_t = torch.as_tensor(
            np.asarray(self.log_probs, dtype=np.float32),
            dtype=torch.float32,
            device=device,
        )
        advantages_t = torch.as_tensor(
            np.asarray(normalized_advantages, dtype=np.float32),
            dtype=torch.float32,
            device=device,
        )
        returns_t = torch.as_tensor(
            np.asarray(returns, dtype=np.float32),
            dtype=torch.float32,
            device=device,
        )

        indices = np.arange(n)
        np.random.shuffle(indices)

        effective_batch_size = max(1, min(batch_size, n))
        for start in range(0, n, effective_batch_size):
            batch_idx = indices[start:start + effective_batch_size]
            idx_t = torch.as_tensor(batch_idx, dtype=torch.long, device=device)

            yield (
                states_t[idx_t],
                actions_t[idx_t],
                old_log_probs_t[idx_t],
                advantages_t[idx_t],
                returns_t[idx_t],
            )


# ----------------------------------------
# PPO AGENT
# ----------------------------------------

class PPOAgent:
    """Clipped PPO agent with separate Actor/Critic networks and SMDP-GAE."""

    def __init__(
        self,
        state_size,
        action_size,
        hidden_size=128,
        actor_lr=3e-4,
        critic_lr=1e-3,
        gamma=0.99,
        gamma_per_second=(0.99 ** (1 / 10)),
        duration_aware=True,
        gae_lambda=0.95,
        clip_epsilon=0.2,
        entropy_coef=0.01,
        value_loss_coef=0.5,
        max_grad_norm=0.5,
        ppo_epochs=4,
        mini_batch_size=64,
        value_loss_type="huber",
        device=None,
    ):
        self.state_size = int(state_size)
        self.action_size = int(action_size)
        self.hidden_size = int(hidden_size)
        self.actor_lr = float(actor_lr)
        self.critic_lr = float(critic_lr)
        self.gamma = float(gamma)
        self.gamma_per_second = float(gamma_per_second)
        self.duration_aware = bool(duration_aware)
        self.gae_lambda = float(gae_lambda)
        self.clip_epsilon = float(clip_epsilon)
        self.entropy_coef = float(entropy_coef)
        self.value_loss_coef = float(value_loss_coef)
        self.max_grad_norm = float(max_grad_norm)
        self.ppo_epochs = int(ppo_epochs)
        self.mini_batch_size = int(mini_batch_size)
        self.value_loss_type = str(value_loss_type).lower()

        if self.value_loss_type == "huber":
            self.value_loss_fn = nn.SmoothL1Loss()
        elif self.value_loss_type == "mse":
            self.value_loss_fn = nn.MSELoss()
        else:
            raise ValueError(
                f"Unsupported value_loss_type: {value_loss_type!r}. "
                "Use 'huber' or 'mse'."
            )

        if device is None:
            self.device = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )
        else:
            self.device = torch.device(device)

        print("PPO device:", self.device)

        self.actor = ActorNetwork(
            self.state_size,
            self.action_size,
            hidden_size=self.hidden_size,
        ).to(self.device)

        self.critic = CriticNetwork(
            self.state_size,
            hidden_size=self.hidden_size,
        ).to(self.device)

        self.optimizer = optim.Adam(
            [
                {"params": self.actor.parameters(), "lr": self.actor_lr},
                {"params": self.critic.parameters(), "lr": self.critic_lr},
            ]
        )

        self.buffer = RolloutBuffer()
        self.update_steps = 0

    def _to_state_tensor(self, state):
        return torch.as_tensor(
            np.asarray(state, dtype=np.float32),
            dtype=torch.float32,
            device=self.device,
        ).unsqueeze(0)

    def select_action(self, state, explore=True):
        """Select an action and return ``(action, log_prob, value)``."""
        state_tensor = self._to_state_tensor(state)

        with torch.no_grad():
            logits = self.actor(state_tensor)
            dist = Categorical(logits=logits)
            if explore:
                action_tensor = dist.sample()
            else:
                action_tensor = torch.argmax(logits, dim=-1)
            log_prob = dist.log_prob(action_tensor)
            value = self.critic(state_tensor).squeeze(-1)

        return (
            int(action_tensor.item()),
            float(log_prob.item()),
            float(value.item()),
        )

    def select_greedy_action(self, state):
        """Deterministically select the highest-probability action."""
        action, _, _ = self.select_action(state, explore=False)
        return action

    def get_value(self, state):
        """Estimate scalar state value V(s) without tracking gradients."""
        state_tensor = self._to_state_tensor(state)
        with torch.no_grad():
            value = self.critic(state_tensor).squeeze(-1)
        return float(value.item())

    def remember(
        self,
        state,
        action,
        log_prob,
        reward,
        value,
        next_value,
        terminated,
        episode_end,
        duration_seconds,
    ):
        """Store a rollout transition with explicit termination metadata."""
        self.buffer.add(
            state=state,
            action=action,
            log_prob=log_prob,
            reward=reward,
            value=value,
            next_value=next_value,
            terminated=terminated,
            episode_end=episode_end,
            duration_seconds=duration_seconds,
        )

    def update(self):
        """Run clipped PPO optimization over the rollout buffer and clear it."""
        if len(self.buffer) == 0:
            return None

        self.actor.train()
        self.critic.train()

        policy_losses = []
        value_losses = []
        entropies = []
        approx_kls = []
        clip_fractions = []

        try:
            _, normalized_advantages, returns = self.buffer.compute_gae(
                gamma_per_second=self.gamma_per_second,
                gae_lambda=self.gae_lambda,
                duration_aware=self.duration_aware,
                fixed_gamma=self.gamma,
            )

            for _ in range(self.ppo_epochs):
                for (
                    states_b,
                    actions_b,
                    old_log_probs_b,
                    advantages_b,
                    returns_b,
                ) in self.buffer.get_minibatches(
                    normalized_advantages,
                    returns,
                    batch_size=self.mini_batch_size,
                    device=self.device,
                ):
                    logits = self.actor(states_b)
                    dist = Categorical(logits=logits)
                    new_log_probs = dist.log_prob(actions_b)
                    entropy = dist.entropy().mean()

                    log_ratio = new_log_probs - old_log_probs_b
                    ratios = torch.exp(log_ratio)

                    surr1 = ratios * advantages_b
                    surr2 = (
                        torch.clamp(
                            ratios,
                            1.0 - self.clip_epsilon,
                            1.0 + self.clip_epsilon,
                        )
                        * advantages_b
                    )
                    policy_loss = -torch.min(surr1, surr2).mean()

                    predicted_values = self.critic(states_b).squeeze(-1)
                    value_loss = self.value_loss_fn(predicted_values, returns_b)

                    total_loss = (
                        policy_loss
                        + self.value_loss_coef * value_loss
                        - self.entropy_coef * entropy
                    )

                    self.optimizer.zero_grad()
                    total_loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        list(self.actor.parameters()) + list(self.critic.parameters()),
                        max_norm=self.max_grad_norm,
                    )
                    self.optimizer.step()

                    with torch.no_grad():
                        approx_kl = ((ratios - 1.0) - log_ratio).mean().item()
                        clip_frac = (
                            (torch.abs(ratios - 1.0) > self.clip_epsilon)
                            .float()
                            .mean()
                            .item()
                        )

                    policy_losses.append(float(policy_loss.item()))
                    value_losses.append(float(value_loss.item()))
                    entropies.append(float(entropy.item()))
                    approx_kls.append(float(approx_kl))
                    clip_fractions.append(float(clip_frac))

            self.update_steps += 1
        finally:
            self.buffer.clear()

        return {
            "policy_loss": float(np.mean(policy_losses)) if policy_losses else 0.0,
            "value_loss": float(np.mean(value_losses)) if value_losses else 0.0,
            "entropy": float(np.mean(entropies)) if entropies else 0.0,
            "approx_kl": float(np.mean(approx_kls)) if approx_kls else 0.0,
            "clip_fraction": float(np.mean(clip_fractions)) if clip_fractions else 0.0,
        }

    def get_config(self):
        return {
            "state_size": self.state_size,
            "action_size": self.action_size,
            "hidden_size": self.hidden_size,
            "actor_lr": self.actor_lr,
            "critic_lr": self.critic_lr,
            "gamma": self.gamma,
            "gamma_per_second": self.gamma_per_second,
            "duration_aware": self.duration_aware,
            "gae_lambda": self.gae_lambda,
            "clip_epsilon": self.clip_epsilon,
            "entropy_coef": self.entropy_coef,
            "value_loss_coef": self.value_loss_coef,
            "max_grad_norm": self.max_grad_norm,
            "ppo_epochs": self.ppo_epochs,
            "mini_batch_size": self.mini_batch_size,
            "value_loss_type": self.value_loss_type,
        }

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "actor": self.actor.state_dict(),
                "critic": self.critic.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "config": self.get_config(),
                "update_steps": self.update_steps,
            },
            path,
        )
        print("PPO model saved:", path)

    def load(self, path, load_optimizer=True):
        checkpoint = torch.load(
            path,
            map_location=self.device,
            weights_only=True,
        )

        config = checkpoint.get("config", {})
        ckpt_state = config.get("state_size")
        ckpt_action = config.get("action_size")
        if ckpt_state is not None and ckpt_state != self.state_size:
            raise ValueError(
                f"Checkpoint state_size {ckpt_state} does not match "
                f"agent state_size {self.state_size}."
            )
        if ckpt_action is not None and ckpt_action != self.action_size:
            raise ValueError(
                f"Checkpoint action_size {ckpt_action} does not match "
                f"agent action_size {self.action_size}."
            )

        self.actor.load_state_dict(checkpoint["actor"])
        self.critic.load_state_dict(checkpoint["critic"])

        if load_optimizer and "optimizer" in checkpoint:
            self.optimizer.load_state_dict(checkpoint["optimizer"])

        self.gamma = config.get("gamma", self.gamma)
        self.gamma_per_second = config.get(
            "gamma_per_second", self.gamma_per_second
        )
        self.duration_aware = config.get("duration_aware", self.duration_aware)
        self.update_steps = checkpoint.get("update_steps", 0)

        self.actor.eval()
        self.critic.eval()
        print("PPO model loaded:", path)
