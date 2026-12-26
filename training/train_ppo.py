"""Train a PyTorch-from-scratch PPO agent on the SUMO TrafficEnv.

Writes training logs, run config JSON, and model checkpoints to unique
timestamped directories so existing models and CSVs are never overwritten.
"""

import argparse
import csv
import json
import random
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.ppo_agent import PPOAgent
from src.environment.traffic_env import TrafficEnv
from src.utils.paths import (
    HIGH_SUMO_CONFIG,
    MODELS_DIR,
    NORMAL_SUMO_CONFIG,
    TRAINING_RESULTS_DIR,
)


def set_global_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train PPO agent for adaptive traffic signal control."
    )
    parser.add_argument(
        "--scenario",
        choices=["normal", "high"],
        default="normal",
        help="Traffic scenario config to train on (default: normal).",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=100,
        help="Number of training episodes (default: 100).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base RNG seed for Python, NumPy, and PyTorch (default: 42).",
    )
    parser.add_argument(
        "--first-sumo-seed",
        type=int,
        default=1000,
        help="Base offset; episode i uses first_sumo_seed + i (default: 1000).",
    )
    parser.add_argument(
        "--rollout-steps",
        type=int,
        default=512,
        help="Number of transitions to collect per PPO update (default: 512).",
    )
    parser.add_argument(
        "--reward-scale",
        type=float,
        default=0.01,
        help="Scaling factor applied to rewards for training only (default: 0.01).",
    )
    parser.add_argument(
        "--duration-aware",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use duration-aware SMDP discounting (default: True).",
    )
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--actor-lr", type=float, default=3e-4)
    parser.add_argument("--critic-lr", type=float, default=1e-3)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-epsilon", type=float, default=0.2)
    parser.add_argument("--entropy-coef", type=float, default=0.01)
    parser.add_argument("--value-loss-coef", type=float, default=0.5)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--ppo-epochs", type=int, default=4)
    parser.add_argument("--mini-batch-size", type=int, default=64)
    parser.add_argument(
        "--value-loss-type",
        choices=["huber", "mse"],
        default="huber",
    )
    parser.add_argument(
        "--save-every",
        type=int,
        default=10,
        help="Save checkpoint every N episodes (default: 10).",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    set_global_seeds(args.seed)

    state_size = 10
    action_size = 4
    gamma_per_second = args.gamma ** (1 / 10)

    config_file = (
        HIGH_SUMO_CONFIG if args.scenario == "high" else NORMAL_SUMO_CONFIG
    )

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"ppo_{args.scenario}_{run_id}"

    results_dir = TRAINING_RESULTS_DIR / run_name
    run_models_dir = MODELS_DIR / "runs" / run_name
    results_dir.mkdir(parents=True, exist_ok=True)
    run_models_dir.mkdir(parents=True, exist_ok=True)

    csv_path = results_dir / "ppo_training.csv"
    model_path = run_models_dir / f"ppo_{args.scenario}_model.pth"
    config_path = results_dir / "run_config.json"

    run_config = {
        "run_name": run_name,
        "scenario": args.scenario,
        "sumo_config": str(config_file),
        "episodes": args.episodes,
        "base_seed": args.seed,
        "first_sumo_seed": args.first_sumo_seed,
        "rollout_steps": args.rollout_steps,
        "reward_scale": args.reward_scale,
        "duration_aware": args.duration_aware,
        "gamma": args.gamma,
        "gamma_per_second": gamma_per_second,
        "gae_lambda": args.gae_lambda,
        "clip_epsilon": args.clip_epsilon,
        "entropy_coef": args.entropy_coef,
        "value_loss_coef": args.value_loss_coef,
        "max_grad_norm": args.max_grad_norm,
        "ppo_epochs": args.ppo_epochs,
        "mini_batch_size": args.mini_batch_size,
        "hidden_size": args.hidden_size,
        "actor_lr": args.actor_lr,
        "critic_lr": args.critic_lr,
        "value_loss_type": args.value_loss_type,
    }
    config_path.write_text(json.dumps(run_config, indent=2), encoding="utf-8")

    env = TrafficEnv(
        use_gui=False,
        config_file=config_file,
        discounted_rewards=args.duration_aware,
        gamma_per_second=gamma_per_second,
    )

    agent = PPOAgent(
        state_size=state_size,
        action_size=action_size,
        hidden_size=args.hidden_size,
        actor_lr=args.actor_lr,
        critic_lr=args.critic_lr,
        gamma=args.gamma,
        gamma_per_second=gamma_per_second,
        duration_aware=args.duration_aware,
        gae_lambda=args.gae_lambda,
        clip_epsilon=args.clip_epsilon,
        entropy_coef=args.entropy_coef,
        value_loss_coef=args.value_loss_coef,
        max_grad_norm=args.max_grad_norm,
        ppo_epochs=args.ppo_epochs,
        mini_batch_size=args.mini_batch_size,
        value_loss_type=args.value_loss_type,
    )

    try:
        with open(csv_path, mode="w", newline="", encoding="utf-8") as file:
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
                "Policy Loss",
                "Value Loss",
                "Entropy",
                "Approx KL",
                "Clip Fraction",
            ])

            for episode in range(1, args.episodes + 1):
                sumo_seed = args.first_sumo_seed + episode
                state, _ = env.reset(seed=sumo_seed)

                total_reward = 0.0
                steps = 0
                done = False
                update_logs = []

                while not done:
                    action, log_prob, value = agent.select_action(
                        state,
                        explore=True,
                    )

                    (
                        next_state,
                        reward,
                        terminated,
                        truncated,
                        info,
                    ) = env.step(action)

                    done = terminated or truncated
                    duration = info["duration_seconds"]
                    if duration <= 0:
                        raise RuntimeError(
                            "Environment returned a non-positive duration."
                        )

                    # Bootstrap critic value at truncation (terminated=False).
                    next_value = 0.0 if terminated else agent.get_value(next_state)

                    # Scale reward for training stability only; log unscaled reward.
                    scaled_reward = reward * args.reward_scale

                    agent.remember(
                        state=state,
                        action=action,
                        log_prob=log_prob,
                        reward=scaled_reward,
                        value=value,
                        next_value=next_value,
                        terminated=terminated,
                        episode_end=done,
                        duration_seconds=duration,
                    )

                    total_reward += reward
                    steps += 1
                    state = next_state

                    if len(agent.buffer) >= args.rollout_steps:
                        stats = agent.update()
                        if stats is not None:
                            update_logs.append(stats)

                # Flush any remaining transitions at the end of the final episode.
                if episode == args.episodes and len(agent.buffer) > 0:
                    stats = agent.update()
                    if stats is not None:
                        update_logs.append(stats)

                metrics = env.get_episode_metrics()
                average_queue = metrics["average_queue"]
                average_waiting = metrics["average_waiting"]
                throughput = metrics["throughput"]
                simulation_seconds = metrics["simulation_seconds"]

                if update_logs:
                    policy_loss = float(np.mean([u["policy_loss"] for u in update_logs]))
                    value_loss = float(np.mean([u["value_loss"] for u in update_logs]))
                    entropy = float(np.mean([u["entropy"] for u in update_logs]))
                    approx_kl = float(np.mean([u["approx_kl"] for u in update_logs]))
                    clip_fraction = float(np.mean([u["clip_fraction"] for u in update_logs]))
                else:
                    policy_loss = ""
                    value_loss = ""
                    entropy = ""
                    approx_kl = ""
                    clip_fraction = ""

                writer.writerow([
                    episode,
                    sumo_seed,
                    total_reward,
                    average_queue,
                    average_waiting,
                    throughput,
                    simulation_seconds,
                    steps,
                    policy_loss,
                    value_loss,
                    entropy,
                    approx_kl,
                    clip_fraction,
                ])
                file.flush()

                loss_str = (
                    f"PLoss: {policy_loss:.4f} | VLoss: {value_loss:.4f} | Ent: {entropy:.4f}"
                    if update_logs
                    else "Update: buffered"
                )
                print(
                    f"Episode {episode}/{args.episodes} | "
                    f"Seed: {sumo_seed} | "
                    f"Reward: {total_reward:.2f} | "
                    f"Queue: {average_queue:.3f} | "
                    f"Waiting: {average_waiting:.3f} | "
                    f"Throughput: {throughput} | "
                    f"Steps: {steps} | "
                    f"{loss_str}"
                )

                if episode % args.save_every == 0:
                    agent.save(model_path)

        print("\nPPO training completed!")
        agent.save(model_path)
        print("Training CSV saved:", csv_path)
        print("Run config saved:", config_path)
        print("Final model saved:", model_path)
    finally:
        env.close()


if __name__ == "__main__":
    main()
