"""Evaluate Fixed-Time, all four DQN models, and PPO on identical conditions.

All controllers are evaluated deterministically on an undiscounted TrafficEnv
using the project's existing seed sets:
- normal scenario: [2001, 2002, 2003, 2004, 2005]
- high scenario:   [11, 22, 33, 44, 55]

Results are always written to a unique timestamped directory so historical CSVs
are never overwritten.
"""

import argparse
import csv
import statistics
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.dqn_agent import DQNAgent
from src.agents.duration_aware_dqn_agent import DurationAwareDQNAgent
from src.agents.ppo_agent import PPOAgent
from src.environment.traffic_env import TrafficEnv
from src.utils.paths import (
    EVALUATION_RESULTS_DIR,
    HIGH_MODEL_PATH,
    HIGH_SUMO_CONFIG,
    MODELS_DIR,
    NORMAL_MODEL_PATH,
    NORMAL_SUMO_CONFIG,
)

STATE_SIZE = 10
ACTION_SIZE = 4

NORMAL_SEEDS = [2001, 2002, 2003, 2004, 2005]
HIGH_SEEDS = [11, 22, 33, 44, 55]

CONTROLLERS = [
    "fixed",
    "normal_dqn",
    "high_dqn",
    "duration_aware_dqn",
    "randomized_dqn",
    "ppo",
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compare Fixed-Time, DQN variants, and PPO."
    )
    parser.add_argument(
        "--ppo-model",
        type=Path,
        required=True,
        help="Path to a trained PPO checkpoint (.pth).",
    )
    parser.add_argument(
        "--scenario",
        choices=["normal", "high"],
        default="normal",
        help="Traffic scenario to evaluate on (default: normal).",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Run the first seed only and write to results/evaluation/debug_runs/.",
    )
    return parser.parse_args()


def load_agents(ppo_model_path):
    normal_model = NORMAL_MODEL_PATH
    high_model = HIGH_MODEL_PATH
    duration_aware_model = MODELS_DIR / "duration_aware_dqn_model.pth"
    randomized_model = MODELS_DIR / "dqn_randomized_model.pth"

    for path in [
        normal_model,
        high_model,
        duration_aware_model,
        randomized_model,
        ppo_model_path,
    ]:
        if not path.exists():
            raise FileNotFoundError(f"Model not found: {path}")

    print("Loading normal DQN...")
    normal_agent = DQNAgent(state_size=STATE_SIZE, action_size=ACTION_SIZE)
    normal_agent.load(normal_model)

    print("Loading high-traffic DQN...")
    high_agent = DQNAgent(state_size=STATE_SIZE, action_size=ACTION_SIZE)
    high_agent.load(high_model)

    print("Loading duration-aware DQN...")
    duration_agent = DurationAwareDQNAgent(
        state_size=STATE_SIZE,
        action_size=ACTION_SIZE,
    )
    duration_agent.load(duration_aware_model)

    print("Loading randomized DQN...")
    randomized_agent = DQNAgent(state_size=STATE_SIZE, action_size=ACTION_SIZE)
    randomized_agent.load(randomized_model)

    print("Loading PPO agent...")
    ppo_agent = PPOAgent(state_size=STATE_SIZE, action_size=ACTION_SIZE)
    ppo_agent.load(ppo_model_path, load_optimizer=False)

    return {
        "normal_dqn": normal_agent,
        "high_dqn": high_agent,
        "duration_aware_dqn": duration_agent,
        "randomized_dqn": randomized_agent,
        "ppo": ppo_agent,
    }


def run_experiment(controller, seed, config_file, agents):
    env = TrafficEnv(
        use_gui=False,
        config_file=config_file,
        discounted_rewards=False,
    )

    try:
        state, _ = env.reset(seed=seed)
        total_reward = 0.0
        done = False

        fixed_actions = [1, 1, 2]
        fixed_index = 0

        while not done:
            if controller == "fixed":
                action = fixed_actions[fixed_index]
                fixed_index = (fixed_index + 1) % len(fixed_actions)
            elif controller == "ppo":
                action = agents["ppo"].select_greedy_action(state)
            elif controller in agents:
                action = agents[controller].select_action(state, explore=False)
            else:
                raise ValueError(f"Unknown controller: {controller}")

            next_state, reward, terminated, truncated, _ = env.step(action)
            total_reward += reward
            done = terminated or truncated
            state = next_state

        metrics = env.get_episode_metrics()
        return {
            "controller": controller,
            "seed": seed,
            "total_reward": total_reward,
            "average_queue": metrics["average_queue"],
            "average_waiting": metrics["average_waiting"],
            "throughput": metrics["throughput"],
            "simulation_seconds": metrics["simulation_seconds"],
        }
    finally:
        env.close()


def main():
    args = parse_args()

    if args.scenario == "high":
        config_file = HIGH_SUMO_CONFIG
        benchmark_seeds = HIGH_SEEDS
    else:
        config_file = NORMAL_SUMO_CONFIG
        benchmark_seeds = NORMAL_SEEDS

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.debug:
        seeds = [benchmark_seeds[0]]
        results_dir = (
            EVALUATION_RESULTS_DIR
            / "debug_runs"
            / f"ppo_comparison_{args.scenario}_debug_{run_id}"
        )
    else:
        seeds = benchmark_seeds
        results_dir = (
            EVALUATION_RESULTS_DIR
            / f"ppo_comparison_{args.scenario}_{run_id}"
        )

    results_dir.mkdir(parents=True, exist_ok=True)
    detail_path = results_dir / f"ppo_comparison_{args.scenario}_details.csv"
    summary_path = results_dir / f"ppo_comparison_{args.scenario}_summary.csv"

    agents = load_agents(args.ppo_model)

    all_results = []
    for seed in seeds:
        print("\n================================")
        print(f"EVALUATION SEED ({args.scenario}): {seed}")
        print("================================")

        for controller in CONTROLLERS:
            print("\nController:", controller)
            result = run_experiment(controller, seed, config_file, agents)
            all_results.append(result)
            print(
                f"Queue: {result['average_queue']:.3f} | "
                f"Waiting: {result['average_waiting']:.3f} | "
                f"Throughput: {result['throughput']} | "
                f"Reward: {result['total_reward']:.2f}"
            )

    with open(detail_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "controller",
                "seed",
                "total_reward",
                "average_queue",
                "average_waiting",
                "throughput",
                "simulation_seconds",
            ],
        )
        writer.writeheader()
        writer.writerows(all_results)

    summary = {}
    metrics_list = [
        "average_queue",
        "average_waiting",
        "throughput",
        "total_reward",
    ]
    for controller in CONTROLLERS:
        rows = [r for r in all_results if r["controller"] == controller]
        summary[controller] = {}
        for metric in metrics_list:
            values = [r[metric] for r in rows]
            summary[controller][metric] = {
                "mean": statistics.mean(values),
                "std": statistics.stdev(values) if len(values) > 1 else 0.0,
            }

    print(f"\n========== SIX CONTROLLER RESULTS ({args.scenario.upper()}) ==========\n")
    for metric, label in [
        ("average_queue", "Average queue"),
        ("average_waiting", "Average waiting"),
        ("throughput", "Throughput"),
        ("total_reward", "Total reward"),
    ]:
        print(f"\n{label}")
        for controller in CONTROLLERS:
            v = summary[controller][metric]
            print(f"{controller:<23}{v['mean']:>12.3f} ± {v['std']:.3f}")

    print("\n========== IMPROVEMENT OVER FIXED-TIME ==========")
    for controller in CONTROLLERS[1:]:
        print(f"\nController: {controller}")
        for metric, label in [
            ("average_queue", "Queue reduction"),
            ("average_waiting", "Waiting reduction"),
        ]:
            fixed = summary["fixed"][metric]["mean"]
            current = summary[controller][metric]["mean"]
            improvement = ((fixed - current) / max(abs(fixed), 1e-9)) * 100
            print(f"{label}: {improvement:.2f}%")

    with open(summary_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["Controller", "Metric", "Mean", "Standard Deviation"])
        for controller in CONTROLLERS:
            for metric, values in summary[controller].items():
                writer.writerow([
                    controller,
                    metric,
                    values["mean"],
                    values["std"],
                ])

    print("\nDetailed results saved:", detail_path)
    print("Summary saved:", summary_path)
    print("\nSix-controller PPO evaluation completed!")


if __name__ == "__main__":
    main()
