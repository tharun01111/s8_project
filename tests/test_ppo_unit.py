"""Lightweight unit tests for PPOAgent, RolloutBuffer, and SMDP-GAE.

Runs entirely on synthetic data without launching SUMO.
"""

import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.ppo_agent import (
    ActorNetwork,
    CriticNetwork,
    PPOAgent,
    RolloutBuffer,
)


def test_actor_and_critic_dimensions_and_probs():
    torch.manual_seed(42)
    actor = ActorNetwork(state_size=10, action_size=4, hidden_size=128)
    critic = CriticNetwork(state_size=10, hidden_size=128)

    single = torch.rand(1, 10)
    batch = torch.rand(16, 10)

    logits_s = actor(single)
    probs_s = actor.get_probs(single)
    assert logits_s.shape == (1, 4)
    assert probs_s.shape == (1, 4)
    assert torch.all(probs_s >= 0.0) and torch.all(probs_s <= 1.0)
    assert torch.allclose(probs_s.sum(dim=-1), torch.ones(1), atol=1e-6)

    logits_b = actor(batch)
    probs_b = actor.get_probs(batch)
    assert logits_b.shape == (16, 4)
    assert probs_b.shape == (16, 4)
    assert torch.isfinite(logits_b).all()
    assert torch.allclose(probs_b.sum(dim=-1), torch.ones(16), atol=1e-6)

    val_s = critic(single)
    val_b = critic(batch)
    assert val_s.shape == (1, 1)
    assert val_b.shape == (16, 1)
    assert torch.isfinite(val_b).all()

    print("PASS: test_actor_and_critic_dimensions_and_probs")


def test_gae_ordinary_terminal_and_truncation():
    gamma_sec = 0.99 ** (1 / 10)
    lam = 0.95

    buf = RolloutBuffer()
    s = np.zeros(10, dtype=np.float32)

    # t=0: ordinary step (d=10 -> gamma_t=0.99)
    buf.add(s, 0, -1.0, reward=-2.0, value=1.0, next_value=3.0,
            terminated=False, episode_end=False, duration_seconds=10)
    # t=1: truncation (terminated=False, episode_end=True, d=5) -> bootstrap, stop carryover
    buf.add(s, 1, -1.0, reward=-1.0, value=3.0, next_value=4.0,
            terminated=False, episode_end=True, duration_seconds=5)
    # t=2: new episode genuine termination (terminated=True, episode_end=True, d=15) -> no bootstrap
    buf.add(s, 2, -1.0, reward=-5.0, value=2.0, next_value=99.0,
            terminated=True, episode_end=True, duration_seconds=15)

    raw_adv, norm_adv, returns = buf.compute_gae(
        gamma_per_second=gamma_sec,
        gae_lambda=lam,
        duration_aware=True,
        fixed_gamma=0.99,
    )

    g0 = gamma_sec ** 10
    g1 = gamma_sec ** 5
    # t=2 (terminal: next_value=99 must be masked out)
    exp_a2 = -5.0 + 0.0 - 2.0
    # t=1 (truncated: next_value=4.0 MUST be bootstrapped, A_2 MUST NOT carry over)
    exp_a1 = -1.0 + g1 * 4.0 - 3.0
    # t=0 (ordinary: bootstraps next_value=3.0 and carries over A_1)
    exp_a0 = (-2.0 + g0 * 3.0 - 1.0) + g0 * lam * exp_a1

    assert np.isclose(raw_adv[2], exp_a2, atol=1e-5), (raw_adv[2], exp_a2)
    assert np.isclose(raw_adv[1], exp_a1, atol=1e-5), (raw_adv[1], exp_a1)
    assert np.isclose(raw_adv[0], exp_a0, atol=1e-5), (raw_adv[0], exp_a0)
    assert np.allclose(returns, raw_adv + np.array([1.0, 3.0, 2.0]), atol=1e-5)
    assert np.isfinite(norm_adv).all()

    # Single-step rollout buffer must not produce NaN/Inf.
    single_buf = RolloutBuffer()
    single_buf.add(s, 0, -0.5, reward=-1.0, value=0.5, next_value=1.0,
                   terminated=False, episode_end=True, duration_seconds=10)
    _, n_adv_1, ret_1 = single_buf.compute_gae(gamma_per_second=gamma_sec, gae_lambda=lam)
    assert np.isfinite(n_adv_1).all() and np.isfinite(ret_1).all()

    # Constant-advantage buffer (std == 0) must not produce NaN/Inf.
    const_buf = RolloutBuffer()
    for _ in range(4):
        const_buf.add(s, 0, -0.5, reward=-1.0, value=0.0, next_value=0.0,
                      terminated=True, episode_end=True, duration_seconds=10)
    _, n_adv_c, _ = const_buf.compute_gae(gamma_per_second=gamma_sec, gae_lambda=lam)
    assert np.isfinite(n_adv_c).all() and np.allclose(n_adv_c, 0.0, atol=1e-6)

    # Non-positive duration must raise ValueError.
    try:
        const_buf.add(s, 0, -0.5, -1.0, 0.0, 0.0, False, False, 0)
        raise AssertionError("Expected ValueError for duration_seconds=0")
    except ValueError:
        pass

    print("PASS: test_gae_ordinary_terminal_and_truncation")


def test_duration_aware_discount_consistency():
    """Verify SMDP-GAE return matches TrafficEnv's per-second discounted sum."""
    gamma_sec = 0.99 ** (1 / 10)
    per_sec_rewards = [-1.0, -2.0, -3.0, -1.5, -0.5, -2.5, -1.0, -3.5, -2.0, -1.0, -0.5, -1.5]
    durations = [5, 4, 3]  # sums to 12 seconds

    # True discounted return from t=0 at 1-second resolution
    true_return = sum((gamma_sec ** k) * r for k, r in enumerate(per_sec_rewards))

    # Grouped into variable-duration action rewards exactly like TrafficEnv.advance_simulation
    idx = 0
    buf = RolloutBuffer()
    s = np.zeros(10, dtype=np.float32)
    for step_i, d in enumerate(durations):
        chunk = per_sec_rewards[idx:idx + d]
        idx += d
        step_reward = sum((gamma_sec ** k) * r for k, r in enumerate(chunk))
        is_end = (step_i == len(durations) - 1)
        buf.add(
            state=s,
            action=0,
            log_prob=-1.0,
            reward=step_reward,
            value=0.0,
            next_value=0.0,
            terminated=is_end,
            episode_end=is_end,
            duration_seconds=d,
        )

    # With lambda=1.0 and zero critic values, GAE return at t=0 equals exact MC return.
    _, _, returns = buf.compute_gae(
        gamma_per_second=gamma_sec,
        gae_lambda=1.0,
        duration_aware=True,
    )
    assert np.isclose(returns[0], true_return, atol=1e-5), (returns[0], true_return)

    # Compare fixed-gamma vs duration-aware discount factors.
    _, _, returns_fixed = buf.compute_gae(
        gamma_per_second=gamma_sec,
        gae_lambda=1.0,
        duration_aware=False,
        fixed_gamma=0.99,
    )
    assert not np.isclose(returns_fixed[0], true_return, atol=1e-3)

    print("PASS: test_duration_aware_discount_consistency")


def test_ppo_update_changes_params_and_clears_buffer():
    np.random.seed(42)
    torch.manual_seed(42)

    agent = PPOAgent(
        state_size=10,
        action_size=4,
        ppo_epochs=3,
        mini_batch_size=16,
        device="cpu",
    )

    actor_before = [p.clone() for p in agent.actor.parameters()]
    critic_before = [p.clone() for p in agent.critic.parameters()]

    rng = np.random.default_rng(123)
    for i in range(40):
        s = rng.random(10, dtype=np.float32)
        a, lp, v = agent.select_action(s, explore=True)
        ns = rng.random(10, dtype=np.float32)
        nv = agent.get_value(ns)
        r = float(-rng.uniform(0.05, 0.5))
        ep_end = (i == 19 or i == 39)
        d = int(rng.choice([4, 5, 10, 15]))
        agent.remember(s, a, lp, r, v, nv, terminated=False, episode_end=ep_end, duration_seconds=d)

    assert len(agent.buffer) == 40
    stats = agent.update()

    assert len(agent.buffer) == 0, "Rollout buffer must be cleared after update()"
    assert agent.update_steps == 1
    assert all(np.isfinite(val) for val in stats.values()), stats

    actor_changed = any(
        not torch.equal(b, a) for b, a in zip(actor_before, agent.actor.parameters())
    )
    critic_changed = any(
        not torch.equal(b, a) for b, a in zip(critic_before, agent.critic.parameters())
    )
    assert actor_changed, "Actor parameters did not update!"
    assert critic_changed, "Critic parameters did not update!"

    print("PASS: test_ppo_update_changes_params_and_clears_buffer | stats:", stats)


def test_checkpoint_save_load_and_deterministic_selection():
    np.random.seed(7)
    torch.manual_seed(7)

    agent = PPOAgent(state_size=10, action_size=4, duration_aware=True, device="cpu")
    # Perform one tiny update so optimizer state is populated.
    s = np.linspace(0.0, 1.0, 10, dtype=np.float32)
    for i in range(10):
        a, lp, v = agent.select_action(s, explore=True)
        agent.remember(s, a, lp, -0.2, v, v, False, i == 9, duration_seconds=10)
    agent.update()

    test_state = np.array([0.1, 0.8, 0.2, 0.4, 0.3, 0.9, 0.1, 0.5, 1.0, 0.2], dtype=np.float32)
    expected_greedy = agent.select_greedy_action(test_state)
    expected_action_tuple = agent.select_action(test_state, explore=False)
    assert expected_action_tuple[0] == expected_greedy
    # Repeated deterministic calls must agree.
    for _ in range(10):
        assert agent.select_greedy_action(test_state) == expected_greedy
    expected_val = agent.get_value(test_state)

    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = Path(tmpdir) / "ppo_test.pth"
        agent.save(ckpt_path)

        loaded = PPOAgent(state_size=10, action_size=4, device="cpu")
        loaded.load(ckpt_path, load_optimizer=True)

        assert loaded.update_steps == agent.update_steps
        assert loaded.duration_aware == agent.duration_aware
        assert np.isclose(loaded.gamma_per_second, agent.gamma_per_second, atol=1e-12)
        assert loaded.select_greedy_action(test_state) == expected_greedy
        assert np.isclose(loaded.get_value(test_state), expected_val, atol=1e-6)
        assert len(loaded.optimizer.state_dict()["state"]) > 0

        # Mismatched state_size must raise ValueError.
        bad = PPOAgent(state_size=8, action_size=4, device="cpu")
        try:
            bad.load(ckpt_path)
            raise AssertionError("Expected ValueError on state_size mismatch")
        except ValueError:
            pass

    print("PASS: test_checkpoint_save_load_and_deterministic_selection")


def main():
    test_actor_and_critic_dimensions_and_probs()
    test_gae_ordinary_terminal_and_truncation()
    test_duration_aware_discount_consistency()
    test_ppo_update_changes_params_and_clears_buffer()
    test_checkpoint_save_load_and_deterministic_selection()
    print("\nALL PPO UNIT TESTS PASSED!")


if __name__ == "__main__":
    main()
