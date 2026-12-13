"""Determinism tests: identical seeds must produce bit-for-bit identical rollouts."""

from __future__ import annotations

import numpy as np
import pytest

from kubesre_gym.env import KubeSREGymEnv


def _run_rollout(
    seed: int, split: str, actions: list[int], scenario_id: str | None = None
) -> tuple[list[np.ndarray], list[float], list[bool], list[bool], list[str]]:
    env = KubeSREGymEnv(split=split, scenario_id=scenario_id)
    obs_list: list[np.ndarray] = []
    rewards: list[float] = []
    terminateds: list[bool] = []
    truncateds: list[bool] = []
    scenarios: list[str] = []

    obs, info = env.reset(seed=seed)
    obs_list.append(obs.copy())
    scenarios.append(info["scenario_id"])

    for act in actions:
        obs, reward, terminated, truncated, info = env.step(act)
        obs_list.append(obs.copy())
        rewards.append(reward)
        terminateds.append(terminated)
        truncateds.append(truncated)
        if terminated or truncated:
            break

    env.close()
    return obs_list, rewards, terminateds, truncateds, scenarios


@pytest.mark.parametrize("seed", [0, 42, 1337, 99999])
def test_identical_seeds_produce_bit_for_bit_identical_rollouts(seed: int) -> None:
    action_seq = [1, 2, 0, 5, 7, 8, 9, 10, 0, 0, 3, 0]
    run_a = _run_rollout(seed=seed, split="all", actions=action_seq)
    run_b = _run_rollout(seed=seed, split="all", actions=action_seq)

    assert run_a[4] == run_b[4], "Scenario sampling diverged for identical seed"
    assert len(run_a[0]) == len(run_b[0])
    for oa, ob in zip(run_a[0], run_b[0], strict=True):
        assert np.array_equal(oa, ob), "Observations were not bit-for-bit identical"
    assert run_a[1] == run_b[1], "Rewards diverged for identical seed"
    assert run_a[2] == run_b[2], "Terminated flags diverged"
    assert run_a[3] == run_b[3], "Truncated flags diverged"


def test_different_seeds_produce_distinct_trajectories() -> None:
    action_seq = [0, 0, 0, 0, 0]
    run_a = _run_rollout(seed=10, split="train", actions=action_seq, scenario_id="S1_CPU_SPIKE")
    run_b = _run_rollout(seed=20, split="train", actions=action_seq, scenario_id="S1_CPU_SPIKE")
    assert not np.array_equal(run_a[0][0], run_b[0][0])
