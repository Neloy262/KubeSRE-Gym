"""Gymnasium API compliance and scenario resolution smoke tests."""

from __future__ import annotations

import warnings

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

import kubesre_gym  # noqa: F401
from kubesre_gym.env import KubeSREGymEnv
from kubesre_gym.scenarios.registry import ScenarioRegistry
from kubesre_gym.spaces import NUM_ACTIONS, OBS_DIM


def test_gym_registration_and_check_env_zero_warnings() -> None:
    """Verify check_env() passes with zero warnings on the registered environment."""
    env = gym.make("kubesre_gym/IncidentRemediation-v0", split="all")
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            check_env(env.unwrapped, skip_render_check=False)
        assert len(caught) == 0, f"check_env emitted warnings: {[str(w.message) for w in caught]}"
    finally:
        env.close()


def test_observation_and_action_spaces() -> None:
    env = KubeSREGymEnv(split="all")
    assert env.observation_space.shape == (OBS_DIM,)
    assert env.observation_space.dtype == np.float32
    assert env.action_space.n == NUM_ACTIONS

    obs, info = env.reset(seed=123, options={"scenario_id": "S1_CPU_SPIKE"})
    assert env.observation_space.contains(obs)
    assert info["scenario_id"] == "S1_CPU_SPIKE"
    assert "pod_statuses" in info
    assert "warning_events" in info
    assert "error_logs" in info
    env.close()


def test_all_eight_scenarios_load_and_split_correctly() -> None:
    registry = ScenarioRegistry()
    train = [s.id for s in registry.list_scenarios("train")]
    test = [s.id for s in registry.list_scenarios("test")]
    assert train == [
        "S1_CPU_SPIKE",
        "S2_OOM_LOOP",
        "S3_BAD_ROLLOUT",
        "S4_MEM_LEAK",
        "S5_DB_POOL",
    ]
    assert test == [
        "S6_NET_POLICY",
        "S7_NOISY_TRAFFIC",
        "S8_COMPOUND",
    ]


@pytest.mark.parametrize(
    ("scenario_id", "actions"),
    [
        ("S1_CPU_SPIKE", [1, 1, 2, 2, 2, 0, 0, 0]),
        ("S2_OOM_LOOP", [8, 5, 0, 0, 0]),
        ("S3_BAD_ROLLOUT", [7, 0, 0, 0]),
        ("S4_MEM_LEAK", [9, 5, 0, 0, 0]),
        ("S5_DB_POOL", [9, 5, 0, 0, 0]),
        ("S6_NET_POLICY", [10, 0, 0, 0]),
        ("S7_NOISY_TRAFFIC", [0, 0, 0]),
        ("S8_COMPOUND", [7, 1, 1, 2, 2, 0, 0, 0]),
    ],
)
def test_expected_remediation_resolves_each_scenario(
    scenario_id: str, actions: list[int]
) -> None:
    """Every scenario resolves cleanly within its expected remediation sequence."""
    env = KubeSREGymEnv(split="all", scenario_id=scenario_id)
    obs, _ = env.reset(seed=7)
    assert env.observation_space.contains(obs)

    terminated = False
    truncated = False
    total_reward = 0.0
    last_info: dict = {}

    for act in actions:
        obs, reward, terminated, truncated, last_info = env.step(act)
        assert env.observation_space.contains(obs)
        total_reward += reward
        if terminated or truncated:
            break

    assert terminated is True, f"{scenario_id} did not terminate; last_info={last_info}"
    assert truncated is False
    assert last_info["resolved"] is True
    assert last_info["healthy_streak"] == 3
    assert total_reward > 0.0
    env.close()
