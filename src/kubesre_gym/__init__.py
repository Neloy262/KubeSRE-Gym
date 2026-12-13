"""KubeSRE-Gym: Gymnasium RL/RLVR environment for Kubernetes incident remediation."""

from __future__ import annotations

import gymnasium as gym

from kubesre_gym.env import KubeSREGymEnv
from kubesre_gym.spaces import ACTION_SPECS, OBS_DIM, SERVICES

ENV_ID = "kubesre_gym/IncidentRemediation-v0"

if ENV_ID not in gym.envs.registry:
    gym.register(
        id=ENV_ID,
        entry_point="kubesre_gym.env:KubeSREGymEnv",
    )

__all__ = [
    "ACTION_SPECS",
    "ENV_ID",
    "KubeSREGymEnv",
    "OBS_DIM",
    "SERVICES",
]
