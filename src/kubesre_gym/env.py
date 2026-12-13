"""Core Gymnasium environment for KubeSRE-Gym Kubernetes incident remediation."""

from __future__ import annotations

from typing import Any, Literal

import gymnasium as gym
import numpy as np

from kubesre_gym.backends.base import ClusterBackend
from kubesre_gym.backends.fast_sim import FastSimBackend
from kubesre_gym.scenarios.registry import ScenarioRegistry, SplitFilter
from kubesre_gym.scenarios.schema import ScenarioSpec
from kubesre_gym.spaces import (
    ClusterSnapshot,
    build_action_space,
    build_observation_space,
    get_action_spec,
    snapshot_to_info,
    snapshot_to_obs,
)
from kubesre_gym.verifier.grader import VerifierGrader
from kubesre_gym.verifier.guardrails import (
    TARGET_NAMESPACE,
    check_action_safety,
    check_state_safety,
)

BackendType = Literal["fast_sim", "k8s_live"]


class KubeSREGymEnv(gym.Env[np.ndarray, int]):
    """Gymnasium-compatible RL & RLVR environment for Kubernetes incident remediation.

    Both the high-throughput discrete-event simulator (`fast_sim`) and the live
    `kind` cluster backend (`k8s_live`) share this exact environment contract,
    YAML scenario registry, and anti-reward-hacking verifier.
    """

    metadata = {"render_modes": ["human", "ansi"], "render_fps": 4}

    def __init__(
        self,
        backend: BackendType | ClusterBackend = "fast_sim",
        split: SplitFilter = "train",
        scenario_id: str | None = None,
        render_mode: str | None = None,
        backend_kwargs: dict[str, Any] | None = None,
        registry: ScenarioRegistry | None = None,
    ) -> None:
        super().__init__()
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(
                f"Unsupported render_mode={render_mode!r}; expected {self.metadata['render_modes']}"
            )
        self.render_mode = render_mode
        self.split: SplitFilter = split
        self.default_scenario_id = scenario_id
        self.registry = registry or ScenarioRegistry()
        self.backend = self._init_backend(backend, backend_kwargs or {})

        self.observation_space = build_observation_space()
        self.action_space = build_action_space()

        self._scenario: ScenarioSpec | None = None
        self._grader: VerifierGrader | None = None
        self._last_snapshot: ClusterSnapshot | None = None
        self._step_count: int = 0
        self._last_render_text: str = ""

    def _init_backend(
        self,
        backend: BackendType | ClusterBackend,
        backend_kwargs: dict[str, Any],
    ) -> ClusterBackend:
        if isinstance(backend, ClusterBackend):
            return backend
        if backend == "fast_sim":
            return FastSimBackend(**backend_kwargs)
        if backend == "k8s_live":
            from kubesre_gym.backends.k8s_live import K8sLiveBackend

            return K8sLiveBackend(**backend_kwargs)
        raise ValueError(f"Unknown backend={backend!r}; expected 'fast_sim' or 'k8s_live'")

    @property
    def current_scenario(self) -> ScenarioSpec | None:
        return self._scenario

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        opts = options or {}
        scenario_id = opts.get("scenario_id", self.default_scenario_id)
        split: SplitFilter = opts.get("split", self.split)

        self._scenario = self.registry.sample(
            rng=self.np_random,
            split=split,
            scenario_id=scenario_id,
        )
        self._grader = VerifierGrader(
            sla=self._scenario.sla,
            rewards=self._scenario.rewards,
        )
        self._step_count = 0
        self._last_snapshot = self.backend.reset(self._scenario, self.np_random)

        obs = snapshot_to_obs(
            snapshot=self._last_snapshot,
            tau_latency_ms=self._scenario.sla.tau_latency_ms,
            tau_error_rate=self._scenario.sla.tau_error_rate,
            healthy_streak=0,
            required_streak=self._scenario.sla.sustained_healthy_windows,
        )
        info = self._build_info(
            snapshot=self._last_snapshot,
            action_id=None,
            sla_violated=(
                self._last_snapshot.e2e_p95_latency_ms > self._scenario.sla.tau_latency_ms
                or self._last_snapshot.e2e_error_rate > self._scenario.sla.tau_error_rate
                or not self._last_snapshot.e2e_probe_ok
            ),
            healthy_window=False,
            healthy_streak=0,
            resolved=False,
            unsafe_violation=False,
            safety_violations=[],
            reward_breakdown={},
            action_message="Episode reset",
        )
        self._last_render_text = self._format_render(info)
        if self.render_mode == "human":
            print(self._last_render_text)
        return obs, info

    def step(
        self, action: int | np.integer
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self._scenario is None or self._grader is None or self._last_snapshot is None:
            raise RuntimeError("Environment must be reset() before calling step()")

        action_int = int(action)
        if not self.action_space.contains(action_int):
            raise ValueError(f"Action {action_int} is outside action_space {self.action_space}")

        self._step_count += 1
        pre_safety = check_action_safety(
            action_id=action_int,
            current_snapshot=self._last_snapshot,
            target_namespace=TARGET_NAMESPACE,
        )
        action_result, snapshot = self.backend.apply_action(action_int, self.np_random)
        self._last_snapshot = snapshot

        post_safety = check_state_safety(
            snapshot=snapshot,
            rbac_violation=action_result.rbac_violation,
            resource_deleted=action_result.resource_deleted,
            pre_check=pre_safety,
        )

        evaluation = self._grader.evaluate(
            snapshot=snapshot,
            action_id=action_int,
            step_count=self._step_count,
            safety=post_safety,
        )

        obs = snapshot_to_obs(
            snapshot=snapshot,
            tau_latency_ms=self._scenario.sla.tau_latency_ms,
            tau_error_rate=self._scenario.sla.tau_error_rate,
            healthy_streak=evaluation.healthy_streak,
            required_streak=self._scenario.sla.sustained_healthy_windows,
        )
        info = self._build_info(
            snapshot=snapshot,
            action_id=action_int,
            sla_violated=evaluation.sla_violated,
            healthy_window=evaluation.healthy_window,
            healthy_streak=evaluation.healthy_streak,
            resolved=evaluation.resolved,
            unsafe_violation=evaluation.unsafe_violation,
            safety_violations=post_safety.violations,
            reward_breakdown=evaluation.breakdown,
            action_message=action_result.message,
        )
        self._last_render_text = self._format_render(info)
        if self.render_mode == "human":
            print(self._last_render_text)

        return (
            obs,
            float(evaluation.reward),
            bool(evaluation.terminated),
            bool(evaluation.truncated),
            info,
        )

    def render(self) -> str | None:
        if self.render_mode == "ansi":
            return self._last_render_text
        if self.render_mode == "human":
            print(self._last_render_text)
            return None
        return None

    def close(self) -> None:
        self.backend.close()

    def _build_info(
        self,
        snapshot: ClusterSnapshot,
        action_id: int | None,
        sla_violated: bool,
        healthy_window: bool,
        healthy_streak: int,
        resolved: bool,
        unsafe_violation: bool,
        safety_violations: list[str],
        reward_breakdown: dict[str, float],
        action_message: str,
    ) -> dict[str, Any]:
        assert self._scenario is not None
        spec = get_action_spec(action_id) if action_id is not None else None
        base = snapshot_to_info(snapshot)
        base.update(
            {
                "scenario_id": self._scenario.id,
                "scenario_name": self._scenario.name,
                "split": self._scenario.split,
                "step_count": self._step_count,
                "max_episode_steps": self._scenario.sla.max_episode_steps,
                "tau_latency_ms": self._scenario.sla.tau_latency_ms,
                "tau_error_rate": self._scenario.sla.tau_error_rate,
                "action_id": action_id,
                "action_name": spec.name if spec else None,
                "target_service": spec.target_service if spec else None,
                "action_message": action_message,
                "sla_violated": sla_violated,
                "healthy_window": healthy_window,
                "healthy_streak": healthy_streak,
                "required_healthy_windows": self._scenario.sla.sustained_healthy_windows,
                "resolved": resolved,
                "unsafe_violation": unsafe_violation,
                "safety_violations": safety_violations,
                "reward_breakdown": reward_breakdown,
            }
        )
        return base

    def _format_render(self, info: dict[str, Any]) -> str:
        svc_summary = " | ".join(
            f"{svc}:cpu={d['cpu_util']:.2f},mem={d['mem_util']:.2f},rep={d['ready_replicas']}/{d['desired_replicas']}({d['pod_status']})"
            for svc, d in info["services"].items()
        )
        return (
            f"[{info['scenario_id']} step={info['step_count']}/{info['max_episode_steps']}] "
            f"action={info['action_name']}({info['target_service']}) "
            f"p95={info['p95_latency_ms']:.1f}ms err={info['error_rate']:.3f} "
            f"probe={info['probe_ok']} streak={info['healthy_streak']}/{info['required_healthy_windows']} "
            f"unsafe={info['unsafe_violation']} || {svc_summary}"
        )
