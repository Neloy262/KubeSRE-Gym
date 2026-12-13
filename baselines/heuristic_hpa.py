"""Rule-based Kubernetes HPA + simple pod restart baseline agent."""

from __future__ import annotations

from typing import Any

import numpy as np

from kubesre_gym.spaces import PER_SERVICE_FEATURES


class HeuristicHPAAgent:
    """Standard CPU-threshold HorizontalPodAutoscaler + naive restart rule.

    Reacts to CPU thresholds (>70% scale up, <25% scale down) and pod restarts/
    unready replicas via rollout_restart. Cannot diagnose OOM limits, bad rollouts,
    ConfigMap regressions, or NetworkPolicy blocks, and is vulnerable to benign
    CPU bursts on S7_NOISY_TRAFFIC.
    """

    def __init__(
        self,
        cpu_scale_up_threshold: float = 0.70,
        cpu_scale_down_threshold: float = 0.25,
        mem_restart_threshold: float = 0.88,
    ) -> None:
        self.cpu_scale_up_threshold = cpu_scale_up_threshold
        self.cpu_scale_down_threshold = cpu_scale_down_threshold
        self.mem_restart_threshold = mem_restart_threshold

    def predict(
        self,
        obs: np.ndarray,
        info: dict[str, Any] | None = None,
        deterministic: bool = True,
    ) -> tuple[int, None]:
        """Choose a discrete action (0..10) from the normalized observation vector."""
        del deterministic  # Heuristic policy is strictly deterministic

        # Feature layout per service (8 features):
        # 0: cpu, 1: mem, 2: p95_lat_norm, 3: err_rate, 4: replica_ratio,
        # 5: restart_delta_norm, 6: recent_change, 7: healthy_probe
        gw = obs[0:PER_SERVICE_FEATURES]
        ord_s = obs[PER_SERVICE_FEATURES : 2 * PER_SERVICE_FEATURES]

        gw_cpu, _, _, _, gw_rep_ratio, gw_restarts, _, gw_probe = gw
        ord_cpu, ord_mem, _, _, ord_rep_ratio, ord_restarts, _, ord_probe = ord_s

        # 1. Standard HPA CPU threshold scaling (triggers even on benign CPU bursts!)
        if gw_cpu > self.cpu_scale_up_threshold and gw_rep_ratio < 0.99:
            return 1, None  # scale_up(api-gateway)
        if ord_cpu > self.cpu_scale_up_threshold and ord_rep_ratio < 0.99:
            return 2, None  # scale_up(order-service)

        # 2. Naive restart rule for crashloops, OOMs, or high memory pressure
        if ord_restarts > 0.0 or ord_mem > self.mem_restart_threshold or (ord_probe < 0.5 and ord_rep_ratio < 0.17):
            return 5, None  # rollout_restart(order-service)
        if gw_restarts > 0.0 or (gw_probe < 0.5 and gw_rep_ratio < 0.17):
            return 4, None  # rollout_restart(api-gateway)

        # 3. Scale down over-provisioned order-service when CPU is very low (>2 replicas)
        if (
            info is not None
            and "services" in info
            and ord_cpu < self.cpu_scale_down_threshold
            and info["services"]["order-service"]["desired_replicas"] > 2
        ):
            return 3, None  # scale_down(order-service)

        return 0, None  # noop
