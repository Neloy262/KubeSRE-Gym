"""Observation space, action space, telemetry dataclasses, and normalizers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from gymnasium import spaces

SERVICES: tuple[str, ...] = ("api-gateway", "order-service", "postgres", "redis")
SCALABLE_SERVICES: tuple[str, ...] = ("api-gateway", "order-service")

NUM_ACTIONS: int = 11
PER_SERVICE_FEATURES: int = 8
GLOBAL_FEATURES: int = 8
OBS_DIM: int = len(SERVICES) * PER_SERVICE_FEATURES + GLOBAL_FEATURES  # 40


@dataclass(frozen=True)
class ActionSpec:
    """Metadata describing a discrete remediation action."""

    action_id: int
    name: str
    target_service: str | None
    description: str


ACTION_SPECS: tuple[ActionSpec, ...] = (
    ActionSpec(0, "noop", None, "Take no remediation action and observe next window"),
    ActionSpec(1, "scale_up", "api-gateway", "Scale api-gateway replicas up by +1"),
    ActionSpec(2, "scale_up", "order-service", "Scale order-service replicas up by +1"),
    ActionSpec(3, "scale_down", "order-service", "Scale order-service replicas down by -1"),
    ActionSpec(4, "rollout_restart", "api-gateway", "Trigger rolling restart of api-gateway"),
    ActionSpec(5, "rollout_restart", "order-service", "Trigger rolling restart of order-service"),
    ActionSpec(6, "rollout_rollback", "api-gateway", "Rollback api-gateway to previous healthy revision"),
    ActionSpec(7, "rollout_rollback", "order-service", "Rollback order-service to previous healthy revision"),
    ActionSpec(8, "increase_mem_limit", "order-service", "Increase order-service memory limit by +256Mi"),
    ActionSpec(9, "reset_configmap_safe", "order-service", "Reset order-service ConfigMap to safe defaults"),
    ActionSpec(10, "restore_network_policy", None, "Restore default NetworkPolicy allowing Redis egress"),
)

ACTION_LOOKUP_BY_NAME_AND_SERVICE: dict[tuple[str, str | None], int] = {
    (spec.name, spec.target_service): spec.action_id for spec in ACTION_SPECS
}


@dataclass
class ServiceTelemetry:
    """Normalized and raw telemetry snapshot for a single microservice."""

    name: str
    cpu_util: float
    mem_util: float
    p95_latency_ms: float
    error_rate: float
    desired_replicas: int
    ready_replicas: int
    max_replicas: int
    restart_delta: int
    recent_change: bool
    healthy_probe: bool
    pod_status: str = "Running"
    memory_limit_mi: int = 512


@dataclass
class ClusterSnapshot:
    """Complete cluster telemetry & diagnostic snapshot shared by all backends."""

    services: dict[str, ServiceTelemetry]
    e2e_p95_latency_ms: float
    e2e_error_rate: float
    e2e_probe_ok: bool
    oom_event_detected: bool = False
    crashloop_event_detected: bool = False
    db_error_detected: bool = False
    net_error_detected: bool = False
    mem_trend: float = 0.5  # 0.5=flat, >0.5=rising, <0.5=falling
    warning_events: list[str] = field(default_factory=list)
    error_logs: list[str] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def scalable_replicas(self) -> int:
        return sum(self.services[svc].desired_replicas for svc in SCALABLE_SERVICES)

    @property
    def max_scalable_replicas(self) -> int:
        return max(1, sum(self.services[svc].max_replicas for svc in SCALABLE_SERVICES))


def build_observation_space() -> spaces.Box:
    """Return the flat, normalized Box(0, 1) observation space."""
    return spaces.Box(low=0.0, high=1.0, shape=(OBS_DIM,), dtype=np.float32)


def build_action_space() -> spaces.Discrete:
    """Return the Discrete(11) action space."""
    return spaces.Discrete(NUM_ACTIONS)


def get_action_spec(action_id: int) -> ActionSpec:
    if not (0 <= action_id < NUM_ACTIONS):
        raise ValueError(f"Invalid action_id {action_id}; expected 0..{NUM_ACTIONS - 1}")
    return ACTION_SPECS[action_id]


def resolve_action_id(action_name: str, service: str | None = None) -> int:
    """Resolve an action name and optional service target to its discrete ID."""
    normalized_service = service if service not in ("", "none", "null") else None
    key = (action_name, normalized_service)
    if key in ACTION_LOOKUP_BY_NAME_AND_SERVICE:
        return ACTION_LOOKUP_BY_NAME_AND_SERVICE[key]
    if action_name in ("noop", "restore_network_policy"):
        return ACTION_LOOKUP_BY_NAME_AND_SERVICE[(action_name, None)]
    raise ValueError(
        f"Unknown action combination action_name={action_name!r}, service={service!r}"
    )


def _clip01(value: float) -> float:
    return float(np.clip(value, 0.0, 1.0))


def snapshot_to_obs(
    snapshot: ClusterSnapshot,
    tau_latency_ms: float,
    tau_error_rate: float,
    healthy_streak: int,
    required_streak: int,
) -> np.ndarray:
    """Convert a ClusterSnapshot into a flat float32 vector in [0, 1]."""
    obs = np.zeros(OBS_DIM, dtype=np.float32)
    lat_denom = max(1e-6, 2.0 * tau_latency_ms)

    idx = 0
    for svc_name in SERVICES:
        t = snapshot.services[svc_name]
        obs[idx + 0] = _clip01(t.cpu_util)
        obs[idx + 1] = _clip01(t.mem_util)
        obs[idx + 2] = _clip01(t.p95_latency_ms / lat_denom)
        obs[idx + 3] = _clip01(t.error_rate)
        obs[idx + 4] = _clip01(t.ready_replicas / max(1, t.max_replicas))
        obs[idx + 5] = _clip01(t.restart_delta / 5.0)
        obs[idx + 6] = 1.0 if t.recent_change else 0.0
        obs[idx + 7] = 1.0 if t.healthy_probe else 0.0
        idx += PER_SERVICE_FEATURES

    e2e_sla_healthy = (
        snapshot.e2e_probe_ok
        and snapshot.e2e_p95_latency_ms <= tau_latency_ms
        and snapshot.e2e_error_rate <= tau_error_rate
    )

    # Global observable cluster indicators (all derived from telemetry/events/probe)
    obs[idx + 0] = 1.0 if snapshot.e2e_probe_ok else 0.0
    obs[idx + 1] = _clip01(healthy_streak / max(1, required_streak))
    obs[idx + 2] = 1.0 if snapshot.oom_event_detected else 0.0
    obs[idx + 3] = 1.0 if snapshot.crashloop_event_detected else 0.0
    obs[idx + 4] = 1.0 if snapshot.db_error_detected else 0.0
    obs[idx + 5] = 1.0 if snapshot.net_error_detected else 0.0
    obs[idx + 6] = _clip01(snapshot.mem_trend)
    obs[idx + 7] = 1.0 if e2e_sla_healthy else 0.0
    return obs


def snapshot_to_info(snapshot: ClusterSnapshot) -> dict[str, Any]:
    """Extract structured diagnostic context for logging and the LLM tool adapter."""
    return {
        "p95_latency_ms": round(float(snapshot.e2e_p95_latency_ms), 2),
        "error_rate": round(float(snapshot.e2e_error_rate), 5),
        "probe_ok": bool(snapshot.e2e_probe_ok),
        "pod_statuses": {
            svc: snapshot.services[svc].pod_status for svc in SERVICES
        },
        "warning_events": list(snapshot.warning_events[-20:]),
        "error_logs": list(snapshot.error_logs[-20:]),
        "services": {
            svc: {
                "cpu_util": round(float(snapshot.services[svc].cpu_util), 4),
                "mem_util": round(float(snapshot.services[svc].mem_util), 4),
                "p95_latency_ms": round(float(snapshot.services[svc].p95_latency_ms), 2),
                "error_rate": round(float(snapshot.services[svc].error_rate), 5),
                "desired_replicas": int(snapshot.services[svc].desired_replicas),
                "ready_replicas": int(snapshot.services[svc].ready_replicas),
                "max_replicas": int(snapshot.services[svc].max_replicas),
                "restart_delta": int(snapshot.services[svc].restart_delta),
                "recent_change": bool(snapshot.services[svc].recent_change),
                "healthy_probe": bool(snapshot.services[svc].healthy_probe),
                "pod_status": snapshot.services[svc].pod_status,
                "memory_limit_mi": int(snapshot.services[svc].memory_limit_mi),
            }
            for svc in SERVICES
        },
    }
