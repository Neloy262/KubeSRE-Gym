"""Pydantic v2 schemas for declarative KubeSRE-Gym incident scenarios."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

SplitType = Literal["train", "test"]
ServiceName = Literal["api-gateway", "order-service", "postgres", "redis"]
FaultKind = Literal[
    "cpu_spike",
    "oom_loop",
    "bad_rollout",
    "mem_leak",
    "db_pool_exhaustion",
    "network_policy_block",
    "noisy_traffic",
]


class RewardConfig(BaseModel):
    """Configurable reward weights matching the KubeSRE-Gym reward equation."""

    w_sla: float = Field(default=1.0, ge=0.0)
    w_cost: float = Field(default=0.1, ge=0.0)
    w_churn: float = Field(default=0.05, ge=0.0)
    r_resolve: float = Field(default=10.0, ge=0.0)
    p_unsafe: float = Field(default=5.0, ge=0.0)


class SLAConfig(BaseModel):
    """SLA thresholds and episode termination rules."""

    tau_latency_ms: float = Field(default=250.0, gt=0.0)
    tau_error_rate: float = Field(default=0.02, ge=0.0, le=1.0)
    sustained_healthy_windows: int = Field(default=3, ge=1)
    max_episode_steps: int = Field(default=20, ge=1)


class ServiceInitialConfig(BaseModel):
    """Baseline resource configuration for a target microservice."""

    replicas: int = Field(default=2, ge=1)
    min_replicas: int = Field(default=1, ge=1)
    max_replicas: int = Field(default=6, ge=1)
    memory_limit_mi: int = Field(default=512, ge=64)
    working_set_mi: float = Field(default=200.0, gt=0.0)
    cpu_limit_millicores: int = Field(default=500, ge=100)
    capacity_rps_per_replica: float = Field(default=70.0, gt=0.0)


class FaultSpec(BaseModel):
    """Declarative fault injection specification."""

    kind: FaultKind
    target_service: ServiceName = "order-service"
    traffic_multiplier: float = Field(default=1.0, gt=0.0)
    memory_limit_mi: int | None = Field(default=None, ge=64)
    working_set_mi: float | None = Field(default=None, gt=0.0)
    leak_rate_mi_per_step: float = Field(default=0.0, ge=0.0)
    initial_leaked_mi: float = Field(default=0.0, ge=0.0)
    db_pool_size: int | None = Field(default=None, ge=1)
    safe_db_pool_size: int = Field(default=20, ge=1)
    blocked_dependency: ServiceName | None = None
    bad_rollout_reason: str | None = None
    noise_cpu_amplitude: float = Field(default=0.0, ge=0.0, le=0.6)
    noise_log_lines: list[str] = Field(default_factory=list)
    onset_step: int = Field(default=0, ge=0)


def _default_services() -> dict[ServiceName, ServiceInitialConfig]:
    return {
        "api-gateway": ServiceInitialConfig(
            replicas=2,
            min_replicas=1,
            max_replicas=6,
            memory_limit_mi=512,
            working_set_mi=180.0,
            cpu_limit_millicores=500,
            capacity_rps_per_replica=75.0,
        ),
        "order-service": ServiceInitialConfig(
            replicas=2,
            min_replicas=1,
            max_replicas=6,
            memory_limit_mi=512,
            working_set_mi=220.0,
            cpu_limit_millicores=500,
            capacity_rps_per_replica=65.0,
        ),
        "postgres": ServiceInitialConfig(
            replicas=1,
            min_replicas=1,
            max_replicas=1,
            memory_limit_mi=1024,
            working_set_mi=320.0,
            cpu_limit_millicores=1000,
            capacity_rps_per_replica=600.0,
        ),
        "redis": ServiceInitialConfig(
            replicas=1,
            min_replicas=1,
            max_replicas=1,
            memory_limit_mi=512,
            working_set_mi=140.0,
            cpu_limit_millicores=500,
            capacity_rps_per_replica=1000.0,
        ),
    }


class ScenarioSpec(BaseModel):
    """Complete declarative Kubernetes incident scenario."""

    id: str
    name: str
    split: SplitType
    description: str
    expected_remediation: list[str]
    base_rps: float = Field(default=100.0, gt=0.0)
    sla: SLAConfig = Field(default_factory=SLAConfig)
    rewards: RewardConfig = Field(default_factory=RewardConfig)
    services: dict[ServiceName, ServiceInitialConfig] = Field(default_factory=_default_services)
    faults: list[FaultSpec] = Field(default_factory=list)
