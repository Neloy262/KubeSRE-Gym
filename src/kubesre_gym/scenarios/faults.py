"""Fault state modeling for fast_sim and live Kubernetes fault injectors."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from kubesre_gym.scenarios.schema import FaultSpec, ScenarioSpec


@dataclass
class ActiveFaultState:
    """Mutable fault state tracked by the fast discrete-event simulator."""

    traffic_multiplier: float = 1.0
    noise_cpu_amplitude: float = 0.0
    noise_log_lines: list[str] = field(default_factory=list)

    # OOM & Memory Leak state (order-service)
    oom_working_set_mi: float | None = None
    oom_backoff_active: bool = False
    mem_leak_config_enabled: bool = False
    mem_leak_rate_mi_per_step: float = 0.0
    leaked_mem_mi: float = 0.0

    # Bad rollout state per service
    bad_rollout_services: dict[str, str] = field(default_factory=dict)

    # DB pool exhaustion state
    db_pool_size: int = 20
    safe_db_pool_size: int = 20
    db_pool_config_fixed: bool = True

    # NetworkPolicy blocking Redis
    net_policy_blocking_redis: bool = False


def build_initial_fault_state(scenario: ScenarioSpec) -> ActiveFaultState:
    """Translate a declarative ScenarioSpec into initial simulator fault state."""
    state = ActiveFaultState()
    for fault in scenario.faults:
        _apply_fault_spec(state, fault)
    return state


def _apply_fault_spec(state: ActiveFaultState, fault: FaultSpec) -> None:
    if fault.kind == "cpu_spike":
        state.traffic_multiplier = max(state.traffic_multiplier, fault.traffic_multiplier)
    elif fault.kind == "oom_loop":
        state.oom_working_set_mi = fault.working_set_mi or 380.0
        state.oom_backoff_active = True
    elif fault.kind == "bad_rollout":
        reason = fault.bad_rollout_reason or "Broken container startup configuration"
        state.bad_rollout_services[fault.target_service] = reason
    elif fault.kind == "mem_leak":
        state.mem_leak_config_enabled = True
        state.mem_leak_rate_mi_per_step = fault.leak_rate_mi_per_step
        state.leaked_mem_mi = fault.initial_leaked_mi
    elif fault.kind == "db_pool_exhaustion":
        state.db_pool_size = fault.db_pool_size or 2
        state.safe_db_pool_size = fault.safe_db_pool_size
        state.db_pool_config_fixed = False
    elif fault.kind == "network_policy_block":
        state.net_policy_blocking_redis = True
    elif fault.kind == "noisy_traffic":
        state.traffic_multiplier = max(state.traffic_multiplier, fault.traffic_multiplier)
        state.noise_cpu_amplitude = max(state.noise_cpu_amplitude, fault.noise_cpu_amplitude)
        state.noise_log_lines.extend(fault.noise_log_lines)


class LiveK8sFaultInjector:
    """Applies and cleans up declarative ScenarioSpec faults on a live kind cluster.

    Uses the official Kubernetes Python client against the `target-app` namespace only.
    """

    def __init__(
        self,
        apps_v1: Any,
        core_v1: Any,
        networking_v1: Any,
        namespace: str = "target-app",
    ) -> None:
        self.apps_v1 = apps_v1
        self.core_v1 = core_v1
        self.networking_v1 = networking_v1
        self.namespace = namespace

    def restore_clean_baseline(self, scenario: ScenarioSpec) -> None:
        """Reset deployments, ConfigMap, and NetworkPolicy to clean healthy defaults."""
        # 1. Restore safe ConfigMap for order-service
        cm_body = {
            "apiVersion": "v1",
            "kind": "ConfigMap",
            "metadata": {"name": "order-service-config", "namespace": self.namespace},
            "data": {
                "DB_POOL_SIZE": "20",
                "MEM_LEAK_ENABLED": "false",
                "MEM_LEAK_MB_PER_REQ": "0",
                "FAULT_BAD_ROLLOUT": "false",
                "WORKING_SET_MB": "64",
            },
        }
        self.core_v1.patch_namespaced_config_map(
            name="order-service-config", namespace=self.namespace, body=cm_body
        )

        # 2. Remove any blocking NetworkPolicy if present
        self.remove_blocking_network_policy()

        # 3. Restore baseline replicas, memory limits, and healthy env flags on scalable services
        for svc_name in ("api-gateway", "order-service"):
            svc_cfg = scenario.services[svc_name]
            patch = {
                "spec": {
                    "replicas": svc_cfg.replicas,
                    "strategy": {
                        "type": "RollingUpdate",
                        "rollingUpdate": {"maxUnavailable": "100%", "maxSurge": 1},
                    },
                    "template": {
                        "metadata": {
                            "annotations": {
                                "kubesre.io/recent-change": "false",
                                "kubesre.io/fault-bad-rollout": "false",
                            }
                        },
                        "spec": {
                            "containers": [
                                {
                                    "name": svc_name,
                                    "resources": {
                                        "limits": {
                                            "memory": f"{svc_cfg.memory_limit_mi}Mi",
                                            "cpu": f"{svc_cfg.cpu_limit_millicores}m",
                                        }
                                    },
                                    "env": [
                                        {"name": "FAULT_BAD_ROLLOUT", "value": "false"},
                                    ],
                                }
                            ]
                        },
                    },
                }
            }
            self.apps_v1.patch_namespaced_deployment(
                name=svc_name, namespace=self.namespace, body=patch
            )

    def inject_scenario(self, scenario: ScenarioSpec) -> dict[str, Any]:
        """Inject all faults declared in ScenarioSpec onto the live cluster."""
        metadata: dict[str, Any] = {"traffic_multiplier": 1.0, "noise_mode": False}
        for fault in scenario.faults:
            if fault.kind == "cpu_spike":
                metadata["traffic_multiplier"] = max(
                    metadata["traffic_multiplier"], fault.traffic_multiplier
                )
            elif fault.kind == "noisy_traffic":
                metadata["traffic_multiplier"] = max(
                    metadata["traffic_multiplier"], fault.traffic_multiplier
                )
                metadata["noise_mode"] = True
            elif fault.kind == "oom_loop":
                mem_limit = fault.memory_limit_mi or 256
                working_set = int(fault.working_set_mi or 380)
                self._patch_configmap({"WORKING_SET_MB": str(working_set)})
                self.apps_v1.patch_namespaced_deployment(
                    name=fault.target_service,
                    namespace=self.namespace,
                    body={
                        "spec": {
                            "strategy": {
                                "type": "RollingUpdate",
                                "rollingUpdate": {"maxUnavailable": "100%", "maxSurge": 0},
                            },
                            "template": {
                                "spec": {
                                    "containers": [
                                        {
                                            "name": fault.target_service,
                                            "resources": {
                                                "limits": {"memory": f"{mem_limit}Mi"}
                                            },
                                        }
                                    ]
                                }
                            },
                        }
                    },
                )
            elif fault.kind == "bad_rollout":
                self.apps_v1.patch_namespaced_deployment(
                    name=fault.target_service,
                    namespace=self.namespace,
                    body={
                        "spec": {
                            "strategy": {
                                "type": "RollingUpdate",
                                "rollingUpdate": {"maxUnavailable": "100%", "maxSurge": 0},
                            },
                            "template": {
                                "metadata": {
                                    "annotations": {
                                        "kubesre.io/recent-change": "true",
                                        "kubesre.io/fault-bad-rollout": "true",
                                    }
                                },
                                "spec": {
                                    "containers": [
                                        {
                                            "name": fault.target_service,
                                            "env": [
                                                {"name": "FAULT_BAD_ROLLOUT", "value": "true"}
                                            ],
                                        }
                                    ]
                                },
                            }
                        }
                    },
                )
            elif fault.kind == "mem_leak":
                self._patch_configmap(
                    {
                        "MEM_LEAK_ENABLED": "true",
                        "MEM_LEAK_MB_PER_REQ": "2",
                    }
                )
                self._annotate_recent_change(fault.target_service, "true")
            elif fault.kind == "db_pool_exhaustion":
                self._patch_configmap({"DB_POOL_SIZE": str(fault.db_pool_size or 2)})
                self._annotate_recent_change(fault.target_service, "true")
            elif fault.kind == "network_policy_block":
                self.apply_blocking_network_policy()
        return metadata

    def apply_blocking_network_policy(self) -> None:
        """Create a NetworkPolicy that denies order-service egress to redis."""
        policy = {
            "apiVersion": "networking.k8s.io/v1",
            "kind": "NetworkPolicy",
            "metadata": {
                "name": "deny-order-to-redis",
                "namespace": self.namespace,
                "labels": {"kubesre.io/fault": "network-policy-block"},
            },
            "spec": {
                "podSelector": {"matchLabels": {"app": "order-service"}},
                "policyTypes": ["Egress"],
                "egress": [
                    {
                        "to": [
                            {"podSelector": {"matchLabels": {"app": "postgres"}}},
                            {"namespaceSelector": {}},
                        ],
                        "ports": [
                            {"protocol": "TCP", "port": 5432},
                            {"protocol": "UDP", "port": 53},
                            {"protocol": "TCP", "port": 53},
                        ],
                    }
                ],
            },
        }
        try:
            self.networking_v1.create_namespaced_network_policy(
                namespace=self.namespace, body=policy
            )
        except Exception:
            self.networking_v1.replace_namespaced_network_policy(
                name="deny-order-to-redis", namespace=self.namespace, body=policy
            )

    def remove_blocking_network_policy(self) -> None:
        """Delete the fault-injected blocking NetworkPolicy if present."""
        try:
            self.networking_v1.delete_namespaced_network_policy(
                name="deny-order-to-redis", namespace=self.namespace
            )
        except Exception:
            return None

    def _patch_configmap(self, data: dict[str, str]) -> None:
        self.core_v1.patch_namespaced_config_map(
            name="order-service-config",
            namespace=self.namespace,
            body={"data": data},
        )

    def _annotate_recent_change(self, service: str, value: str) -> None:
        self.apps_v1.patch_namespaced_deployment(
            name=service,
            namespace=self.namespace,
            body={
                "spec": {
                    "template": {
                        "metadata": {
                            "annotations": {"kubesre.io/recent-change": value}
                        }
                    }
                }
            },
        )
