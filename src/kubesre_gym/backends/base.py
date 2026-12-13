"""Abstract ClusterBackend interface shared by fast_sim and k8s_live."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from kubesre_gym.scenarios.schema import ScenarioSpec
from kubesre_gym.spaces import ClusterSnapshot


@dataclass
class ActionExecutionResult:
    """Outcome of executing a discrete remediation action on a backend."""

    action_id: int
    action_name: str
    target_service: str | None
    succeeded: bool = True
    rbac_violation: bool = False
    resource_deleted: bool = False
    message: str = ""


class ClusterBackend(ABC):
    """Unified interface for both the fast discrete-event simulator and live kind cluster."""

    @abstractmethod
    def reset(self, scenario: ScenarioSpec, rng: np.random.Generator) -> ClusterSnapshot:
        """Reset cluster to a clean baseline and inject the scenario's initial faults."""

    @abstractmethod
    def apply_action(
        self, action_id: int, rng: np.random.Generator
    ) -> tuple[ActionExecutionResult, ClusterSnapshot]:
        """Execute a discrete action, advance one evaluation window, and collect telemetry."""

    @abstractmethod
    def get_snapshot(self) -> ClusterSnapshot:
        """Return the latest ClusterSnapshot."""

    def close(self) -> None:
        """Release any external resources (HTTP sessions, K8s watchers, etc.)."""
        return None
