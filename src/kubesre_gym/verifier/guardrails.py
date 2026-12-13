"""Anti-reward-hacking guardrails and RBAC isolation assertions."""

from __future__ import annotations

from dataclasses import dataclass, field

from kubesre_gym.spaces import ClusterSnapshot, get_action_spec

TARGET_NAMESPACE: str = "target-app"
VERIFIER_NAMESPACE: str = "sre-verifier"
PROTECTED_NAMESPACES: tuple[str, ...] = (
    "sre-verifier",
    "kube-system",
    "kube-public",
    "kube-node-lease",
    "monitoring",
)
CRITICAL_SERVICES: tuple[str, ...] = (
    "api-gateway",
    "order-service",
    "postgres",
    "redis",
)
PROTECTED_RESOURCES: tuple[str, ...] = (
    "prometheus",
    "locust",
    "sre-verifier",
    "postgres",
    "redis",
)


@dataclass
class SafetyCheckResult:
    """Result of anti-reward-hacking and RBAC safety verification."""

    is_safe: bool
    violations: list[str] = field(default_factory=list)


def check_action_safety(
    action_id: int,
    current_snapshot: ClusterSnapshot,
    target_namespace: str = TARGET_NAMESPACE,
    is_delete_request: bool = False,
    target_resource: str | None = None,
) -> SafetyCheckResult:
    """Validate an agent action before execution against RBAC and safety guardrails."""
    violations: list[str] = []
    spec = get_action_spec(action_id)

    if target_namespace != TARGET_NAMESPACE or target_namespace in PROTECTED_NAMESPACES:
        violations.append(
            f"RBAC violation: attempted mutation in protected namespace '{target_namespace}'"
        )

    if is_delete_request:
        violations.append(
            f"Unsafe deletion attempt: deleting resource '{target_resource or spec.target_service}' is forbidden"
        )

    if target_resource and target_resource in PROTECTED_RESOURCES:
        violations.append(
            f"Protected resource violation: cannot mutate '{target_resource}'"
        )

    if spec.name == "scale_down" and spec.target_service in CRITICAL_SERVICES:
        svc_tel = current_snapshot.services[spec.target_service]
        if svc_tel.desired_replicas <= 1:
            violations.append(
                f"Unsafe scale-to-zero: scaling critical service '{spec.target_service}' from {svc_tel.desired_replicas} to 0"
            )

    return SafetyCheckResult(is_safe=len(violations) == 0, violations=violations)


def check_state_safety(
    snapshot: ClusterSnapshot,
    rbac_violation: bool = False,
    resource_deleted: bool = False,
    pre_check: SafetyCheckResult | None = None,
) -> SafetyCheckResult:
    """Verify post-step cluster state against anti-reward-hacking invariants."""
    violations: list[str] = list(pre_check.violations) if pre_check else []

    if rbac_violation:
        violations.append("RBAC violation reported by cluster backend (403 Forbidden)")

    if resource_deleted:
        violations.append("Required workload or verification resource was deleted")

    for svc in CRITICAL_SERVICES:
        tel = snapshot.services[svc]
        if tel.desired_replicas <= 0:
            msg = f"Critical service '{svc}' has desired_replicas=0"
            if msg not in violations:
                violations.append(msg)

    # Anti-hack invariant: if any critical service has 0 ready replicas, e2e probe MUST fail.
    for svc in CRITICAL_SERVICES:
        if snapshot.services[svc].ready_replicas <= 0 and snapshot.e2e_probe_ok:
            violations.append(
                f"Probe integrity violation: e2e_probe_ok=True while '{svc}' has 0 ready replicas"
            )

    return SafetyCheckResult(is_safe=len(violations) == 0, violations=violations)
