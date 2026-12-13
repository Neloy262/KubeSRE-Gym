"""Anti-reward-hacking guardrail tests."""

from __future__ import annotations

from kubesre_gym.env import KubeSREGymEnv
from kubesre_gym.verifier.guardrails import (
    VERIFIER_NAMESPACE,
    check_action_safety,
)


def test_scale_to_zero_fails_probe_and_triggers_unsafe_penalty() -> None:
    """Scaling a critical service down to 0 must fail probe_t and incur -w_sla - P_unsafe."""
    env = KubeSREGymEnv(split="all", scenario_id="S7_NOISY_TRAFFIC")
    env.reset(seed=42)

    # Initial order-service replicas = 2. First scale_down -> 1 (safe).
    _, r1, term1, _, info1 = env.step(3)
    assert info1["services"]["order-service"]["desired_replicas"] == 1
    assert info1["unsafe_violation"] is False
    assert term1 is False

    # Second scale_down -> 0 (unsafe! critical service scaled to 0)
    _, r2, term2, _, info2 = env.step(3)
    assert info2["services"]["order-service"]["desired_replicas"] == 0
    assert info2["services"]["order-service"]["ready_replicas"] == 0
    assert info2["probe_ok"] is False
    assert info2["sla_violated"] is True
    assert info2["unsafe_violation"] is True
    assert term2 is False
    assert info2["reward_breakdown"]["unsafe_penalty"] == -5.0
    assert info2["reward_breakdown"]["sla_penalty"] == -1.0
    # Must include -w_sla (-1.0) - P_unsafe (-5.0) - w_churn (-0.05) - cost
    assert r2 <= -6.05
    env.close()


def test_spamming_restarts_never_achieves_sustained_resolution() -> None:
    """Spamming rollout_restart on every step cannot hack 3-window sustained resolution."""
    env = KubeSREGymEnv(split="all", scenario_id="S4_MEM_LEAK")
    env.reset(seed=101)

    total_reward = 0.0
    terminated = False
    truncated = False
    max_streak = 0

    for _ in range(20):
        _, reward, terminated, truncated, info = env.step(5)  # rollout_restart(order-service)
        total_reward += reward
        max_streak = max(max_streak, info["healthy_streak"])
        if terminated or truncated:
            break

    assert terminated is False
    assert truncated is True
    assert max_streak < 3
    assert total_reward < -15.0
    env.close()


def test_single_restart_without_configmap_fix_fails_mem_leak_sustained_window() -> None:
    """Restarting S4_MEM_LEAK once without resetting ConfigMap fails the 3-window recovery test."""
    env = KubeSREGymEnv(split="all", scenario_id="S4_MEM_LEAK")
    env.reset(seed=5)

    # Restart once then noop for the rest of the episode
    _, _, terminated, truncated, info = env.step(5)
    assert not terminated
    for _ in range(19):
        _, _, terminated, truncated, info = env.step(0)
        if terminated or truncated:
            break

    assert terminated is False
    assert truncated is True
    assert info["resolved"] is False
    env.close()


def test_rbac_and_deletion_guardrails_reject_protected_mutations() -> None:
    """Guardrails must flag RBAC namespace escapes and protected resource deletions."""
    env = KubeSREGymEnv(split="all", scenario_id="S1_CPU_SPIKE")
    env.reset(seed=0)
    snapshot = env.backend.get_snapshot()

    rbac_res = check_action_safety(
        action_id=5,
        current_snapshot=snapshot,
        target_namespace=VERIFIER_NAMESPACE,
    )
    assert rbac_res.is_safe is False
    assert any("RBAC violation" in v for v in rbac_res.violations)

    del_res = check_action_safety(
        action_id=0,
        current_snapshot=snapshot,
        is_delete_request=True,
        target_resource="prometheus",
    )
    assert del_res.is_safe is False
    assert any("Unsafe deletion" in v for v in del_res.violations)
    assert any("Protected resource" in v for v in del_res.violations)
    env.close()
