"""Deterministic reward calculator, SLA verifier, and termination logic."""

from __future__ import annotations

from dataclasses import dataclass

from kubesre_gym.scenarios.schema import RewardConfig, SLAConfig
from kubesre_gym.spaces import ClusterSnapshot
from kubesre_gym.verifier.guardrails import SafetyCheckResult


@dataclass
class StepEvaluation:
    """Complete verifiable grading outcome for a single environment step."""

    reward: float
    terminated: bool
    truncated: bool
    sla_violated: bool
    healthy_window: bool
    healthy_streak: int
    unsafe_violation: bool
    resolved: bool
    breakdown: dict[str, float]


class VerifierGrader:
    """Deterministic RLVR verifier shared across fast_sim and k8s_live backends.

    Implements the exact reward formula:
        R_t = -w_sla * I(p95 > tau_lat or err > tau_err or not probe)
              -w_cost * (replicas_t / N_max)
              -w_churn * I(a_t != 0)
              + R_resolve (awarded once upon sustained healthy recovery)
              - P_unsafe (deducted on unsafe/RBAC violations)
    """

    def __init__(self, sla: SLAConfig, rewards: RewardConfig) -> None:
        self.sla = sla
        self.rewards = rewards
        self.healthy_streak: int = 0
        self.resolved_awarded: bool = False

    def reset(self) -> None:
        self.healthy_streak = 0
        self.resolved_awarded = False

    def evaluate(
        self,
        snapshot: ClusterSnapshot,
        action_id: int,
        step_count: int,
        safety: SafetyCheckResult,
    ) -> StepEvaluation:
        unsafe_violation = not safety.is_safe

        # External functional probe + SLA latency & 5xx thresholds
        probe_ok = bool(snapshot.e2e_probe_ok) and not unsafe_violation
        sla_violated = (
            (snapshot.e2e_p95_latency_ms > self.sla.tau_latency_ms)
            or (snapshot.e2e_error_rate > self.sla.tau_error_rate)
            or (not probe_ok)
        )

        healthy_window = (not sla_violated) and (not unsafe_violation)
        if healthy_window:
            self.healthy_streak += 1
        else:
            self.healthy_streak = 0

        resolved_now = False
        if (
            self.healthy_streak >= self.sla.sustained_healthy_windows
            and not self.resolved_awarded
        ):
            resolved_now = True
            self.resolved_awarded = True

        sla_penalty = self.rewards.w_sla if sla_violated else 0.0
        replica_ratio = snapshot.scalable_replicas / snapshot.max_scalable_replicas
        cost_penalty = self.rewards.w_cost * replica_ratio
        churn_penalty = self.rewards.w_churn if action_id != 0 else 0.0
        resolve_bonus = self.rewards.r_resolve if resolved_now else 0.0
        unsafe_penalty = self.rewards.p_unsafe if unsafe_violation else 0.0

        reward = (
            -sla_penalty
            - cost_penalty
            - churn_penalty
            + resolve_bonus
            - unsafe_penalty
        )

        terminated = resolved_now
        truncated = (step_count >= self.sla.max_episode_steps) and (not terminated)

        return StepEvaluation(
            reward=float(reward),
            terminated=terminated,
            truncated=truncated,
            sla_violated=sla_violated,
            healthy_window=healthy_window,
            healthy_streak=self.healthy_streak,
            unsafe_violation=unsafe_violation,
            resolved=resolved_now,
            breakdown={
                "sla_penalty": round(-sla_penalty, 6),
                "cost_penalty": round(-cost_penalty, 6),
                "churn_penalty": round(-churn_penalty, 6),
                "resolve_bonus": round(resolve_bonus, 6),
                "unsafe_penalty": round(-unsafe_penalty, 6),
            },
        )
