"""JSON-schema tool-calling adapter over KubeSREGymEnv for LLM SRE agents."""

from __future__ import annotations

from typing import Any

from kubesre_gym.env import KubeSREGymEnv
from kubesre_gym.spaces import ACTION_SPECS, resolve_action_id

VALID_ACTION_NAMES: tuple[str, ...] = tuple(dict.fromkeys(spec.name for spec in ACTION_SPECS))
VALID_SERVICES: tuple[str, ...] = ("api-gateway", "order-service")


def get_tool_schemas() -> list[dict[str, Any]]:
    """Return JSON-schema tool definitions compatible with OpenAI/Anthropic/MCP tool calling."""
    return [
        {
            "type": "function",
            "function": {
                "name": "observe",
                "description": (
                    "Inspect current Kubernetes cluster telemetry, pod statuses, "
                    "Kubernetes Warning events, last 20 error log lines, SLA status, "
                    "and external functional probe health without advancing the episode."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {},
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "execute_action",
                "description": (
                    "Execute a discrete Kubernetes incident remediation action inside the "
                    "`target-app` namespace, advance one evaluation window, and return the "
                    "updated cluster observation, deterministic reward, and termination status."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "action_name": {
                            "type": "string",
                            "enum": list(VALID_ACTION_NAMES),
                            "description": "Name of the remediation action to execute.",
                        },
                        "service": {
                            "type": ["string", "null"],
                            "enum": [*VALID_SERVICES, None],
                            "description": (
                                "Target deployment ('api-gateway' or 'order-service'). "
                                "Omit or pass null for cluster-level actions like 'noop' "
                                "or 'restore_network_policy'."
                            ),
                        },
                    },
                    "required": ["action_name"],
                    "additionalProperties": False,
                },
            },
        },
    ]


class KubeSREToolAdapter:
    """Wraps KubeSREGymEnv with `observe()` and `execute_action(action_name, service)`.

    Both RL policies and LLM agents run against the exact same environment,
    YAML scenarios, and deterministic anti-reward-hacking verifier.
    """

    def __init__(self, env: KubeSREGymEnv) -> None:
        self.env = env
        self._last_info: dict[str, Any] | None = None
        self._done: bool = False
        self._cumulative_reward: float = 0.0

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Reset the underlying Gymnasium env and return the initial structured observation."""
        _, info = self.env.reset(seed=seed, options=options)
        self._last_info = info
        self._done = False
        self._cumulative_reward = 0.0
        return self.observe()

    def observe(self) -> dict[str, Any]:
        """Return a JSON-serializable structured observation for an LLM SRE agent."""
        if self._last_info is None:
            raise RuntimeError("KubeSREToolAdapter.reset() must be called before observe()")

        info = self._last_info
        return {
            "scenario_id": info["scenario_id"],
            "scenario_name": info["scenario_name"],
            "step_count": info["step_count"],
            "max_episode_steps": info["max_episode_steps"],
            "sla_thresholds": {
                "tau_latency_ms": info["tau_latency_ms"],
                "tau_error_rate": info["tau_error_rate"],
                "required_healthy_windows": info["required_healthy_windows"],
            },
            "status": {
                "e2e_p95_latency_ms": info["p95_latency_ms"],
                "e2e_error_rate": info["error_rate"],
                "e2e_probe_ok": info["probe_ok"],
                "sla_violated": info["sla_violated"],
                "healthy_streak": info["healthy_streak"],
                "resolved": info["resolved"],
                "done": self._done,
                "cumulative_reward": round(self._cumulative_reward, 4),
            },
            "services": info["services"],
            "pod_statuses": info["pod_statuses"],
            "warning_events": info["warning_events"],
            "error_logs": info["error_logs"],
            "available_actions": [
                {
                    "action_name": spec.name,
                    "service": spec.target_service,
                    "description": spec.description,
                }
                for spec in ACTION_SPECS
            ],
        }

    def execute_action(
        self, action_name: str, service: str | None = None
    ) -> dict[str, Any]:
        """Execute a named remediation action and return the step result as JSON."""
        if self._last_info is None:
            raise RuntimeError(
                "KubeSREToolAdapter.reset() must be called before execute_action()"
            )
        if self._done:
            return {
                "ok": False,
                "error": "Episode has already finished. Call reset() to start a new incident.",
                "observation": self.observe(),
            }

        try:
            action_id = resolve_action_id(action_name=action_name, service=service)
        except ValueError as exc:
            return {
                "ok": False,
                "error": str(exc),
                "valid_actions": [
                    {"action_name": s.name, "service": s.target_service}
                    for s in ACTION_SPECS
                ],
            }

        _, reward, terminated, truncated, info = self.env.step(action_id)
        self._last_info = info
        self._done = bool(terminated or truncated)
        self._cumulative_reward += float(reward)

        return {
            "ok": True,
            "action_executed": {
                "action_id": action_id,
                "action_name": info["action_name"],
                "service": info["target_service"],
                "message": info["action_message"],
            },
            "step_reward": round(float(reward), 4),
            "cumulative_reward": round(self._cumulative_reward, 4),
            "reward_breakdown": info["reward_breakdown"],
            "terminated": bool(terminated),
            "truncated": bool(truncated),
            "unsafe_violation": bool(info["unsafe_violation"]),
            "safety_violations": info["safety_violations"],
            "observation": self.observe(),
        }

    def dispatch_tool_call(
        self, tool_name: str, arguments: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Dispatch an LLM tool call by name and JSON arguments dict."""
        args = arguments or {}
        if tool_name == "observe":
            return self.observe()
        if tool_name == "execute_action":
            if "action_name" not in args:
                return {"ok": False, "error": "Missing required argument 'action_name'"}
            return self.execute_action(
                action_name=str(args["action_name"]),
                service=args.get("service"),
            )
        return {"ok": False, "error": f"Unknown tool '{tool_name}'"}
