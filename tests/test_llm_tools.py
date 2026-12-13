"""Tests for the JSON-schema LLM tool-calling adapter over KubeSREGymEnv."""

from __future__ import annotations

import json

from kubesre_gym.adapters.llm_tools import KubeSREToolAdapter, get_tool_schemas
from kubesre_gym.env import KubeSREGymEnv


def test_tool_schemas_are_valid_json_schema() -> None:
    schemas = get_tool_schemas()
    assert len(schemas) == 2
    names = [s["function"]["name"] for s in schemas]
    assert names == ["observe", "execute_action"]
    # Must serialize cleanly to JSON
    encoded = json.dumps(schemas)
    assert "restore_network_policy" in encoded


def test_llm_adapter_resolves_held_out_network_policy_scenario() -> None:
    env = KubeSREGymEnv(split="all", scenario_id="S6_NET_POLICY")
    adapter = KubeSREToolAdapter(env)

    obs0 = adapter.reset(seed=42)
    assert obs0["scenario_id"] == "S6_NET_POLICY"
    assert obs0["status"]["e2e_probe_ok"] is False
    assert any("redis" in log.lower() for log in obs0["error_logs"])

    # LLM calls restore_network_policy then observes 2 noop confirmation windows
    res1 = adapter.dispatch_tool_call(
        "execute_action", {"action_name": "restore_network_policy"}
    )
    assert res1["ok"] is True
    assert res1["observation"]["status"]["e2e_probe_ok"] is True

    res2 = adapter.execute_action("noop")
    assert res2["ok"] is True
    res3 = adapter.execute_action("noop")
    assert res3["ok"] is True
    assert res3["terminated"] is True
    assert res3["observation"]["status"]["resolved"] is True
    assert res3["cumulative_reward"] > 9.0

    # Invalid action name returns structured error without crashing
    env.reset(seed=1)
    adapter.reset(seed=1)
    bad = adapter.execute_action("delete_namespace", "sre-verifier")
    assert bad["ok"] is False
    assert "Unknown action combination" in bad["error"]

    env.close()
