"""Unit tests for K8sLiveBackend, LiveK8sFaultInjector, Helm manifests, and RBAC isolation."""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
import yaml
from kubernetes.client.rest import ApiException
from stable_baselines3 import PPO

from cluster.loadgen.locustfile import run_external_functional_probe
from kubesre_gym.backends.k8s_live import K8sLiveBackend
from kubesre_gym.env import KubeSREGymEnv
from kubesre_gym.spaces import SERVICES

ROOT = Path(__file__).resolve().parent.parent


class _MockK8sCluster:
    """In-memory fake Kubernetes API server backing unit tests for K8sLiveBackend."""

    def __init__(self, *, forbid_mutations: bool = False) -> None:
        self.forbid_mutations = forbid_mutations
        self.replicas: dict[str, int] = {
            "api-gateway": 2,
            "order-service": 2,
            "postgres": 1,
            "redis": 1,
        }
        self.mem_limits: dict[str, str] = {
            "api-gateway": "512Mi",
            "order-service": "512Mi",
            "postgres": "1024Mi",
            "redis": "512Mi",
        }
        self.annotations: dict[str, dict[str, str]] = {
            s: {"kubesre.io/recent-change": "false"} for s in SERVICES
        }
        self.configmap_data: dict[str, str] = {
            "DB_POOL_SIZE": "20",
            "MEM_LEAK_ENABLED": "false",
            "MEM_LEAK_MB_PER_REQ": "0",
            "WORKING_SET_MB": "180",
            "FAULT_BAD_ROLLOUT": "false",
        }
        self.network_policies: set[str] = set()
        self.restarts: dict[str, int] = dict.fromkeys(SERVICES, 0)
        self.actions_log: list[str] = []

    def _check_rbac(self) -> None:
        if self.forbid_mutations:
            raise ApiException(status=403, reason="Forbidden")

    # --- AppsV1Api subset ---
    def read_namespaced_deployment(self, name: str, namespace: str) -> Any:
        del namespace
        rep = self.replicas[name]
        return SimpleNamespace(
            spec=SimpleNamespace(
                replicas=rep,
                template=SimpleNamespace(
                    metadata=SimpleNamespace(annotations=dict(self.annotations[name])),
                    spec=SimpleNamespace(
                        containers=[
                            SimpleNamespace(
                                name=name,
                                resources=SimpleNamespace(
                                    limits={"memory": self.mem_limits[name]}
                                ),
                            )
                        ]
                    ),
                ),
            ),
            status=SimpleNamespace(ready_replicas=rep),
        )

    def patch_namespaced_deployment_scale(
        self, name: str, namespace: str, body: dict[str, Any]
    ) -> None:
        del namespace
        self._check_rbac()
        self.replicas[name] = int(body["spec"]["replicas"])
        self.actions_log.append(f"scale:{name}={self.replicas[name]}")

    def patch_namespaced_deployment(
        self, name: str, namespace: str, body: dict[str, Any]
    ) -> None:
        del namespace
        self._check_rbac()
        spec = body.get("spec", {})
        if "replicas" in spec:
            self.replicas[name] = int(spec["replicas"])
        tmpl = spec.get("template", {})
        if isinstance(tmpl, dict):
            anns = tmpl.get("metadata", {}).get("annotations", {})
            self.annotations[name].update(anns)
            for c in tmpl.get("spec", {}).get("containers", []):
                lim = c.get("resources", {}).get("limits", {})
                if "memory" in lim:
                    self.mem_limits[name] = lim["memory"]
        self.actions_log.append(f"patch_dep:{name}")

    def list_namespaced_replica_set(self, namespace: str, label_selector: str) -> Any:
        del namespace, label_selector
        rs1 = SimpleNamespace(
            metadata=SimpleNamespace(annotations={"deployment.kubernetes.io/revision": "1"}),
            spec=SimpleNamespace(
                template={
                    "metadata": {"annotations": {"kubesre.io/recent-change": "false"}},
                    "spec": {"containers": [{"name": "order-service", "env": []}]},
                }
            ),
        )
        rs2 = SimpleNamespace(
            metadata=SimpleNamespace(annotations={"deployment.kubernetes.io/revision": "2"}),
            spec=SimpleNamespace(
                template={
                    "metadata": {"annotations": {"kubesre.io/recent-change": "true"}},
                    "spec": {"containers": [{"name": "order-service", "env": []}]},
                }
            ),
        )
        return SimpleNamespace(items=[rs1, rs2])

    # --- CoreV1Api subset ---
    def patch_namespaced_config_map(
        self, name: str, namespace: str, body: dict[str, Any]
    ) -> None:
        del namespace
        self._check_rbac()
        self.configmap_data.update(body.get("data", {}))
        self.actions_log.append(f"patch_cm:{name}")

    def list_namespaced_pod(self, namespace: str) -> Any:
        del namespace
        items = []
        for svc in SERVICES:
            for idx in range(max(1, self.replicas[svc])):
                items.append(
                    SimpleNamespace(
                        metadata=SimpleNamespace(name=f"{svc}-{idx}", labels={"app": svc}),
                        status=SimpleNamespace(
                            container_statuses=[
                                SimpleNamespace(
                                    restart_count=self.restarts[svc],
                                    state=SimpleNamespace(waiting=None),
                                    last_state=SimpleNamespace(terminated=None),
                                )
                            ]
                        ),
                    )
                )
        return SimpleNamespace(items=items)

    def list_namespaced_event(self, namespace: str) -> Any:
        del namespace
        return SimpleNamespace(items=[])

    def read_namespaced_pod_log(
        self, name: str, namespace: str, tail_lines: int = 20
    ) -> str:
        del name, namespace, tail_lines
        return "INFO order processed\n"

    # --- NetworkingV1Api subset ---
    def create_namespaced_network_policy(
        self, namespace: str, body: dict[str, Any]
    ) -> None:
        del namespace
        self._check_rbac()
        self.network_policies.add(body["metadata"]["name"])
        self.actions_log.append(f"create_np:{body['metadata']['name']}")

    def replace_namespaced_network_policy(
        self, name: str, namespace: str, body: dict[str, Any]
    ) -> None:
        del namespace, body
        self._check_rbac()
        self.network_policies.add(name)

    def delete_namespaced_network_policy(self, name: str, namespace: str) -> None:
        del namespace
        self._check_rbac()
        self.network_policies.discard(name)
        self.actions_log.append(f"delete_np:{name}")


def _build_mock_http_client(
    *, probe_status: int = 200, p95_seconds: float = 0.09, err_rate: float = 0.001
) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/query":
            q = request.url.params.get("query", "")
            if "histogram_quantile" in q:
                val = str(p95_seconds)
            elif 'status=~"5.."' in q:
                val = str(err_rate)
            elif "memory_working_set" in q:
                val = str(200 * 1024 * 1024)
            else:
                val = "0.35"
            return httpx.Response(
                200, json={"status": "success", "data": {"result": [{"value": [0, val]}]}}
            )
        if request.url.path == "/checkout":
            if probe_status == 200:
                return httpx.Response(
                    200,
                    json={
                        "gateway": "ok",
                        "status": "confirmed",
                        "order": {"cache_hit": True, "db_persisted": True},
                    },
                )
            return httpx.Response(probe_status, json={"detail": "Service unavailable"})
        return httpx.Response(404)

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_k8s_live_backend_all_actions_and_env_contract() -> None:
    fake = _MockK8sCluster()
    http = _build_mock_http_client(probe_status=200, p95_seconds=0.08, err_rate=0.001)
    backend = K8sLiveBackend(
        eval_window_seconds=0.0,
        reset_timeout_seconds=1.0,
        apps_v1=fake,
        core_v1=fake,
        networking_v1=fake,
        http_client=http,
    )
    env = KubeSREGymEnv(backend=backend, split="all", scenario_id="S6_NET_POLICY")
    obs, info = env.reset(seed=7)

    assert env.observation_space.contains(obs)
    assert "deny-order-to-redis" in fake.network_policies

    # Action 10: restore_network_policy
    obs, r, _, _, info = env.step(10)
    assert "deny-order-to-redis" not in fake.network_policies
    assert env.observation_space.contains(obs)
    assert info["probe_ok"] is True

    # Action 1, 2, 3: scale up & down
    env.step(1)
    assert fake.replicas["api-gateway"] == 3
    env.step(2)
    assert fake.replicas["order-service"] == 3
    env.step(3)
    assert fake.replicas["order-service"] == 2

    # Action 8: increase_mem_limit (+256Mi -> 768Mi)
    env.step(8)
    assert fake.mem_limits["order-service"] == "768Mi"

    # Action 9: reset_configmap_safe
    fake.configmap_data["DB_POOL_SIZE"] = "2"
    env.step(9)
    assert fake.configmap_data["DB_POOL_SIZE"] == "20"

    # Action 5 & 7: rollout_restart & rollout_rollback
    env.step(5)
    assert "kubectl.kubernetes.io/restartedAt" in fake.annotations["order-service"]
    env.step(7)
    assert any(a == "patch_dep:order-service" for a in fake.actions_log)

    env.close()
    http.close()


def test_k8s_live_backend_rbac_403_triggers_unsafe_penalty() -> None:
    fake = _MockK8sCluster(forbid_mutations=False)
    http = _build_mock_http_client(probe_status=200)
    backend = K8sLiveBackend(
        eval_window_seconds=0.0,
        reset_timeout_seconds=1.0,
        apps_v1=fake,
        core_v1=fake,
        networking_v1=fake,
        http_client=http,
    )
    env = KubeSREGymEnv(backend=backend, split="all", scenario_id="S1_CPU_SPIKE")
    env.reset(seed=0)

    # Simulate RBAC 403 rejection on mutation
    fake.forbid_mutations = True
    _, reward, terminated, _, info = env.step(2)
    assert terminated is False
    assert info["unsafe_violation"] is True
    assert info["reward_breakdown"]["unsafe_penalty"] == -5.0
    assert reward <= -5.0
    env.close()
    http.close()


def test_external_functional_probe_detects_failures() -> None:
    ok_client = _build_mock_http_client(probe_status=200)
    fail_client = _build_mock_http_client(probe_status=503)

    ok_res = run_external_functional_probe("http://gateway.local", client=ok_client)
    fail_res = run_external_functional_probe("http://gateway.local", client=fail_client)

    assert ok_res.passed is True
    assert ok_res.status_code == 200
    assert fail_res.passed is False
    assert fail_res.status_code == 503

    ok_client.close()
    fail_client.close()


def test_ppo_checkpoint_runs_zero_shot_on_k8s_live_backend() -> None:
    model_path = ROOT / "benchmarks" / "results" / "models" / "ppo_best.zip"
    if not model_path.exists():
        pytest.skip("PPO checkpoint not yet trained")

    ppo = PPO.load(model_path, device="cpu")
    fake = _MockK8sCluster()
    http = _build_mock_http_client(probe_status=200, p95_seconds=0.09, err_rate=0.001)
    backend = K8sLiveBackend(
        eval_window_seconds=0.0,
        reset_timeout_seconds=1.0,
        apps_v1=fake,
        core_v1=fake,
        networking_v1=fake,
        http_client=http,
    )
    env = KubeSREGymEnv(backend=backend, split="all", scenario_id="S7_NOISY_TRAFFIC")
    obs, _ = env.reset(seed=1000)

    terminated = False
    for _ in range(5):
        action, _ = ppo.predict(obs, deterministic=True)
        obs, _, terminated, truncated, _ = env.step(int(action))
        if terminated or truncated:
            break

    assert terminated is True
    env.close()
    http.close()


def test_cluster_manifests_yaml_validity_and_rbac_isolation() -> None:
    """Validate kind config, Helm Chart/values files, and strict RBAC isolation rules."""
    kind_cfg = yaml.safe_load((ROOT / "cluster/kind-config.yaml").read_text(encoding="utf-8"))
    assert kind_cfg["kind"] == "Cluster"
    assert len(kind_cfg["nodes"]) == 2

    for chart in ("target-app", "monitoring"):
        chart_yaml = yaml.safe_load(
            (ROOT / f"cluster/charts/{chart}/Chart.yaml").read_text(encoding="utf-8")
        )
        values_yaml = yaml.safe_load(
            (ROOT / f"cluster/charts/{chart}/values.yaml").read_text(encoding="utf-8")
        )
        assert chart_yaml["name"] == chart
        assert isinstance(values_yaml, dict)

    # Render rbac.yaml with values substituted and verify strict isolation invariants
    rbac_raw = (ROOT / "cluster/charts/monitoring/templates/rbac.yaml").read_text(encoding="utf-8")
    rbac_rendered = re.sub(r"\{\{\s*\.Values\.targetNamespace\s*\}\}", "target-app", rbac_raw)
    rbac_rendered = re.sub(
        r"\{\{\s*\.Values\.verifierNamespace\s*\}\}", "sre-verifier", rbac_rendered
    )
    docs = list(yaml.safe_load_all(rbac_rendered))
    role_docs = [d for d in docs if d and d.get("kind") == "Role"]
    assert len(role_docs) == 1
    agent_role = role_docs[0]
    assert agent_role["metadata"]["namespace"] == "target-app"

    # Agent Role must NEVER allow deleting deployments or touching sre-verifier
    for rule in agent_role["rules"]:
        if "deployments" in rule["resources"]:
            assert "delete" not in rule["verbs"]
            assert "postgres" not in rule.get("resourceNames", [])
            assert "redis" not in rule.get("resourceNames", [])
