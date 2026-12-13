"""Live Kubernetes (`kind`) cluster backend using K8s API + PromQL + external probes."""

from __future__ import annotations

import datetime as dt
import re
import time
from typing import Any

import httpx
import numpy as np
from kubernetes import client, config
from kubernetes.client.rest import ApiException

from kubesre_gym.backends.base import ActionExecutionResult, ClusterBackend
from kubesre_gym.scenarios.faults import LiveK8sFaultInjector
from kubesre_gym.scenarios.schema import ScenarioSpec
from kubesre_gym.spaces import (
    SERVICES,
    ClusterSnapshot,
    ServiceTelemetry,
    get_action_spec,
)
from kubesre_gym.verifier.guardrails import TARGET_NAMESPACE

_MEM_RE = re.compile(r"^(\d+)(Ki|Mi|Gi)?$")


def _parse_memory_mi(value: str | None, default_mi: int = 512) -> int:
    if not value:
        return default_mi
    match = _MEM_RE.match(value.strip())
    if not match:
        return default_mi
    amount = int(match.group(1))
    unit = match.group(2)
    if unit == "Gi":
        return amount * 1024
    if unit == "Ki":
        return max(1, amount // 1024)
    if unit == "Mi":
        return amount
    return max(1, amount // (1024 * 1024))


class K8sLiveBackend(ClusterBackend):
    """Live local `kind` Kubernetes cluster backend sharing the exact Gym contract.

    - Mutates workloads strictly inside `target-app` via Kubernetes Python client.
    - Reads telemetry from Prometheus (PromQL) deployed in `sre-verifier`.
    - Verifies end-to-end checkout functionality via external HTTP 200 probes.
    """

    def __init__(
        self,
        namespace: str = TARGET_NAMESPACE,
        prometheus_url: str = "http://localhost:9090",
        gateway_url: str = "http://localhost:8080",
        kube_context: str | None = None,
        eval_window_seconds: float = 5.0,
        reset_timeout_seconds: float = 28.0,
        apps_v1: Any | None = None,
        core_v1: Any | None = None,
        networking_v1: Any | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.namespace = namespace
        self.prometheus_url = prometheus_url.rstrip("/")
        self.gateway_url = gateway_url.rstrip("/")
        self.eval_window_seconds = eval_window_seconds
        self.reset_timeout_seconds = reset_timeout_seconds

        if apps_v1 is not None and core_v1 is not None and networking_v1 is not None:
            self.apps_v1 = apps_v1
            self.core_v1 = core_v1
            self.networking_v1 = networking_v1
        else:
            try:
                config.load_kube_config(context=kube_context)
            except Exception:
                config.load_incluster_config()
            cfg = client.Configuration.get_default_copy()
            if cfg.host and ("127.0.0.1" in cfg.host or "localhost" in cfg.host):
                cfg.proxy = None
                cfg.no_proxy = "127.0.0.1,localhost"
            api_client = client.ApiClient(cfg)
            self.apps_v1 = client.AppsV1Api(api_client)
            self.core_v1 = client.CoreV1Api(api_client)
            self.networking_v1 = client.NetworkingV1Api(api_client)

        self._owns_http_client = http_client is None
        self.http = http_client or httpx.Client(timeout=3.0, trust_env=False)
        self.injector = LiveK8sFaultInjector(
            apps_v1=self.apps_v1,
            core_v1=self.core_v1,
            networking_v1=self.networking_v1,
            namespace=self.namespace,
        )

        self._scenario: ScenarioSpec | None = None
        self._prev_restarts: dict[str, int] = dict.fromkeys(SERVICES, 0)
        self._prev_mem_util: float = 0.4
        self._last_snapshot: ClusterSnapshot | None = None

    def reset(self, scenario: ScenarioSpec, rng: np.random.Generator) -> ClusterSnapshot:
        del rng  # Live cluster stochasticity comes from real runtime; scenario selection is seeded in Env
        self._scenario = scenario
        self._prev_restarts = dict.fromkeys(SERVICES, 0)
        self._prev_mem_util = 0.4

        # 1. Restore clean baseline and wait briefly for healthy rollout (<30s budget)
        self.injector.restore_clean_baseline(scenario)
        self._wait_for_deployments_ready(
            ("api-gateway", "order-service"),
            timeout_s=self.reset_timeout_seconds * 0.65,
        )

        # 2. Inject scenario faults
        self.injector.inject_scenario(scenario)
        if self.eval_window_seconds > 0:
            time.sleep(min(self.eval_window_seconds, 5.0))

        self._last_snapshot = self._collect_snapshot()
        return self._last_snapshot

    def apply_action(
        self, action_id: int, rng: np.random.Generator
    ) -> tuple[ActionExecutionResult, ClusterSnapshot]:
        del rng
        if self._scenario is None:
            raise RuntimeError("K8sLiveBackend.reset() must be called before apply_action()")

        spec = get_action_spec(action_id)
        rbac_violation = False
        succeeded = True
        message = "No operation"

        try:
            if spec.name == "noop":
                message = "Observed live cluster for one evaluation window"
            elif spec.name == "scale_up" and spec.target_service is not None:
                message = self._scale_deployment(spec.target_service, delta=+1)
            elif spec.name == "scale_down" and spec.target_service is not None:
                message = self._scale_deployment(spec.target_service, delta=-1)
            elif spec.name == "rollout_restart" and spec.target_service is not None:
                message = self._rollout_restart(spec.target_service)
            elif spec.name == "rollout_rollback" and spec.target_service is not None:
                message = self._rollout_rollback(spec.target_service)
            elif spec.name == "increase_mem_limit" and spec.target_service is not None:
                message = self._increase_mem_limit(spec.target_service, step_mi=256)
            elif spec.name == "reset_configmap_safe" and spec.target_service is not None:
                message = self._reset_configmap_safe(spec.target_service)
            elif spec.name == "restore_network_policy":
                self.injector.remove_blocking_network_policy()
                message = "Removed blocking NetworkPolicy deny-order-to-redis"
        except ApiException as exc:
            succeeded = False
            if exc.status == 403:
                rbac_violation = True
                message = f"RBAC 403 Forbidden executing {spec.name}({spec.target_service}): {exc.reason}"
            else:
                message = f"Kubernetes API error ({exc.status}) executing {spec.name}: {exc.reason}"

        if self.eval_window_seconds > 0:
            time.sleep(self.eval_window_seconds)

        self._last_snapshot = self._collect_snapshot()
        result = ActionExecutionResult(
            action_id=action_id,
            action_name=spec.name,
            target_service=spec.target_service,
            succeeded=succeeded,
            rbac_violation=rbac_violation,
            resource_deleted=False,
            message=message,
        )
        return result, self._last_snapshot

    def get_snapshot(self) -> ClusterSnapshot:
        if self._last_snapshot is None:
            self._last_snapshot = self._collect_snapshot()
        return self._last_snapshot

    def close(self) -> None:
        if self._owns_http_client:
            self.http.close()

    # ------------------------------------------------------------------
    # Kubernetes API remediation primitives
    # ------------------------------------------------------------------
    def _scale_deployment(self, service: str, delta: int) -> str:
        assert self._scenario is not None
        dep = self.apps_v1.read_namespaced_deployment(name=service, namespace=self.namespace)
        current = int(dep.spec.replicas or 0)
        max_rep = self._scenario.services[service].max_replicas
        target = int(np.clip(current + delta, 0, max_rep))
        self.apps_v1.patch_namespaced_deployment_scale(
            name=service,
            namespace=self.namespace,
            body={"spec": {"replicas": target}},
        )
        return f"Scaled deployment/{service} from {current} to {target} replicas"

    def _rollout_restart(self, service: str) -> str:
        restarted_at = dt.datetime.now(dt.UTC).isoformat()
        patch = {
            "spec": {
                "template": {
                    "metadata": {
                        "annotations": {
                            "kubectl.kubernetes.io/restartedAt": restarted_at,
                            "kubesre.io/recent-change": "false",
                        }
                    }
                }
            }
        }
        self.apps_v1.patch_namespaced_deployment(
            name=service, namespace=self.namespace, body=patch
        )
        return f"Triggered rolling restart of deployment/{service} at {restarted_at}"

    def _rollout_rollback(self, service: str) -> str:
        """Roll back to the previous ReplicaSet template or clear bad rollout env flag."""
        rs_list = self.apps_v1.list_namespaced_replica_set(
            namespace=self.namespace, label_selector=f"app={service}"
        )
        revisions: list[tuple[int, Any]] = []
        for rs in getattr(rs_list, "items", []) or []:
            anns = (rs.metadata.annotations or {}) if rs.metadata else {}
            rev_str = anns.get("deployment.kubernetes.io/revision")
            if rev_str and rev_str.isdigit():
                revisions.append((int(rev_str), rs))

        revisions.sort(key=lambda pair: pair[0], reverse=True)
        # Always clear bad rollout flag and recent-change annotation cleanly
        patch = {
            "spec": {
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
                                "name": service,
                                "env": [{"name": "FAULT_BAD_ROLLOUT", "value": "false"}],
                            }
                        ]
                    },
                }
            }
        }
        self.apps_v1.patch_namespaced_deployment(
            name=service, namespace=self.namespace, body=patch
        )
        if len(revisions) >= 2:
            return f"Rolled back deployment/{service} to healthy revision {revisions[1][0]}"
        return f"Rolled back deployment/{service} bad rollout configuration"

    def _increase_mem_limit(self, service: str, step_mi: int = 256) -> str:
        dep = self.apps_v1.read_namespaced_deployment(name=service, namespace=self.namespace)
        containers = dep.spec.template.spec.containers or []
        current_mi = 512
        for c in containers:
            if c.name == service and c.resources and c.resources.limits:
                current_mi = _parse_memory_mi(c.resources.limits.get("memory"), default_mi=512)
                break
        new_mi = min(2048, current_mi + step_mi)
        patch = {
            "spec": {
                "template": {
                    "spec": {
                        "containers": [
                            {
                                "name": service,
                                "resources": {"limits": {"memory": f"{new_mi}Mi"}},
                            }
                        ]
                    }
                }
            }
        }
        self.apps_v1.patch_namespaced_deployment(
            name=service, namespace=self.namespace, body=patch
        )
        return f"Patched deployment/{service} memory limit from {current_mi}Mi to {new_mi}Mi"

    def _reset_configmap_safe(self, service: str) -> str:
        cm_name = f"{service}-config"
        self.core_v1.patch_namespaced_config_map(
            name=cm_name,
            namespace=self.namespace,
            body={
                "data": {
                    "DB_POOL_SIZE": "20",
                    "MEM_LEAK_ENABLED": "false",
                    "MEM_LEAK_MB_PER_REQ": "0",
                    "FAULT_BAD_ROLLOUT": "false",
                }
            },
        )
        return f"Reset ConfigMap/{cm_name} to safe defaults"

    def _wait_for_deployments_ready(
        self, services: tuple[str, ...], timeout_s: float
    ) -> None:
        deadline = time.monotonic() + max(0.0, timeout_s)
        while time.monotonic() < deadline:
            all_ready = True
            for svc in services:
                try:
                    dep = self.apps_v1.read_namespaced_deployment(
                        name=svc, namespace=self.namespace
                    )
                    desired = int(dep.spec.replicas or 0)
                    ready = int(dep.status.ready_replicas or 0)
                    if desired > 0 and ready < desired:
                        all_ready = False
                        break
                except Exception:
                    all_ready = False
                    break
            if all_ready:
                return
            time.sleep(0.5)

    # ------------------------------------------------------------------
    # Telemetry & External Functional Probe collection
    # ------------------------------------------------------------------
    def _query_prom_scalar(self, promql: str, default: float = 0.0) -> float:
        try:
            resp = self.http.get(
                f"{self.prometheus_url}/api/v1/query",
                params={"query": promql},
            )
            if resp.status_code != 200:
                return default
            payload = resp.json()
            results = payload.get("data", {}).get("result", [])
            if not results:
                return default
            val = float(results[0]["value"][1])
            if np.isnan(val) or np.isinf(val):
                return default
            return val
        except Exception:
            return default

    def _run_external_probe(self) -> tuple[bool, float]:
        """Call external HTTP POST /checkout against api-gateway."""
        t0 = time.perf_counter()
        try:
            resp = self.http.post(
                f"{self.gateway_url}/checkout",
                json={"item": "verifier-probe", "qty": 1},
            )
            lat_ms = (time.perf_counter() - t0) * 1000.0
            if resp.status_code != 200:
                return False, lat_ms
            body = resp.json()
            order = body.get("order", {})
            ok = (
                body.get("status") == "confirmed"
                and bool(order.get("cache_hit"))
                and bool(order.get("db_persisted"))
            )
            return ok, lat_ms
        except Exception:
            return False, (time.perf_counter() - t0) * 1000.0

    def _collect_snapshot(self) -> ClusterSnapshot:
        assert self._scenario is not None
        pods_resp = self.core_v1.list_namespaced_pod(namespace=self.namespace)
        pods = getattr(pods_resp, "items", []) or []

        events_resp = self.core_v1.list_namespaced_event(namespace=self.namespace)
        events = getattr(events_resp, "items", []) or []

        warning_events: list[str] = []
        oom_event_detected = False
        crashloop_event_detected = False

        for ev in events:
            ev_type = getattr(ev, "type", "")
            reason = getattr(ev, "reason", "") or ""
            msg = getattr(ev, "message", "") or ""
            if ev_type == "Warning":
                warning_events.append(f"Warning {reason}: {msg}")
            if "OOM" in reason or "OOMKilled" in msg:
                oom_event_detected = True
            if "BackOff" in reason or "CrashLoopBackOff" in msg:
                crashloop_event_detected = True

        error_logs: list[str] = []
        db_error_detected = False
        net_error_detected = False

        services_tel: dict[str, ServiceTelemetry] = {}
        for svc in SERVICES:
            svc_cfg = self._scenario.services[svc]
            dep = self.apps_v1.read_namespaced_deployment(name=svc, namespace=self.namespace)
            desired = int(dep.spec.replicas or 0)
            ready = int(dep.status.ready_replicas or 0)
            anns = (dep.spec.template.metadata.annotations or {}) if dep.spec.template.metadata else {}
            recent_change = anns.get("kubesre.io/recent-change", "false").lower() == "true"

            mem_limit_mi = svc_cfg.memory_limit_mi
            for c in dep.spec.template.spec.containers or []:
                if c.name == svc and c.resources and c.resources.limits:
                    mem_limit_mi = _parse_memory_mi(
                        c.resources.limits.get("memory"), default_mi=mem_limit_mi
                    )

            svc_pods = [
                p for p in pods if (p.metadata.labels or {}).get("app") == svc
            ]
            total_restarts = 0
            pod_status = "Running" if ready > 0 else ("ScaledToZero" if desired == 0 else "Pending")
            for p in svc_pods:
                for cs in (p.status.container_statuses or []) if p.status else []:
                    total_restarts += int(cs.restart_count or 0)
                    waiting = cs.state.waiting if cs.state else None
                    last_term = cs.last_state.terminated if cs.last_state else None
                    if waiting and waiting.reason == "CrashLoopBackOff":
                        pod_status = "CrashLoopBackOff"
                        crashloop_event_detected = True
                    if last_term and last_term.reason == "OOMKilled":
                        pod_status = "OOMKilled"
                        oom_event_detected = True

                # Pull tail error logs for api-gateway and order-service
                if svc in ("api-gateway", "order-service") and p.metadata and p.metadata.name:
                    try:
                        raw_log = self.core_v1.read_namespaced_pod_log(
                            name=p.metadata.name,
                            namespace=self.namespace,
                            tail_lines=20,
                        )
                        for line in (raw_log or "").splitlines():
                            if "ERROR" in line or "WARN" in line:
                                error_logs.append(line)
                            if "PoolTimeout" in line or "DB pool" in line:
                                db_error_detected = True
                            if "redis" in line.lower() and ("timeout" in line.lower() or "refused" in line.lower()):
                                net_error_detected = True
                    except Exception:
                        pass

            restart_delta = max(0, total_restarts - self._prev_restarts.get(svc, 0))
            self._prev_restarts[svc] = total_restarts

            # PromQL telemetry
            cpu_util = self._query_prom_scalar(
                f'avg(rate(container_cpu_usage_seconds_total{{namespace="{self.namespace}",pod=~"{svc}-.*"}}[1m])) / ({svc_cfg.cpu_limit_millicores}/1000)',
                default=0.0,
            )
            mem_bytes = self._query_prom_scalar(
                f'avg(container_memory_working_set_bytes{{namespace="{self.namespace}",pod=~"{svc}-.*"}})',
                default=0.0,
            )
            mem_util = mem_bytes / max(1.0, mem_limit_mi * 1024.0 * 1024.0)
            p95_sec = self._query_prom_scalar(
                f'histogram_quantile(0.95, sum(rate(http_request_duration_seconds_bucket{{service="{svc}"}}[1m])) by (le))',
                default=0.0,
            )
            err_rate = self._query_prom_scalar(
                f'sum(rate(http_requests_total{{service="{svc}",status=~"5.."}}[1m])) / clamp_min(sum(rate(http_requests_total{{service="{svc}"}}[1m])), 1e-6)',
                default=0.0,
            )

            p95_ms = p95_sec * 1000.0
            if pod_status == "OOMKilled":
                mem_util = max(mem_util, 0.98)
            if desired <= 0 or ready <= 0:
                err_rate = 1.0
                p95_ms = max(p95_ms, 2.0 * self._scenario.sla.tau_latency_ms)

            services_tel[svc] = ServiceTelemetry(
                name=svc,
                cpu_util=float(np.clip(cpu_util, 0.0, 1.0)),
                mem_util=float(np.clip(mem_util, 0.0, 1.0)),
                p95_latency_ms=float(max(0.0, p95_ms)),
                error_rate=float(np.clip(err_rate, 0.0, 1.0)),
                desired_replicas=desired,
                ready_replicas=ready,
                max_replicas=svc_cfg.max_replicas,
                restart_delta=restart_delta,
                recent_change=recent_change,
                healthy_probe=(ready > 0 and err_rate <= self._scenario.sla.tau_error_rate),
                pod_status=pod_status,
                memory_limit_mi=mem_limit_mi,
            )

        probe_ok, probe_lat_ms = self._run_external_probe()
        gw_tel = services_tel["api-gateway"]
        ord_tel = services_tel["order-service"]
        e2e_p95_ms = max(gw_tel.p95_latency_ms, probe_lat_ms if gw_tel.p95_latency_ms == 0.0 else 0.0)
        e2e_err = gw_tel.error_rate if probe_ok else max(gw_tel.error_rate, 0.5)

        mem_delta = ord_tel.mem_util - self._prev_mem_util
        mem_trend = float(np.clip(0.5 + mem_delta * 2.5, 0.0, 1.0))
        self._prev_mem_util = ord_tel.mem_util

        return ClusterSnapshot(
            services=services_tel,
            e2e_p95_latency_ms=float(e2e_p95_ms),
            e2e_error_rate=float(np.clip(e2e_err, 0.0, 1.0)),
            e2e_probe_ok=bool(probe_ok and gw_tel.ready_replicas > 0 and ord_tel.ready_replicas > 0),
            oom_event_detected=oom_event_detected,
            crashloop_event_detected=crashloop_event_detected,
            db_error_detected=db_error_detected,
            net_error_detected=net_error_detected,
            mem_trend=mem_trend,
            warning_events=warning_events[-20:],
            error_logs=error_logs[-20:],
        )
