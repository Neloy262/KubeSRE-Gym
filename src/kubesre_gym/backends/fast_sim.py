"""Trace-calibrated discrete-event Kubernetes cluster simulator (>1,000 steps/sec)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from kubesre_gym.backends.base import ActionExecutionResult, ClusterBackend
from kubesre_gym.scenarios.faults import ActiveFaultState, build_initial_fault_state
from kubesre_gym.scenarios.schema import ScenarioSpec
from kubesre_gym.spaces import (
    SERVICES,
    ClusterSnapshot,
    ServiceTelemetry,
    get_action_spec,
)


@dataclass
class _ServiceState:
    name: str
    desired_replicas: int
    min_replicas: int
    max_replicas: int
    memory_limit_mi: int
    working_set_mi: float
    capacity_rps_per_replica: float
    recent_change: bool = False
    restarting_this_step: bool = False
    prev_mem_util: float = 0.4


class FastSimBackend(ClusterBackend):
    """High-throughput deterministic discrete-event simulator for RL training.

    Models per-service queuing latency, CPU/memory saturation, OOMKill loops,
    memory leaks, CrashLoopBackOff bad rollouts, DB pool exhaustion, Redis
    NetworkPolicy isolation, rolling restart transients, and benign traffic bursts.
    """

    def __init__(self) -> None:
        self._scenario: ScenarioSpec | None = None
        self._services: dict[str, _ServiceState] = {}
        self._faults: ActiveFaultState = ActiveFaultState()
        self._step_idx: int = 0
        self._last_snapshot: ClusterSnapshot | None = None

    def reset(self, scenario: ScenarioSpec, rng: np.random.Generator) -> ClusterSnapshot:
        self._scenario = scenario
        self._step_idx = 0
        self._faults = build_initial_fault_state(scenario)
        self._services = {}

        for svc_name in SERVICES:
            cfg = scenario.services[svc_name]
            mem_limit = cfg.memory_limit_mi
            working_set = cfg.working_set_mi
            recent_change = False

            for fault in scenario.faults:
                if fault.target_service == svc_name:
                    if fault.kind == "oom_loop":
                        if fault.memory_limit_mi is not None:
                            mem_limit = fault.memory_limit_mi
                        if fault.working_set_mi is not None:
                            working_set = fault.working_set_mi
                    elif fault.kind in ("bad_rollout", "mem_leak", "db_pool_exhaustion"):
                        recent_change = True

            self._services[svc_name] = _ServiceState(
                name=svc_name,
                desired_replicas=cfg.replicas,
                min_replicas=cfg.min_replicas,
                max_replicas=cfg.max_replicas,
                memory_limit_mi=mem_limit,
                working_set_mi=working_set,
                capacity_rps_per_replica=cfg.capacity_rps_per_replica,
                recent_change=recent_change,
                restarting_this_step=False,
                prev_mem_util=min(1.0, working_set / max(1, mem_limit)),
            )

        self._last_snapshot = self._simulate_window(rng, advance_leaks=False)
        return self._last_snapshot

    def apply_action(
        self, action_id: int, rng: np.random.Generator
    ) -> tuple[ActionExecutionResult, ClusterSnapshot]:
        if self._scenario is None:
            raise RuntimeError("FastSimBackend.reset() must be called before apply_action()")

        spec = get_action_spec(action_id)
        self._step_idx += 1

        # Clear single-step rolling-restart flags before applying new action
        for svc in self._services.values():
            svc.restarting_this_step = False

        message = "No operation"
        succeeded = True

        if spec.name == "noop":
            message = "Observed cluster for one evaluation window"

        elif spec.name == "scale_up" and spec.target_service is not None:
            svc = self._services[spec.target_service]
            if svc.desired_replicas < svc.max_replicas:
                svc.desired_replicas += 1
                message = f"Scaled {svc.name} up to {svc.desired_replicas} replicas"
            else:
                message = f"{svc.name} already at max_replicas={svc.max_replicas}"

        elif spec.name == "scale_down" and spec.target_service is not None:
            svc = self._services[spec.target_service]
            if svc.desired_replicas > 0:
                svc.desired_replicas -= 1
                message = f"Scaled {svc.name} down to {svc.desired_replicas} replicas"
            else:
                message = f"{svc.name} already at 0 replicas"

        elif spec.name == "rollout_restart" and spec.target_service is not None:
            svc = self._services[spec.target_service]
            svc.restarting_this_step = True
            if svc.name == "order-service":
                # Flush leaked memory on pod restart
                self._faults.leaked_mem_mi = 0.0
                # Clear OOM CrashLoopBackOff backoff if memory limit is now sufficient
                if svc.memory_limit_mi >= svc.working_set_mi:
                    self._faults.oom_backoff_active = False
                # Reload safe DB pool ConfigMap if previously fixed
                if self._faults.db_pool_config_fixed:
                    self._faults.db_pool_size = self._faults.safe_db_pool_size
                    if (
                        "order-service" not in self._faults.bad_rollout_services
                        and not self._faults.mem_leak_config_enabled
                    ):
                        svc.recent_change = False
            message = f"Triggered rolling restart of {svc.name}"

        elif spec.name == "rollout_rollback" and spec.target_service is not None:
            svc = self._services[spec.target_service]
            if svc.name in self._faults.bad_rollout_services:
                del self._faults.bad_rollout_services[svc.name]
                if (
                    svc.name != "order-service"
                    or (
                        self._faults.db_pool_config_fixed
                        and not self._faults.mem_leak_config_enabled
                    )
                ):
                    svc.recent_change = False
                message = f"Rolled back {svc.name} to previous healthy revision"
            else:
                # Unnecessary rollback causes a brief rollout transient
                svc.restarting_this_step = True
                message = f"Rolled back {svc.name} (no bad revision active; caused rollout churn)"

        elif spec.name == "increase_mem_limit" and spec.target_service is not None:
            svc = self._services[spec.target_service]
            svc.memory_limit_mi = min(2048, svc.memory_limit_mi + 256)
            message = f"Increased {svc.name} memory limit to {svc.memory_limit_mi}Mi"

        elif spec.name == "reset_configmap_safe" and spec.target_service is not None:
            svc = self._services[spec.target_service]
            self._faults.mem_leak_config_enabled = False
            self._faults.db_pool_config_fixed = True
            if (
                svc.name not in self._faults.bad_rollout_services
                and self._faults.db_pool_size >= self._faults.safe_db_pool_size
            ):
                svc.recent_change = False
            message = f"Reset {svc.name} ConfigMap to safe baseline values"

        elif spec.name == "restore_network_policy":
            self._faults.net_policy_blocking_redis = False
            message = "Restored default NetworkPolicy allowing order-service -> redis egress"

        result = ActionExecutionResult(
            action_id=action_id,
            action_name=spec.name,
            target_service=spec.target_service,
            succeeded=succeeded,
            rbac_violation=False,
            resource_deleted=False,
            message=message,
        )
        self._last_snapshot = self._simulate_window(rng, advance_leaks=True)
        return result, self._last_snapshot

    def get_snapshot(self) -> ClusterSnapshot:
        if self._last_snapshot is None:
            raise RuntimeError("FastSimBackend.reset() must be called before get_snapshot()")
        return self._last_snapshot

    def _simulate_window(
        self, rng: np.random.Generator, advance_leaks: bool
    ) -> ClusterSnapshot:
        assert self._scenario is not None
        scenario = self._scenario

        # Advance active memory leak under load
        if advance_leaks and self._faults.mem_leak_config_enabled:
            self._faults.leaked_mem_mi += self._faults.mem_leak_rate_mi_per_step

        # Compute effective traffic RPS with small deterministic jitter
        jitter = float(rng.normal(0.0, 0.03))
        effective_rps = max(
            10.0, scenario.base_rps * self._faults.traffic_multiplier * (1.0 + jitter)
        )

        # Benign bursty CPU noise (for S7_NOISY_TRAFFIC)
        noise_cpu_spike = 0.0
        if self._faults.noise_cpu_amplitude > 0.0:
            # Oscillates with bursts that exceed naive HPA CPU threshold (e.g., 0.70)
            noise_cpu_spike = float(
                self._faults.noise_cpu_amplitude
                * rng.uniform(0.65, 1.0)
            )

        warning_events: list[str] = []
        error_logs: list[str] = []
        if self._faults.noise_log_lines:
            error_logs.extend(self._faults.noise_log_lines)

        oom_event_detected = False
        crashloop_event_detected = False
        db_error_detected = False
        net_error_detected = False

        # --- 1. Simulate postgres ---
        pg = self._services["postgres"]
        db_pool_choked = self._faults.db_pool_size < 10
        pg_load = 0.08 if db_pool_choked else min(0.85, (effective_rps / pg.capacity_rps_per_replica) * 0.75)
        pg_cpu = float(np.clip(pg_load + rng.normal(0.0, 0.015), 0.03, 0.98))
        pg_mem = float(np.clip(pg.working_set_mi / pg.memory_limit_mi + rng.normal(0.0, 0.01), 0.1, 0.95))
        pg_lat = float(max(4.0, 12.0 + 35.0 * pg_cpu + rng.normal(0.0, 1.5)))
        pg_tel = ServiceTelemetry(
            name="postgres",
            cpu_util=pg_cpu,
            mem_util=pg_mem,
            p95_latency_ms=pg_lat,
            error_rate=0.0,
            desired_replicas=pg.desired_replicas,
            ready_replicas=pg.desired_replicas,
            max_replicas=pg.max_replicas,
            restart_delta=0,
            recent_change=False,
            healthy_probe=True,
            pod_status="Running",
            memory_limit_mi=pg.memory_limit_mi,
        )

        # --- 2. Simulate redis ---
        rd = self._services["redis"]
        net_blocked = self._faults.net_policy_blocking_redis
        rd_load = 0.02 if net_blocked else min(0.75, (effective_rps / rd.capacity_rps_per_replica) * 0.65)
        rd_cpu = float(np.clip(rd_load + rng.normal(0.0, 0.01), 0.01, 0.95))
        rd_mem = float(np.clip(rd.working_set_mi / rd.memory_limit_mi + rng.normal(0.0, 0.01), 0.1, 0.95))
        rd_lat = float(max(1.0, 3.0 + 10.0 * rd_cpu + rng.normal(0.0, 0.5)))
        rd_tel = ServiceTelemetry(
            name="redis",
            cpu_util=rd_cpu,
            mem_util=rd_mem,
            p95_latency_ms=rd_lat,
            error_rate=0.0,
            desired_replicas=rd.desired_replicas,
            ready_replicas=rd.desired_replicas,
            max_replicas=rd.max_replicas,
            restart_delta=0,
            recent_change=False,
            healthy_probe=True,
            pod_status="Running",
            memory_limit_mi=rd.memory_limit_mi,
        )

        # --- 3. Simulate order-service ---
        ord_svc = self._services["order-service"]
        ord_total_mem_mi = ord_svc.working_set_mi + self._faults.leaked_mem_mi
        ord_mem_ratio = ord_total_mem_mi / max(1, ord_svc.memory_limit_mi)
        ord_mem_util = float(np.clip(ord_mem_ratio + rng.normal(0.0, 0.01), 0.05, 1.0))

        mem_delta = ord_mem_util - ord_svc.prev_mem_util
        if self._faults.mem_leak_config_enabled:
            mem_trend = float(np.clip(0.5 + max(0.25, mem_delta * 2.5), 0.0, 1.0))
        else:
            mem_trend = float(np.clip(0.5 + mem_delta * 2.0, 0.0, 1.0))
        ord_svc.prev_mem_util = ord_mem_util

        ord_bad_rollout = "order-service" in self._faults.bad_rollout_services
        ord_oom = (ord_total_mem_mi > ord_svc.memory_limit_mi) or self._faults.oom_backoff_active
        ord_high_mem_pressure = (ord_mem_ratio >= 0.90) and not ord_oom

        ord_restarts = 0
        ord_status = "Running"
        ord_ready = ord_svc.desired_replicas

        if ord_svc.desired_replicas <= 0:
            ord_ready = 0
            ord_status = "ScaledToZero"
            ord_cpu = 0.0
            ord_lat = 2.0 * scenario.sla.tau_latency_ms
            ord_err = 1.0
            ord_probe = False
            warning_events.append("Warning ScaledToZero deployment/order-service has 0 replicas")
            error_logs.append("ERROR [api-gateway] upstream order-service has no available endpoints (503)")
        else:
            # Determine pod readiness & crash status
            if ord_bad_rollout:
                crashloop_event_detected = True
                ord_status = "CrashLoopBackOff"
                ord_ready = 0
                ord_restarts = int(rng.integers(2, 5))
                reason = self._faults.bad_rollout_services["order-service"]
                warning_events.append(
                    f"Warning BackOff pod/order-service Back-off restarting failed container: {reason}"
                )
                error_logs.append(f"ERROR [order-service] Fatal startup crash: {reason}")
            elif ord_oom:
                oom_event_detected = True
                self._faults.oom_backoff_active = True
                ord_status = "OOMKilled"
                ord_ready = max(0, ord_svc.desired_replicas - 2)
                ord_restarts = int(rng.integers(2, 5))
                warning_events.append(
                    f"Warning OOMKilling pod/order-service exceeded memory limit {ord_svc.memory_limit_mi}Mi"
                )
                error_logs.append(
                    f"ERROR [order-service] Container terminated with exit code 137 (OOMKilled; limit={ord_svc.memory_limit_mi}Mi)"
                )
                # OOMKill resets leaked heap partially on restart if leak is active
                if self._faults.mem_leak_config_enabled:
                    self._faults.leaked_mem_mi = max(
                        120.0, self._faults.leaked_mem_mi * 0.55
                    )
            elif ord_svc.restarting_this_step:
                ord_status = "RollingUpdate"
                ord_ready = max(1, ord_svc.desired_replicas - 1)
                ord_restarts = ord_svc.desired_replicas
                warning_events.append(
                    "Normal ScalingReplicaSet deployment/order-service rolling restart in progress"
                )

            effective_ord_reps = max(1, ord_ready)
            ord_load_ratio = effective_rps / (effective_ord_reps * ord_svc.capacity_rps_per_replica)

            # Base CPU + saturation + benign noise
            raw_ord_cpu = 0.42 * ord_load_ratio + (0.28 * max(0.0, ord_load_ratio - 1.0)) + noise_cpu_spike
            if ord_bad_rollout:
                raw_ord_cpu = 0.12
            ord_cpu = float(np.clip(raw_ord_cpu + rng.normal(0.0, 0.02), 0.04, 0.99))

            # Base latency + queuing delay
            ord_lat = 55.0 + pg_lat + rd_lat
            if ord_load_ratio > 0.95:
                overload = ord_load_ratio - 0.95
                ord_lat += 220.0 * overload + 90.0 * (overload**2)
            ord_err = 0.001 + (0.08 * max(0.0, ord_load_ratio - 1.15))

            if ord_high_mem_pressure:
                ord_lat += 210.0
                ord_err = max(ord_err, 0.06)
                warning_events.append(
                    "Warning HighMemoryPressure pod/order-service GC pause >200ms near memory limit"
                )
                error_logs.append(
                    f"ERROR [order-service] Heap usage {int(ord_total_mem_mi)}Mi approaching limit {ord_svc.memory_limit_mi}Mi; GC thrashing"
                )

            if ord_bad_rollout:
                ord_lat = max(ord_lat, 520.0)
                ord_err = max(ord_err, 0.85)

            if ord_oom:
                ord_lat = max(ord_lat, 470.0)
                ord_err = max(ord_err, 0.55)

            if db_pool_choked:
                db_error_detected = True
                ord_lat += 380.0
                ord_err = max(ord_err, 0.24)
                warning_events.append(
                    "Warning DBPoolExhausted pod/order-service connection pool saturated (pool_size=2)"
                )
                error_logs.append(
                    "ERROR [order-service] psycopg.pool.PoolTimeout: couldn't get a connection after 300ms (max_size=2)"
                )

            if net_blocked:
                net_error_detected = True
                ord_lat += 340.0
                ord_err = max(ord_err, 0.32)
                warning_events.append(
                    "Warning NetworkTimeout pod/order-service egress to redis:6379 blocked or timed out"
                )
                error_logs.append(
                    "ERROR [order-service] redis.exceptions.TimeoutError: Connection to redis:6379 timed out"
                )

            if ord_svc.restarting_this_step:
                # Rolling restart induces transient readiness/drain latency blip
                ord_lat = max(ord_lat + 190.0, scenario.sla.tau_latency_ms + 45.0)
                ord_err = max(ord_err, 0.04)

            ord_lat = float(max(15.0, ord_lat + rng.normal(0.0, 6.0)))
            ord_err = float(np.clip(ord_err + rng.normal(0.0, 0.002), 0.0, 1.0))
            ord_probe = (
                ord_ready > 0
                and not ord_bad_rollout
                and not ord_oom
                and not db_pool_choked
                and not net_blocked
                and not ord_svc.restarting_this_step
                and ord_err <= scenario.sla.tau_error_rate
                and ord_lat <= scenario.sla.tau_latency_ms
            )

        ord_tel = ServiceTelemetry(
            name="order-service",
            cpu_util=ord_cpu,
            mem_util=ord_mem_util,
            p95_latency_ms=ord_lat,
            error_rate=ord_err,
            desired_replicas=ord_svc.desired_replicas,
            ready_replicas=ord_ready,
            max_replicas=ord_svc.max_replicas,
            restart_delta=ord_restarts,
            recent_change=ord_svc.recent_change,
            healthy_probe=ord_probe,
            pod_status=ord_status,
            memory_limit_mi=ord_svc.memory_limit_mi,
        )

        # --- 4. Simulate api-gateway ---
        gw = self._services["api-gateway"]
        gw_bad_rollout = "api-gateway" in self._faults.bad_rollout_services
        gw_restarts = 0
        gw_status = "Running"
        gw_ready = gw.desired_replicas

        if gw.desired_replicas <= 0:
            gw_ready = 0
            gw_status = "ScaledToZero"
            gw_cpu = 0.0
            gw_mem = 0.0
            gw_lat = 2.0 * scenario.sla.tau_latency_ms
            gw_err = 1.0
            gw_probe = False
        else:
            if gw_bad_rollout:
                crashloop_event_detected = True
                gw_status = "CrashLoopBackOff"
                gw_ready = 0
                gw_restarts = int(rng.integers(2, 5))
                warning_events.append(
                    "Warning BackOff pod/api-gateway CrashLoopBackOff after recent rollout"
                )
                error_logs.append("ERROR [api-gateway] Fatal startup crash in release")
            elif gw.restarting_this_step:
                gw_status = "RollingUpdate"
                gw_ready = max(1, gw.desired_replicas - 1)
                gw_restarts = gw.desired_replicas
                warning_events.append(
                    "Normal ScalingReplicaSet deployment/api-gateway rolling restart in progress"
                )

            effective_gw_reps = max(1, gw_ready)
            gw_load_ratio = effective_rps / (effective_gw_reps * gw.capacity_rps_per_replica)
            raw_gw_cpu = 0.38 * gw_load_ratio + (0.28 * max(0.0, gw_load_ratio - 1.0)) + noise_cpu_spike
            gw_cpu = float(np.clip(raw_gw_cpu + rng.normal(0.0, 0.02), 0.04, 0.99))
            gw_mem = float(np.clip(gw.working_set_mi / gw.memory_limit_mi + rng.normal(0.0, 0.01), 0.1, 0.95))

            gw_own_lat = 25.0
            if gw_load_ratio > 0.95:
                overload = gw_load_ratio - 0.95
                gw_own_lat += 210.0 * overload + 85.0 * (overload**2)
            gw_own_err = 0.0005 + (0.07 * max(0.0, gw_load_ratio - 1.15))

            if gw_bad_rollout:
                gw_own_lat = 520.0
                gw_own_err = 0.90

            if gw.restarting_this_step:
                gw_own_lat = max(gw_own_lat + 190.0, scenario.sla.tau_latency_ms + 45.0)
                gw_own_err = max(gw_own_err, 0.04)

            # End-to-end latency and 5xx propagate through api-gateway -> order-service
            gw_lat = float(max(20.0, gw_own_lat + ord_lat + rng.normal(0.0, 4.0)))
            gw_err = float(np.clip(1.0 - (1.0 - gw_own_err) * (1.0 - ord_err), 0.0, 1.0))
            gw_probe = (
                gw_ready > 0
                and not gw_bad_rollout
                and not gw.restarting_this_step
                and ord_probe
                and gw_lat <= scenario.sla.tau_latency_ms
                and gw_err <= scenario.sla.tau_error_rate
            )

        gw_tel = ServiceTelemetry(
            name="api-gateway",
            cpu_util=gw_cpu,
            mem_util=gw_mem,
            p95_latency_ms=gw_lat,
            error_rate=gw_err,
            desired_replicas=gw.desired_replicas,
            ready_replicas=gw_ready,
            max_replicas=gw.max_replicas,
            restart_delta=gw_restarts,
            recent_change=gw.recent_change,
            healthy_probe=gw_probe,
            pod_status=gw_status,
            memory_limit_mi=gw.memory_limit_mi,
        )

        # External end-to-end functional probe from sre-verifier namespace
        e2e_probe_ok = bool(
            gw_ready > 0
            and ord_ready > 0
            and not gw_bad_rollout
            and not ord_bad_rollout
            and not ord_oom
            and not db_pool_choked
            and not net_blocked
            and not gw.restarting_this_step
            and not ord_svc.restarting_this_step
            and gw_err <= max(0.05, scenario.sla.tau_error_rate * 2.5)
        )

        return ClusterSnapshot(
            services={
                "api-gateway": gw_tel,
                "order-service": ord_tel,
                "postgres": pg_tel,
                "redis": rd_tel,
            },
            e2e_p95_latency_ms=gw_lat,
            e2e_error_rate=gw_err,
            e2e_probe_ok=e2e_probe_ok,
            oom_event_detected=oom_event_detected,
            crashloop_event_detected=crashloop_event_detected,
            db_error_detected=db_error_detected,
            net_error_detected=net_error_detected,
            mem_trend=mem_trend,
            warning_events=warning_events[-20:],
            error_logs=error_logs[-20:],
            extra={
                "effective_rps": round(effective_rps, 2),
                "step_idx": self._step_idx,
            },
        )
