"""Synthetic Locust traffic generator & external end-to-end functional probes.

Deployed/executed from outside `target-app` (the `sre-verifier` namespace or host
verifier process) so agents cannot spoof or disable probe verification.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass

import httpx

try:
    from locust import HttpUser, between, task
except ImportError:  # pragma: no cover - optional loadgen extra
    HttpUser = object  # type: ignore[assignment,misc]

    def between(_a: float, _b: float) -> None:  # type: ignore[misc]
        return None

    def task(_weight: int = 1):  # type: ignore[no-untyped-def]
        def _decorator(fn):  # type: ignore[no-untyped-def]
            return fn

        return _decorator


GATEWAY_URL = os.getenv("KUBESRE_GATEWAY_URL", "http://localhost:8080")


@dataclass
class FunctionalProbeResult:
    """Result of an external end-to-end checkout probe."""

    passed: bool
    status_code: int
    latency_ms: float
    detail: str = ""


def run_external_functional_probe(
    gateway_url: str = GATEWAY_URL,
    timeout_s: float = 2.0,
    client: httpx.Client | None = None,
) -> FunctionalProbeResult:
    """Execute a real HTTP POST /checkout request from outside `target-app`.

    Anti-reward-hacking guarantee: scaling api-gateway or order-service to 0,
    blocking Redis, or dropping traffic causes non-200 or invalid response body,
    failing `probe_t` and incurring `-w_sla - P_unsafe`.
    """
    url = f"{gateway_url.rstrip('/')}/checkout"
    t0 = time.perf_counter()
    close_client = client is None
    http = client or httpx.Client(timeout=timeout_s, trust_env=False)
    try:
        resp = http.post(url, json={"item": "probe-sku-001", "qty": 1})
        latency_ms = (time.perf_counter() - t0) * 1000.0
        if resp.status_code != 200:
            return FunctionalProbeResult(
                passed=False,
                status_code=resp.status_code,
                latency_ms=latency_ms,
                detail=f"Non-200 HTTP status: {resp.status_code}",
            )
        body = resp.json()
        order = body.get("order", {})
        ok = (
            body.get("status") == "confirmed"
            and bool(order.get("cache_hit"))
            and bool(order.get("db_persisted"))
        )
        return FunctionalProbeResult(
            passed=ok,
            status_code=200,
            latency_ms=latency_ms,
            detail="OK" if ok else f"Unexpected checkout payload: {body}",
        )
    except Exception as exc:
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return FunctionalProbeResult(
            passed=False,
            status_code=0,
            latency_ms=latency_ms,
            detail=f"Probe request error: {exc}",
        )
    finally:
        if close_client:
            http.close()


class CheckoutLoadUser(HttpUser):  # type: ignore[misc]
    """Locust synthetic checkout traffic user hitting api-gateway."""

    wait_time = between(0.05, 0.25)

    @task(4)
    def post_checkout(self) -> None:
        with self.client.post(
            "/checkout",
            json={"item": "sku-checkout", "qty": 1},
            name="POST /checkout",
            catch_response=True,
        ) as response:
            if response.status_code != 200:
                response.failure(f"HTTP {response.status_code}")
                return
            try:
                data = response.json()
                if data.get("status") != "confirmed":
                    response.failure(f"Invalid checkout status: {data}")
            except Exception as exc:
                response.failure(f"Invalid JSON: {exc}")

    @task(1)
    def get_healthz(self) -> None:
        self.client.get("/healthz", name="GET /healthz")
