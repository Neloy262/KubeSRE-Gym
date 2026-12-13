"""Lightweight FastAPI api-gateway microservice with Prometheus instrumentation."""

from __future__ import annotations

import os
import time
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

ORDER_SERVICE_URL = os.getenv("ORDER_SERVICE_URL", "http://order-service:8001")
FAULT_BAD_ROLLOUT = os.getenv("FAULT_BAD_ROLLOUT", "false").lower() == "true"

if FAULT_BAD_ROLLOUT:
    raise RuntimeError("Fatal startup error: FAULT_BAD_ROLLOUT=true on api-gateway")

REQUEST_LATENCY = Histogram(
    "http_request_duration_seconds",
    "HTTP request latency in seconds",
    ["service", "endpoint", "status"],
    buckets=(0.01, 0.025, 0.05, 0.1, 0.15, 0.25, 0.5, 1.0, 2.5),
)
REQUEST_COUNT = Counter(
    "http_requests_total",
    "Total HTTP requests",
    ["service", "endpoint", "status"],
)

app = FastAPI(title="KubeSRE-Gym API Gateway")


@app.get("/healthz")
async def healthz() -> dict[str, str]:
    return {"status": "ok", "service": "api-gateway"}


@app.get("/metrics")
async def metrics() -> Response:
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/checkout")
async def checkout(payload: dict[str, Any] | None = None) -> dict[str, Any]:
    start = time.perf_counter()
    status_code = "200"
    try:
        async with httpx.AsyncClient(timeout=2.0) as client:
            resp = await client.post(
                f"{ORDER_SERVICE_URL}/orders",
                json=payload or {"item": "sku-001", "qty": 1},
            )
        status_code = str(resp.status_code)
        if resp.status_code >= 500:
            raise HTTPException(status_code=502, detail=f"order-service error: {resp.text}")
        data = resp.json()
        return {"gateway": "ok", "status": "confirmed", "order": data}
    except HTTPException:
        raise
    except Exception as exc:
        status_code = "503"
        raise HTTPException(status_code=503, detail=f"Upstream failure: {exc}") from exc
    finally:
        elapsed = time.perf_counter() - start
        REQUEST_LATENCY.labels("api-gateway", "/checkout", status_code).observe(elapsed)
        REQUEST_COUNT.labels("api-gateway", "/checkout", status_code).inc()
