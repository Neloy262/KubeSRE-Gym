"""Lightweight FastAPI order-service with realistic fault-injection env flags."""

from __future__ import annotations

import asyncio
import os
import sys
import time
import uuid
from typing import Any

import redis
from fastapi import FastAPI, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

DB_POOL_SIZE = max(1, int(os.getenv("DB_POOL_SIZE", "20")))
MEM_LEAK_ENABLED = os.getenv("MEM_LEAK_ENABLED", "false").lower() == "true"
MEM_LEAK_MB_PER_REQ = max(0, int(os.getenv("MEM_LEAK_MB_PER_REQ", "0")))
WORKING_SET_MB = max(16, int(os.getenv("WORKING_SET_MB", "180")))
FAULT_BAD_ROLLOUT = os.getenv("FAULT_BAD_ROLLOUT", "false").lower() == "true"
REDIS_HOST = os.getenv("REDIS_HOST", "redis")
_raw_redis_port = os.getenv("REDIS_SERVICE_PORT", os.getenv("REDIS_PORT", "6379"))
REDIS_PORT = int(_raw_redis_port.rsplit(":", 1)[-1])

if FAULT_BAD_ROLLOUT:
    print("ERROR [order-service] Fatal startup crash: invalid release config", file=sys.stderr)
    raise SystemExit(1)

# Allocate & touch baseline working set so memory limits below working_set trigger genuine OOMKills
_WORKING_SET_BUFFER = bytearray(WORKING_SET_MB * 1024 * 1024)
for _off in range(0, len(_WORKING_SET_BUFFER), 4096):
    _WORKING_SET_BUFFER[_off] = 1
_LEAK_BUFFERS: list[bytearray] = []
_DB_SEMAPHORE = asyncio.Semaphore(DB_POOL_SIZE)
_REDIS_CLIENT = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, socket_timeout=0.35)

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

app = FastAPI(title="KubeSRE-Gym Order Service")


@app.get("/healthz")
async def healthz() -> dict[str, str]:
    return {"status": "ok", "service": "order-service"}


@app.get("/metrics")
async def metrics() -> Response:
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/orders")
async def create_order(payload: dict[str, Any] | None = None) -> dict[str, Any]:
    start = time.perf_counter()
    status_code = "200"
    order_id = str(uuid.uuid4())[:8]

    try:
        # 1. Optional gradual memory leak fault
        if MEM_LEAK_ENABLED and MEM_LEAK_MB_PER_REQ > 0:
            _LEAK_BUFFERS.append(bytearray(MEM_LEAK_MB_PER_REQ * 1024 * 1024))

        # 2. Redis session/inventory lookup (fails if NetworkPolicy blocks egress)
        try:
            _REDIS_CLIENT.setex(f"order:{order_id}", 60, "pending")
            cache_hit = True
        except Exception as exc:
            status_code = "500"
            print(
                f"ERROR [order-service] redis.exceptions.TimeoutError: {exc}",
                file=sys.stderr,
            )
            raise HTTPException(status_code=500, detail="Redis connection failed") from exc

        # 3. Simulated bounded DB connection pool (exhausts under DB_POOL_SIZE=2)
        try:
            await asyncio.wait_for(_DB_SEMAPHORE.acquire(), timeout=0.30)
        except TimeoutError as exc:
            status_code = "503"
            print(
                f"ERROR [order-service] psycopg.pool.PoolTimeout (max_size={DB_POOL_SIZE})",
                file=sys.stderr,
            )
            raise HTTPException(status_code=503, detail="DB pool exhausted") from exc

        try:
            # Lightweight CPU + simulated DB round-trip
            await asyncio.sleep(0.03)
        finally:
            _DB_SEMAPHORE.release()

        return {
            "order_id": order_id,
            "item": (payload or {}).get("item", "sku-001"),
            "cache_hit": cache_hit,
            "db_persisted": True,
        }
    except HTTPException:
        raise
    finally:
        elapsed = time.perf_counter() - start
        REQUEST_LATENCY.labels("order-service", "/orders", status_code).observe(elapsed)
        REQUEST_COUNT.labels("order-service", "/orders", status_code).inc()
