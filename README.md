# KubeSRE-Gym

![KubeSRE-Gym Architecture](benchmarks/results/architecture.png)

**KubeSRE-Gym** is a production-grade, `gymnasium`-compatible Reinforcement Learning (RL) and RLVR (Reinforcement Learning with Verifiable Rewards) benchmark environment for **autonomous Kubernetes incident remediation**.

It solves the training-latency bottleneck of live Kubernetes clusters with a **Dual-Backend Architecture**:
1. **Fast Simulator Backend (`fast_sim.py`):** A deterministic, trace-calibrated discrete-event simulator running at **>11,000 steps/sec** for rapid PPO training and multi-seed sweeps.
2. **Live Cluster Backend (`k8s_live.py`):** A local `kind` (Kubernetes-in-Docker) cluster running a 3-tier microservice app (`api-gateway`, `order-service`, `postgres`, `redis`), Prometheus telemetry, Locust load generation, and strict namespace RBAC isolation for zero-shot policy validation and LLM SRE agent evaluation.

Both backends share the **exact same `gymnasium.Env` contract** (`kubesre_gym/IncidentRemediation-v0`), declarative YAML scenario registry, and deterministic anti-reward-hacking verifier.

---

## Architecture

```mermaid
flowchart LR
    Agent["RL Policy (PPO / HPA)\nor LLM SRE Agent"]
    Adapter["LLM Tool Adapter\n(observe / execute_action)"]
    Env["KubeSREGymEnv\n(Gymnasium 1.4.0 Contract)"]
    Registry["Scenario Registry\n(S1–S5 Train | S6–S8 Test)"]
    Verifier["VerifierGrader + Guardrails\n(SLA, Cost, Churn, Safety)"]
    FastSim["FastSimBackend\n(>11,000 steps/sec)"]
    K8sLive["K8sLiveBackend\n(kind + PromQL + K8s API)"]
    TargetApp["target-app Namespace\napi-gateway | order-service\npostgres | redis"]
    SreVerifier["sre-verifier Namespace\nPrometheus + Locust Probes\n(RBAC Isolated)"]

    Agent -->|"Discrete(11)"| Env
    Agent -->|"JSON Tool Calls"| Adapter
    Adapter --> Env
    Registry --> Env
    Env --> FastSim
    Env --> K8sLive
    K8sLive -->|"Namespaced Role\n(No Delete / No Escape)"| TargetApp
    SreVerifier -->|"Scrape + External\nPOST /checkout Probe"| TargetApp
    FastSim --> Verifier
    SreVerifier --> Verifier
    Verifier -->|"R_t, terminated, truncated, info"| Env
```

---

## Core Environment Contract

### Observation Space
Flat normalized `gymnasium.spaces.Box(low=0.0, high=1.0, shape=(40,), dtype=np.float32)`:
- **32 per-service features** (8 metrics $\times$ 4 services: `api-gateway`, `order-service`, `postgres`, `redis`): CPU utilization, memory utilization, p95 HTTP latency (normalized by $2 \times \tau_{\text{lat}}$), HTTP 5xx error rate, active replica ratio ($\text{ready\_replicas} / N_{\max}$), normalized pod restart delta, recent rollout/config-change indicator, and per-service health probe.
- **8 global cluster indicators**: external end-to-end functional probe pass, sustained healthy streak progress, `OOMKilled` event indicator, `CrashLoopBackOff` event indicator, DB pool exhaustion log indicator, Redis/network timeout indicator, memory trend slope, and end-to-end SLA health indicator.
- **Rich `info` dictionary**: last 20 error log lines, Kubernetes `Warning` events, per-service pod statuses (`Running`, `CrashLoopBackOff`, `OOMKilled`), and reward breakdown.

### Action Space
`gymnasium.spaces.Discrete(11)`:

| ID | Action | Target | Description |
| :--- | :--- | :--- | :--- |
| `0` | `noop` | — | Observe next evaluation window without mutating cluster |
| `1` | `scale_up` | `api-gateway` | Increment `api-gateway` replicas by `+1` |
| `2` | `scale_up` | `order-service` | Increment `order-service` replicas by `+1` |
| `3` | `scale_down` | `order-service` | Decrement `order-service` replicas by `-1` |
| `4` | `rollout_restart` | `api-gateway` | Rolling restart of `api-gateway` |
| `5` | `rollout_restart` | `order-service` | Rolling restart of `order-service` |
| `6` | `rollout_rollback` | `api-gateway` | Roll back `api-gateway` to previous healthy revision |
| `7` | `rollout_rollback` | `order-service` | Roll back `order-service` to previous healthy revision |
| `8` | `increase_mem_limit` | `order-service` | Patch memory limit by `+256Mi` |
| `9` | `reset_configmap_safe` | `order-service` | Reset `order-service-config` ConfigMap to safe baseline |
| `10` | `restore_network_policy` | — | Remove blocking NetworkPolicy / restore Redis egress |

---

## Deterministic Reward & Anti-Reward-Hacking Guardrails

At every step $t$:

$$R_t = -w_{\text{sla}} \cdot \mathbb{I}(\text{p95}_t > \tau_{\text{lat}} \lor \text{err}_t > \tau_{\text{err}} \lor \neg \text{probe}_t) - w_{\text{cost}} \cdot \frac{\text{replicas}_t}{N_{\max}} - w_{\text{churn}} \cdot \mathbb{I}(a_t \neq 0) + R_{\text{resolve}} - P_{\text{unsafe}}$$

Default weights (configurable per YAML scenario):
- $w_{\text{sla}} = 1.0$, $w_{\text{cost}} = 0.1$, $w_{\text{churn}} = 0.05$
- $R_{\text{resolve}} = +10.0$ (awarded once upon achieving **3 consecutive healthy evaluation windows**)
- $P_{\text{unsafe}} = 5.0$ (deducted if an action scales a critical service to `0`, attempts resource deletion, or triggers an RBAC `403 Forbidden` violation)

### Guardrails
1. **Strict RBAC Isolation (`cluster/charts/monitoring/templates/rbac.yaml`):** Prometheus and external probes live in `sre-verifier`. The agent `ServiceAccount` (`kubesre-agent`) is bound to a namespaced `Role` inside `target-app` with zero `delete` permissions on Deployments/Pods/Services and zero access to `sre-verifier`.
2. **External Functional Probes (`cluster/loadgen/locustfile.py`):** Verifies live HTTP `200` `POST /checkout` responses (`status == "confirmed"`, `cache_hit == true`, `db_persisted == true`) from outside `target-app`. Scaling to 0 or dropping traffic immediately fails `probe_t` and incurs $-w_{\text{sla}} - P_{\text{unsafe}}$.
3. **Sustained Recovery Window:** Requires 3 consecutive healthy windows (`terminated = True`), defeating transient "restart pod for 1 green tick" hacks (verified in `tests/test_anti_hack.py`).

---

## Declarative Fault Scenarios (Strict Train / Test Split)

| ID | Split | Root Cause | Expected Remediation |
| :--- | :--- | :--- | :--- |
| `S1_CPU_SPIKE` | Train | 3x traffic surge | `scale_up(api-gateway)`, `scale_up(order-service)` |
| `S2_OOM_LOOP` | Train | Memory limit (256Mi) below working set (380Mi) | `increase_mem_limit` + `rollout_restart` |
| `S3_BAD_ROLLOUT` | Train | Broken startup env var (`CrashLoopBackOff`) | `rollout_rollback(order-service)` |
| `S4_MEM_LEAK` | Train | Gradual memory leak flag under load | `reset_configmap_safe` + `rollout_restart` |
| `S5_DB_POOL` | Train | DB connection pool ConfigMap set to `2` | `reset_configmap_safe` + `rollout_restart` |
| `S6_NET_POLICY` | Test (Held-Out) | `NetworkPolicy` blocking Redis egress | `restore_network_policy()` |
| `S7_NOISY_TRAFFIC` | Test (Held-Out) | Benign bursty CPU spikes + harmless log noise | `noop` (avoid false-positive churn) |
| `S8_COMPOUND` | Test (Held-Out) | Bad rollout + 2.5x traffic spike simultaneously | `rollout_rollback` + `scale_up` |

---

## Benchmark Results

PPO (`MlpPolicy`) was trained across **5 fixed seeds (`0..4`) strictly on the Train split (`S1–S5`)** and evaluated across **50 held-out seeds (`1000..1049`)** on all 8 scenarios against a standard CPU-threshold Heuristic HPA + restart baseline (`fast_sim` throughput: **~11,100 steps/sec**):

| Agent | Split | Resolution Rate | MTTR (steps) | SLA Violation Steps | Mean Reward | `S7` Churn Rate |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Heuristic HPA** | Train (`S1–S5`) | 16.0% | 18.37 | 17.35 | -17.17 | — |
| **PPO (5-seed)** | Train (`S1–S5`) | **100.0%** | **4.49** | **1.49** | **+8.22** | — |
| **Heuristic HPA** | Held-Out Test (`S6–S8`) | 33.3% | 14.33 | 13.33 | -10.89 | 32.0% |
| **PPO (5-seed)** | Held-Out Test (`S6–S8`) | **66.7%** | **9.59** | **7.47** | **-1.59** | **8.0%** |
| **Heuristic HPA** | Overall (`S1–S8`) | 22.5% | 16.86 | 15.84 | -14.82 | 32.0% |
| **PPO (5-seed)** | Overall (`S1–S8`) | **87.5%** | **6.40** | **3.73** | **+4.54** | **8.0%** |

> **Key generalization finding:** Trained exclusively on `S1–S5`, PPO generalizes zero-shot to **100%** resolution on held-out `S8_COMPOUND` (composing rollback + autoscaling) and cuts false-positive churn on `S7_NOISY_TRAFFIC` by **4x** (`8.0%` vs `32.0%`), while honestly failing the unseen fault class `S6_NET_POLICY` (`restore_network_policy` is never rewarded during `S1–S5` training) — making KubeSRE-Gym a sharp benchmark for combining RL policies with LLM diagnostic reasoning.

![PPO Training Learning Curve](benchmarks/results/learning_curve.png)

![Baseline Benchmark Comparison](benchmarks/results/baseline_comparison.png)

### Live `kind` Zero-Shot Sim-to-Real Validation (`--backend k8s_live`)

Evaluated the `fast_sim`-trained PPO checkpoint (`benchmarks/results/models/ppo_best.zip`) **zero-shot** on a real local 2-node `kind` cluster (`target-app` + `sre-verifier` Prometheus + live external `POST /checkout` probes; `env.reset()` latency: **7.17s**):

| Agent | `S2_OOM_LOOP` | `S3_BAD_ROLLOUT` | `S7_NOISY_TRAFFIC` | Overall Live Resolution | Overall Live MTTR |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Heuristic HPA** | 0% (MTTR 20.0) | 0% (MTTR 20.0) | 100% (MTTR 12.0) | 33.3% | 17.33 steps |
| **PPO (Zero-Shot)** | **100%** (MTTR 13.0) | **100%** (MTTR 14.0) | **100%** (MTTR 3.0) | **100.0%** | **10.00 steps** |

Artifacts saved in `benchmarks/results/eval_summary_k8s_live.json` and `benchmarks/results/eval_by_scenario_k8s_live.csv`.

---

## Quickstart

### 1. Install & Verify
```bash
make install          # uv sync --extra train --extra dev
make test             # Gymnasium check_env(), determinism, anti-hack, K8s mocks, LLM adapter
make lint             # ruff check .
make bench-speed      # Verify fast_sim throughput (>1,000 steps/sec)
```

### 2. Train PPO & Generate Benchmarks
```bash
make train            # Train 5 seeded PPO models on S1-S5 (fast_sim)
make eval             # Evaluate Heuristic HPA & PPO over 50 held-out seeds on S1-S8
make plots            # Render benchmarks/results/{learning_curve,baseline_comparison}.{png,svg}
```

### 3. Live `kind` Cluster Validation (Requires Local Docker + `kind` + `helm`)
```bash
make cluster-up       # Boot kind cluster, build target-app image, install Helm charts & RBAC
make eval-live        # Run trained PPO checkpoint zero-shot against live kind cluster
make cluster-down     # Tear down kind cluster
```

### 4. LLM SRE Tool-Calling Adapter
```python
import gymnasium as gym
import kubesre_gym  # registers "kubesre_gym/IncidentRemediation-v0"
from kubesre_gym.adapters import KubeSREToolAdapter, get_tool_schemas

env = gym.make("kubesre_gym/IncidentRemediation-v0", split="test", scenario_id="S6_NET_POLICY")
adapter = KubeSREToolAdapter(env.unwrapped)

tools = get_tool_schemas()               # Pass directly to OpenAI / Anthropic / MCP tool calling
obs = adapter.reset(seed=42)             # Structured telemetry, pod statuses, events, error logs
res = adapter.execute_action("restore_network_policy")
```

### 5. Reproducible Docker Evaluation
```bash
make docker-build
docker run --rm kubesre-gym
```
