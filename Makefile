.PHONY: install test lint bench-speed train eval plots cluster-up cluster-down eval-live docker-build clean

PYTHON ?= uv run python
PYTEST ?= uv run pytest
RUFF ?= uv run ruff
CLUSTER_NAME ?= kubesre-gym

install:
	uv sync --extra train --extra dev

test:
	$(PYTEST)

lint:
	$(RUFF) check .

bench-speed:
	$(PYTHON) -c "import time, gymnasium as gym, kubesre_gym; \
env = gym.make('kubesre_gym/IncidentRemediation-v0', split='all'); \
obs, _ = env.reset(seed=42); \
n = 10000; t0 = time.perf_counter(); \
[env.reset(seed=42+i) if (env.step(i % 11)[2] or env.step(0)[3]) else None for i in range(n // 2)]; \
dt = time.perf_counter() - t0; \
print(f'fast_sim throughput: {n / dt:,.0f} steps/sec ({n} steps in {dt:.3f}s)')"

train:
	$(PYTHON) baselines/train_ppo.py

eval:
	$(PYTHON) baselines/eval_agent.py --backend fast_sim

plots:
	$(PYTHON) benchmarks/plot_benchmarks.py

cluster-up:
	kind create cluster --name $(CLUSTER_NAME) --config cluster/kind-config.yaml
	docker build -t kubesre-gym/target-app:1.0.0 cluster/charts/target-app/app
	docker pull postgres:16-alpine
	docker pull redis:7-alpine
	docker pull prom/prometheus:v2.52.0
	for img in kubesre-gym/target-app:1.0.0 postgres:16-alpine redis:7-alpine prom/prometheus:v2.52.0; do \
		docker save --platform linux/$$(uname -m | sed 's/aarch64/arm64/;s/x86_64/amd64/') "$$img" -o /tmp/kind_img.tar && \
		kind load image-archive /tmp/kind_img.tar --name $(CLUSTER_NAME); \
	done
	rm -f /tmp/kind_img.tar
	kubectl create namespace target-app --dry-run=client -o yaml | kubectl apply -f -
	kubectl create namespace sre-verifier --dry-run=client -o yaml | kubectl apply -f -
	helm upgrade --install target-app cluster/charts/target-app --namespace target-app --wait --timeout 180s
	helm upgrade --install monitoring cluster/charts/monitoring --namespace sre-verifier --wait --timeout 180s
	kubectl -n target-app rollout status deployment/api-gateway --timeout=120s
	kubectl -n target-app rollout status deployment/order-service --timeout=120s

cluster-down:
	kind delete cluster --name $(CLUSTER_NAME)

eval-live:
	$(PYTHON) baselines/eval_agent.py --backend k8s_live --episodes 3

docker-build:
	docker build -t kubesre-gym .

clean:
	rm -rf .pytest_cache .ruff_cache build dist *.egg-info
