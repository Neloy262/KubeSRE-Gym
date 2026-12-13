FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLCONFIGDIR=/tmp/kubesre_mpl

WORKDIR /app

# Install system utilities required by scientific Python packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy project metadata and source
COPY pyproject.toml README.md Makefile ./
COPY src ./src
COPY baselines ./baselines
COPY benchmarks ./benchmarks
COPY cluster ./cluster
COPY tests ./tests

# Install package with training, evaluation, and test extras
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -e ".[train,dev]"

# Default command runs full test suite and benchmark evaluation
CMD ["pytest", "-v"]
