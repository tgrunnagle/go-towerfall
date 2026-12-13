FROM nvidia/cuda:12.1.0-runtime-ubuntu22.04

RUN apt-get update && apt-get install -y \
    python3.11 python3.11-venv python3-pip curl \
    && rm -rf /var/lib/apt/lists/*

# uv, and any Python it downloads, go outside /root so that a non-root user can run them
ENV UV_PYTHON_INSTALL_DIR=/opt/uv/python
RUN curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh

WORKDIR /app
# README.md is package metadata that pyproject.toml names
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-install-project --no-cache

COPY src/ ./src/
RUN uv sync --frozen --no-cache

# bot.service provides a FastAPI wrapper around ML bots for Kubernetes orchestration
# It exposes /health on port 8080 for liveness/readiness probes
ENV GAME_SERVER_HTTP_URL="http://backend-service:4000"
ENV GAME_SERVER_WS_URL="ws://backend-service:4000/ws"

# At run time uv only starts the environment built above. Its cache goes to /tmp,
# the one writable path under Kubernetes.
ENV UV_NO_SYNC=1
ENV UV_CACHE_DIR=/tmp/uv-cache

# Numeric, so that Kubernetes can tell it is not root
USER 10001:10001

CMD ["uv", "run", "python", "-m", "bot.service"]
