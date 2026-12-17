# The Bot Service, which runs live bots on the CPU. Training runs from a checkout.
FROM python:3.11.18-slim-trixie

COPY --from=ghcr.io/astral-sh/uv:0.13.17 /uv /usr/local/bin/

WORKDIR /app

# The image's own Python. The packages are compiled now, as the filesystem is read-only under
# Kubernetes.
ENV UV_PYTHON_DOWNLOADS=never
ENV UV_COMPILE_BYTECODE=1

# No default group, so no training or development packages, and the CPU build of torch.
# README.md is package metadata that pyproject.toml names
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-install-project --no-default-groups --group cpu --no-cache

COPY src/ ./src/
RUN uv sync --frozen --no-default-groups --group cpu --no-cache

# The shipped models
COPY models/ ./models/
ENV MODEL_REGISTRY_PATH=/app/models

ENV GAME_SERVER_HTTP_URL="http://backend-service:4000"
ENV GAME_SERVER_WS_URL="ws://backend-service:4000/ws"

# At run time uv only starts the environment built above. Its cache goes to /tmp,
# the one writable path under Kubernetes.
ENV UV_NO_SYNC=1
ENV UV_CACHE_DIR=/tmp/uv-cache

# Numeric, so that Kubernetes can tell it is not root
USER 10001:10001

EXPOSE 8080

CMD ["uv", "run", "python", "-m", "bot.service"]
