# The Bot Service, which runs live bots on the CPU. Training runs from a checkout.
FROM python:3.11.18-slim-trixie

# 3.11.18-slim-trixie, the newest image of 3.11.18, still ships glibc 2.41-12+deb13u5,
# OpenSSL 3.5.9 and shadow 4.17.4-2, with fixable High findings that Grype fails
# integration.yml on. Remove this once the base image ships the fixed packages: when
# Dependabot opens a patch bump of python, drop this step if Grype passes without it.
RUN apt-get update \
    && apt-get install -y --no-install-recommends --only-upgrade \
        libc6 libc-bin libssl3t64 openssl openssl-provider-legacy login.defs passwd \
    && rm -rf /var/lib/apt/lists/*

# The image's own pip, setuptools and wheel, which nothing uses: the service runs in
# the environment uv builds below. They carry findings of their own (setuptools
# vendors old jaraco.context and wheel).
RUN python -m pip uninstall -y pip setuptools wheel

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

# The shipped models, a registry that may list none: then, with no difficulty map or one of
# rule-based bots only, the service offers rule-based bots only. A difficulty map that names a
# model which does not load stops the service from starting. They are stored in Git LFS, and a
# checkout without the LFS objects has small text pointers in their place, which the service
# would leave out with one warning. The build fails
# instead, and also when the registry has no index or its index lists a model without a
# model.zip (a layout change or a rename), with the image's own Python and its standard
# library only. The index lists one model ID per "- <id>" line.
COPY models/ ./models/
RUN python -c "import pathlib, re, sys, zipfile; \
index = pathlib.Path('models/index.yaml'); \
index.is_file() or sys.exit('No shipped registry found: no bot2/models/index.yaml.'); \
listed = re.findall(r'^- *(\S+)', index.read_text(encoding='utf-8'), re.MULTILINE); \
missing = ', '.join(i for i in listed if not pathlib.Path('models/models', i, 'model.zip').is_file()); \
missing and sys.exit(f'The index lists models without a model.zip: {missing}.'); \
models = sorted(pathlib.Path('models/models').glob('*/model.zip')); \
bad = ', '.join(f'bot2/{path.as_posix()}' for path in models if not zipfile.is_zipfile(path)); \
sys.exit(f'Not a zip archive, probably a Git LFS pointer: {bad}. Run git lfs pull and build again.' if bad else 0)"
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
