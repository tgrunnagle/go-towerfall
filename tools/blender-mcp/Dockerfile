# Blender Lab MCP server (https://projects.blender.org/lab/blender_mcp), v1.0.3
# Note: NOT the PyPI "blender-mcp" package, which is a different project.
FROM python:3.12-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends git \
 && rm -rf /var/lib/apt/lists/*

ARG BLMCP_REF=v1.0.3
RUN pip install --no-cache-dir \
    "git+https://projects.blender.org/lab/blender_mcp.git@${BLMCP_REF}#subdirectory=mcp"

# The server connects to the Blender add-on's socket bridge running on the host.
ENV BLENDER_MCP_HOST=host.docker.internal \
    BLENDER_MCP_PORT=9876

RUN useradd -m app
USER app

ENTRYPOINT ["blender-mcp"]
