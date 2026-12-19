# Blender MCP server image for ToolHive

A container image of the [Blender Lab MCP server](https://projects.blender.org/lab/blender_mcp), version `v1.0.3`, for running under [ToolHive](https://github.com/stacklok/toolhive). The project publishes no image of its own.

The server lets an MCP client inspect and drive a running Blender: summaries of the open file and its objects, screenshots, jumping to editors and objects, the Python API and user manual as searchable docs, and running Python code inside Blender.

The image installs the server from projects.blender.org at the tag. The `blender-mcp` package on PyPI is a different project with the same name, so don't swap it in.

## How it connects

```
MCP client ──HTTP──> ToolHive proxy ──stdio──> container (blender-mcp) ──TCP 9876──> Blender add-on on the host
```

The server is only a bridge. The Blender MCP add-on, running inside your Blender, listens on a TCP socket (default `localhost:9876`), and the server sends it commands there. The image sets `BLENDER_MCP_HOST=host.docker.internal` and `BLENDER_MCP_PORT=9876` so the container reaches the add-on on the host.

## Set up Blender

1. In Blender, add the Blender Lab [extensions repository](https://docs.blender.org/manual/en/latest/editors/preferences/extensions.html#repositories) `https://lab.blender.org/`, then install and enable the MCP add-on. (The add-on is also attached to the release as `mcp-1.0.3.zip`.)
2. Start the add-on's server from Blender. It listens on `localhost:9876`.

On Docker Desktop, `host.docker.internal` reaches the host's loopback, so the add-on's default `localhost` works. If the server reports "connection refused", set the add-on's host to `0.0.0.0` in its preferences and allow Blender through the firewall.

## Build

From this directory:

```
docker build -t blender-mcp-lab:1.0.3 .
```

To build another release, pass its tag:

```
docker build --build-arg BLMCP_REF=v1.0.4 -t blender-mcp-lab:1.0.4 .
```

## Run in ToolHive

```
thv run --name blender-lab --transport stdio --isolate-network=false --proxy-port 39159 blender-mcp-lab:1.0.3
```

`--proxy-port 39159` serves the MCP endpoint at `http://127.0.0.1:39159/mcp`, instead of a port ToolHive picks. If another program already holds the port, the run fails; pick another port or leave the flag out to let ToolHive choose one.

The other two flags are needed:

- `--transport stdio`: the server speaks MCP over stdio. Without the flag ToolHive treats a custom image as `streamable-http`, waits for an HTTP server that never starts, and the container exits and restarts in a loop (the readiness check reports `HTTP 502`).
- `--isolate-network=false`: with isolation on, the container sits on an internal network whose only way out is an HTTP egress proxy. The connection to the add-on is a plain TCP socket, which can't go through that proxy, so every tool fails. `--allow-docker-gateway` doesn't help, since it only changes the proxy's rules.

Check that it's running:

```
thv list
```

Clients registered with `thv client setup` pick the server up. Others take `http://127.0.0.1:39159/mcp`.

To stop or remove it:

```
thv stop blender-lab
thv rm blender-lab
```

The `failed to remove lock file` warnings ToolHive prints on Windows are harmless.

## Check that it works

With Blender open and the add-on started, ask the client to call `get_blendfile_summary_path_info`. It answers with `"status": "ok"` and the path of the open file (empty for an unsaved file).

## Caveats

- **The network is not isolated.** `--isolate-network=false` lets the container reach anything the host can, not just Blender.
- **`execute_blender_code` runs any Python in your Blender session**, with Blender's access to your files. Review what the client asks to run.
- **The endpoint has no authentication.** ToolHive binds it to `127.0.0.1`, so only programs on this machine can reach it.
- **The image has no Blender in it.** The `*_for_cli` tools and the render-to-path tools start a `blender` executable of their own (`BLENDER_PATH`) and may fail. The tools that go through the add-on work.
