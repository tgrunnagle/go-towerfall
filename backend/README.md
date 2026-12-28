# backend - Go Game Server

An authoritative game server for a Towerfall-inspired arena combat game. Handles real-time physics simulation, WebSocket communication, and HTTP APIs for game management and ML bot integration.

For detailed architecture information, see the backend topic files in [docs/architecture/](../docs/architecture/README.md#backend).

## Quick Start

### Prerequisites

- Go 1.27+
- Task (task runner)

`task be:lint` builds its own pinned golangci-lint, so there is nothing to install for linting. The first run is slow.

### Installation

```bash
task be:tidy
task be:build
```

### Running the Server

```bash
task be:run
```

The server starts on port 4000 with:
- WebSocket endpoint: `ws://localhost:4000/ws`
- HTTP API: `http://localhost:4000/api/`

### Running Tests

```bash
# Run all unit tests
task be:test

# Run tests in short mode (faster)
task be:test:short
```

### Running Checks

```bash
# Run all checks (build, vet, test)
task be:check

# Individual checks
task be:lint        # Linting with golangci-lint
task be:format      # Format code with go fmt
task be:vet         # Static analysis with go vet
```

## API Endpoints

| Endpoint | Method | Purpose |
|----------|--------|---------|
| `/ws` | GET | WebSocket upgrade |
| `/api/maps` | GET | List available maps |
| `/api/items` | GET | List the kinds of items that can drop |
| `/api/botModels` | GET | List the models that neural network bots can play (ID and generation) |
| `/api/createGame` | POST | Create new game room |
| `/api/joinGame` | POST | Join existing room |
| `/api/rooms/{id}/state` | GET | Get current game state |
| `/api/rooms/{id}/reset` | POST | Reset game (training) |
| `/api/rooms/{id}/stats` | GET | Get kill/death stats |
| `/api/rooms/{id}/players/{pid}/action` | POST | Submit bot actions |
| `/api/rooms/{id}/bots` | GET | List the room's bots, for any player or spectator of it |
| `/api/rooms/{id}/bots` | POST | Add a bot (game master only) |
| `/api/rooms/{id}/bots/{botId}` | DELETE | Remove a bot of the room (game master only); a bot of another room is not found |
| `/api/training/sessions` | GET | List training sessions |
| `/api/training/step` | POST | Step many stepped rooms in one request (only with `TRAINING_STEP_API_ENABLED=true`) |
| `/internal/rooms` | GET | Tell another backend pod whether this one holds a room (only with `BACKEND_PEERS_HOST`) |
| `/internal/roomDirectory` | GET | Give another backend pod the rooms this one holds and what it knows of the rooms of others (on port 4002 only, and only with `BACKEND_PEERS_HOST`) |

## Environment Variables

| Variable | Default | Purpose |
|----------|---------|---------|
| `TRAINING_STEP_API_ENABLED` | unset (off) | Set to `true` to allow stepped rooms (`stepped: true` on `/api/createGame`) and register `POST /api/training/step`. It also allows training rooms with a `tickMultiplier` above 1, and turns off the limit of 50 rooms. The limits of 256 stepped rooms and of 16 players and spectators in a room always apply. `createGame` is unauthenticated, so with the flag on anyone who can reach the port can create any number of rooms and step them; never set it on a publicly routed backend. See [docs/architecture/backend/training-step.md](../docs/architecture/backend/training-step.md#training-step-api). |
| `DEV_MODE` | unset (off) | Not read yet. `docker-compose.yaml` sets it from `task compose DEV_MODE=...` (default `false`). |
| `BOT_SERVICE_URL` | `http://localhost:8080` | Bot Service the bot and model endpoints forward to |
| `BACKEND_PEERS_HOST` | unset (off) | DNS name that resolves to the address of every backend pod, this one included, each serving on port 4000. With it, a request for a room that another pod holds is passed on to that pod, so a game can be joined and played through any of them. The server then also listens on port 4002, where the pods copy from each other which pod owns which rooms. That port gives out every room code without authentication, so only the pods may reach it. See [docs/architecture/backend/concurrency.md](../docs/architecture/backend/concurrency.md#several-pods). |
| `RATE_LIMIT_PROXY_HOPS` | unset (off) | Turns on the limits of how often one client (an IPv4 address or an IPv6 /64 network) creates games, joins games and causes denied access events, and of how many games it has open. The value says how to find the client: how many proxies between the internet and the server add the address they were called from to `X-Forwarded-For`. To count them, follow a request from the internet and count each proxy that adds an entry: not one that passes the header on as it is. `0` means that clients connect directly. Any value but `0` to `5` stops the server at the start. The server cannot detect a wrong count: with too few hops all players share the limits of a proxy, and with too many a client can choose its own address and has no limits. Set it before turning on SIEM events for a public server. See [docs/architecture/backend/siem-and-limits.md](../docs/architecture/backend/siem-and-limits.md#client-limits). |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | unset (off) | Base URL of an OTLP/HTTP receiver that gets the server's SIEM events, such as `http://localhost:4318`; the server posts them to `<base>/v1/logs`. Must be an absolute `http` or `https` URL; with an invalid value the server logs an error, without the value, and sends nothing. `OTEL_EXPORTER_OTLP_LOGS_ENDPOINT` has no effect. See [docs/architecture/backend/siem-and-limits.md](../docs/architecture/backend/siem-and-limits.md#siem-events). |
