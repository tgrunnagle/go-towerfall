# Kubernetes Deployment for go-towerfall

This directory contains Kubernetes manifests for deploying the go-towerfall application (frontend, backend, and bot2) to a local kind cluster, optionally with a Cloudflare Tunnel for internet exposure.

## Prerequisites

### Required Tools

- Docker: on Windows, Docker Desktop with the WSL2 backend; on macOS, Docker Desktop, OrbStack or Colima; on Linux, Docker Engine
- kubectl
- kind (Kubernetes in Docker) - install via `task k8s:install-kind`
- [Git LFS](https://git-lfs.com), with the LFS objects fetched (`git lfs pull`): the bot2 image contains the shipped models, and its build fails on an LFS pointer
- Cloudflare account with a configured tunnel (only for external access)
- bash, which runs `install.sh` (the k8s tasks run it too): the bash of macOS (3.2) or Linux, or on Windows the one [Git for Windows](https://gitforwindows.org) installs. It needs no other tool

### Environment Variables

| Variable | Description | Example |
|----------|-------------|---------|
| `CF_TUNNEL_ID` | Cloudflare tunnel ID (tunnel only) | `abc123-...` |
| `CF_ACCOUNT_TAG` | Cloudflare account tag (tunnel only) | `abc123...` |
| `CF_TUNNEL_SECRET` | Tunnel secret, base64 (tunnel only) | `secret...` |
| `API_DOMAIN` | Domain for backend API (tunnel only) | `api.example.com` |
| `FRONTEND_DOMAIN` | Domain for frontend (tunnel only) | `game.example.com` |
| `IMAGE_REGISTRY` | Container registry prefix (default `towerfall`) | `ghcr.io/user` or `towerfall` |
| `IMAGE_TAG` | Image tag (default `latest`; set by the tasks) | `towerfall-my-worktree` |
| `BACKEND_IMAGE` | Full backend image reference (default `${IMAGE_REGISTRY}/backend:${IMAGE_TAG}`) | `ghcr.io/owner/repo/backend@sha256:...` |
| `FRONTEND_IMAGE` | Full frontend image reference (default `${IMAGE_REGISTRY}/frontend:${IMAGE_TAG}`) | `ghcr.io/owner/repo/frontend@sha256:...` |
| `BOT2_IMAGE` | Full bot2 image reference (default `${IMAGE_REGISTRY}/bot2:${IMAGE_TAG}`) | `ghcr.io/owner/repo/bot2@sha256:...` |
| `K8S_CONTEXT` | kubectl context to apply to (default: current; set by the tasks) | `kind-towerfall-my-worktree` |
| `K8S_TUNNEL` | `true` to deploy the Cloudflare tunnel (default `true`; set by the tasks) | `false` |
| `K8S_BOT2` | `true` (default) or `false`; any other value is an error. With `false`, bot2 is not rendered and `--apply` deletes any existing bot2 Deployment and Service. Adding a bot to a game then gets 503 | `false` |
| `BACKEND_REPLICAS` | Number of backend pods (default `1`); anything but a whole number of at least 1 is an error. With more than one, a game can be joined and played through any pod (see [Several Pods](../docs/architecture/backend/concurrency.md#several-pods)). Each game still lives in the memory of one pod and ends with it. Lowering the number ends the games of the removed pods | `2` |
| `SIEM_OTLP_ENDPOINT` | Base URL of an OTLP/HTTP receiver in the cluster that the backend sends its [SIEM events](../docs/architecture/backend/siem-and-limits.md#siem-events) to: `http://` or `https://`, a lowercase host, and an optional port and path, with no user name or password. It becomes `OTEL_EXPORTER_OTLP_ENDPOINT` on the backend. Unset (default), the backend sends none. Changing it restarts the backend, which ends the games in progress. Only the scripts in this directory read it: production is deployed from a private infrastructure repository, which would have to set `OTEL_EXPORTER_OTLP_ENDPOINT` on the backend itself. Before setting it on a public backend, turn on its [client limits](#client-limits), since anyone can cause events. In tunnel mode they are on | `http://collector.example.svc:4318` |

## Quick Start Using Task Commands

The Task commands manage a local kind cluster. Several checkouts (git worktrees, coding agents) can each run their own cluster side by side:

| Mode | Cluster | Image tags | kubectl current context | Cloudflare tunnel |
|------|---------|------------|-------------------------|-------------------|
| Default | `towerfall-<checkout dir>-<path hash>`, or `towerfall-<name>` with `DEPLOY_NAME=...` | `:<cluster name>` | left unchanged (tasks pass `--context`) | off |
| `FIXED=true` | `towerfall` (shared) | `:latest` | switched to `kind-towerfall` | on (needs `k8s/.env`) |

Pass `TUNNEL=true` or `TUNNEL=false` to override the tunnel choice. Only one cluster should run a given tunnel: Cloudflare spreads traffic across every connector, so two clusters on the same tunnel would split it.

```bash
# Create this checkout's cluster, build and load images, and deploy (no tunnel, no .env needed)
task k8s:cluster-setup

# Reach the game: forwards a free local port (or FORWARD_PORT=...) to the frontend, which
# also proxies the backend's /api/ and /ws. Open the printed localhost address.
task k8s:port-forward

task k8s:status
task k8s:logs
task k8s:build-load        # rebuild and redeploy after code changes
task k8s:cluster-destroy   # delete the cluster and its image tags
```

The checkout records the cluster it created in `.k8s-deployment.env` (gitignored), so later tasks target that cluster without repeating `DEPLOY_NAME`. Pass `DEPLOY_NAME=...` or `FIXED=true` to target a different one.

For the shared cluster with the Cloudflare tunnel:

```bash
cd k8s && cp .env.example .env   # then fill in your Cloudflare tunnel credentials
task k8s:cluster-setup FIXED=true
```

### Upgrading from the old tasks

The `k8s:*` tasks used to always target the `towerfall` cluster with `:latest` images and the tunnel, and they switched kubectl's current context. They now default to a per-checkout cluster without the tunnel. To keep working with an existing `towerfall` cluster, pass `FIXED=true` to every task (for example `task k8s:build-load FIXED=true`). Otherwise, destroy the old cluster once with `task k8s:cluster-destroy FIXED=true` and start fresh.

The manual steps, Kind Cluster Management, and Troubleshooting sections below use the fixed `towerfall` cluster and `:latest` tags. For this checkout's cluster, use the task commands above, or substitute its name (`K8S_CLUSTER` in `.k8s-deployment.env`) for `towerfall`. Use `--context kind-<cluster>` on `kubectl`, and use the cluster name as the image tag.

---

## Manual Deployment (Advanced)

This section covers deploying to a local kind cluster step by step for development and testing.

### 1. Install Prerequisites

```bash
# Install kind via task (requires Go)
task k8s:install-kind

# Or install kubectl if not already installed
# Windows: winget install Kubernetes.kubectl
# Mac: brew install kubectl
# Linux: See https://kubernetes.io/docs/tasks/tools/install-kubectl-linux/
```

### 2. Create Kind Cluster

```bash
# Create a new kind cluster named "towerfall"
kind create cluster --name towerfall

# Verify the cluster is running
kubectl cluster-info --context kind-towerfall

# Set as current context (if not already)
kubectl config use-context kind-towerfall
```

### 3. Build and Load Docker Images

Kind runs its own container registry isolated from your local Docker daemon. Images must be explicitly loaded into the kind cluster after building.

```bash
# Navigate to project root
cd /path/to/go-towerfall

# Build all images
docker build -t towerfall/backend:latest ./backend
docker build -t towerfall/frontend:latest ./frontend
docker build -t towerfall/bot2:latest ./bot2

# Load images into kind cluster
# This copies images from your local Docker daemon into kind's internal registry
kind load docker-image towerfall/backend:latest --name towerfall
kind load docker-image towerfall/frontend:latest --name towerfall
kind load docker-image towerfall/bot2:latest --name towerfall

# Verify images are loaded
docker exec -it towerfall-control-plane crictl images | grep towerfall
```

**Important notes about kind image loading:**

| Consideration | Details |
|---------------|---------|
| **Images must be reloaded after rebuild** | After `docker build`, always run `kind load` again |
| **Image tags must match** | Use the same tag in `docker build`, `kind load`, and deployment manifests |
| **imagePullPolicy** | Deployments use `IfNotPresent` to prefer local images over pulling |
| **Large images take time** | The bot2 image (1.5 GB, most of it PyTorch) takes longest to load |
| **Cluster name matters** | Use `--name towerfall` to target the correct cluster |

**Quick reload script** (after code changes):
```bash
# One-liner to rebuild and reload a single service
docker build -t towerfall/backend:latest ./backend && kind load docker-image towerfall/backend:latest --name towerfall

# Rebuild all and reload
for svc in backend frontend bot2; do
  docker build -t towerfall/$svc:latest ./$svc && kind load docker-image towerfall/$svc:latest --name towerfall
done
```

### 4. Configure Environment (tunnel only)

Only needed for the Cloudflare tunnel. For local testing, skip this step and deploy with `K8S_TUNNEL=false` in step 5. Placeholder values would deploy cloudflared with fake credentials and point the frontend at a placeholder domain.

```bash
cd k8s

# Copy example environment file
cp .env.example .env

# Edit .env with your Cloudflare tunnel values
```

### 5. Deploy to Cluster

```bash
# Local testing, without the Cloudflare tunnel (no .env needed)
K8S_TUNNEL=false ./install.sh --apply

# With the tunnel (requires .env from step 4)
./install.sh --apply
```

On Windows, run these in Git Bash.

### 6. Verify Deployment

```bash
# Check all pods are running
kubectl get pods -n towerfall

# Check services
kubectl get services -n towerfall

# Watch pod status
kubectl get pods -n towerfall -w
```

### 7. Access Services Locally

For local development without Cloudflare (`K8S_TUNNEL=false`), forward the frontend. Its nginx proxies `/api/` and `/ws` to the backend, so one port is enough:

```bash
# ":4001" lets kubectl pick a free local port; it prints the one it chose
kubectl port-forward -n towerfall svc/frontend-service :4001
```

Then open the printed `http://localhost:<port>`. The backend API is at `http://localhost:<port>/api/maps`.

## Kind Cluster Management

These commands assume the fixed `towerfall` cluster. For this checkout's cluster, prefer `task k8s:build-load`, `task k8s:status`, `task k8s:logs`, and `task k8s:cluster-destroy`, or substitute the cluster name and `--context kind-<cluster>` as described under Upgrading from the old tasks.

### Common Commands

```bash
# List clusters
kind get clusters

# Delete cluster
kind delete cluster --name towerfall

# Get cluster info
kubectl cluster-info --context kind-towerfall

# View nodes
kubectl get nodes
```

### Rebuilding and Redeploying

After code changes:

```bash
# Rebuild specific service
docker build -t towerfall/backend:latest ./backend
kind load docker-image towerfall/backend:latest --name towerfall
kubectl rollout restart deployment/backend -n towerfall

# Rebuild all services
docker build -t towerfall/backend:latest ./backend
docker build -t towerfall/frontend:latest ./frontend
docker build -t towerfall/bot2:latest ./bot2
kind load docker-image towerfall/backend:latest --name towerfall
kind load docker-image towerfall/frontend:latest --name towerfall
kind load docker-image towerfall/bot2:latest --name towerfall
kubectl rollout restart -n towerfall deployment/backend deployment/frontend deployment/bot2
```

### Viewing Logs

```bash
# View backend logs
kubectl logs -n towerfall deployment/backend

# Follow logs in real-time
kubectl logs -n towerfall deployment/backend -f

# View logs from all pods of a deployment
kubectl logs -n towerfall -l app=backend --all-containers
```

## Windows/WSL Setup

For Windows users who prefer WSL:

```bash
# 1. Install WSL2 (from PowerShell as Admin)
wsl --install

# 2. Install Docker Desktop and enable WSL2 backend

# 3. Inside WSL, install kind (alternative to task)
curl -Lo ./kind https://kind.sigs.k8s.io/dl/v0.20.0/kind-linux-amd64
chmod +x ./kind
sudo mv ./kind /usr/local/bin/kind

# 4. Install kubectl
curl -LO "https://dl.k8s.io/release/$(curl -L -s https://dl.k8s.io/release/stable.txt)/bin/linux/amd64/kubectl"
chmod +x kubectl
sudo mv kubectl /usr/local/bin/

# 5. Create and use cluster
kind create cluster --name towerfall
kubectl cluster-info --context kind-towerfall
```

## Deployment with Cloudflare Tunnel

To reach a kind deployment from the internet via Cloudflare:

### 1. Create Cloudflare Tunnel

1. Log in to Cloudflare Dashboard
2. Go to Zero Trust > Access > Tunnels
3. Create a new tunnel named "towerfall"
4. Copy the tunnel credentials (ID, account tag, secret)

### 2. Configure DNS

Add DNS records pointing to your tunnel:
- `api.yourdomain.com` → Tunnel
- `game.yourdomain.com` → Tunnel

### 3. Update Environment

Edit `.env` with your Cloudflare credentials:

```bash
CF_TUNNEL_ID=your-tunnel-id
CF_ACCOUNT_TAG=your-account-tag
CF_TUNNEL_SECRET=your-tunnel-secret-base64
API_DOMAIN=api.yourdomain.com
FRONTEND_DOMAIN=game.yourdomain.com
IMAGE_REGISTRY=towerfall
```

### 4. Deploy

```bash
./install.sh --apply
```

The cloudflared pods will connect to Cloudflare and route traffic to your services.

## Running the Bot Service from a Release

A release publishes the Bot Service as the image `bot2`, signed and attested like `backend` and `frontend` (see [Releases](../README.md#releases)). Production is deployed from a private infrastructure repository, which these scripts do not reach, so this is what any deployment of the released image has to set. `templates/deployments/bot2.yaml` and `templates/services/bot2.yaml` do all of it, and are the reference.

**Which releases.** Only releases whose `digests.json` has a `bot2` key have the image; the earlier ones, up to at least v0.1.2, have only `backend` and `frontend`. `task release:verify VERSION=X.Y.Z` says when a release has no `bot2`.

**Same release as the backend.** Run the `bot2` image of the release the `backend` image comes from. The Bot Service plays through the backend's API and WebSocket messages, and only images of one release are tested together.

**From a digest to an image reference.** Each value in `digests.json` is the digest of one image, `sha256:...`. The reference is `ghcr.io/<owner>/<repo>/<component>@<digest>`, with the repository in lowercase, for example:

```bash
gh release download vX.Y.Z --repo <owner>/<repo> --pattern digests.json --output - \
  | jq -r 'to_entries[] | "\(.key): ghcr.io/<owner>/<repo>/\(.key)@\(.value)"'
```

With these scripts, pass the three references as `BACKEND_IMAGE`, `FRONTEND_IMAGE`, and `BOT2_IMAGE`:

```bash
K8S_CONTEXT=kind-<cluster> K8S_TUNNEL=false \
  BACKEND_IMAGE=ghcr.io/<owner>/<repo>/backend@sha256:... \
  FRONTEND_IMAGE=ghcr.io/<owner>/<repo>/frontend@sha256:... \
  BOT2_IMAGE=ghcr.io/<owner>/<repo>/bot2@sha256:... \
  ./install.sh --apply
```

A digest names exactly what `task release:verify` checked; a tag such as `:X.Y.Z` can be moved. A cluster can also refuse unsigned images at admission. What a policy has to check:

- **Identity.** Releases after v0.2.0 are signed with the certificate identity `https://github.com/<owner>/<repo>/.github/workflows/release-images.yml@refs/heads/main`; v0.2.0 and earlier with `https://github.com/<owner>/<repo>/.github/workflows/release.yml@refs/heads/main`. The issuer is `https://token.actions.githubusercontent.com` for both.
- **Repository.** For a reusable workflow such as `release-images.yml` the identity names the called workflow, not the repository that called it. `release-images.yml` refuses to run for another repository, but a policy should also require the certificate's GitHub workflow repository extension to be `<owner>/<repo>` where the tool can (Kyverno's `additionalExtensions.githubWorkflowRepository`; `cosign verify --certificate-github-workflow-repository`).
- **Format.** The signatures are Sigstore bundles attached as OCI referrers, with no `.sig` tag, so the tool has to be set to verify bundles (Kyverno's `type: SigstoreBundle`). Check that the tool supports bundle signatures, not only bundle attestations, before relying on it.

**What the deployment needs:**

- **One replica**, with the strategy `Recreate`. Each pod knows only its own bots, and the limits on bots are per pod, so two pods would let a request to remove a bot reach the wrong one and allow twice the bots.
- **A Service inside the cluster** (`ClusterIP`, port 8080) that nothing public is routed to: no tunnel or ingress route, no host port. The Bot Service has no authentication; only the backend calls it, after checking the player's token.
- **`BOT_SERVICE_URL` on the backend**, the Service's address, `http://bot2-service:8080` here. Without a Bot Service there, adding a bot gets 503.
- **`GAME_SERVER_HTTP_URL` and `GAME_SERVER_WS_URL` on bot2**, the backend's Service inside the cluster (`http://backend-service:4000` and `ws://backend-service:4000/ws` here). Bots join games through it like any player.
- **The same security context as here**: user 10001, a read-only root filesystem with an `emptyDir` at `/tmp`, and the resources above ([Architecture](#architecture), [Container Security](#container-security)).

**Limits on bots.** The Bot Service allows at most 4 bots in a room and 50 in all (see [Bot Service](../docs/architecture/bot/bots-and-service.md#bot-service-service)). They are not settings.

**A new model needs a new release.** The shipped models are in the image (`bot2/models/`), so the digest and its signature cover them. A model reaches a cluster only with the next release's `bot2` image; the deployment mounts no models of its own.

**The bots of the difficulties.** `difficulties.yaml` in the registry (`bot2/models/difficulties.yaml` in the image) says which bot plays `easy`, `medium` and `hard`. A cluster that mounts a registry of its own, with `MODEL_REGISTRY_PATH` set to it, puts its `difficulties.yaml` there; without one, the Bot Service uses its built-in map of rule-based bots. With an invalid one, such as one that names a model that is not in the registry, it does not start, and its log says why (see [Bot Service](../docs/architecture/bot/bots-and-service.md#bot-service-service)).

## Troubleshooting

These commands assume the fixed `towerfall` cluster. For this checkout's cluster, add `--context kind-<cluster>` to `kubectl`, and use `--name <cluster>` and the `:<cluster>` image tag with `kind`. `task k8s:status` and `task k8s:logs` already do this.

### Pods in ImagePullBackOff

Images not loaded into kind:
```bash
kind load docker-image towerfall/<service>:latest --name towerfall
```

### Pods in CrashLoopBackOff

Check logs for errors:
```bash
kubectl logs -n towerfall deployment/<service> --previous
kubectl describe pod -n towerfall -l app=<service>
```

### Cloudflared not connecting

1. Check tunnel credentials:
   ```bash
   kubectl get secret cloudflare-tunnel-credentials -n towerfall -o yaml
   ```

2. Check cloudflared logs:
   ```bash
   kubectl logs -n towerfall deployment/cloudflared
   ```

3. Verify tunnel is active in Cloudflare dashboard

### Frontend not loading

1. Verify ConfigMap mounted:
   ```bash
   kubectl describe pod -n towerfall -l app=frontend
   ```

2. Check nginx configuration:
   ```bash
   kubectl exec -n towerfall deployment/frontend -- cat /etc/nginx/conf.d/default.conf
   ```

### Backend health check failing

1. Check backend logs:
   ```bash
   kubectl logs -n towerfall deployment/backend
   ```

2. Test endpoint from within cluster:
   ```bash
   kubectl run -n towerfall curl --rm -it --image=curlimages/curl -- curl http://backend-service:4000/api/maps
   ```

### Kind cluster issues

```bash
# Reset cluster
kind delete cluster --name towerfall
kind create cluster --name towerfall

# Check Docker is running
docker ps

# Verify kind node is healthy
docker exec -it towerfall-control-plane kubectl get nodes
```

## Architecture

```
                    Internet
                        |
                        v
                  Cloudflare
                        |
                        v
              Cloudflare Tunnel
                        |
                        v
    +-------------------------------------------+
    |            Kubernetes Cluster             |
    |                                           |
    |   +---------------+   +---------------+   |
    |   | cloudflared   |   | cloudflared   |   |
    |   | (replica 1)   |   | (replica 2)   |   |
    |   +-------+-------+   +-------+-------+   |
    |           |                   |           |
    |           +-------+   +-------+           |
    |                   |   |                   |
    |                   v   v                   |
    |   +---------------+   +---------------+   |
    |   | backend-svc   |   | frontend-svc  |   |
    |   | :4000         |   | :4001         |   |
    |   +-------+-------+   +-------+-------+   |
    |           |                   |           |
    |           v                   v           |
    |   +---------------+   +---------------+   |
    |   | backend       |   | frontend      |   |
    |   | (replica 1)   |   | (replica 2)   |   |
    |   +---+-------^---+   +---------------+   |
    |       |       |                           |
    |       v       |                           |
    |   +-----------+---+                       |
    |   | backend-peers |                       |
    |   | (headless)    |                       |
    |   +---------------+                       |
    |                                           |
    |     from backend                          |
    |           |                               |
    |           v                               |
    |   +---------------+   +---------------+   |
    |   | bot2-service  +-->| bot2          |   |
    |   | :8080         |   | (1 replica)   |   |
    |   +---------------+   +-------+-------+   |
    |                               |           |
    |                               v           |
    |                        to backend-svc     |
    +-------------------------------------------+
```

The `backend` Deployment has one replica unless `BACKEND_REPLICAS` says otherwise. `backend-peers` is a headless Service: its name resolves to the address of every backend pod, ready or not. A backend pod that gets a request for a room it does not hold asks the pods at these addresses for it and passes the request on to the one that does (`BACKEND_PEERS_HOST`, see [Several Pods](../docs/architecture/backend/concurrency.md#several-pods)).

The pods also copy from each other which pod owns which rooms, so that most requests are asked of the owner alone (see [Room directory](../docs/architecture/backend/concurrency.md#room-directory)). They do so on port 4002 of each pod's address, every 2 s. No Service has that port. Network policies, which these manifests do not have, must allow it between backend pods; without it, the pods still find rooms by asking all.

`bot2` runs the [Bot Service](../docs/architecture/bot/bots-and-service.md#bot-service-service). To add a bot to a game, the backend asks it through `bot2-service` (`BOT_SERVICE_URL`), and the bot then joins the game through `backend-service` like any player. The service has no authentication, since the backend checks the player's token, so the tunnel routes nothing to it. It always has one replica: each pod knows only its own bots, and the limits on bots are per pod. An update stops the old pod before it starts the new one (`Recreate`), which ends the bots in all games; players can add new ones once the new pod is ready.

It requests 100m CPU and 512Mi of memory, and is limited to 1 CPU, all that one Python process can use, and 1Gi.

## Container Security

Every container runs as a non-root user with a read-only root filesystem, no capabilities, and no way to gain privileges. Every pod uses the `RuntimeDefault` seccomp profile and mounts no service account token. `task k8s:lint` (run by CI) fails on a template that leaves one of these out; accept a finding in [.kube-linter.yaml](.kube-linter.yaml) (for every manifest) or with an `ignore-check.kube-linter.io/<check>` annotation in the object's own `metadata.annotations`, not the pod template's (for one object), each with a reason.

| Deployment | User | Writable paths |
|------------|------|----------------|
| `backend` | 10001 | none |
| `frontend` | 101 (`nginx` in the base image) | `/var/cache/nginx`, `/run` |
| `bot2` | 10001 | `/tmp` |
| `cloudflared` | 65532 (`nonroot` in its image) | none |

The manifests set the user as a number even though the images do too. Images released before they named a user would otherwise be refused, and `cloudflared`'s image names its user, which Kubernetes cannot verify is not root.

### Adding a writable path

A process that writes anywhere else fails with "Read-only file system". Mount an `emptyDir` at the directory it writes to, rather than making the root filesystem writable:

```yaml
      containers:
        - name: backend
          volumeMounts:
            - name: tmp
              mountPath: /tmp
      volumes:
        - name: tmp
          emptyDir: {}
```

An `emptyDir` hides what the image has at that path, and its contents are lost when the pod is replaced. If the image must also run under docker compose, where no volume is mounted, make the directory writable for the image's user in its Dockerfile too, as `frontend/Dockerfile` does.

## Training Step API Must Stay Off

Leave `TRAINING_STEP_API_ENABLED` unset on the backend Deployment. It enables stepped rooms and `POST /api/training/step`, which have no authentication beyond the player token that the unauthenticated `POST /api/createGame` hands out: anyone who can reach the backend could create up to 256 stepped rooms and keep the server busy stepping them. It also turns off two protections of the server's CPU: the limit of 50 rooms that are not stepped (503 beyond it), and the refusal of training rooms with a `tickMultiplier` above 1 (400), each of which costs about as much as that many rooms. Only the limit of 16 players and spectators in a room stays. With the Cloudflare tunnel deployed, the public API hostname routes every path to the backend (`templates/tunnel/configmap.yaml`), so enabling it here would expose it to the internet. In-cluster training needs a backend that is not publicly routed first.

## Client Limits

The install scripts set `RATE_LIMIT_PROXY_HOPS` on the backend Deployment, which turns on the [limits per client](../docs/architecture/backend/siem-and-limits.md#client-limits). It follows from the mode, so it is not a setting, and a value in the environment or `.env` has no effect:

| Mode | Value | Why |
|------|-------|-----|
| Tunnel (`K8S_TUNNEL=true`) | `1` | Cloudflare adds the visitor's address to `X-Forwarded-For`, and `cloudflared` adds nothing of its own. The API hostname goes straight to the backend, without nginx |
| Port-forward (`K8S_TUNNEL=false`) | empty (off) | Everyone who uses the port-forward has the same address |

This comes from Cloudflare's documentation and the source of `cloudflared`, not from a test with a live tunnel. Check it on the first public deployment: two people on different networks have separate limits. A further proxy that adds an entry, in front or in between, needs a higher value. Production is deployed from a private infrastructure repository, which has to set the value itself.

## Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| ClusterIP services only | Cloudflared handles external exposure; no need for LoadBalancer/NodePort |
| Backend pods pass requests on to each other | In tunnel mode cloudflared sends the API hostname straight to `backend-service`, without nginx, so only the backend can route a request to the pod that holds its room in every mode |
| `backend` is a Deployment, not a StatefulSet | A StatefulSet, with the pod's number in the room code, would stop the old pod before the new one is ready on every deploy |
| Backend pods find each other through DNS | The Kubernetes API would need a service account token, and no pod mounts one |
| `backend-peers` publishes pods that are not ready | The games of a pod that misses its readiness probe go on, and a new pod can be found before it takes traffic |
| Port 4002 of the backend is in no Service | It lists every room code, and with passwords of 4 characters that would help guessing. The tunnel sends every path of the API hostname to `backend-service`, so whatever is on port 4000 is public. The pods dial each other's addresses, so `backend-peers` does not need the port either |
| Runtime config.js injection | Avoids rebuilding frontend image for URL changes |
| Separate hostnames (api/game) | Clean routing; WebSocket support on api hostname |
| bot2 serves bots on the CPU | Its image has the CPU build of PyTorch, which makes it several gigabytes smaller than one with CUDA. The models are small enough for one CPU to run every bot. Training, which can use a GPU, runs from a checkout |
| bot2 has one replica and the strategy `Recreate` | A pod knows only the bots it runs, so with two pods a request to remove a bot could reach the wrong one, and each would allow the full number of bots |
| 2 cloudflared replicas | High availability for tunnel |
| `${VAR}` templating in plain bash | `install.sh` replaces only its own `${VAR}` placeholders, so nginx's `$uri` etc. survive, and needs no envsubst, so one script runs on Linux, macOS and Windows (Git Bash) |
| Per-checkout clusters by default | Parallel worktrees and coding agents don't collide on cluster names, image tags, kubectl context, or the tunnel |
| .env.example + .env pattern | Provides documentation while keeping secrets out of git |
| kind for local dev | Lightweight, Docker-based Kubernetes for fast iteration |
