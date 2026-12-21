# Local deployment and Kubernetes

Read before running the game locally, or changing `docker-compose.yaml` or `k8s/`. The rules in "Avoid conflicting with other agents" in [CLAUDE.md](../../CLAUDE.md) apply to everything here.

## Docker compose

Always deploy with a dynamic name and ports:

- Use `task compose` (or `task compose DEPLOY_NAME=<name>`). It names the deployment `towerfall-<checkout dir>-<path hash>` (or `towerfall-<name>`), lets Docker pick free host ports, and prints the frontend and backend URLs. Read the ports from that output or from `.compose-deployment.env` (the last deployment; each one is also recorded in `.compose-deployments/<project>.env`); don't assume fixed ones.
- Running `task compose` again with the same name replaces that deployment. A different `DEPLOY_NAME` adds a second deployment from the same checkout and leaves the first running.
- `task compose` builds the bot2 image, which contains the shipped models from Git LFS: run `git lfs pull` first in a clone made without the LFS objects, or the build fails.
- Don't use `task compose FIXED=true` (ports 24000/24001), bare `docker compose up` (ports 4000/4001), or `task be:run` (which also binds 4000) unless the user asks for the fixed ports. Only one checkout can hold them, and taking them can collide with or replace another session's deployment.
- Point clients at the dynamic backend port: bot2 integration tests read `TOWERFALL_SERVER_URL=http://localhost:<port>`; the bot service and game clients read `GAME_SERVER_HTTP_URL=http://localhost:<port>` and `GAME_SERVER_WS_URL=ws://localhost:<port>/ws`.
- Tear down with `task compose:down DEPLOY_NAME=<name>`, or bare `task compose:down`, which removes the deployment this checkout made last (run it again to remove the next one recorded). Use `task compose:ls` to see all deployments, and don't tear down ones this checkout didn't create.

## Kubernetes (kind)

The `k8s:*` tasks follow the same rule as Docker compose. By default they use a kind cluster named after this checkout (`towerfall-<dir>-<path hash>`, or `towerfall-<name>` with `DEPLOY_NAME=...`), tag images with the cluster name, pass `--context` instead of switching kubectl's current context, and skip the Cloudflare tunnel.

- Use `task k8s:cluster-setup`, reach the game with `task k8s:port-forward` (it prints a free local port), and tear down with `task k8s:cluster-destroy`. Later tasks target the cluster recorded in `.k8s-deployment.env`.
- Don't use `FIXED=true` (the shared `towerfall` cluster, `:latest` images, and a context switch) or `TUNNEL=true` unless the user asks. Two clusters on the same tunnel would split its public traffic.
- Pass `--context kind-<cluster>` to any `kubectl` command you run by hand. Don't run `kubectl config use-context`.

## Checking the manifests

- `task k8s:validate` - Render the k8s manifests in both tunnel modes (dummy tunnel values) and without bot2 (port-forward mode, dummy digests), nothing applied, and validate them with kubeconform `-strict`
- `task k8s:lint` - Check the same three renders for unsafe settings (a container that could run as root, escalate privileges, keep a capability, or write to its root filesystem) with kube-linter. Accept a finding in `k8s/.kube-linter.yaml` (for every manifest) or with an `ignore-check.kube-linter.io/<check>` annotation in the object's own `metadata.annotations`, not the pod template's (for one object), each naming one check and giving a reason
