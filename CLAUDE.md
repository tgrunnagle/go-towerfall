# bot2/ Project Guidance (python)

## Coding practices

1. Use native python typing (e.g. prefer `list` to `typing.List`, `str | None` to `typing.Optional[str]`).
2. Python module imports should use the `bot` package name, e.g. `from bot.models import GameState`.
3. Use Pydantic v2 patterns: `model_config = ConfigDict(...)`, `Field(alias="...")`, and `model_validate()`.
4. When not using a `task`, always use `uv` to execute python operations, e.g. `uv run python`, `uv run pytest`, `uv add httpx`.
5. Security lint is on: ruff runs the `S` (flake8-bandit) rules (see `pyproject.toml`). A suppression names one rule and gives a reason, e.g. `# noqa: S603  argv is fixed, no shell`.

## Task commands

Prefer using `task` commands for linting, typechecking, and testing (see `Taskfile.yml`):

- `task bot2:install` - Install dependencies with uv
- `task bot2:lint` - Run ruff linting
- `task bot2:lint:fix` - Auto-fix lint issues
- `task bot2:format` - Format code with ruff
- `task bot2:typecheck` - Run type checking with ty
- `task bot2:test` - Run tests (excluding slow)
- `task bot2:test:unit` - Run unit tests only (excluding slow)
- `task bot2:test:unit:cover` - Run unit tests (excluding slow) with coverage; writes a per-package table to `bot2/coverage.md`
- `task bot2:test:unit:slow` - Run only the slow unit tests (SB3 learning tests; run daily in CI, not on PRs)
- `task bot2:test:integration` - Run integration tests (requires server)
- `task bot2:test:integration:slow` - Run only the slow integration tests (requires server; run daily in CI)
- `task bot2:test:all` - Run all tests including slow
- `task bot2:check` - Run all checks (lint, format, typecheck, test)
- `task bot2:audit` - Audit locked dependencies for known vulnerabilities with pip-audit
- `task bot2:lock:check` - Check that `uv.lock` matches `pyproject.toml` (every other `bot2:*` task runs `uv sync`, which would rewrite it)

## Testing guidelines

1. Place unit tests in `tests/unit/`, integration tests in `tests/integration/`.
2. Use `pytest.mark.slow` for long-running tests.
3. Tests use `asyncio_mode = "auto"` - async test functions work automatically.
4. Use class-based test organization (e.g., `class TestPointModel:`).

---

# backend/ Project Guidance (Go)

## Coding practices

1. Follow standard Go conventions: use `gofmt` formatting, meaningful variable names, and idiomatic Go patterns.
2. Prefer returning errors over panicking; use `error` as the last return value.
3. Use table-driven tests for comprehensive test coverage.
4. Keep packages small and focused; avoid circular dependencies.
5. Use interfaces for abstraction, define them where they are used (not where implemented).
6. Prefer composition over inheritance; embed structs and interfaces appropriately.
7. Security lint is on: golangci-lint v2 runs `gosec` (see `.golangci.yml`). A suppression names one rule and gives a reason, e.g. `//nolint:gosec // G404: gameplay randomness, not security-sensitive`.

## Task commands

Prefer using `task` commands for building, testing, and validation (see `Taskfile.yml`):

- `task be:build` - Build the backend application
- `task be:test` - Run all unit tests with verbose output
- `task be:test:short` - Run tests in short mode (faster)
- `task be:test:cover` - Run all unit tests with coverage; writes a per-package table to `backend/coverage.md`
- `task be:test:race` - Run all unit tests with the race detector (needs cgo and a C compiler)
- `task be:lint` - Run linting with golangci-lint; while another run (e.g. from another worktree) holds golangci-lint's machine-wide lock, it waits instead of failing
- `task be:format` - Format code with `go fmt`
- `task be:vet` - Run `go vet` for static analysis
- `task be:tidy` - Tidy Go module dependencies
- `task be:tidy:check` - Check that `go.mod` and `go.sum` are tidy (`go mod tidy -diff`)
- `task be:check` - Run all checks (build, vet, test)
- `task be:vuln` - Check for known vulnerabilities in code the backend calls with govulncheck
- `task be:run` - Run the backend application

## Testing guidelines

1. Place tests in the same package as the code being tested (e.g., `foo_test.go` alongside `foo.go`).
2. Use `t.Helper()` in test helper functions for better error reporting.
3. Use `t.Parallel()` for tests that can run concurrently.
4. Name test functions descriptively: `TestFunctionName_Scenario_ExpectedBehavior`.

## Error handling

1. Wrap errors with context using `fmt.Errorf("context: %w", err)`.
2. Check errors immediately after the call that may return them.
3. Use sentinel errors (e.g., `var ErrNotFound = errors.New("not found")`) for expected error conditions.

---

## Local resources and deployment

Several coding agents (git worktrees, other Claude sessions) often run on this machine at once and share its Docker daemon, ports, kind clusters, and temp space.

### Avoid conflicting with other agents

Don't create resources that another agent could also claim. That includes a fixed host port, a fixed container, compose project, network, volume, or image tag, or a fixed kind cluster name.

- Prefer resources named after this checkout and host ports picked dynamically (port 0, or let Docker choose), and read the actual port back rather than assuming it.
- If a fixed name or port is unavoidable, check that it is free first, and ask the user before taking one another agent may be using.
- If a port or name is already taken, don't stop, remove, or replace the resource holding it unless this session created it. Report what holds it and ask the user.
- Clean up what you start (containers, servers, background processes) when you are done, and only what you started.

### Docker compose

Always deploy with a dynamic name and ports:

- Use `task compose` (or `task compose DEPLOY_NAME=<name>`). It names the deployment `towerfall-<checkout dir>-<path hash>` (or `towerfall-<name>`), lets Docker pick free host ports, and prints the frontend and backend URLs. Read the ports from that output or from `.compose-deployment.env` (the last deployment; each one is also recorded in `.compose-deployments/<project>.env`); don't assume fixed ones.
- Running `task compose` again with the same name replaces that deployment. A different `DEPLOY_NAME` adds a second deployment from the same checkout and leaves the first running.
- `task compose` builds the bot2 image, which contains the shipped models from Git LFS: run `git lfs pull` first in a clone made without the LFS objects, or the build fails.
- Don't use `task compose FIXED=true` (ports 24000/24001), bare `docker compose up` (ports 4000/4001), or `task be:run` (which also binds 4000) unless the user asks for the fixed ports. Only one checkout can hold them, and taking them can collide with or replace another session's deployment.
- Point clients at the dynamic backend port: bot2 integration tests read `TOWERFALL_SERVER_URL=http://localhost:<port>`; the bot service and game clients read `GAME_SERVER_HTTP_URL=http://localhost:<port>` and `GAME_SERVER_WS_URL=ws://localhost:<port>/ws`.
- Tear down with `task compose:down DEPLOY_NAME=<name>`, or bare `task compose:down`, which removes the deployment this checkout made last (run it again to remove the next one recorded). Use `task compose:ls` to see all deployments, and don't tear down ones this checkout didn't create.

### Kubernetes (kind)

The `k8s:*` tasks follow the same rule. By default they use a kind cluster named after this checkout (`towerfall-<dir>-<path hash>`, or `towerfall-<name>` with `DEPLOY_NAME=...`), tag images with the cluster name, pass `--context` instead of switching kubectl's current context, and skip the Cloudflare tunnel.

- Use `task k8s:cluster-setup`, reach the game with `task k8s:port-forward` (it prints a free local port), and tear down with `task k8s:cluster-destroy`. Later tasks target the cluster recorded in `.k8s-deployment.env`.
- Don't use `FIXED=true` (the shared `towerfall` cluster, `:latest` images, and a context switch) or `TUNNEL=true` unless the user asks. Two clusters on the same tunnel would split its public traffic.
- Pass `--context kind-<cluster>` to any `kubectl` command you run by hand. Don't run `kubectl config use-context`.

---

## Cross-platform development

The repository is developed on macOS (Apple Silicon) and Windows, and CI runs on Linux; every change must keep working on all three.

- Put commands in `Taskfile.yml` tasks: Task runs them in its own POSIX shell on every OS. A script that is too long for a task is a bash script (`#!/bin/bash`, LF line endings, executable) that runs on the bash 3.2 macOS ships: no associative arrays, `mapfile`, `${var,,}` or `${var^^}`. A task runs it as `"{{.BASH}}" script.sh`, never bare `bash`: on Windows that is Git for Windows' bash, while the first `bash` on `PATH` outside Git Bash is often WSL's launcher, which runs Linux and drops variables set inline. No PowerShell, `.bat`/`.cmd`, or `platforms:` split for one OS.
- Call only tools that macOS, Linux and Git Bash all have, with flags that BSD and GNU share: `command -v`, not `which`; no `sed -i` (its argument differs), `readlink -f`, `date -d`, or `base64 -d` (use `jq @base64d`); `sha256sum` falls back to `shasum -a 256`. A native tool on Windows can end its output with CRLF: strip it with `tr -d '\r'` where a value is compared.
- bot2: torch comes from the CUDA index on Linux and Windows and from PyPI on macOS (`[tool.uv.sources]` in `bot2/pyproject.toml`). Intel Macs are not supported outside Docker.
- `dev-platforms.yml` checks this weekly on macOS and Windows; run it from the Actions tab (`gh workflow run dev-platforms.yml --ref <branch>`) after changing tasks, scripts, or `bot2/pyproject.toml`.

## Public repository

This repository is public. Never commit account IDs, ARNs, AWS profile names, hostnames, IPs, instance IDs, or emails, and redact them in PR text.

---

## Architecture docs

[`docs/architecture/README.md`](docs/architecture/README.md) indexes how the backend, bot2 and the frontend work: a paragraph per component, a "where to look" table from a task to its topic file and code, and a glossary. Read the matching topic file before changing a component. A change that alters behaviour a topic file describes updates that file in the same change, within its size cap (split a file that would pass it into two topic files and list both in the index). Link code by file and name the symbol; never use a `#L<n>` line anchor. Run `task docs:check` after changing docs.

---

## Other task commands

- `task fe:build` - `npm ci`, a syntax check of the game client in `frontend/public/`, and `CI=true npm run build` (lint warnings fail). The build rewrites `frontend/public/config.js` unless `frontend/.env` sets the backend URLs and leaves `DEV_MODE` off; don't commit that change.
- `task fe:audit` - Audit the shipped npm packages (`dependencies`, not `devDependencies`) for known vulnerabilities with `npm audit`; fails on high or critical, and when the registry cannot be reached. Needs no `npm ci`
- `task fe:test:unit` - Run the game client's unit tests (`frontend/tests/`, outside `frontend/public/` so they are not shipped) with Node's built-in test runner; needs no `npm ci`
- `task fe:test:e2e` - Run the browser tests (`test/e2e/`, Playwright with headless Chromium) against the deployment that `task compose` made from this checkout; fails if there is none or it does not respond. Installs the test package and the browser itself
- `task fe:image` - Build `frontend/Dockerfile` without keeping the image
- `task k8s:validate` - Render the k8s manifests in both tunnel modes (dummy tunnel values) and without bot2 (port-forward mode, dummy digests), nothing applied, and validate them with kubeconform `-strict`
- `task k8s:lint` - Check the same three renders for unsafe settings (a container that could run as root, escalate privileges, keep a capability, or write to its root filesystem) with kube-linter. Accept a finding in `k8s/.kube-linter.yaml` (for every manifest) or with an `ignore-check.kube-linter.io/<check>` annotation in the object's own `metadata.annotations`, not the pod template's (for one object), each naming one check and giving a reason
- `task workflows:lint` - Lint `.github/workflows/` with actionlint
- `task docs:check` - Check the markdown (`docs/check.sh`): every relative link in the repository's markdown files resolves to a file or directory (anchors are not checked), no link has a `#L<n>` line anchor, and each architecture topic file (`docs/architecture/<component>/*.md`) is at most 25 KB, starts with its header (**Covers**, **Code**, **Related**) and is listed in `docs/architecture/README.md`
- `task release:verify VERSION=X.Y.Z` - Check a release (pre-release versions such as `0.1.0-rc1` too): its `backend` and `frontend` images, and its `bot2` image when its `digests.json` names one (releases before `bot2` was released have none, which it says): for each digest, the cosign signature and the provenance and SBOM attestations, from `release-images.yml` on `main` (`release.yml` for v0.2.0 and earlier, a fixed list in the task) at the commit the tag names; for releases after v0.2.0, also the tag's gitsign signature and its tag name, and the attestation of `digests.json` and each SBOM, matched by name, all from `release.yml` on `main` (needs `gh`, cosign v3, and `jq`, plus `git` and gitsign 0.16.0 or later for those releases)

---

## CI

GitHub Actions runs these workflows from `.github/workflows/`. Except for `ci.yml`, `image-scan.yml`, `pr-title.yml`, `release.yml`, and `release-images.yml`, each runs through the same `task` commands listed above:

- `ci.yml` is the only workflow that PRs trigger for the component workflows (`backend.yml`, `bot2.yml`, `frontend.yml`, `frontend-e2e.yml`, `integration.yml`, `k8s.yml`, `workflows.yml`). It runs on every PR, whatever paths change: its `changes` job picks the component workflows the changed files call for, one job per component calls the workflow (`workflow_call`), and `gate` reports one result for all of them. A change to `Taskfile.yml` or `ci.yml` picks every component, and a change to a component's own workflow file picks that component.
- `gate` passes when `changes` succeeded, every picked workflow succeeded, and every other one was skipped. A picked workflow may be skipped only on a draft, and only if `SKIPPED_ON_DRAFTS` in `ci.yml` lists it (`frontend-e2e` and `integration`, whose only jobs skip on drafts). `gate` does not cover `pr-title.yml` or CodeQL, and it is informational: it is not a required check and blocks no merge.
- A new component workflow joins the gate in two steps. Give it `on: workflow_call` and no `concurrency` block (in a called workflow `github.workflow` names the caller, so the groups would collide). Then add it to `ci.yml` under its file name without `.yml`, in four places: the outputs of `changes`, a `component` line with its paths in the script of `changes`, a job that calls it when its output is `true`, and the `needs` of `gate`. If all its jobs skip on drafts, add it to `SKIPPED_ON_DRAFTS` too.
- `backend.yml` and `bot2.yml` run on PRs that change `backend/**` or `bot2/**`. They check that `go.mod`/`go.sum` are tidy and that `uv.lock` is current, the latter before any task that runs `uv sync`.
- `frontend.yml` runs `task fe:build` and `task fe:audit` on Node 24 on PRs that change `frontend/**`, drafts too. The game client's unit tests (`task fe:test:unit`) run on ready PRs, on pushes to `main`, and in releases. Ready PRs also build the frontend image (`task fe:image`).
- `frontend-e2e.yml` deploys with `task compose` and runs the browser tests (`task fe:test:e2e`), on ready PRs that change `frontend/`, `backend/`, `bot2/`, `test/e2e/`, or `docker-compose.yaml`, and in releases. On failure it uploads the Playwright traces and prints the logs of the game server and the Bot Service. Retries are off: fix or remove a flaky test.
- `k8s.yml` runs `task k8s:validate` and `task k8s:lint` on PRs that change `k8s/**`, drafts too. A kube-linter finding fails the job. `workflows.yml` runs `task workflows:lint` and `task docs:check` on PRs that change `.github/workflows/**`, `docs/**` or any markdown file, drafts too.
- `integration.yml` runs the non-slow integration tests against the game server, on PRs that change `backend/`, `bot2/`, or `docker-compose.yaml`.
- `bot2/models/**/*.zip`, the shipped models (none since #422 changed the observation), are stored in Git LFS (`.gitattributes`). The jobs that run the bot2 tests (`bot2`, `bot2-integration`, `nightly.yml` `bot2-slow-integration` and `bot2-slow-unit`, and `dev-platforms.yml` `dev`) and the jobs that build the bot2 image (`bot2-image-scan`, `frontend-e2e` through `task compose`, `release-images.yml` `build` and `image-scan.yml` `scan`) check out with `lfs: true`; a new job that runs the bot2 tests or builds the image needs it too. The image build fails on an LFS pointer, and the bot2 test session stops at the start, before running any test, naming the files.
- Draft PRs run static checks only (lint, format check, type check, `go vet`, build, dependency audits, lockfile checks, frontend build, manifest validation and linting, actionlint, the docs check).
- Ready PRs add unit tests (backend with the race detector across `./...`, bot2, and the game client), integration tests, browser tests, and the frontend image build. Marking a draft ready for review starts that run with no new push.
- The unit test steps of ready PRs and pushes to `main` write a per-package coverage table to the job summary (`task be:test:cover`, `task bot2:test:unit:cover`). Releases write the backend table. There is no threshold: coverage never changes a job's result.
- Pushes to `main` run `backend.yml`, `bot2.yml`, and `frontend.yml`, each when its component's paths, `Taskfile.yml`, or its own file changed, which keeps the Go, uv, and npm dependency caches warm for new PRs.
- A new push to a PR cancels its in-progress `ci.yml` run, called workflows included.
- `nightly.yml` runs the slow integration tests (`task bot2:test:integration:slow`) daily and on manual dispatch, against a game server started as in `integration.yml`. A second, independent job runs the slow unit tests (`task bot2:test:unit:slow`), which fail if the installed Stable-Baselines3 does not learn. Scheduled workflows stop after 60 days without repository activity; re-enable it from the Actions tab.
- `dev-platforms.yml` runs weekly and on manual dispatch, never on PRs, on `macos-latest` and `windows-latest`: the backend build, `go vet` and short tests, the `uv.lock` check, `task bot2:install` and the bot2 unit tests, the game client's unit tests, `task k8s:validate` (which runs `k8s/install.sh`), and `task docs:check` (which runs `docs/check.sh`). It has nothing that needs Docker, which GitHub's macOS runners lack. It is not in the `ci.yml` gate.
- CI sets `TOWERFALL_REQUIRE_SERVER=1` for integration tests, so an unreachable server fails them instead of skipping them.
- The dependency audits (`task be:vuln`, `task bot2:audit`, `task fe:audit`) run in the component jobs, on drafts too, and a finding fails the job. Go findings are fixed by upgrading, npm findings by upgrading or by an `overrides` entry in `frontend/package.json`; neither has an ignore list. `task fe:audit` fails only on high or critical findings and covers only `dependencies`, so a package the app imports goes there and build or test tooling goes in `devDependencies`. Accepted Python advisories are `--ignore-vuln` entries in `Taskfile.yml`, each with a reason.
- `integration.yml` also scans the game-server image and the `bot2` image with Grype, on ready PRs and in releases, and fails on fixable High or Critical findings. Each scan is its own job, `game-server-image-scan` and `bot2-image-scan`, so a finding does not stop the integration tests from running. Accepted findings go in `backend/.grype.yaml` and `bot2/.grype.yaml`, each with a reason.
- `image-scan.yml` builds and scans the backend, frontend, and bot2 images weekly (and on manual dispatch), reports to Security -> Code scanning, and never fails on findings.
- CodeQL default setup (a repository setting) runs on every PR, regardless of paths.
- Every action in `.github/workflows/` is pinned to a full commit SHA with its version in a trailing comment (`actions/checkout@<sha> # v7.0.1`), GitHub's own included. Only local `./` workflow calls are exempt.
- Dependabot (`.github/dependabot.yml`) opens monthly version updates for the actions, `backend/` Go modules, `bot2/` uv packages, `frontend/` and `test/e2e/` npm packages, the `backend/Dockerfile` runtime image, and patch versions of `python` in `bot2/Dockerfile`. Each entry groups minor and patch updates into one PR, opens major updates separately, and waits 7 days after a release. Titles start with `ci:` for actions and `build:` for the rest. Bump the toolchain images by hand. For Go, change `golang` in `backend/Dockerfile`, `go-version` in `backend.yml`, and `toolchain` in `backend/go.mod` (which `k8s.yml`, `workflows.yml` and `dev-platforms.yml` read) together. For Node, change `node` in `frontend/Dockerfile` and `node-version` in `frontend.yml`, `frontend-e2e.yml` and `dev-platforms.yml` together. For the Bot Service, change `uv` in `bot2/Dockerfile`, and for a new minor version of Python, `python` there together with `bot2/.python-version`. For gitsign, which signs release tags, change `GITSIGN_VERSION` and `GITSIGN_SHA256` (from the release's `checksums.txt`, `gitsign_<version>_linux_amd64`) in `release.yml` together.
- PR titles must be Conventional Commits (`feat`, `fix`, `perf`, `docs`, `chore`, `ci`, `test`, `refactor`, `build`, `revert`, with `!` for a breaking change). `pr-title.yml` checks every PR's title, on drafts too, and reruns when the title is edited, with no new push. Squash merges take the PR title as the commit subject, and the generated release notes list those titles.
- `release.yml` runs only on manual dispatch from `main`, never on a push. Its required `version` input is `X.Y.Z` or `X.Y.Z-<pre>` (e.g. `0.1.0-rc1`, published as a GitHub pre-release); a malformed version, a run off `main`, or a version whose `vX.Y.Z` tag exists stops the run before anything is built. The run then calls `backend.yml`, `bot2.yml`, `frontend.yml`, `frontend-e2e.yml`, and `integration.yml` on the commit it pinned, and builds images only if all five succeed, so a failing test, a dependency audit finding, or a Grype finding stops a release before any image is pushed or tag created. Start one with `gh workflow run release.yml --ref main -f version=X.Y.Z`. A release builds `backend`, `frontend`, and `bot2` (the Bot Service) for `linux/amd64` only from the head of `main`, pushes them to GHCR, signs each digest with cosign (keyless), and attests its build provenance and SPDX SBOM. That happens in `release-images.yml`, a reusable workflow that only `release.yml` calls (its jobs run only in this repository) and that the image signatures and attestations name as their signer (SLSA Build L3): its `build` job has no `id-token`, and its `attest` job, which signs, runs no repository code. `publish` then attests `digests.json` and the SBOMs, pushes a `vX.Y.Z` tag signed with gitsign (keyless), creates the GitHub Release on it (notes generated from the merged PR titles) with the SBOMs, `digests.json`, and their attestation bundle `release-assets.sigstore.json`, and tags each image `X.Y.Z`. Releases up to v0.2.0 were signed by `release.yml` and have no tag signature or asset attestation. Releases before `bot2` was released have only `backend` and `frontend`. Releasing never deploys: deployments are managed in a private infrastructure repository, which pins a release's digests. A release whose `publish` job failed is recovered with "Re-run failed jobs" within 7 days (the retention of the image digests and SBOMs); "Re-run all jobs" stops in `plan` once the tag exists.

---

## Papercuts

If a papercuts MCP server is connected (tools named `papercuts_*`), use it:

- Before non-trivial work, call `papercuts_search` with this repository's context
  (`repo_name: tgrunnagle/go-towerfall`) to learn known gotchas and workarounds.
- When something costs you time (a flaky tool, a misleading error, a setup snag),
  search first, then call `papercuts_record_occurrence` on a match or `papercuts_report`
  for a new one, and carry on with your task. Never include secrets.

If no such tools are available, ignore this section.
