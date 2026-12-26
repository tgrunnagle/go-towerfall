# CI

Read before changing `.github/`, a dependency or toolchain version, or an audit or scan exception, and when a CI run fails in a way its log does not explain. Releases are in [releases.md](releases.md).

GitHub Actions runs these workflows from `.github/workflows/`. Except for `ci.yml`, `image-scan.yml`, `pr-title.yml`, `release.yml`, and `release-images.yml`, each runs through `task` commands, listed in the guide of each component and below.

## Task commands

- `task workflows:lint` - Lint `.github/workflows/` with actionlint
- `task docs:check` - Check the markdown (`docs/check.sh`): every relative link in the repository's markdown files resolves to a file or directory (anchors are not checked), no link has a `#L<n>` line anchor, and each architecture topic file (`docs/architecture/<component>/*.md`) is at most 25 KB, starts with its header (**Covers**, **Code**, **Related**) and is listed in `docs/architecture/README.md`

## The PR workflow and its gate

- `ci.yml` is the only workflow that PRs trigger for the component workflows (`backend.yml`, `bot2.yml`, `frontend.yml`, `frontend-e2e.yml`, `integration.yml`, `k8s.yml`, `workflows.yml`). It runs on every PR, whatever paths change: its `changes` job picks the component workflows the changed files call for, one job per component calls the workflow (`workflow_call`), and `gate` reports one result for all of them. A change to `Taskfile.yml` or `ci.yml` picks every component, and a change to a component's own workflow file picks that component.
- `gate` passes when `changes` succeeded, every picked workflow succeeded, and every other one was skipped. A picked workflow may be skipped only on a draft, and only if `SKIPPED_ON_DRAFTS` in `ci.yml` lists it (`frontend-e2e` and `integration`, whose only jobs skip on drafts). `gate` does not cover `pr-title.yml` or CodeQL, and it is informational: it is not a required check and blocks no merge.
- A new component workflow joins the gate in two steps. Give it `on: workflow_call` and no `concurrency` block (in a called workflow `github.workflow` names the caller, so the groups would collide). Then add it to `ci.yml` under its file name without `.yml`, in four places: the outputs of `changes`, a `component` line with its paths in the script of `changes`, a job that calls it when its output is `true`, and the `needs` of `gate`. If all its jobs skip on drafts, add it to `SKIPPED_ON_DRAFTS` too.
- A new push to a PR cancels its in-progress `ci.yml` run, called workflows included.
- `pr-title.yml` checks that PR titles are Conventional Commits: see "Pull requests" in [CLAUDE.md](../../CLAUDE.md).

## Draft and ready PRs

- Draft PRs run static checks only (lint, format check, type check, `go vet`, build, dependency audits, lockfile checks, frontend build, manifest validation and linting, actionlint, the docs check).
- Ready PRs add unit tests (backend with the race detector across `./...`, bot2, and the game client), integration tests, browser tests, and the frontend image build. Marking a draft ready for review starts that run with no new push.
- The unit test steps of ready PRs and pushes to `main` write a per-package coverage table to the job summary (`task be:test:cover`, `task bot2:test:unit:cover`). Releases write the backend table. There is no threshold: coverage never changes a job's result.

## Component workflows

- `backend.yml` and `bot2.yml` run on PRs that change `backend/**` or `bot2/**`. They check that `go.mod`/`go.sum` are tidy and that `uv.lock` is current, the latter before any task that runs `uv sync`.
- `frontend.yml` runs `task fe:build` and `task fe:audit` on Node 24 on PRs that change `frontend/**`, drafts too. The game client's unit tests (`task fe:test:unit`) run on ready PRs, on pushes to `main`, and in releases. Ready PRs also build the frontend image (`task fe:image`).
- `frontend-e2e.yml` deploys with `task compose` and runs the browser tests (`task fe:test:e2e`), on ready PRs that change `frontend/`, `backend/`, `bot2/`, `test/e2e/`, or `docker-compose.yaml`, and in releases. On failure it uploads the Playwright traces and prints the logs of the game server and the Bot Service. Retries are off: fix or remove a flaky test.
- `k8s.yml` runs `task k8s:validate` and `task k8s:lint` on PRs that change `k8s/**`, drafts too. A kube-linter finding fails the job. `workflows.yml` runs `task workflows:lint` and `task docs:check` on PRs that change `.github/workflows/**`, `docs/**` or any markdown file, drafts too.
- `integration.yml` runs the non-slow integration tests against the game server, on PRs that change `backend/`, `bot2/`, or `docker-compose.yaml`.
- CI sets `TOWERFALL_REQUIRE_SERVER=1` for integration tests, so an unreachable server fails them instead of skipping them.
- Pushes to `main` run `backend.yml`, `bot2.yml`, and `frontend.yml`, each when its component's paths, `Taskfile.yml`, or its own file changed, which keeps the Go, uv, and npm dependency caches warm for new PRs.

## Scheduled workflows

- `nightly.yml` runs the slow integration tests (`task bot2:test:integration:slow`) daily and on manual dispatch, against a game server started as in `integration.yml`. A second, independent job runs the slow unit tests (`task bot2:test:unit:slow`), which fail if the installed Stable-Baselines3 does not learn. Scheduled workflows stop after 60 days without repository activity; re-enable it from the Actions tab.
- `dev-platforms.yml` runs weekly and on manual dispatch, never on PRs, on `macos-latest` and `windows-latest`: the backend build, `go vet` and short tests, the `uv.lock` check, `task bot2:install` and the bot2 unit tests, the game client's unit tests, `task k8s:validate` (which runs `k8s/install.sh`), and `task docs:check` (which runs `docs/check.sh`). It has nothing that needs Docker, which GitHub's macOS runners lack. It is not in the `ci.yml` gate.
- `image-scan.yml` builds and scans the backend, frontend, and bot2 images weekly (and on manual dispatch), reports to Security -> Code scanning, and never fails on findings.

## Shipped models and Git LFS

- `bot2/models/**/*.zip`, the shipped models (one per difficulty), are stored in Git LFS (`.gitattributes`). The jobs that run the bot2 tests (`bot2`, `bot2-integration`, `nightly.yml` `bot2-slow-integration` and `bot2-slow-unit`, and `dev-platforms.yml` `dev`) and the jobs that build the bot2 image (`bot2-image-scan`, `frontend-e2e` through `task compose`, `release-images.yml` `build` and `image-scan.yml` `scan`) check out with `lfs: true`; a new job that runs the bot2 tests or builds the image needs it too. The image build fails on an LFS pointer, and the bot2 test session stops at the start, before running any test, naming the files.
- `bot2/reference/**/*.zip`, models kept from past training runs to measure new ones against, are in Git LFS too, but nothing in CI reads them. `.lfsconfig` leaves them out of a normal clone or pull (`lfs.fetchexclude`). It has no effect on `actions/checkout`, which fetches the LFS objects before the file exists, so each workflow with an `lfs: true` job sets the same exclusion in its `env` (`GIT_CONFIG_*`); a new one needs it too, or every run downloads them.

## Audits and scans

- The dependency audits (`task be:vuln`, `task bot2:audit`, `task fe:audit`) run in the component jobs, on drafts too, and a finding fails the job. Go findings are fixed by upgrading, npm findings by upgrading or by an `overrides` entry in `frontend/package.json`; neither has an ignore list. `task fe:audit` fails only on high or critical findings and covers only `dependencies`, so a package the app imports goes there and build or test tooling goes in `devDependencies`. Accepted Python advisories are `--ignore-vuln` entries in `Taskfile.yml`, each with a reason.
- `integration.yml` also scans the game-server image and the `bot2` image with Grype, on ready PRs and in releases, and fails on fixable High or Critical findings. Each scan is its own job, `game-server-image-scan` and `bot2-image-scan`, so a finding does not stop the integration tests from running. Accepted findings go in `backend/.grype.yaml` and `bot2/.grype.yaml`, each with a reason.
- CodeQL default setup (a repository setting) runs on every PR, regardless of paths.

## Actions, dependencies and toolchains

- Every action in `.github/workflows/` is pinned to a full commit SHA with its version in a trailing comment (`actions/checkout@<sha> # v7.0.1`), GitHub's own included. Only local `./` workflow calls are exempt.
- Dependabot (`.github/dependabot.yml`) opens monthly version updates for the actions, `backend/` Go modules, `bot2/` uv packages, `frontend/` and `test/e2e/` npm packages, the `backend/Dockerfile` runtime image, and patch versions of `python` in `bot2/Dockerfile`. Each entry groups minor and patch updates into one PR, opens major updates separately, and waits 7 days after a release. Titles start with `ci:` for actions and `build:` for the rest. Bump the toolchain images by hand. For Go, change `golang` in `backend/Dockerfile`, `go-version` in `backend.yml`, and `toolchain` in `backend/go.mod` (which `k8s.yml`, `workflows.yml` and `dev-platforms.yml` read) together. For Node, change `node` in `frontend/Dockerfile` and `node-version` in `frontend.yml`, `frontend-e2e.yml` and `dev-platforms.yml` together. For the Bot Service, change `uv` in `bot2/Dockerfile`, and for a new minor version of Python, `python` there together with `bot2/.python-version`. For gitsign, which signs release tags, change `GITSIGN_VERSION` and `GITSIGN_SHA256` (from the release's `checksums.txt`, `gitsign_<version>_linux_amd64`) in `release.yml` together.
