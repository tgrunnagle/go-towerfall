# go-towerfall

A multiplayer archery game: a Go game server (`backend/`), a browser client (`frontend/`), and a Python framework that trains and runs bots (`bot2/`). Kubernetes manifests are in `k8s/`, browser tests in `test/e2e/`.

This file has the rules that apply to every change. The rest is in the guides below.

## Guides

Read the matching guide before you start; it has rules, not only background.

| When you | Read |
| --- | --- |
| implement an issue, fix a bug, or add or change a test | [docs/agents/testing.md](docs/agents/testing.md): a test for every acceptance criterion, which level to use, running against the real stack, conventions per component |
| change `backend/` (Go) | [docs/agents/backend.md](docs/agents/backend.md): coding practices, `be:*` tasks, error handling |
| change `bot2/` (Python) | [docs/agents/bot2.md](docs/agents/bot2.md): coding practices, `bot2:*` tasks |
| change `frontend/` or `test/e2e/` | [docs/agents/frontend.md](docs/agents/frontend.md): `fe:*` tasks |
| run the game locally (compose or kind), or change `docker-compose.yaml` or `k8s/` | [docs/agents/deployment.md](docs/agents/deployment.md): dynamic names and ports, pointing clients at them, teardown, manifest checks |
| change `.github/`, dependencies, toolchain versions, or audit and scan exceptions, or look into a CI failure | [docs/agents/ci.md](docs/agents/ci.md): what each workflow runs and when, the gate, Git LFS, pins, Dependabot |
| start, verify or recover a release | [docs/agents/releases.md](docs/agents/releases.md) |
| need to know how a component works, or change its behaviour | [docs/architecture/README.md](docs/architecture/README.md) (see "Architecture docs" below) |

Keep this file short: a rule for one component or workflow goes in its guide, and a new guide gets a row here.

## Commands

Prefer `task` commands (`Taskfile.yml`; `task --list` shows them all) to calling tools directly. Outside a task, run Python through `uv` (`uv run python`).

## Verifying a change

This table decides which checks a change calls for. It also applies when a skill or workflow says to run more, to take a fresh baseline, to rerun everything at each gate, or not to rely on CI:

| When | Run |
| --- | --- |
| Before the first change | Nothing: CI ran the suites on the PRs that `main` is made of. If a test fails later and you doubt your change is the cause, run that test at the base commit |
| While editing | The tests of the code you are changing, by file or name ([docs/agents/testing.md](docs/agents/testing.md) has the commands) |
| Before each commit, review fixes and conflict merges included | The static checks below for what the commit touches, and the tests of the changed code |
| Before the first push of a branch | The suites below that the branch touches, once: `task verify` when it changes `backend/` or `bot2/` |
| Before later pushes | Only the suites below that the new commits touch |
| Final commit | CI, which runs every suite the PR's paths call for once the PR is ready (a draft gets only the static checks) |

| Change | Static checks | Suites |
| --- | --- | --- |
| `backend/` | `task be:build`, `be:vet`, `be:lint` | `task be:test`, `bot2:test:integration:fast`, `fe:test:e2e` |
| `bot2/` | `task bot2:check` | `task bot2:test:unit`, `bot2:test:integration:fast`, and `fe:test:e2e` if live bots change |
| `frontend/`, `test/e2e/` | `task fe:build` | `task fe:test:unit`, `fe:test:e2e` |
| `k8s/` | `task k8s:validate`, `k8s:lint` | |
| `.github/workflows/` | `task workflows:lint` | |
| any markdown file | `task docs:check` | |

- **`task verify` runs every suite once**, side by side where they don't disturb each other, and deploys this checkout itself. Its summary has the commit, exit codes and counts to quote as evidence. Don't chain the suites by hand instead.
- **A pass counts until the code it covers changes.** Record the commit with the result, and don't rerun a suite for a new stage of a workflow. A commit that changes only docs or comments keeps the results.
- **After a failure, rerun only the tests that failed** until they pass, then the suite once if the fix changed code that others use. A test that passes alone but failed in the suite may be flaky: note both results.
- **Run a command that takes over 2 minutes in the background** and wait for its completion notice. Don't poll it with `sleep`, start a second copy, or wait for a quiet machine.
- **CI doesn't run the slow tests** (`*:slow`) on PRs: run the ones the change touches once, before the first push.
- **When CI can't run**, the final commit needs local proof instead: `task verify` once, after the reviews are done.

Before you finish, also check that `docs/architecture/` still describes the code (see "Architecture docs" below).

## Tests for acceptance criteria

Every acceptance criterion of an issue gets a passing automated test that is not vacuous (it checks the outcome the criterion states). Show it on as much of the real stack as possible: a browser test (`test/e2e/`) against a `task compose` deployment first, then an integration test against a real server, and a unit test alone only with a stated reason (`no e2e because ...`). The PR maps each criterion to its tests. Read [docs/agents/testing.md](docs/agents/testing.md).

## Pull requests

- PR titles must be Conventional Commits (`feat`, `fix`, `perf`, `docs`, `chore`, `ci`, `test`, `refactor`, `build`, `revert`, with `!` for a breaking change). `pr-title.yml` checks every PR's title, on drafts too, and reruns when the title is edited, with no new push. Squash merges take the PR title as the commit subject, and the generated release notes list those titles.
- Draft PRs run static checks only; marking one ready for review adds the unit, integration and browser tests.

## Public repository

This repository is public. Never commit account IDs, ARNs, AWS profile names, hostnames, IPs, instance IDs, or emails, and redact them in PR text.

## Local resources and deployment

Several coding agents (git worktrees, other Claude sessions) often run on this machine at once and share its Docker daemon, ports, kind clusters, and temp space.

### Avoid conflicting with other agents

Don't create resources that another agent could also claim. That includes a fixed host port, a fixed container, compose project, network, volume, or image tag, or a fixed kind cluster name.

- Prefer resources named after this checkout and host ports picked dynamically (port 0, or let Docker choose), and read the actual port back rather than assuming it.
- If a fixed name or port is unavoidable, check that it is free first, and ask the user before taking one another agent may be using.
- If a port or name is already taken, don't stop, remove, or replace the resource holding it unless this session created it. Report what holds it and ask the user.
- Clean up what you start (containers, servers, background processes) when you are done, and only what you started.

### Deploying

Deploy with `task compose` or `task k8s:cluster-setup`, which pick the name and ports for you. Don't use `FIXED=true`, `TUNNEL=true`, bare `docker compose up`, `task be:run`, or `kubectl config use-context` unless the user asks. Read [docs/agents/deployment.md](docs/agents/deployment.md) first.

## Cross-platform development

The repository is developed on macOS (Apple Silicon) and Windows, and CI runs on Linux; every change must keep working on all three.

- Put commands in `Taskfile.yml` tasks: Task runs them in its own POSIX shell on every OS. A script that is too long for a task is a bash script (`#!/bin/bash`, LF line endings, executable) that runs on the bash 3.2 macOS ships: no associative arrays, `mapfile`, `${var,,}` or `${var^^}`. A task runs it as `"{{.BASH}}" script.sh`, never bare `bash`: on Windows that is Git for Windows' bash, while the first `bash` on `PATH` outside Git Bash is often WSL's launcher, which runs Linux and drops variables set inline. No PowerShell, `.bat`/`.cmd`, or `platforms:` split for one OS.
- Call only tools that macOS, Linux and Git Bash all have, with flags that BSD and GNU share: `command -v`, not `which`; no `sed -i` (its argument differs), `readlink -f`, `date -d`, or `base64 -d` (use `jq @base64d`); `sha256sum` falls back to `shasum -a 256`. A native tool on Windows can end its output with CRLF: strip it with `tr -d '\r'` where a value is compared.
- bot2: torch comes from the CUDA index on Linux and Windows and from PyPI on macOS (`[tool.uv.sources]` in `bot2/pyproject.toml`). Intel Macs are not supported outside Docker.
- `dev-platforms.yml` checks this weekly on macOS and Windows; run it from the Actions tab (`gh workflow run dev-platforms.yml --ref <branch>`) after changing tasks, scripts, or `bot2/pyproject.toml`.

## Architecture docs

[`docs/architecture/README.md`](docs/architecture/README.md) indexes how the backend, bot2 and the frontend work: a paragraph per component, a "where to look" table from a task to its topic file and code, and a glossary. Read the matching topic file before changing a component.

Keep these docs up to date: a change is not finished while a topic file describes the old code.

- Update the topic files in the same change as the code, not in a follow-up. This covers behaviour, and also anything else they state: APIs and messages, constants and defaults, settings, state keys, and the names and locations of files and symbols.
- Before you finish, search `docs/architecture/` for the files, symbols and values you changed, renamed or removed, and fix every mention. A change in one component can make another component's topic file wrong (e.g. a WebSocket message that the frontend and bot2 read).
- Describe a new feature in the topic file it belongs to, or in a new topic file. Update the index, `docs/architecture/README.md`, (component paragraph, topic list, "where to look" table, glossary) when a topic, task or term is added, moved or removed.
- If you find a statement that was already wrong, fix it, or tell the user if it is out of scope.
- Describe the code as it is now, not its history. Keep each topic file within its size cap: split one that would pass it into two and list both in the index.
- Link code by file and name the symbol; never use a `#L<n>` line anchor. Run `task docs:check` after changing docs. It checks links, size and headers, not whether the text is still true.

