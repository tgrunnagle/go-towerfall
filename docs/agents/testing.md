# Testing

Read before implementing an issue, fixing a bug, or adding or changing a test in any component. Commands for one component are also in its guide: [backend.md](backend.md), [bot2.md](bot2.md), [frontend.md](frontend.md).

## Every acceptance criterion has a test

When you implement an issue, each of its acceptance criteria (AC) ends with a passing automated test that is not vacuous: its assertions check the outcome the AC states, so it could not pass if that outcome were missing. An AC without one is not done.

1. **List the AC before you write code.** Issues here number them (`AC1.1`) and give each a `verify:` line that names a level and a test. If the issue has no AC, write down the observable outcomes it asks for and treat them as the AC.
2. **Pick the level for each AC**: the highest one that can show it (next section). A `verify:` line is the minimum. If a higher level can show the AC, use that and say so in the PR; don't go below the named level without asking the user.
3. **Test the outcome the AC states**, with its numbers and conditions, not the code that produces it. An AC with several clauses needs an assertion for each.
4. **Make the test traceable.** Name the AC where it helps the reader (a docstring such as `"""AC2.3: ..."""`), and map every AC to its tests in the PR.
5. **Run it at its level** and report the result. A skipped test, or one that was never run, doesn't show an AC.

If an AC cannot be tested automatically, or its test does not pass, say so in the PR and leave its box unchecked. Don't weaken the AC or the assertion to make it pass.

For a bug fix, the AC is the reported symptom: test it at the level where the user saw it.

## Use as much of the real stack as possible

Levels, highest first. Start at the top and go down only when the level cannot show the AC.

| Level (`verify:` name) | What is real | Where | Use it for |
| --- | --- | --- | --- |
| `e2e` | Browser, frontend, game server and Bot Service, deployed with `task compose` | `test/e2e/*.spec.js` | Anything a player can see or do: lobby, settings, a match, items, teams, live bots |
| `integration` (bot2) | bot2 code against a deployed game server | `bot2/tests/integration/` | Training, stepped rooms, evaluation, the CLI, the Bot Service's API |
| `integration` (backend) | Real `Server`s on loopback, over HTTP and WebSocket | `backend/pkg/server/*_test.go` | The HTTP and WebSocket contract, several pods, disconnects, limits |
| `unit` | One package, with fakes or a manual clock | next to the code, `bot2/tests/unit/`, `frontend/tests/` | Rules, edge cases, exact timing, error branches |

- **A backend or bot2 change that a player notices needs an e2e test**, even if no frontend file changes.
- **Cover the path high and the variations low.** One e2e test shows that the feature works through the stack; table-driven unit tests cover its edge cases. The unit tests add to the e2e test, they don't replace it.
- **An AC tested below `e2e` says why**, in the issue's form: `no e2e because <reason>`. Good reasons:
  - No browser path reaches it (training, the CLI, metrics). Then use a real game server, not a fake one.
  - The deployment cannot produce it: several pods (`task compose` runs one), a race, a dead peer.
  - It is a variation of behaviour that another AC already shows end to end. Name that AC.
  - It needs exact ticks or minutes of play, and the outcome is not visible sooner.
- "A unit test is faster" and "e2e is hard to set up" are not reasons. If only a helper is missing, add it to `test/e2e/game.js`.
- **Don't fake what the test is meant to prove.** In e2e and integration tests, replace a response only to stage a failure or a state the real stack cannot give on demand, and let the rest of the test use the real server.

Two other `verify:` kinds appear in issues:

- `inspection` is for docs and other text only, not for behaviour.
- `demonstration` is a run whose output goes in the PR, for what cannot be a repeatable test (a release, a CI run, a long training run). Where part of it can be tested, also add the test.

## Running the tests

| Tests | Command | Needs |
| --- | --- | --- |
| Every suite but the slow ones | `task verify` | Docker; it deploys this checkout |
| Backend, unit and loopback | `task be:test` (`be:test:short` skips the slow ones, `be:test:race` adds the race detector) | nothing; `be:test:race` needs cgo and a C compiler |
| bot2 unit | `task bot2:test:unit` | nothing |
| bot2 slow unit | `task bot2:test:unit:slow` | nothing |
| bot2 integration, not slow | `task bot2:test:integration:fast` | a game server |
| bot2 integration, slow | `task bot2:test:integration:slow` | a game server |
| bot2 integration, both | `task bot2:test:integration` | a game server |
| Game client unit | `task fe:test:unit` | Node; no `npm ci` |
| Browser (e2e) | `task fe:test:e2e` | a `task compose` deployment of this checkout |

The table in [CLAUDE.md](../../CLAUDE.md#verifying-a-change) says when to run which.

`task verify` (`test/verify.sh`) runs the static checks, the unit suites and `task compose` side by side, then the integration tests, then the browser tests by themselves, because they play in real time and a busy machine can fail them. A failed suite doesn't stop the others. Each suite's output is in `.verify/<suite>.log`, and the summary with the commit, exit codes and test counts in `.verify/summary.txt`. It leaves the deployment up for reruns: remove it with `task compose:down`.

`bot2:test:unit` runs on up to 8 processes and `bot2:test:integration:fast` on up to 4 (pytest-xdist). Pass `WORKERS=0` to run one in a single process, for example to rule out that tests disturb each other.

To run one suite against the real stack, from the repository root in a POSIX shell (Git Bash on Windows):

```bash
task compose                   # deploys this checkout on free ports
task fe:test:e2e               # finds the deployment itself
. ./.compose-deployment.env    # sets DEPLOY_BACKEND_PORT and DEPLOY_FRONTEND_PORT
TOWERFALL_REQUIRE_SERVER=1 TOWERFALL_SERVER_URL="http://localhost:$DEPLOY_BACKEND_PORT" \
  task bot2:test:integration:fast
task compose:down
```

- **Run `task compose` again after every code change.** The e2e and integration tests run against the deployed images, so without it they test the old code.
- **Set `TOWERFALL_REQUIRE_SERVER=1`.** Without it, integration tests that find no server are skipped and the run still passes. Without `TOWERFALL_SERVER_URL` they use port 4000, which may be another agent's server.
- Read [deployment.md](deployment.md) before deploying, and tear down only what you deployed.

While you work on one test:

```bash
(cd backend && go test ./pkg/server -run 'TestName' -v)
(cd bot2 && uv run pytest tests/unit/test_file.py -k name)
(cd frontend && node --test tests/mine.test.mjs)
(. ./.compose-deployment.env && cd test/e2e && TOWERFALL_FRONTEND_URL="http://localhost:$DEPLOY_FRONTEND_PORT" npx playwright test match.spec.js -g 'part of the title')
```

The last one needs `task fe:test:e2e` to have run once, which installs the package and the browser. A failed browser test leaves a trace in `test/e2e/test-results/`; open it with `npx playwright show-trace <trace.zip>`.

Before the first push, each suite the branch touches passes once, and each level you added a test to. After that, rerun only what new commits touch, and let CI run every suite on the ready PR. Draft PRs run no tests in CI, and the slow bot2 tests run only in `nightly.yml`, never on a PR, so an AC shown by a slow test needs a local run.

## Writing tests

### Any level

- Look for an existing test file and helpers for the feature first, and extend them.
- Wait for a condition, not for a time. A fixed wait is only for input held for a set time (drawing the bow) or for showing that nothing happens.
- Each test sets up its own room and passes alone, in any order, and beside other tests: the bot2 suites run on several processes, against the same server. Give files and ports names of the test's own (`tmp_path`, port 0).
- Retries are off. Fix or remove a flaky test; don't add a retry, a longer sleep, or a skip.
- Don't delete, skip or loosen an existing test to get a pass. If the change makes one wrong, update it and explain why in the PR.

### Browser tests (`test/e2e/`)

- Import `test` and `expect` from `game.js`, not from Playwright. Its `newPlayerPage` fixture opens a page per player and closes it, and its helpers create, join and play games (`startTwoPlayerGame`, `startOneRoundMatch`, `expectPlaying`, `shoot`).
- Act as a player does (clicks, keys, the gamepad), and find elements by role, label or text.
- For multiplayer behaviour, check the result in the other player's page too: that shows it went through the server.
- The game is drawn on a canvas. Read what the client holds or draws with `heldPlayers`, `heldMap`, `heldRoom`, `shownTexts` and `expectShown`; only read `window.gameInstance`, don't change the game through it.
- Use `expect.poll` for state that arrives over the WebSocket. Use `OPEN_MAP_TYPE`, and turn off the items and features the test doesn't need, so that nothing random decides the result.
- Stage failures with `page.route` and `page.routeWebSocket`.

### Backend tests (`backend/`)

1. Place tests in the same package as the code being tested (e.g., `foo_test.go` alongside `foo.go`).
2. Use table-driven tests, and `t.Helper()` in test helper functions for better error reporting.
3. Use `t.Parallel()` for tests that can run concurrently.
4. Name test functions descriptively: `TestFunctionName_Scenario_ExpectedBehavior`.
5. Test game rules on a manual clock, ticking the room, not with `time.Sleep`: `newManualClockRoom` (`sim_clock_test.go`), `runTicks` (`item_drops_test.go`), `newMatchTest` (`match_test.go`).
6. Test the protocol through a real listener: `httptest.NewServer`, `connectPlayer` (`disconnect_test.go`) for a WebSocket player, and `startPeers` (`peers_test.go`) for several pods.
7. Skip a test that takes many seconds under `testing.Short()`.

### bot2 tests (`bot2/tests/`)

1. Place unit tests in `tests/unit/`, integration tests in `tests/integration/`.
2. Use class-based test organization (e.g., `class TestPointModel:`).
3. Tests use `asyncio_mode = "auto"` - async test functions work automatically.
4. Mark an integration test with `@pytest.mark.integration` and `@requires_server` (`tests/conftest.py`), take the URL from the `server_url` fixture, and name rooms with `unique_room_name()` or the `room_name` fixture. Close stepped rooms in a `finally`.
5. Use `pytest.mark.slow` for long-running tests. PRs don't run them, so prefer a short test that shows the AC (untrained models, a few short episodes).
6. Unit tests of the environment use `FakeTrainingServer` (`tests/unit/fake_training_server.py`). When the step API changes, change the fake too, and cover the change against the real server.

### Game client tests (`frontend/tests/`)

1. Name files `<feature>.test.mjs` and use `node:test` with `node:assert/strict`, with no other test library.
2. Use the stand-ins in `fake-browser.mjs` (canvas, clock, gamepad) and `fake-game.mjs` (`loadGame`, a socket that records what is sent).
3. They cover drawing, input and state handling in `frontend/public/`. The React app in `frontend/src/` has no unit tests: test it in the browser.

## Reporting in the PR

- List every AC with its level and tests, and the reason for each one below `e2e`:

  ```markdown
  - AC1.1 (e2e): `test/e2e/match.spec.js`, 'the title of the test'
  - AC1.2 (integration): `bot2/tests/integration/test_x.py::TestX::test_y`, real server, no e2e because training has no browser path
  - AC1.3 (unit): `TestX_Scenario_Expected`, no e2e because AC1.1 shows the path and this is a table of refusals
  ```

- Give the commands you ran with their results (passed, failed, skipped), and name what you did not run and why.
- Leave out hostnames, IPs, ports and absolute local paths.
