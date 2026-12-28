# bot2 (Python)

Read before changing `bot2/`. How it works: [architecture docs](../architecture/README.md#bot2); read the topic file for the code you change, and update it in the same change (see "Architecture docs" in [CLAUDE.md](../../CLAUDE.md)).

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
- `task bot2:test:unit` - Run unit tests only (excluding slow), on up to 8 processes (`WORKERS=n` to change, 0 for one process)
- `task bot2:test:unit:cover` - Run unit tests (excluding slow) with coverage; writes a per-package table to `bot2/coverage.md`
- `task bot2:test:unit:slow` - Run only the slow unit tests (SB3 learning tests; run daily in CI, not on PRs)
- `task bot2:test:integration` - Run all integration tests, slow ones included (requires server)
- `task bot2:test:integration:fast` - Run integration tests (excluding slow; requires server), on up to 4 processes (`WORKERS=n`); what CI runs on PRs
- `task bot2:test:integration:slow` - Run only the slow integration tests (requires server; run daily in CI)
- `task bot2:test:all` - Run all tests including slow
- `task bot2:check` - Run lint, format and typecheck; it does not run the tests
- `task bot2:audit` - Audit locked dependencies for known vulnerabilities with pip-audit
- `task bot2:lock:check` - Check that `uv.lock` matches `pyproject.toml` (every other `bot2:*` task runs `uv sync`, which would rewrite it)

## Testing

Read [testing.md](testing.md): which level to test at, how to run against a real server, and the conventions for bot2 tests.
