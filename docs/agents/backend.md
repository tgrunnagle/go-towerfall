# Backend (Go)

Read before changing `backend/`. How it works: [architecture docs](../architecture/README.md#backend); read the topic file for the code you change, and update it in the same change (see "Architecture docs" in [CLAUDE.md](../../CLAUDE.md)).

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

## Testing

Read [testing.md](testing.md): which level to test at, and the conventions and helpers for backend tests.

## Error handling

1. Wrap errors with context using `fmt.Errorf("context: %w", err)`.
2. Check errors immediately after the call that may return them.
3. Use sentinel errors (e.g., `var ErrNotFound = errors.New("not found")`) for expected error conditions.
