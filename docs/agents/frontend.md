# Frontend

Read before changing `frontend/` or `test/e2e/`. How it works: [architecture docs](../architecture/README.md#frontend); read the topic file for the code you change, and update it in the same change (see "Architecture docs" in [CLAUDE.md](../../CLAUDE.md)).

## Task commands

- `task fe:build` - `npm ci`, a syntax check of the game client in `frontend/public/`, and `CI=true npm run build` (lint warnings fail). The build rewrites `frontend/public/config.js` unless `frontend/.env` sets the backend URLs and leaves `DEV_MODE` off; don't commit that change.
- `task fe:audit` - Audit the shipped npm packages (`dependencies`, not `devDependencies`) for known vulnerabilities with `npm audit`; fails on high or critical, and when the registry cannot be reached. Needs no `npm ci`
- `task fe:test:unit` - Run the game client's unit tests (`frontend/tests/`, outside `frontend/public/` so they are not shipped) with Node's built-in test runner; needs no `npm ci`
- `task fe:test:e2e` - Run the browser tests (`test/e2e/`, Playwright with headless Chromium) against the deployment that `task compose` made from this checkout; fails if there is none or it does not respond. Installs the test package and the browser itself
- `task fe:image` - Build `frontend/Dockerfile` without keeping the image

## Testing

Read [testing.md](testing.md): what a player sees or does is tested in the browser (`test/e2e/`); drawing, input and state handling of the game client also have unit tests.
