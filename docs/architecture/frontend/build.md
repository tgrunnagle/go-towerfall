# Build configuration

> **Covers**: The npm scripts, the path alias and the environment config.
>
> **Code**: [`frontend/package.json`](../../../frontend/package.json),
> [`frontend/craco.config.js`](../../../frontend/craco.config.js),
> [`frontend/scripts/`](../../../frontend/scripts/)
>
> **Related**: [Frontend overview, directory tree and quick reference](overview.md), [React
> application](react-app.md)

## Build Configuration

### Scripts (package.json)

```json
"prestart": "node scripts/generate-config.js",
"prebuild": "node scripts/generate-config.js",
"start": "cross-env PORT=4001 craco start",
"build": "craco build",
"test": "craco test"
```

`prestart` and `prebuild` write `public/config.js` before each start and build (see Environment
Config below). `test` is Create React App's Jest runner; the game engine's unit tests in `tests/`
run with Node's own test runner instead (`task fe:test:unit`, `node --test tests/*.test.mjs`).

### Path Alias (craco.config.js)

`@/` -> `src/`:
```javascript
import Api from '@/Api';  // resolves to src/Api.js
```

### Environment Config

`scripts/generate-config.js` reads `.env` (and the environment) and writes `public/config.js`, for
example with both URLs set:

```javascript
window.APP_CONFIG = {
  "BACKEND_WS_URL": "ws://localhost:4000",
  "BACKEND_API_URL": "http://localhost:4000",
  "DEV_MODE": "false"
};
```

The script has no defaults for the URLs: one that `.env` and the environment leave out is missing
from `config.js`. `Api.js` then falls back to `http://localhost:4000` for the API, and
`GameModule.js` (`defaultOptions()`) to `ws://localhost:4000` for the WebSocket.

`DEV_MODE` is the string `"true"` or `"false"` (default), read by `isDevMode()`
([DevMode.js](../../../frontend/public/DevMode.js)). When true, the client draws `collision` events,
the points where blocks stop players. `docker-compose.yaml` writes its own `config.js`, with the
value from `task compose DEV_MODE=...`. The k8s manifests leave it out, so it is off there.
