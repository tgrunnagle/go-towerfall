# Frontend Architecture - React + Canvas Game Client

Hybrid web client combining React for UI/routing with a vanilla JavaScript game engine for real-time canvas rendering and WebSocket communication.

## Tech Stack

- **React 18** with functional components and hooks
- **React Router 6** for client-side routing
- **Axios** for HTTP API calls
- **Canvas 2D API** for game rendering
- **Create React App + Craco** for build tooling

## Directory Structure

```
frontend/
├── public/                         # Game engine (vanilla JS)
│   ├── index.html                  # Entry HTML, loads config + game module
│   ├── config.js                   # Generated from .env (backend URLs)
│   ├── GameModule.js               # WebSocket, input handling, animation loop
│   ├── GameStateManager.js         # Object lifecycle, canvas rendering
│   ├── AnimationsManager.js        # Short-lived visual effects
│   ├── Constants.js                # Game timing/rendering constants
│   ├── Aim.js                      # Angle wrapping, when to send the aim
│   └── game_objects/
│       ├── GameObject.js           # Base class with state management
│       ├── PlayerGameObject.js     # Player rendering + interpolation
│       ├── BulletGameObject.js     # Bullet projectiles
│       ├── ArrowGameObject.js      # Collectable arrows
│       └── BlockGameObject.js      # Static platforms
│
├── src/                            # React application
│   ├── index.js                    # React mount point
│   ├── App.js                      # Router (/, /game routes)
│   ├── Api.js                      # Axios HTTP client
│   ├── components/
│   │   └── GameWrapper.js          # Canvas element + game engine bridge
│   └── pages/
│       ├── LandingPage.js          # Create/join game lobby
│       ├── LandingPage.css
│       ├── GamePage.js             # Game container, URL param extraction
│       └── GamePage.css
│
├── tests/                          # Game engine unit tests (task fe:test), not shipped
│   └── aim.test.mjs
│
├── scripts/
│   └── generate-config.js          # .env -> public/config.js generator
├── craco.config.js                 # Path alias configuration (@/ -> src/)
└── package.json                    # Dependencies and scripts
```

## Core Architecture

### Hybrid Design

React handles static UI (lobby, forms, routing) while vanilla JS handles real-time game rendering. They connect via a global singleton:

```
┌─────────────────────────────────────────────────────────────────┐
│  React App (src/)                                               │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐      │
│  │ LandingPage  │───>│   GamePage   │───>│ GameWrapper  │      │
│  │ (lobby UI)   │    │ (container)  │    │ (canvas ref) │      │
│  └──────────────┘    └──────────────┘    └──────┬───────┘      │
│         │                                        │              │
│         v                                        v              │
│  ┌──────────────┐                    window.gameInstance        │
│  │   Api.js     │                    ┌──────────────────┐      │
│  │  (REST API)  │                    │ initGame(canvas) │      │
│  └──────────────┘                    └────────┬─────────┘      │
├────────────────────────────────────────────────┼────────────────┤
│  Game Engine (public/)                         │                │
│  ┌─────────────────────────────────────────────v───────────────┐│
│  │                     GameModule.js                           ││
│  │  - WebSocket connection to backend /ws                      ││
│  │  - Keyboard (WASD) + mouse input handling                   ││
│  │  - requestAnimationFrame render loop                        ││
│  └─────────────────────────────────────────────┬───────────────┘│
│  ┌─────────────────────────────────────────────v───────────────┐│
│  │                  GameStateManager.js                        ││
│  │  - Manages gameObjects map (players, bullets, arrows)       ││
│  │  - Processes server state updates (full + partial)          ││
│  │  - Renders all objects to canvas each frame                 ││
│  └─────────────────────────────────────────────────────────────┘│
└─────────────────────────────────────────────────────────────────┘
         │                              │
         v                              v
    HTTP REST API                 WebSocket /ws
    (createGame, joinGame)        (GameState, Key, Click,
                                   ClientState)
```

## Game Engine

### GameModule ([GameModule.js](../../frontend/public/GameModule.js))

Singleton `Game` class exposed as `window.gameInstance`. Manages WebSocket connection, input handling, and animation loop.

**Key properties** (lines 18-83):
- `canvas`, `ctx` - Canvas element and 2D context
- `gameStateManager` - GameStateManager instance
- `keysPressed` - Set of currently pressed keys (WASD)
- `socket`, `wsConnected` - WebSocket connection state
- `playerInfo`, `roomInfo` - Current session data

**Key methods:**

| Method | Location | Purpose |
|--------|----------|---------|
| `initConnection()` | L85-88 | Opens WebSocket to backend |
| `initGame()` | L91-153 | Binds canvas, sets up input handlers, starts render loop |
| `connect()` | L220-269 | WebSocket connection with auto-reconnect (2s backoff) |
| `handleMessage()` | L301-326 | Routes incoming messages by type |
| `animate()` | L506-518 | requestAnimationFrame render loop |
| `exitGame()` | L271-277 | Cleanup and disconnect |
| `rejoinGame()` | L398-417 | Send RejoinGame message to server |

**Input handling** (lines 419-491):
- `handleKeyDown/Up` (L420-438) - WASD keys -> `Key` WebSocket message
- `handleCanvasMouseMove` (L450-452) - Stores the mouse position in the window (`mousePosition`)
- `handleCanvasMouseDown/Up` (L454-469) - `Click` WebSocket message with position and button
- `sendDirection` (L480-491) - Current player's aim -> `ClientState` WebSocket message, called each frame (see Aim below)

### GameStateManager ([GameStateManager.js](../../frontend/public/GameStateManager.js))

Manages game object instances, processes server updates, and renders to canvas.

**Key properties** (lines 8-30):
- `gameObjects` - Map of objectId -> GameObject instance
- `spectators` - List of spectator names
- `trainingInfo` - Training mode overlay data
- `currentPlayerObjectId` - Player's own object ID
- `pointer` - Mouse position in game coordinates, updated each frame, null until the mouse moves and after `reset()`
- `animationManager` - AnimationsManager instance

**Key methods:**

| Method | Location | Purpose |
|--------|----------|---------|
| `handleGameStateUpdate()` | L52-156 | Processes full/partial state updates, creates/updates/destroys objects |
| `render()` | L164-195 | Clears canvas, draws grid, renders objects and overlays |
| `handleMouseMove()` | L255-257 | Stores the pointer position |
| `updateAim()` | L261-268 | Points the current player at the pointer, each frame |
| `getAimState()` | L272-281 | Current player's aim, the server's aim for it, and whether it is alive |
| `drawSpectators()` | L197-211 | Renders spectator list (top-left) |
| `drawTrainingInfo()` | L213-253 | Renders training mode overlay (top-right) |

**State update flow** (`handleGameStateUpdate`, L52-156):
1. For `fullUpdate`: Remove objects not in payload (L55-61)
2. Create new `GameObject` instances by `objectType` (L64-103)
3. Update existing objects with `setServerState()` (L104-110)
4. Process events: object_created, object_destroyed, player_died, collision (L126-150)
5. Store training info for overlay (L152-155)

### Aim ([Aim.js](../../frontend/public/Aim.js))

The current player's aim is the angle in radians from where the player is drawn to the pointer, 0 along +x and positive down the screen. `animate()` runs these in order each frame:

1. `handleMouseMove()` stores the pointer, converted from the last mouse position in the window to game coordinates (`toGameCoordinates()`), so a resized or moved canvas does not leave it off the cursor.
2. `updateAim()` computes the aim from the stored pointer, so it stays on the pointer while the player runs or falls under a still mouse.
3. `sendDirection()` sends it as `ClientState` when `shouldSendAim()` (Aim.js L13-17) allows: the pointer position is known, the player exists and is alive, the socket is open, the aim differs from the server's by more than `AIM_SEND_TOLERANCE_RAD` the short way round, and `AIM_SEND_INTERVAL_MS` has passed since the last send.
4. `updateCanvasScale()` and `render()` draw the frame.

Comparing with the `dir` last received, rather than sending on mouse moves, restores the aim after a spawn or respawn, when the server resets it to straight up.

### AnimationsManager ([AnimationsManager.js](../../frontend/public/AnimationsManager.js))

Manages short-lived animations using a callback pattern.

**Key methods:**

| Method | Location | Purpose |
|--------|----------|---------|
| `registerAnimation()` | L17-20 | Add animation function to active set |
| `createCollisionAnimation()` | L22-37 | Creates collision effect at position |
| `createBlinkAnimation()` | L45-70 | Creates blinking effect for object |
| `render()` | L76-85 | Renders active animations, removes completed ones |

### GameObject Classes ([game_objects/](../../frontend/public/game_objects/))

Base class hierarchy with dual state management:

```
GameObject                        # Server/client state separation (L12-63)
└── GameObjectWithPosition        # Position + direction interpolation (L65-136)
    ├── PlayerGameObject          # Circle + name + arrow count + shot indicator
    ├── BulletGameObject          # Fast projectile with trajectory
    ├── ArrowGameObject           # Grounded/flying arrow
    └── BlockGameObject           # Static polygon
```

**State management pattern** ([GameObject.js](../../frontend/public/game_objects/GameObject.js)):
- `serverState` (L14) - Authoritative state from server
- `clientState` (L15) - Local predictions and UI state (initialized via `defaultClientState()` L4-10)
- `getStatePreferClient()` (L22-24) - Returns client state if set, else server state
- `setServerState()` (L26-40) - Updates server state, resets interpolation counters
- `setClientState()` (L42-50) - Updates client state

**Position interpolation** ([GameObject.js:84-103](../../frontend/public/game_objects/GameObject.js#L84-L103)):
- Lerps toward server position with configurable speed
- Applies velocity prediction for smooth motion between updates
- Returns `{predictedX, predictedY}` for rendering

**Direction interpolation** ([GameObject.js:105-135](../../frontend/public/game_objects/GameObject.js#L105-L135)):
- Current player uses client-side direction (immediate mouse response)
- Other players and arrows turn toward the server direction the short way round: `wrapAngle()` (Aim.js L4-6) wraps the difference into [-π, π] in constant time, since the server accepts any finite direction
- An update without a `dir` (a landed arrow) keeps the last direction

### Individual Game Objects

| Class | File | Purpose |
|-------|------|---------|
| **PlayerGameObject** | [PlayerGameObject.js](../../frontend/public/game_objects/PlayerGameObject.js) | Renders as colored circle (L94-97), shot indicator around it (L100, see below), shows name above (L102-106), arrow count indicators (L108-118), velocity vector (L120-131), direction indicator (L133-145), green highlight for current player (L147-154). Death animation with blinking (L236-261). |
| **BulletGameObject** | [BulletGameObject.js](../../frontend/public/game_objects/BulletGameObject.js) | Create animation shows predicted trajectory (L6-24). Destroy animation shows expanding red circle (L26-44). |
| **ArrowGameObject** | [ArrowGameObject.js](../../frontend/public/game_objects/ArrowGameObject.js) | Renders as triangle when flying (L40-58), 'X' when grounded (L23-38). Destroy animation shows expanding 'X' (L63-90). |
| **BlockGameObject** | [BlockGameObject.js](../../frontend/public/game_objects/BlockGameObject.js) | Static green polygon from points array (L9-21). No animations. |

### Shot indicator ([PlayerGameObject.js](../../frontend/public/game_objects/PlayerGameObject.js))

Every player, the current one and every other, draws an arc around its body that shows the state of its shot. The server is authoritative: it breaks a shot held `ArrowOverchargeBreakSec` past full charge and starts a shot cooldown (`sht`, `shts` and `shcd` in the player's state; see [backend.md](backend.md)). The indicator only draws it.

| State | Drawn as |
|-------|----------|
| Charging | An arc in the charging colour that fills clockwise from the top over `SHOT_FULL_CHARGE_SEC` |
| Full charge | The arc turns the warning colour and drains over `SHOT_OVERCHARGE_BREAK_SEC`, counting down to the break |
| Broken | A solid ring and cross for `SHOT_INDICATOR_BROKEN_FLASH_SEC`, then a muted cooldown arc that drains until `SHOT_BREAK_COOLDOWN_SEC` after the break |

**Timed from observed transitions.** `shts` and `shcd` are server milliseconds and the client has no reading of the server's clock, so the indicator times each state from when the client sees the transition (`performance.now()`), off by network latency. `setServerState()` (L17-22) hands each update to `updateShotIndicator()` (L26-39): `sht` going true starts the charging state, and `sht` going false starts the broken state when `isShotBreak()` (L48-56) recognises a break (its comment gives the rule, including the room-reset guard); any other end of the shot removes the indicator. The first state seen for a player only sets a baseline, so a player seen mid-charge or mid-cooldown shows nothing until its next transition.

`renderShotIndicator()` (L162-197) draws the current state each frame, before the name and arrow count, with `drawIndicatorArc()` (L201-216) and `drawBrokenFlash()` (L219-234). It is not an `AnimationsManager` effect because a break has no server event to start one.

### Constants ([Constants.js](../../frontend/public/Constants.js))

Game timing and rendering constants:
- `BULLET_SPEED_PX_SEC = 1024.0` (L2)
- `BULLET_LIFETIME_SEC = 0.05` (L4)
- `PLAYER_DIED_ANIMATION_TIME_SEC = 3.0` (L7)
- `COLLISION_ANIMATION_TIME_SEC = 0.5` (L10)
- Shot timing (L12-18): `SHOT_FULL_CHARGE_SEC = 2.0`, `SHOT_OVERCHARGE_BREAK_SEC = 1.0`, `SHOT_BREAK_COOLDOWN_SEC = 1.0`, mirroring the server's `ArrowMaxPowerTimeSec`, `ArrowOverchargeBreakSec` and `ArrowBreakCooldownSec`
- Shot indicator settings (L20-28): ring offset and width, colours, broken flash time
- Aim sending (L30-32): `AIM_SEND_INTERVAL_MS = 50`, `AIM_SEND_TOLERANCE_RAD = 0.01`
- Spectator text settings (L34-38)
- Training overlay settings (L40-45)

## React Application

### Routing ([App.js](../../frontend/src/App.js))

Simple two-route setup using BrowserRouter (L9-16):
- `/` -> LandingPage (lobby)
- `/game` -> GamePage (active game)

### LandingPage ([pages/LandingPage.js](../../frontend/src/pages/LandingPage.js))

Game lobby with create/join forms.

**State** (L9-18): activeOption, roomName, roomCode, playerName, roomPassword, isSpectator, error, isLoading, maps, selectedMap

**Key functions:**
- `loadMaps()` (L20-35) - Fetches available maps on mount
- `handleCreateGame()` (L37-61) - Validates fields, calls API, navigates to /game with query params
- `handleJoinGame()` (L63-97) - Validates fields, calls API, includes training mode params if applicable

**Form fields:**

| Create Game | Join Game |
|-------------|-----------|
| Room Name | Room Code |
| Player Name | Room Password |
| Map Selection | Player Name |
| | Join as Spectator checkbox |

### GamePage ([pages/GamePage.js](../../frontend/src/pages/GamePage.js))

Container component that extracts URL parameters and renders GameWrapper.

**URL query parameters** (L14-25):
- `roomId`, `playerId`, `playerToken` - Session identifiers (required)
- `canvasSizeX`, `canvasSizeY` - Canvas dimensions (required)
- `roomCode`, `isSpectator` - Optional
- Training mode: `trainingMode`, `tickMultiplier`, `maxGameDurationSec`, `maxKills`

Redirects to `/` if required parameters missing (L28-32).

### GameWrapper ([components/GameWrapper.js](../../frontend/src/components/GameWrapper.js))

Bridge between React and game engine.

**Props** (L3-14): roomId, playerId, playerToken, canvasSizeX, canvasSizeY, setPlayerName, setRoomName, setRoomCode, setRoomPassword, onExitGame

**Initialization** (L20-71):
- Creates canvas ref
- Calls `window.gameInstance.initGame()` with callbacks for connection status, game info, and errors
- Cleans up on unmount

**Callbacks:**
- `onConnectionChange` (L41-43) - Updates connected state
- `onGameInfoChange` (L44-49) - Propagates room/player info to parent
- `onError` (L50-52) - Sets error state

## API Client ([Api.js](../../frontend/src/Api.js))

Axios instance with 5s timeout. Base URL from `window.APP_CONFIG.BACKEND_API_URL`.

| Function | Endpoint | Request | Response |
|----------|----------|---------|----------|
| `getMaps()` | GET `/api/maps` | - | `{maps: [{type, name}]}` |
| `createGame()` | POST `/api/createGame` | `{playerName, roomName, mapType}` | `{roomId, playerId, playerToken, roomCode, canvasSizeX, canvasSizeY}` |
| `joinGame()` | POST `/api/joinGame` | `{playerName, roomCode, roomPassword, isSpectator}` | `{roomId, playerId, playerToken, roomCode, isSpectator, canvasSizeX, canvasSizeY, trainingMode?, tickMultiplier?, maxGameDurationSec?, maxKills?}` |
| `getTrainingSessions()` | GET `/api/training/sessions` | - | `{sessions: [...]}` |

## WebSocket Communication

### Message Types

**Client -> Server:**

| Type | Payload | Location |
|------|---------|----------|
| `RejoinGame` | `{roomId, playerId, playerToken}` | GameModule.js:412-416 |
| `Key` | `{key: "W"/"A"/"S"/"D", isDown: bool}` | GameModule.js:423-426 |
| `Click` | `{x, y, isDown, button}` (0=left, 2=right) | GameModule.js:460, 468 |
| `ClientState` | `{dir}` (aim in radians), while the server's aim for the living player differs, at most every 50 ms (see Aim) | GameModule.js:490 |
| `ExitGame` | `{}` | GameModule.js:274 |

**Server -> Client:**

| Type | Handler | Purpose |
|------|---------|---------|
| `RejoinGameResponse` | L328-360 | Auth confirmation, room/player info |
| `GameState` | L362-364 | Object states + events + training info |
| `Spectators` | L366-368 | Spectator list update |
| `ExitGameResponse` | L370-372 | Exit confirmation |
| `Error` | L374-380 | Error message |

### Session State via URL

Game session data passed as query parameters (survives page refresh):

```
/game?roomId=...&playerId=...&playerToken=...&roomCode=...
      &canvasSizeX=...&canvasSizeY=...&isSpectator=...
      &trainingMode=...&tickMultiplier=...
```

## Rendering

### Render Loop

60 FPS via `requestAnimationFrame` ([GameModule.js:506-518](../../frontend/public/GameModule.js#L506-L518)):

```javascript
animate(timestamp) {
    if (!this.isRunning) return;
    if (this.mousePosition) {
        const { x, y } = this.toGameCoordinates(this.mousePosition);
        this.gameStateManager.handleMouseMove(x, y);
    }
    this.gameStateManager.updateAim(timestamp);
    this.sendDirection(timestamp);
    this.updateCanvasScale();
    this.gameStateManager.render(this.ctx, timestamp);
    this.animationFrame = requestAnimationFrame(this.animate);
}
```

### Render Order ([GameStateManager.js:164-195](../../frontend/public/GameStateManager.js#L164-L195))

1. Clear canvas (L166)
2. Draw grid lines - 64px spacing (L169-186)
3. Render all game objects (L188-190)
4. Render animations (L191)
5. Draw spectator list - top-left (L193)
6. Draw training info overlay - top-right (L194)

## Build Configuration

### Scripts (package.json)

```json
"prestart": "node scripts/generate-config.js",
"start": "cross-env PORT=4001 craco start",
"build": "craco build"
```

### Path Alias (craco.config.js)

`@/` -> `src/`:
```javascript
import Api from '@/Api';  // resolves to src/Api.js
```

### Environment Config

`scripts/generate-config.js` reads `.env` and writes `public/config.js`:

```javascript
window.APP_CONFIG = {
    BACKEND_API_URL: "http://localhost:4000",
    BACKEND_WS_URL: "ws://localhost:4000"
};
```

## Quick Reference

### Key Code Locations

| Area | File | Lines | Notes |
|------|------|-------|-------|
| Game singleton | GameModule.js | 18-83 | Constructor, properties |
| WebSocket connect | GameModule.js | 220-269 | Connection with auto-reconnect |
| Message routing | GameModule.js | 301-326 | handleMessage switch |
| State updates | GameStateManager.js | 52-156 | handleGameStateUpdate |
| Canvas rendering | GameStateManager.js | 164-195 | render method |
| Position interp | GameObject.js | 84-103 | interpPosition |
| Direction interp | GameObject.js | 105-135 | interpDirection |
| Aim send decision | Aim.js | 13-17 | shouldSendAim |
| React-game bridge | GameWrapper.js | 20-54 | useEffect init |
| Create game form | LandingPage.js | 37-61 | handleCreateGame |
| Join game form | LandingPage.js | 63-97 | handleJoinGame |
| URL param extraction | GamePage.js | 14-25 | Query params parsing |

### Extension Points

| To add... | Modify |
|-----------|--------|
| New game object type | Create class in `public/game_objects/`, add case in GameStateManager.js:70-102 |
| New WebSocket message | Add case in GameModule.js:handleMessage (L304-322), add handler method |
| New REST endpoint | Add function to src/Api.js |
| New page/route | Add component to src/pages/, add Route in App.js:11-14 |
| Game constants | Update public/Constants.js |
| New animation type | Add method to AnimationsManager.js |
