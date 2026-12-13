# Frontend Architecture - React + Canvas Game Client

Hybrid web client combining React for UI/routing with a vanilla JavaScript game engine for real-time canvas rendering and WebSocket communication.

## Tech Stack

- **React 18** with functional components and hooks
- **React Router 7** for client-side routing
- **Axios** for HTTP API calls
- **Canvas 2D API** for game rendering
- **Create React App + Craco** for build tooling

## Directory Structure

```
frontend/
├── public/                         # Game engine (vanilla JS)
│   ├── index.html                  # Entry HTML, loads config + game module
│   ├── config.js                   # Generated from .env (backend URLs, DEV_MODE)
│   ├── DevMode.js                  # Reads DEV_MODE from config.js
│   ├── GameModule.js               # WebSocket, input handling, animation loop
│   ├── GameStateManager.js         # Object lifecycle, canvas rendering
│   ├── AnimationsManager.js        # Short-lived visual effects
│   ├── Constants.js                # Game timing/rendering constants
│   ├── Aim.js                      # Angle wrapping, when to send the aim
│   ├── Sprites.js                  # Sprite sheets: frame names, loading, drawing, tinting
│   ├── PlayerPose.js               # What a player's sprite shows, from its state
│   ├── BlockLayer.js               # Cached backdrop and tiled blocks
│   ├── sprites/                    # Sprite sheets, the art's only source
│   │   ├── player.png              # Legs, head and torso, tinted hood and tunic
│   │   ├── items.png               # Bow, arrow, arrow icon, marker, reticle
│   │   └── tiles.png               # Stone, stone with grass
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
├── tests/                          # Game engine unit tests (task fe:test:unit), not shipped
│   ├── fake-game.mjs              # Fakes shared by the tests that run the game
│   ├── aim.test.mjs
│   ├── game-object.test.mjs
│   ├── game-state-manager.test.mjs
│   ├── index-html.test.mjs
│   ├── input.test.mjs
│   ├── player-game-object.test.mjs
│   └── sprites.test.mjs
│
├── scripts/
│   └── generate-config.js          # .env -> public/config.js generator
├── nginx.conf                      # Serves the build: .js uncached, .png revalidated
├── craco.config.js                 # Path alias configuration (@/ -> src/)
└── package.json                    # Dependencies and scripts
```

The browser tests, which play a two-player game against a deployed frontend and game server, are in `test/e2e/` at the repository root (`task fe:test:e2e`).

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
│  │  - Keyboard (WASD, Space) + mouse input handling            ││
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

**Key properties** (lines 26-92):
- `canvas`, `ctx` - Canvas element and 2D context
- `gameStateManager` - GameStateManager instance
- `keysPressed` - Set of currently held keys, by the names sent to the server (`W`, `A`, `S`, `D`, `SPACE`)
- `socket`, `wsConnected` - WebSocket connection state
- `playerInfo`, `roomInfo` - Current session data

**Key methods:**

| Method | Location | Purpose |
|--------|----------|---------|
| `initConnection()` | L94-97 | Opens WebSocket to backend |
| `initGame()` | L100-164 | Binds canvas, sets up input handlers, starts render loop |
| `connect()` | L234-283 | WebSocket connection with auto-reconnect (2s backoff) |
| `handleMessage()` | L315-340 | Routes incoming messages by type |
| `animate()` | L560-569 | requestAnimationFrame render loop |
| `exitGame()` | L285-291 | Cleanup and disconnect |
| `rejoinGame()` | L412-431 | Send RejoinGame message to server |

**Input handling** (lines 433-539):
- `handleKeyDown/Up` (L434-462) - W, A, S, D and Space (sent as `SPACE`) -> one `Key` WebSocket message per press and per release, without auto-repeat. Space neither scrolls the page nor presses a focused button. Presses are ignored once the canvas has left the page
- `releaseKeys` (L471-473) - When the window loses focus, sends a key-up for every held key and forgets them. The key-ups would otherwise be lost, and the server steers by the keys it believes are held
- `handleCanvasMouseMove` (L485-487) - Stores the mouse position in the window (`mousePosition`)
- `handleCanvasMouseDown/Up` (L489-504) - `Click` WebSocket message with position and button
- `sendDirection` (L525-539) - Current player's aim -> `ClientState` WebSocket message, called each frame and before each Space press (see Aim below)

### GameStateManager ([GameStateManager.js](../../frontend/public/GameStateManager.js))

Manages game object instances, processes server updates, and renders to canvas.

**Key properties** (lines 11-34):
- `gameObjects` - Map of objectId -> GameObject instance
- `spectators` - List of spectator names
- `trainingInfo` - Training mode overlay data
- `currentPlayerObjectId` - Player's own object ID
- `pointer` - Mouse position in game coordinates, updated each frame, null until the mouse moves and after `reset()`
- `animationManager` - AnimationsManager instance
- `blockLayer` - BlockLayer instance (see Blocks and backdrop below)

**Key methods:**

| Method | Location | Purpose |
|--------|----------|---------|
| `handleGameStateUpdate()` | L57-162 | Processes full/partial state updates, creates/updates/destroys objects |
| `render()` | L170-183 | Draws the cached backdrop and blocks, then objects and overlays |
| `handleMouseMove()` | L243-245 | Stores the pointer position |
| `updateAim()` | L249-256 | Points the current player at the pointer, each frame |
| `getAimState()` | L260-269 | Current player's aim, the server's aim for it, and whether it is alive |
| `drawSpectators()` | L185-199 | Renders spectator list (top-left) |
| `drawTrainingInfo()` | L201-241 | Renders training mode overlay (top-right) |
| `isReticleShown()` | L278-280 | Whether there is a pointer position and a current player to aim |
| `drawReticle()` | L283-293 | Draws the reticle at the pointer, or a plain ring until `items.png` loads (`drawPlainReticle()`, L295-315) |

**State update flow** (`handleGameStateUpdate`, L57-162):
1. For `fullUpdate`: Remove objects not in payload (L60-66)
2. Create new `GameObject` instances by `objectType` (L69-108)
3. Update existing objects with `setServerState()` (L109-115)
4. Process events: object_created, object_destroyed, player_died, collision (L131-156). One that names an object the client does not hold is ignored
5. Store training info for overlay (L158-161)

### Aim ([Aim.js](../../frontend/public/Aim.js))

The current player's aim is the angle in radians from where the player is drawn to the pointer, 0 along +x and positive down the screen. `animate()` runs these in order each frame:

1. `updateAim()` (GameModule.js) stores the pointer, converted from the last mouse position in the window to game coordinates (`toGameCoordinates()`), so a resized or moved canvas does not leave it off the cursor.
2. `GameStateManager.updateAim()`, which it then calls, computes the aim from the stored pointer, so it stays on the pointer while the player runs or falls under a still mouse.
3. `sendDirection()` sends it as `ClientState` when `shouldSendAim()` (Aim.js L14-19) allows: the pointer position is known, the player exists and is alive, the socket is open, the aim differs from the server's by more than `AIM_SEND_TOLERANCE_RAD` the short way round, and `AIM_SEND_INTERVAL_MS` has passed since the last send.
4. `updateCanvasScale()` and `render()` draw the frame. `drawReticle()` marks the stored pointer, so the reticle shows exactly where the aim points. While it shows, `updateCursor()` hides the system cursor over the canvas. Spectators get no reticle and keep the cursor.

Comparing with the `dir` last received, rather than sending on mouse moves, restores the aim after a spawn or respawn, when the server resets it to straight up.

**Aim before a dash.** With no direction key held, a dash follows the aim the server has, which can be 50 ms old. So just before the Space key-down, `handleKeyDown()` computes the aim from the latest mouse position and sends it without waiting for the interval. It skips the send only when the aim matches both the server's last state and the last aim sent, since that state can be older than the send.

### AnimationsManager ([AnimationsManager.js](../../frontend/public/AnimationsManager.js))

Manages short-lived animations using a callback pattern.

**Key methods:**

| Method | Location | Purpose |
|--------|----------|---------|
| `registerAnimation()` | L17-20 | Add animation function to active set |
| `createCollisionAnimation()` | L22-37 | Creates collision effect at position, only used with `DEV_MODE` on |
| `createBlinkAnimation()` | L45-70 | Creates blinking effect for object |
| `render()` | L76-85 | Renders active animations, removes completed ones |

### GameObject Classes ([game_objects/](../../frontend/public/game_objects/))

Base class hierarchy with dual state management:

```
GameObject                        # Server/client state separation (L12-63)
└── GameObjectWithPosition        # Position + direction interpolation (L65-136)
    ├── PlayerGameObject          # Archer + name + arrow icons + shot indicator
    ├── BulletGameObject          # Fast projectile with trajectory
    ├── ArrowGameObject           # Grounded/flying arrow
    └── BlockGameObject           # Static polygon, drawn by BlockLayer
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
- Other players turn toward the server direction the short way round: `wrapAngle()` (Aim.js L4-6) wraps the difference into [-π, π] in constant time, since the server accepts any finite direction
- An update without a `dir` keeps the last direction
- Arrow sprites do not use it: they point along the exact `dir` last received

### Individual Game Objects

| Class | File | Purpose |
|-------|------|---------|
| **PlayerGameObject** | [PlayerGameObject.js](../../frontend/public/game_objects/PlayerGameObject.js) | Renders as an archer (`drawArcher()`, L160-188, see Player sprite below) tinted by `getPlayerColor()` (L86-97), which turns the player ID into a hue at a fixed saturation and lightness, or with most of that colour gone while it is committed (see Dash and commitment below). Around and above it: the shot indicator (see below), the name, and an icon per arrow (L221-228). Only the current player gets a marker above its name and a short dotted line from the bow at the exact aim (L231-241). Death animation with blinking where the player died (L376-401): `setServerState()` ignores the velocity of a dead player, which a full update reports as falling. |
| **BulletGameObject** | [BulletGameObject.js](../../frontend/public/game_objects/BulletGameObject.js) | Create animation shows predicted trajectory (L6-24). Destroy animation shows expanding red circle (L26-44). |
| **ArrowGameObject** | [ArrowGameObject.js](../../frontend/public/game_objects/ArrowGameObject.js) | Renders as a sprite with its tail at the position and its tip 20 px ahead (L37-43), like the server's hitbox, turned to the last `dir` the server sent. A landed arrow's state has no `dir`, so it keeps that angle, and one first seen landed points straight down (L9-17). Destroy animation shows an expanding 'X' for `ARROW_DESTROY_ANIMATION_TIME` (L90-117). |
| **BlockGameObject** | [BlockGameObject.js](../../frontend/public/game_objects/BlockGameObject.js) | Static polygon from a points array. Keeps the base class's empty `render()`: `BlockLayer` tiles it, or calls `drawFlat()` (L6-18) for a flat green fill. No animations. |

### Sprites ([Sprites.js](../../frontend/public/Sprites.js))

The art is three PNG sheets in `frontend/public/sprites/`, at one image pixel per **art pixel**, with every pixel fully opaque or fully transparent. An art pixel is drawn as 2×2 canvas pixels in game coordinates (`ART_SCALE`), without smoothing. `FRAMES` (L16-41) names each sprite's rectangle in its sheet.

The shared `sprites` instance:

| Method | Location | Purpose |
|--------|----------|---------|
| `load()` | L52-61 | Starts loading the sheets, once, from `Game.initGame()`. A sheet that fails logs one error |
| `isLoaded()` | L63-65 | Whether the named sheets can be drawn |
| `draw()` | L69-87 | Draws a frame, optionally mirrored or tinted |
| `tintedFrame()` | L89-108 | A frame multiplied by a colour, cached per frame and colour |
| `reset()` | L111-113 | Drops the tinted frames, from `GameStateManager.reset()` |

**Plain-shape fallback.** The game never waits for art. Until a sheet loads, or if it fails, whatever needs it draws a plain shape: a circle with velocity and aim lines for a player (which needs both `player.png` and `items.png`), a triangle or 'X' for an arrow, a ring with ticks for the reticle, a flat green polygon for a block.

`nginx.conf` serves `.png` with `Cache-Control: no-cache`, so browsers check for a new sheet on each load and new code does not draw an old sheet.

### Player sprite ([PlayerPose.js](../../frontend/public/PlayerPose.js))

The archer is 20×20 art pixels, centred on the player's position like its hitbox. Legs show how the player moves, and head, torso and bow show where it aims, so the two can face opposite ways.

- **Legs** show a pose: idle, run (4 frames), rise or fall. They face the direction of travel, or the body's side when `dx` is 0.
- **Head and torso** face the left or right half of the aim (`bodySide()`, L56-59). Within `PLAYER_SIDE_MIN_COS` of vertical they keep their last side.
- **Bow and arm** turn around the player's position to the nearest of 32 angles (`snapAim()`, L62-65). While the shot indicator is charging, the string is drawn back in three steps, the last at full charge (`bowPullStep()`, L69-73).

**Pose rule** (`nextPose()`, L16-39). A player that dashes (`dsh`) or has made an air move since it touched ground (`jc` above 0) is in the air or about to be. A player that walked off a ledge has neither, and `dy` alone misleads: it flickers between 0 and about 14 px/s on a standing player, and stays within ±30 px/s for about 85 ms at the top of a jump. So the pose is worked out from the state, the previous pose and the time:

1. `|dy|` above `PLAYER_AIRBORNE_SPEED_PX_SEC` (30) means airborne: rise or fall by its sign.
2. Within that range, a dashing player shows rise, also along the ground, and one with `jc` above 0 keeps its last airborne pose, or rise if it had none. So neither ever shows idle or run.
3. After a dash or an air move, a player lands as soon as `dsh` is false and `jc` is back to 0. A player airborne without either, such as one that walked off a ledge, lands when `dy` goes from falling to within that range, or has stayed within it for `PLAYER_LANDED_AFTER_MS` (200).
4. A player that is not airborne runs when `dx` is not 0, and is idle otherwise.

A state without `dsh` counts as not dashing, and one without `jc` as 0.

### Dash and commitment ([PlayerGameObject.js](../../frontend/public/game_objects/PlayerGameObject.js))

The server decides both (see [backend.md](backend.md#player)); every client draws them for every player from its state.

- **Dash trail.** While `dsh` is true, `recordDashTrail()` (L212-217) keeps the figure just drawn (legs, head and torso, without the bow) at most every `DASH_TRAIL_INTERVAL_MS` (40), the last `DASH_TRAIL_COPIES` (3) of them. `drawDashTrail()` (L200-208) draws them under the player, each fading out over `DASH_TRAIL_FADE_MS` (200) from when it was kept, so the trail is gone 0.2 s after the dash. Copies stand only where the player was drawn, so a move across the room's wrap line leaves none in between. A death clears them.
- **Faded tint.** A player is committed while `jc` is at least `PLAYER_MAX_AIR_MOVES` (2), the server's `PlayerMaxJumps`: it cannot steer until it lands. Meanwhile `getBodyColor()` (L100-104) tints it in its own hue at `PLAYER_COMMITTED_SATURATION_PCT`, one more tinted frame per player in the sprite cache. Its name, arrow icons and shot indicator do not change.

Until the sprites load, the plain circle has the same tint and no trail.

### Blocks and backdrop ([BlockLayer.js](../../frontend/public/BlockLayer.js))

`BlockLayer` draws a plain backdrop and every block once to an offscreen canvas, which `render()` (L49-60) copies to the screen each frame. It redraws only when the blocks' points or the canvas size change, or the tile sheet loads, so the periodic full update does not redraw it.

Each 20 px cell of a block is a 10×10 art pixel stone tile. The server merges cells into rectangles, so one platform can be several blocks: `tileCells()` (L31-39) puts grass on a cell only when no block has the cell above it. `gridCells()` (L6-27) returns null for a block that is not a rectangle on the grid, and it gets a flat fill instead.

### Shot indicator ([PlayerGameObject.js](../../frontend/public/game_objects/PlayerGameObject.js))

Every player, the current one and every other, draws an arc around its body that shows the state of its shot. The server is authoritative: it breaks a shot held `ArrowOverchargeBreakSec` past full charge and starts a shot cooldown (`sht`, `shts` and `shcd` in the player's state; see [backend.md](backend.md)). The indicator only draws it.

| State | Drawn as |
|-------|----------|
| Charging | An arc in the charging colour that fills clockwise from the top over `SHOT_FULL_CHARGE_SEC` |
| Full charge | The arc turns the warning colour and drains over `SHOT_OVERCHARGE_BREAK_SEC`, counting down to the break |
| Broken | A solid ring and cross for `SHOT_INDICATOR_BROKEN_FLASH_SEC`, then a muted cooldown arc that drains until `SHOT_BREAK_COOLDOWN_SEC` after the break |

**Timed from observed transitions.** `shts` and `shcd` are server milliseconds and the client has no reading of the server's clock, so the indicator times each state from when the client sees the transition (`performance.now()`), off by network latency. `setServerState()` (L33-44) hands each update to `updateShotIndicator()` (L48-61): `sht` going true starts the charging state, and `sht` going false starts the broken state when `isShotBreak()` (L70-78) recognises a break (its comment gives the rule, including the room-reset guard); any other end of the shot removes the indicator. The first state seen for a player only sets a baseline, so a player seen mid-charge or mid-cooldown shows nothing until its next transition.

`renderShotIndicator()` (L302-337) draws the current state each frame, before the name and arrow count, with `drawIndicatorArc()` (L341-356) and `drawBrokenFlash()` (L359-374). It is not an `AnimationsManager` effect because a break has no server event to start one.

### Constants ([Constants.js](../../frontend/public/Constants.js))

Game timing and rendering constants:
- `BULLET_SPEED_PX_SEC = 1024.0` (L2)
- `BULLET_LIFETIME_SEC = 0.05` (L4)
- `ARROW_DESTROY_ANIMATION_TIME = 0.2` (L7)
- `PLAYER_DIED_ANIMATION_TIME_SEC = 3.0` (L9)
- `COLLISION_ANIMATION_TIME_SEC = 0.5` (L12)
- Player sprite settings (L14-19, L31-41): pose rule, bow angles, colour saturation and lightness, also of a committed player, aim line
- Air moves (L23): `PLAYER_MAX_AIR_MOVES = 2`, mirroring the server's `PlayerMaxJumps`
- Dash trail settings (L26-29): number of copies, interval, fade time, opacity
- Backdrop colour and block cell size (L43-44)
- Shot timing (L46-52): `SHOT_FULL_CHARGE_SEC = 2.0`, `SHOT_OVERCHARGE_BREAK_SEC = 1.0`, `SHOT_BREAK_COOLDOWN_SEC = 1.0`, mirroring the server's `ArrowMaxPowerTimeSec`, `ArrowOverchargeBreakSec` and `ArrowBreakCooldownSec`
- Shot indicator settings (L54-62): ring offset and width, colours, broken flash time
- Aim sending (L64-66): `AIM_SEND_INTERVAL_MS = 50`, `AIM_SEND_TOLERANCE_RAD = 0.01`
- Spectator text settings (L68-72)
- Training overlay settings (L74-79)
- Plain reticle settings (L81-87): size, line and outline widths, colours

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
| `RejoinGame` | `{roomId, playerId, playerToken}` | GameModule.js:426-430 |
| `Key` | `{key: "W"/"A"/"S"/"D"/"SPACE", isDown: bool}` | GameModule.js:451, 466 |
| `Click` | `{x, y, isDown, button}` (0=left, 2=right) | GameModule.js:495, 503 |
| `ClientState` | `{dir}` (aim in radians), while the server's aim for the living player differs, at most every 50 ms, or at once before a Space press (see Aim) | GameModule.js:538 |
| `ExitGame` | `{}` | GameModule.js:288 |

**Server -> Client:**

| Type | Handler | Purpose |
|------|---------|---------|
| `RejoinGameResponse` | L342-374 | Auth confirmation, room/player info |
| `GameState` | L376-378 | Object states + events + training info |
| `Spectators` | L380-382 | Spectator list update |
| `ExitGameResponse` | L384-386 | Exit confirmation |
| `Error` | L388-394 | Error message |

### Session State via URL

Game session data passed as query parameters (survives page refresh):

```
/game?roomId=...&playerId=...&playerToken=...&roomCode=...
      &canvasSizeX=...&canvasSizeY=...&isSpectator=...
      &trainingMode=...&tickMultiplier=...
```

## Rendering

### Render Loop

60 FPS via `requestAnimationFrame` ([GameModule.js:560-569](../../frontend/public/GameModule.js#L560-L569)):

```javascript
animate(timestamp) {
    if (!this.isRunning) return;
    this.updateAim(timestamp);
    this.sendDirection(timestamp);
    this.updateCanvasScale();
    this.updateCursor();
    this.gameStateManager.render(this.ctx, timestamp);
    this.animationFrame = requestAnimationFrame(this.animate);
}
```

### Render Order ([GameStateManager.js:170-183](../../frontend/public/GameStateManager.js#L170-L183))

1. Copy the cached backdrop and block layer (L172-173), which covers the whole canvas
2. Render all other game objects (L175-177)
3. Render animations (L178)
4. Draw spectator list - top-left (L180)
5. Draw training info overlay - top-right (L181)
6. Draw the reticle at the pointer (L182), over everything else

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
    BACKEND_WS_URL: "ws://localhost:4000",
    DEV_MODE: "false"
};
```

`DEV_MODE` is the string `"true"` or `"false"` (default), read by `isDevMode()` ([DevMode.js](../../frontend/public/DevMode.js)). When true, the client draws `collision` events, the points where blocks stop players. `docker-compose.yaml` writes its own `config.js`, with the value from `task compose DEV_MODE=...`. The k8s manifests leave it out, so it is off there.

## Quick Reference

### Key Code Locations

| Area | File | Lines | Notes |
|------|------|-------|-------|
| Game singleton | GameModule.js | 26-92 | Constructor, properties |
| WebSocket connect | GameModule.js | 234-283 | Connection with auto-reconnect |
| Message routing | GameModule.js | 315-340 | handleMessage switch |
| State updates | GameStateManager.js | 57-162 | handleGameStateUpdate |
| Canvas rendering | GameStateManager.js | 170-183 | render method |
| Sprite frames and drawing | Sprites.js | 16-117 | FRAMES, sprites |
| Player pose rule | PlayerPose.js | 16-39 | nextPose |
| Backdrop and blocks | BlockLayer.js | 43-84 | BlockLayer |
| Position interp | GameObject.js | 84-103 | interpPosition |
| Direction interp | GameObject.js | 105-135 | interpDirection |
| Aim send decision | Aim.js | 14-19 | shouldSendAim |
| React-game bridge | GameWrapper.js | 20-54 | useEffect init |
| Create game form | LandingPage.js | 37-61 | handleCreateGame |
| Join game form | LandingPage.js | 63-97 | handleJoinGame |
| URL param extraction | GamePage.js | 14-25 | Query params parsing |

### Extension Points

| To add... | Modify |
|-----------|--------|
| New game object type | Create class in `public/game_objects/`, add case in GameStateManager.js:75-107 |
| New WebSocket message | Add case in GameModule.js:handleMessage (L318-336), add handler method |
| New REST endpoint | Add function to src/Api.js |
| New page/route | Add component to src/pages/, add Route in App.js:11-14 |
| Game constants | Update public/Constants.js |
| New animation type | Add method to AnimationsManager.js |
| Sprite art | Edit the sheet in `public/sprites/` with a pixel-art tool. Keep one image pixel per art pixel, with no partly transparent pixels, and draw things facing right |
| New sprite frame | Draw it in a free area of a sheet (or enlarge the sheet), name its rectangle in `FRAMES` (Sprites.js:16-41), and draw it with `sprites.draw()`. `task fe:test:unit` checks that it fits the sheet |
