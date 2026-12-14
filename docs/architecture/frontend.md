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
│   ├── KillEffects.js              # A kill's particles, shake and hit-pause, reduced motion
│   ├── KillFeed.js                 # Who killed whom, at the top right
│   ├── MatchScore.js               # Score of a match at the top centre, when a round starts
│   ├── PlayerName.js               # Cuts a name for the kill feed and the score
│   ├── Sounds.js                   # Sounds made with the Web Audio API, mute
│   ├── Constants.js                # Game timing/rendering constants
│   ├── Aim.js                      # Angle wrapping, when to send the aim
│   ├── Gamepad.js                  # Turns an Xbox controller's state into held controls
│   ├── Sprites.js                  # Sprite sheets: frame names, loading, drawing, tinting
│   ├── ItemKinds.js                # How each kind of item is drawn
│   ├── PlayerPose.js               # What a player's sprite shows, from its state
│   ├── BlockLayer.js               # Cached backdrop and tiled blocks
│   ├── sprites/                    # Sprite sheets, the art's only source
│   │   ├── player.png              # Legs, head and torso, tinted hood and tunic
│   │   ├── items.png               # Bow, arrow, special arrow, arrow icon, marker, reticle, bomb, bomb icon
│   │   └── tiles.png               # Stone, stone with grass
│   └── game_objects/
│       ├── GameObject.js           # Base class with state management
│       ├── PlayerGameObject.js     # Player rendering + interpolation
│       ├── BulletGameObject.js     # Bullet projectiles
│       ├── ArrowGameObject.js      # Collectable arrows
│       ├── ItemGameObject.js       # Items that lie in the arena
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
│   ├── fake-game.mjs               # The shared game with a player and a socket that records
│   ├── fake-browser.mjs            # Canvas, Web Audio and other browser stand-ins, clock
│   ├── aim.test.mjs
│   ├── bomb.test.mjs
│   ├── game-object.test.mjs
│   ├── gamepad.test.mjs
│   ├── game-state-manager.test.mjs
│   ├── index-html.test.mjs
│   ├── input.test.mjs
│   ├── kill-effects.test.mjs
│   ├── kill-feed.test.mjs
│   ├── match-score.test.mjs
│   ├── player-game-object.test.mjs
│   ├── sounds.test.mjs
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
│  │  - Keyboard (WASD, Space, M), mouse + Xbox controller input ││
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

**Key properties** (lines 33-108):
- `canvas`, `ctx` - Canvas element and 2D context
- `gameStateManager` - GameStateManager instance
- `keysPressed` - Map of the held keys, by the names sent to the server (`W`, `A`, `S`, `D`, `SPACE`), to the devices that hold each one (keyboard, pad), in the order they were pressed
- `padState` - What the controller did in the last frame, null while it is not read
- `socket`, `wsConnected` - WebSocket connection state
- `playerInfo`, `roomInfo` - Current session data

**Key methods:**

| Method | Location | Purpose |
|--------|----------|---------|
| `initConnection()` | L110-113 | Opens WebSocket to backend |
| `initGame()` | L116-181 | Binds canvas, sets up input handlers, starts render loop |
| `connect()` | L252-301 | WebSocket connection with auto-reconnect (2s backoff) |
| `handleMessage()` | L333-358 | Routes incoming messages by type |
| `animate()` | L708-721 | requestAnimationFrame render loop |
| `exitGame()` | L303-309 | Cleanup and disconnect |
| `rejoinGame()` | L435-454 | Send RejoinGame message to server |

**Input handling** (lines 472-687):
- `handleKeyDown/Up` (L480-509) - W, A, S, D and Space (sent as `SPACE`) -> one `Key` WebSocket message per press and per release, without auto-repeat. Space neither scrolls the page nor presses a focused button. These presses are ignored once the canvas has left the page. M mutes or unmutes (see Sounds below)
- `pressKey/releaseKey` (L519-532) - Press or release a key for one device. The server holds one state per key, so a key is sent as pressed by the first device that holds it, and as released once none does
- `handleBlur` (L513-516) - When the window loses focus, releases every key of the keyboard and loses the pad (see Controller below). The key-ups would otherwise be lost, and the server steers by the keys it believes are held
- `resendMoveKeys` (L541-545) - When a round starts, sends a key-down for A and D if any device holds them (see Match score below)
- `handleCanvasMouseMove` (L557-561) - Stores the mouse position in the window (`mousePosition`) and makes the mouse the aim device (`aimWithMouse()`, L563-566)
- `handleCanvasMouseDown/Up` (L568-587) - `Click` WebSocket message with position and button, through `startDraw()`, `releaseDraw()` and `catchOrCancel()` (L590-602), which the pad calls too
- `updatePad` (L616-627), `sendPadChanges` (L630-639), `losePad` (L643-647) - Controller input (see Controller below)
- `sendDirection` (L673-687) - Current player's aim -> `ClientState` WebSocket message, called each frame and before each Space press (see Aim below)

**Controller** ([Gamepad.js](../../frontend/public/Gamepad.js)). The client sends the same messages for a controller as for the keyboard and the mouse, so the server does not know of it. `animate()` runs these each frame:

1. `updatePad()` takes the first connected controller with the standard mapping (`findPad()`), and only while the canvas is on the page, the client has a current player and the window has focus. `readPad()` (Gamepad.js) compares it with the last frame. The left stick and the triggers are pressed at one level and released below a lower one (the `PAD_*` constants), so one that wavers sends nothing more. The right stick has a single threshold, `PAD_AIM_PRESS`. The `CONTROLS` table in Gamepad.js says what each control does.
2. The aim is updated and sent, at once if the frame presses a dash (see Aim below).
3. `sendPadChanges()` sends the rest of what changed: key releases, then A, D and S, W, Space, and clicks last. A dash therefore follows the direction pushed in the same frame.

A control that is held when the reading starts counts only after it has been released. That covers the window getting focus back, a reconnect, and the press that first makes the browser report the controller.

When the controller disconnects, or the window loses focus, or the canvas leaves the page, `losePad()` releases the keys it holds. If it holds a draw, it sends the right click that cancels the shot, since the release would shoot. If the server had already ended that shot, the click opens a catch window instead.

Browsers report a controller only after a button on it has been pressed, and some only on HTTPS and `localhost`. Without one, or where reading it throws, the keyboard and the mouse work alone.

### GameStateManager ([GameStateManager.js](../../frontend/public/GameStateManager.js))

Manages game object instances, processes server updates, and renders to canvas.

**Key properties** (lines 16-53):
- `gameObjects` - Map of objectId -> GameObject instance
- `spectators` - List of spectator names
- `trainingInfo` - Training mode overlay data
- `match` - How the match stands, null in free play (see Match score below)
- `currentPlayerObjectId` - Player's own object ID
- `pointer` - Where the reticle is in game coordinates, updated each frame: the mouse position, or a point along the controller's aim. Null until the player aims and after `reset()`
- `aimAngle` - The angle a controller aims at, null while the mouse aims (see Aim below)
- `aimOrigin` - Where the player was drawn when its aim was last computed
- `animationManager` - AnimationsManager instance
- `blockLayer` - BlockLayer instance (see Blocks and backdrop below)
- `impact` - Impact instance, the shake and hit-pause of the last kill (see Kill effects below)
- `killFeed` - KillFeed instance (see Kill feed below)
- `sounds` - SoundPlayer instance (see Sounds below)

**Key methods:**

| Method | Location | Purpose |
|--------|----------|---------|
| `handleGameStateUpdate()` | L122-258 | Processes full/partial state updates, creates/updates/destroys objects |
| `handlePlayerDied()` | L260-274 | Starts everything that shows a kill: the blink, the particles, the kill feed line, the sound, the shake and the hit-pause |
| `render()` | L294-305 | Draws the world, then the overlays and the reticle. Also plays the full charge sounds that are due (`playFullChargeSounds()`, L308-314) |
| `renderWorld()` | L318-338 | Draws the world, or the picture held during a hit-pause |
| `drawWorld()` | L341-360 | Draws the cached backdrop and blocks, then objects and animations, all moved by the shake |
| `handleMouseMove()` | L423-426 | Stores the pointer position and lets the mouse aim |
| `handlePadAim()` | L434-438 | Lets the controller aim, at an angle or at the aim the player has |
| `endPadAim()` | L441-443 | Lets the mouse aim again, called by `aimWithMouse()` when the mouse moves or a button of it is pressed |
| `updateAim()` | L448-461 | Points the current player at the pointer or along the controller's angle, each frame |
| `pointAlongAim()` | L465-471 | The point at a distance from the player along its aim |
| `getAimState()` | L475-484 | Current player's aim, the server's aim for it, and whether it is alive |
| `drawSpectators()` | L362-376 | Renders spectator list (top-left) |
| `drawTrainingInfo()` | L379-421 | Renders training mode overlay (top-right) and returns where it ends, so that the kill feed starts below it |
| `isReticleShown()` | L493-495 | Whether there is a pointer position and a current player to aim |
| `drawReticle()` | L498-508 | Draws the reticle at the pointer, or a plain ring until `items.png` loads (`drawPlainReticle()`, L510-530) |

**State update flow** (`handleGameStateUpdate`, L122-258):
Steps 1 to 3, and the removal by `object_destroyed` in step 5, skip an object that a newer message has been applied to, and step 6 skips training info or a match older than the one shown (see [Order of updates](#order-of-updates)).

1. For `fullUpdate`: Remove objects not in payload, except those that an `object_destroyed` event of the same message names, which step 5 removes (L125-134)
2. Create new `GameObject` instances by `objectType` (L137-185)
3. Update existing objects with `setServerState()`, and play the sounds of the change (L186-197)
4. Record the message's `seq` (`recordUpdateOrder()`, L213)
5. Process events: object_created, object_destroyed, player_died, arrow_caught, explosion, collision (L215-245). One that names an object the client does not hold is ignored, except that a kill of an unknown player still gets its line, sound, shake and hit-pause, and a catch by an unknown player its flash. An explosion names no object
6. Store training info for overlay (L247-251), and how the match stands for the score (L253-257)

### Aim ([Aim.js](../../frontend/public/Aim.js))

The current player's aim is an angle in radians, 0 along +x and positive down the screen. With the mouse it is the angle from where the player is drawn to the pointer. With a controller it is the angle of the right stick (see Aim device below). `animate()` runs these in order each frame:

1. `updateAim()` (GameModule.js) stores the pointer, converted from the last mouse position in the window to game coordinates (`toGameCoordinates()`), so a resized or moved canvas does not leave it off the cursor. While the controller aims it leaves the mouse out.
2. `GameStateManager.updateAim()`, which it then calls, computes the aim from the stored pointer, so it stays on the pointer while the player runs or falls under a still mouse. While the controller aims, it takes the stick's angle and places the pointer `PAD_RETICLE_DISTANCE_PX` (120) from the player along it.
3. `sendDirection()` sends it as `ClientState` when `shouldSendAim()` (Aim.js L14-19) allows: the pointer position is known, the player exists and is alive, the socket is open, the aim differs from the server's by more than `AIM_SEND_TOLERANCE_RAD` the short way round, and `AIM_SEND_INTERVAL_MS` has passed since the last send.
4. `updateCanvasScale()` and `render()` draw the frame. `drawReticle()` marks the stored pointer, so the reticle shows exactly where the aim points. While it shows, `updateCursor()` hides the system cursor over the canvas. Spectators get no reticle and keep the cursor.

Comparing with the `dir` last received, rather than sending on mouse moves, restores the aim after a spawn or respawn, when the server resets it to straight up.

**Aim device.** The device used last aims. Moving the mouse or pressing one of its buttons makes it the mouse. Pressing any button or trigger of the controller, or holding its right stick past the threshold, makes it the controller. `aimAngle` then keeps the last angle when the stick is let go, also while the player moves. A change to the controller by a button starts at the angle the player has, or before any aim the one the server has, so the aim does not jump.

**Shooting with a controller.** The server drops a draw whose click is outside the room, so the controller's draw sends the middle of the room. On release the server shoots from its own position of the player towards the click. That position can differ from the drawn one, by the width of the room just after the player wrapped around it, and a near point would turn the arrow. So the release sends a point `PAD_SHOT_DISTANCE_PX` (100,000) from the player along the aim: a wrap then changes the direction by about 0.5°, and the usual few pixels by next to nothing.

**Aim before a dash.** With no direction key held, a dash follows the aim the server has, which can be 50 ms old. So just before the Space key-down, `handleKeyDown()` computes the aim anew and sends it without waiting for the interval, and `animate()` does the same for a controller's dash. It skips the send only when the aim matches both the server's last state and the last aim sent, since that state can be older than the send.

### AnimationsManager ([AnimationsManager.js](../../frontend/public/AnimationsManager.js))

Holds short effects, as callbacks that draw a frame and return whether they go on. An **effect** is something drawn or played because of a change in the game, with no influence on it: the server decides the game, and effects never delay or change what the client sends. The effects that are not animations are the quiver of an arrow, which is part of how the arrow is drawn, the shake and the hit-pause, which change how the whole world is drawn, and the sounds.

**Key methods:**

| Method | Location | Purpose |
|--------|----------|---------|
| `createCatchFlash()` | L8-26 | Returns the flash of a caught arrow, see Catch ring and flash below. A function of the module |
| `createExplosionRing()` | L30-51 | Returns the ring of an explosion, see Bombs below. A function of the module |
| `registerAnimation()` | L63-66 | Add animation function to active set |
| `createCollisionAnimation()` | L68-83 | Creates collision effect at position, only used with `DEV_MODE` on |
| `createBlinkAnimation()` | L91-116 | Creates blinking effect for object |
| `render()` | L122-131 | Renders active animations, removes completed ones |

### GameObject Classes ([game_objects/](../../frontend/public/game_objects/))

Base class hierarchy with dual state management:

```
GameObject                        # Server/client state separation (L12-74)
├── ItemGameObject                # Item that bobs in place
└── GameObjectWithPosition        # Position + direction interpolation (L76-147)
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
- `changeSounds()`, `soundPlayerId()` (L58-65) - The sounds of a change of server state, and the player who causes them (see Sounds below)

**Position interpolation** ([GameObject.js:95-114](../../frontend/public/game_objects/GameObject.js#L95-L114)):
- Lerps toward server position with configurable speed
- Applies velocity prediction for smooth motion between updates
- Returns `{predictedX, predictedY}` for rendering

**Direction interpolation** ([GameObject.js:116-146](../../frontend/public/game_objects/GameObject.js#L116-L146)):
- Current player uses client-side direction (immediate mouse and controller response)
- Other players turn toward the server direction the short way round: `wrapAngle()` (Aim.js L4-6) wraps the difference into [-π, π] in constant time, since the server accepts any finite direction
- An update without a `dir` keeps the last direction
- Arrow sprites do not use it: they point along the exact `dir` last received

### Individual Game Objects

| Class | File | Purpose |
|-------|------|---------|
| **PlayerGameObject** | [PlayerGameObject.js](../../frontend/public/game_objects/PlayerGameObject.js) | Renders as an archer (`drawArcher()`, L228-256, see Player sprite below) tinted by `getPlayerColor()` (L162-164), which turns the player ID into a hue at a fixed saturation and lightness, or with most of that colour gone while it is committed (see Dash and commitment below). Around and above it: the shot indicator (see below), the name, and an icon per arrow (L289-309). Only the current player gets a marker above its name and a short dotted line from the bow at the exact aim (L312-322). Death animation with blinking where the player died, for 3 s or until the player lives again (L481-508): `setServerState()` ignores the velocity of a dead player, which a full update reports as falling. |
| **BulletGameObject** | [BulletGameObject.js](../../frontend/public/game_objects/BulletGameObject.js) | Create animation shows predicted trajectory (L6-24). Destroy animation shows expanding red circle (L26-44). |
| **ArrowGameObject** | [ArrowGameObject.js](../../frontend/public/game_objects/ArrowGameObject.js) | Renders as a sprite with its tail at the position and its tip 20 px ahead (L60-77), like the server's hitbox, turned to the last `dir` the server sent. A landed arrow's state has no `dir`, so it keeps that angle, and one first seen landed points straight down (L10-12, kept by `setServerState()`, L18-24). One seen landing **quivers**: `quiverAngle()` (L81-86) turns it by up to `ARROW_QUIVER_MAX_RAD` (8 degrees) around its tip, settling within `ARROW_QUIVER_TIME_SEC` (0.25 s). Destroy animation shows an expanding 'X' for `ARROW_DESTROY_ANIMATION_TIME` (L133-160). |
| **ItemGameObject** | [ItemGameObject.js](../../frontend/public/game_objects/ItemGameObject.js) | An item that lies in the arena, drawn by its kind (see Bombs below). No animations. |
| **BlockGameObject** | [BlockGameObject.js](../../frontend/public/game_objects/BlockGameObject.js) | Static polygon from a points array. Keeps the base class's empty `render()`: `BlockLayer` tiles it, or calls `drawFlat()` (L6-18) for a flat green fill. No animations. |

### Sprites ([Sprites.js](../../frontend/public/Sprites.js))

The art is three PNG sheets in `frontend/public/sprites/`, at one image pixel per **art pixel**, with every pixel fully opaque or fully transparent. An art pixel is drawn as 2×2 canvas pixels in game coordinates (`ART_SCALE`), without smoothing. `FRAMES` (L16-44) names each sprite's rectangle in its sheet.

The shared `sprites` instance:

| Method | Location | Purpose |
|--------|----------|---------|
| `load()` | L55-64 | Starts loading the sheets, once, from `Game.initGame()`. A sheet that fails logs one error |
| `isLoaded()` | L66-68 | Whether the named sheets can be drawn |
| `draw()` | L72-90 | Draws a frame, optionally mirrored or tinted |
| `tintedFrame()` | L92-111 | A frame multiplied by a colour, cached per frame and colour |
| `reset()` | L114-116 | Drops the tinted frames, from `GameStateManager.reset()` |

**Plain-shape fallback.** The game never waits for art. Until a sheet loads, or if it fails, whatever needs it draws a plain shape: a circle with velocity and aim lines for a player (which needs both `player.png` and `items.png`), a triangle or 'X' for an arrow, a ring with ticks for the reticle, a disc with a fuse for a bomb, a disc with a rim for an item of an unknown kind (also once the sheets are loaded), a flat green polygon for a block.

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

- **Dash trail.** While `dsh` is true, `recordDashTrail()` (L280-285) keeps the figure just drawn (legs, head and torso, without the bow) at most every `DASH_TRAIL_INTERVAL_MS` (40), the last `DASH_TRAIL_COPIES` (3) of them. `drawDashTrail()` (L268-276) draws them under the player, each fading out over `DASH_TRAIL_FADE_MS` (200) from when it was kept, so the trail is gone 0.2 s after the dash. Copies stand only where the player was drawn, so a move across the room's wrap line leaves none in between. A death clears them.
- **Faded tint.** A player is committed while `jc` is at least `PLAYER_MAX_AIR_MOVES` (2), the server's `PlayerMaxJumps`: it cannot steer until it lands or kicks off a wall. Meanwhile `getBodyColor()` (L167-171) tints it in its own hue at `PLAYER_COMMITTED_SATURATION_PCT`, one more tinted frame per player in the sprite cache. Its name, arrow icons and shot indicator do not change.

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

**Timed from observed transitions.** `shts` and `shcd` are server milliseconds and the client has no reading of the server's clock, so the indicator times each state from when the client sees the transition (`performance.now()`), off by network latency. `setServerState()` (L54-66) hands each update to `updateShotIndicator()` (L70-83): `sht` going true starts the charging state, and `sht` going false starts the broken state when `isShotBreak()` (L117-125) recognises a break (its comment gives the rule, including the room-reset guard); any other end of the shot removes the indicator. The first state seen for a player only sets a baseline, so a player seen mid-charge or mid-cooldown shows nothing until its next transition.

`renderShotIndicator()` (L407-442) draws the current state each frame, before the name and arrow count, with `drawIndicatorArc()` (L446-461) and `drawBrokenFlash()` (L464-479). It is not an `AnimationsManager` effect because a break has no server event to start one.

### Catch ring and flash ([PlayerGameObject.js](../../frontend/public/game_objects/PlayerGameObject.js))

A right click while not drawing opens the server's catch window (see [backend.md](backend.md#player), Catching). The client draws what the state says, `cth` (window open) and `ccd` (cooldown end):

- **Ring.** While `cth` is true, a player shows a full ring `CATCH_RING_OFFSET` px outside its body, inside the shot indicator's, for every viewer. `renderCatchRing()` (L386-402) draws it.
- **Cooldown.** After a miss, the current player's ring drains in a muted colour until the cooldown ends. Like the shot indicator it is timed from what the client sees, in `updateCatchIndicator()` (L88-108): it starts when the window closes and ends `CATCH_COOLDOWN_SEC` (0.75 s) after the window opened, so a window that a shot cut short drains for longer. The press sets `ccd` to the cooldown's end and a catch sets it back to the time of the catch, so a window that closes with the `ccd` it opened with was a miss, also with a full quiver. A window already open in the first state seen of a player leaves no cooldown ring.
- **Flash.** An `arrow_caught` event draws a ring that grows from the event's position and fades in `CATCH_FLASH_TIME_SEC` (0.25 s), `createCatchFlash()` in [AnimationsManager.js](../../frontend/public/AnimationsManager.js) (L8-26). It needs no player, so it also shows for one the client does not hold.

A catch that gains an arrow plays the `pickup` sound, like any arrow gained.

### Bombs

The server decides everything about items and bombs (see [backend.md](backend.md#item)). Every client draws them for every player.

`ITEM_KINDS` in [ItemKinds.js](../../frontend/public/ItemKinds.js) has an entry per kind: the frames for the item, for the icon over its holder and for an arrow with its power, and what is drawn without sprites. `itemKind(kind)` looks one up. A kind it does not have, from a newer server, gets a plain marker, a light disc with a rim.

- **Item.** `ItemGameObject` draws the item, which bobs by `ITEM_BOB_PX` (3 px) around its place, which does not move.
- **Holder.** While a player's `itm` is not empty, `drawArrowIcons()` (L289-309) adds a small icon of that kind after its arrow icons, also when it has none.
- **Special arrow.** While an arrow has a `kind`, it is drawn with that kind's `arrowFrame` (`ArrowGameObject.isSpecial()`). A bomb arrow, and one of an unknown kind, has the `specialArrow` frame, a glowing head on red fletching. Another kind can use it too, so it needs no arrow art of its own. Until the sprites load, its triangle is the kind's `arrowPlainColor`, for a bomb `SPECIAL_ARROW_PLAIN_COLOR`, a yellow. Once a bomb arrow has exploded it looks like any other.
- **Explosion.** An `explosion` event draws a ring, faintly filled, that grows to exactly the event's `radius` in `EXPLOSION_GROW_SEC` (0.12 s), so that players learn its reach, and fades until `EXPLOSION_TIME_SEC` (0.3 s). It is `createExplosionRing()` in [AnimationsManager.js](../../frontend/public/AnimationsManager.js) (L30-51).

An explosion and a taken item have no sound of their own; the kills of a blast sound like any other.

### Kill effects ([KillEffects.js](../../frontend/public/KillEffects.js))

A `player_died` event makes a kill felt, on top of the blink of the body:

- **Particles.** `createBurstAnimation()` (L11-32) throws 12 squares in the victim's colour from the event's position. They fall and are gone after `KILL_PARTICLE_TIME_SEC` (0.6 s).
- **Shake.** `Impact.shakeOffset()` (L58-69) moves the world by at most `SHAKE_MAX_PX` (6 px), fading to nothing in `SHAKE_TIME_SEC` (0.25 s). Another kill restarts it and does not add to it. Only what `drawWorld()` draws moves, the names above the players included. The overlays and the reticle stay, and the aim is computed without it. The backdrop colour is first filled over the whole canvas, so the moved world leaves no earlier frame at the edges.
- **Hit-pause.** A few frames held still at a kill, for `HIT_PAUSE_MS` (60 ms), only if the current player is the killer or the victim. `renderWorld()` draws the world once to an offscreen canvas, on the first frame after the kill, and copies that picture until the pause ends. Messages, keys, the aim, the reticle and the overlays go on, and the next frame shows the newest state. A kill during a hit-pause does not make it longer.

**Reduced motion.** While the system asks for less motion (`prefers-reduced-motion`, read by `isReducedMotion()`, L5-7), a kill causes neither a shake nor a hit-pause. The particles and the quiver stay.

### Kill feed ([KillFeed.js](../../frontend/public/KillFeed.js))

The last kills, at the top right, below the training box if there is one. A line shows the killer's name, an arrow and the victim's name, each in the player's colour and cut to `OVERLAY_NAME_LENGTH` (16) characters. It stays for `KILL_FEED_TIME_MS` (4 s), the newest is first, and there are at most `KILL_FEED_MAX_LINES` (4).

`add()` (L19-24) stores the names and colours when the event arrives, so a player who leaves later stays named. A player the client does not hold at that time, such as a killer who has left, is shown as "?".

### Match score ([MatchScore.js](../../frontend/public/MatchScore.js))

In a match room every `GameState` message carries `match` (see [backend.md](backend.md#matches)). `drawMatchScore()` (L25-44) draws it at the top centre, for players and spectators: a line per player with its name, cut to `OVERLAY_NAME_LENGTH` (16) characters, and its wins, in the player's colour. Below them it says that the game waits for a second player, who won the round or the match, or "Draw". In free play there is no `match` and nothing is drawn.

**Round start.** The server forgets the held keys when it places the players. So when `isRoundStart()` (L7-10) finds that a round has started, `Game.resendMoveKeys()` sends a key-down for A and D if they are still held, the last pressed one last, and the player walks on without a new press. W, S and Space are not sent again, since they would act at once.

### Sounds ([Sounds.js](../../frontend/public/Sounds.js))

The sounds come from the change between an object's old and new server state, like the shot indicator, so the server sends nothing for them. `SOUNDS` (L8-38) describes each as layers of tones and filtered noise, which `SoundPlayer` makes with the Web Audio API. There are no sound files.

| Sound | When | Found by |
|-------|------|----------|
| `shot` | `sht` ends and `ac` drops | `PlayerGameObject.changeSounds()` (L127-141) |
| `fullCharge` | A player's shot indicator reaches full charge | `PlayerGameObject.takeFullCharge()` (L146-154), asked each frame |
| `break` | The shot indicator sees a break (`isShotBreak()`) | `PlayerGameObject.changeSounds()` |
| `landing` | An arrow's `ag` becomes true | `ArrowGameObject.changeSounds()` (L30-32) |
| `pickup` | `ac` grows on a player that lives and lived before, and `shcd` did not change (a room reset refills the arrows too, but it also moves `shcd`) | `PlayerGameObject.changeSounds()` |
| `kill` | `player_died` | `GameStateManager.handlePlayerDied()` |

- Every player's sounds play. Those that another player causes are quieter (`SOUND_OTHERS_VOLUME_RATIO`): an arrow's landing is caused by its owner, and a kill by the killer.
- The first state seen of an object makes no sound, so joining a game is silent.
- The same sound does not start twice within `SOUND_REPEAT_MS` (50 ms).
- Browsers allow sound only after a click or a key, so `unlock()` (L52-63) runs on each one on the page, the lobby included, and on each button press of a controller that is read. A browser may still refuse a controller's. Until then, and in a browser without Web Audio, `play()` (L66-76) does nothing.

**Mute.** M and the button below the canvas call `Game.toggleMuted()` (GameModule.js L465-470), which tells React through the `onMutedChange` callback. The choice is kept in `localStorage` under `towerfall.muted`. If it cannot be stored, it holds until the page closes.

### Constants ([Constants.js](../../frontend/public/Constants.js))

Game timing and rendering constants:
- `BULLET_SPEED_PX_SEC = 1024.0` (L2)
- `BULLET_LIFETIME_SEC = 0.05` (L4)
- `ARROW_DESTROY_ANIMATION_TIME = 0.2` (L7)
- `PLAYER_DIED_ANIMATION_TIME_SEC = 3.0` (L9)
- `COLLISION_ANIMATION_TIME_SEC = 0.5` (L12)
- Kill effect settings (L14-24): particles, shake, hit-pause
- Sound settings (L26-29): volume, volume of other players' sounds, repeat time
- Arrow quiver settings (L31-34)
- Player sprite settings (L36-41, L53-63): pose rule, bow angles, colour saturation and lightness, also of a committed player, aim line
- Air moves (L45): `PLAYER_MAX_AIR_MOVES = 2`, mirroring the server's `PlayerMaxJumps`
- Dash trail settings (L48-51): number of copies, interval, fade time, opacity
- Backdrop colour and block cell size (L65-66)
- Shot timing (L68-74): `SHOT_FULL_CHARGE_SEC = 0.8`, `SHOT_OVERCHARGE_BREAK_SEC = 1.0`, `SHOT_BREAK_COOLDOWN_SEC = 1.0`, mirroring the server's `ArrowMaxPowerTimeSec`, `ArrowOverchargeBreakSec` and `ArrowBreakCooldownSec`
- Shot indicator settings (L76-84): ring offset and width, colours, broken flash time
- Catch settings (L86-99): `CATCH_COOLDOWN_SEC = 0.75`, mirroring the server's `PlayerCatchCooldownSec`, ring offset and colours, flash time, sizes and colour
- Item and explosion settings (L101-113): bob, plain shapes, also of an unknown kind, colour of a bomb arrow, times and colours of the ring
- Aim sending (L115-117): `AIM_SEND_INTERVAL_MS = 50`, `AIM_SEND_TOLERANCE_RAD = 0.01`
- Controller settings (L119-131): press and release levels, reticle and shot distances
- Spectator text settings (L133-137)
- Training overlay settings (L139-144)
- Overlay margin and name length (L146-148)
- Match score settings (L150-155)
- Kill feed settings (L157-165)
- Plain reticle settings (L167-173): size, line and outline widths, colours

## React Application

### Routing ([App.js](../../frontend/src/App.js))

Simple two-route setup using BrowserRouter (L9-16):
- `/` -> LandingPage (lobby)
- `/game` -> GamePage (active game)

### LandingPage ([pages/LandingPage.js](../../frontend/src/pages/LandingPage.js))

Game lobby with create/join forms.

**State** (L29-43): activeOption, roomName, roomCode, playerName, roomPassword, isSpectator, error, isLoading, maps, selectedMap, roundsToWin, itemChoice, items, itemsFailed, untickedKinds

**Key functions:**
- `loadMaps()` (L48-64) - Fetches available maps on mount
- `loadItems()` (L67-75) - Fetches the kinds of items on mount
- `handleCreateGame()` (L83-110) - Validates fields, calls API, navigates to /game with query params
- `handleJoinGame()` (L112-146) - Validates fields, calls API, includes training mode params if applicable

**Form fields:**

| Create Game | Join Game |
|-------------|-----------|
| Room Name | Room Code |
| Player Name | Room Password |
| Map Selection | Player Name |
| First to | Join as Spectator checkbox |
| Items | |

**First to** is the number of round wins that wins a match: 3, 5 (preselected) or 10, or free play, which is sent as `roundsToWin: 0`. The name fields take at most 64 characters, the server's limit.

**Items** says which items drop:

| Option | Request |
|--------|---------|
| All items (preselected) | `itemDrops: true` alone, so that kinds added to the server later drop too |
| No items | `itemDrops: false` |
| Select items | `itemDrops: true` and `itemKinds`, the ticked kinds |

"Select items" shows a checkbox for each kind from `getItems()`, with its name and description, all ticked at first. The ticks stay while another option is chosen. With none ticked, "Start Game" is disabled and a hint says why. The option is disabled until the list is there. If the list cannot be loaded a note says so, and the other two options still work.

### GamePage ([pages/GamePage.js](../../frontend/src/pages/GamePage.js))

Container component that extracts URL parameters and renders GameWrapper.

**URL query parameters** (L14-25):
- `roomId`, `playerId`, `playerToken` - Session identifiers (required)
- `canvasSizeX`, `canvasSizeY` - Canvas dimensions (required)
- `roomCode`, `isSpectator` - Optional
- Training mode: `trainingMode`, `tickMultiplier`, `maxGameDurationSec`, `maxKills`

Redirects to `/` if required parameters missing (L28-32).

Below the game a player sees how to connect an Xbox controller, since the browser reports none before a button on it is pressed, and the controls of all devices in a `<details>` that starts collapsed. A spectator sees neither.

### GameWrapper ([components/GameWrapper.js](../../frontend/src/components/GameWrapper.js))

Bridge between React and game engine.

**Props** (L3-14): roomId, playerId, playerToken, canvasSizeX, canvasSizeY, setPlayerName, setRoomName, setRoomCode, setRoomPassword, onExitGame

**Initialization** (L21-76):
- Creates canvas ref
- Calls `window.gameInstance.initGame()` with callbacks for connection status, game info, mute changes, and errors
- Cleans up on unmount

**Callbacks:**
- `onConnectionChange` (L42-44) - Updates connected state
- `onGameInfoChange` (L45-50) - Propagates room/player info to parent
- `onMutedChange` (L51-53) - Updates the label of the mute button
- `onError` (L54-56) - Sets error state

## API Client ([Api.js](../../frontend/src/Api.js))

Axios instance with 5s timeout. Base URL from `window.APP_CONFIG.BACKEND_API_URL`.

| Function | Endpoint | Request | Response |
|----------|----------|---------|----------|
| `getMaps()` | GET `/api/maps` | - | `{maps: [{type, name}]}` |
| `getItems()` | GET `/api/items` | - | `{items: [{kind, type, name, description}]}` |
| `createGame()` | POST `/api/createGame` | `{playerName, roomName, mapType, roundsToWin, itemDrops, itemKinds?}` | `{roomId, playerId, playerToken, roomCode, canvasSizeX, canvasSizeY}` |
| `joinGame()` | POST `/api/joinGame` | `{playerName, roomCode, roomPassword, isSpectator}` | `{roomId, playerId, playerToken, roomCode, isSpectator, canvasSizeX, canvasSizeY, trainingMode?, tickMultiplier?, maxGameDurationSec?, maxKills?}` |
| `getTrainingSessions()` | GET `/api/training/sessions` | - | `{sessions: [...]}` |

## WebSocket Communication

### Message Types

**Client -> Server:**

| Type | Payload | Location |
|------|---------|----------|
| `RejoinGame` | `{roomId, playerId, playerToken}` | GameModule.js:449-453 |
| `Key` | `{key: "W"/"A"/"S"/"D"/"SPACE", isDown: bool}` | GameModule.js:523, 531, 544 |
| `Click` | `{x, y, isDown, button}` (0=left, 2=right) | GameModule.js:605 |
| `ClientState` | `{dir}` (aim in radians), while the server's aim for the living player differs, at most every 50 ms, or at once before a Space press (see Aim) | GameModule.js:686 |
| `ExitGame` | `{}` | GameModule.js:306 |

**Server -> Client:**

| Type | Handler | Purpose |
|------|---------|---------|
| `RejoinGameResponse` | L360-395 | Auth confirmation, room/player info |
| `GameState` | L397-401 | Object states + events + training info or match, numbered by `seq` (see Order of updates) |
| `Spectators` | L403-405 | Spectator list update |
| `ExitGameResponse` | L407-409 | Exit confirmation |
| `Error` | L411-417 | Error message |

### Order of updates

The server sends updates in parallel, so two of them can arrive in the wrong order. Every `GameState` message carries `seq`, which grows with each update of the room in the order the server read the states. `GameStateManager` never goes back to an older state:

- What a message says about an object is dropped if a message with a higher `seq` about that object has been applied (`isOutdated()`). The rest of the message still applies, and its events still play.
- A full update says something about every object: one it leaves out is gone. So neither a removed object nor one missing from a newer full update comes back, and an older full update does not remove an object a newer message added.
- `trainingInfo` and `match` each follow the newest message that carried them.
- A successful `RejoinGameResponse` and `reset()` start over (`startUpdateOrder()`), since another room counts from 1 again. They also drop `match`: the next room may be in free play. The server sends no update of the room before after that response.
- A message without `seq` always applies.

`objectSeqs` holds the `seq` of the newest message about an object only until a newer full update covers it, so it does not grow.

### Session State via URL

Game session data passed as query parameters (survives page refresh):

```
/game?roomId=...&playerId=...&playerToken=...&roomCode=...
      &canvasSizeX=...&canvasSizeY=...&isSpectator=...
      &trainingMode=...&tickMultiplier=...
```

## Rendering

### Render Loop

60 FPS via `requestAnimationFrame` ([GameModule.js:708-721](../../frontend/public/GameModule.js#L708-L721)):

```javascript
animate(timestamp) {
    if (!this.isRunning) return;
    const padChanges = this.updatePad();
    this.updateAim(timestamp);
    // isPadDash: whether the pad pressed a dash in this frame
    this.sendDirection(timestamp, { immediately: isPadDash });
    if (padChanges) this.sendPadChanges(padChanges);
    this.updateCanvasScale();
    this.updateCursor();
    this.gameStateManager.render(this.ctx, timestamp);
    this.animationFrame = requestAnimationFrame(this.animate);
}
```

### Render Order ([GameStateManager.js:294-360](../../frontend/public/GameStateManager.js#L294-L360))

Steps 1 to 3 are the world, which a kill can shake, and hold still as one picture (see Kill effects above).

1. Copy the cached backdrop and block layer (L352-353), which covers the whole canvas
2. Render all other game objects (L355-357)
3. Render animations (L358)
4. Draw spectator list - top-left (L297)
5. Draw the match score - top centre (L298-300)
6. Draw training info overlay, then the kill feed below it - top-right (L301-303)
7. Draw the reticle at the pointer (L304), over everything else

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
| Game singleton | GameModule.js | 33-108 | Constructor, properties |
| WebSocket connect | GameModule.js | 252-301 | Connection with auto-reconnect |
| Message routing | GameModule.js | 333-358 | handleMessage switch |
| State updates | GameStateManager.js | 122-258 | handleGameStateUpdate |
| Canvas rendering | GameStateManager.js | 294-360 | render, renderWorld, drawWorld |
| Kill effects | KillEffects.js | 5-70 | createBurstAnimation, Impact |
| Kill feed | KillFeed.js | 9-50 | KillFeed |
| Match score | MatchScore.js | 7-44 | isRoundStart, drawMatchScore |
| Sounds and mute | Sounds.js | 8-139 | SOUNDS, SoundPlayer |
| Sprite frames and drawing | Sprites.js | 16-120 | FRAMES, sprites |
| Player pose rule | PlayerPose.js | 16-39 | nextPose |
| Backdrop and blocks | BlockLayer.js | 43-84 | BlockLayer |
| Position interp | GameObject.js | 95-114 | interpPosition |
| Direction interp | GameObject.js | 116-146 | interpDirection |
| Aim send decision | Aim.js | 14-19 | shouldSendAim |
| React-game bridge | GameWrapper.js | 21-59 | useEffect init |
| Create game form | LandingPage.js | 83-110 | handleCreateGame |
| Join game form | LandingPage.js | 112-146 | handleJoinGame |
| URL param extraction | GamePage.js | 14-25 | Query params parsing |

### Extension Points

| To add... | Modify |
|-----------|--------|
| New game object type | Create class in `public/game_objects/`, add case in GameStateManager.js:145-184 |
| New WebSocket message | Add case in GameModule.js:handleMessage (L336-354), add handler method |
| New REST endpoint | Add function to src/Api.js |
| New page/route | Add component to src/pages/, add Route in App.js:11-14 |
| Game constants | Update public/Constants.js |
| New kind of item | Add an entry to `ITEM_KINDS` in public/ItemKinds.js, with its frames in Sprites.js |
| New animation type | Add method to AnimationsManager.js |
| New sound | Add its layers to `SOUNDS` (Sounds.js:8-38), and play it by that name: from `changeSounds()` for a change of an object's state, or with `sounds.play()` |
| Sprite art | Edit the sheet in `public/sprites/` with a pixel-art tool. Keep one image pixel per art pixel, with no partly transparent pixels, and draw things facing right |
| New sprite frame | Draw it in a free area of a sheet (or enlarge the sheet), name its rectangle in `FRAMES` (Sprites.js:16-44), and draw it with `sprites.draw()`. `task fe:test:unit` checks that it fits the sheet |
