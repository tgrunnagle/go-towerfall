# Frontend Architecture - React + Canvas Game Client

Hybrid web client combining React for UI/routing with a vanilla JavaScript game engine for real-time canvas rendering and WebSocket communication.

## Tech Stack

- **React 19** with functional components and hooks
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
│   ├── KillCalls.js                # Which kills the kill feed calls out: revenge, double kill
│   ├── MatchScore.js               # Score of a match at the top centre, when a round starts
│   ├── Crown.js                    # Who leads a match, and the crown drawn for the leader
│   ├── Countdown.js                # 3, 2, 1, Go! at the start of a round
│   ├── Replay.js                   # Pictures of a match, the replay of the kill that wins a round
│   ├── Lava.js                     # The lava of a match with sudden death, and its notice
│   ├── RoomEffects.js              # Effects of room items: a banner at the top centre, a tint
│   ├── PlayerName.js               # Cuts a name for the kill feed and the score
│   ├── Sounds.js                   # Sounds made with the Web Audio API, mute
│   ├── Constants.js                # Game timing/rendering constants
│   ├── Aim.js                      # Angle wrapping, when to send the aim
│   ├── Gamepad.js                  # Turns an Xbox controller's state into held controls
│   ├── Sprites.js                  # Sprite sheets: frame names, loading, drawing, tinting
│   ├── ItemKinds.js                # How each kind of item is drawn
│   ├── ItemIcon.js                 # A picture of an item, for the lobby, the banner of a room item and the item vote
│   ├── ItemVote.js                 # The vote of the dead players on the next item, a row at the bottom
│   ├── TeamSwitch.js               # When the current player may switch teams, and the hint that says how
│   ├── Pause.js                    # What O does for the game master at the end of a match, and the hint that says so
│   ├── Hint.js                     # A hint of one line in a box at the bottom, for team switches and the pause
│   ├── PlayerPose.js               # What a player's sprite shows, from its state
│   ├── RoomThemes.js               # The room themes and a plain colour for each
│   ├── BlockLayer.js               # Cached backdrop and tiled blocks, in the room's theme
│   ├── MapPreview.js               # Draws a whole map from its layout, for the lobby (window.drawMapPreview)
│   ├── sprites/                    # Sprite sheets
│   │   ├── player.png              # Legs, head and torso, tinted hood and tunic
│   │   ├── items.png               # Bow, arrows, arrow icon, marker, reticle, and each kind's item and icon
│   │   ├── tiles.png               # Tiles and decorations, a row per room theme (generated)
│   │   ├── crown.png               # The crown of the leader of a match (generated)
│   │   ├── cues.png                # Shot and catch cues: glint, break puff, ready pip, catch corners (generated)
│   │   └── backdrop-<theme>.png    # Backdrop of each room theme (generated)
│   └── game_objects/
│       ├── GameObject.js           # Base class with state management
│       ├── PlayerGameObject.js     # Player rendering + interpolation
│       ├── BulletGameObject.js     # Bullet projectiles
│       ├── ArrowGameObject.js      # Collectable arrows
│       ├── ItemGameObject.js       # Items that lie in the arena
│       ├── TileGameObject.js       # Jump pads and spikes, cells of a map
│       ├── CrumbleGameObject.js    # Crumbling platforms, which shake, go and come back
│       └── BlockGameObject.js      # Static platforms
│
├── src/                            # React application
│   ├── index.js                    # React mount point
│   ├── index.css                   # The castle theme both pages share
│   ├── App.js                      # Router (/, /game routes)
│   ├── App.css
│   ├── Api.js                      # Axios HTTP client
│   ├── botNames.js                 # nextBotName(): the name of the next bot
│   ├── assets/                     # The pages' images: buttons, panels, banner, backdrops (drawn by scripts/generate-art.js)
│   ├── components/
│   │   ├── AdvancedOptionsDialog.js # The window of advanced options of a game
│   │   ├── AdvancedOptionsDialog.css
│   │   ├── ItemsDialog.js          # The window of items: a card per kind, turned on and off
│   │   ├── ItemsDialog.css
│   │   ├── MapPreview.js           # The lobby's picture of the chosen map, drawn by public/MapPreview.js
│   │   ├── BotsPanel.js            # The "Bots" section of the game page
│   │   ├── RoomSettingsDialog.js   # The window of advanced options on the game page, with the room's settings
│   │   ├── TeamsPanel.js           # The "Teams" section of the game page
│   │   └── GameWrapper.js          # Canvas element + game engine bridge
│   └── pages/
│       ├── LandingPage.js          # Create/join game lobby
│       ├── LandingPage.css
│       └── GamePage.js             # Game container, URL param extraction
│
├── tests/                          # Game engine unit tests (task fe:test:unit), not shipped
│   ├── fake-game.mjs               # The shared game with a player and a socket that records
│   ├── fake-browser.mjs            # Canvas, Web Audio and other browser stand-ins, clock
│   ├── aim.test.mjs
│   ├── black-hole.test.mjs
│   ├── blink.test.mjs
│   ├── bomb.test.mjs
│   ├── boots.test.mjs
│   ├── bot-names.test.mjs
│   ├── bouncy.test.mjs
│   ├── catch.test.mjs
│   ├── cloak.test.mjs
│   ├── connection.test.mjs
│   ├── crown.test.mjs
│   ├── crumble.test.mjs
│   ├── game-module.test.mjs
│   ├── game-object.test.mjs
│   ├── game-state-manager.test.mjs
│   ├── gamepad.test.mjs
│   ├── ghost.test.mjs
│   ├── giant.test.mjs
│   ├── hot-potato.test.mjs
│   ├── index-html.test.mjs
│   ├── input.test.mjs
│   ├── item-icon.test.mjs
│   ├── item-vote.test.mjs
│   ├── kill-effects.test.mjs
│   ├── kill-feed.test.mjs
│   ├── lava.test.mjs
│   ├── lowgravity.test.mjs
│   ├── magnet.test.mjs
│   ├── map-preview.test.mjs
│   ├── match-score.test.mjs
│   ├── mine.test.mjs
│   ├── pause.test.mjs
│   ├── player-game-object.test.mjs
│   ├── recall.test.mjs
│   ├── replay.test.mjs
│   ├── shield.test.mjs
│   ├── sounds.test.mjs
│   ├── split.test.mjs
│   ├── sprites.test.mjs
│   ├── swap.test.mjs
│   ├── team-switch.test.mjs
│   └── tiles.test.mjs
│
├── scripts/
│   ├── generate-config.js          # .env -> public/config.js generator
│   ├── generate-art.js             # Draws the pages' images in src/assets/, crown.png and cues.png, run by hand
│   ├── generate-room-art.js        # Draws tiles.png and the backdrops, run by hand
│   ├── room-tiles.js               # The tiles of each room theme, and of jump pads and spikes, as text
│   └── pixel-art.js                # What the two art scripts share
├── Dockerfile                      # Builds with Node, serves the build with nginx
├── nginx.conf                      # Serves the build: .js uncached, .png revalidated
├── craco.config.js                 # Path alias configuration (@/ -> src/)
├── jsconfig.json                   # The same alias for editors (@/* -> src/*)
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

Singleton `Game` class exposed as `window.gameInstance`. Manages the WebSocket connection of the open game, input handling, and animation loop. Loading the module connects to nothing.

**Key properties**:
- `canvas`, `ctx` - Canvas element and 2D context
- `gameStateManager` - GameStateManager instance
- `keysPressed` - Map of the held keys, by the names sent to the server (`W`, `A`, `S`, `D`, `SPACE`), to the devices that hold each one (keyboard, pad), in the order they were pressed
- `padState` - What the controller did in the last frame, null while it is not read
- `socket`, `wsConnected` - The connection of the open game (null without one), and whether it is open
- `playerInfo`, `roomInfo` - Player and room of the open game, with the credentials for `RejoinGame`
- `gameMaster` - The room's game master as `{id, name, isYou}`, or null
- `teams` - The players of a match room with teams, from the `scores` of the newest full update, as `[{playerId, name, team}]` in join order, or null in a room without teams
- `roomState` - The room's `settings` from the newest full update, its `pendingSettings` and the `phase` of its match, each null without one (a training room, nothing waiting, free play)

**Key methods:**

| Method | Purpose |
|--------|---------|
| `initGame()` | Binds canvas, sets up input handlers, starts render loop, connects. For the room and player already open it changes only the canvas and the callbacks. For another one it first exits the open game, which the browser's Back button leaves open |
| `connect()` | Opens the connection of the game and keeps it (see [Connection](#connection)) |
| `closeConnection()` | Closes the connection normally and ends the attempts to get it back |
| `handleMessage()` | Routes incoming messages by type |
| `animate()` | requestAnimationFrame render loop |
| `exitGame()` | Sends `ExitGame`, then `cleanupGame()`, which closes the connection |
| `rejoinGame()` | Sends `RejoinGame`, each time the connection opens |

**Input handling**:
- `handleKeyDown/Up` - W, A, S, D and Space (sent as `SPACE`) -> one `Key` WebSocket message per press and per release, without auto-repeat. Space neither scrolls the page nor presses a focused button. These presses are ignored once the canvas has left the page, and when they go to a text field of the page, such as the room's name in the window of settings, where they are typed (a space too) and not sent. Before that, a few keys act on their own, without a modifier or a repeat and unless they go to a text field: M mutes or unmutes (see Sounds below), T switches teams when the current player may (`switchTeam()`, see Switching teams under Match score), O pauses and resumes for the game master (`pressPauseKey()`, see Pause under Match score), and 1 to 3 vote for a candidate of the item vote (`voteForItem()`, see Items)
- `pressKey/releaseKey` - Press or release a key for one device. The server holds one state per key, so a key is sent as pressed by the first device that holds it, and as released once none does
- `handleBlur` - When the window loses focus, releases every key of the keyboard and loses the pad (see Controller below). The key-ups would otherwise be lost, and the server steers by the keys it believes are held
- `resendMoveKeys` - When the countdown of a round starts, and after each rejoin, sends a key-down for A and D if any device holds them (see Match score below)
- `handleCanvasMouseMove` - Stores the mouse position in the window (`mousePosition`) and makes the mouse the aim device (`aimWithMouse()`)
- `handleCanvasMouseDown/Up` - `Click` WebSocket message with position and button, through `startDraw()`, `releaseDraw()` and `catchOrCancel()`, which the pad calls too. A click in a window over the page (a `dialog`, such as the window of settings, whose OK may lie over the room) sends nothing, so pressing OK during a round fires no arrow
- `updatePad`, `sendPadChanges`, `losePad` - Controller input (see Controller below)
- `sendDirection` - Current player's aim -> `ClientState` WebSocket message, called each frame and before each Space press (see Aim below)

**Controller** ([Gamepad.js](../../frontend/public/Gamepad.js)). The client sends the same messages for a controller as for the keyboard and the mouse, so the server does not know of it. `animate()` runs these each frame:

1. `updatePad()` takes the first connected controller with the standard mapping (`findPad()`), and only while the canvas is on the page, the client has a current player and the window has focus. `readPad()` (Gamepad.js) compares it with the last frame. The left stick and the triggers are pressed at one level and released below a lower one (the `PAD_*` constants), so one that wavers sends nothing more. The right stick has a single threshold, `PAD_AIM_PRESS`. The `CONTROLS` table in Gamepad.js says what each control does.
2. The aim is updated and sent, at once if the frame presses a dash (see Aim below).
3. `sendPadChanges()` sends the rest of what changed: key releases, then A, D and S, W, Space, and clicks last. A dash therefore follows the direction pushed in the same frame. The left stick pushed up is `W`, so a dash with it jumps first, as on the keyboard. A press of View switches teams, as T does (see Switching teams under Match score).

A control that is held when the reading starts counts only after it has been released. That covers the window getting focus back, a reload, and the press that first makes the browser report the controller.

When the controller disconnects, or the window loses focus, or the canvas leaves the page, `losePad()` releases the keys it holds. If it holds a draw, it sends the right click that cancels the shot, since the release would shoot. If the server had already ended that shot, the click opens a catch window instead.

Browsers report a controller only after a button on it has been pressed, and some only on HTTPS and `localhost`. Without one, or where reading it throws, the keyboard and the mouse work alone.

### GameStateManager ([GameStateManager.js](../../frontend/public/GameStateManager.js))

Manages game object instances, processes server updates, and renders to canvas.

**Key properties**:
- `gameObjects` - Map of objectId -> GameObject instance
- `spectators` - List of spectator names
- `trainingInfo` - Training mode overlay data
- `match` - How the match stands, null in free play (see Match score below). A full update without `match`, no older than the match shown, sets it to null, as after a switch to free play: the score, the crowns, the lava, the countdown, the item vote and the phase go with it
- `settings` - The room's settings from the newest full update (see [backend.md](backend.md#websocket-protocol)), null without any, as in a training room. A full update without `settings` sets it to null, one older than the last full update applied and an update that is not full leave it as it is, and `reset()` clears it. `isFeatureOff(name)` tells whether it turns an optional feature off
- `pendingSettings` - The settings that wait for the next round, from the newest full update, kept as `settings` is, and null while nothing waits
- `countdown` - Countdown instance, the countdown of the last round that started (see Match score below)
- `currentPlayerObjectId` - Player's own object ID
- `pointer` - Where the reticle is in game coordinates, updated each frame: the mouse position, or a point along the controller's aim. Null until the player aims and after `reset()`
- `aimAngle` - The angle a controller aims at, null while the mouse aims (see Aim below)
- `aimOrigin` - Where the player was drawn when its aim was last computed
- `animationManager` - AnimationsManager instance
- `blockLayer` - BlockLayer instance (see Blocks and backdrop below)
- `impact` - Impact instance, the shake and hit-pause of the last kill (see Kill effects below)
- `killFeed` - KillFeed instance (see Kill feed below)
- `replay` - Replay instance, the last pictures of the world and the replay of a winning kill (see Replay below)
- `roomEffects` - RoomEffects instance, the effects of room items (see Items below)
- `lava` - Lava instance, the lava of a match with sudden death (see Lava below)
- `sounds` - SoundPlayer instance (see Sounds below)

**Key methods:**

| Method | Purpose |
|--------|---------|
| `handleGameStateUpdate()` | Processes full/partial state updates, creates/updates/destroys objects |
| `handlePlayerDied()` | Starts everything that shows a kill: the blink, the particles, the kill feed line, the sound, the shake and the hit-pause |
| `render()` | Draws the world or a replay, then the overlays and the reticle. Also plays the sounds that are due of a full charge, of a bow, catch or dash that is ready again, of a catch window that opens or misses, of a hot potato's fuse and of a countdown (`playTimedSounds()`) |
| `renderWorldOrReplay()` | Draws the replay of a winning kill, or the world, which it keeps as a picture in a match |
| `renderWorld()` | Draws the world, or the picture held during a hit-pause |
| `drawWorld()` | Draws the cached backdrop and blocks, then objects, the lava and animations, all moved by the shake. Jump pads with `jump_pads` off and spikes with `spikes` off in `settings` are not drawn, and their cells are not taken, so the backdrop and its decorations show there. A crumbling platform is drawn as always, as with `crumbling_platforms` off it stays solid |
| `handleMouseMove()` | Stores the pointer position and lets the mouse aim |
| `handlePadAim()` | Lets the controller aim, at an angle or at the aim the player has |
| `endPadAim()` | Lets the mouse aim again, called by `aimWithMouse()` when the mouse moves or a button of it is pressed |
| `updateAim()` | Points the current player at the pointer or along the controller's angle, each frame |
| `pointAlongAim()` | The point at a distance from the player along its aim |
| `getAimState()` | Current player's aim, the server's aim for it, and whether it is alive |
| `drawSpectators()` | Renders spectator list (top-left) |
| `drawTrainingInfo()` | Renders training mode overlay (top-right) and returns where it ends, so that the kill feed starts below it |
| `isReticleShown()` | Whether there is a pointer position and a current player to aim |
| `drawReticle()` | Draws the reticle at the pointer, or a plain ring until `items.png` loads (`drawPlainReticle()`) |

**State update flow** (`handleGameStateUpdate`):
Steps 1 to 3, and the removal by `object_destroyed` in step 6, skip an object that a newer message has been applied to, and step 7 skips training info or a match older than the one shown (see [Order of updates](#order-of-updates)).

1. For `fullUpdate`: Remove objects not in payload, except those that an `object_destroyed` event of the same message names, which step 6 removes
2. Create new `GameObject` instances by `objectType`
3. Update existing objects with `setServerState()`, and play the sounds of the change
4. For `fullUpdate`, unless it is older than the last full update applied: set the block layer's theme from `mapTheme` (`BlockLayer.setTheme()`, see Blocks and backdrop), and take `settings` and `pendingSettings`, each null when the update leaves it out
5. Record the message's `seq` (`recordUpdateOrder()`)
6. Process events: object_created, object_destroyed, player_died, arrow_caught, explosion, shield_popped, swap, blink, jump_pad_used (`handleJumpPadUsed()`), collision (drawn only with `DEV_MODE` on). One that names an object the client does not hold is ignored, except that a kill of an unknown player still gets its line, sound, shake and hit-pause, and a catch or a shield pop of an unknown player its ring. An explosion names no object
7. Store training info for overlay, how the match stands for the score and the countdown, which can end or start a replay, and the room effects

### Aim ([Aim.js](../../frontend/public/Aim.js))

The current player's aim is an angle in radians, 0 along +x and positive down the screen. With the mouse it is the angle from where the player is drawn to the pointer. With a controller it is the angle of the right stick (see Aim device below). `animate()` runs these in order each frame:

1. `updateAim()` (GameModule.js) stores the pointer, converted from the last mouse position in the window to game coordinates (`toGameCoordinates()`), so a resized or moved canvas does not leave it off the cursor. While the controller aims it leaves the mouse out.
2. `GameStateManager.updateAim()`, which it then calls, computes the aim from the stored pointer, so it stays on the pointer while the player runs or falls under a still mouse. While the controller aims, it takes the stick's angle and places the pointer `PAD_RETICLE_DISTANCE_PX` (120) from the player along it.
3. `sendDirection()` sends it as `ClientState` when `shouldSendAim()` (Aim.js) allows: the pointer position is known, the player exists and is alive, the socket is open, the aim differs from the server's by more than `AIM_SEND_TOLERANCE_RAD` the short way round, and `AIM_SEND_INTERVAL_MS` has passed since the last send.
4. `updateCanvasScale()` and `render()` draw the frame. `drawReticle()` marks the stored pointer, so the reticle shows exactly where the aim points. While it shows, `updateCursor()` hides the system cursor over the canvas. Spectators get no reticle and keep the cursor.

Comparing with the `dir` last received, rather than sending on mouse moves, restores the aim after a spawn or respawn, when the server resets it to straight up.

**Aim device.** The device used last aims. Moving the mouse or pressing one of its buttons makes it the mouse. Pressing any button or trigger of the controller, or holding its right stick past the threshold, makes it the controller. `aimAngle` then keeps the last angle when the stick is let go, also while the player moves. A change to the controller by a button starts at the angle the player has, or before any aim the one the server has, so the aim does not jump.

**Shooting with a controller.** The server drops a draw whose click is outside the room, so the controller's draw sends the middle of the room. On release the server shoots from its own position of the player towards the click. That position can differ from the drawn one, by the width of the room just after the player wrapped around it, and a near point would turn the arrow. So the release sends a point `PAD_SHOT_DISTANCE_PX` (100,000) from the player along the aim: a wrap then changes the direction by about 0.5°, and the usual few pixels by next to nothing.

**Aim before a dash.** With no direction key held, a dash follows the aim the server has, which can be 50 ms old. So just before the Space key-down, `handleKeyDown()` computes the aim anew and sends it without waiting for the interval, and `animate()` does the same for a controller's dash. It skips the send only when the aim matches both the server's last state and the last aim sent, since that state can be older than the send.

### AnimationsManager ([AnimationsManager.js](../../frontend/public/AnimationsManager.js))

Holds short effects, as callbacks that draw a frame and return whether they go on. An **effect** is something drawn or played because of a change in the game, with no influence on it: the server decides the game, and effects never delay or change what the client sends. The effects that are not animations are the quiver of an arrow, which is part of how the arrow is drawn, the shake and the hit-pause, which change how the whole world is drawn, and the sounds.

**Key methods:**

| Method | Purpose |
|--------|---------|
| `createCatchFlash()` | Returns the flash of a caught arrow, see Catch ring and flash below. A function of the module |
| `createShieldPop()` | Returns the ring of a shield that pops, see Items below. A function of the module |
| `createSwapRing()` | Returns a ring of a swap, see Items below. A function of the module |
| `createBlinkPuff()` | Returns the puff at one end of a blink, see Items below. A function of the module |
| `createExplosionRing()` | Returns the ring of an explosion, see Items below. A function of the module |
| `registerAnimation()` | Add animation function to active set |
| `createCollisionAnimation()` | Creates collision effect at position, only used with `DEV_MODE` on |
| `createBlinkAnimation()` | Creates blinking effect for object |
| `render()` | Renders active animations, removes completed ones |

### GameObject Classes ([game_objects/](../../frontend/public/game_objects/))

Base class hierarchy with dual state management:

```
GameObject                        # Server/client state separation
├── ItemGameObject                # Item that bobs in place
├── TileGameObject                # Cell of a map, drawn by GameStateManager over the blocks
│   ├── JumpPadGameObject         # Jump pad, which opens when it throws somebody
│   └── SpikesGameObject          # Spikes
├── CrumbleGameObject             # Crumbling platform, drawn by GameStateManager over the blocks
└── GameObjectWithPosition        # Position + direction interpolation
    ├── PlayerGameObject          # Archer + name + arrow icons + shot indicator
    ├── BulletGameObject          # Fast projectile with trajectory
    ├── ArrowGameObject           # Grounded/flying arrow
    └── BlockGameObject           # Static polygon, drawn by BlockLayer
```

**State management pattern** ([GameObject.js](../../frontend/public/game_objects/GameObject.js)):
- `serverState` - Authoritative state from server
- `clientState` - Local predictions and UI state (initialized via `defaultClientState()`)
- `getStatePreferClient()` - Returns client state if set, else server state
- `setServerState()` - Updates server state, resets interpolation counters
- `setClientState()` - Updates client state
- `changeSounds()`, `soundPlayerId()` - The sounds of a change of server state, and the player who causes them (see Sounds below)

**Position interpolation** ([GameObject.js](../../frontend/public/game_objects/GameObject.js)):
- Lerps toward server position with configurable speed
- Applies velocity prediction for smooth motion between updates
- Returns `{predictedX, predictedY}` for rendering

**Direction interpolation** ([GameObject.js](../../frontend/public/game_objects/GameObject.js)):
- Current player uses client-side direction (immediate mouse and controller response)
- Other players turn toward the server direction the short way round: `wrapAngle()` (Aim.js) wraps the difference into [-π, π] in constant time, since the server accepts any finite direction
- An update without a `dir` keeps the last direction
- Arrow sprites do not use it: they point along the exact `dir` last received

### Individual Game Objects

| Class | File | Purpose |
|-------|------|---------|
| **PlayerGameObject** | [PlayerGameObject.js](../../frontend/public/game_objects/PlayerGameObject.js) | Renders as an archer (`drawArcher()`, see Player sprite below) tinted by `getPlayerColor()`, which turns the player ID into a hue at a fixed saturation and lightness, or in a match with teams gives every player of a team the hue of its team (`sideColor()`, `TEAM_HUES`: orange for team 1, blue for team 2), or with most of that colour gone while it is committed (see Dash and commitment below). Around and above it: the shot and catch cues (see below), the name, and an icon per arrow. Only the current player gets a marker above its name and a short dotted line from the bow at the exact aim. The leader of a match wears a crown above that (see [Match score](#match-score-matchscorejs)). Death animation with blinking where the player died, for 3 s or until the player lives again: `setServerState()` ignores the velocity of a dead player, which a full update reports as falling. |
| **BulletGameObject** | [BulletGameObject.js](../../frontend/public/game_objects/BulletGameObject.js) | Create animation shows predicted trajectory. Destroy animation shows expanding red circle. |
| **ArrowGameObject** | [ArrowGameObject.js](../../frontend/public/game_objects/ArrowGameObject.js) | Renders as a sprite with its tail at the position and its tip 20 px ahead, like the server's hitbox, turned to the last `dir` the server sent. A landed arrow's state has no `dir`, except that of a bouncy arrow, so it keeps that angle, and one first seen landed points straight down (`flightDir`, set in the constructor and kept by `setServerState()`). One seen landing **quivers**: `quiverAngle()` turns it by up to `ARROW_QUIVER_MAX_RAD` (8 degrees) around its tip, settling within `ARROW_QUIVER_TIME_SEC` (0.25 s). Destroy animation shows an expanding 'X' for `ARROW_DESTROY_ANIMATION_TIME`. |
| **ItemGameObject** | [ItemGameObject.js](../../frontend/public/game_objects/ItemGameObject.js) | An item that lies in the arena, drawn by its kind (see Items below). No animations. |
| **JumpPadGameObject**, **SpikesGameObject** | [TileGameObject.js](../../frontend/public/game_objects/TileGameObject.js) | A jump pad and spikes, cells of a map (see Blocks and backdrop below). Keep the base class's empty `render()`: `drawTile()` draws them. |
| **CrumbleGameObject** | [CrumbleGameObject.js](../../frontend/public/game_objects/CrumbleGameObject.js) | A crumbling platform (see Blocks and backdrop below). Keeps the base class's empty `render()`: `GameStateManager.drawWorld()` calls `drawCrumble()`, which draws its cells with cracks (unless its theme leaves them out), shaking until `goesMs`, or only its outline while it is gone. `changeSounds()` plays `crumble` as it goes. |
| **BlockGameObject** | [BlockGameObject.js](../../frontend/public/game_objects/BlockGameObject.js) | Static polygon from a points array. Keeps the base class's empty `render()`: `BlockLayer` tiles it, or calls `drawFlat()` for a flat green fill. No animations. |

### Sprites ([Sprites.js](../../frontend/public/Sprites.js))

The art is PNG sheets in `frontend/public/sprites/`: `player.png`, `items.png`, `tiles.png`, `crown.png`, `cues.png`, and a backdrop per room theme. They are at one image pixel per **art pixel**, with every pixel fully opaque or fully transparent. An art pixel is drawn as 2×2 canvas pixels in game coordinates (`ART_SCALE`), without smoothing. `FRAMES` names each sprite's rectangle in its sheet. A backdrop has no frames: it is drawn whole. `player.png` and `items.png` are drawn by hand. `scripts/generate-room-art.js` writes `tiles.png` and the backdrops, and `scripts/generate-art.js` writes `crown.png` and `cues.png`, so a change made to those files by hand is lost on its next run.

The shared `sprites` instance:

| Method | Purpose |
|--------|---------|
| `load()` | Starts loading the sheets, once, from `Game.initGame()`. A sheet that fails logs one error |
| `isLoaded()` | Whether the named sheets can be drawn |
| `draw()` | Draws a frame, optionally mirrored, tinted or bigger |
| `tintedFrame()` | A frame multiplied by a colour, cached per frame and colour |
| `reset()` | Drops the tinted frames, from `GameStateManager.reset()` |

**Plain-shape fallback.** The game never waits for art. Until a sheet loads, or if it fails, whatever needs it draws a plain shape: a circle with velocity and aim lines for a player (which needs both `player.png` and `items.png`), a triangle or 'X' for an arrow, a ring with ticks for the reticle, a disc with a fuse for a bomb, a blue shape with a point at the bottom for a shield, two triangles that point opposite ways for a swap arrow item, a disc with a band for a bouncy arrow's item, a half disc on a striped base for a mine, three strokes that fan out for a split arrow's item, a little ghost for a ghost arrow's, a four-pointed spark for a blink arrow's item, a black disc in a violet ring for a black hole's item, a loop with an arrowhead for a recall arrow's item, a boot with a wing at its heel for feather boots, a red horseshoe with pale tips for a magnet, half a yellow disc on a stem for the giant item, a hood over a cape for a cloak, a red box with a ribbon and a bow for a hot potato, which looks like a present, a pale disc with two craters for the low gravity item, a disc with a rim for an item of an unknown kind (also once the sheets are loaded), a coloured square that shrinks for a shot cue, an outline of the player's circle for a catch cue, a flat green polygon for a block, a plain colour for the backdrop.

`nginx.conf` serves `.png` with `Cache-Control: no-cache`, so browsers check for a new sheet on each load and new code does not draw an old sheet.

### Player sprite ([PlayerPose.js](../../frontend/public/PlayerPose.js))

The archer is 20×20 art pixels, centred on the player's position like its hitbox. They are drawn for a player of the normal size, `PLAYER_RADIUS_PX` (20). For a [giant](#items) `drawArcher()` draws the figure, its dash trail and its bow as many times bigger as the player's `rad` is. Legs show how the player moves, and head, torso and bow show where it aims, so the two can face opposite ways.

- **Legs** show a pose: idle, run (4 frames), rise or fall. They face the direction of travel, or the body's side when `dx` is 0.
- **Head and torso** face the left or right half of the aim (`bodySide()`). Within `PLAYER_SIDE_MIN_COS` of vertical they keep their last side.
- **Bow and arm** turn around the player's position to the nearest of 32 angles (`snapAim()`). While a shot is charging (`shotIndicator`, see Shot cues below), the string is drawn back in three steps, the last at full charge (`bowPullStep()`), and over the last `SHOT_SHAKE_SEC` (0.3 s) before an over-charged shot breaks, the bow moves an art pixel up and down by turns every `SHOT_SHAKE_STEP_MS` (40 ms) (`bowShake()`).

**Pose rule** (`nextPose()`). A player that dashes (`dsh`) or has made an air move since it touched ground (`jc` above 0) is in the air or about to be. A player that walked off a ledge has neither, and `dy` alone misleads: it flickers between 0 and about 14 px/s on a standing player, and stays within ±30 px/s for about 85 ms at the top of a jump. So the pose is worked out from the state, the previous pose and the time:

1. `|dy|` above `PLAYER_AIRBORNE_SPEED_PX_SEC` (30) means airborne: rise or fall by its sign.
2. Within that range, a dashing player shows rise, also along the ground, and one with `jc` above 0 keeps its last airborne pose, or rise if it had none. So neither ever shows idle or run.
3. After a dash or an air move, a player lands as soon as `dsh` is false and `jc` is back to 0. A player airborne without either, such as one that walked off a ledge, lands when `dy` goes from falling to within that range, or has stayed within it for `PLAYER_LANDED_AFTER_MS` (200).
4. A player that is not airborne runs when `dx` is not 0, and is idle otherwise.

A state without `dsh` counts as not dashing, and one without `jc` as 0.

### Dash and commitment ([PlayerGameObject.js](../../frontend/public/game_objects/PlayerGameObject.js))

The server decides both (see [backend.md](backend.md#player)); every client draws them for every player from its state.

- **Dash trail.** While `dsh` is true, `recordDashTrail()` keeps the figure just drawn (legs, head and torso, without the bow) at most every `DASH_TRAIL_INTERVAL_MS` (40), the last `DASH_TRAIL_COPIES` (3) of them. `drawDashTrail()` draws them under the player, each fading out over `DASH_TRAIL_FADE_MS` (200) from when it was kept, so the trail is gone 0.2 s after the dash. Copies stand only where the player was drawn, so a move across the room's wrap line leaves none in between. A death clears them.
- **Faded tint.** A player is committed while `jc` is at least `PLAYER_MAX_AIR_MOVES` (2), the server's `PlayerMaxJumps`, or with [feather boots](#items) `BOOTS_AIR_MOVES` (3) (`isCommitted()`): it cannot steer until it lands, kicks off a wall or loops through the room. Meanwhile `getBodyColor()` tints it in its own hue at `PLAYER_COMMITTED_SATURATION_PCT`, one more tinted frame per player in the sprite cache. Its name, arrow icons and shot and catch cues do not change. A committed player cannot dash, so the `dashReady` sound waits until it can move again (see Sounds below).

Until the sprites load, the plain circle has the same tint and no trail.

### Blocks and backdrop ([BlockLayer.js](../../frontend/public/BlockLayer.js))

`BlockLayer` draws the backdrop and every block once to an offscreen canvas, which `render()` copies to the screen each frame. It redraws only when the blocks' points, the canvas size or the theme change, or the tile sheet or the theme's backdrop loads, so the periodic full update does not redraw it.

**Theme.** `ROOM_THEMES` in [RoomThemes.js](../../frontend/public/RoomThemes.js) lists the themes a room can be drawn with. Each map of the server names one, which arrives as `mapTheme` in `RejoinGameResponse` and in every full update, and goes to `setTheme()`. A full update carries the theme of the blocks it carries, so the theme changes with them when a [match room](backend.md#matches) with map rotation starts a round on another map. `handleGameStateUpdate()` ignores the `mapTheme` of a full update older than the last full one it applied, like its blocks (see Order of updates). A name this client does not know, or none, gives `DEFAULT_THEME`. `GameStateManager.reset()` forgets the theme. Until it is known the backdrop is `BACKDROP_COLOR`, and until its sheet loads the theme's own `backdropColor`, which also fills the edges that a shake uncovers.

**Backdrop.** 400×300 art pixels, the 800×600 px of every current map. A room of another size stretches it. Its colours are pale, since arrows, the aim line and names are dark: `generate-room-art.js` fails on one that is too dark.

**Tiles.** Each 20 px cell of a block is a 10×10 art pixel tile from the theme's row of `tiles.png`, whose columns are `TILES` in Sprites.js. The server merges cells into rectangles, so one platform can be several blocks: `tileCells()` gives a cell a top, such as grass or snow, only when no block has the cell above it. It also puts decorations in some free cells above and below blocks. They are only for show, and the choice depends on nothing but the cell's position, so every player sees the same ones. `gridCells()` returns null for a block that is not a rectangle on the grid, and it gets a flat fill instead.

**Jump pads and spikes.** The cells of a map that do something to a player, `jump_pad` and `spikes` objects with the top left corner `x`, `y` and the size `w`, `h` of their cell (see [backend.md](backend.md#jump-pad-and-spikes)). They come in full updates, like the blocks. Their tiles are the last columns of `TILES`, `JumpPad`, `JumpPadUp` and `Spikes`, which `generate-room-art.js` draws from `PLAY_TILE_ART` in [room-tiles.js](../../frontend/scripts/room-tiles.js), the same in every theme's row, so a player knows them on any map. `GameStateManager.drawWorld()` draws them each frame, after the block layer and before every other object, and passes their cells to `BlockLayer.render()`, whose decorations keep out of them. Until the tile sheet loads a pad is a grey foot under an orange plate, and spikes are three grey triangles. On `jump_pad_used`, `handleJumpPadUsed()` opens the pad at the event's `x` and `y`: it shows `JumpPadUp`, its plate up, for `JUMP_PAD_OPEN_MS` (250 ms), and the `jumpPad` sound plays. The server does not send the event to the others while a cloak hides the player.

**Crumbling platforms.** A `crumble` object is a run of cells in one row that is solid until a player has rested on it, then gone for a while (see [backend.md](backend.md#crumbling-platform)). Its state has the corner points `pts`, like a block's, `gone`, and `goesMs`, the sim time at which it goes, or 0 while nobody has set it off. Unlike the blocks it changes, so `BlockLayer` does not draw it, and an update carries it whenever it changes. `GameStateManager.drawWorld()` draws it each frame with `CrumbleGameObject.drawCrumble()`, after the jump pads and spikes and before every other object, and passes its cells to `BlockLayer.render()` too, whose decorations keep out of them. Its cells are the theme's `CrumbleLeft`, `Crumble0` and `Crumble1` in turn, and `CrumbleRight` (`CrumbleGameObject.cellTiles()`), with a crack through each cell, or plain brown cells with cracks until the tile sheet loads. A theme without `crumbles` in `TILE_ART` gets its two top tiles in those columns; the `cloud` theme draws its platforms as clouds, which keep out the cracks (`crumbleCracks: false` in `ROOM_THEMES`) and are outlined in blue, unlike the soft, outline-free clouds of its backdrop. A theme's `crumbleOutlineColor` replaces `CRUMBLE_OUTLINE_COLOR` for the outline of one that is gone. While `goesMs` is ahead of the server's sim clock, worked out from `simTimeMs` and the time since the update that carried its state, it shakes left and right by `CRUMBLE_SHAKE_PX` every `CRUMBLE_SHAKE_STEP_MS`, also for a client that joined after it was set off, as a full update carries `goesMs`. With reduced motion it does not shake. While it is gone only its outline is drawn, and as it goes the `crumble` sound plays.

**Map preview.** `drawMapPreview()` in [MapPreview.js](../../frontend/public/MapPreview.js) draws the layout of `GET /api/maps` in the lobby: `B` as blocks, `J` and `S` with the same tiles, `C` as crumbling platforms in place, one per run in a row, drawn as in the arena (`layoutCrumbles()`), and any other character as open space.

### Shot cues ([PlayerGameObject.js](../../frontend/public/game_objects/PlayerGameObject.js))

Every player, the current one and every other, shows small pixel-art cues at the tip of its bow as its shot changes: frames of `cues.png` (`SHOT_CUES` in Sprites.js), each shown for `CUE_FRAME_SEC` (0.08 s), centred `SHOT_CUE_OFFSET_PX` (6 px) past the edge of its body along the snapped aim, and for a [giant](#items) as many times bigger as it is. The server is authoritative: it breaks a shot held `ArrowOverchargeBreakSec` past full charge and starts a shot cooldown (`sht`, `shts` and `shcd` in the player's state; see [backend.md](backend.md)). The cues only show it. Only the player's own cues are heard (see Sounds below).

| When | Cue | Sound |
|------|-----|-------|
| The shot reaches full charge, `SHOT_FULL_CHARGE_SEC` after it started | A gold and white glint, 3 frames | `fullCharge` |
| The last `SHOT_SHAKE_SEC` before the break | No cue: the bow shakes (see Player sprite above) | None |
| The shot breaks | A red X that bursts into a grey puff with splinters, 3 frames | `break` |
| The shot cooldown ends: `SHOT_COOLDOWN_SEC` (0.5 s) after a release that fires, `SHOT_BREAK_COOLDOWN_SEC` (1 s) after a break | A small pale pip, 2 frames, only while the player has an arrow, since the server ignores a press without one | `ready` |

**Timed from observed transitions.** `shts` and `shcd` are server milliseconds (on the sim clock each update carries as `simTimeMs`, which the cues do not use), so the client times each cue from when it sees the transition (`performance.now()`), off by network latency. `setServerState()` hands each update to `updateShotIndicator()`: `sht` going true starts the charging state, and `sht` going false starts the broken state when `isShotBreak()` recognises a break (its comment gives the rule, including the room-reset guard); any other end of the shot removes it. A break, and a release that fires (`ac` drops), also start `shotCooldown`, whose end shows the pip. A cancel starts none, and a death, a cloak or a new charge clears it. A release that fires drops `ac`, so `isShotBreak()` returns false for it. The `shcd - shts` threshold is a second guard, for an update in which `ac` did not drop (a release and a pickup together): it holds while `ArrowShotCooldownSec` stays under 0.98 s, since a release then moves `shcd` to at most 1.82 s plus 0.5 s past `shts`, below a break's 2.8 s. The first state seen for a player only sets a baseline, so a player seen mid-charge or mid-cooldown shows nothing until its next transition.

`shotCue()` gives the cue in progress as its frames, its start, its plain colour and what to do once it is over, and `renderShotCue()` draws the frame that is due each frame, before the name and arrow count, with `cueFrame()` and `drawCueSprite()`, which the catch cues share. Until the cue sheet loads, a cue is a square of its plain colour that shrinks with each frame. The cues are not `AnimationsManager` effects because a break and a cooldown's end have no server event to start one.

### Catch cues and flash ([PlayerGameObject.js](../../frontend/public/game_objects/PlayerGameObject.js))

A right click while not drawing opens the server's catch window (see [backend.md](backend.md#player), Catching). The client shows what the state says, `cth` (window open) and `ccd` (cooldown end), with pixel-art corners around the player, frames of `cues.png` (`CATCH_CUES` in Sprites.js) centred on it, for every viewer. Only the player's own are heard (see Sounds below).

| When | Cue | Sound |
|------|-----|-------|
| The window opens | Teal corners that close in, 2 frames, the last kept while `cth` is true | `catchOpen` |
| The window closes without a catch | Grey corners that spread out, 2 frames | `catchMiss` |
| The cooldown after the miss ends | Teal dots at the corners, 2 frames | `catchReady` |

- **Timing.** Like the shot cues they are timed from what the client sees, in `updateCatchIndicator()`: the miss starts when the window closes, and the cooldown ends `CATCH_COOLDOWN_SEC` (0.75 s) after the window opened, so a window that a shot cut short waits longer. The press sets `ccd` to the cooldown's end and a catch sets it back to the time of the catch, so a window that closes with the `ccd` it opened with was a miss, also with a full quiver. A catch, a room reset and a death end the cues. A window already open in the first state seen of a player shows nothing. `catchCue()` and `renderCatchCue()` draw them, and `takeCatchSounds()` gives their sounds. Until the cue sheet loads, a cue is an outline of the player's circle, grey after a miss.
- **Flash.** An `arrow_caught` event draws a ring that grows from the event's position and fades in `CATCH_FLASH_TIME_SEC` (0.25 s), `createCatchFlash()` in [AnimationsManager.js](../../frontend/public/AnimationsManager.js). It needs no player, so it also shows for one the client does not hold.

A catch that gains an arrow plays the `pickup` sound, like any arrow gained.

### Items

The server decides everything about items (see [backend.md](backend.md#item)). Every client draws them for every player.

`ITEM_KINDS` in [ItemKinds.js](../../frontend/public/ItemKinds.js) has an entry per kind: the frames for the item, for the icon over its holder and for an arrow with its power, what is drawn without sprites, what a player item draws while it acts on a player and how opaque it makes the player's body, for one with a time limit how long that is and the colour of its bar, and the banner name and tint of a room item while it acts on everyone. An arrow item has the icon and the arrow, a player item its drawing and, with a time limit, its bar, and a room item its name and tint. `itemKind(kind)` looks one up. A kind it does not have, from a newer server, gets a plain marker, a light disc with a rim.

- **Item.** `ItemGameObject` draws the item, which bobs by `ITEM_BOB_PX` (3 px) around its place, which does not move.
- **Holder.** While a player's `itm` is not empty, `drawArrowIcons()` adds a small icon of that kind after its arrow icons, also when it has none.
- **Special arrow.** While an arrow has a `kind`, it is drawn with that kind's `arrowFrame` (`ArrowGameObject.isSpecial()`). A bomb arrow, a mine, and an arrow of an unknown kind have the `specialArrow` frame, a glowing head on red fletching. Another kind can use it too, so it needs no arrow art of its own. A swap arrow does not kill, so it has a frame of its own, `swapArrow`, with a blue head on violet fletching. A bouncy arrow endangers its shooter too, so it has one as well, `bouncyArrow`, in green. The middle arrow of a split shot has `splitArrow`, in orange, so that players see which of the three carries the item. The other two have no `kind` and look like any other arrow. A ghost arrow passes through blocks, so it has `ghostArrow`, in pale blue, and it is drawn half transparent (the kind's `arrowAlpha`, `GHOST_ARROW_ALPHA`), with and without sprites, so that players see when it turns solid. A blink arrow, which brings its shooter along, has `blinkArrow`, with a pink head. A black hole arrow has `blackHoleArrow`, a dark head on violet fletching. A recall arrow is dangerous on two trips, so it has `recallArrow`, in lime, on its way out, on the ground and on its way back. Until the sprites load, its triangle is the kind's `arrowPlainColor`, for a bomb `SPECIAL_ARROW_PLAIN_COLOR`, a yellow, for a swap arrow `SWAP_COLOR`, a blue, for a bouncy arrow `BOUNCY_PLAIN_COLOR`, a green, for a split arrow `SPLIT_PLAIN_COLOR`, an orange, for a ghost arrow `GHOST_PLAIN_COLOR`, a pale blue, for a blink arrow `BLINK_COLOR`, a pink, for a black hole arrow `BLACK_HOLE_PLAIN_COLOR`, a violet, and for a recall arrow `RECALL_COLOR`, a lime. Once a bomb arrow or a mine has exploded, a swap, bouncy or split arrow has landed, a ghost arrow has turned solid, a blink arrow has moved its shooter, a black hole has closed or a recall arrow has turned ordinary it looks like any other.
- **Explosion.** An `explosion` event draws a ring, faintly filled, that grows to exactly the event's `radius` in `EXPLOSION_GROW_SEC` (0.12 s), so that players learn its reach, and fades until `EXPLOSION_TIME_SEC` (0.3 s). It is `createExplosionRing()` in [AnimationsManager.js](../../frontend/public/AnimationsManager.js).
- **Shield.** While a player's `fx` has a `shield`, `drawEffects()` draws a bubble around it, `SHIELD_BUBBLE_OFFSET_PX` (14 px) outside its body and so outside the corners of a catch cue. Its rim is the `shieldBubble` frame, or a ring until the sprites load. A `shield_popped` event draws a ring that starts as the bubble, grows and fades in `SHIELD_POP_TIME_SEC` (0.3 s), `createShieldPop()` in [AnimationsManager.js](../../frontend/public/AnimationsManager.js), and plays the `shieldPop` sound. The pop has an event because a room reset and a new round take the shield away without one. Nothing shows the 0.5 s after the pop in which the player cannot die.
- **Swap.** A `swap` event draws a ring at each of its two places that closes in and fades in `SWAP_RING_TIME_SEC` (0.4 s), `createSwapRing()` in the same file. The players need nothing special: an object is drawn at the position of a new update at once, not on a way there.
- **Blink.** A `blink` event draws a puff where the shooter was and where it went: `BLINK_PUFF_CLOUDS` (6) clouds that drift out, shrink and fade in `BLINK_PUFF_TIME_SEC` (0.4 s), `createBlinkPuff()` in [AnimationsManager.js](../../frontend/public/AnimationsManager.js). Like a swap, it needs nothing special of the player.
- **Low gravity.** Every `GameState` message carries `roomEffects` while a room item acts, each kind with the sim time at which it ends (see [backend.md](backend.md#websocket-protocol)). `RoomEffects` in [RoomEffects.js](../../frontend/public/RoomEffects.js) times each end from when the message arrived, `simTimeMs` before it, since the client keeps no sim clock, so it is off by the network latency. While the low gravity lasts, `drawBanners()` draws a banner at the top centre, below the score of a match if there is one, with the moon, "Low gravity" and the whole seconds left, and `drawTint()` lays `LOW_GRAVITY_TINT_COLOR`, a translucent violet, over the backdrop and the blocks, under everything else. The moon is the `lowGravity` frame, or until the sprites load a pale disc with two craters, as on the item. A message without `roomEffects` ends them, as after a reset or a new round, and so does `reset()`. The players and arrows need nothing else: they are drawn where the server says, which already falls more slowly.
- **Mine.** A landed arrow of the kind `mine` also has a red light at its position, where the server measures the distance to players (`drawOnLanded` of the kind, the `mineLight` and `mineLightOff` frames, or a disc until the sprites load). The light is steady until the arrow's `arm` is true, and then goes off and on every `MINE_BLINK_MS` (250 ms).
- **Black hole.** While a landed arrow of the kind `blackhole` has an `rch` above 0, the hole is open, and `drawOnLanded` of the kind draws it over the arrow: a faintly shaded disc with a violet ring of exactly the radius `rch`, so that everyone sees the reach the server pulls in, and a dark core with two violet arcs that turn `BLACK_HOLE_SWIRL_HZ` (0.75) times a second. The core is one of the four `blackHoleCore` frames, each an eighth of a turn further, or plain arcs around a disc of `BLACK_HOLE_CORE_RADIUS_PX` (12 px) until the sprites load. A landed one with `rch` 0, before the server opens it, draws nothing more. The players and the arrows it pulls need nothing special: they are drawn at the positions of each update.
- **Recall arrow.** A landed arrow of the kind `recall` is about to fly back, and nobody can pick it up. `drawOnLanded` of the kind marks it with a small lime loop with an arrowhead over the arrow: the `recallMark` frame, or a plain one (`RECALL_MARK_RADIUS_PX`, 9 px) until the sprites load. When it leaves, its `ag` is false again, so it is drawn as any arrow in flight, along the `dir` the server sends.
- **Feather boots.** While a player's `fx` has `boots`, `drawEffects()` draws a white wing at each of its feet, for every viewer: the `bootWing` frame, or a plain wing until the sprites load. The player is drawn as committed after 3 air moves instead of 2 (see Dash and commitment above).
- **Magnet.** While a player's `fx` has `magnet`, `drawEffects()` draws two red arcs at each side of it, one outside the other and both outside a shield's bubble (`MAGNET_ARC_OFFSETS_PX`, 18 and 24 px from its body), for every viewer: the `magnetArcs` frame, mirrored on the left, or plain arcs until the sprites load. The arrows it pulls need nothing special: they are landed arrows, drawn at the positions of each update. One that falls at the end has `ag` false and a `dir`, so it points down and makes the landing sound.
- **Cloak.** The server hides a cloaked player from the other players: it sends them the place of its last shimmer, with `clk` true (see [backend.md](backend.md#item)). `renderInternal()` then draws nothing but `drawShimmer()`: a faint outline of the player's circle at that place, which starts when the `llut` of the state changes and fades in `CLOAK_SHIMMER_FADE_MS` (800 ms). So it shows once a second, also when the player stands still, the same with and without sprites. There is no name, arrow icon, effect, dash trail, shot or catch cue, and no sound (see Sounds below). The client needs no rule about who sees what: the player itself and spectators get the true state, with `clk` false, and draw its body and effects half transparent (the kind's `wearerAlpha`, `CLOAK_WEARER_ALPHA`) while its `fx` has `cloak`. When the player shows again in the middle of a draw, it shows no shot cue until its next draw, since nobody else knows when that draw started.
- **Giant.** Nothing is drawn for the `giant` in a player's `fx` besides the holder's time left: the player is as big as its `rad` says, 40 instead of 20 px, from the moment the server finds room for it. With sprites the archer is scaled (see Player sprite above), and without them the circle has that radius. Everything around a player, such as the shot and catch cues, the shield's bubble, the name and the start of the aim line, keeps its distance from the edge of the body. The server moves `y` as it changes `rad`, so the feet stay where they are. A landing that throws players up has no event and no effect of its own: the players are drawn on their way up.
- **Hot potato.** The item is drawn as a wrapped present (the `present` frame), so a new player finds out what it is by taking it. While a player's `fx` has `hotpotato`, `drawHotPotato()` in [ItemKinds.js](../../frontend/public/ItemKinds.js) draws it in the player's hands for every viewer: three red sticks of dynamite with a watch on them (the `dynamite` frame), or a red box with a watch until the sprites are loaded. The picture does not move. A bar shows the holder the time left, and a red glow around the holder (`HOT_POTATO_GLOW_OFFSET_PX`, 12 px outside its body) grows stronger until the end. The glow does not flash. A [giant](#items) has a bomb twice as big, and the glow is around all of it. `fuseTicks()` works out from the time left how often the fuse has ticked: 2 times a second when it is lit (`HOT_POTATO_FIRST_TICKS_PER_SEC`), rising evenly to 10 at the end (`HOT_POTATO_LAST_TICKS_PER_SEC`). Each tick makes a sound (see Sounds below), also the first one at a player who was just given it. No event tells of a pass: the bomb is drawn at whoever has it in `fx`. An `explosion` event draws the blast as for a bomb.
- **Item vote.** In a match with item drops the dead players vote on the kind of the next item (see [backend.md](backend.md#gameroom)). While a vote is open, `match` carries `itemVote` with the candidates and the sim time at which the item is due, `endMs`. `ItemVote` in [ItemVote.js](../../frontend/public/ItemVote.js) times that end from when the message arrived, the earliest of a vote counting, as for the countdown. While the current player is dead, and for a spectator, `draw()` draws the candidates as a row of slots centred at the bottom of the canvas, each with the kind's icon (`drawItemAt()` in [ItemIcon.js](../../frontend/public/ItemIcon.js), as in the banner of a room item), and above the row "Next item" with the whole seconds left. For a dead player each slot has the number of its key, 1 to 3 (`ITEM_VOTE_KEYS`), and the one it chose has a yellow frame. A spectator gets no numbers, since it cannot vote. The keys 1 to 3, and on a controller D-pad left, up and right, send `ItemVote` with that candidate (`voteForItem()` in GameModule.js); the D-pad does that instead of moving while the player is dead (`readPad(pad, previous, { votes })` in [Gamepad.js](../../frontend/public/Gamepad.js)). For a living player, or once the vote has ended, they send nothing. The row goes when the vote ends, when an update has no `itemVote`, and when the player lives again. The vote on the next item starts with no choice marked.
- **Time left.** `drawEffectBars()` draws a bar under the current player for each entry of its `fx` whose kind has a time limit (`effectSec`), one below the other, that shrinks to nothing as the time runs out. Nobody else's is drawn. The end in `fx` is on the server's sim clock, so `effectLeftMs()` compares it with the `simTimeMs` of the last update that had the player, plus the time since that update came. So it is right too after a reload of the page, off by network latency.

**Sprites or shapes.** Whatever an item looks like is a sprite, with a plain shape until the sheet loads. Shapes stay for what marks an exact reach, fades or is see-through: the rings of an explosion, a pop and a swap, the puff of a blink, the reach of a black hole, the fill of a shield's bubble, the glow of a hot potato, the shimmer of a cloak and the bars with the time left.

A bounce plays a sound (see Sounds below). An explosion, a swap, a blink and a taken item have none of their own; the kills of a blast sound like any other.

### Kill effects ([KillEffects.js](../../frontend/public/KillEffects.js))

A `player_died` event makes a kill felt, on top of the blink of the body:

- **Particles.** `createBurstAnimation()` throws 12 squares in the victim's colour from the event's position. They fall and are gone after `KILL_PARTICLE_TIME_SEC` (0.6 s).
- **Shake.** `Impact.shakeOffset()` moves the world by at most `SHAKE_MAX_PX` (6 px), fading to nothing in `SHAKE_TIME_SEC` (0.25 s). Another kill restarts it and does not add to it. Only what `drawWorld()` draws moves, the names above the players included. The overlays and the reticle stay, and the aim is computed without it. The theme's plain backdrop colour is first filled over the whole canvas, so the moved world leaves no earlier frame at the edges.
- **Hit-pause.** A few frames held still at a kill, for `HIT_PAUSE_MS` (60 ms), only if the current player is the killer or the victim. `renderWorld()` draws the world once to an offscreen canvas, on the first frame after the kill, and copies that picture until the pause ends. Messages, keys, the aim, the reticle and the overlays go on, and the next frame shows the newest state. A kill during a hit-pause does not make it longer.

**Reduced motion.** While the system asks for less motion (`prefers-reduced-motion`, read by `isReducedMotion()`), a kill causes neither a shake nor a hit-pause, and there is no [replay](#replay-replayjs). The particles and the quiver stay.

### Replay ([Replay.js](../../frontend/public/Replay.js))

- **Winning kill**: the death that ends a round with a winner, a player or in a match with teams a team (`winnerTeam`), the last round of a match included.
- **Replay**: the last moments around a winning kill, shown again at half speed, with the word "Replay" at the bottom centre.

The server sends nothing for it: the client shows pictures of what it has drawn itself, so a replay shows a cloaked player only as this client saw it then, and includes the shake and the hit-pause.

- **Pictures.** In a match room, `keep()` copies the canvas after `renderWorld()` and before the overlays, for the last 1.2 s, at most `REPLAY_PICTURES_PER_SEC` (60) a second. Each has half the size of the room in game pixels (400x300), which is the size of the art's own pixels. The at most 72 canvases are used again and take about 35 MB. `reset()` frees them: when the game is left, also with the browser's Back button, and when the client joins or rejoins a room. In free play and with reduced motion none are kept.
- **Start.** `isWinningKill()` finds it in the update that ends the round, which carries the new phase and the deaths of its tick: the phase leaves `playing`, somebody has won, and somebody other than the winner has died, or with teams somebody who is not of the team that won, as `match.scores` tells. So there is no replay after a draw, or after a win because the others left. `start()` also refuses one with reduced motion, or with less than `REPLAY_MIN_MS` (0.5 s) of pictures, as after a join or on a page that was hidden.
- **Times.** It begins `REPLAY_DELAY_MS` (0.4 s) after that update, and shows what happened from `REPLAY_BEFORE_MS` (1 s) before the update to `REPLAY_AFTER_MS` (0.2 s) after it at `REPLAY_SPEED` (0.5), so it takes 2.4 s. With fewer pictures it begins with the oldest one and is shorter. It is over 2.8 s after the update, which fits in the 3 s of `round_over` (see [backend.md](backend.md#matches)).
- **Meanwhile** it stands in for the world only. The overlays and the reticle are drawn over it, and messages, keys, the aim and the sounds of the game go on. No sound plays again, and no pictures are taken. It ends at once when the phase changes, as at the start of the next round's [countdown](#match-score-matchscorejs), or when the game is left.
- **Soon after a countdown** the pictures from before the kill show the players as they waited for it to end. The numbers are an overlay, so they are not in them.

### Kill feed ([KillFeed.js](../../frontend/public/KillFeed.js))

The last kills, at the top right, below the training box if there is one. A line shows the killer's name, an arrow and the victim's name, each in the player's colour and cut to `OVERLAY_NAME_LENGTH` (16) characters. It stays for `KILL_FEED_TIME_MS` (4 s), the newest is first, and there are at most `KILL_FEED_MAX_LINES` (4).

`add()` stores the names and colours when the event arrives, so a player who leaves later stays named. A player the client does not hold at that time, such as a killer who has left, is shown as "?". For a death in the lava (`cause` `lava`) "Lava", in its own colour, stands in place of the killer, and for one in spikes (`cause` `spikes`) "Spikes" (`SPIKES_COLOR`).

**Calls.** A line can end with a call in `KILL_FEED_CALL_COLOR`, a gold. `KillCalls.call()` in [KillCalls.js](../../frontend/public/KillCalls.js) works it out from the `player_died` events this client has seen, so who joined late sees fewer calls, and the server sends nothing for it:

- **Revenge**: a kill of the player who killed the killer last in this match, also in an earlier round. The line says "Revenge!". A revenge settles the score: the same death does not count for a second one, so if B kills A again, with no death of B in between, that line says nothing.
- **Double kill**: a kill at most `DOUBLE_KILL_MS` (2 s) after the killer's last kill in this round. The line says "Double kill!", also when it is a revenge too, and also for the second of two deaths one blast makes. Times are on the server's sim clock, the `simTimeMs` of the message that carries the event, so network latency does not count. A third kill as soon after gets the same call: there are no calls for three or more.
- A death that gives nobody a kill, such as a suicide or a death in the lava or in spikes, calls out nothing and counts for neither.

`KillCalls` forgets the last kills when a round's countdown starts, and everything when a new match starts (the countdown of round 1, see `isRoundStart()` below), when the client joins another room, and on `reset()`. Free play has the same calls, and only forgets on a join or a reset.

### Match score ([MatchScore.js](../../frontend/public/MatchScore.js))

In a match room every `GameState` message carries `match` (see [backend.md](backend.md#matches)). `drawMatchScore()` draws it at the top centre, and returns where it ends, for players and spectators: a line per player with its name, cut to `OVERLAY_NAME_LENGTH` (16) characters, and its wins, in the player's colour. Below them it says that the game waits for a second player, who won the round or the match, or "Draw". In free play there is no `match` and nothing is drawn.

**Teams.** In a match with [teams](backend.md#matches) each entry of `match.scores` has `team` and the wins of the team. The score then has one line per team instead, team 1 first, with the names of its players in the order they joined, separated by commas, and the wins of the team, in the colour of the team, as "Ann, Cy  2". A team of more than `TEAM_NAMES_PER_LINE` (4) players goes on in the lines below, without the wins. When a team has won, `match.winnerTeam` names it, and the line below says "Orange wins the round" or "Blue wins the match" (`TEAM_NAMES`). An award is in the colour of its player's team.

**Switching teams.** While the current player may switch teams, a hint at the bottom centre says "Press T or View to switch teams" (`TEAM_SWITCH_HINT`), and T, in either case and without a modifier or a repeat, or the View button of an Xbox controller (standard mapping index 8, `Gamepad.js`), sends `SwitchTeam`. `canSwitchTeam()` in [TeamSwitch.js](../../frontend/public/TeamSwitch.js) decides as the server does: in a match with teams, outside the rounds (`waiting`, `countdown`, `round_over`, `match_over`, `paused`), and not for the last player of its team once a match is on. The server sends a full update with the new team, which recolours the player. There is no on-screen button for the player's own switch; the game master's moves are buttons of the Teams section (see [TeamsPanel](#teamspanel-componentsteamspaneljs)). The controls on the game page list T and View.

**Pause.** During `paused` the score keeps the winner and the awards, and says "The game master is changing the settings" below the winner (`PAUSED_STATUS`). Once the game master has changed the teams during the pause the match has no winner and no awards, as the scores start again, and the score says only "The game master is changing the settings". The game master sees "Press O to change the settings" at the bottom during `match_over`, above the hint to switch teams when both show (see Pause under [GamePage](#gamepage-pagesgamepagejs)).

**Awards.** At the end of a match `match` carries the [awards](backend.md#matches) of the match, and for the 6 s of `match_over` a line per award follows the winner, in the order sent: its title, the player's name cut to 16 characters, and the count, as "Trigger-happy  Ann  12", in the colour of that player, also one that has left. `AWARD_TITLES` names the kinds: "Best catcher" (`catches`), "Head stomper" (`stomps`), "Trigger-happy" (`shots`), "Always dashing" (`dashes`) and "Own worst enemy" (`self_kills`). A kind that is not there is not shown, so the server can add one before the client knows it. With 16 players and all five awards the box still fits on the canvas.

**Crown.** The [leader](backend.md#matches) of a match wears a crown. `matchLeader()` in [Crown.js](../../frontend/public/Crown.js) works it out from `match.scores`: the one player with the most wins, or with teams the one team, and nobody with a tie for the most, before anybody has won, or in free play. No message names it. `crownedIds()` gives the players that wear it: the leader, or every player of the leading team. The score draws the crown to the left of the leader's line, or of the leading team's, and leaves as much room at the right, so that the names stay centred. `GameStateManager.markLeader()` tells each player whether it leads after every update, and `PlayerGameObject.drawLeaderCrown()` draws the crown centred above its head: over the arrow icons, or for the current player over its marker. A player that a [cloak](#items) hides from this client is drawn as a shimmer only, so it has no crown in the arena, and the score does not tell where it is. The crown is the `crown` frame of `crown.png`, which `scripts/generate-art.js` draws, or a plain gold shape with three points until the sheet loads.

**Round start.** The server forgets the held keys when it places the players, at the start of the countdown of a round. So when `isRoundStart()` finds that a countdown has started, `Game.resendMoveKeys()` sends a key-down for A and D if they are still held, the last pressed one last. The server remembers them, and the player walks as soon as the countdown ends, without a new press. Nothing is sent again when `playing` starts. W, S and Space are not sent again, since they act when they are pressed, not while they are held.

**Countdown.** During the countdown `match` carries `countdownEndMs`, the sim time at which it ends. `Countdown` in [Countdown.js](../../frontend/public/Countdown.js) times that end from when each message arrived, `simTimeMs` before it, so it is off by the network latency. Of the messages of one countdown the one that puts the end earliest counts, so one that was held up on its way does not turn the countdown back. `draw()` shows 3, 2 and 1 large in the middle of the canvas, `COUNTDOWN_STEP_MS` (0.6 s) each, and then "Go!" for `COUNTDOWN_GO_MS` (0.5 s), also to spectators. A client whose first message comes later starts at the step that is due. A match that ends during the countdown, since a player left, ends it without "Go!". Each step has a sound (see Sounds below).

### Lava ([Lava.js](../../frontend/public/Lava.js))

In a match with sudden death `match` carries `lava` during a round: when its surface starts and ends, in sim time, and where (see [backend.md](backend.md#websocket-protocol)). `Lava` works out where the surface is in each frame, also for a client that joined while it rose.

- **Clock.** The client does not keep the sim clock, so it counts on from when an update with `simTimeMs` arrived. Of the updates of one round the one that took the least time to arrive counts, so that a late one does not move the lava back.
- **Surface.** `draw()` fills the room below it, see-through, so that what lies there shows faintly. Its waves are at most `LAVA_WAVE_HEIGHT_PX` (1.5 px) off the height that kills. With reduced motion it is flat, and still rises. When the round ends it stays where it was for `REPLAY_AFTER_MS` (0.2 s), though it kills nobody any more, so that the hit-pause and the [replay](#replay-replayjs) of the last kill show it.
- **Notice.** `drawWarning()` shows "Sudden death" for the 3 s (`LAVA_WARNING_MS`) before it rises.

### Sounds ([Sounds.js](../../frontend/public/Sounds.js))

The sounds come from the change between an object's old and new server state, like a shot's break and a crumbling platform that goes, or from the times the client keeps of such a change, like a full charge and the end of a cooldown, so the server sends nothing for them, except for a kill, the pop of a shield and the throw of a jump pad, which have events, and for a countdown, whose end is in `match`. `SOUNDS` describes each as layers of tones and filtered noise, which `SoundPlayer` makes with the Web Audio API. There are no sound files.

| Sound | When | Found by |
|-------|------|----------|
| `shot` | `sht` ends and `ac` drops, or `ac` drops as a cloak ends, which hid `sht` | `PlayerGameObject.changeSounds()` |
| `fullCharge` | A player's shot reaches full charge | `PlayerGameObject.takeFullCharge()`, asked each frame |
| `break` | `sht` ends with a break (`isShotBreak()`) | `PlayerGameObject.changeSounds()` |
| `ready` | The shot cooldown after a release that fires or a break ends, while the player has an arrow | `PlayerGameObject.takeShotReady()`, asked each frame |
| `catchOpen`, `catchMiss`, `catchReady` | A catch window opens, closes without a catch, or the cooldown after the miss ends | `PlayerGameObject.takeCatchSounds()`, asked each frame |
| `dashReady` | The dash cooldown, `DASH_COOLDOWN_SEC` (0.5 s) from a dash (`dsh` true with a new `dcd`), ends, or later once a committed player can move again | `PlayerGameObject.takeDashReady()`, asked each frame |
| `landing` | An arrow's `ag` becomes true | `ArrowGameObject.changeSounds()` |
| `bounce` | A bouncy arrow's `bnc` grows. Several bounces in one update make one sound | `ArrowGameObject.changeSounds()` |
| `pickup` | `ac` grows on a player that lives and lived before, and `shcd` did not change (a room reset refills the arrows too, but it also moves `shcd`) | `PlayerGameObject.changeSounds()` |
| `fuseTick` | The fuse of a hot potato ticks, or a player has just got one | `PlayerGameObject.takeFuseTick()`, asked each frame |
| `countdown`, `go` | A countdown shows 3, 2 or 1, or "Go!" | `Countdown.takeStep()`, asked each frame |
| `kill` | `player_died` | `GameStateManager.handlePlayerDied()` |
| `shieldPop` | `shield_popped` | `GameStateManager.handleGameStateUpdate()` |
| `jumpPad` | `jump_pad_used` | `GameStateManager.handleJumpPadUsed()` |
| `crumble` | A crumbling platform's `gone` becomes true | `CrumbleGameObject.changeSounds()` |

- Every player's sounds play, except those of a player that a cloak hides from this client: `GameStateManager.playSoundOf()` drops them, a kill by such a player included. The cues of a player's bow, catch and dash, the sounds in `OWN_ONLY_SOUNDS` (Sounds.js), are heard only by that player: `GameStateManager.playSound()` drops them when another player causes them, though every player sees the cues. Only the fuse of a hot potato is heard from it too. Those that another player causes are quieter (`SOUND_OTHERS_VOLUME_RATIO`): an arrow's landing or bounce is caused by its owner, a kill by the killer, the pop of a shield and the ticks of a fuse by its holder, and a jump pad's throw by who it throws.
- The first state seen of an object makes no sound, so joining a game is silent.
- The same sound does not start twice within `SOUND_REPEAT_MS` (50 ms).
- A cue sound the client times itself (`ready`, `dashReady` and the catch's) plays only within `CUE_SOUND_LATE_MS` (250 ms) of when it is due (`PlayerGameObject.takeDue()`), so a page that was hidden does not play stale ones when it shows again.
- Browsers allow sound only after a click or a key, so `unlock()` runs on each one on the page, the lobby included, and on each button press of a controller that is read. A browser may still refuse a controller's. Until then, and in a browser without Web Audio, `play()` does nothing.

**Mute.** M and the button below the canvas call `Game.toggleMuted()` (GameModule.js), which tells React through the `onMutedChange` callback. The choice is kept in `localStorage` under `towerfall.muted`. If it cannot be stored, it holds until the page closes.

### Constants ([Constants.js](../../frontend/public/Constants.js))

Game timing and rendering constants:
- `BULLET_SPEED_PX_SEC = 1024.0`
- `BULLET_LIFETIME_SEC = 0.05`
- `ARROW_DESTROY_ANIMATION_TIME = 0.2`
- `PLAYER_DIED_ANIMATION_TIME_SEC = 3.0`
- `COLLISION_ANIMATION_TIME_SEC = 0.5`
- Kill effect settings (`KILL_PARTICLE_*`, `SHAKE_*`, `HIT_PAUSE_MS`): particles, shake, hit-pause
- Sound settings (`SOUND_*`): volume, volume of other players' sounds, repeat time, and `CUE_SOUND_LATE_MS`, how late a cue sound the client times may still play
- Arrow quiver settings (`ARROW_QUIVER_*`)
- Player sprite settings (`PLAYER_*`, `AIM_LINE_*`): pose rule, bow angles, colour saturation and lightness, also of a committed player, aim line
- Radius of a player of the normal size: `PLAYER_RADIUS_PX = 20`, mirroring the server's `PlayerRadius`
- Air moves: `PLAYER_MAX_AIR_MOVES = 2`, mirroring the server's `PlayerMaxJumps`, and `BOOTS_AIR_MOVES = 3`, mirroring `FeatherBootsAirMoves`
- Dash trail settings (`DASH_TRAIL_*`): number of copies, interval, fade time, opacity
- Backdrop colour while the theme is unknown, and block cell size (`BACKDROP_COLOR`, `BLOCK_CELL_PX`)
- Shot timing: `SHOT_FULL_CHARGE_SEC = 0.8`, `SHOT_OVERCHARGE_BREAK_SEC = 1.0`, `SHOT_BREAK_COOLDOWN_SEC = 1.0`, `SHOT_COOLDOWN_SEC = 0.5`, mirroring the server's `ArrowMaxPowerTimeSec`, `ArrowOverchargeBreakSec`, `ArrowBreakCooldownSec` and `ArrowShotCooldownSec`
- Cue settings (`SHOT_CUE_*`, `SHOT_SHAKE_*`): `CUE_FRAME_SEC`, the time of a frame of a shot or catch cue, the shot cue's distance from the body and plain colours, and the bow's shake time and step
- Catch settings (`CATCH_CUE_*`, `CATCH_FLASH_*`): `CATCH_COOLDOWN_SEC = 0.75`, mirroring the server's `PlayerCatchCooldownSec`, the catch cue's plain colours and line width, `DASH_COOLDOWN_SEC = 0.5`, mirroring `PlayerDashCooldownSec`, and the catch flash's time, sizes and colour
- Item, explosion, shield, swap, mine, blink, black hole, recall arrow, feather boots, magnet, cloak, giant, hot potato and low gravity settings (`ITEM_BOB_*`, and a prefix per kind, such as `BOMB_*`, `SHIELD_*`, `EXPLOSION_*`, `HOT_POTATO_*`): bob, plain shapes, also of an unknown kind, colours of special arrows, colours, sizes and swirl speed of an open black hole, size of the mark on a landed recall arrow, bubble and pop of a shield, times, sizes and colours of the rings of an explosion and a swap, size, colours and blink time of a mine's light, the puff of a blink, the time, plain shape and wings of feather boots, the time, colours and arcs of a magnet, the time and colours of the giant item, the time, plain shape, transparency and shimmer of a cloak, the time, ticks, colours, size and glow of a hot potato, and the colours of the moon and the tint of the low gravity
- Time left settings (`EFFECT_BAR_*`): place, size, gap and track colour of the bars under the current player
- Aim sending: `AIM_SEND_INTERVAL_MS = 50`, `AIM_SEND_TOLERANCE_RAD = 0.01`
- Controller settings (`PAD_*`): press and release levels, reticle and shot distances
- Spectator text settings (`SPECTATOR_TEXT_*`)
- Training overlay settings (`TRAINING_TEXT_*`)
- Overlay margin and name length (`OVERLAY_MARGIN_PX`, `OVERLAY_NAME_LENGTH`)
- Match score settings (`MATCH_SCORE_*`, `MATCH_STATUS_COLOR`)
- Countdown settings (`COUNTDOWN_*`): number and time of the steps, which mirror the server's `roundCountdown`, time of "Go!", font, colours, outline
- Room effect banner settings (`ROOM_EFFECT_*`): font, colours, padding, height, gaps
- Lava settings (`LAVA_*`): colours, waves, the notice and how long it shows
- Kill feed settings (`KILL_FEED_*`)
- Plain reticle settings (`RETICLE_*`): size, line and outline widths, colours
- Replay settings (`REPLAY_*`): times, speed, pictures per second, the label

## React Application

### Routing ([App.js](../../frontend/src/App.js))

Simple two-route setup using `BrowserRouter` and `Routes` in `App`:
- `/` -> LandingPage (lobby)
- `/game` -> GamePage (active game)

### LandingPage ([pages/LandingPage.js](../../frontend/src/pages/LandingPage.js))

Game lobby with create/join forms.

**State**: activeOption, roomName, roomCode, playerName, roomPassword, isSpectator, error, isLoading, maps, selectedMap, mapsStatus (loading, failed or ready), mapLoads, roundsToWin, wantsTeams, advancedOptions (the choices of the window of advanced options in effect: mapRotation, suddenDeath, itemChoice, itemDropIntervalSec, untickedKinds, disabledFeatures), advancedDraft (the choices of the open window, null while it is closed), items, itemsFailed

**Key functions:**
- `loadMaps()` - Fetches available maps on mount, and again on each press of Retry (`retryMapLoad()`)
- `loadItems()` - Fetches the kinds of items on mount
- `handleCreateGame()` - Validates fields, calls API, navigates to /game with query params
- `handleJoinGame()` - Validates fields, calls API, includes training mode params if applicable

**Errors:** when a create or a join is refused, the form shows the `error` text of the server's response, such as "invalid room password" or "Room is full". Without a response, or when it has no such text, the form shows "Failed to connect to server". Either way it can be sent again.

**Maps:** a failed load of the maps (a timeout, a network error or a 5xx) is tried twice more, 1 s and then 2 s later; a 4xx is not tried again. Until the maps arrive the map select says "Loading maps..." and is disabled. Once the tries are spent, the create form shows "Failed to load maps" below the map select, with a Retry button that loads them again, tries included. This error (`mapsStatus` failed) is kept apart from the forms' `error`: a submit does not clear it, loaded maps do not clear a form's error, and the join form never shows it. Leaving the page cancels a retry that is waiting. Each failed try logs one "Error loading maps:" line to the console.

**Form fields:**

| Create Game | Join Game |
|-------------|-----------|
| Room Name | Room Code |
| Player Name | Room Password |
| Map Selection | Player Name |
| First to | Join as Spectator checkbox |
| Teams | |
| Advanced options button, and the line below it | |

**First to** is the number of round wins that wins a match: 3, 5 (preselected) or 10, or free play, which is sent as `roundsToWin: 0`. The name fields, Room Name included, take at most 64 characters, the server's limit.

**Teams** says who plays against whom in a match: "Everyone for themselves" (preselected) or "Two teams", sent as `teams` (see Teams under [backend.md](backend.md#matches)). Free play has no rounds, so there it shows "Everyone for themselves", is disabled, and is sent as `false`; the choice comes back with the rounds. It stays on the form, outside the window of advanced options, and the line under that window's button does not count it.

**Advanced options** opens [AdvancedOptionsDialog](../../frontend/src/components/AdvancedOptionsDialog.js), a `<dialog>` with the settings of a game other than its map, rounds and teams: New map every round, Sudden death, Items, Item Drop Rate, and a checkbox per [optional feature](backend.md#matches), all ticked at first. The window works on a draft: it opens with the choices in effect, **OK** puts its draft in effect and closes it, and **Cancel** or Escape closes it and drops the draft, so the line below the button and the request stay as they were. It is one component with its draft passed in (`options`, `onChange`) and its buttons' handlers (`onOk`, `onCancel`), so that the game page can show it too; without `onOk` it is read only and has one **Close** button. Below the button a line reads "Default settings", or "n settings changed" ("1 setting changed"), counting each setting that differs from its default and applies: in free play none of the settings of a match counts, and without items the item drop rate does not (`settingsSummary()`). The fields below are in the window.

**Optional features** are the checkboxes Comeback shields, Item vote, Awards, Jump pads, Spikes and Crumbling platforms, under "Features". "Start Game" sends the unticked ones as `disabledFeatures`, sorted, such as `["awards", "spikes"]`, and leaves it out when every one is ticked, so that the request is the one sent before the window existed. Comeback shields, Item vote and Awards belong to a match: in free play they are unticked, disabled and not sent, and come back with their choice when rounds are chosen again, as map rotation does. `requestSettings()` builds this part of the request, the same way for every setting in the window.

**New map every round** is a checkbox, ticked at first, sent as `mapRotation` (see [backend.md](backend.md#matches)). Free play has no rounds, so there it is off and disabled, and sent as `false`; the choice comes back with the rounds. While it is ticked a hint below the map says that this is the map of the first round. The browser tests untick it unless a test asks for rotation (`fillCreateForm()` in `test/e2e/game.js`, which opens the window to set map rotation, sudden death, items and the features), since they rely on their map.

**Sudden death** makes lava rise after 40 s of each round, as its hint says. It is sent as `suddenDeath`, and is not ticked at first. In free play it is off, disabled and sent as `false`, and it has its tick back when rounds are chosen again.

**Items** says which items drop:

| Option | Request |
|--------|---------|
| All items (preselected) | `itemDrops: true` without `itemKinds`, so that kinds added to the server later drop too |
| No items | `itemDrops: false` |
| Select items | `itemDrops: true` and `itemKinds`, the kinds that are on |

"Select items" opens [ItemsDialog](../../frontend/src/components/ItemsDialog.js), a `<dialog>` with a grid of a card per kind from `getItems()`: its picture, name and description. A click turns the card on or off, which shades it. All are on at first. Ok or Escape closes the window, which opens over the window of advanced options and leaves that one open. The field then reads "Selected items (n of m)", so that picking "Select items" again is a change, which opens the window again. The choices stay while the window is closed or another option is chosen. With every item off, "Start Game" is disabled and a hint says why, in the window and, while it is closed, on the form. The option is disabled until the list is there. If the list cannot be loaded a note says so, and the other two options still work.

**Item Drop Rate** is how long after the start, or after the last item was taken, the next one drops: 2, 5, 10 (preselected), 20 or 30 s, sent as `itemDropIntervalSec`. With "No items" it is disabled and not sent.

A card's picture is drawn by `drawItemIcon()` of [ItemIcon.js](../../frontend/public/ItemIcon.js), which `GameModule.js` puts on `window`: the item's sprite, or its plain shape until the sheet loads and for a kind without a frame.

### GamePage ([pages/GamePage.js](../../frontend/src/pages/GamePage.js))

Container component that extracts URL parameters and renders GameWrapper.

**URL query parameters** (read with `useLocation()` in `GamePage`):
- `roomId`, `playerId`, `playerToken` - Session identifiers (required)
- `canvasSizeX`, `canvasSizeY` - Canvas dimensions (required)
- `roomCode`, `isSpectator` - Optional
- Training mode: `trainingMode`, `tickMultiplier`, `maxGameDurationSec`, `maxKills`

Redirects to `/` with `navigate('/')` if required parameters missing.

The heading names the room ("Game Room: <name>"): the `roomName` of the room's settings from the newest full update, so that it follows a rename, and in a training room, which has no settings, the name of the rejoin.

Above the game the page shows "Game master: <name>" for the room's [game master](backend.md#game-master), the player who may manage its bots, and "Game master: you" to the game master itself. With none it shows nothing. `GameModule` takes it from the newest full update (`gameMasterId`, with the name from that player's state in the same update) and passes each change to the page through `onGameMasterChange`, as it passes the room's name through `onGameInfoChange`. An update that is not full, or a full one older than the last applied, leaves it as it is.

**Settings.** In a room with settings (not a training room) the page shows a "Settings" button, which opens the "Advanced options" window of the create form ([AdvancedOptionsDialog](#landingpage-pageslandingpagejs)) through `RoomSettingsDialog` ([components/RoomSettingsDialog.js](../../frontend/src/components/RoomSettingsDialog.js)), with the room's settings and above them a "Room Name" field, a "Map" choice, "First to" ("Free play (no rounds)", or 1 to 10 rounds), which switches the room between free play and matches, and "Teams" ("Everyone for themselves" or "Two teams", as on the create form), sent as `teams`. Which fields are enabled follows the mode of the draft, not the room's, so choosing free play disables and leaves out the settings of a match, and choosing rounds enables them; free play also ends the room's teams, and there "Teams" shows "Everyone for themselves" and is disabled, while the choice comes back with the rounds. A change of "Teams" starts a new match, with the players split at random into two teams or without teams (see Changing teams under [backend.md](backend.md#matches)), so one OK can take a room in free play to a match of two teams. "Map" lists the server's maps, which the page loads when the window first opens, after "Keep current map", which it shows until a map is picked or while none waits: a new map is a one-off choice, not a setting, so the window sends `mapType` only when one is picked. `GameModule` passes the room's `settings`, its `pendingSettings` and the phase of its match to the page through `onRoomStateChange`, as it passes the game master. The window opens on the pending settings while some wait, and else on the settings in effect, and follows them until the game master changes a choice, which starts a draft. **OK** sends the whole settings with `changeSettings()`, `roomName` included, and closes the window once the server accepts them; with nothing changed from what the window opened on it sends no request and closes, while sending the settings in effect back while others wait cancels those. A refusal keeps the window open with the server's error and the draft. **Cancel** and Escape close it and drop the draft. The game master can change every setting at any time: during the rounds of a match (`countdown` to `match_over`) the window says "A change applies next round; the room name changes at once", and while settings wait it says "These settings wait for the next round". While settings wait, every player's page says "Settings change next round" under the Settings button, until the full update of the next round. The name it can change at any time, a round included; it takes at most 64 characters, and with it empty or only spaces OK is disabled and a hint says "The room needs a name". The keys typed into the field are not the game's (see `handleKeyDown`). Everyone else sees the window read only, with "Only the game master can change the settings" and one **Close** button. The page loads the kinds of items once, for the window of items.

**Pause.** During `match_over` the game master sees "Press O to change the settings" at the bottom of the canvas (`PAUSE_HINT`). O, in either case and without a modifier or a repeat, calls `onPauseKey` with `pause` (`pauseKeyAction()` in [Pause.js](../../frontend/public/Pause.js)), and the page calls `pauseMatch()` and opens the window, which then has a "Resume" button beside OK and Cancel, also when the game master opens it again with "Settings". During `paused` O again, or that button, drops the window's draft, calls `resumeMatch()` and closes it. O does nothing for anyone else, in other phases, or typed into a text field; a checkbox of the window does not take it. The controls on the game page list O.

Below that row the page renders [BotsPanel](#botspanel-componentsbotspaneljs), the "Bots" section, which shows the room's bots and gives the game master buttons to add and remove them, and in a match room with teams [TeamsPanel](#teamspanel-componentsteamspaneljs), the "Teams" section. `GameModule` passes the teams to the page through `onTeamsChange`, as it passes the game master: from the `scores` of the newest full update, and null in a room without teams, where the page has no Teams section.

### BotsPanel ([components/BotsPanel.js](../../frontend/src/components/BotsPanel.js))

The "Bots" section above the game, below the room's info: the room's bots of the Bot Service, by name. GamePage renders it with the room ID, the player token from the URL, and whether the player is the game master. React draws it, not the game engine, as everything around the canvas (see [Hybrid Design](#hybrid-design)).

- **Everybody in the game** sees the name of each bot, in the order they were added. Only the game master sees a "Remove" button at each and "Add bot". The buttons come and go with the role, as `onGameMasterChange` reports it.
- **Add bot** adds a rule-based bot named "Bot 1", or "Bot N" with the lowest N that no bot in the list has (`nextBotName()` in [botNames.js](../../frontend/src/botNames.js)).
- **Models:** if the Bot Service has models, the game master chooses next to "Add bot" between "Rule-based", the default, and "Neural network, generation N" for each, and the add names the chosen one as `neural_network` with its `modelId`. Without models there is no choice, and bots are rule-based. The page asks for the models with `getBotModels()` once, when it opens.
- **The list** is asked for with `listBots()` when the page opens, after each click, and every 10 s, so that the page shows what others did. Only the answer to the newest request is shown. The section is hidden while the list cannot be had, so a deployment without the Bot Service shows none. For others than the game master it is hidden while there is no bot.
- **While a request runs** its button is disabled, until the list after it is there, so the next name counts the bot just added. A refusal shows the server's error, such as "This game has the most bots it can have", and clears with the next click.
- **Focus:** a clicked button gives up the focus, so that Space dashes and does not press it again. So does the choice of a model once it changes.

Below the game a player sees how to connect an Xbox controller, since the browser reports none before a button on it is pressed, and the controls of all devices in a `<details>` that starts collapsed. A spectator sees neither.

### TeamsPanel ([components/TeamsPanel.js](../../frontend/src/components/TeamsPanel.js))

The "Teams" section above the game, below the "Bots" section, only in a match room with teams. GamePage renders it with the room ID, the player token from the URL, the teams from `onTeamsChange`, and whether the player is the game master.

- **Everybody in the game** sees the players of Orange and of Blue by name, in join order, as the newest full update has them, so a switch with T or a move shows on every page with the full update it sends.
- **The game master** sees a "Switch team" button at each player, itself and bots included (accessible name "Switch team of <name>"), which sends the other team with `setPlayerTeam()`. As the buttons of the Bots section, it gives up the focus on a click, so Space dashes, is disabled while its request runs, and shows the server's error on a refusal, such as "Teams change only between rounds". It stays enabled while a round is played, and the server's 409 says why. The buttons come and go with the role.

### GameWrapper ([components/GameWrapper.js](../../frontend/src/components/GameWrapper.js))

Bridge between React and game engine.

**Props**: roomId, playerId, playerToken, canvasSizeX, canvasSizeY, setPlayerName, setRoomName, setRoomCode, setRoomPassword, setGameMaster, setTeams, setRoomState, onPauseKey, onExitGame

**Initialization** (the `useEffect` that calls `initGame()`):
- Creates canvas ref
- Calls `window.gameInstance.initGame()` with callbacks for connection status, game info, mute changes, and errors
- Does nothing on unmount: the browser's Back button leaves the game open, and the Exit Game button calls `exitGame()`

**Callbacks:**
- `onConnectionChange` - Updates connected state. While it is false the page shows "Connecting to server..."
- `onGameInfoChange` - Propagates room/player info to parent
- `onGameMasterChange` - Propagates the game master, as `{id, name, isYou}` or null, to parent
- `onTeamsChange` - Propagates the teams, as `[{playerId, name, team}]` or null, to parent through `setTeams`, once for each change
- `onRoomStateChange` - Propagates the room's settings, the settings that wait for the next round and the phase of its match, as `{settings, pendingSettings, phase}`, to parent, once for each change
- `onPauseKey` - Tells the parent that the game master pressed O, with `pause` or `resume`
- `onMutedChange` - Updates the label of the mute button
- `onError` - Sets the error the page shows. Each successful rejoin clears it with null

## API Client ([Api.js](../../frontend/src/Api.js))

Axios instance with 5s timeout. Base URL from `window.APP_CONFIG.BACKEND_API_URL`, or `http://localhost:4000` when `config.js` leaves it out. `addBot()` waits up to 15 s (`ADD_BOT_TIMEOUT_MS`), as the backend may take 12 s to add a bot.

| Function | Endpoint | Request | Response |
|----------|----------|---------|----------|
| `getMaps()` | GET `/api/maps` | - | `{maps: [{type, name}]}` |
| `getItems()` | GET `/api/items` | - | `{items: [{kind, type, name, description}]}` |
| `createGame()` | POST `/api/createGame` | `{playerName, roomName, mapType, roundsToWin, mapRotation, suddenDeath, teams, itemDrops, itemKinds?, itemDropIntervalSec?, disabledFeatures?}`; `disabledFeatures` only when an optional feature is off | `{roomId, playerId, playerToken, roomCode, canvasSizeX, canvasSizeY}` |
| `joinGame()` | POST `/api/joinGame` | `{playerName, roomCode, roomPassword, isSpectator}` | `{roomId, playerId, playerToken, roomCode, isSpectator, canvasSizeX, canvasSizeY, trainingMode?, tickMultiplier?, maxGameDurationSec?, maxKills?}` |
| `getTrainingSessions()` | GET `/api/training/sessions` | - | `{sessions: [...]}` |
| `listBots(roomId, playerToken)` | GET `/api/rooms/{id}/bots` | `X-Player-Token` | `{success, bots: [{botId, playerName}]}`; returns `bots` |
| `addBot(roomId, playerToken, bot)` | POST `/api/rooms/{id}/bots` | `X-Player-Token`, `{botType, modelId?, playerName}` | `{success, botId}` |
| `removeBot(roomId, playerToken, botId)` | DELETE `/api/rooms/{id}/bots/{botId}` | `X-Player-Token` | `{success}` |
| `getBotModels()` | GET `/api/botModels` | - | `{models: [{modelId, generation}]}`; returns `models` |
| `changeSettings(roomId, playerToken, settings)` | PUT `/api/rooms/{id}/settings` | `X-Player-Token`, the whole settings as a full update carries them | `{success}` |
| `pauseMatch(roomId, playerToken)` | POST `/api/rooms/{id}/pause` | `X-Player-Token` | `{success}` |
| `resumeMatch(roomId, playerToken)` | POST `/api/rooms/{id}/resume` | `X-Player-Token` | `{success}` |
| `setPlayerTeam(roomId, playerToken, playerId, team)` | PUT `/api/rooms/{id}/players/{playerId}/team` | `X-Player-Token`, `{team}` with 1 or 2 | `{success}` |

## WebSocket Communication

### Connection

Each game has a connection of its own, which `initGame()` opens and `exitGame()` closes. The lobby uses only HTTP. The URL names the room, as `/ws?roomId=<roomId>`. With several backend pods, that takes the connection to the pod that holds the room (see [backend.md](backend.md#several-pods)).

- **Join:** every time the connection opens, the client sends `RejoinGame` with the room, player and token of the game.
- **Drop:** when the connection closes with any code but 1000 and 1001, the page shows "Connecting to server...", and the client tries again every 2 s (`RECONNECT_DELAY_MS`) until it connects or the player exits. At most one attempt is under way. The server keeps the player in the room meanwhile.
- **After a successful rejoin** the error on the page goes away. The server starts a rejoined player with no key held, so `resendMoveKeys()` sends a key-down for A and D if they are still held. A shot drawn before the drop has to be drawn again.
- **A refused rejoin**, such as "Room not found" after a server restart, shows the server's error. The client closes the connection and does not try again.
- **Late events:** a message or event of a connection that is no longer the current one is ignored.

### Message Types

**Client -> Server:**

| Type | Payload | Location |
|------|---------|----------|
| `RejoinGame` | `{roomId, playerId, playerToken}` | GameModule.js `rejoinGame()` |
| `Key` | `{key: "W"/"A"/"S"/"D"/"SPACE", isDown: bool}` | GameModule.js `pressKey()`, `releaseKey()`, `resendMoveKeys()` |
| `Click` | `{x, y, isDown, button}` (0=left, 2=right) | GameModule.js `sendClick()` |
| `ClientState` | `{dir}` (aim in radians), while the server's aim for the living player differs, at most every 50 ms, or at once before a Space press (see Aim) | GameModule.js `sendDirection()` |
| `SwitchTeam` | `{}`, when the current player presses T or the controller's View while it may switch teams (see Match score) | GameModule.js `switchTeam()` |
| `ItemVote` | `{kind}`, a candidate of the item vote, when a dead player presses 1 to 3 or D-pad left, up or right while the vote is open (see Items) | GameModule.js `voteForItem()` |
| `ExitGame` | `{}` | GameModule.js `exitGame()` |

**Server -> Client:**

| Type | Purpose |
|------|---------|
| `RejoinGameResponse` | Auth confirmation, room/player info, `mapTheme` (see Blocks and backdrop) |
| `GameState` | Object states + events + training info or match + room effects, numbered by `seq` (see Order of updates). A full update also carries `mapTheme` (see Blocks and backdrop). Also carries `simTimeMs`, which each object named in it keeps in its `clientState`, for the time left of an item, and which times the room effects (see Items) the countdown of a round (see Match score), the lava (see Lava) and the item vote (see Items) |
| `Spectators` | Spectator list update |
| `ExitGameResponse` | Exit confirmation |
| `Error` | Error message |

### Order of updates

The server sends updates in parallel, so two of them can arrive in the wrong order. Every `GameState` message carries `seq`, which grows with each update of the room in the order the server read the states. `GameStateManager` never goes back to an older state:

- What a message says about an object is dropped if a message with a higher `seq` about that object has been applied (`isOutdated()`). The rest of the message still applies, and its events still play.
- A full update says something about every object: one it leaves out is gone. So neither a removed object nor one missing from a newer full update comes back, and an older full update does not remove an object a newer message added.
- The theme follows the newest full update that carried `mapTheme`, so a late full update of a map the room has left changes neither the blocks nor the theme.
- The game master follows the newest full update, which carries `gameMasterId` unless the room has none (see GamePage). So do the teams of the Teams section, from its `scores`.
- `trainingInfo` and `match` each follow the newest message that carried them. The room effects follow the newest message, and one without them ends them.
- A successful `RejoinGameResponse` and `reset()` start over (`startUpdateOrder()`), since another room counts from 1 again. They also drop `match`, the countdown, the room effects and the pictures for a replay: the next room may be in free play, and has none. The server sends no update of the room before after that response.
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

60 FPS via `requestAnimationFrame` ([GameModule.js](../../frontend/public/GameModule.js)):

```javascript
animate(timestamp) {
    if (!this.isRunning) return;
    const padChanges = this.updatePad();
    this.updateAim(timestamp);
    // isPadDash: whether the pad pressed a dash in this frame
    this.sendDirection(timestamp, { immediately: isPadDash });
    if (padChanges) this.sendPadChanges(padChanges, timestamp);
    this.updateCanvasScale();
    this.updateCursor();
    this.gameStateManager.render(this.ctx, timestamp);
    this.animationFrame = requestAnimationFrame(this.animate);
}
```

### Render Order ([GameStateManager.js](../../frontend/public/GameStateManager.js))

Steps 1 to 3 are the world, which a kill can shake, and hold still as one picture (see Kill effects above). During a [replay](#replay-replayjs) a picture from before and its label are drawn instead. In a match the world is kept as a picture after step 3, before the overlays.

1. Copy the cached backdrop and block layer, which covers the whole canvas, and tint it while a room effect lasts
2. Draw the jump pads and spikes, then the crumbling platforms, then render all other game objects
3. Render the lava over the blocks and all of these, then the animations, so that a death in it is seen
4. Draw spectator list - top-left
5. Draw the match score - top centre
6. Draw the banners of the room effects - top centre, below the match score
7. Announce the lava - centre, in the upper half
8. Draw the team-switch hint while the current player may switch teams (`drawTeamSwitchHint()`), then above it the pause hint for the game master (`drawPauseHint()`, see Pause under GamePage) - bottom centre
9. Draw the item vote whenever this client only watches (`isWatching()`: a spectator, or a player that is dead), with votes only for a dead player - bottom centre
10. Draw training info overlay, then the kill feed below it - top-right
11. Draw the countdown of a round - centre
12. Draw the reticle at the pointer, over everything else

## Build Configuration

### Scripts (package.json)

```json
"prestart": "node scripts/generate-config.js",
"prebuild": "node scripts/generate-config.js",
"start": "cross-env PORT=4001 craco start",
"build": "craco build",
"test": "craco test"
```

`prestart` and `prebuild` write `public/config.js` before each start and build (see Environment Config below). `test` is Create React App's Jest runner; the game engine's unit tests in `tests/` run with Node's own test runner instead (`task fe:test:unit`, `node --test tests/*.test.mjs`).

### Path Alias (craco.config.js)

`@/` -> `src/`:
```javascript
import Api from '@/Api';  // resolves to src/Api.js
```

### Environment Config

`scripts/generate-config.js` reads `.env` (and the environment) and writes `public/config.js`, for example with both URLs set:

```javascript
window.APP_CONFIG = {
  "BACKEND_WS_URL": "ws://localhost:4000",
  "BACKEND_API_URL": "http://localhost:4000",
  "DEV_MODE": "false"
};
```

The script has no defaults for the URLs: one that `.env` and the environment leave out is missing from `config.js`. `Api.js` then falls back to `http://localhost:4000` for the API, and `GameModule.js` (`defaultOptions()`) to `ws://localhost:4000` for the WebSocket.

`DEV_MODE` is the string `"true"` or `"false"` (default), read by `isDevMode()` ([DevMode.js](../../frontend/public/DevMode.js)). When true, the client draws `collision` events, the points where blocks stop players. `docker-compose.yaml` writes its own `config.js`, with the value from `task compose DEV_MODE=...`. The k8s manifests leave it out, so it is off there.

## Quick Reference

### Key Code Locations

| Area | File | Symbols |
|------|------|---------|
| Game singleton | [GameModule.js](../../frontend/public/GameModule.js) | `Game` constructor, properties |
| WebSocket connect | [GameModule.js](../../frontend/public/GameModule.js) | `connect()`: one connection per game, with reconnect |
| Message routing | [GameModule.js](../../frontend/public/GameModule.js) | `handleMessage()` switch |
| State updates | [GameStateManager.js](../../frontend/public/GameStateManager.js) | `handleGameStateUpdate()` |
| Canvas rendering | [GameStateManager.js](../../frontend/public/GameStateManager.js) | `render()`, `renderWorldOrReplay()`, `renderWorld()`, `drawWorld()` |
| Kill effects | [KillEffects.js](../../frontend/public/KillEffects.js) | `createBurstAnimation`, `Impact` |
| Kill feed | [KillFeed.js](../../frontend/public/KillFeed.js) | `LAVA_KILLER`, `KillFeed` |
| Kill feed calls | [KillCalls.js](../../frontend/public/KillCalls.js) | `REVENGE`, `DOUBLE_KILL`, `KillCalls` |
| Replay | [Replay.js](../../frontend/public/Replay.js) | `isWinningKill`, `Replay` |
| Match score | [MatchScore.js](../../frontend/public/MatchScore.js) | `isRoundStart`, `AWARD_TITLES`, `drawMatchScore` |
| Crown of the leader | [Crown.js](../../frontend/public/Crown.js) | `matchLeader`, `drawCrown` |
| Countdown | [Countdown.js](../../frontend/public/Countdown.js) | `GO_STEP`, `Countdown` |
| Lava | [Lava.js](../../frontend/public/Lava.js) | `Lava`: surface, waves and notice |
| Room effects | [RoomEffects.js](../../frontend/public/RoomEffects.js) | `RoomEffects`: banners and tint |
| Sounds and mute | [Sounds.js](../../frontend/public/Sounds.js) | `SOUNDS`, `OWN_ONLY_SOUNDS`, `SoundPlayer` |
| Sprite frames and drawing | [Sprites.js](../../frontend/public/Sprites.js) | `SHOT_CUES`, `CATCH_CUES`, `FRAMES`, `sprites` |
| Player pose rule | [PlayerPose.js](../../frontend/public/PlayerPose.js) | `nextPose()` |
| Backdrop and blocks | [BlockLayer.js](../../frontend/public/BlockLayer.js) | `BlockLayer` |
| Position interp | [GameObject.js](../../frontend/public/game_objects/GameObject.js) | `interpPosition()` |
| Direction interp | [GameObject.js](../../frontend/public/game_objects/GameObject.js) | `interpDirection()` |
| Aim send decision | [Aim.js](../../frontend/public/Aim.js) | `shouldSendAim()` |
| React-game bridge | [GameWrapper.js](../../frontend/src/components/GameWrapper.js) | `GameWrapper`, the `useEffect` that calls `initGame()` |
| Create game form | [LandingPage.js](../../frontend/src/pages/LandingPage.js) | `handleCreateGame()` |
| Join game form | [LandingPage.js](../../frontend/src/pages/LandingPage.js) | `handleJoinGame()` |
| URL param extraction | [GamePage.js](../../frontend/src/pages/GamePage.js) | `GamePage`, query params parsing |

### Extension Points

| To add... | Modify |
|-----------|--------|
| New game object type | Create class in `public/game_objects/`, add a case to the `switch` on `objectType` in `handleGameStateUpdate()` (GameStateManager.js) |
| New WebSocket message | Add a case to the `switch` in `handleMessage()` (GameModule.js), add handler method |
| New REST endpoint | Add function to src/Api.js |
| New page/route | Add component to src/pages/, add a `Route` in `App` (App.js) |
| Game constants | Update public/Constants.js |
| New kind of item | Add an entry to `ITEM_KINDS` in public/ItemKinds.js, with its frames in Sprites.js, and `drawEffect` or `wearerAlpha` for a player item, with `effectSec` and `effectColor` if it has a time limit, and `effectName` and `roomTint` for a room item |
| New animation type | Add method to AnimationsManager.js |
| New sound | Add its layers to `SOUNDS` (Sounds.js), and play it by that name: from `changeSounds()` for a change of an object's state, or with `playSoundOf()` if a player causes it, `playSound()` for one the client times itself, and `sounds.play()` if nobody causes it. Add it to `OWN_ONLY_SOUNDS` if only the player who causes it should hear it |
| Sprite art | Edit `player.png` or `items.png` in `public/sprites/` with a pixel-art tool. Keep one image pixel per art pixel, with no partly transparent pixels, and draw things facing right |
| Room art | Change a theme's tiles in scripts/room-tiles.js or its backdrop in scripts/generate-room-art.js, not the PNG files, and run `node scripts/generate-room-art.js` from `frontend/` |
| New room theme | Add it at the end of `ROOM_THEMES` (public/RoomThemes.js), its tiles to `TILE_ART` (scripts/room-tiles.js) and a function that draws its backdrop to `BACKDROPS` (scripts/generate-room-art.js), run that script, and name the theme in a map's JSON file (see [backend.md](backend.md#maps)) |
| New sprite frame | Draw it in a free area of `player.png` or `items.png` (or enlarge the sheet), name its rectangle in `FRAMES` (Sprites.js), and draw it with `sprites.draw()`. `task fe:test:unit` checks that it fits the sheet |
