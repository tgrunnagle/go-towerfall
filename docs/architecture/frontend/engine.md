# Game engine and state

> **Covers**: `GameModule`, `GameStateManager`, aiming, the animations manager and the client
> constants.
>
> **Code**: [`frontend/public/GameModule.js`](../../../frontend/public/GameModule.js),
> [`frontend/public/Gamepad.js`](../../../frontend/public/Gamepad.js),
> [`frontend/public/GameStateManager.js`](../../../frontend/public/GameStateManager.js),
> [`frontend/public/Aim.js`](../../../frontend/public/Aim.js),
> [`frontend/public/AnimationsManager.js`](../../../frontend/public/AnimationsManager.js),
> [`frontend/public/Constants.js`](../../../frontend/public/Constants.js)
>
> **Related**: [Game objects and items](objects.md), [Rendering: sprites, blocks and render
> order](rendering.md), [API client and WebSocket communication](protocol.md)

## GameModule ([GameModule.js](../../../frontend/public/GameModule.js))

Singleton `Game` class exposed as `window.gameInstance`. Manages the WebSocket connection of the
open game, input handling, and animation loop. Loading the module connects to nothing. It also puts
`drawItemIcon` and `drawMapPreview` on `window` for the React lobby, which cannot import from
`public/`, and adds `mousedown` and `keydown` listeners that unlock sound (`unlockSounds()`), which
stay. `initGame()` starts loading the sprite sheets (`sprites.load()`).

**Key properties**:
- `canvas`, `ctx` - Canvas element and 2D context
- `gameStateManager` - GameStateManager instance
- `keysPressed` - Map of the held keys, by the names sent to the server (`W`, `A`, `S`, `D`,
  `SPACE`), to the devices that hold each one (keyboard, pad), in the order they were pressed
- `padState` - What the controller did in the last frame, null while it is not read
- `socket`, `wsConnected` - The connection of the open game (null without one), and whether it is
  open
- `playerInfo`, `roomInfo` - Player and room of the open game, with the credentials for `RejoinGame`
- `gameMaster` - The room's game master as `{id, name, isYou}`, or null
- `isSpectator` - Whether this person spectates: the newest full update holds no player of its own.
  Null before the first one
- `teams` - The players of a match room with teams, from the `scores` of the newest full update, as
  `[{playerId, name, team, nextTeam?}]` in join order, or null in a room without teams. `nextTeam`
  is there only for a player that changes team at the next round
- `roomState` - The room's `settings` from the newest full update, its `pendingSettings` and the
  `phase` of its match, each null without one (a training room, nothing waiting, free play)

**Key methods:**

| Method | Purpose |
|--------|---------|
| `initGame()` | Binds canvas, sets up input handlers, starts render loop, connects. For the room and player already open it changes only the canvas and the callbacks. For another one it first exits the open game, which the browser's Back button leaves open |
| `connect()` | Opens the connection of the game and keeps it (see [Connection](protocol.md#connection)) |
| `closeConnection()` | Closes the connection normally and ends the attempts to get it back |
| `handleMessage()` | Routes incoming messages by type |
| `animate()` | requestAnimationFrame render loop |
| `exitGame()` | Sends `ExitGame`, then `cleanupGame()`, which closes the connection |
| `switchRole()` | Sends `SetSpectator` for the other role (the Spectate and Play button) |
| `rejoinGame()` | Sends `RejoinGame`, each time the connection opens |

**Input handling**:
- `handleKeyDown/Up` - W, A, S, D and Space (sent as `SPACE`) -> one `Key` WebSocket message per
  press and per release, without auto-repeat. Space neither scrolls the page nor presses a focused
  button. These presses are ignored once the canvas has left the page, and when they go to a text
  field of the page, such as the room's name in the window of settings, where they are typed (a
  space too) and not sent. Before that, a few keys act on their own, without a modifier or a repeat
  and unless they go to a text field: M mutes or unmutes (see [Sounds](effects.md#sounds-soundsjs)),
  T switches teams when the current player may (`switchTeam()`, see Switching teams under
  [Match score](effects.md#match-score-matchscorejs)), O pauses and resumes for the game master (`pressPauseKey()`, see Pause under
  [Match score](effects.md#match-score-matchscorejs)), and 1 to 3 vote for a candidate of the item vote (`voteForItem()`, see
  [Items](objects.md#items))
- `pressKey/releaseKey` - Press or release a key for one device. The server holds one state per key,
  so a key is sent as pressed by the first device that holds it, and as released once none does
- `handleBlur` - When the window loses focus, releases every key of the keyboard and loses the pad
  (see Controller below). The key-ups would otherwise be lost, and the server steers by the keys it
  believes are held
- `resendMoveKeys` - When the countdown of a round starts, and after each rejoin, sends a key-down
  for A and D if any device holds them (see [Match score](effects.md#match-score-matchscorejs))
- The mouse handlers listen on the whole `document`, not only the canvas, and unlike the key
  handlers do not check that the canvas is on the page.
- `handleCanvasMouseMove` - Stores the mouse position in the window (`mousePosition`) and makes the
  mouse the aim device (`aimWithMouse()`)
- `handleCanvasMouseDown/Up` - `Click` WebSocket message with position and button, through
  `startDraw()`, `releaseDraw()` and `catchOrCancel()`, which the pad calls too; a right-button
  release goes straight to `sendClick()`. Any left or right press on the page sends one, also on its buttons and
  panels, except a click in a window over the page (a `dialog`, such as the window of settings,
  whose OK may lie over the room), so pressing OK during a round fires no arrow
- `updatePad`, `sendPadChanges`, `losePad` - Controller input (see Controller below)
- `sendDirection` - Current player's aim -> `ClientState` WebSocket message, called each frame and
  before each Space press (see Aim below)

**Controller** ([Gamepad.js](../../../frontend/public/Gamepad.js)). The client sends the same
messages for a controller as for the keyboard and the mouse, so the server does not know of it.
`animate()` runs these each frame:

1. `updatePad()` takes the first connected controller with the standard mapping (`findPad()`), and
   only while the canvas is on the page, the client has a current player and the window has focus.
   `readPad()` (Gamepad.js) compares it with the last frame. The left stick and the triggers are
   pressed at one level and released below a lower one (the `PAD_*` constants), so one that wavers
   sends nothing more. The right stick has a single threshold, `PAD_AIM_PRESS`. The `CONTROLS` table
   in Gamepad.js says what each control does.
2. The aim is updated and sent, at once if the frame presses a dash (see Aim below).
3. `sendPadChanges()` sends the rest of what changed: key releases, then A, D and S, W, Space, and
   clicks last. A dash therefore follows the direction pushed in the same frame. The left stick
   pushed up is `W`, so a dash with it jumps first, as on the keyboard. A press of View switches
   teams, as T does (see Switching teams under [Match score](effects.md#match-score-matchscorejs)).

A control that is held when the reading starts counts only after it has been released. That covers
the window getting focus back, a reload, and the press that first makes the browser report the
controller.

When the controller disconnects, or the window loses focus, or the canvas leaves the page,
`losePad()` releases the keys it holds. If it holds a draw, it sends the right click that cancels
the shot, since the release would shoot. If the server had already ended that shot, the click opens
a catch window instead.

Browsers report a controller only after a button on it has been pressed, and some only on HTTPS and
`localhost`. Without one, or where reading it throws, the keyboard and the mouse work alone.

## GameStateManager ([GameStateManager.js](../../../frontend/public/GameStateManager.js))

Manages game object instances, processes server updates, and renders to canvas.

**Key properties**:
- `gameObjects` - Plain object of objectId -> GameObject instance
- `spectators` - Spectator names of the newest `Spectators` list, by its `seq` (`spectatorsSeq`)
- `trainingInfo` - Training mode overlay data
- `match` - How the match stands, null in free play (see [Match
  score](effects.md#match-score-matchscorejs)). A full update without `match`, no older than the
  match shown, sets it to null, as after a switch to free play: the score, the crowns, the lava, the
  countdown, the item vote and the phase go with it
- `settings` - The room's settings from the newest full update (see
  [backend/websocket.md](../backend/websocket.md#websocket-protocol)), null without any, as in a
  training room. A full update without `settings` sets it to null, one older than the last full
  update applied and an update that is not full leave it as it is, and `reset()` clears it.
  `isFeatureOff(name)` tells whether it turns an optional feature off
- `pendingSettings` - The settings that wait for the next round, from the newest full update, kept
  as `settings` is, and null while nothing waits
- `countdown` - Countdown instance, the countdown of the last round that started (see [Match
  score](effects.md#match-score-matchscorejs))
- `currentPlayerObjectId` - Player's own object ID
- `pointer` - Where the reticle is in game coordinates, updated each frame: the mouse position, or a
  point along the controller's aim. Null until the player aims and after `reset()`
- `aimAngle` - The angle a controller aims at, null while the mouse aims (see Aim below)
- `aimOrigin` - Where the player was drawn when its aim was last computed
- `animationManager` - AnimationsManager instance
- `blockLayer` - BlockLayer instance (see [Blocks and
  backdrop](rendering.md#blocks-and-backdrop-blocklayerjs))
- `impact` - Impact instance, the shake and hit-pause of the last kill (see [Kill
  effects](effects.md#kill-effects-killeffectsjs))
- `killFeed` - KillFeed instance (see [Kill feed](effects.md#kill-feed-killfeedjs))
- `replay` - Replay instance, the last pictures of the world and the replay of a winning kill (see
  [Replay](effects.md#replay-replayjs))
- `roomEffects` - RoomEffects instance, the effects of room items (see [Items](objects.md#items))
- `lava` - Lava instance, the lava of a match with sudden death (see [Lava](effects.md#lava-lavajs))
- `sounds` - SoundPlayer instance (see [Sounds](effects.md#sounds-soundsjs))
- `itemVote` - ItemVote instance, the item vote of a match (see [Items](objects.md#items))
- `killCalls` - KillCalls instance, the calls of the kill feed (see [Kill feed](effects.md#kill-feed-killfeedjs))
- `isGameMaster` - Whether the current player is the game master, set by `Game.setGameMaster()`,
  for the pause hint and the O key
- `fullUpdateSeq`, `objectSeqs`, `trainingInfoSeq`, `matchSeq` - The order of updates, reset by
  `startUpdateOrder()`: the first two are advanced by `recordUpdateOrder()` and read by
  `isOutdated()`, the last two are checked in `handleGameStateUpdate()` (see [Order of
  updates](protocol.md#order-of-updates))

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
Steps 1 to 3, and the removal by `object_destroyed` in step 6, skip an object that a newer message
has been applied to, and step 7 skips training info or a match older than the one shown (see [Order
of updates](protocol.md#order-of-updates)).

1. For `fullUpdate`: Remove objects not in payload, except those that an `object_destroyed` event of
   the same message names, which step 6 removes
2. Create new `GameObject` instances by `objectType`
3. Update existing objects with `setServerState()`, and play the sounds of the change. Each object
   in the payload records the message's `simTimeMs` (read by `effectLeftMs()` and
   `CrumbleGameObject.goesInMs()`), and the current player's `isCurrentPlayer`. An update without
   `objectStates` instead clears all running animations (`AnimationsManager.reset()`), and when it
   is full removes every object
4. For `fullUpdate`, unless it is older than the last full update applied: set the block layer's
   theme from `mapTheme` (`BlockLayer.setTheme()`, see [Blocks and
   backdrop](rendering.md#blocks-and-backdrop-blocklayerjs)), and take `settings` and
   `pendingSettings`, each null when the update leaves it out
5. Record the message's `seq` (`recordUpdateOrder()`)
6. Process events: object_created, object_destroyed, player_died, arrow_caught, explosion,
   shield_popped, swap, blink, jump_pad_used (`handleJumpPadUsed()`), collision (drawn only with
   `DEV_MODE` on). One that names an object the client does not hold is ignored, except that a kill
   of an unknown player still gets its line, sound, shake and hit-pause, and a catch or a shield pop
   of an unknown player its ring. An explosion names no object
7. Store training info for overlay, how the match stands for the score and the countdown, which can
   end or start a replay, and the room effects

## Aim ([Aim.js](../../../frontend/public/Aim.js))

The current player's aim is an angle in radians, 0 along +x and positive down the screen. With the
mouse it is the angle from where the player is drawn to the pointer. With a controller it is the
angle of the right stick (see Aim device below). `animate()` runs these in order each frame:

1. `updateAim()` (GameModule.js) stores the pointer, converted from the last mouse position in the
   window to game coordinates (`toGameCoordinates()`), so a resized or moved canvas does not leave
   it off the cursor. While the controller aims it leaves the mouse out.
2. `GameStateManager.updateAim()`, which it then calls, computes the aim from the stored pointer, so
   it stays on the pointer while the player runs or falls under a still mouse. While the controller
   aims, it takes the stick's angle and places the pointer `PAD_RETICLE_DISTANCE_PX` (120) from the
   player along it.
3. `sendDirection()` sends it as `ClientState` when `shouldSendAim()` (Aim.js) allows: the pointer
   position is known, the player exists and is alive, the socket is open, the aim differs from the
   server's by more than `AIM_SEND_TOLERANCE_RAD` the short way round, and `AIM_SEND_INTERVAL_MS`
   has passed since the last send.
4. `updateCanvasScale()` and `render()` draw the frame. `drawReticle()` marks the stored pointer, so
   the reticle shows exactly where the aim points. While it shows, `updateCursor()` hides the system
   cursor over the canvas. Spectators get no reticle and keep the cursor.

Comparing with the `dir` last received, rather than sending on mouse moves, restores the aim after a
spawn or respawn, when the server resets it to straight up.

**Aim device.** The device used last aims. Moving the mouse or pressing one of its buttons makes it
the mouse. Pressing any button or trigger of the controller, or holding its right stick past the
threshold, makes it the controller. `aimAngle` then keeps the last angle when the stick is let go,
also while the player moves. A change to the controller by a button starts at the angle the player
has, or before any aim the one the server has, so the aim does not jump.

**Shooting with a controller.** The server drops a draw whose click is outside the room, so the
controller's draw sends the middle of the room. On release the server shoots from its own position
of the player towards the click. That position can differ from the drawn one, by the width of the
room just after the player wrapped around it, and a near point would turn the arrow. So the release
sends a point `PAD_SHOT_DISTANCE_PX` (100,000) from the player along the aim: a wrap then changes
the direction by about 0.5°, and the usual few pixels by next to nothing.

**Aim before a dash.** With no direction key held, a dash follows the aim the server has, which can
be 50 ms old. So just before the Space key-down, `handleKeyDown()` computes the aim anew and sends
it without waiting for the interval, and `animate()` does the same for a controller's dash. It skips
the send only when the aim matches both the server's last state and the last aim sent, since that
state can be older than the send.

## AnimationsManager ([AnimationsManager.js](../../../frontend/public/AnimationsManager.js))

Holds short effects, as callbacks that draw a frame and return whether they go on. An **effect** is
something drawn or played because of a change in the game, with no influence on it: the server
decides the game, and effects never delay or change what the client sends. The effects that are not
animations are the quiver of an arrow, which is part of how the arrow is drawn, the shake and the
hit-pause, which change how the whole world is drawn, and the sounds.

**Key methods:**

| Method | Purpose |
|--------|---------|
| `createCatchFlash()` | Returns the flash of a caught arrow, see [Catch cues and flash](effects.md#catch-cues-and-flash-playergameobjectjs). A function of the module |
| `createShieldPop()` | Returns the ring of a shield that pops, see [Items](objects.md#items). A function of the module |
| `createSwapRing()` | Returns a ring of a swap, see [Items](objects.md#items). A function of the module |
| `createBlinkPuff()` | Returns the puff at one end of a blink, see [Items](objects.md#items). A function of the module |
| `createExplosionRing()` | Returns the ring of an explosion, see [Items](objects.md#items). A function of the module |
| `registerAnimation()` | Add animation function to active set |
| `createCollisionAnimation()` | Creates collision effect at position, only used with `DEV_MODE` on |
| `reset()` | Drops every running animation, called by `GameStateManager.reset()` and by an update without `objectStates` |
| `render()` | Renders active animations, removes completed ones |

## Constants ([Constants.js](../../../frontend/public/Constants.js))

Game timing and rendering constants:
- `ARROW_DESTROY_ANIMATION_TIME = 0.2`
- `PLAYER_DIED_ANIMATION_TIME_SEC = 3.0`, and the death blink rate
  (`PLAYER_DIED_ANIMATION_BLINK_RATE_SEC`)
- `COLLISION_ANIMATION_TIME_SEC = 0.5`
- Kill effect settings (`KILL_PARTICLE_*`, `SHAKE_*`, `HIT_PAUSE_MS`): particles, shake, hit-pause
- Sound settings (`SOUND_*`): volume, volume of other players' sounds, repeat time, and
  `CUE_SOUND_LATE_MS`, how late a cue sound the client times may still play
- Arrow quiver settings (`ARROW_QUIVER_*`)
- Player sprite settings (`PLAYER_*`, `AIM_LINE_*`): pose rule, bow angles, colour saturation and
  lightness, also of a committed player, aim line
- Radius of a player of the normal size: `PLAYER_RADIUS_PX = 20`, mirroring the server's
  `PlayerRadius`
- Air moves: `PLAYER_MAX_AIR_MOVES = 2`, mirroring the server's `PlayerMaxJumps`, and
  `BOOTS_AIR_MOVES = 3`, mirroring `FeatherBootsAirMoves`
- Dash trail settings (`DASH_TRAIL_*`): number of copies, interval, fade time, opacity
- Backdrop colour while the theme is unknown, and block cell size (`BACKDROP_COLOR`,
  `BLOCK_CELL_PX`)
- Shot timing: `SHOT_FULL_CHARGE_SEC = 0.8`, `SHOT_OVERCHARGE_BREAK_SEC = 1.0`,
  `SHOT_BREAK_COOLDOWN_SEC = 1.0`, `SHOT_COOLDOWN_SEC = 0.5`, mirroring the server's
  `ArrowMaxPowerTimeSec`, `ArrowOverchargeBreakSec`, `ArrowBreakCooldownSec` and
  `ArrowShotCooldownSec`
- Cue settings (`SHOT_CUE_*`, `SHOT_SHAKE_*`): `CUE_FRAME_SEC`, the time of a frame of a shot or
  catch cue, the shot cue's distance from the body and plain colours, and the bow's shake time and
  step
- Catch settings (`CATCH_CUE_*`, `CATCH_FLASH_*`): `CATCH_COOLDOWN_SEC = 0.75`, mirroring the
  server's `PlayerCatchCooldownSec`, the catch cue's plain colours and line width,
  `DASH_COOLDOWN_SEC = 0.5`, mirroring `PlayerDashCooldownSec`, and the catch flash's time, sizes
  and colour
- Item, explosion, shield, swap, mine, blink, black hole, recall arrow, feather boots, magnet,
  cloak, giant, hot potato and low gravity settings (`ITEM_BOB_*`, and a prefix per kind, such as
  `BOMB_*`, `SHIELD_*`, `EXPLOSION_*`, `HOT_POTATO_*`): bob, plain shapes, also of an unknown kind,
  colours of special arrows, colours, sizes and swirl speed of an open black hole, size of the mark
  on a landed recall arrow, bubble and pop of a shield, times, sizes and colours of the rings of an
  explosion and a swap, size, colours and blink time of a mine's light, the puff of a blink, the
  time, plain shape and wings of feather boots, the time, colours and arcs of a magnet, the time and
  colours of the giant item, the time, plain shape, transparency and shimmer of a cloak, the time,
  ticks, colours, size and glow of a hot potato, and the colours of the moon and the tint of the low
  gravity
- Time left settings (`EFFECT_BAR_*`): place, size, gap and track colour of the bars under the
  current player
- Aim sending: `AIM_SEND_INTERVAL_MS = 50`, `AIM_SEND_TOLERANCE_RAD = 0.01`
- Controller settings (`PAD_*`): press and release levels, reticle and shot distances
- Spectator text settings (`SPECTATOR_TEXT_*`)
- Training overlay settings (`TRAINING_TEXT_*`)
- Overlay margin and name length (`OVERLAY_MARGIN_PX`, `OVERLAY_NAME_LENGTH`)
- Match score settings (`MATCH_SCORE_*`, `MATCH_STATUS_COLOR`)
- Countdown settings (`COUNTDOWN_*`): number and time of the steps, which mirror the server's
  `roundCountdown`, time of "Go!", font, colours, outline
- Room effect banner settings (`ROOM_EFFECT_*`): font, colours, padding, height, gaps
- Lava settings (`LAVA_*`): colours, waves, the notice and how long it shows
- Kill feed settings (`KILL_FEED_*`, `DOUBLE_KILL_MS`)
- Team and hint text (`TEAM_*`, `HINT_FONT`, `PAUSE_HINT`, `PAUSED_STATUS`), the crown (`CROWN_*`)
  and the item vote (`ITEM_VOTE_*`)
- Jump pads and spikes (`JUMP_PAD_*`, `SPIKES_*`): how long a pad stays open, plain colours
- Crumbling platforms (`CRUMBLE_*`): colours, crack, shake
- Plain reticle settings (`RETICLE_*`): size, line and outline widths, colours
- Replay settings (`REPLAY_*`): times, speed, pictures per second, the label
