# API client and WebSocket communication

> **Covers**: The HTTP API client, the WebSocket connection, message types, the order of updates and
> session state in the URL.
>
> **Code**: [`frontend/src/Api.js`](../../../frontend/src/Api.js),
> [`frontend/public/GameModule.js`](../../../frontend/public/GameModule.js)
>
> **Related**: [Game engine and state](engine.md), [React application](react-app.md), [WebSocket
> protocol](../backend/websocket.md), [HTTP API](../backend/http-api.md)

## API Client ([Api.js](../../../frontend/src/Api.js))

Axios instance with 5s timeout. Base URL from `window.APP_CONFIG.BACKEND_API_URL`, or
`http://localhost:4000` when `config.js` leaves it out. `addBot()` waits up to 15 s
(`ADD_BOT_TIMEOUT_MS`), as the backend may take 12 s to add a bot.

| Function | Endpoint | Request | Response |
|----------|----------|---------|----------|
| `getMaps()` | GET `/api/maps` | - | `{maps: [{type, name, theme, layout, canvas_size_x, canvas_size_y}]}` ([HTTP API](../backend/http-api.md#http-api)); returns `maps` |
| `getItems()` | GET `/api/items` | - | `{items: [{kind, type, name, description}]}`; returns `items` |
| `createGame()` | POST `/api/createGame` | `{playerName, roomName, mapType, roundsToWin, mapRotation, suddenDeath, teams, itemDrops, itemKinds?, itemDropIntervalSec?, disabledFeatures?}`; `disabledFeatures` only when an optional feature is off | `{success, roomId, playerId, playerToken, roomCode, roomName, roomPassword, canvasSizeX, canvasSizeY}`, or `{success, error}` (see Creating and joining under [HTTP API](../backend/http-api.md#http-api)) |
| `joinGame()` | POST `/api/joinGame` | `{playerName, roomCode, roomPassword, isSpectator}` | `{success, roomId, playerId, playerToken, roomCode, isSpectator, canvasSizeX, canvasSizeY, trainingMode?, tickMultiplier?, maxGameDurationSec?, maxKills?}`, or `{success, isSpectator, error}` (`isSpectator` false) (see Creating and joining under [HTTP API](../backend/http-api.md#http-api)) |
| `listBots(roomId, playerToken)` | GET `/api/rooms/{id}/bots` | `X-Player-Token` | `{success, bots: [{botId, playerName}]}`; returns `bots` |
| `addBot(roomId, playerToken, bot)` | POST `/api/rooms/{id}/bots` | `X-Player-Token`, `{difficulty, playerName}`, with `easy`, `medium` or `hard` | `{success, botId}` |
| `removeBot(roomId, playerToken, botId)` | DELETE `/api/rooms/{id}/bots/{botId}` | `X-Player-Token` | `{success}` |
| `changeSettings(roomId, playerToken, settings)` | PUT `/api/rooms/{id}/settings` | `X-Player-Token`, the whole settings as a full update carries them, and `mapType?` to choose a new map | `{success}` |
| `pauseMatch(roomId, playerToken)` | POST `/api/rooms/{id}/pause` | `X-Player-Token` | `{success}` |
| `resumeMatch(roomId, playerToken)` | POST `/api/rooms/{id}/resume` | `X-Player-Token` | `{success}` |
| `setPlayerTeam(roomId, playerToken, playerId, team)` | PUT `/api/rooms/{id}/players/{playerId}/team` | `X-Player-Token`, `{team}` with 1 or 2 | `{success}` |

## WebSocket Communication

### Connection

Each game has a connection of its own, which `initGame()` opens and `exitGame()` closes. The lobby
uses only HTTP. The URL names the room, as `/ws?roomId=<roomId>`. With several backend pods, that
takes the connection to the pod that holds the room (see
[backend/concurrency.md](../backend/concurrency.md#several-pods)).

- **Join:** every time the connection opens, the client sends `RejoinGame` with the room, player and
  token of the game.
- **Drop:** a socket error shows "Connection error" on the page. When the connection closes with any
  code but 1000 and 1001, the page shows "Connecting to server...", and the client tries again every 2 s (`RECONNECT_DELAY_MS`) until it connects or
  the player exits. At most one attempt is under way. The server keeps the player in the room
  meanwhile.
- **After a successful rejoin** the error on the page goes away. The server starts a rejoined player
  with no key held, so `resendMoveKeys()` sends a key-down for A and D if they are still held. A
  shot drawn before the drop has to be drawn again.
- **A refused rejoin**, such as "Room not found" after a server restart, shows the server's error.
  The client closes the connection and does not try again.
- **Late events:** a message or event of a connection that is no longer the current one is ignored.

### Message Types

**Client -> Server:**

| Type | Payload | Location |
|------|---------|----------|
| `RejoinGame` | `{roomId, playerId, playerToken}` | GameModule.js `rejoinGame()` |
| `Key` | `{key: "W"/"A"/"S"/"D"/"SPACE", isDown: bool}` | GameModule.js `pressKey()`, `releaseKey()`, `resendMoveKeys()` |
| `Click` | `{x, y, isDown, button}` (0=left, 2=right) | GameModule.js `sendClick()` |
| `ClientState` | `{dir}` (aim in radians), while the server's aim for the living player differs, at most every 50 ms, or at once before a Space press (see [Aim](engine.md#aim-aimjs)) | GameModule.js `sendDirection()` |
| `SwitchTeam` | `{}`, when the current player presses T or the controller's View while it may switch teams (see [Match score](effects.md#match-score-matchscorejs)) | GameModule.js `switchTeam()` |
| `ItemVote` | `{kind}`, a candidate of the item vote, when a dead player presses 1 to 3 or D-pad left, up or right while the vote is open (see [Items](objects.md#items)) | GameModule.js `voteForItem()` |
| `SetSpectator` | `{isSpectator}`, the other role, when the Spectate or Play button is clicked (see [GameWrapper](react-app.md#gamewrapper-componentsgamewrapperjs)) | GameModule.js `switchRole()` |
| `ExitGame` | `{}` | GameModule.js `exitGame()` |

**Server -> Client:**

| Type | Purpose |
|------|---------|
| `RejoinGameResponse` | Auth confirmation, room and player info, and the theme (see [Blocks and backdrop](rendering.md#blocks-and-backdrop-blocklayerjs)); payload in [WebSocket protocol](../backend/websocket.md#websocket-protocol) |
| `GameState` | Object states + events + training info or match + room effects, numbered by `seq` (see [Order of updates](#order-of-updates)). A full update also carries `mapTheme` (see [Blocks and backdrop](rendering.md#blocks-and-backdrop-blocklayerjs)). Also carries `simTimeMs`, which each object named in it keeps in its `clientState`, for the time left of an item, and which times the room effects and the item vote (see [Items](objects.md#items)), the countdown of a round (see [Match score](effects.md#match-score-matchscorejs)) and the lava (see [Lava](effects.md#lava-lavajs)) |
| `Spectators` | `{seq, spectators}`, the names of the room's spectators and the number of this list ([WebSocket protocol](../backend/websocket.md#websocket-protocol)) |
| `ExitGameResponse` | Exit confirmation |
| `ErrorMessage` | `{message}`, such as "Room not found", which the page shows through `onError` until a successful rejoin clears it (`handleErrorMessage()`; see [WebSocket protocol](../backend/websocket.md#websocket-protocol)) |

### Order of updates

The server sends updates in parallel, so two of them can arrive in the wrong order. Every
`GameState` message carries `seq`, which grows with each update of the room in the order the server
read the states. `GameStateManager` never goes back to an older state:

- What a message says about an object is dropped if a message with a higher `seq` about that object
  has been applied (`isOutdated()`). The rest of the message still applies, and its events still
  play.
- A full update says something about every object: one it leaves out is gone. So neither a removed
  object nor one missing from a newer full update comes back, and an older full update does not
  remove an object a newer message added.
- The theme follows the newest full update that carried `mapTheme`, so a late full update of a map
  the room has left changes neither the blocks nor the theme.
- The game master follows the newest full update, which carries `gameMasterId` and `gameMasterName`
  unless the room has none (see [GamePage](react-app.md#gamepage-pagesgamepagejs)). So do the teams of the Teams section, from its `scores`.
- Whether this person spectates follows the newest full update too: it does while that has no player
  object with its ID. After a lost connection the page keeps the role until the next one.
- `Spectators` lists have a `seq` of their own, and one older than the list shown is ignored.
- `trainingInfo` and `match` each follow the newest message that carried them. A full update
  without `match`, not older than the match shown, means the room switched to free play: the client
  drops `match` and what hangs on it (the lava, the countdown, the item vote, the replay and the kill
  calls). The room effects follow the newest message, and one without them ends them.
- `settings` and `pendingSettings` follow the newest full update; an older one is ignored. A full
  update without them sets them to null.
- A successful `RejoinGameResponse` and `reset()` start over (`startUpdateOrder()`), since another
  room counts from 1 again. They also drop `match`, the settings and pending settings, the lava, the countdown, the item vote,
  the room effects, the pictures for a replay and the kill calls: the next room may be in free play,
  and has none. The server sends no update of the
  room before after that response.
- A message without `seq` always applies.

`objectSeqs` holds the `seq` of the newest message about an object only until a newer full update
covers it, so it does not grow.

### Session State via URL

Game session data passed as query parameters (survives page refresh):

```
/game?roomId=...&playerId=...&playerToken=...&roomCode=...
      &canvasSizeX=...&canvasSizeY=...&isSpectator=...
      &trainingMode=...&tickMultiplier=...&maxGameDurationSec=...&maxKills=...
```

A created game's URL has no `isSpectator`. It is the role at the join, and counts only until the
first full update says what the role is now. The training parameters are added by a join only when
the response has them.
