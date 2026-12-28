# HTTP API

> **Covers**: Every REST endpoint of the game server, room codes and passwords, and the request and
> response types. Bot players and the Bot Action API are in [their own file](bot-api.md).
>
> **Code**: [`backend/main.go`](../../../backend/main.go),
> [`backend/pkg/server/routes.go`](../../../backend/pkg/server/routes.go),
> [`backend/pkg/server/http_handlers.go`](../../../backend/pkg/server/http_handlers.go),
> [`backend/pkg/server/bot_lists.go`](../../../backend/pkg/server/bot_lists.go),
> [`backend/pkg/server/settings_handlers.go`](../../../backend/pkg/server/settings_handlers.go),
> [`backend/pkg/server/http_types.go`](../../../backend/pkg/server/http_types.go),
> [`backend/pkg/server/types/api_types.go`](../../../backend/pkg/server/types/api_types.go),
> [`backend/pkg/util/util.go`](../../../backend/pkg/util/util.go)
>
> **Related**: [Bot players and the Bot Action API](bot-api.md), [WebSocket protocol](websocket.md),
> [Training step API and training mode](training-step.md), [SIEM events and client
> limits](siem-and-limits.md), [Match settings, mode switches, teams and the game
> master](match-settings.md), [API client and WebSocket communication](../frontend/protocol.md),
> [Game client, bots and Bot Service](../bot/bots-and-service.md)

## HTTP API

Entry point: [main.go](../../../backend/main.go) builds the server and calls `RegisterRoutes()` in
[routes.go](../../../backend/pkg/server/routes.go), which registers every route on a `ServeMux`.
Every `/api/rooms/{id}/...` path goes to `routeRoomRequest()` in the same file, which picks the
handler by the path's suffix.

Handlers: [http_handlers.go](../../../backend/pkg/server/http_handlers.go),
[bot_lists.go](../../../backend/pkg/server/bot_lists.go) for the lists of bots and models, and
[settings_handlers.go](../../../backend/pkg/server/settings_handlers.go) for the settings, the
pause, the resume and the moves between teams

| Endpoint | Method | Handler | Purpose |
|----------|--------|---------|---------|
| `/health` | GET | `HandleHealth` | Health check: `{status: "ok", timestamp}` |
| `/ws` | GET | `HandleWebSocket` | WebSocket upgrade |
| `/api/maps` | GET | `HandleGetMaps` | List available maps: `{maps: [{type, name, theme, layout, canvas_size_x, canvas_size_y}]}` (`MapInfo`), whose size keys are the only snake_case keys of the API (see [Maps](maps.md#maps)) |
| `/api/items` | GET | `HandleGetItems` | List the kinds of items that can drop |
| `/api/botModels` | GET | `HandleGetBotModels` | List the models that neural network bots can play, from the Bot Service |
| `/api/createGame` | POST | `HandleCreateGame` | Create new room (see Creating and joining below) |
| `/api/joinGame` | POST | `HandleJoinGame` | Join existing room (see Creating and joining below) |
| `/api/rooms/{id}/state` | GET | `HandleGetRoomState` | Get current game state, as the player of the token may see it (see the cloak under [Item](items.md#item)) |
| `/api/rooms/{id}/reset` | POST | `HandleResetGame` | Reset game: any room that is neither a match room nor stepped (see Reset below) |
| `/api/rooms/{id}/stats` | GET | `HandleGetRoomStats` | Get kill/death stats |
| `/api/rooms/{id}/players/{pid}/action` | POST | `HandleBotAction` | Submit bot actions (see [Bot Action API](bot-api.md#bot-action-api)) |
| `/api/rooms/{id}/bots` | GET | `HandleListBots` | List the room's bots of the Bot Service |
| `/api/rooms/{id}/bots` | POST | `HandleAddBot` | Add a bot of the Bot Service (see [Bot players](bot-api.md#bot-players)) |
| `/api/rooms/{id}/bots/{botId}` | DELETE | `HandleRemoveBot` | Remove such a bot of the room |
| `/api/rooms/{id}/settings` | PUT | `HandleChangeSettings` | The game master changes the room's settings |
| `/api/rooms/{id}/pause` | POST | `HandlePauseMatch` | The game master pauses a match room at the end of a match |
| `/api/rooms/{id}/resume` | POST | `HandleResumeMatch` | The game master ends the pause |
| `/api/rooms/{id}/players/{pid}/team` | PUT | `HandleSetPlayerTeam` | The game master moves a player to a team |
| `/api/training/sessions` | GET | `HandleGetTrainingSessions` | List the training rooms of the pod, stepped ones included: `{sessions: [{roomId, roomCode, tickMultiplier, playerCount, spectatorCount, duration}]}`. It needs no token, so anyone can read their room codes, though not their passwords |
| `/api/training/step` | POST | `HandleTrainingStep` | Step many stepped rooms in one request (only with `TRAINING_STEP_API_ENABLED=true`; see [Training Step API](training-step.md#training-step-api)) |
| `/internal/rooms` | GET | `handlePeerRooms` | Tell a peer whether this pod holds a room: 204 or 404 (only with `BACKEND_PEERS_HOST`; see [Several Pods](concurrency.md#several-pods)) |
| `/internal/roomDirectory` | GET | `handleRoomDirectory` | Give a peer the pod's rooms and what it learned of the rooms of others (on port 4002 only, and only with `BACKEND_PEERS_HOST`; see [Room directory](concurrency.md#room-directory)) |

**Authentication:** Player token via `X-Player-Token` header or `Authorization: Bearer <token>`.
Only `/api/rooms/{id}/state` and `/api/rooms/{id}/stats` also accept the query param `playerToken`,
which they read first. `/api/training/step` takes a player token per room in its body instead.

**Room codes and passwords:** a room's code and its password are each 4 characters from A-Z and 0-9
(`GenerateRoomCode()` and `GeneratePassword()` in
[util.go](../../../backend/pkg/util/util.go)). Both are compared without regard to case:
`RoomManager.GetGameRoomByCode()` and `joinWithPassword()` upper-case what the client sends. A new
room's code is one that no room on any pod has when it is created: when the drawn code is taken, the
room draws again, up to 100 times (`Server.addRoomWithFreeCode()`). Peers that cannot be
asked are skipped rather than fail the create, and then only the pod's own codes are checked (see
[Several Pods](concurrency.md#several-pods)). When no free code is found, `POST /api/createGame`
answers 503 "The server is full, try again later". An unknown code on `/api/joinGame` gets 404 "Room
not found" (after asking the other pods, see Rooms on other pods below). A wrong password gets 403
"invalid room password", and is reported as a denied access (`join`, `wrong_password`).

**Creating and joining:** `POST /api/createGame` answers `{success, playerId, playerToken, roomId,
roomCode, roomName, roomPassword, canvasSizeX, canvasSizeY}`, and in a training room also the
training options it took (`trainingMode`, `tickMultiplier`, `maxGameDurationSec`,
`disableRespawnTimer`, `disableRespawn`, `maxKills`, `stepped`). `POST /api/joinGame` takes
`{playerName, roomCode, roomPassword, isSpectator, isBot, team}` and answers `{success, playerId,
playerToken, roomId, roomCode, isSpectator, canvasSizeX, canvasSizeY}`, and for a training room
also `trainingMode`, `tickMultiplier`, `maxGameDurationSec` and `maxKills`. The canvas is the
map's (800x600 for every shipped map, see [Maps](maps.md#maps)). A refusal of either is
`{success: false, error}`, and a refused join also carries `isSpectator: false`.

**Reset:** `POST /api/rooms/{id}/reset` takes the token of any player or spectator of the room, with
no game master check and no rate limit, from `X-Player-Token` or `Authorization: Bearer` only. Its
body is optional: `{"roomPassword": "..."}`, and a password that is given must be the room's. It
answers `{success: true}` or `{success: false, error}`:

| Case | Status |
|------|--------|
| Done | 200 |
| No token | 401, a denied access |
| An unknown room, after passing the request on to the pod that holds it | 404 |
| A token of nobody in the room | 403 "Player token is not authorized for this room", a denied access |
| A stepped room | 409 |
| A match room (see Rounds below) | 409 "a room with rounds cannot be reset" |
| A body that is no JSON | 400 "Invalid request format" |
| A wrong `roomPassword` | 403 "Invalid room password", a denied access (`reset`, `wrong_password`) |

**Stepped rooms:** `POST /api/createGame` accepts `stepped` (bool) and `seed` (optional int64).
`seed` seeds the room's random source (spawn locations, and the places and kinds of items); without
it the room seeds itself from real entropy. `stepped: true` requires `trainingMode: true` and a
server started with `TRAINING_STEP_API_ENABLED=true` (400 otherwise), and at most 256 stepped rooms
may exist at once (429 beyond that). A stepped room accepts simulation input only through
`/api/training/step`, and only with the token of the player who created it:
`/api/rooms/{id}/players/{pid}/action` and `/api/rooms/{id}/reset` return 409 for it, and WebSocket
`Key`, `Click` and `ClientState` messages for it are dropped. `/api/joinGame`, `/state` and `/stats`
work as for any room.

**Settings of a stepped room:** with `stepped: true`, `POST /api/createGame` also accepts
`itemDrops`, `itemKinds` and `itemDropIntervalSec` (see Item drops below), with or without `seed`;
`disabledFeatures` naming `jump_pads`, `spikes` and `crumbling_platforms` (the match-only ones still
need `roundsToWin`, which a training room cannot have); `suddenDeath` without `roundsToWin`, with
`lavaDelaySec` (optional integer, 0 to 60): how many seconds after each reset the lava begins to
rise, 40 when it is left out (see Sudden death under [Matches](matches.md#matches)); and `teams`
without `roundsToWin` (see Teams in a stepped room under [Stepped
Rooms](training-step.md#stepped-rooms)). `lavaDelaySec` below 0, above 60, without `suddenDeath` or
without `stepped` gets 400. A server older than these settings answers them with 400 and its
validation message.

**Room limit:** at most 50 rooms, not counting stepped ones, may exist at once (`MaxRooms`).
`POST /api/createGame` returns 503 with the error "The server is full, try again later" beyond that,
until the cleanup removes a room. A server started with `TRAINING_STEP_API_ENABLED=true` is marked
for training and has no room limit, only the one of 256 stepped rooms.

**Client limits:** with the [client limits](siem-and-limits.md#client-limits) on,
`POST /api/createGame` and `POST /api/joinGame` return 429 with the error "Too many requests, try
again later" to a client that is over its rate, and `Retry-After` says in how many seconds the next
request is allowed. A script in a browser can read that header only from its own origin: in tunnel
mode, where the API has another one, it sees just the status and the error. `POST /api/createGame`
also returns 429 to a client with 10 open rooms, with the error "You have too many open games" and
no `Retry-After`.

**Training options:** with `trainingMode`, `POST /api/createGame` also accepts `maxGameDurationSec`
(0 to 3600, 0 for no limit) and `maxKills` (0 or more, 0 for no limit); a value outside those gets
400 (see [Training Mode](training-step.md#training-mode)).

**Accelerated rooms:** a training room with a `tickMultiplier` above 1 costs about as much as that
many rooms. `POST /api/createGame` returns 400 for one unless the server was started with
`TRAINING_STEP_API_ENABLED=true`. A `tickMultiplier` that is not between 1 and 20 gets 400 either
way, and without `trainingMode` it is ignored.

**Player limit:** a room holds at most 16 players and spectators together (`MaxRoomPlayers`). Bots
count as players. A player that lost its connection stays in the room and keeps its place, so a
rejoin works in a full room too. Only a bot player leaves with its connection. A bot that is removed
(`DELETE /api/rooms/{id}/bots/{botId}`) exits the room and frees its place. `/api/joinGame` and
`POST /api/rooms/{id}/bots` return 409 with the error "Room is full" for a full room, the first only
if the password is right. The second checks before it asks the Bot Service. The room can fill up
before the bot joins, and then the bot's own join gets the 409.

**Rounds:** `POST /api/createGame` accepts `roundsToWin`: 0 or absent is free play, and 1 to 10
makes a match room (see [Matches](matches.md#matches)). Any other value gets 400, and so does one
above 0 together with `trainingMode`. `/api/rooms/{id}/reset` returns 409 for a match room, also one
that the game master has switched to matches, and one whose switch to free play waits for the next
round. `mapRotation` (bool, default false) gives every round but the first a new map, and `mapType`
is then the map of the first round (see Map rotation under [Matches](matches.md#matches)).
`suddenDeath` (bool, default false) gives a match room sudden death. `teams` (bool, default false)
makes two teams play (see Teams in [match-settings.md](match-settings.md)). Without `roundsToWin`
any of the three gets 400, except `suddenDeath` and `teams` in a stepped room (see Settings of a
stepped room above); `teams` without either gets 400 "teams requires roundsToWin or stepped", also
with `trainingMode`. A change of settings still refuses `teams` without `roundsToWin`, as a stepped
room has no settings to change.

**Joining a team:** `POST /api/joinGame` accepts `team` (optional, 1 or 2). In a stepped room with
teams the player joins that team; without `team` it joins the smaller team, and team 1 when both
have as many. Any other value gets 400 "team must be 1 or 2", and so does `team` with `isSpectator`
(400 "team cannot be combined with isSpectator"), before the room is looked up. In any other room,
after the password is checked, `team` gets 400 "team requires a stepped room with teams". A refused
join adds nobody.

**Optional features:** `POST /api/createGame` accepts `disabledFeatures`, a list of the names of the
[optional features](matches.md#matches) that are off, such as `["awards", "spikes"]`. Absent or
empty, every one is on, features added later included. An unknown name (names are case-sensitive), a
repeated one, `comeback_shields`, `item_vote` or `awards` without `roundsToWin`, and a non-empty
list together with `trainingMode` in a room that is not stepped get 400, and no room is created. An
empty list with `trainingMode` is the same as none.

**Player names** have at most 64 characters (`MaxPlayerNameLength`). `/api/createGame`,
`/api/joinGame` and `POST /api/rooms/{id}/bots` return 400 for a longer one. The first two do so for
an empty one too, while a bot without a name is called "Bot".

**Room names** are required, may not be only spaces, and have at most 64 characters
(`MaxRoomNameLength`), as player names. `/api/createGame` returns 400 for an empty, blank or longer
`roomName` and creates no room, and so does `PUT /api/rooms/{id}/settings`, which then changes
nothing. The game master renames a running room with `roomName` in its settings (see Changing the
settings in [match-settings.md](match-settings.md)).

**Item drops:** `POST /api/createGame` accepts `itemDrops` (bool, default false), which makes items
appear during play (see [GameRoom](rooms.md#gameroom), Item drops). Together with `trainingMode` or
`seed` it is refused with 400, unless the room is stepped: whoever picked the seed could work out
where the next item drops, and which. A stepped room takes no WebSocket input and only the step API
advances it, on training servers only, so its seed tells nobody anything they could use in a game
that people play. `itemKinds` (optional list of kinds, such as `["bomb"]`) limits the drops to those
kinds; without it every kind drops, kinds added later included. An unknown or repeated kind, an
empty list, and `itemKinds` without `itemDrops: true` get 400. `itemDropIntervalSec` (optional
integer, 1 to 60) is the wait for the next item in seconds; 0 or absent is the default of 10. Any
other value, and one above 0 without `itemDrops: true`, gets 400. `GET /api/items` returns every
kind as `{items: [{kind, type, name, description}]}`, where `type` is `arrow`, `player` or `room`
(see [Item](items.md#item)).

**Settings, pause and resume:** `PUT /api/rooms/{id}/settings` takes the whole settings as its body,
as `settings` in a full update writes them (see [WebSocket
Protocol](websocket.md#websocket-protocol)), so sending back those of the last full update unchanged
is a valid request that changes nothing. `roomName` may be left out, which keeps the room's name.
`roomName` renames the room at once in any phase, a round included. `roundsToWin` above 0 in a
free-play room starts a match, and 0 in a match room ends it (see Switching modes in
[match-settings.md](match-settings.md)). `mapType` (optional) chooses a
new map, a one-off choice that is not one of the settings (see A new map in
[match-settings.md](match-settings.md)). During the rounds of a match the rest of the change waits
for the next round (see Changing the settings in [match-settings.md](match-settings.md)), so a
change is never refused for the phase. `teams` may change in a match room, which starts a new match
with the players split at random into two teams, or without teams (see Changing teams in
[match-settings.md](match-settings.md)). `POST /api/rooms/{id}/pause` and
`POST /api/rooms/{id}/resume` take no body. Each answers `{success: true}` or
`{success: false, error}`, and checks in the order of `POST /api/rooms/{id}/bots`, before it reads
the body:

| Case | Status |
|------|--------|
| Done, waiting for the next round, or a change that changes nothing | 200 |
| No token | 401, a denied access |
| An unknown room, after passing the request on to the pod that holds it | 404 |
| A token of nobody in the room | 403 "Player token is not authorized for this room", a denied access |
| A token of a player or spectator that is not the game master, also when the role passed while the request was handled | 403 "Only the game master can do that", a denied access |
| A training room | 409 "A training room has no settings", or for a pause or resume "A training room has no match to pause" |
| Settings: a body over 1 MiB or no JSON | 400 "Invalid request format" |
| Settings: values that `POST /api/createGame` refuses, an empty or blank `roomName` or one over 64 characters, an unknown `mapType` ("unknown mapType ..."), or a seeded room with `itemDrops` | 400 |
| Pause outside `match_over`, resume outside `paused`, either in free play | 409 |

The denied accesses have the operation `change_settings`, `pause` or `resume`. There is no rate
limit: only the game master can make them, in its own room, and settings that are not changed send
nothing. During a rolling deploy a newer client may send a feature name that the pod holding the
room does not know yet, and gets 400 until the deploy ends. A pod that predates `roomName` ignores
it and answers 200 without renaming the room.

**Moving a player to a team:** `PUT /api/rooms/{id}/players/{pid}/team` takes `{"team": 1}` or
`{"team": 2}` and answers `{success: true}` or `{success: false, error}` (see Teams in
[match-settings.md](match-settings.md)). It is HTTP rather than a WebSocket message, so a move gets
the checks, statuses and denied accesses of the other endpoints of the game master. It checks the
method (405; a CORS preflight answers 200 with `PUT, OPTIONS`), the path (400), and then in this
order:

| Case | Status |
|------|--------|
| Done, or during `playing` queued for the next round, or the player is on that team already, which sends no update unless it takes back a queued move | 200 |
| No token | 401, a denied access |
| An unknown room, after passing the request on to the pod that holds it | 404 |
| A token of nobody in the room | 403 "Player token is not authorized for this room", a denied access |
| A token of a player or spectator that is not the game master, also when the role passed while the request was handled | 403 "Only the game master can do that", a denied access |
| A body over 1 MiB or no JSON | 400 "Invalid request format" |
| A `team` other than 1 or 2 | 400 "team must be 1 or 2" |
| A player ID of nobody in the room | 404 "Player not found" |
| A spectator | 400 "A spectator has no team" |
| A [stepped room](training-step.md#stepped-rooms), with or without teams | 409 "Teams are fixed in a training room" |
| A room without teams, free play and training rooms that are not stepped included | 409 "This room has no teams" |
| The last player of its team in the next round, in any phase but `waiting` | 409 "A team cannot be left empty" |

The checks from the player on are one hold of `simLock`, after the game master is checked again in
it. The denied accesses have the operation `set_team`. An accepted move is activity of the room.

**Rooms on other pods:** with `BACKEND_PEERS_HOST` set, `/api/joinGame` and every
`/api/rooms/{id}/...` endpoint return the answer of the pod that holds the room, whichever pod the
request reached. They return 503 with the error "Game server unavailable" if that pod cannot be
found or reached (see [Several Pods](concurrency.md#several-pods)).

**Request/Response types:**
- [http_handlers.go](../../../backend/pkg/server/http_handlers.go): `CreateGameHTTPRequest`,
  `JoinGameHTTPRequest`, their `...HTTPResponse` types, `GetRoomStateResponse`,
  `ResetGameHTTPRequest`/`Response`, `AddBotRequest`/`Response`, `RemoveBotResponse` and
  `GetItemsResponse`
- [http_types.go](../../../backend/pkg/server/http_types.go): `GetMapsResponse` and `MapInfo`,
  `GetRoomStatsHTTPResponse` and `PlayerStatsDTO`, `GetTrainingSessionsResponse` and
  `TrainingSessionInfo`, `TrainingStepRequest`, `TrainingStepResponse` and `HealthCheckResponse`
- [settings_handlers.go](../../../backend/pkg/server/settings_handlers.go): `RoomActionHTTPResponse`
  and `SetTeamHTTPRequest`
- [bot_lists.go](../../../backend/pkg/server/bot_lists.go): `ListBotsResponse`, `BotSummary`,
  `GetBotModelsResponse` and `BotModel`
- [types/api_types.go](../../../backend/pkg/server/types/api_types.go): `BotActionRequest`,
  `BotAction` and `BotActionResponse`
