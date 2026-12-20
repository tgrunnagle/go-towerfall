# HTTP API

> **Covers**: Every REST endpoint of the game server, room codes and passwords, bot players, and the
> bot action API.
>
> **Code**: [`backend/main.go`](../../../backend/main.go),
> [`backend/pkg/server/routes.go`](../../../backend/pkg/server/routes.go),
> [`backend/pkg/server/http_handlers.go`](../../../backend/pkg/server/http_handlers.go),
> [`backend/pkg/server/bot_lists.go`](../../../backend/pkg/server/bot_lists.go),
> [`backend/pkg/server/settings_handlers.go`](../../../backend/pkg/server/settings_handlers.go),
> [`backend/pkg/server/http_types.go`](../../../backend/pkg/server/http_types.go)
>
> **Related**: [WebSocket protocol](websocket.md), [Training step API and training
> mode](training-step.md), [SIEM events and client limits](siem-and-limits.md), [Game client, bots
> and Bot Service](../bot/bots-and-service.md)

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
| `/api/maps` | GET | `HandleGetMaps` | List available maps |
| `/api/items` | GET | `HandleGetItems` | List the kinds of items that can drop |
| `/api/botModels` | GET | `HandleGetBotModels` | List the models that neural network bots can play, from the Bot Service |
| `/api/createGame` | POST | `HandleCreateGame` | Create new room |
| `/api/joinGame` | POST | `HandleJoinGame` | Join existing room |
| `/api/rooms/{id}/state` | GET | `HandleGetRoomState` | Get current game state, as the player of the token may see it (see the cloak under [Item](items.md#item)) |
| `/api/rooms/{id}/reset` | POST | `HandleResetGame` | Reset game: any room that is neither a match room nor stepped (see Rounds below) |
| `/api/rooms/{id}/stats` | GET | `HandleGetRoomStats` | Get kill/death stats |
| `/api/rooms/{id}/players/{pid}/action` | POST | `HandleBotAction` | Submit bot actions |
| `/api/rooms/{id}/bots` | GET | `HandleListBots` | List the room's bots of the Bot Service |
| `/api/rooms/{id}/bots` | POST | `HandleAddBot` | Add a bot of the Bot Service |
| `/api/rooms/{id}/bots/{botId}` | DELETE | `HandleRemoveBot` | Remove such a bot of the room |
| `/api/rooms/{id}/settings` | PUT | `HandleChangeSettings` | The game master changes the room's settings |
| `/api/rooms/{id}/pause` | POST | `HandlePauseMatch` | The game master pauses a match room at the end of a match |
| `/api/rooms/{id}/resume` | POST | `HandleResumeMatch` | The game master ends the pause |
| `/api/rooms/{id}/players/{pid}/team` | PUT | `HandleSetPlayerTeam` | The game master moves a player to a team |
| `/api/training/sessions` | GET | `HandleGetTrainingSessions` | List training sessions |
| `/api/training/step` | POST | `HandleTrainingStep` | Step many stepped rooms in one request (only with `TRAINING_STEP_API_ENABLED=true`; see [Training Step API](training-step.md#training-step-api)) |
| `/internal/rooms` | GET | `handlePeerRooms` | Tell a peer whether this pod holds a room: 204 or 404 (only with `BACKEND_PEERS_HOST`; see [Several Pods](concurrency.md#several-pods)) |

**Authentication:** Player token via `X-Player-Token` header or `Authorization: Bearer <token>`.
Only `/api/rooms/{id}/state` and `/api/rooms/{id}/stats` also accept the query param `playerToken`,
which they read first. `/api/training/step` takes a player token per room in its body instead.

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

**Bot players:** a bot player is a player that joined with `isBot: true`. `POST /api/joinGame`
accepts `isBot` (bool, default false), and together with `isSpectator` it gets 400. The bots of the
Bot Service set it. Training clients do not, so to the server they are ordinary players. It is the
caller's own word, but it only takes rights away, so a lie gains nothing:
- Only people keep a room alive. Nothing a bot player does is activity of its room: no message,
  join, connection or disconnection. Adding and removing a bot through the API is.
- A room whose only players are bot players is empty, so the next cleanup removes it. A spectator is
  a person.
- A bot player that loses its last connection leaves the room at once. It never rejoins.
- A bot joins over HTTP before it connects. The cleanup removes a bot player that has no connection
  30 s after its join (`BOT_CONNECT_TIMEOUT`).

**Bot Service URL:** the server reaches the Bot Service at `BOT_SERVICE_URL`, or
`http://localhost:8080` when it is unset (`getBotServiceURL()` in
[http_handlers.go](../../../backend/pkg/server/http_handlers.go)), for adding, listing and removing
bots and for the list of models.

**Adding a bot:** `POST /api/rooms/{id}/bots` asks the Bot Service (see
[bot/bots-and-service.md](../bot/bots-and-service.md#bot-service-service)) for a bot and answers
once the bot has joined or was refused, with `{success, botId}` or `{success: false, error}`:

| Case | Status |
|------|--------|
| The bot is in the room | 200 |
| The server refuses by itself: an invalid request, a wrong token, a player that is not the game master, an unknown or full room | 400, 401, 403, 404, 409 |
| The Bot Service refuses, because the bot's join was refused, a limit of the service is reached, the model is unknown, or joining took too long | The status, error and `Retry-After` of the Bot Service. Without an error text in its answer, the error is "Bot Service error (status N)" |
| The answer of the Bot Service is no JSON, or is no success though its status says so | 502 |
| The Bot Service cannot be reached, or does not answer within 10 s | 503, "Bot Service unavailable" |

**Listing bots:** `GET /api/rooms/{id}/bots`, with the token of any player or spectator of the room,
returns `{success: true, bots: [{botId, playerName}]}`: the room's bots, in the order they were
added. It asks the Bot Service's `GET /bots` with the room's code as `room_code`, and leaves out any
bot of another room in the answer. Neither the room's code nor its password is in the response. A
missing token gets 401 and a token of nobody in the room 403, each reported as denied access with
the operation `list_bots`, an unknown room 404, and a Bot Service that cannot be reached 503 "Bot
Service unavailable". An error status or an answer that is no list of bots gets 502.

**Removing a bot** removes only a bot of the room: `DELETE /api/rooms/{id}/bots/{botId}` sends the
room's code to the Bot Service as `room_code`, which answers 404 for a bot of another room, and the
response is 404 "Bot not found". The bot plays on.

**Models:** `GET /api/botModels` needs no token, as `GET /api/items`. It returns
`{models: [{modelId, generation}]}` from the Bot Service's `GET /bots/models`, and nothing else of
their metadata, and `{models: []}` without models. The pod answers from the Bot Service's last
answer for 30 s (`botModelsCacheTTL`), so a public endpoint sends the Bot Service, which also runs
the live bots, at most one request per 30 s and pod; the Bot Service loads its models only when it
starts. Requests that come while one to the Bot Service runs wait for it and share its answer, and
one whose client gives up stops waiting. A failure is not cached. A Bot Service that cannot be
reached gets 503 `{error: "Bot Service unavailable"}`, an error status or an answer that is no list
of models 502.

**Only the game master manages bots:** `POST /api/rooms/{id}/bots` and
`DELETE /api/rooms/{id}/bots/{botId}` answer 403 with the error "Only the game master can do that"
to the token of any other player or spectator of the room (see [Game
master](match-settings.md#game-master)). The check comes after that of the token, which answers 403
"Player token is not authorized for this room" to a token of nobody in the room, and before any
request to the Bot Service. With [several pods](concurrency.md#several-pods) the owner of the room
decides, as for every request about a room.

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
`roomName` renames the room at once in any phase, a round included. `mapType` (optional) chooses a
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
| Done, or the player is on that team already, which sends no update | 200 |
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
| During `playing` | 409 "Teams change only between rounds" |
| The last player of its team, in any phase but `waiting` | 409 "A team cannot be left empty" |

The checks from the player on are one hold of `simLock`, after the game master is checked again in
it. The denied accesses have the operation `set_team`. An accepted move is activity of the room.

**Rooms on other pods:** with `BACKEND_PEERS_HOST` set, `/api/joinGame` and every
`/api/rooms/{id}/...` endpoint return the answer of the pod that holds the room, whichever pod the
request reached. They return 503 with the error "Game server unavailable" if that pod cannot be
found or reached (see [Several Pods](concurrency.md#several-pods)).

**Request/Response types:** `CreateGameHTTPRequest`, `JoinGameHTTPRequest` and the other
`...HTTPRequest`/`...Response` types in
[http_handlers.go](../../../backend/pkg/server/http_handlers.go), and `TrainingStepRequest`,
`TrainingStepResponse` and `HealthCheckResponse` in
[http_types.go](../../../backend/pkg/server/http_types.go)

## Bot Action API

For ML bot integration via HTTP POST to `/api/rooms/{id}/players/{pid}/action`:

```json
{
  "actions": [
    {"type": "key", "key": "W", "isDown": true},
    {"type": "click", "x": 400, "y": 300, "isDown": true, "button": 0},
    {"type": "direction", "direction": 1.57}
  ]
}
```

A `key` is `W` (jump), `A` (left), `S` (fast-fall), `D` (right) or `SPACE` (dash), in any case; any
other is rejected with 400. [Player](game-objects.md#player) says what each does.

Handler: [http_handlers.go](../../../backend/pkg/server/http_handlers.go) (search for
`HandleBotAction`)
