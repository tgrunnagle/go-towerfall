# Bot players and the Bot Action API

> **Covers**: Bot players, how the game master adds, lists and removes bots through the Bot Service,
> the bot models list, and the Bot Action API.
>
> **Code**: [`backend/pkg/server/http_handlers.go`](../../../backend/pkg/server/http_handlers.go),
> [`backend/pkg/server/bot_lists.go`](../../../backend/pkg/server/bot_lists.go),
> [`backend/pkg/server/routes.go`](../../../backend/pkg/server/routes.go),
> [`backend/pkg/server/types/api_types.go`](../../../backend/pkg/server/types/api_types.go)
>
> **Related**: [HTTP API](http-api.md), [Game master](match-settings.md#game-master), [Game client,
> bots and Bot Service](../bot/bots-and-service.md)

## Bot players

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

**Adding a bot:** `POST /api/rooms/{id}/bots` takes
`{difficulty, botType, modelId, generation, playerName}` (`AddBotRequest`), with either `difficulty`
or `botType`:
- `difficulty` is `easy`, `medium` or `hard`. The Bot Service picks the bot that plays it and appends
  the difficulty's mark, ` (E)`, ` (M)` or ` (H)`, to the bot's name (see [Bot
  Service](../bot/bots-and-service.md#bot-service-service)).
- `botType` is `rule_based` or `neural_network`, and `modelId` or `generation` picks the model of a
  neural network bot.

`playerName` is optional. A name has at most 64 characters, its mark included, so 60 with a
`difficulty`. One that already ends in a mark is refused, also with spaces or invisible characters
around the mark (`nameAsShown`), so only the Bot Service gives a bot a mark. `validateAddBotRequest`
answers 400 to these, and to another `difficulty` or `botType`, both or neither of them, and a
`modelId` or `generation` with a `difficulty`.

It asks the Bot Service (see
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
other is rejected with 400. [Player](game-objects.md#player) says what each does. A `click` has
`button` 0 (left) or 2 (right). A `direction` is the aim in radians, as `direction`; the WebSocket's
`ClientState` names the same value `dir` (see [WebSocket protocol](websocket.md#websocket-protocol)).

The token is the player's, from `X-Player-Token` or `Authorization: Bearer`. A success answers
`{success: true, actionsProcessed, timestamp}`, with `timestamp` in Unix milliseconds; a refusal
`{success: false, error}`:

| Case | Status |
|------|--------|
| Done | 200 |
| No token | 401, a denied access (`action`, `missing_token`) |
| An unknown room, after passing the request on to the pod that holds it | 404 "Room not found" |
| A player ID of nobody in the room | 404 "Player not found", a denied access (`player_not_found`) |
| A token that is not the player's | 401 "Invalid player token", a denied access (`invalid_token`); the other endpoints answer 403 |
| A stepped room | 409 |
| A body over 1 MiB or no JSON | 400 "Invalid request format" |
| An action of an unknown `type`, or an invalid `key` | 400 |

The actions are applied one by one, in order. On an invalid action the ones before it in the list
have already been applied when the 400 is sent. The [training step](training-step.md#training-step-api)
instead checks every action before it applies any.

Handler: [http_handlers.go](../../../backend/pkg/server/http_handlers.go) (search for
`HandleBotAction`)
