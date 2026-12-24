# SIEM events and client limits

> **Covers**: The SIEM events the server sends over OTLP, and the limits per client.
>
> **Code**: [`backend/pkg/server/siem_events.go`](../../../backend/pkg/server/siem_events.go),
> [`backend/pkg/server/client_limits.go`](../../../backend/pkg/server/client_limits.go),
> [`backend/pkg/server/client_address.go`](../../../backend/pkg/server/client_address.go),
> [`backend/pkg/server/server.go`](../../../backend/pkg/server/server.go),
> [`backend/pkg/server/http_handlers.go`](../../../backend/pkg/server/http_handlers.go),
> [`backend/pkg/server/room_manager.go`](../../../backend/pkg/server/room_manager.go),
> [`backend/pkg/siemexport/export.go`](../../../backend/pkg/siemexport/export.go)
>
> **Related**: [HTTP API](http-api.md), [Concurrency model and several pods](concurrency.md)

## SIEM Events

The server reports what happens in its games to a SIEM (a security monitoring system), which derives
its metrics from the events. It is off unless `OTEL_EXPORTER_OTLP_ENDPOINT` is set.

- **SIEM event**: one OTLP log record about something that happened in the game. Not a game event
  (`GameEvent`, see [Event System](rooms.md#event-system)), which drives the simulation.
- **SIEM endpoint**: the base URL of an OTLP/HTTP receiver that feeds the SIEM, such as
  `http://collector.example.svc:4318`. The server posts to `<base>/v1/logs`.
- **Room mode**: `training` for a training room, else `match` for a [match
  room](matches.md#matches), else `free_play`, as the room is when the event is sent: the game
  master can switch a room between free play and matches (see Switching modes in
  [match-settings.md](match-settings.md)), so events of the same room may name either.
- **Denied access**: a request refused for a wrong room code, room password, player or player token,
  or for a player that is not the [game master](match-settings.md#game-master).

| Item | Location |
|------|----------|
| `siemEvents` (every event, one method each) | [siem_events.go](../../../backend/pkg/server/siem_events.go) |
| `WithLoggerProvider()` server option | [server.go](../../../backend/pkg/server/server.go) |
| `ServerOptions()`, `newLoggerProvider()` (endpoint check, batches, failure log) | [siemexport/export.go](../../../backend/pkg/siemexport/export.go) |

The names and attributes are a contract with the SIEM's dashboards and rules. Adding one later is
safe. Renaming or removing one is not.

| Event | Attributes | Sent when |
|---|---|---|
| `towerfall.server.started` | none | The server starts. Rooms of the process before it are gone |
| `towerfall.room.created` | `room.id`, `room.mode`, `room.map` | A room is created. `room.map` is the map it was created on: no other event carries a map, and none is sent when map rotation or the game master changes the map, or the game master switches the mode |
| `towerfall.room.removed` | `room.id`, `room.mode`, `reason` (`inactive`, `empty`, `unattended`, `closed`) | The cleanup removes a room, with everyone in it, or a client closes its stepped room (`closed`) |
| `towerfall.player.joined` | `room.id`, `room.mode`, `player.id`, `role` (`player`, `spectator`) | A create or a join succeeds. Bots are players. `role` is the one at the join: a rejoin sends nothing, and neither does a [role switch](rooms.md#role-switch) |
| `towerfall.player.left` | `room.id`, `room.mode`, `player.id` | A player exits, its connection moves to another player, or a [bot player](bot-api.md#bot-players) has no connection left. A person that loses its connection sends nothing |
| `towerfall.player.died` | `room.id`, `room.mode`, `player.id`, `cause` (`opponent`, `other`), `killer.id` | A death outside training rooms, whose deaths at 20x speed would drown the rest. `opponent` is one that gives another player a kill, and only it has `killer.id`. A room sends at most 120 within any minute, also across resets, and further deaths only count in the stats |
| `towerfall.match.won` | `room.id`, `player.id`, `rounds`, `team` with teams | A match is won, also because the others left. `rounds` is how many were played. In a room with [teams](matches.md#matches) it is sent once, with `team`, the team that won, and `player.id` is the member of it that joined first |
| `towerfall.access.denied` | `operation`, `reason`, `room.id` if the room exists | Access is denied, and the client is not over its `access` [limit](#client-limits) |
| `towerfall.client.limited` | `limit` (`create`, `join`, `access`, `open_rooms`) | A client goes over a [client limit](#client-limits), and then at most once a minute for that client and limit while it stays over |

`operation` is `join`, `rejoin`, `state`, `stats`, `reset`, `action`, `list_bots`, `add_bot`,
`remove_bot`, `change_settings`, `pause`, `resume` or `set_team`. `/api/training/step` sends no
denied access. `reason` is one of:

- `room_not_found`: an unknown room code on a join. Other requests that get "Room not found" send
  nothing: clients make them after a room expires.
- `wrong_password`: on a join or a reset.
- `player_not_found`: an unknown player on a rejoin or a bot action.
- `missing_token`: no token, or an empty one. The HTTP endpoints check the token before the room,
  so the room may not exist. A rejoin checks it after the room and the player, so it always names
  the room.
- `invalid_token`: a token that is not the player's, or no player's of the room.
- `not_game_master`: on `add_bot`, `remove_bot`, `change_settings`, `pause`, `resume` or `set_team`,
  a token of a player or spectator of the room that is not its [game
  master](match-settings.md#game-master).

Each record has the event name as its name and also as its body, for receivers that do not know the
name field. Its time is wall-clock time, not sim time. Its severity is WARN for denied access and
limited clients, and INFO for the rest. Records carry `service.name` `towerfall-backend` and a
`service.instance.id` that is random for each process.

**No text from a request goes into an event:** no player or room name, room code, password, token or
address, and no ID as the client sent it. Room and player IDs are random UUIDs made for one room and
one join, and come from the room and player that were found. `room.map` is the name of one of the
server's maps, the one the room was created with. With [map rotation](matches.md#matches) that is
the map of its first round, and a map the game master chooses later changes no event.

**Order:** `room.created` and the `player.joined` of its creator come before any other event of the
room. A create that fails sends nothing. Neither does a join to a full room: it is refused, but not
denied access.

**Export:** events are sent as OTLP protobuf once a second, or as soon as 512 wait. At most 2048
wait, besides the batch being sent, and beyond that the oldest are dropped, so neither a slow nor a
missing endpoint holds up a game. A batch that the endpoint answers with 429, 502, 503 or 504 is
retried for up to 10 s, and holds back the next ones meanwhile. One that fails otherwise, or still
fails then, is lost, and so is what is still queued when the process ends. The SIEM is not an exact
record. Failed exports are logged at most once a minute, as one escaped and shortened line, since
the error holds the receiver's response. With an invalid endpoint the server logs one error at the
start, without the value, which could hold a password, and runs without an exporter.

**Before turning it on for a public backend:** creates, joins and denied access need no login, so
anyone who reaches the server can cause events. Turn the [client limits](#client-limits) on first.
Without them one client can fill the queue and push out other events, and the SIEM's volume has no
bound. With them each client causes only so many, and what is left is an attack from many addresses,
which is for the proxy or the network in front. Deaths are limited for each room, whether the client
limits are on or off.

## Client Limits

The server limits how often one client creates and joins games and causes SIEM events, and how many
games it has open. It is off unless `RATE_LIMIT_PROXY_HOPS` is set: behind a proxy every request
comes from the proxy's address, and only the number of proxies tells the server where the client's
is.

- **Client**: an IPv4 address, or the /64 network of an IPv6 address, that a request comes from.
  People behind one router are one client.
- **Proxy hops**: how many proxies between the internet and the backend add the address they were
  called from to `X-Forwarded-For`.
- **Client limit**: how often a client may do one thing: a burst, which fills up again at a steady
  rate.

| Item | Location |
|------|----------|
| `clientAddress()` (the client of a request), `RateLimitProxyHopsEnvVar` | [client_address.go](../../../backend/pkg/server/client_address.go) |
| `clientLimits`, `ClientLimitOptions()`, `WithClientLimits()`, `MaxOpenRoomsPerClient` | [client_limits.go](../../../backend/pkg/server/client_limits.go) |
| `AddGameRoomBelowLimit()` (the open rooms) | [room_manager.go](../../../backend/pkg/server/room_manager.go) |
| `reportDenied()` (the `access` limit) | [http_handlers.go](../../../backend/pkg/server/http_handlers.go) |

| Limit | Burst | Fills up by | Counts |
|---|---|---|---|
| `create` | 10 | 1 a minute | Each valid create |
| `join` | 20 | 20 a minute | Each valid join, also with a wrong code or password |
| `access` | 20 | 20 a minute | Each denied access event |

Besides, at most 10 rooms that one client created exist at once (`open_rooms`), training and stepped
rooms included. A rate alone would not do: an open connection and one message every 4 hours keep a
room alive, so a client could collect every room the server has. A room password has 36^4 values, so
trying half of them for one room takes a client about 27 days.

**Finding the client:** `RATE_LIMIT_PROXY_HOPS` is a whole number from 0 to 5, and any other value
stops the server at the start. With 0 the client is the address of the connection. With `n` it is
the `n`-th entry of `X-Forwarded-For` from the right, with all lines of the header joined. Each
proxy adds one entry on the right, so the entries further left come from the client, and are never
used. If there are too few entries, or that one is no IP address, the client is the address of the
connection. A WebSocket connection keeps the client of the request that opened it.

**A wrong number of hops** cannot be detected. With too few, all players share the limits of a
proxy. With too many, a client can choose its own address and has no limits. A caller inside the
cluster that goes past the proxies can always choose its address.

**Over a limit:**
- `create` and `join`: the request gets 429 with `Retry-After` (see [HTTP
  API](http-api.md#http-api)), and no room is made or looked up. A request counts after its
  validation, so an invalid one and `OPTIONS` count for nothing.
- `open_rooms`: a create gets 429 without `Retry-After`, until one of the client's rooms is removed.
  Joins still work. A client over both limits is told about the rate.
- `access`: the event is not sent. The response stays as it is. Only a join gets 429, by its own
  limit.
- A request that a client limit refuses does not count, so a client that keeps trying gets in as
  soon as the limit has filled up by one. A create that is refused because the server is full does
  count.
- `towerfall.client.limited` tells the SIEM, without the address.

**Several pods:** each [pod](concurrency.md#several-pods) counts for itself, so the limits grow with
the pods. A join that is passed on counts on both pods. The pod that passes a request on sets
`X-Forwarded-For` so that the owner finds the same client. With 0 hops the owner does not read that
header and takes the address of the pod that passed the request on, so all its clients share their
limits there. Do not combine 0 hops with several pods.

**Memory:** at most 10,000 clients are remembered. At most once a minute, on the next counted request,
the server forgets those whose limits are full again, unless they were reported to the SIEM within the last minute. Beyond 10,000
it forgets the one unseen for longest. Addresses are kept only in memory: none goes into the log of
the limits or into an event.

**Bots** join from the address of the Bot Service, but a bot's join counts for the client that added
the bot. `HandleAddBot` sends that client along as `X-Forwarded-For`, as a pod that passes a request
on does, and the Bot Service puts the header on the bot's join. A bot over the client's joins is
refused with the 429 and `Retry-After` of its join. With 0 hops no header is sent or read, and all
bots share the joins of the Bot Service's address.
