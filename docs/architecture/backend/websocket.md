# WebSocket protocol

> **Covers**: The WebSocket messages between clients and the server, and the updates the server
> sends.
>
> **Code**:
> [`backend/pkg/server/message_handlers.go`](../../../backend/pkg/server/message_handlers.go),
> [`backend/pkg/server/server.go`](../../../backend/pkg/server/server.go),
> [`backend/pkg/server/types/api_types.go`](../../../backend/pkg/server/types/api_types.go)
>
> **Related**: [HTTP API](http-api.md), [Concurrency model and several pods](concurrency.md), [Match
> settings, mode switches, teams and the game master](match-settings.md), [API client and WebSocket
> communication](../frontend/protocol.md), [Game client, bots and Bot
> Service](../bot/bots-and-service.md)

## WebSocket Protocol

Message handlers: [message_handlers.go](../../../backend/pkg/server/message_handlers.go)

**Connection URL:** a client opens one connection per game and names its room in the URL, as
`/ws?roomId=<roomId>`. The `RejoinGame` message that follows joins the connection to the room. With
[several pods](concurrency.md#several-pods), `roomId` takes the connection to the pod that holds the
room, and the upgrade is refused with 503 if that pod cannot be found or reached. A client that
leaves `roomId` out stays on the pod it reached, which works only if that pod holds the room.
The upgrade accepts every origin (`upgrader.CheckOrigin` in
[server.go](../../../backend/pkg/server/server.go)), so any web page can open a game connection,
and the HTTP endpoints send `Access-Control-Allow-Origin: *` (see [client
limits](siem-and-limits.md#client-limits) for what bounds a client).

**Envelope:** every message in either direction is `{type, payload}` (`types.Message`). The server
only logs a message whose `type` it does not know or whose payload does not parse
(`handleConnection()` in [server.go](../../../backend/pkg/server/server.go)), and answers nothing.

**Deadline of a write:** a write to a connection that takes longer than 10 s
(`WEBSOCKET_WRITE_TIMEOUT`) closes the connection, without a close frame, and it then counts as lost.
So a client has to keep reading. One that stopped, or that vanished without closing, counts as
connected until the buffers between it and the server are full and a write runs into the deadline.
The server sends no pings.

**Client -> Server:**
| Type | Handler | Purpose |
|------|---------|---------|
| `RejoinGame` | `handleRejoinGame` | Reconnect to room, as `{roomId, playerId, playerToken}` |
| `Key` | `handleKeyStatus` | Movement input, as `{key, isDown}`: `W`, `A`, `S`, `D` or `SPACE`, in any case |
| `ClientState` | `handleClientState` | Aim direction in radians, as `{dir}` (the Bot Action API calls it `direction`) |
| `Click` | `handlePlayerClick` | Mouse input for shooting and catching, as `{x, y, isDown, button}`, `button` 0 for left and 2 for right |
| `SwitchTeam` | `handleSwitchTeam` | Move the sender to the other team of a match room with teams, with an empty payload, at once or, during a round, at the start of the next one; another one takes it back (see Teams in [match-settings.md](match-settings.md)) |
| `ItemVote` | `handleItemVote` | A dead player's vote on the kind of the next item, as `{"kind": "bomb"}` (see [GameRoom](rooms.md#gameroom), Item vote) |
| `SetSpectator` | `handleSetSpectator` | Make the sender a spectator or a player, as `{"isSpectator": true}` or `false`, on the same connection. Without a boolean `isSpectator`, for a role the sender has already, from a bot player and in a training or stepped room it changes nothing and gets no answer (see [Role switch](rooms.md#role-switch)) |
| `ExitGame` | `handleExitGame` | Leave room, with the payload `{}` |

**Server -> Client:**
| Type | Purpose |
|------|---------|
| `GameState` | Object states + events + training info or match + room effects, numbered by `seq` and timed by `simTimeMs` (see GameState below) |
| `Spectators` | The names of the room's spectators, as `{"seq": 3, "spectators": ["Ann"]}`, sent to everyone in the room after a rejoin, an exit, a lost connection or a [role switch](rooms.md#role-switch); `spectators` is `[]` when the room has none, as after the last one left. `seq` grows with each list of the room, from 1, apart from the `seq` of `GameState`. It is taken in the same hold as the names (`nextSpectatorList()`), so of two lists the one with the higher `seq` is newer |
| `ExitGameResponse` | Answer to `ExitGame`, always `{success: true, error: ""}`, sent after the player and its connection have been removed from the room. A failed exit gets an `ErrorMessage` instead |
| `RejoinGameResponse` | Answer to `RejoinGame`, always with every field: on success `success: true`, an empty `error`, and `roomName, roomCode, roomPassword, playerName, playerId, mapTheme`, so every rejoining player gets the room's password, and `mapTheme` is the theme of the room's map at the time of the rejoin (see [Maps](maps.md#maps)); full updates carry it too. On failure `success: false` with `error` "Room not found", "Player not found in room" or "Invalid player token" and the other fields empty; the last two are denied accesses (`rejoin`) |
| `ErrorMessage` | `{message}`: "Room not found" or "Player not found", sent by `findRoomAndPlayer()` when a `Key`, `ClientState`, `Click`, `SwitchTeam`, `ItemVote`, `SetSpectator` or `ExitGame` arrives on a connection whose room or player is gone. The game client shows it to the player |

**GameState:** a `GameState` message (`types.GameUpdate`) has `seq`, `simTimeMs`, `fullUpdate`,
`objectStates`, a map from object ID to state in which `null` means the object was removed, and
`events`, a list of `{type, data}`. A training room adds `trainingInfo`, as `{episode, totalKills,
elapsedTime, tickMultiplier}`, and `trainingComplete` once its end conditions are met (see
[Training Mode](training-step.md#training-mode)). The other fields are below. The message is made
for its recipient (`viewOf()` in [server.go](../../../backend/pkg/server/server.go)): a spectator
gets the truth, and a player gets the others that are cloaked in their hidden state (see Cloak
under [Item](items.md#item)).

**Order of updates:** each update is sent on goroutines of its own, so a slow client does not hold
up the others, and two updates can arrive in the wrong order. Every `GameState` message carries
`seq`, an integer that grows with each update of its room, from 1. It is taken in the same hold of
the simulation lock as the states the message carries (`eventUpdate` and `fullUpdate`), so of two
updates the one whose states were read later has the higher `seq`. A client may miss numbers, such
as those of updates throttled for spectators. The game client drops what a message says about an
object when it has applied a newer message about it (see
[frontend/protocol.md](../frontend/protocol.md#order-of-updates)). bot2 drops a full update older
than the last full one it applied, and otherwise ignores `seq` (see
[bot/bots-and-service.md](../bot/bots-and-service.md#game-client-client)).

**Sim time:** every `GameState` message carries `simTimeMs`, the room's sim clock (see
[Extrapolation](physics.md#extrapolation)) in milliseconds, read in the same hold of the simulation
lock as its states. The response of `/api/rooms/{id}/state` carries it too. It is the time base of
the `shts`, `shcd`, `dcd`, `ccd` and `fx` values in player states, so a client that needs to know
how long a shot has been held, or what is left of a cooldown, compares them with it and never with
its own clock. Live bots do (see
[bot/bots-and-service.md](../bot/bots-and-service.md#bot-implementations-bots)). The game client
uses it for the time left of a player item, of a room effect and of a countdown, and for the surface
of the lava.

**Map theme:** every full update carries `mapTheme`, the theme of the map whose blocks it carries
(see [Maps](maps.md#maps)), so that the theme changes with the blocks when a round starts on another
map. Other updates leave it out.

**Settings:** every full update of a room that is not a training room carries `settings`, the room's
[settings](matches.md#matches), written as a request to create the room would write them, so that
sending them back to `POST /api/createGame` unchanged asks for the same room:

```json
{ "roomName": "Friday", "roundsToWin": 3, "mapRotation": false, "suddenDeath": true, "teams": true, "itemDrops": true, "itemKinds": ["bomb", "shield"], "itemDropIntervalSec": 0, "disabledFeatures": ["awards", "spikes"] }
```

`roomName`, `mapRotation`, `suddenDeath` and `itemDrops` are always there. `roomName` is the room's
name now, which the game master may have changed since `RejoinGameResponse` sent it. `roundsToWin`
is there only in a match room, and `teams` only in a match room with teams. `itemKinds` is there
only when the room was limited to some kinds, not when it was created with every kind listed.
`itemDropIntervalSec` is 0 for the default, and neither of those two is there when `itemDrops` is
false. `disabledFeatures`, sorted, is there only when a feature is off. Other updates, and every
update of a training room, leave `settings` out. The update holds a copy, so a change of the room's
settings does not change an update already read.

**Pending settings:** while the game master's change waits for the next round (see Changing the
settings in [match-settings.md](match-settings.md)), every full update also carries
`pendingSettings`, written as `settings` with the room's name, which the change already gave the
room, and with `mapType` when a map waits. It is left out while nothing waits, and other updates
always leave it out. The full update of the tick that puts them in effect carries the new `settings`
and no `pendingSettings`.

**Game master:** every full update carries `gameMasterId`, the ID of the room's [game
master](match-settings.md#game-master), and `gameMasterName`, the name it joined with, and leaves
both out while the room has none. The two are read in one hold of `LockObject`, so they always
belong together. The name is there because a game master who spectates has no state in
`objectStates`. Other updates always leave both out. A change of the role sends a full update at
once. They say who the game master is and nothing about a position, so they do not tell where a
cloaked player is.

**Room effects:** every `GameState` message carries `roomEffects` while a [room item](items.md#item)
acts, full updates included, so a player who joins sees it at once. It maps each kind to the sim
time in milliseconds, in the unit of `simTimeMs`, at which it ends, as `{"lowgravity": 9280}`. It is
left out when none acts, so a message without it says that none does.

**Match state:** every `GameState` message of a match room carries `match`, and no other room's
does. After a switch to free play (see Switching modes in [match-settings.md](match-settings.md))
the full update of the tick that ends the match, and every update after it, leave `match` out, so a
client clears the score and everything else of the match on a full update without it:

```json
{
  "phase": "round_over",
  "round": 2,
  "roundsToWin": 3,
  "winnerId": "<playerId>",
  "winnerName": "Ann",
  "scores": [ { "playerId": "<playerId>", "name": "Ann", "wins": 1 } ]
}
```

`round` counts from 1, and is 0 while `waiting`. `phase` is one of the phases under
[Matches](matches.md#matches), `paused` included. `winnerId` and `winnerName` name the winner of the
round or match that is over, also after it left, also while `paused`, unless the game master changed
the teams during the pause; they are empty in a draw and in the other phases. During `countdown`,
and in no other phase, `match` also carries `countdownEndMs`, the sim time in milliseconds, in the
unit of `simTimeMs`, at which the countdown ends. During `match_over` and `paused`, and in no other
phase, `match` carries `awards`, the [awards](matches.md#matches) of the match in the order of their
table, each with its `kind`, the `playerId` and `name` of the player that got it, and its `count`,
as in `"awards": [ { "kind": "shots", "playerId": "<playerId>", "name": "Ann", "count": 12 } ]`. It
is left out when there are none, and is the same until the phase ends, unless the game master
changes the teams during `paused`, which drops it. A client ignores a `kind` it does not know, so
new kinds can be added. `scores` lists the players in the room in join order. A change of the phase
always sends an update, also in a tick that changed no object, as when everybody is dead. It is a
full one, and carries the events of its tick.

**Teams:** in a match room with teams each entry of `scores` also has `team`, 1 or 2, and its `wins`
are those of the team. For a player whose switch waits for the next round it also has `nextTeam`, the
team it goes to. When a team wins a round or the match, `match` has `winnerTeam`, the team,
and `winnerId` and `winnerName` are empty. In a round or match that is over, all three are empty
only in a draw. A player's state has `team` too (see [Player](game-objects.md#player)). A room
without teams sends none of these fields.

**Lava:** while `playing` in a room with [sudden death](matches.md#matches), `match` also carries
`lava`, as `{"startMs": 45000, "endMs": 65000, "fromY": 640, "toY": -40}`. Its surface moves evenly
from `fromY` at `startMs` to `toY` at `endMs`. The times are sim times in the unit of `simTimeMs`,
so a client works out where the surface is, and a room where nothing happens needs no updates for
it. It is there from the start of the round, so a client can announce the lava. In any other phase,
and without sudden death, it is left out.

**Item vote:** while `playing` with an open [item vote](rooms.md#gameroom), `match` also carries
`itemVote`, as `{"kinds": ["bomb", "shield", "swap"], "endMs": 21800}`: `kinds` are the candidates
in the order the keys 1 to 3 pick them, and `endMs` is the sim time in milliseconds, in the unit of
`simTimeMs`, at which the item is due. It is left out otherwise. Everyone gets it, though only dead
players can vote; the game client shows it to them and to spectators. It tells three kinds and when
the next item drops, not where, so a changed client that shows it to a living player gains little.
An accepted `ItemVote` changes nothing an update shows, so it sends no update.

An update is written to a connection only while that connection is in the room. So after a
`RejoinGameResponse` a client gets no update of the room it was in before, whose `seq` would be
unrelated.

**Event processing flow:** `applyEvent()` and `eventUpdate()` in
[message_handlers.go](../../../backend/pkg/server/message_handlers.go)
