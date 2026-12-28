# Training step API and training mode

> **Covers**: `POST /api/training/step`, training room configuration, stepped rooms and spectator
> throttling.
>
> **Code**: [`backend/pkg/server/http_handlers.go`](../../../backend/pkg/server/http_handlers.go),
> [`backend/pkg/server/http_types.go`](../../../backend/pkg/server/http_types.go),
> [`backend/pkg/server/message_handlers.go`](../../../backend/pkg/server/message_handlers.go),
> [`backend/pkg/server/game_objects/action_counts.go`](../../../backend/pkg/server/game_objects/action_counts.go),
> [`backend/pkg/server/game_room.go`](../../../backend/pkg/server/game_room.go),
> [`backend/pkg/server/room_manager.go`](../../../backend/pkg/server/room_manager.go)
>
> **Related**: [HTTP API](http-api.md), [Bot players and the Bot Action API](bot-api.md),
> [Physics](physics.md), [Server, rooms and events](rooms.md), [Gym environment and
> reward](../bot/gym.md), [Termination, match formats and outcomes](../bot/termination.md)

## Training Step API

`POST /api/training/step` advances many stepped rooms in one request, for RL training. It is
registered only when the server runs with `TRAINING_STEP_API_ENABLED=true` (404 otherwise). It is a
training-only, unversioned API: the shapes below may still change. It sends no CORS headers; it is
not a browser API.

Handler: `HandleTrainingStep` in [http_handlers.go](../../../backend/pkg/server/http_handlers.go);
request and response types in [http_types.go](../../../backend/pkg/server/http_types.go).

Request:

```json
{
  "ticksPerStep": 4,
  "rooms": [
    {
      "roomId": "…",
      "playerToken": "…",
      "reset": false,
      "close": false,
      "seed": 7,
      "actions": { "<playerId>": [ { "type": "key", "key": "D", "isDown": true } ] }
    }
  ]
}
```

Response:

```json
{
  "success": true,
  "rooms": [
    {
      "roomId": "…",
      "simTimeMs": 1280,
      "objectStates": { "<objectId>": { } },
      "roomEffects": { "lowgravity": 9280 },
      "lava": { "startMs": 41000, "endMs": 61000, "fromY": 640, "toY": -40 },
      "cloaked": { "<playerId>": { "clk": true } },
      "playerStats": {
        "<playerId>": { "kills": 0, "deaths": 0, "stompKills": 0, "catches": 0, "arrowsShot": 0, "dashes": 0, "arrowPickups": 0, "itemPickups": 0 }
      }
    },
    { "roomId": "…", "errorCode": "not_found", "error": "room not found" }
  ]
}
```

**Per room**, with the rooms of a request stepped and encoded concurrently and answered in request
order:
1. Validate everything before changing anything. The room must exist (`not_found`). `playerToken`
   must be the token of the player who created the room, the one `POST /api/createGame` returned
   (`forbidden`); a player that joined the room cannot step it. The room must be a stepped room;
   every key of `actions` must be a non-spectator player of the room; every action must be a valid
   `key`, `click` or `direction` action (the [Bot Action API](bot-api.md#bot-action-api) shapes);
   each player may send at most 16 actions; `actions` is not allowed with `reset`, `seed` only with
   `reset`, and neither of them nor `reset` with `close` (all `invalid`). A room that fails gets an
   entry with `errorCode` and `error` and is not changed.
2. With `reset: true`, reset the room for a new episode (reseeding its random source with `seed`
   when given) and advance no ticks.
3. With `close: true`, remove the room at once and advance no ticks. Its entry holds only `roomId`.
   A client that is done with its rooms closes them, so that they stop counting towards the 256
   (`SteppedVecEnv.close()` does).
4. Otherwise apply each player's actions through the same event path as `HandleBotAction`, players
   in the order they joined, then `ticksPerStep` times advance the room's manual clock 20 ms and
   handle one game tick. Kills and deaths are recorded by the same code as for wall-clock rooms
   (`applyEvent` in [message_handlers.go](../../../backend/pkg/server/message_handlers.go)), so
   `playerStats` covers everything that happened in the step.

**Player stats:** totals since the room's last reset, which clears them. In a match room the start
of a match clears them too. A death or a new round does not. `kills` and `deaths` count
`player_died` events. A death that the player caused itself, as by its own bomb arrow or mine,
counts as a death and as nobody's kill. The player's game object counts the rest
([action_counts.go](../../../backend/pkg/server/game_objects/action_counts.go)), each once, where
the server applies the action: `stompKills` (the kills that were stomps; a kill by a
[blast](items.md#item) is not one), `catches` (arrows caught, also when the player had no room for
them), `arrowsShot` (arrows fired, [special arrows](arrows.md#arrow) included; a cancelled or
broken shot fires none, and a dropped arrow is not shot), `dashes` (dashes started; a refused one
is not), `arrowPickups` and `itemPickups`. An **arrow pickup** is the player taking a loose arrow
lying in the room, or one a magnet dropped, into its quiver, which it does only while it holds fewer
than 4 arrows; a catch is not one, and neither is a recall arrow that comes back. An **item pickup**
is the player taking an [item](items.md#item) other than a hot potato from the room; an item that it
leaves where it is, such as a second shield, does not count. `/api/rooms/{id}/stats` reports only
`kills` and `deaths`.

**Response entries:** `simTimeMs` is the room's manual clock in milliseconds. It only increases, and
a reset does not rewind it, so it shares a time base with the `shts`, `shcd`, `dcd`, `ccd` and `fx`
values in player state, and with `roomEffects` and `lava` below. `objectStates` carries the true states of the players, arrows, items and every
crumbling platform on every step, and the map's blocks, jump pads and spikes only on a reset step,
since they never change. `roomEffects` holds each acting room effect with the sim time in ms at
which it ends, as on `GameUpdate`, and is left out when none acts. `lava` is the `LavaInfo` of a
room with sudden death (when, after the last reset, and where its surface moves), on every step, and
is left out otherwise. `cloaked` holds the hidden state of each cloaked player by its ID (see Cloak
under [Item](items.md#item)), and is left out when nobody is cloaked. A client that reads none of
them sees what it saw before. `error` and `errorCode` are omitted on success; `errorCode` is one of
`not_found`, `forbidden`, `invalid`. A room entry error still returns HTTP 200 with `success: true`.

**Request limits** (400 with `{"success": false, "error": "…"}`, and no room is stepped):
`ticksPerStep` 1 to 50, 1 to 256 rooms, no room listed twice, body at most 1 MiB, malformed JSON.
Methods other than POST get 405. If the response cannot be encoded as JSON (a room's state holds a
NaN), the handler returns 500 with `{"success": false, "error": "…"}` naming the rooms whose state
could not be encoded and the rooms whose entries failed validation; every other room in the request
was stepped all the same.

**Concurrency:** a per-room step lock serialises two requests that name the same room. A step is
room activity: a stepped room that receives no step for the room inactivity timeout (10 minutes) is
removed by the usual cleanup.

**No per-step work besides the simulation:** the step path writes no log line per step or per room,
and queues no WebSocket update (spectators of stepped rooms see only the 10-second periodic full
update).

## Training Mode

### Configuration

| Item | Location |
|------|----------|
| `TrainingOptions` struct | [game_room.go](../../../backend/pkg/server/game_room.go) |
| `IsTrainingComplete()` | [game_room.go](../../../backend/pkg/server/game_room.go) |
| `ShouldThrottleSpectatorUpdate()` (spectator throttling) | [game_room.go](../../../backend/pkg/server/game_room.go) |

**Options:**
- `TickMultiplier` (1.0-20.0x) - Raises tick frequency (a 20ms tick becomes 20ms / multiplier). It
  does not change game speed: objects still move by velocity times sim-clock time elapsed, so in a
  wall-clock room a game runs at real-time speed whatever the multiplier; more ticks only sample it
  more often. A room with one above 1 is an **accelerated room**, which `POST /api/createGame` makes
  only on a server started with `TRAINING_STEP_API_ENABLED=true` (400 otherwise).
- `MaxGameDurationSec` - Auto-terminate after N seconds of sim time
- `DisableRespawnTimer` - Instant respawn (0s instead of 5s)
- `DisableRespawn` - A dead player stays dead until the room is reset, as in a round of a
  [match](matches.md#matches). `POST /api/createGame` accepts `disableRespawn` only with `stepped`
  (400 otherwise), and its response confirms it. It overrides `DisableRespawnTimer`
- `MaxKills` - End episode after N total kills

### Stepped Rooms

- **Stepped room**: a training room with a manual clock and no tick goroutine. It advances only
  through the [Training Step API](#training-step-api), and only with the token of the player who
  created it. Created with `stepped: true` on `POST /api/createGame` (requires `trainingMode` and
  `TRAINING_STEP_API_ENABLED=true`; at most 256 at once). Unlike other training rooms it can have
  item drops, hazards turned off, sudden death and teams (see Settings of a stepped room under [HTTP
  API](http-api.md#http-api)); a reset clears the items and room effects, restarts the wait for the
  next item, and restarts the lava's clock.
- **Step**: one request's advance of one stepped room: apply its inputs, then run N ticks of 20 ms
  sim time each. A reset step resets the room instead, a close step removes it, and both run no
  ticks.
- **Ticks per step**: N above, 1 to 50 per request. It sets how often an agent decides: 4 ticks is
  80 ms of sim time, 12.5 decisions per sim second.

**Teams in a stepped room:** a stepped room created with `teams` has two [teams](matches.md#matches)
and no rounds, so a training client can put a teammate beside its agent. Its creator is on team 1.
Each player who joins goes to the team its join names (`team` on `POST /api/joinGame`), or without
one to the smaller team, and to team 1 if both have as many (`smallerTeam()`, in `newPlayerObject`). A
reset keeps every player's team, and each player's state carries `team` in step and reset results.
Nobody switches or is moved: `setTeamLocked()` refuses every change of team in a stepped room, so a
player's `SwitchTeam` is dropped as any refused switch is, and the game master's move answers 409
"Teams are fixed in a training room". Nobody can harm a teammate, by the one rule of every room with
teams (see Harm under [Player](game-objects.md#player)). Training scores its episodes itself, so the
room has no team win.

Stepped rooms run as fast as they are stepped, independent of real time. `TickMultiplier` has no
effect on them, and `MaxGameDurationSec` is measured on their manual clock.

| Item | Location |
|------|----------|
| `AsStepped()` room option, `IsStepped()` | [game_room.go](../../../backend/pkg/server/game_room.go) |
| `HandleTrainingStep()`, `stepRoom()` | [http_handlers.go](../../../backend/pkg/server/http_handlers.go) |
| `getSteppedState()` (what a step result carries, in one hold of `simLock`), `isCreatorToken()` | [game_room.go](../../../backend/pkg/server/game_room.go) |
| `RoomManager.AddGameRoomBelowLimit()` (the 256 cap, and the [room limit](http-api.md#http-api)) | [room_manager.go](../../../backend/pkg/server/room_manager.go) |

### Spectator Throttling

At tick rates >1x, spectator updates are throttled to ~60 FPS (16ms minimum interval) to prevent
overwhelming browser clients.

| Item | Location |
|------|----------|
| `SpectatorThrottler` struct | [game_room.go](../../../backend/pkg/server/game_room.go) |
| `ShouldThrottleSpectatorUpdate()` | [game_room.go](../../../backend/pkg/server/game_room.go) |
