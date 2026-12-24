# Server, rooms and events

> **Covers**: The `Server`, a `GameRoom`'s lifecycle and tick loop, spawning, item drops and the
> item vote, the event system and counting kills, and object management.
>
> **Code**: [`backend/pkg/server/server.go`](../../../backend/pkg/server/server.go),
> [`backend/pkg/server/game_room.go`](../../../backend/pkg/server/game_room.go),
> [`backend/pkg/server/item_drops.go`](../../../backend/pkg/server/item_drops.go),
> [`backend/pkg/server/event_manager.go`](../../../backend/pkg/server/event_manager.go),
> [`backend/pkg/server/game_objects/game_event.go`](../../../backend/pkg/server/game_objects/game_event.go),
> [`backend/pkg/server/object_manager.go`](../../../backend/pkg/server/object_manager.go)
>
> **Related**: [Matches: rounds, phases and lava](matches.md), [Match settings, mode switches, teams
> and the game master](match-settings.md), [Concurrency model and several pods](concurrency.md),
> [Training step API and training mode](training-step.md), [Items: kinds, explosions and player
> items](items.md)

## Server

Central coordinator managing WebSocket connections and game state broadcasting.

| Item | Location |
|------|----------|
| `Server` struct | [server.go](../../../backend/pkg/server/server.go) |
| `NewServer()` | [server.go](../../../backend/pkg/server/server.go) |
| `HandleWebSocket()` | [server.go](../../../backend/pkg/server/server.go) |
| WebSocket message routing: `handleConnection()`, its `switch msg.Type` | [server.go](../../../backend/pkg/server/server.go) |
| `sendGameUpdate()` | [server.go](../../../backend/pkg/server/server.go) |

**Background goroutines** (started on `NewServer()`):
- `runProcessGameUpdateQueue()` - Broadcasts game state to room connections, to each player without
  what a [cloak](items.md#item) hides from it
- `runProcessSpectatorUpdateQueue()` - Broadcasts spectator list updates
- `runPeriodicUpdates()` - Sends full state snapshot every 10 seconds
- `runCleanupInactiveRooms()` - Once a minute, removes the rooms that are inactive, have no people in
  them, or have had no person connected for a minute (a person who closed the page stays in the room
  so they can rejoin), and then the [bot players](bot-api.md#bot-players) that never connected.
  - A room is inactive after 10 minutes without activity (`ROOM_INACTIVE_TIMEOUT`), and while a
    person, player or spectator, is connected only after 4 hours (`ROOM_CONNECTED_INACTIVE_TIMEOUT`,
    `isInactiveLocked()`): who only watches sends nothing, and a forgotten tab must not hold a room
    forever.
  - Activity is a message, a join, a connection, a disconnection or an action over HTTP of a person,
    a request of the game master, a reset of the room, or a training step. So a click or a movement
    key starts the time over, also for a spectator.
  - Training and stepped rooms are inactive after 10 minutes, with a person connected or not, and are
    never removed for want of a connected person
- `runGameMasterChecks()` - Once a second, passes on the role of each [game
  master](match-settings.md#game-master) that has had no connection for 30 s

**Key fields:**
- `gameStateUpdateQueue` (chan, buffer 100) - Queues game state broadcasts
- `spectatorUpdateQueue` (chan, buffer 100) - Queues spectator list broadcasts
- `connectionsByRoom` (map[string]map[string]*Connection) - Room → Connection tracking
- `roomManager` (*RoomManager) - All active game rooms

## GameRoom

Each room runs an independent tick loop with its own game state, except a stepped room, which has no
tick loop and advances only when stepped (see [Stepped Rooms](training-step.md#stepped-rooms)).

| Item | Location |
|------|----------|
| `GameRoom` struct | [game_room.go](../../../backend/pkg/server/game_room.go) |
| `NewGameRoomWithTrainingConfig()` | [game_room.go](../../../backend/pkg/server/game_room.go) |
| `WithClock()` / `AsStepped()` / `WithSeed()` / `WithItemDrops()` / `WithItemDropInterval()` / `WithRounds()` / `WithMapRotation()` / `WithSuddenDeath()` / `WithLavaDelay()` / `WithDisabledFeatures()` / `WithTeams()` room options | [game_room.go](../../../backend/pkg/server/game_room.go) |
| Item drops | [item_drops.go](../../../backend/pkg/server/item_drops.go) |
| `newPlayerObject()` (the player object of a join) / `removePlayerObject()` (what a leave takes out of the game) | [game_room.go](../../../backend/pkg/server/game_room.go) |
| `StartTickLoop()` | [game_room.go](../../../backend/pkg/server/game_room.go) |
| `Handle()` (event processing) | [game_room.go](../../../backend/pkg/server/game_room.go) |
| `Reset()` (training episode reset) | [game_room.go](../../../backend/pkg/server/game_room.go) |
| `TrainingOptions` struct | [game_room.go](../../../backend/pkg/server/game_room.go) |

**Tick configuration:**
- Default: 20ms (50 Hz)
- Min: 1ms (1000 Hz) - the highest tick frequency, used by `TickMultiplier` 20x
- Max: 1000ms (1 Hz)

**Construction options:** `NewGameRoom`, `NewGameRoomWithTickConfig` and
`NewGameRoomWithTrainingConfig` build wall-clock rooms. `WithClock(clock)` runs the room on a
different sim clock (see [Extrapolation](physics.md#extrapolation)). `WithSeed(seed)` seeds the
room's random source, which picks spawn locations, the kinds of items, the candidates of an item
vote and the winner of a tie, the maps of a rotation and the teams of a split (see the `spawnRand`
field of `GameRoom`); without it the room seeds itself from real entropy. `AsStepped()` makes a stepped room on a new manual clock. `WithRounds(n)`
makes a match room, `WithMapRotation()` gives it map rotation, `WithSuddenDeath()` sudden death and
`WithTeams()` two teams, in a match room or a stepped room (see [Matches](matches.md#matches) and
[Stepped Rooms](training-step.md#stepped-rooms)). `WithLavaDelay(d)` sets when the lava of a stepped
room with sudden death begins to rise after each reset (see Sudden death under
[Matches](matches.md#matches)); it has no effect in any other room. `WithDisabledFeatures(names...)`
turns [optional features](matches.md#matches) off; a training room that is not stepped ignores it.
`WithItemDrops(kinds...)` turns on item drops (see below), of every kind if none is given; a
training room that is not stepped refuses it. Objects handle an event in the order they subscribed
(the map's objects first when the room is created; a new map's objects after everything else), so
two rooms with the same seed, map and manual clock, fed the same inputs at the same ticks, play
out the same game.

**Spawn locations:** a join, a respawn, a reset and the start of a round each draw a spawn location
with the room's random source, uniformly among the map's unoccupied locations, or among all of them
when every one is occupied.
- **Occupied location**: a spawn location within 100 px (`SpawnOccupiedDistancePx`) of a living
  player other than the one spawning, or of a landed [mine](items.md#item), armed or not. The
  distance is direct and ignores the room wrap; positions are those of the players' last handled
  events.
- During a reset or the start of a round (`restartPlayers()`) only the players it has already placed
  occupy a location, so after a seeded reset the spawn locations depend only on the seed, not on
  where players stood before it.

**Item drops:** in a room with item drops an [item](items.md#item) appears some time after the room
was created, or after the game master turned items on, and then the same time after the last one was taken, on the sim clock. That time is 10
s (`ItemDropIntervalSec`) unless the room sets its own (`WithItemDropInterval()`,
`itemDropIntervalSec` on `POST /api/createGame`). At most one lies in the room, and it stays until a
player takes it. At the end of each game tick, after every death of that tick, `nextItemDrop()` puts
one that is due at a spawn location drawn as for a respawn, with the living players, but not mines,
as occupants. Its kind is drawn with the room's random source from the kinds the room was created
with, all equally likely, but never the kind of the item before it, also across a reset or a new
round, unless the room has only one. In a match room the dead players choose it instead, by the item
vote below. `Reset()` and the start of a round (`restartPlayers()`) remove the item and start the
wait again, in a round from the end of its [countdown](matches.md#matches). Once the
[lava](matches.md#matches) has begun to rise in a round, none appears until the next one, and in a
[stepped room](training-step.md#stepped-rooms) until its next reset. Rooms have no item drops unless
they are created with them (`itemDrops`, and `itemKinds` for some kinds only, on
`POST /api/createGame`), or the game master turns them on (see [Changing the
settings](match-settings.md)), and training rooms never do, except a stepped room created with them, so in
any other training room only spawns draw from the random source. A stepped room created with a seed
and the same actions drops the same items at the same places and sim times.

**Item vote:** in a match room with item drops the dead players vote on the kind of the next item.
In a game of three or more players a round goes on without the dead for up to a minute, and this
gives them something to do.

- **Candidates**: the kinds the vote is about. When the wait for the next item begins, in a round's
  countdown or while `playing` (`restartItemDrops()`), the room draws up to three different kinds
  with its random source, never the kind of the item before it (`openVote()`). With fewer than two,
  as in a room with one kind, or with two kinds once the first item has dropped, there is no vote and the kind is drawn as above. Nor is there
  one on an item that would be due after the round's 60 s, or with [sudden
  death](matches.md#matches) once the lava has begun to rise, 40 s into `playing`, since it never
  drops.
- **Voting**: a dead player sends `ItemVote` with one of the candidates (see [WebSocket
  Protocol](websocket.md#websocket-protocol)), and another one replaces it (`castItemVote()`, under
  `simLock`). It is dropped without an answer if the sender is alive, a spectator or a bot player,
  the phase is not `playing`, the room's items are off, or the kind is no candidate. The vote of a player that leaves
  or [spectates](#role-switch) is gone with its player object (`removePlayerObject()`).
- **The drop**: the item drops when it would without a vote. Its kind is the candidate with the most
  votes, drawn with the room's random source among those that lead in a tie, and among all
  candidates without votes (`nextKind()`). Then the vote is over, and the next item starts without
  votes.
- With `item_vote` off (see Optional feature under [Matches](matches.md#matches))
  `restartItemDrops()` opens no vote, and the next item's kind is drawn as in free play.
- Free play and training rooms have no vote.

## Role switch

A person in a room changes between playing and spectating with `SetSpectator` (see [WebSocket
Protocol](websocket.md#websocket-protocol)), as often as it likes, without leaving: it keeps its ID,
token, connection, place among the room's 16 and the role of [game
master](match-settings.md#game-master). `setSpectator()` in
[role_switch.go](../../../backend/pkg/server/role_switch.go) does it in one hold of `simLock`.

- **Spectator**: a person in a room without a player object (`ConnectedPlayer.IsSpectator`). It
  joined as one, or switched.
- **To spectator**: its player object goes as with a leave (`removePlayerObject()`), with its team,
  its wins and its item vote, and a match that has only one side left is won by that side. Its stats
  go too.
- **To player**: it gets a new player object as with a join (`newPlayerObject()`), with no kills,
  deaths or wins, on the smaller team in a room with teams. In a match it waits for the next round,
  except while the match is `waiting`, where it lives at once. In free play it is dead and respawns
  after the usual 5 s (`StartRespawning()`), without a death counted, so that switching twice skips
  no respawn. It is no join: a full room does not refuse it.
- **Refused**, without an answer: a bot player, everybody in a training or stepped room, a person
  that has the role already, and one that has left meanwhile.
- A switch sends the room a full update and the list of its spectators. It sends no [SIEM
  event](siem-and-limits.md#siem-events).

## Event System

Subscription-based event model with priority queue processing.

| Item | Location |
|------|----------|
| `GameEventManager` struct | [event_manager.go](../../../backend/pkg/server/event_manager.go) |
| `Handle()` (event dispatch) | [event_manager.go](../../../backend/pkg/server/event_manager.go) |
| `Subscribe()` | [event_manager.go](../../../backend/pkg/server/event_manager.go) |
| Event types | [game_event.go](../../../backend/pkg/server/game_objects/game_event.go) |
| `GameEvent` struct | [game_event.go](../../../backend/pkg/server/game_objects/game_event.go) |

**Event types:**
| Event | Purpose |
|-------|---------|
| `game_tick` | Physics simulation step (fired by room tick loop) |
| `player_key_input` | Key press/release: W, A, S, D or SPACE |
| `player_keys_released` | Release of every key a player holds, when its connection closes or it rejoins |
| `player_click_input` | Mouse click for shooting and catching |
| `player_direction` | Aim direction update |
| `collision` | Object collision detected |
| `object_created` / `object_destroyed` | Lifecycle events. An arrow that lay on a [crumbling platform](blocks-and-hazards.md#crumbling-platform) as it went is destroyed with one too |
| `player_died` | Player death (triggers respawn, stats update). `cause` is `lava` for one in the [lava](matches.md#matches), `spikes` for one in [spikes](blocks-and-hazards.md#jump-pad-and-spikes), and left out for any other |
| `explosion` | A bomb arrow, a mine or a hot potato exploded. `x` and `y` are the centre of the blast and `radius` its reach in px (see [Item](items.md#item)) |
| `shield_popped` | A player's shield saved it from a death and is gone. `objectID` is the player; `x` and `y` are where it was (see [Item](items.md#item)) |
| `swap` | A swap arrow traded the places of its shooter and the player it hit. `x1` and `y1` are where the shooter was, `x2` and `y2` where the other player was (see [Item](items.md#item)) |
| `blink` | A blink arrow teleported its shooter. `x1` and `y1` are where the shooter was, `x2` and `y2` where it is now (see [Item](items.md#item)) |
| `arrow_caught` | A player caught another player's arrow. `objectID` is the player; `x` and `y` are where the arrow touched it |
| `jump_pad_used` | A [jump pad](blocks-and-hazards.md#jump-pad-and-spikes) threw a player up, one event per throw. `objectID` is the player; `x` and `y` are the top left corner of the pad's cell, not where the player is |

**Crumbling platforms after a tick:** once every object has handled a `game_tick`,
`GameRoom.Handle()` first calls `ResolveCrumbles`, with the room's sim clock. It sets off each
[crumbling platform](blocks-and-hazards.md#crumbling-platform) that a living player rests on, lets
go those whose time has come, with an `object_destroyed` event for each arrow that lay on one, and
brings back those whose place is free once their time is up, in the order of the map. The changed
platforms go out in the update of the tick. It runs before every other check, so they see the ground
as it is now and none of the arrows that went.

**Black holes after a tick:** `ResolveBlackHoles` runs next. It opens the [black
holes](items.md#item) of the black hole arrows that have landed, moves the players and the loose
arrows they pull, and closes those whose time is up. It raises no events: the changed objects go out
in the update. It runs before the checks below, so they see the players where the pull put them.

**Jump pads after a tick:** `ResolveJumpPads` runs right after the black holes, so a pull onto a
[jump pad](blocks-and-hazards.md#jump-pad-and-spikes) counts. It throws up each living player that
touches a pad and does not move up, in the order they joined, and adds a `jump_pad_used` event for
each throw. A player is thrown by one pad per tick.

**Stomps after a tick:** objects handle a tick one after another, in the order they subscribed, so a
check inside a player's own handler would compare a player that has moved with one that has not. So
the room checks players against each other itself: after the jump pads, `GameRoom.Handle()` calls
`ResolveStomps`. It finds every stomp first, then kills the victims in the order they joined, except
those that a [shield](items.md#item) saves, then bounces the stompers that did not die themselves.
The `player_died`, `shield_popped` and `object_created` events it returns join those of the tick, so
stats and updates treat a stomp like any other kill. [Player](game-objects.md#player) has the rule.

**Blasts after a tick:** `ResolveBlasts` runs next, for the same reason: whether a bomb arrow lands,
hits or is caught depends on the arrow and on every player, and they handle the tick one after
another. It sets off each bomb arrow that landed or hit a player and each mine that a player is
near, in the order the arrows entered the room, and kills the living players in reach that no
[shield](items.md#item) saves. Its `explosion`, `player_died`, `shield_popped` and `object_created`
events join those of the tick too. [Item](items.md#item) has the rule.

**Hot potatoes after a tick:** `ResolveHotPotatoes` runs after the stomps and blasts, so that nobody
who died in the tick is given a [hot potato](items.md#item), and the potato of a holder who died is
gone. It first sets off those whose fuse has burnt down, in the order their holders joined, with the
same events as any blast. Then each other holder that touches a player passes its potato on, which
raises no event: the `fx` of the two go out in the update.

**Spikes after a tick:** `ResolveSpikes` runs after the stomps, blasts and hot potatoes, like the
lava, so that a player who dies in one of those gives its killer the kill. It kills the living
players that touch [spikes](blocks-and-hazards.md#jump-pad-and-spikes), in the order they joined,
except those that a [shield](items.md#item) saves, with the same events as a stomp, before the lava.

**Lava after a tick:** in a match with [sudden death](matches.md#matches), or a stepped room with
sudden death, once the lava has begun to rise, `ResolveLava` runs after the stomps, blasts and hot potatoes, so that a player who dies in
one of those gives its killer the kill. It kills the players that the lava has reached, in the order
they joined, except those that a [shield](items.md#item) saves, with the same events as a stomp. The
player notes when it wraps across the lower edge (`fellOutAt`), and `ResolveLava` uses that up.

**Shakes after a tick:** `ResolveShakes` runs after the stomps, blasts, hot potatoes and lava, so it
throws up only the living, and before the swaps and blinks, so it finds the players where they were
when the giant landed. A [giant](items.md#item) notes a hard landing as it moves, also one between
two ticks, and the next `ResolveShakes` finds every one before it throws anybody. It raises no
events: the changed players go out in the update.

**Swaps after a tick:** `ResolveSwaps` runs after the stomps, blasts, hot potatoes, lava and shakes,
when everyone who dies in the tick is dead. A player that a swap arrow hits only notes it on the
arrow, so every other check of the tick sees the players where they moved to. `ResolveSwaps` then
trades the places, in the order the arrows entered the room, and adds a `swap` event for each.
[Item](items.md#item) has the rule.

**Blinks after a tick:** `ResolveBlinks` runs after the swaps, so it too moves nobody who died in
the tick, and the next stomp check skips the shooter it moved. It adds a `blink` event for each.

**Recalls after a tick:** `ResolveRecalls` runs after the blinks. It gives each [recall
arrow](items.md#item) that is back at its shooter to that player, or lays it there if the player has
no room for it. Nobody who died in the tick gets one. It raises no events: the changed objects go
out in the update, and the arrow's next tick removes a used one as after any pickup.

**Magnets after a tick:** `ResolveMagnets` runs last, so it pulls arrows to where their holders are
once everything else has moved them, and sees the [magnets](items.md#item) of those who died in the
tick as ended. It raises no events: the moved arrows go out in the update, and a player picks one up
in its own next tick.

**Counting kills:** `player_died` names the victim (`objectID`) and the killer (`killerID`). A
shooter that dies in the blast of its own bomb arrow or mine, or by its own [bouncy
arrow](items.md#item), is both, and so is who dies in the blast of a [hot potato](items.md#item)
that counts for it: it gets a death and no kill. That death is a self-kill. The room counts
self-kills in its player stats (`RecordSelfKill`) for the [awards](matches.md#matches) of a match,
and sends them nowhere: the training step API and `/api/rooms/{id}/stats` do not have them. A death
in the [lava](matches.md#matches) or in [spikes](blocks-and-hazards.md#jump-pad-and-spikes) has an
empty `killerID`, so it is no self-kill.

**Events sent to clients:** `GameEventManager` passes on only the event types in
`isExternalEvent()`: `object_created`, `object_destroyed`, `player_died`, `arrow_caught`,
`explosion`, `shield_popped`, `swap`, `blink`, `jump_pad_used` and `collision`.

## Object Management

| Item | Location |
|------|----------|
| `GameObjectManager` struct | [object_manager.go](../../../backend/pkg/server/object_manager.go) |
| `HandleEvent()` (create/destroy) | [object_manager.go](../../../backend/pkg/server/object_manager.go) |
| `ClearNonPlayerObjects()` | [object_manager.go](../../../backend/pkg/server/object_manager.go) |

- `RemoveObject` leaves a nil entry in `Objects`, so `GetObject(id)` returns `(nil, true)` for a
  removed object. `RemovePlayer` relies on this: only nil tells that the player is already gone.
  `ClearNonPlayerObjects` is the only call that deletes those entries.
- `GetAllObjects` returns the map's objects first, in the order the map was built in, then the other
  objects in the order they were added.
- The manager holds the room's current map (`CurrentMap()`, `setMap()`), guarded by its `Mutex`.
  `GameRoom.setMap()` moves the event subscriptions from the old map's objects to the new one's.
- `statesOf` and `GetAllStates` must not be called with the manager's `Mutex` held: a player's
  `GetState` waits for the event the player is handling.
