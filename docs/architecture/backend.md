# Backend Architecture - Go Game Server

Go-based authoritative game server for a Towerfall-inspired arena combat game. Handles real-time physics simulation, WebSocket communication, and HTTP APIs for game management and ML bot integration.

## Project Summary

The backend is a multiplayer game server that:
- Manages game rooms with independent tick loops (default 50 Hz)
- Processes player inputs via WebSocket and HTTP (for bots)
- Runs physics simulation with gravity, collision detection, and screen wrapping
- Runs matches of rounds, where the last one standing scores, in rooms created with them
- Supports training mode with higher tick frequencies (up to 20x) for ML bot training
- Tracks player statistics (kills/deaths) per session

## Tech Stack

- **Go 1.27+** with standard library HTTP server
- **gorilla/websocket** - WebSocket support
- **google/uuid** - Unique identifiers
- **gonum** - Numerical/geometry computations
- **OpenTelemetry Go** - Logs API and SDK, and the OTLP/HTTP exporter, for [SIEM events](#siem-events)

## Directory Structure

```
backend/
├── main.go                           # Entry point: reads the environment variables (TRAINING_STEP_API_ENABLED, RATE_LIMIT_PROXY_HOPS,
│                                     #   BACKEND_PEERS_HOST, OTEL_EXPORTER_OTLP_ENDPOINT), builds the server, serves the routes
├── go.mod / go.sum                   # Go module (go-ws-server)
├── Dockerfile                        # Container configuration
└── pkg/
    ├── server/
    │   ├── server.go                 # WebSocket server, update queues, connection mgmt
    │   ├── game_room.go              # Room lifecycle, tick loop, training mode
    │   ├── item_drops.go             # Which items appear in a room, when and where
    │   ├── match.go                  # Phases, rounds and score of a match room
    │   ├── settings.go               # A room's settings and its optional features
    │   ├── settings_handlers.go      # The game master's endpoints: settings, pause, resume and teams
    │   ├── game_master.go            # Who the room's game master is, and when the role passes on
    │   ├── bot_lists.go              # Lists of a room's bots and of the bot models, from the Bot Service
    │   ├── http_handlers.go          # REST API endpoint implementations
    │   ├── http_types.go             # HTTP request/response DTOs
    │   ├── routes.go                 # HTTP route registration (RegisterRoutes)
    │   ├── message_handlers.go       # WebSocket message routing & event processing
    │   ├── room_manager.go           # Room registry and lookup
    │   ├── peers.go                  # Finds the pod that holds a room, and passes requests on to it
    │   ├── object_manager.go         # Game object lifecycle management
    │   ├── event_manager.go          # Event subscription and dispatch
    │   ├── siem_events.go            # The SIEM events: names, attributes, how one is emitted, the limit of deaths
    │   ├── client_address.go         # Which client a request comes from, also behind proxies
    │   ├── client_limits.go          # Client limits: how often a client may do something, and how many clients are remembered
    │   │
    │   ├── simclock/
    │   │   └── simclock.go           # The sim clocks: WallClock and ManualClock
    │   │
    │   ├── constants/
    │   │   └── constants.go          # Physics constants, object types, state keys
    │   │
    │   ├── game_objects/
    │   │   ├── base_game_object.go   # GameObject interface + base implementation
    │   │   ├── clock.go              # Clock, the sim clock every object of a room reads
    │   │   ├── teams.go              # A player's team, and CanHarm(): who can harm whom
    │   │   ├── player_game_object.go # Player entity with input/combat
    │   │   ├── player_movement.go    # Player movement, wall push-out, room wrap
    │   │   ├── action_counts.go      # Stomp kills, catches, shots and dashes per player
    │   │   ├── player_dash.go        # Dash: start, direction, end rule
    │   │   ├── player_jump.go        # Jump and wall jump
    │   │   ├── player_catch.go       # Arrow catch: window, cooldown
    │   │   ├── player_countdown.go   # What a player can do during the countdown of a round
    │   │   ├── player_keys.go        # Held movement keys
    │   │   ├── player_stomp.go       # Stomps: the check after a tick, death, bounce
    │   │   ├── arrow_game_object.go  # Arrow projectile with physics
    │   │   ├── item_kinds.go         # The list of item kinds that can drop
    │   │   ├── item_game_object.go   # Items, and how a player takes one
    │   │   ├── bomb.go               # Blasts of bomb arrows, mines and hot potatoes, and the check of the first two after a tick
    │   │   ├── player_shield.go      # Shields: how one saves its holder
    │   │   ├── player_effects.go     # Player items that act on a player, and the end of those with a time limit
    │   │   ├── player_boots.go       # Feather boots: one more air move and a slower fall
    │   │   ├── magnet.go             # Magnets: the pull on loose arrows after a tick, and their fall at its end
    │   │   ├── cloak.go              # Cloaks: the shimmer, and what the other players get instead of the truth
    │   │   ├── giant.go              # Giants: how one grows and shrinks, and the shake of its landing after a tick
    │   │   ├── hot_potato.go         # Hot potatoes: how one is passed on and explodes, the check after a tick
    │   │   ├── lava.go               # Who the lava of a match with sudden death kills, the check after a tick
    │   │   ├── tiles.go              # Jump pads and spikes of a map: whom they throw up and kill, the checks after a tick
    │   │   ├── crumble.go            # Crumbling platforms of a map: when one goes and comes back, the check after a tick
    │   │   ├── swap.go               # Swaps of swap arrows: the check after a tick
    │   │   ├── bouncy.go             # Flight of bouncy arrows: where they meet a block, the bounce
    │   │   ├── blink.go              # Teleports of blink arrows: the check after a tick
    │   │   ├── mine.go               # Mines: when one arms, goes off or expires
    │   │   ├── split.go              # The extra arrows of split shots: how they start and vanish
    │   │   ├── ghost.go              # Flight of ghost arrows: through blocks, until the time is up
    │   │   ├── recall.go             # Recall arrows: the flight back, and the hand-over to the shooter after a tick
    │   │   ├── black_hole.go         # Black holes: the pull on players and arrows after a tick
    │   │   ├── room_effects.go       # Effects of room items on everyone: the low gravity
    │   │   ├── bullet_game_object.go # Fast bullet projectile
    │   │   ├── block_game_object.go  # Static collision geometry
    │   │   ├── game_event.go         # Event type definitions
    │   │   └── util.go               # Physics extrapolation utilities
    │   │
    │   ├── game_maps/
    │   │   ├── map.go                # Map interface and BaseMap implementation
    │   │   ├── map_maker.go          # Map factory from JSON metadata
    │   │   ├── map_metadata.go       # Map metadata parsing
    │   │   └── meta/                 # JSON metadata + layout files per map
    │   │
    │   ├── geo/
    │   │   └── shape.go              # Geometric primitives (Circle, Line, Polygon), collision detection
    │   │
    │   └── types/
    │       └── api_types.go          # WebSocket message types, game state DTOs
    │
    ├── siemexport/
    │   └── export.go                 # Sends the SIEM events to an OTLP/HTTP endpoint
    │
    └── util/
        └── util.go                   # Password/code generation, helpers
```

## Core Components

### Server

Central coordinator managing WebSocket connections and game state broadcasting.

| Item | Location |
|------|----------|
| `Server` struct | [server.go](../../backend/pkg/server/server.go) |
| `NewServer()` | [server.go](../../backend/pkg/server/server.go) |
| `HandleWebSocket()` | [server.go](../../backend/pkg/server/server.go) |
| WebSocket message routing: `handleConnection()`, its `switch msg.Type` | [server.go](../../backend/pkg/server/server.go) |
| `sendGameUpdate()` | [server.go](../../backend/pkg/server/server.go) |

**Background goroutines** (started on `NewServer()`):
- `runProcessGameUpdateQueue()` - Broadcasts game state to room connections, to each player without what a [cloak](#item) hides from it
- `runProcessSpectatorUpdateQueue()` - Broadcasts spectator list updates
- `runPeriodicUpdates()` - Sends full state snapshot every 10 seconds
- `runCleanupInactiveRooms()` - Once a minute, removes the rooms that were inactive for 10 minutes, have no people in them, or have had no person connected for a minute (a person who closed the page stays a player so they can rejoin, which kept an abandoned room, and the bots playing in it, open until it was inactive), and then the [bot players](#http-api) that never connected. Training and stepped rooms are never removed for want of a connected person
- `runGameMasterChecks()` - Once a second, passes on the role of each [game master](#game-master) that has had no connection for 30 s

**Key fields:**
- `gameStateUpdateQueue` (chan, buffer 100) - Queues game state broadcasts
- `spectatorUpdateQueue` (chan, buffer 100) - Queues spectator list broadcasts
- `connectionsByRoom` (map[string]map[string]*Connection) - Room → Connection tracking
- `roomManager` (*RoomManager) - All active game rooms

### GameRoom

Each room runs an independent tick loop with its own game state, except a stepped room, which has no tick loop and advances only when stepped (see [Stepped Rooms](#stepped-rooms)).

| Item | Location |
|------|----------|
| `GameRoom` struct | [game_room.go](../../backend/pkg/server/game_room.go) |
| `NewGameRoomWithTrainingConfig()` | [game_room.go](../../backend/pkg/server/game_room.go) |
| `WithClock()` / `AsStepped()` / `WithSeed()` / `WithItemDrops()` / `WithItemDropInterval()` / `WithRounds()` / `WithMapRotation()` / `WithSuddenDeath()` / `WithLavaDelay()` / `WithDisabledFeatures()` / `WithTeams()` room options | [game_room.go](../../backend/pkg/server/game_room.go) |
| Item drops | [item_drops.go](../../backend/pkg/server/item_drops.go) |
| `StartTickLoop()` | [game_room.go](../../backend/pkg/server/game_room.go) |
| `Handle()` (event processing) | [game_room.go](../../backend/pkg/server/game_room.go) |
| `Reset()` (training episode reset) | [game_room.go](../../backend/pkg/server/game_room.go) |
| `TrainingOptions` struct | [game_room.go](../../backend/pkg/server/game_room.go) |

**Tick configuration:**
- Default: 20ms (50 Hz)
- Min: 1ms (1000 Hz) - the highest tick frequency, used by `TickMultiplier` 20x
- Max: 1000ms (1 Hz)

**Construction options:** `NewGameRoom`, `NewGameRoomWithTickConfig` and `NewGameRoomWithTrainingConfig` build wall-clock rooms. `WithClock(clock)` runs the room on a different sim clock (see [Extrapolation](#extrapolation)). `WithSeed(seed)` seeds the room's random source, which picks spawn locations and the kinds of items; without it the room seeds itself from real entropy. `AsStepped()` makes a stepped room on a new manual clock. `WithRounds(n)` makes a match room, `WithMapRotation()` gives it map rotation, `WithSuddenDeath()` sudden death and `WithTeams()` two teams, in a match room or a stepped room (see [Matches](#matches) and [Stepped Rooms](#stepped-rooms)). `WithLavaDelay(d)` sets when the lava of a stepped room with sudden death begins to rise after each reset (see Sudden death under [Matches](#matches)); it has no effect in any other room. `WithDisabledFeatures(names...)` turns [optional features](#matches) off; a training room that is not stepped ignores it. `WithItemDrops(kinds...)` turns on item drops (see below), of every kind if none is given; a training room that is not stepped refuses it. Within a tick, objects are visited in insertion order, so two rooms with the same seed, map and manual clock, fed the same inputs at the same ticks, play out the same game.

**Spawn locations:** a join, a respawn, a reset and the start of a round each draw a spawn location with the room's random source, uniformly among the map's unoccupied locations, or among all of them when every one is occupied.
- **Occupied location**: a spawn location within 100 px (`SpawnOccupiedDistancePx`) of a living player other than the one spawning, or of a landed [mine](#item), armed or not. The distance is direct and ignores the room wrap; positions are those of the players' last handled events.
- During a reset or the start of a round (`restartPlayers()`) only the players it has already placed occupy a location, so after a seeded reset the spawn locations depend only on the seed, not on where players stood before it.

**Item drops:** in a room with item drops an [item](#item) appears some time after the room was created, and then the same time after the last one was taken, on the sim clock. That time is 10 s (`ItemDropIntervalSec`) unless the room sets its own (`WithItemDropInterval()`, `itemDropIntervalSec` on `POST /api/createGame`). At most one lies in the room, and it stays until a player takes it. At the end of each game tick, after every death of that tick, `nextItemDrop()` puts one that is due at a spawn location drawn as for a respawn, with the living players, but not mines, as occupants. Its kind is drawn with the room's random source from the kinds the room was created with, all equally likely, but never the kind of the item before it, also across a reset or a new round, unless the room has only one. In a match room the dead players choose it instead, by the item vote below. `Reset()` and the start of a round (`restartPlayers()`) remove the item and start the wait again, in a round from the end of its [countdown](#matches). Once the [lava](#matches) has begun to rise in a round, none appears until the next one, and in a [stepped room](#stepped-rooms) until its next reset. Rooms have no item drops unless they are created with them (`itemDrops`, and `itemKinds` for some kinds only, on `POST /api/createGame`), and training rooms never do, except a stepped room created with them, so in any other training room only spawns draw from the random source. A stepped room created with a seed and the same actions drops the same items at the same places and sim times.

**Item vote:** in a match room with item drops the dead players vote on the kind of the next item. In a game of three or more players a round goes on without the dead for up to a minute, and this gives them something to do.

- **Candidates**: the kinds the vote is about. When the wait for the next item begins, in a round's countdown or while `playing` (`restartItemDrops()`), the room draws up to three different kinds with its random source, never the kind of the item before it (`openVote()`). With fewer than two, as in a room with one or two kinds, there is no vote and the kind is drawn as above. Nor is there one on an item that would be due after the round's 60 s, or with [sudden death](#matches) once the lava has begun to rise, 40 s into `playing`, since it never drops.
- **Voting**: a dead player sends `ItemVote` with one of the candidates (see [WebSocket Protocol](#websocket-protocol)), and another one replaces it (`castItemVote()`, under `simLock`). It is dropped without an answer if the sender is alive, a spectator or a bot player, the phase is not `playing`, or the kind is no candidate. The vote of a player that leaves is gone with it (`RemovePlayer`).
- **The drop**: the item drops when it would without a vote. Its kind is the candidate with the most votes, drawn with the room's random source among those that lead in a tie, and among all candidates without votes (`nextKind()`). Then the vote is over, and the next item starts without votes.
- With `item_vote` off (see Optional feature under [Matches](#matches)) `restartItemDrops()` opens no vote, and the next item's kind is drawn as in free play.
- Free play and training rooms have no vote.

### Matches

A room created with `roundsToWin` plays rounds. The last one standing scores, and the first to `roundsToWin` wins the match. The next match starts by itself. In a room with teams the side that counts is the team: the last team standing scores, and the first team to `roundsToWin` wins the match (see Teams below). In this section a player is one that is not a spectator.

- **Free play**: a room with no rounds. Dead players respawn after 5 s, and nothing below applies.
- **Mode**: free play (`roundsToWin` 0) or matches (`roundsToWin` 1 to 10). The game master can switch a room between them (see Switching modes below).
- **Round**: a fight in which a dead player stays dead. It ends when at most one player lives, or with teams when at most one team has a living player.
- **Countdown**: the time at the start of a round, 1.8 s (`roundCountdown`), in which the players are in place and nobody can act.
- **To act**: to walk, jump, dash, fall fast, shoot or catch. Aiming is not acting.
- **Match**: rounds until one player has won the set number of them.
- **Match room**: a room that plays rounds: created with them, or switched to them by the game master. A training room cannot be one.
- **Self-kill**: a death whose killer is the victim (see Counting kills in [Event System](#event-system)).
- **Award**: a title for the one player with the most of something in a match.
- **Leader**: the one player with the most wins in the match. With a tie for the most, or before anybody has won, there is none. No message names it: clients work it out from the wins in `match` (see [frontend.md](frontend.md#match-score-matchscorejs)).
- **Comeback shield**: the [shield](#item) that a player far behind starts a round with.
- **Map rotation**: a setting of a match room that gives every round but the first a new map.
- **Sudden death**: a setting of a match room that makes lava rise in every round, so that a round ends in a fight for the high ground.
- **Lava**: what rises through the room in the last part of a round and kills who is below its surface.
- **Team**: one of the two sides, 1 (orange) and 2 (blue), of a match room with teams, created with them (`teams` on `POST /api/createGame`, `WithTeams()`) or switched to them by the game master (see Changing teams under Teams below), or of a [stepped room](#stepped-rooms) created with teams. Players of other rooms have none.
- **Teammate**: another player of the same team. Nobody can harm a teammate (see Harm under [Player](#player)).
- **Surface**: the height of the lava, as a `y` in px. `y` grows downwards.
- **Fundamental feature**: one every room has and nobody can turn off: walking, jumping, the wall jump, the fast-fall, the dash, shooting and its charge, catching, the stomp, arrows and their pickup, the room's wrap, death and respawn, and rounds with their countdown and time limit.
- **Optional feature**: a feature that a room's settings can turn off, named in `disabledFeatures`. Every one is on unless the settings name it, so features added later are on in rooms that do not know them.
- **Settings**: a room's choices: `roundsToWin`, `mapRotation`, `suddenDeath`, `teams`, `itemDrops`, `itemKinds`, `itemDropIntervalSec` and `disabledFeatures`, with the meaning each has on `POST /api/createGame` (see [HTTP API](#http-api)), plus `roomName`, the room's name. The room keeps them in one value, `settings` on `GameRoom` ([settings.go](../../backend/pkg/server/settings.go)), which `simLock` guards, and every check of an optional feature reads it there (`featureOff()`). The name is the exception: it is kept in `name` on `GameRoom`, which `simLock` also guards and `RoomName()` reads, since a training room has a name and no settings. Every full update carries them (see [WebSocket Protocol](#websocket-protocol)). A training room has none, and every feature on, except a [stepped room](#stepped-rooms), which keeps the `itemDrops`, `itemKinds`, `itemDropIntervalSec`, `suddenDeath`, `teams` and `disabledFeatures` it was created with; its updates carry no settings either, and nobody can change them. The [game master](#game-master) can change every one of them while the room runs (see Changing the settings below), `teams` included (see Changing teams under Teams below). The map is no setting: the game master chooses a new one with `mapType` in a change, a one-off choice that `settings` never carries, so an unrelated change never undoes a rotation.
- **Between rounds**: a match room in `waiting`, `round_over`, `match_over` or `paused`.
- **Next round**: the moment the wait of `round_over` or `match_over` ends, also when a resume or the loss of the pause's holder ends it early.
- **Pending settings**: settings that the game master changed during the rounds of a match, which wait for the next round (`pendingSettings` on `GameRoom`, guarded by `simLock`).
- **Pause**: the phase `paused`, in which a match room waits for its game master before the next match.

The optional features. Their names are published in requests and updates, so a name is never removed or reused:

| Name | Match only | Off means | Checked in |
|---|---|---|---|
| `comeback_shields` | yes | No player starts a round with a comeback shield. | `giveComebackShields()` |
| `item_vote` | yes | The next item's kind is drawn as in free play, and there is no vote. | `restartItemDrops()`, before `openVote()` |
| `awards` | yes | `match` carries no awards at `match_over`. | `matchAwards()` |
| `jump_pads` | no | A pad throws nobody up and raises no `jump_pad_used`. | `Handle()`, which skips `ResolveJumpPads()` |
| `spikes` | no | Spikes kill nobody. | `Handle()`, which skips `ResolveSpikes()` |
| `crumbling_platforms` | no | No platform is set off, so each stays solid. | `ResolveCrumbles()`, told by `Handle()` |

A hazard that is off keeps its place in the map's layout, since bots train on the maps: turning it off changes what it does, not the layout.

| Item | Location |
|------|----------|
| `match` struct, `advanceMatch()`, times | [match.go](../../backend/pkg/server/match.go) |
| `smallerTeam()` (the team of a join), `setTeamLocked()` (the rules of a change of team), `switchTeam()` (a player switches), `movePlayerTeam()` (the game master moves a player), `fillEmptyTeam()` (the start of a match), `splitTeams()` (the random split when teams are turned on), `clearTeams()`, `winTeamRound()`, `winTeamMatch()` | [match.go](../../backend/pkg/server/match.go) |
| `changeTeams()` (a change of `teams` in a match room), `applySettings()`, `applyPendingSettings()` | [settings.go](../../backend/pkg/server/settings.go) |
| `lavaRoseAt()` (when the lava of a round or of a stepped room's episode begins to rise), `lavaInfo()` (when and where it rises), `resolveLava()` (where it is now) | [match.go](../../backend/pkg/server/match.go) |
| `ResolveLava()` (whom it kills) | [lava.go](../../backend/pkg/server/game_objects/lava.go) |
| `restartPlayers()` (clears the arrows and the item, places the players) | [game_room.go](../../backend/pkg/server/game_room.go) |
| `MatchStateInfo` (the state clients get) | [api_types.go](../../backend/pkg/server/types/api_types.go) |

`applyEvent` calls `advanceMatch()` after every game tick, when all deaths of that tick have happened. It works out the phase from the players and the sim clock:

| Phase | Ends | Then |
|---|---|---|
| `waiting` | Two players are in the room | A new match, with the `countdown` of round 1 |
| `countdown` | After 1.8 s | `playing`, the same round |
| `playing` | At most one player lives (with teams, players of at most one team), or 60 s have passed | `round_over`, or `match_over` if that win was the last one needed |
| `round_over` | After 3 s, so that the client's [replay](frontend.md#replay-replayjs) of the winning kill fits | The `countdown` of the next round |
| `match_over` | After 6 s, unless the game master pauses it first | A new match, with the `countdown` of round 1, or `waiting` with fewer than two players. A pause makes it `paused` |
| `paused` | When the game master resumes, or the game master that paused no longer holds the role, has left, or has had no connection for 30 s | What the end of `match_over` does |

- **Score**: the one living player wins the round, or with teams the one team with living players. If nobody lives, or the 60 s ran out with several alive (with teams, players of both teams), the round is a draw and nobody scores. The limit keeps players who hide, or whose connection is lost, from holding everyone else dead. Kills after the round change no wins.
- **Map rotation**: in a room with map rotation (`mapRotation` on `POST /api/createGame`), the start of every round but the room's first, also of the first round of a later match, draws a map with the room's random source: any of the server's maps but the one just played, all equally likely. The map the room was created with is that of its first round. The room, as every room that is not a training room, reads all maps when it is created, so a round starts and the game master changes the map without reading a file, and it cannot be created if they differ in [canvas size](#maps). `changeMap()` draws the map, and `setMap()` takes the old map's blocks out of the room with their event subscriptions and puts the new map's in, before the players are placed. The [object manager](#object-management) is the one owner of the room's map (`CurrentMap()`), and holds its lock while it swaps it, so a join, a rejoin or a state request can read the map while a round starts. The start of a round sends a full update, which carries the new blocks and their `mapTheme` (see [WebSocket Protocol](#websocket-protocol)). A room without map rotation keeps its map. The game master can turn map rotation on and off (see Changing the settings).
- **Sudden death**: from 40 s to 60 s after `playing` began (`lavaDelay`, `roundTimeLimit`) the surface moves evenly from the lower wrap line of the room to the upper one, from `y` 640 to -40 at 34 px/s on today's maps.
  - A living player whose centre is below the surface after a tick dies. So does one that has wrapped across the lower edge since the lava began to rise, wherever the surface is: the wrap happens inside the player's own move, and would otherwise carry it over the lava.
  - It is a death like any other, with the `cause` `lava`, and nobody gets a kill for it. A [shield](#item) and its grace save from it, but the lava is still there after that.
  - Arrows and an item below the surface stay as they are, and no new item appears until the next round.
  - The lava is gone when the round is over. If it reaches the last living players in the same tick, they all die and the round is a draw. Without sudden death there is no lava.
  - **In a stepped room** created with `suddenDeath`, which has no rounds, the lava rises in every episode instead: from `lavaDelaySec` (default 40) after the room's last reset, or its creation, for 20 s at the same speed, from the same lower wrap line to the same upper one, where its surface then stays until the next reset (`lavaRoseAt()`, from `episodeStart`, which `reset()` sets). It kills as in a round, with a `player_died` of cause `lava` that `playerStats` counts as a death, and no item appears after it has begun to rise until the next reset. Each step result carries it in `lava` (see [Training Step API](#training-step-api)).
- **Starting a round** starts its countdown. It places every player, alive, at a spawn location with 4 arrows and no key held, and leaves no arrows on the map, nor an [item](#item) in the arena or with anybody. Starting a match also clears the wins and the player stats (kills, deaths, self-kills and action counts). The stats otherwise add up over the match.
- **Comeback shields**: then, in a room with item drops, whatever kinds it drops, every player with at least 2 wins fewer than the player with the most (`comebackWinsBehind`), or with teams every player of a team that far behind the other, gets a shield (`giveComebackShields()`, `GiveShield()`). It is an ordinary one, in `fx`, that saves from one death. Who turned items off wants none. So at 2 to 0 the player with 0 wins has one, and at 2 to 1 nobody does. The start of the next round takes it away, used or not, and gives it again only to a player still 2 behind, so a player never has more than one. Round 1 of a match has no wins, so nobody gets one then. With `comeback_shields` off nobody gets one.
- **During the countdown** the physics run as always, so a player placed in the air falls to the ground, and the aim follows the input. Of the keys the server only remembers which of A and D are held, and when the countdown ends a player that holds one walks (`EndCountdown()`). A press of W, S, Space or a mouse button is dropped, not saved up ([player_countdown.go](../../backend/pkg/server/game_objects/player_countdown.go)). Dropped and remembered input sends no update. The 60 s of the round and the wait for its first item start when the countdown ends.
- **Entering `waiting`** clears the wins and places the player that is left the same way.
- **Respawn**: a death sets no respawn deadline, except while `waiting`, where the player respawns after 5 s.
- **Joining** in any phase but `waiting`, a player is dead until the next round.
- **Leaving**: while players remain, the round goes on or ends by who lives. A leave that brings a match in `countdown`, `playing` or `round_over` down to one player makes that player, dead or alive, the winner of the match at once, in `RemovePlayer`. With teams the same goes for a leave that empties a team: the other team wins the match at once, and a leave that empties no team changes nothing, so teams of three and one play on. So nobody escapes a loss by leaving and joining again. It adds no round win. It also ends a countdown, so that the players that are left can act.
- **Reset**: `POST /api/rooms/{id}/reset` is refused, since any player may call it and it would undo a lost round. It follows the room's mode now: a room that has become a match refuses it, also while a switch to free play waits for the next round, and one switched to free play takes it again. `resetFreePlay()` checks the mode in the same hold of `simLock` as the reset, so a switch cannot come in between.
- **Awards**: when a match is won, also by a leave, the server gives the awards once, from the stats of that moment (`matchAwards()`). Each goes to the one player in the room with the highest count, so a player that has left gets none. With a tie for the highest count, or a count of 0, nobody gets it. With `awards` off there are none. They stay the same until `match_over` ends, also when a player leaves or goes on playing, and the next match starts its counts at 0.

  | `kind` | Most |
  |---|---|
  | `catches` | arrows caught |
  | `stomps` | kills by stomping |
  | `shots` | arrows shot |
  | `dashes` | dashes |
  | `self_kills` | self-kills |
- The server writes one log line per finished match, and none per round.
- **Pause**: `POST /api/rooms/{id}/pause` in `match_over` makes the phase `paused` (`pauseMatch()`), and `POST /api/rooms/{id}/resume` in `paused` ends it (`resumeMatch()`), as the end of `match_over` would (`endMatchOver()`). `paused` has no end time. It also ends in the first tick after the game master that paused it no longer holds the pause (`pauseHolderGone()`): the role has passed, it has left the room, or it has had no connection for 30 s (`GameMasterTimeout`), also when there is no candidate to take the role. During `paused` the room acts as in `match_over`: `match` keeps the winner and the awards, unless the game master changes the teams (see Changing teams under Teams below), and a player that joins is dead until the next round. The pause keeps [pending settings](#matches) made in `match_over`, and its end puts them in effect. No item drops while it lasts, since it has no end time. Only the end of a match pauses. Teams may change during the pause, by a player's own switch and by a move of the game master (see Teams below). Pausing and resuming send a full update at once.

**Changing the settings:** `PUT /api/rooms/{id}/settings` (see [HTTP API](#http-api)) may come at any time (`changeSettings()` in [settings.go](../../backend/pkg/server/settings.go)). A change that would disturb a round waits for the next one; the rest is in effect at once (`applySettings()`). Each feature reads the settings in effect at its own check, so:
- **At once**: in free play, and in a match room in `waiting` or `paused`, a change is in effect when it is accepted, and drops any pending settings. A jump pad or spikes turned off act no more from the next tick. A crumbling platform already set off or gone when `crumbling_platforms` is turned off still goes and comes back; only new set-offs stop.
- **At the next round**: in a match room in `countdown`, `playing`, `round_over` or `match_over` a change becomes the pending settings, and the settings in effect stay as they are until the next round, so nothing about the round on changes: not its lava, its hazards, its items or the awards at its end. `applyPendingSettings()` puts them in effect at the next round, before `startRound()` and before `endMatchOver()` starts a new match (where `startMatch()` fills the teams and clears the wins) or enters `waiting`, so they hold in every step of the round's start: the map, the comeback shields and the item drops. A pause keeps them, and the resume applies them. The update of the tick that applies them is a full one (`fullUpdateOwed`).
- A second change replaces the pending settings. A change that equals the settings in effect cancels them, and one that equals them changes nothing.
- A new `roundsToWin` keeps the wins, and `match` carries it once it is in effect. The match ends at the next round win whose winner then has at least that many wins, so with first to 5 lowered to 2 during a round in which a player has 3, that round still counts to 5, and the next round that player wins ends the match.
- Every room that is not a training room reads the maps of the rotation when it is created, also without map rotation, so turning it on later or choosing a map reads no file. Turning it off leaves the next round on the map the room is on.
- **A new map**: `mapType` in a change chooses one of the server's maps, named as on `POST /api/createGame`; a change without it keeps the map. At once (`chooseMap()`), the map's objects replace the old map's, the arrows and the item go, and every player is placed, alive, at one of its spawn locations, as at the start of a round. During the rounds of a match it waits with the pending settings, and `pendingSettings` carries it; at the next round it becomes `nextRoundMap`, which `startRound()` puts in place of a map that rotation would draw, so with map rotation on the chosen map is the next round's only. Entering `waiting` puts it in place at once, and the next round keeps it. A map chosen at once in `waiting` or `paused` is also the next round's. With a switch of mode the map goes with it: a switch to a match at once is placed on the map first, so round 1 counts down on it with the players held and rotation draws round 2, and a switch to free play, at once or at the next round, leaves the room on the chosen map.
- A room created with a `seed` refuses `itemDrops: true` in a change with 400, as `POST /api/createGame` refuses the two together (`validateSettings()`), so whoever picked the seed cannot turn items on later.
- Turning items on in a room that has none starts the wait for the first item at the change, with the new `itemKinds`. Turning them off leaves an item that lies in the room until it is taken, and drops no new one; without item drops there are no comeback shields either. A new interval or new kinds while items stay on leave the running wait as it is, and the next item is drawn from the new kinds.
- `roomName` renames the room at once in every phase, a round included, also when the rest of the change waits. A request without `roomName` keeps the name.
- The check of the game master, of the phase and the change are one hold of `simLock`, with `LockObject` taken inside it for the role, so the role or the phase cannot change in between. The rejoin, the create and the full update read the name under `simLock` too, so a rename races none of them. A change that changes nothing, neither the name, the settings in effect nor the pending settings, sends no update; any other sends a full update with the new `settings` and `pendingSettings`.

**Switching modes:** `roundsToWin` in a change may go from 0 to 1 to 10 and back (`startMatchMode()` and `endMatchMode()`, called by `applySettings()`). The `match` pointer on `GameRoom` changes with the mode, so `simLock` guards it too; `IsMatchRoom()` reads `matchRoom`, an atomic copy, for the SIEM events, and whoever acts on the mode checks `match` again under `simLock`.
- **Free play to a match** is at once, as every change in free play: a new match starts, with the scores and the stats at 0. With `teams` the players are first split at random into two teams (see Changing teams under Teams below), so one change takes free play to a match of two teams. With two players the countdown of round 1 starts in the same hold, so the full update of the change shows it; with fewer the room waits for a second player.
- **A match to free play** takes effect at the next round, or at once in `waiting` or `paused`. The round on finishes as a round, with its `round_over`, and then, in place of the next round, the match ends with its scores and its teams: every player is placed, alive, at a spawn location, as at the start of a round, and respawns after 5 s from then on. The next update is a full one without `match`. The choices of a match turn off with it: a change to free play must leave out `mapRotation`, `suddenDeath`, `teams` and the match-only features, as `POST /api/createGame` requires, which the window on the game page does.
- **The rule of respawn** of every player follows the mode at each death (`respawns()`, set at the join of each player), so players who joined before a switch, and bots, behave as those who joined after it. A player who joins during a match waits for the next round, as before.
- **Teams**: a room switched to free play has no teams, so a change to free play must leave `teams` out; `teams` with `roundsToWin` 0 gets 400 "teams requires roundsToWin or stepped", as on `POST /api/createGame`. A room switched to a match has teams when the change asks for them (see Changing teams under Teams below).
- `/api/rooms/{id}/reset` follows the mode (see Reset above).

**Teams:** a match room with teams (created with `teams`, or switched to them by the game master) plays two teams against each other. A player who joins is put on a team, and may then switch teams outside the rounds, and the [game master](#game-master) may move any player, by the same rules. A [stepped room](#stepped-rooms) created with `teams` has teams too, with no rounds: a join may name its team, and nobody switches (see Teams in a stepped room there).
- **Joining**: a player who joins goes to the smaller team, and to team 1 if both have as many players, also during a match, in which it waits for the next round as anybody does (`smallerTeam()`, in `addPlayer`). A spectator has no team.
- **Switching**: a player sends `SwitchTeam` (see [WebSocket Protocol](#websocket-protocol)) to move to the other team (`switchTeam()`). It may do so only outside the rounds: while `waiting`, in a `countdown`, in `round_over`, in `match_over` and while `paused`, and never while `playing`, also when it is dead. The choice is free, so a team may have more players than the other, as three against one. Only the last player of a team cannot switch once a match is on, since a match needs both teams; while `waiting` anybody can. A spectator cannot switch, nor can a player in a room without teams. A switch that is refused is dropped without an answer; one that is done sends a full update, with the new team in the player's state and in `scores`. A switch in a countdown keeps the [comeback shields](#matches) that round started with: they go by the wins of the team the player had then.
- **Moving**: the game master puts any player of the room, itself, a person or a bot, on team 1 or 2 with `PUT /api/rooms/{id}/players/{pid}/team` (see [HTTP API](#http-api), `movePlayerTeam()`). A move obeys every rule of a switch: the phases, the last player of a team, spectators and rooms without teams, the full update and the comeback shields. One function, `setTeamLocked()`, holds these rules for both, so they cannot disagree. A move to the team the player is on changes nothing and sends no update, also for the last player of that team and during `playing`. The check of the game master, of the player and the move are one hold of `simLock`, with `LockObject` taken inside it for the role and the player, so a role lost or a player gone meanwhile moves nobody. A move is no lock: a person may switch back with `SwitchTeam`. Rule-based bots read their team from each state, so they follow a move.
- **Changing teams**: the game master turns teams on or off in a match room with `teams` in a change of settings (see Changing the settings above), also in the same change as a switch from free play. The change follows the rule of the pending settings: in `waiting` and `paused` it is in effect at once, and in `countdown`, `playing`, `round_over` and `match_over` it waits for the next round, so the round on is played and scored as before. The wins of players and those of teams do not convert, so a change of teams clears the wins and starts a new match (`changeTeams()`, from `applySettings()`). At the end of `round_over` the next round is round 1 of a new match (`startNextMatch()`, in `advanceMatch()`, when `applyPendingSettings()` reports it), with all scores 0, the stats cleared and the [awards](#matches) counted afresh; at the end of `match_over` or of the pause the new match starts as always; in `waiting` the match starts once two players are in the room. A change in `paused` also drops the winner and the awards of the match that ended, which the scores no longer show. Turning teams on splits the room's players at random into two teams whose sizes differ by at most one (`splitTeams()`): it shuffles them with the room's random source (`spawnRand`, the one of the spawn locations and the map rotation, so rooms with different seeds can split the same players differently), and gives them team 1 and team 2 in turn, so team 1 has the one more of an odd count. Turning it off takes every player off its team (`clearTeams()`), so the players' states carry `team` 0 and the scores none. Whoever joins after the split goes to the smaller team, as always. A spectator has no team. The change, the split and every other step are in one hold of `simLock`, as joins, leaves, switches, moves and the start of a round are, so none of them races it.
- **Teams stay as chosen**: a new match keeps the teams as they are, also when one is bigger. Only a team that has nobody gets the player of the other team that joined last (`fillEmptyTeam()`), so that a match always has both teams. So after both players of a team have left a match of two against two, the next match is one against one.
- **Rounds**: a round ends when at most one team has a living player, and that team wins it (`winTeamRound()`). The wins are those of the team, so a dead member scores with its team. A match is won by the first team to `roundsToWin` (`winTeamMatch()`). `match` names the team in `winnerTeam`, and `winnerId` and `winnerName` are empty (see [WebSocket Protocol](#websocket-protocol)).
- **Harm**: nobody can harm a teammate (see Harm under [Player](#player)).
- **Awards** stay with players.
- **Not**: maps have no sides, so teammates spawn where anybody does, and a cloaked teammate is hidden like any other player.

### Game master

Each room has a game master, and only it may add and remove the room's bots, change the room's settings, pause and resume a match room at the end of a match, and move players between teams (see Pause, Changing the settings and Teams under [Matches](#matches)). Implemented in [game_master.go](../../backend/pkg/server/game_master.go).

- **Game master**: the player of a room who may manage its bots, change its [settings](#matches), pause a match at its end and move players between [teams](#matches). Not the owner of a room, which is the pod that holds it (see [Several Pods](#several-pods)), nor its creator, the client that the limit of open rooms counts (see [Client Limits](#client-limits)).
- **Candidate**: a player with an open connection that is no spectator and no [bot player](#http-api).

The server keeps no other role for players. A closed browser tab sends no exit, so its player stays in the room without a connection, and the role also passes on after a time without one:

- The player who created the room is its game master from the start.
- The role passes to a random candidate when the game master exits (`RemovePlayer`), or has had no connection for 30 s (`GameMasterTimeout`). A creator that has not connected yet counts as without a connection from its join on. `runGameMasterChecks()` looks once a second, so the role passes 30 to 31 s after the loss.
- Without a candidate, a game master that is still in the room keeps the role. After 30 s without a connection, the next candidate to connect gets it, which may be the same player.
- If the game master exits and there is no candidate, the room has none. The next candidate to connect gets the role.
- A player that lost the role and comes back is an ordinary player. A player that rejoins within 30 s keeps it.
- Choosing and setting the role is one step, under `LockObject`, in the same hold that removes a player that exits. So two exits at the same moment leave exactly one game master, who is in the room.
- The role ends with the room. A reset of the room and a new match do not change it.
- A role that passes, or a game master that has had no connection for 30 s, ends a [pause](#matches) that it holds, and the next match starts.
- Every full update names the game master (`gameMasterId`, see [WebSocket Protocol](#websocket-protocol)), and a change of the role sends one at once.
- The room learns who has a connection from the server: after each change to `connectionsByRoom`, and under `serverLock`, the server hands it the set of players with a connection (`syncConnectedPlayersLocked()`), so the two never disagree, also when a connection moves to another player. It reads the wall clock for this, which tests replace (`withWallClock()`).

### Event System

Subscription-based event model with priority queue processing.

| Item | Location |
|------|----------|
| `GameEventManager` struct | [event_manager.go](../../backend/pkg/server/event_manager.go) |
| `Handle()` (event dispatch) | [event_manager.go](../../backend/pkg/server/event_manager.go) |
| `Subscribe()` | [event_manager.go](../../backend/pkg/server/event_manager.go) |
| Event types | [game_event.go](../../backend/pkg/server/game_objects/game_event.go) |
| `GameEvent` struct | [game_event.go](../../backend/pkg/server/game_objects/game_event.go) |

**Event types:**
| Event | Purpose |
|-------|---------|
| `game_tick` | Physics simulation step (fired by room tick loop) |
| `player_key_input` | Key press/release: W, A, S, D or SPACE |
| `player_keys_released` | Release of every key a player holds, when its connection closes or it rejoins |
| `player_click_input` | Mouse click for shooting and catching |
| `player_direction` | Aim direction update |
| `collision` | Object collision detected |
| `object_created` / `object_destroyed` | Lifecycle events. An arrow that lay on a [crumbling platform](#crumbling-platform) as it went is destroyed with one too |
| `player_died` | Player death (triggers respawn, stats update). `cause` is `lava` for one in the [lava](#matches), `spikes` for one in [spikes](#jump-pad-and-spikes), and left out for any other |
| `explosion` | A bomb arrow, a mine or a hot potato exploded. `x` and `y` are the centre of the blast and `radius` its reach in px (see [Item](#item)) |
| `shield_popped` | A player's shield saved it from a death and is gone. `objectID` is the player; `x` and `y` are where it was (see [Item](#item)) |
| `swap` | A swap arrow traded the places of its shooter and the player it hit. `x1` and `y1` are where the shooter was, `x2` and `y2` where the other player was (see [Item](#item)) |
| `blink` | A blink arrow teleported its shooter. `x1` and `y1` are where the shooter was, `x2` and `y2` where it is now (see [Item](#item)) |
| `arrow_caught` | A player caught another player's arrow. `objectID` is the player; `x` and `y` are where the arrow touched it |
| `jump_pad_used` | A [jump pad](#jump-pad-and-spikes) threw a player up, one event per throw. `objectID` is the player; `x` and `y` are the top left corner of the pad's cell, not where the player is |

**Crumbling platforms after a tick:** once every object has handled a `game_tick`, `GameRoom.Handle()` first calls `ResolveCrumbles`, with the room's sim clock. It sets off each [crumbling platform](#crumbling-platform) that a living player rests on, lets go those whose time has come, with an `object_destroyed` event for each arrow that lay on one, and brings back those whose place is free once their time is up, in the order of the map. The changed platforms go out in the update of the tick. It runs before every other check, so they see the ground as it is now and none of the arrows that went.

**Black holes after a tick:** `ResolveBlackHoles` runs next. It opens the [black holes](#item) of the black hole arrows that have landed, moves the players and the loose arrows they pull, and closes those whose time is up. It raises no events: the changed objects go out in the update. It runs before the checks below, so they see the players where the pull put them.

**Jump pads after a tick:** `ResolveJumpPads` runs right after the black holes, so a pull onto a [jump pad](#jump-pad-and-spikes) counts. It throws up each living player that touches a pad and does not move up, in the order they joined, and adds a `jump_pad_used` event for each throw. A player is thrown by one pad per tick.

**Stomps after a tick:** objects handle a tick one after another, in the order they subscribed, so a check inside a player's own handler would compare a player that has moved with one that has not. So the room checks players against each other itself: after the jump pads, `GameRoom.Handle()` calls `ResolveStomps`. It finds every stomp first, then kills the victims in the order they joined, except those that a [shield](#item) saves, then bounces the stompers that did not die themselves. The `player_died`, `shield_popped` and `object_created` events it returns join those of the tick, so stats and updates treat a stomp like any other kill. [Player](#player) has the rule.

**Blasts after a tick:** `ResolveBlasts` runs next, for the same reason: whether a bomb arrow lands, hits or is caught depends on the arrow and on every player, and they handle the tick one after another. It sets off each bomb arrow that landed or hit a player and each mine that a player is near, in the order the arrows entered the room, and kills the living players in reach that no [shield](#item) saves. Its `explosion`, `player_died`, `shield_popped` and `object_created` events join those of the tick too. [Item](#item) has the rule.

**Hot potatoes after a tick:** `ResolveHotPotatoes` runs after the stomps and blasts, so that nobody who died in the tick is given a [hot potato](#item), and the potato of a holder who died is gone. It first sets off those whose fuse has burnt down, in the order their holders joined, with the same events as any blast. Then each other holder that touches a player passes its potato on, which raises no event: the `fx` of the two go out in the update.

**Spikes after a tick:** `ResolveSpikes` runs after the stomps, blasts and hot potatoes, like the lava, so that a player who dies in one of those gives its killer the kill. It kills the living players that touch [spikes](#jump-pad-and-spikes), in the order they joined, except those that a [shield](#item) saves, with the same events as a stomp, before the lava.

**Lava after a tick:** in a match with [sudden death](#matches), once the lava has begun to rise, `ResolveLava` runs after the stomps, blasts and hot potatoes, so that a player who dies in one of those gives its killer the kill. It kills the players that the lava has reached, in the order they joined, except those that a [shield](#item) saves, with the same events as a stomp. The player notes when it wraps across the lower edge (`fellOutAt`), and `ResolveLava` uses that up.

**Shakes after a tick:** `ResolveShakes` runs after the stomps, blasts, hot potatoes and lava, so it throws up only the living, and before the swaps and blinks, so it finds the players where they were when the giant landed. A [giant](#item) notes a hard landing as it moves, also one between two ticks, and the next `ResolveShakes` finds every one before it throws anybody. It raises no events: the changed players go out in the update.

**Swaps after a tick:** `ResolveSwaps` runs after the stomps, blasts, hot potatoes, lava and shakes, when everyone who dies in the tick is dead. A player that a swap arrow hits only notes it on the arrow, so every other check of the tick sees the players where they moved to. `ResolveSwaps` then trades the places, in the order the arrows entered the room, and adds a `swap` event for each. [Item](#item) has the rule.

**Blinks after a tick:** `ResolveBlinks` runs after the swaps, so it too moves nobody who died in the tick, and the next stomp check skips the shooter it moved. It adds a `blink` event for each.

**Recalls after a tick:** `ResolveRecalls` runs after the blinks. It gives each [recall arrow](#item) that is back at its shooter to that player, or lays it there if the player has no room for it. Nobody who died in the tick gets one. It raises no events: the changed objects go out in the update, and the arrow's next tick removes a used one as after any pickup.

**Magnets after a tick:** `ResolveMagnets` runs last, so it pulls arrows to where their holders are once everything else has moved them, and sees the [magnets](#item) of those who died in the tick as ended. It raises no events: the moved arrows go out in the update, and a player picks one up in its own next tick.

**Counting kills:** `player_died` names the victim (`objectID`) and the killer (`killerID`). A shooter that dies in the blast of its own bomb arrow or mine, or by its own [bouncy arrow](#item), is both, and so is who dies in the blast of a [hot potato](#item) that counts for it: it gets a death and no kill. That death is a self-kill. The room counts self-kills in its player stats (`RecordSelfKill`) for the [awards](#matches) of a match, and sends them nowhere: the training step API and `/api/rooms/{id}/stats` do not have them. A death in the [lava](#matches) or in [spikes](#jump-pad-and-spikes) has an empty `killerID`, so it is no self-kill.

**Events sent to clients:** `GameEventManager` passes on only the event types in `isExternalEvent()`: `object_created`, `object_destroyed`, `player_died`, `arrow_caught`, `explosion`, `shield_popped`, `swap`, `blink`, `jump_pad_used` and `collision`.

### Object Management

| Item | Location |
|------|----------|
| `GameObjectManager` struct | [object_manager.go](../../backend/pkg/server/object_manager.go) |
| `HandleEvent()` (create/destroy) | [object_manager.go](../../backend/pkg/server/object_manager.go) |
| `ClearNonPlayerObjects()` | [object_manager.go](../../backend/pkg/server/object_manager.go) |

## Game Objects

### GameObject Interface

All game entities implement this interface.

| Item | Location |
|------|----------|
| `GameObject` interface | [base_game_object.go](../../backend/pkg/server/game_objects/base_game_object.go) |
| `BaseGameObject` struct | [base_game_object.go](../../backend/pkg/server/game_objects/base_game_object.go) |
| `GameObjectHandleEventResult` | [base_game_object.go](../../backend/pkg/server/game_objects/base_game_object.go) |

### Player

| Item | Location |
|------|----------|
| `PlayerGameObject` | [player_game_object.go](../../backend/pkg/server/game_objects/player_game_object.go) |
| Player constants | [constants.go](../../backend/pkg/server/constants/constants.go) |

**Properties:**
- Speed: 15 m/s (300 px/s) horizontal, 26.5 m/s (530 px/s) jump and fast-fall, 30 m/s (600 px/s) dash
- Gravity: 35 m/s² (`PlayerGravityMetersPerSec2`), stronger than an arrow's. A jump from flat ground rises about 200 px and lands about 1.5 s later
- Air moves: 2 (`PlayerMaxJumps`), each a jump or a dash, or 3 with [feather boots](#item)
- Starting arrows: 4 (max 4), also after each respawn, whatever the player had when it died
- Respawn time: 5s (0 in training with instant respawn)
- Respawn (for a match room see [Matches](#matches)): death records a respawn deadline on the room's sim clock (death time + respawn time); the player respawns on the first game tick at or after it. There is no timer: a dead player stays dead until a tick sees the deadline. A respawn time of 0 respawns the player within the tick that killed them. `Reset()` clears a pending deadline. The respawn location avoids living players and landed mines when the map has a free one (see [GameRoom](#gameroom), Spawn locations).
- Death: an arrow in flight shot by another player, or the player's own [bouncy arrow](#item) after its first bounce, kills on contact, unless the player catches it (see Catching below) or it is a swap arrow (see [Item](#item)), and so do a stomp (see Stomp below) and the blast of a bomb arrow, a mine or a hot potato (see [Item](#item)) and the [lava](#matches) of a match with sudden death, which cannot be caught. So do [spikes](#jump-pad-and-spikes). A [shield](#item) saves the player from any of them once. A player dies at most once per tick: the first arrow that touches it, in the order the arrows entered the room, gets the kill, and the player takes no further part in that tick, also when it respawned at once. Other arrows that touch it fly on.
- Bounding shape: Circle (radius `rad`, 20 px, or 40 px for a [giant](#item)), for arrows, stomps, pickups and blocks alike. Players pass through each other, except for a stomp
- **Harm**: one check says whether a player can harm another (`CanHarm()` in [teams.go](../../backend/pkg/server/game_objects/teams.go)): always, unless the two are [teammates](#matches). Arrows, stomps, blasts, mines and hot potatoes all ask it. An arrow of any kind flies through the shooter's teammates, which cannot catch it either. A teammate does not stomp. A blast spares the teammates of its killer, and a mine does not react to those of its shooter. A hot potato is not passed to a teammate. What can kill its own shooter, such as its blast or its bouncy arrow after a bounce, still does. Black holes, the landing of a giant and low gravity move everyone, teammates too, and spikes and the lava kill everyone. Without teams everybody can harm everybody else

**Moving:** the server tracks which of W, A, S and D each player holds, and nothing about other keys.
- **Steering**: A and D set `dx` to 15 m/s left or right, and releasing them sets it to 0. With both held the one pressed last wins, and releasing it gives the other one back. A repeated key-down of a held key sets `dx` again (a wall may have zeroed it) but does not make it the last pressed.
- **Air move**: a jump (W) or a dash (SPACE). A player has `PlayerMaxJumps` (2) of them until it next touches ground, or `FeatherBootsAirMoves` (3) while it wears [feather boots](#item). `jc` counts them. Touching ground resets it to 0 at once, also during a dash, so a dash along the ground followed by a jump leaves one. A stomp resets it too. A wall jump sets it to 1 (see below).
- **Dash**: a short burst at a fixed velocity with no gravity: 30 m/s for 0.15 s (`PlayerDashDurationSec`), so 90 px. SPACE starts one if the player has an air move left and no dash cooldown is active; otherwise the press is dropped. Its release does nothing.
  - The direction comes from the held keys: the winning one of A and D, plus W for up and S for down, scaled to unit length. When they give none, it is the player's aim (`dir`).
  - The **dash cooldown** lasts 0.5 s from the start of the dash (`PlayerDashCooldownSec`): `dcd` is its end.
  - A dash ends at its exact end time, or at once when surfaces have stopped the player on every axis the dash moves along.
  - **End rule**: the velocity becomes half the dash velocity, with 0 on an axis that a surface stopped. Then, unless the player is committed, `dx` follows the held A or D, or is 0 with neither.
  - During a dash, A, D and S only update the held keys. W beside a wall is a wall jump (see below); otherwise, with an air move left, it ends the dash by the end rule and then jumps. Aiming and shooting work as usual, and an arrow kills a dashing player like any other.
- **Committed**: `jc` has reached the player's air moves (`PlayerMaxJumps`, or `FeatherBootsAirMoves` with [feather boots](#item)), after a double jump as well as after a dash. The player cannot steer until it lands, makes a wall jump or loops through the room (see below): it keeps the `dx` it had when it committed, or the one its dash ended with, and A and D only update the held keys. Gravity and walls work as usual, so a player that meets a wall falls straight down. When ground ends the commitment, `dx` follows the held A or D, or is 0; during a dash the end rule does that instead.
  - **Loop**: a committed player that wraps across the top or bottom edge the same way as its last such wrap, with no landing (a stomp included), respawn or swap in between, has crossed the whole room. That ends the commitment as a wall jump does: `jc` becomes 1, which leaves one air move, or two with [feather boots](#item), and `dx` follows the held A or D, or is 0 (during a dash the end rule does that). Otherwise a player falling through a gap with nothing under it would loop through the room, unable to steer out. The first wrap of a fall, out of the room, does not end it, nor does a wrap back the other way, a blocked one or one across a side edge. Each later loop ends a new commitment again.
- **Wall jump**: W in the air, with a block within 4 px (`PlayerWallJumpReachPx`) of the player's left or right, kicks it off that wall instead of a plain jump. It needs no air move, so a committed player can do it, and it ends a dash at once, without the end rule. On the ground W is always a plain jump. The room's wrap lines are not walls.
  - `dy` becomes 26.5 m/s up and `dx` 15 m/s away from the wall, and `jc` becomes 1. That ends a commitment and leaves one air move, which commits the player again, or two with [feather boots](#item), of which only the last one does.
  - **Sides**: the side of the last kick does not count again until the player lands, on the ground or on another player. After a kick off a wall on its left, a player needs a wall on its right, so it can climb between two walls but not up one. With walls in reach on both sides, the one opposite the last kick counts; with no last kick the nearer one does, and the left one on a tie. At a wall that does not count, W is a plain jump, if an air move is left.
  - **No steering**: for 0.2 s after the kick (`PlayerWallJumpLockSec`), A and D only update the held keys, so a player that holds the key towards the wall still gets 60 px away. Then `dx` follows the held A or D, or is 0 with neither. A dash or a landing, a stomp included, ends the 0.2 s early. So does a jump, which commits the player at the `dx` it has. With [feather boots](#item) that jump leaves an air move, so `dx` then follows the held A or D, or is 0.
- **Fast-fall**: S in the air sets `dy` to at least 26.5 m/s down. It uses no air move and works while committed. On the ground it does nothing. The bots' control for it is called dive.
- **Pull**: an open [black hole](#item) moves a player by a velocity of its own, apart from `dx` and `dy`, so the keys neither set nor drop it. `ResolveBlackHoles` moves the player by it after each tick, stopping at blocks and wrapping at the room's edges as above, and the player's own move is unchanged. A wrap across the top or bottom edge on that move counts as the player's own for the Loop rule.
- **Releasing the keys**: a death, a respawn, `Reset()`, the close of the player's last connection and a rejoin release every held key. The last two also set `dx` to 0 if the player can steer. In a stepped room connections release nothing. Respawn and `Reset()` also clear `jc`, the dash and its cooldown, and the side and the 0.2 s of a wall jump.

**Stomp:** a kill by landing on another player from above. After each game tick the room looks at how every two players that lived through it moved relative to each other since the last check, as a straight line (`ResolveStomps` in [player_stomp.go](../../backend/pkg/server/game_objects/player_stomp.go)). The first moment at which they touch, when their centres are 40 px apart, decides, not where the tick ends, since two players can close 24 px in a tick.
- **Conditions**: B stomps A when, at that moment, B's centre is at least 28 px above A's (`PlayerStompMinHeightPx`, so within about 45° of straight up) and B moves down relative to A, and B itself moved down at 5 m/s or more since the last check (`PlayerStompMinFallMetersPerSec`). Every other contact does nothing. "Relative to A" compares their speeds and leaves some slack for two players that fall together (8 px/s at a 20 ms tick): 1 px/s because in a wall-clock room each player reads the clock on its own, plus half of what gravity, low gravity included, adds to the speed since the last check, because an input between ticks, or the end of the 0.2 s after a wall jump, splits that player's move into shorter steps, which cover a little more. The slack stays below 5 m/s, so a fall that fast onto a standing player stomps at any tick length.
- **Giants**: with a [giant](#item) the centres are as far apart as the two radii together, 60 px, or 80 px for two giants. The 28 px grow in the same measure, to 42 and 56 px, so the angle stays the same. To grow or to shrink is not to rise or to fall.
- **Excluded**: players that overlapped at the last check already, and a player that respawned, crossed the room's edge or was moved by a swap or a blink (see [Item](#item)) since then, which neither stomps nor is stomped in that check. Only the direct distance counts, not the one around the edge.
- **Death**: A dies as from an arrow, also while it dashes, is committed or has its catch window open, and B gets the kill. If two players stomp A at once it dies once, and the one that joined first gets the kill. A drops one arrow if it has any, out of its own count: an arrow that kills is used up and the dropped one replaces it, but a stomp uses up none.
- **Bounce**: B's `dy` becomes 20 m/s up (`PlayerStompBounceMetersPerSec`), which lifts it about 114 px. A player that stomps two others at once bounces once. One that died in the same tick does not bounce, also when it respawned at once; if a stomp killed it, its own stomp still counts.
- **Counts as a landing**: B's `jc` becomes 0, and the side of its last wall jump is forgotten. A commitment, or the 0.2 s without steering after a wall jump, ends, and `dx` follows the held A or D, or is 0. A dash ends by its end rule. In every other case `dx` stays.

**Shooting:** a left-click press starts a charge (`sht` true, `shts` the press time) if the player has an arrow and no shot cooldown is active; the release fires an arrow whose launch speed grows with the charge time (see [Arrow](#arrow)). All times are on the room's sim clock, in milliseconds.
- **Full charge**: a shot held for at least `ArrowMaxPowerTimeSec` (0.8 s). Holding longer adds no speed.
- **Over-charge**: the time a shot is held past full charge.
- **Break**: when over-charge reaches `ArrowOverchargeBreakSec` (1.0 s), so 1.8 s after the press, the first game tick at or after that time ends the charge: `sht` goes false, no arrow is created, and the arrow count is unchanged. The tick reports the state as changed, so clients see it in the next broadcast. A release that reaches the server before that tick fires an arrow at full charge.
- **Shot cooldown**: the time after a release or a break during which a left-click press is dropped, active while the sim clock reads earlier than `shcd`. A release that fires an arrow starts a cooldown of `ArrowShotCooldownSec` (0.5 s): `shcd` becomes the release time plus 500 ms, one cooldown also for the three arrows of a split shot. A release that fires nothing, with no arrow left, starts none. A break starts a cooldown of `ArrowBreakCooldownSec` (1.0 s): `shcd` becomes the break tick's time plus 1,000 ms. A new player and `Reset()` set `shcd` to the clock's reading, so no cooldown is active.
- **Cancel**: a right-click while shooting ends the charge with no arrow, no arrow loss and no cooldown. It does not also start a catch.
- **Death** ends a charge the same way: a shot held through death is gone, with no break or cooldown on respawn.

**Catching** ([player_catch.go](../../backend/pkg/server/game_objects/player_catch.go)): a right-click press while the player is alive and not shooting opens the catch window, unless one is open or a catch cooldown is active; then the press is dropped. The right button's release never does anything. Times are on the room's sim clock.
- **Catch window**: the 0.15 s (`PlayerCatchWindowSec`) after a right click in which the player catches an arrow that touches it. `cth` is true while it is open.
- **A catch**: on a tick inside the window, another player's flying arrow that touches the player is destroyed instead of killing it, from whatever direction it comes, and raises one `arrow_caught` event. The player gets the arrow if it has fewer than 4; at 4 the catch still saves it and the arrow is lost. One window can catch several arrows. The player's own arrows pass through it as always, except for a [bouncy arrow](#item) that has bounced, which it catches like any other.
- **Catch cooldown**: the time after a missed catch in which a new one cannot start. The press sets its end, `ccd`, to 0.75 s later (`PlayerCatchCooldownSec`), and a catch sets `ccd` to the time of the catch. So a window with a catch leaves no cooldown, and clicking without pause covers a fifth of the time.
- A left-click press that starts a shot ends the window, so an arrow then kills. The cooldown still applies.
- Catching works on the ground, in the air, while committed, during a dash and during a shot cooldown.
- A death and `Reset()` end the window and the cooldown, so neither outlives a respawn.

**State keys:** `x`, `y`, `dx`, `dy`, `dir`, `rad` (radius in px: 20, or 40 for a [giant](#item)), `h` (health), `dead`, `sht` (shooting), `shts` (shooting start time, sim ms), `shcd` (end of the current or last shot cooldown, sim ms, same unit as `shts`), `ac` (arrow count), `itm` (kind of the [arrow item](#item) the player holds, or empty), `jc` (jump count: the air moves used; touching ground or a stomp resets it to 0 and a wall jump sets it to 1), `dsh` (dashing, worked out at the time of the read), `dcd` (dash cooldown end, sim ms, same unit as `shcd`), `cth` (catch window open, worked out at the time of the read), `ccd` (catch cooldown end, sim ms, same unit as `shcd`), `fx` (the active [player items](#item): an object of kind to the sim ms at which it ends, same unit as `shcd`, or 0 without an end), `clk` (true in what the other players get of a player that a [cloak](#item) hides, and false in the true state, also of a cloaked player), `team` (the player's [team](#matches), 1 or 2, only in a match room or a stepped room with teams, also in what the others get of it while it is cloaked)

### Arrow

| Item | Location |
|------|----------|
| `ArrowGameObject` | [arrow_game_object.go](../../backend/pkg/server/game_objects/arrow_game_object.go) |
| Arrow constants | [constants.go](../../backend/pkg/server/constants/constants.go) |

**States:**
- Flying: Line-segment collision, affected by arrow gravity (20 m/s²). Each tick's move is checked against the blocks in steps of at most the arrow's length, so a long tick cannot carry it through a wall, and the arrow lands at the first step that touches one. A [ghost arrow](#item) passes through them for a while, and a [recall arrow](#item) on its way back does too. One that a [magnet](#item) dropped falls like any other but hits nobody, and a player with room that it touches picks it up. A tick that moves the arrow further than its length also hits another player anywhere along that move, even if the arrow has landed by the end of it, so a late tick cannot carry it past one
- Grounded (`ag=true`): Circle collision (10px radius), can be picked up unless it is a [mine](#item), a black hole arrow or a recall arrow that is about to fly back. It lies still, unless a black hole or a [magnet](#item) pulls it
- Destroyed (`d=true`): used up, too far outside the room, or lay too long (see Lifetime below). Removed from the game on its own next tick at the latest

**One use:** a player that picks up an arrow, catches it or is hit by it, also if a shield saves it, marks it destroyed at once, and a destroyed arrow touches nobody. So one arrow gives one pickup, one catch or one hit, also while it is still in the room.

**Launch speed:** the speed an arrow has when it is fired. It grows evenly with the charge time, from 15 m/s (300 px/s, `ArrowMinLaunchSpeedMetersPerSec`) for a shot released at the press time to 40 m/s (800 px/s, `ArrowMaxLaunchSpeedMetersPerSec`) at full charge, 0.8 s after the press. An arrow's velocity cap equals the fastest launch, so it never turns a shot off its aim; it only limits how fast an arrow falls. A shot aimed at the shooter's own position has no direction, so its arrow starts at rest. For the over-charge and the break, see [Player](#player).

**Lifetime:** a landed arrow that nobody takes vanishes 15 s of sim time after it landed (`ArrowLandedLifetimeSec`), with an `object_destroyed` event. An extra arrow of a [split shot](#item) has 10 s. A [mine](#item) has its own time, and 15 s more once it has become an ordinary arrow. The time goes on while a magnet or a black hole moves the arrow.

**Dropped arrow:** a player killed with arrows left drops one where it died. It is grounded and at rest from the start. So is the one that replaces an arrow that a [shield](#item) absorbed, or a swap arrow that hit. One that stands in for an extra arrow of a [split shot](#item) vanishes as that one would. One that stands in for a black hole arrow is a black hole arrow, which opens the hole there, and lies there also when the player that it hit had no arrows.

**Special arrow:** an arrow fired by a player that held an [arrow item](#item) has that item's kind as its `kind`. With `bomb` it is a **bomb arrow**, which explodes once, with `swap` a **swap arrow**, which trades places once, and with `bouncy` a **bouncy arrow**, which bounces before it lands. With `split` it is the middle arrow of a **split shot**, whose other two arrows have none. With `ghost` it is a **ghost arrow**, which passes through blocks. With `mine` it becomes a **mine** when it lands, and its `arm` is true while that mine is armed (see [Item](#item)). With `blink` it is a **blink arrow**, which teleports its shooter once. With `blackhole` it is a **black hole arrow**, which opens a **black hole** where it lands, and its `rch` is the hole's reach in px while that is open, and 0 otherwise and for every other arrow. With `recall` it is a **recall arrow**, which flies back to its shooter after it landed. The `kind` of every other arrow, of a bomb arrow or a mine that has exploded, of a blink arrow that has hit or landed, of a mine whose time is up, of a black hole that has closed, of a swap, bouncy or split arrow that has landed, of a ghost arrow that has turned solid and of a recall arrow that has turned ordinary is empty.

### Item

| Item | Location |
|------|----------|
| `ItemKinds()`, the list of kinds | [item_kinds.go](../../backend/pkg/server/game_objects/item_kinds.go) |
| `ItemGameObject`, `takeItem()` | [item_game_object.go](../../backend/pkg/server/game_objects/item_game_object.go) |
| `ResolveBlasts()` | [bomb.go](../../backend/pkg/server/game_objects/bomb.go) |
| `absorbDeath()` | [player_shield.go](../../backend/pkg/server/game_objects/player_shield.go) |
| `startTimedEffect()`, `expireEffects()` | [player_effects.go](../../backend/pkg/server/game_objects/player_effects.go) |
| `wearBoots()`, `pulledDown()` | [player_boots.go](../../backend/pkg/server/game_objects/player_boots.go) |
| `ResolveMagnets()` | [magnet.go](../../backend/pkg/server/game_objects/magnet.go) |
| `CloakedState()`, `PlayerPositions()` | [cloak.go](../../backend/pkg/server/game_objects/cloak.go) |
| `grow()`, `expireGiant()`, `ResolveShakes()` | [giant.go](../../backend/pkg/server/game_objects/giant.go) |
| `ResolveHotPotatoes()` | [hot_potato.go](../../backend/pkg/server/game_objects/hot_potato.go) |
| `ResolveSwaps()` | [swap.go](../../backend/pkg/server/game_objects/swap.go) |
| `flyBouncy()` | [bouncy.go](../../backend/pkg/server/game_objects/bouncy.go) |
| `splitExtras()`, `expired()`, `replaceArrow()` | [split.go](../../backend/pkg/server/game_objects/split.go) |
| `updateMine()` | [mine.go](../../backend/pkg/server/game_objects/mine.go) |
| `flyBack()`, `ResolveRecalls()` | [recall.go](../../backend/pkg/server/game_objects/recall.go) |
| `flyGhost()` | [ghost.go](../../backend/pkg/server/game_objects/ghost.go) |
| `ResolveBlinks()` | [blink.go](../../backend/pkg/server/game_objects/blink.go) |
| `ResolveBlackHoles()`, `pullTowards()` | [black_hole.go](../../backend/pkg/server/game_objects/black_hole.go) |
| `RoomEffects`, `gravityPhases()` | [room_effects.go](../../backend/pkg/server/game_objects/room_effects.go) |
| Item constants | [constants.go](../../backend/pkg/server/constants/constants.go) |

- **Item**: an object (`item`) a player takes by touching it. Its **kind** says what it does. It does not move: `x`, `y`, `rad` (12 px, `ItemRadius`) and `kind` never change. [GameRoom](#gameroom) says when one appears. `ItemKinds()` lists every kind that can drop, with its type, a display name and a one-line description. A kind is in the list once it works.
- **Types**: the type of a kind says when it acts, and on what.
  - **Arrow item** (`arrow`): waits in the holder's one slot (`itm`) and changes the next arrow it fires, like the bomb.
  - **Player item** (`player`): acts on the player at once when taken. It does not use the slot. While it lasts it is in the player's `fx`, which death, `Reset()` and the start of a round clear.
  - **Room item** (`room`): acts on everyone at once when taken. It does not use the slot. While it lasts it is in the room's `RoomEffects`, which `Reset()` and the start of a round clear, and every update carries it (see `roomEffects` under [WebSocket Protocol](#websocket-protocol)).
- **Timed effect**: a player item with a time limit. Its end in `fx` is the sim time in ms at which it stops acting, and it is gone from `fx` from then on. Taking the same item again starts its time again. One that changes how the player moves splits the move of a tick at its end, so that it lasts exactly its time.
- **Taking**: a living player that touches an item on a tick takes it, and the item leaves the room. The kind of an arrow item becomes the player's `itm`. A player that holds one already leaves another arrow item there, but still takes player and room items. One that has a shield or a hot potato leaves another of the same there, but one that has feather boots, a magnet, a cloak or the giant item takes a new one. An item is marked destroyed as soon as it is taken, so one item goes to one player: of two that touch it in the same tick, the one that joined first.
- **Firing** moves an arrow item from the slot to the arrow: the arrow's `kind` is the item's, and `itm` becomes empty. The shot uses up one of the holder's arrows like any other. A cancelled or broken shot keeps the item. Death, `Reset()` and the start of a round lose it.
- **Catching** an arrow with a `kind` puts that kind into the catcher's slot, besides the arrow if it has room for it. A catcher that holds an arrow item already keeps its own, and the caught one is lost.
- **Bomb** (`bomb`): an arrow item. It makes the arrow a **bomb arrow**.
- **Shield** (`shield`): a player item without a time limit. It saves its holder from one death.
- **Swap arrow** (`swap`): an arrow item. It makes the arrow a **swap arrow**.
- **Bouncy arrow** (`bouncy`): an arrow item. It makes the arrow a **bouncy arrow**.
- **Sticky mine** (`mine`): an arrow item. It makes the arrow a **mine** where it lands.
- **Split arrow** (`split`): an arrow item. It makes the shot a **split shot** of three arrows.
- **Ghost arrow** (`ghost`): an arrow item. It makes the arrow a **ghost arrow**.
- **Blink arrow** (`blink`): an arrow item. It makes the arrow a **blink arrow**.
- **Black hole** (`blackhole`): an arrow item. It makes the arrow a **black hole arrow**.
- **Recall arrow** (`recall`): an arrow item. It makes the arrow a **recall arrow**.
- **Feather boots** (`boots`): a player item with a time limit of 8 s (`FeatherBootsDurationSec`). They give their holder one more air move and a slower fall.
- **Magnet** (`magnet`): a player item with a time limit of 5 s (`MagnetDurationSec`). It pulls the arrows on the ground to its holder.
- **Cloak** (`cloak`): a player item with a time limit of 6 s (`CloakDurationSec`). The server hides its holder from the other players.
- **Giant** (`giant`): a player item with a time limit of 8 s (`GiantDurationSec`). It makes its holder a **giant**.
- **Hot potato** (`hotpotato`): a player item with a time limit of 6 s (`HotPotatoFuseSec`), its fuse. It looks like a present, and kills its holder when the time is up, unless the holder passes it on.
- **Low gravity** (`lowgravity`): a room item. It gives everyone in the room **low gravity** for a while.

**Explosion:** a bomb arrow explodes once, when it lands on a block or hits a player that does not catch it.
- **Blast**: the kill zone of a bomb arrow, a mine or a [hot potato](#item), 80 px (`BombBlastRadiusPx`) around the arrow's `x`, `y` once it has landed, or around the centre of the player it hit or who holds the potato. It kills every living player whose centre is that close, through walls too, also one whose catch window is open, but not a teammate of the player the kills count for (see Harm under [Player](#player)). Only the direct distance counts, not the one around the room's edge.
- **Kills** count for the shooter, also when it is dead already. The shooter is not spared, but gets no kill for itself.
- **Arrows**: a victim of the blast drops one arrow if it has any, out of its own count, as after a stomp. The player that the arrow itself hit drops one as from any arrow. A landed bomb arrow then lies there as an ordinary arrow (`kind` empty), so a blast costs the room no arrow. Nobody can pick it up before it has exploded.
- **Caught**: a bomb arrow that is caught does not explode. The catcher gets the bomb if its slot is empty (see Catching above).
- **Left the room**: a bomb arrow that leaves the room without landing is destroyed without a blast.
- **Late tick**: an arrow that flew further than its length in its last tick can have passed a player that handled that tick before it. That player finds out one tick later (see [Arrow](#arrow)), so the bomb waits for that tick before it explodes where it landed.

**Absorbed death:** what would kill a player that has a shield pops the shield instead, whatever it is: an arrow, a stomp, the [lava](#matches), [spikes](#jump-pad-and-spikes) or a blast, its own included. The shield leaves `fx`, a `shield_popped` event says so, and the player carries on where it is, with its arrows, its shot and its movement as they were. It is no death and no kill, and no stomp kill either.
- **Arrow**: the arrow that hit is used up as by a kill, and an ordinary one lies there instead, so the room loses no arrow. It does not come out of the player's own count. A bomb arrow explodes as on any hit.
- **Stomp**: the stomper bounces as after a kill. A player that its shield saved from a stomp also bounces off one that it stomped itself at that moment.
- **Grace**: for 0.5 s after the pop (`PlayerShieldGraceSec`), on the room's sim clock, the player cannot die. Hits in that time are absorbed in the same way, with no pop, and do not use up a new shield. Without it the blast of a bomb arrow would kill the player that just absorbed its hit, in the same tick.
- **Catching** goes first: an arrow caught in an open catch window does not use up the shield.
- `Reset()` and the start of a round take the shield away without a pop, and end the grace. A player far behind in a match then starts the round with a new one (see [Matches](#matches)).

**Feather boots:** for 8 s of sim time from the tick that took them, the player moves by other rules.
- **Air moves**: it has 3 (`FeatherBootsAirMoves`) instead of 2, so it is committed only once `jc` is 3. A wall jump, and a loop through the room, still set `jc` to 1, which leaves it two.
- **Fall**: while it moves down, 60% of its gravity (`FeatherBootsFallGravityRatio`) speeds it up. While it moves up all of it acts, so a jump is as high as before, and a fast-fall starts as fast.
- **Taken while committed**: a player that had used 2 air moves has one left again, so it can steer, and `dx` follows the held A or D, or is 0. During a dash the end rule does that.
- **The end in the air**: a player that has used 2 or more air moves is committed from then on, with the `dx` it has, until a landing, a wall jump or a loop ends that as usual. With fewer it has the rest of its 2.
- A death, `Reset()` and the start of a round end them.

**Magnet:** for 5 s of sim time from the tick that took it, every loose arrow in the room flies to the holder.
- **Arrows**: a loose arrow is a landed one with no `kind`, anywhere in the room. Mines, black hole arrows, recall arrows that wait to fly back, bomb arrows that have not exploded and arrows in flight do not move.
- **Way**: it moves at 15 m/s (300 px/s, `MagnetArrowSpeedMetersPerSec`) straight towards where the holder is, through blocks, and turns on each tick to follow the holder. The way is the direct one, also when the one around the room's edge is shorter. It stays a landed arrow (`ag` true), so it hurts nobody.
- **Pickup**: it stops at the first player with room for an arrow that it touches, the holder or another one, also on a late tick. That player picks it up in its next tick, like any landed arrow. It passes players that have four already.
- **Full**: a holder that has four arrows (`PlayerMaxArrows`) pulls nothing, and the arrows on their way wait where they are.
- **Two magnets**: an arrow goes to the nearest holder that has room.
- **End**: after its time, also within a late tick, or when the holder dies or leaves the room. Once no magnet acts in the room any more, the arrows on their way drop: each falls under the arrows' gravity until it lands on a block. One inside a block first goes back to the last place on its way that was in none. A falling arrow hits nobody, and a player with room that it touches picks it up, its shooter too. So it is not lost where the room is open from top to bottom and it falls without end. It still vanishes 15 s after it first landed (10 s for an extra arrow of a split shot), also while it falls.
- `Reset()` and the start of a round end it, and remove the arrows as usual.

**Cloak:** for 6 s of sim time from the tick that took it, the other players do not get where its holder is, or what it does. The server leaves that out of what it sends to a player's own connection and token, so a changed client shows no more. That does not cover a second connection as a spectator (see below).
- **Shimmer**: the place that the others get. It is where the holder was at the end of the tick that took the cloak, and from then on it is renewed once a second (`CloakShimmerIntervalSec`), at the end of a tick.
- **Hidden state**: what the others get in place of the holder's state (`CloakedState()`). It has every key, so that clients and bots can read it. `clk` is true, `x` and `y` are the last shimmer, `rad` is the radius that the holder had there, and `llut` is its time, so a new `llut` means a new shimmer. `dx`, `dy`, `jc`, `shts`, `shcd`, `dcd` and `ccd` are 0, `sht`, `dsh` and `cth` are false, and `dir` points straight up. The name, the arrow count, the held item and `fx` stay true.
- **Who gets what**: the holder and spectators get the true state, and every other player the hidden one. Of two cloaked players each gets its own true state and the other's hidden one. A spectator could tell a player where the holder is, and a changed client can join as one by itself, with the room code and password that every player has. That is accepted.
- **Ways out**: updates for events, full updates and `GET /api/rooms/{id}/state` all do this. An update holds the true states, and the hidden ones of the cloaked players in `Cloaked`, read in the same hold of the simulation lock. `GameUpdate.For(playerID)` makes what one player may see of it. `sendGameUpdate` marshals an update once while nobody is cloaked, and otherwise once for the players without a cloak, once for each with one, and once for spectators. A [training step](#training-step-api) result goes to the room's client, which plays every seat, so it carries the true states in `objectStates` and the hidden ones beside them in `cloaked`, as an update holds them, read in the same hold of the simulation lock. Only the token of the player who created a stepped room may step it, so a player that joins one cannot read the true states that way.
- **Events**: the others do not get the holder's `collision`, `arrow_caught` and `jump_pad_used` events, which only tell what it does: `tellsActionOf()` in [api_types.go](../../backend/pkg/server/types/api_types.go) says which are left out. Its positions in `shield_popped`, `swap` and `blink` events are its last shimmer for them. `PlayerPositions()` says which those are. A new event with the position of a player must be listed there, and one that only tells what a player does in both.
- **The end**: firing an arrow ends it, and the update of that shot has the true state for everybody. Drawing, cancelling and a broken shot do not. A death, `Reset()` and the start of a round end it too.
- **Still shows**: arrows and items are not hidden, so these tell where the holder is or was, or that it did something. A hit kills as usual.
  - An arrow or item that it takes vanishes, and so does an arrow that it catches, which also raises its arrow count. An arrow that hits it stops there, and after a swap or a popped shield an arrow lies where it was.
  - A swap puts the holder where the other player was, and that player where the holder was, and both places are visible. A blink arrow that it shot before it took the cloak ends where the holder then is, or close to it.
  - A [recall arrow](#item) that comes back flies straight at it and stops 40 px short of it. If the holder has no room for the arrow, it then lies where the holder is.
  - A [crumbling platform](#crumbling-platform) that it stands on is set off, shakes and goes, like one under any player. Accepted, like the arrows that a magnet pulls.
  - A hard landing of a holder that is a [giant](#item) too throws up the players near it.
  - The arrows on the ground that a [magnet](#item) pulls fly straight at its holder, and stop where they touch it.
  - A hot potato explodes where its holder is, also if a shield saves the holder. Who holds it is in `fx`, so a pass tells that the two touched.
  - A room sends an update at once for each input, so the others can tell when the holder gave one, but not which.

**Giant:** for 8 s of sim time from the tick that took the item, the player is twice as big: its radius `rad` is 40 px (`GiantRadiusPx`) instead of 20 px, for arrows, stomps, pickups and blocks alike.
- **Growing**: from its feet up, at the end of its tick, if it overlaps no block there and is not past the room's wrap line. It is never pushed aside to make room: where it does not fit, as under a ceiling lower than 80 px or beside a wall, it stays small and tries again on each tick, and the time runs on.
- **Blocks** stop it as they stop any player, so it cannot enter gaps narrower than 80 px. One that stands over a gap that its two corners are too close for stands on them as on ground. That matters for a gap of three blocks, whose corners are each too steep to stand on.
- **Shake**: when a giant that has grown lands on the ground and came down at 10 m/s or more (`GiantShakeMinFallMetersPerSec`), by a fall, a fast-fall or a dash, every other living player that stands on the ground with its centre within 160 px (`GiantShakeReachPx`) of the giant's is thrown up: its `dy` becomes 12 m/s up (`GiantThrowSpeedMetersPerSec`). The speed is the one it had before the gravity of that tick. Being thrown costs no air move, the player can steer, and a dash ends by its end rule. It kills nobody. Only the direct distance counts, not the one around the room's edge. Two giants that land together throw each other. A giant that was thrown up shakes nothing when it lands from that, or two giants would throw each other in turn until their time ends; after a jump, a dash, a fast-fall or a stomp on the way the fall is its own again, and it shakes. A stomp is no landing on the ground, so it shakes nothing.
- **Kills and dies** like everyone: by stomp (see [Player](#player), Stomp, for the height), arrow and blast. An arrow in flight hits it also when it lies wholly inside its circle.
- **End**: after its time, at that exact moment of a move (but at the end of a dash's part of a tick), it shrinks towards its feet, which always fits. A death, `Reset()` and the start of a round end it too.
- **Swap**: the two players trade the places of their feet. A giant that does not fit where the other one was is small there until it does.
- **Blink**: a giant goes to the nearest place on the arrow's way where a giant fits.

**Hot potato:** whoever takes it holds it, and 6 s of sim time later (`HotPotatoFuseSec`) it explodes at whoever holds it then.
- **Touch**: a holder that touches another living player at the end of a tick passes the potato on to it. They touch if their circles overlap: if their centres are less than 40 px apart, or 60 px if one of the two is a [giant](#item), or 80 px if both are. It is gone from the `fx` of the one and in that of the other, with the same end, as the fuse burns on. Of several players that it touches the one whose circle is nearest gets it. A potato moves at most once per tick.
- **Not back at once**: nobody can give a potato to a player that has passed one on in the last 0.5 s (`HotPotatoReturnDelaySec`). Two that stay in touch after that give it back and forth every 0.5 s, and among three it stays with the last one until the first can have it again.
- **Not to** a player that holds one already, that has died in the tick, or that is a teammate of the holder. [Stomps](#player) count first, so a holder that stomps a player to death keeps its potato. If a shield saves the stomped player, the touch passes it on. The shake of a giant that lands comes after the pass, so whoever it gave the potato to is thrown up with it.
- **The end**: the blast is that of a bomb arrow (see Explosion above), around the holder, who dies in it. In the tick that the fuse ends the potato explodes and is not passed on.
- **Kills** count for the player who last passed it on, also if it is dead or has left the room. If nobody did they count for the holder. Nobody gets a kill for its own death, so the passer gets none for itself if it is still in reach.
- **Shield**: a [shield](#item) saves the holder, and so does its grace. The blast still happens, and the potato is gone.
- **No blast**: if the holder dies before the end, also in the tick that the fuse ends, or leaves the room, the potato is gone with it. `Reset()` and the start of a round remove it too.

**Swap:** a swap arrow that hits a player that does not catch it trades the places of that player, the **target**, and the shooter. The hit kills nobody.
- **Keeps**: each player keeps its own velocity, held keys, air moves, dash and shot. Only the positions change (and for a [giant](#item) sometimes its size).
- **No stomp**: a swap is not a fall, so the next stomp check skips both players, as after a room wrap.
- **No swap**: if the shooter or the target is dead at the end of the tick, also from a stomp, a blast or another arrow of the same tick, or if the shooter has left the room, nobody moves.
- **Arrow**: the hit uses up the swap arrow, and an ordinary one lies where the target was, also when nobody moves, so a swap costs the room no arrow. One that lands on a block becomes an ordinary arrow there. After a late tick it waits like a bomb (see Explosion above).
- **Shield**: a swap is no death, so a [shield](#item) neither stops it nor pops. Each player keeps its own, and one that its shield saved earlier in the tick still swaps.
- **Caught**: the catcher gets the swap arrow item if its slot is empty (see Catching above), and nobody moves.
- **Several in one tick** are applied one after another. Two players that hit each other at once end up where they were.

**Bounce:** a bouncy arrow bounces off the first three blocks it touches (`BouncyArrowBounces`), and the fourth contact lands it.
- **At a bounce** its velocity is mirrored on the side of the block it hit, and it keeps 90% of its speed (`BouncyArrowSpeedRatio`). Its tail moves to the place its tip touched, so it points away from the block, and it flies on for the rest of the tick. One tick can have several bounces, as in a corner. At the end of a tick no part of a flying one is in a block.
- **Which side** it hits is where its line first enters a block. A side that lies against another block does not count, so it does not bounce off the joint between two blocks of one floor.
- **Its shooter** is safe until the first bounce, as from any arrow of its own. From then on the arrow kills the shooter too, which gets a death and no kill for it, and which can catch it. On a late tick only the part of the way after the first bounce counts for the shooter.
- **State**: `bnc` is the number of bounces so far. It is missing before the first one, and on every other arrow.
- **Landed** it is an ordinary arrow: `kind` is empty, and anybody can pick it up. Its state keeps a `dir`, unlike that of other landed arrows, since it can have bounced in the tick it landed. After a late tick it keeps its `kind` for one more tick, for the same reason as a bomb arrow waits.
- **Caught**: the catcher gets the item, with all three bounces, if its slot is empty (see Catching above).

**Mine:** an arrow with the kind `mine` becomes a mine when it lands on a block. One that hits a player kills it like an ordinary arrow and leaves no mine, and one that is caught gives the catcher the item. `ResolveBlasts` checks the mines after every tick.
- **Arming**: a mine ignores players for 1 s (`MineArmTimeSec`) after it landed. Then it is armed, and its `arm` is true.
- **Going off**: an armed mine explodes at the first check that finds the centre of a living player within 50 px (`MineTriggerRadiusPx`) of its `x`, `y`, its shooter included, also one that was there before it armed. A teammate of its shooter does not set it off. The blast is that of a bomb arrow, with the same reach and kill credit. It does not set off other mines.
- **Pickup**: nobody can pick up a mine.
- **Spawning**: a landed mine occupies a spawn location near it, as a living player does, so players spawn there only if no location is free (see [GameRoom](#gameroom), Spawn locations).
- **End**: a mine that exploded is an ordinary landed arrow (`kind` empty, `arm` false), and so is one that nobody set off within 30 s (`MineLifetimeSec`) of its landing. Either then lies for another 15 s (`ArrowLandedLifetimeSec`). `Reset()` and the start of a round remove mines with all other arrows.
**Split shot:** a player that holds a split arrow fires three arrows at once, for one arrow of its own.
- **Where they fly**: the middle one where the player aimed, and one 12 degrees to each side (`SplitArrowAngleDeg`), all from the same place at the same speed. Each is an arrow of its own: it hits, is caught, lands and is picked up like any other. A player that several of them touch in one tick dies once, and a [shield](#item) absorbs them all.
- **The item** is on the middle arrow only (`kind`), so only a catch of that one passes it on. Once it has landed it is an ordinary arrow, after a late tick one tick later.
- **The other two** vanish 10 s of sim time after they landed (`SplitArrowExtraLifetimeSec`) if nobody took them, sooner than other arrows (see Lifetime above). The arrow that takes the place of one that hit a player (see Dropped arrow above) vanishes in the same way.

**Ghost:** blocks do not stop a ghost arrow. It flies as any arrow otherwise: it wraps at the room's edges, hits and is caught like one, and spares its shooter.
- **Turning solid**: 2 s after the shot (`GhostArrowDurationSec`), on the room's sim clock, it turns into an ordinary arrow in flight (`kind` empty) at the first place on its way where it touches no block, neither crossing a side of one nor lying inside it. Until then it stays a ghost. Its way in a tick is checked in steps of at most its length, so on a late tick it can turn solid and land within that tick.
- **Caught** while a ghost, it gives the catcher the item if its slot is empty (see Catching above).

**Blink:** a blink arrow teleports its shooter to where it lands on a block, or to the player it hits.
- **Landing**: the shooter goes to the nearest place on the arrow's way where a player fits among the blocks. The server tries where the arrow lies, and then places back along the way it flew, 1 px apart (`BlinkArrowStepPx`), across room wraps too. It keeps the way of the last 500 ticks.
- **Fits**: a player fits at a place if pushing it out of the blocks there by at most its radius leaves it clear, and it goes to the pushed place. An arrow lies closer to a floor, wall or ceiling than that, so the shooter appears beside it, also after a level shot from a floor. Where no push fits, as in a gap lower than a player, it goes further back.
- **Hit**: the player that it hit dies as from any arrow, and the shooter goes to where that player was. A [shield](#item) that saves the player does not stop the teleport.
- **The shooter** stops there: its velocity is zero, and its dash and wall jump lock end. It keeps its air moves, the keys it holds, its shot and its catch window. A held A or D does not walk it on until pressed again, except that a committed shooter follows the keys it holds when it lands, as after any commitment. The next stomp check skips it, as after a room wrap. Other players can overlap it.
- **No teleport**: if the shooter has died since it shot the arrow, also if it has respawned, or has left the room, nobody moves. A swap arrow, unlike this, asks only whether its shooter is alive.
- **Arrow**: a landed one lies there as an ordinary arrow (`kind` empty). Nobody can pick it up before it has moved its shooter. After a late tick it waits like a bomb (see Explosion above). One that hit a player is used up as by any hit, and one that leaves the room without landing moves nobody.
- **Caught**: the catcher gets the blink arrow item if its slot is empty (see Catching above), and nobody moves.

**Black hole:** a black hole arrow opens a black hole where it lands on a block, after a late tick one tick later. One that hits a player kills it like an ordinary arrow, or a shield absorbs it, and the arrow that lies in its place (see Dropped arrow above) opens the hole there. One that is caught gives the catcher the item. `ResolveBlackHoles` runs the holes after every tick.
- **Open**: for 2 s (`BlackHoleLifetimeSec`) from the check that opens it. Its centre is the arrow's `x`, `y`, and its reach 200 px (`BlackHoleReachPx`), which `rch` tells clients. Only the direct distance counts, not the one around the room's edge.
- **Players**: each living player whose centre is in reach, its shooter included, is accelerated towards the centre: 7200 px/s² there (`BlackHolePullPxPerSec2`), falling evenly to 0 at the edge. The pull velocity loses 6 times itself per second (`BlackHolePullDragPerSec`), so it settles at a speed that falls towards the edge, and it is never above 600 px/s (`BlackHoleMaxPullPxPerSec`), a dash's speed. Where that speed is below the walking speed, beyond 150 px, a player can walk out against it. Several holes add up.
- **Blocks** stop a pulled player as they stop its own move, and on an axis that one stopped the pull velocity is 0.
- **Escape**: a dashing player is not pulled, and its pull velocity is lost. A dash away from the centre from the outer half of the reach (100 px out or more) moves 90 px, and the player then moves on at 300 px/s, with the end rule's half dash or the key it holds, against a pull that starts again from 0 where it is weak, so it gets out.
- **End of the pull**: a player out of reach of every open hole has no pull velocity, so a player that leaves the reach, or whose hole closes, keeps only its own velocity. Death, a respawn, `Reset()`, the start of a round, a swap and a blink drop it too.
- **Arrows**: a landed arrow with no `kind` whose `x`, `y` is in reach slides straight towards the centre at 300 px/s (`BlackHoleArrowSpeedPxPerSec`) and stops there. It stops before its `x`, `y` would enter a block. Arrows in flight, mines, bomb arrows that have not exploded, other holes and items do not move.
- **Harmless**: the hole kills nobody.
- **Pickup**: nobody can pick up a landed black hole arrow, open or not. Two kinds lie unopened for a tick: one that landed on a late tick, and the arrow left in place of one that hit a player, which the room adds after `ResolveBlackHoles` has run. Each opens on the next tick.
- **End**: when its time is up the hole closes, and its arrow lies there as an ordinary landed arrow (`kind` empty, `rch` 0). `Reset()` and the start of a round remove holes with all other arrows.

**Recall:** a recall arrow flies back to its shooter after it landed. On its way out it is like any arrow: one that hits a player kills it and is used up, and does not come back.
- **Waiting**: it lies where it landed for 0.5 s (`RecallArrowDelaySec`), with its `kind`, and nobody can pick it up, not even its shooter.
- **Return**: then it is an arrow in flight again (`ag` false). It flies at 25 m/s (500 px/s, `RecallArrowSpeedMetersPerSec`) straight towards where its shooter is, with no gravity, through blocks, and turns on each tick to follow the shooter. The way is the direct one, also when the one around the room's edge is shorter. On a late tick it leaves at its exact time, within that tick.
- **Kills**: on its way back it kills or is caught by any other player it touches, as on its way out, and that ends it. A kill is the shooter's.
- **Back**: once its tip touches the shooter it waits there for one tick, so that a player that it passed on a late tick is hit first (see Late tick above). Then the shooter has one arrow more, and the arrow is used up. If the shooter has four already (`PlayerMaxArrows`), the arrow lies where the shooter is, as an ordinary one. `ResolveRecalls` does both.
- **End of the return**: 3 s after it left (`RecallArrowReturnSec`), or as soon as its shooter has died, also if it has respawned, or has left the room. From then on the arrow flies on under gravity, and it turns into an ordinary arrow as a ghost arrow does whose time is up: at the first place on its way where it touches no block. Its shooter cannot take it out of the air any more.
- **No return**: if the shooter has died since it shot the arrow, or has left the room, before the arrow leaves, it is an ordinary arrow where it landed, at once.
- **Caught**: the catcher gets the recall arrow item if its slot is empty (see Catching above).

**Low gravity:** for 8 s of sim time from when its item is taken (`LowGravityDurationSec`), the gravity of every player and arrow in the room is 40% of the normal one (`LowGravityRatio`): 14 m/s² for players and 8 m/s² for arrows. Players in the air, arrows in flight, and players who join or respawn meanwhile all fall that way.
- **Mid-tick**: a move that passes the start or the end is split there, as at the end of a dash (see [Collision Detection](#collision-detection)): it goes by the velocity at the start of each part, with the gravity of that part. The same holds for bouncy arrows, and for the gravity in the slack of the stomp check (see [Player](#player), Stomp).
- **Feather boots** multiply with it: their holder is pulled with 24% of the normal gravity while it moves down, and 40% while it moves up.
- **Again**: taking another one while it lasts makes it last 8 s from then.
- **End**: it ends after its time, at a `Reset()`, and at the start of a round.
- **Bullets** keep no gravity.

### Block

| Item | Location |
|------|----------|
| `BlockGameObject` | [block_game_object.go](../../backend/pkg/server/game_objects/block_game_object.go) |

Static geometry from the map layout: each block is one axis-aligned rectangle merged from adjacent `B` cells, given as four corner points (top-left, top-right, bottom-right, bottom-left). Grid-based: 20px = 1 meter. Blocks never change. A [crumbling platform](#crumbling-platform) is solid like a block but an object of its own, which does.

- **Edge block**: a block that touches an edge of the canvas is drawn as its cells (`pts`), but is solid past each edge it touches, up to the wrap line 2 m (`RoomWrapDistancePx`) beyond it (`NewEdgeBlockGameObject`, built by `solidCorners`). Players and arrows can be up to there, out of sight, before they wrap, so a wall that ended at the edge could be got around: a player could get under a floor at the bottom or onto a roof at the top, and from there past a full-height side wall, where it would fall and wrap for ever beside it. Collisions use the solid shape (`GetBoundingShape`); clients and bots get `pts` only, so they draw and see the same map as before. A block that already reaches the wrap line, or starts past it, keeps its own shape.

### Jump pad and spikes

| Item | Location |
|------|----------|
| `TileGameObject`, `ResolveJumpPads()`, `ResolveSpikes()` | [tiles.go](../../backend/pkg/server/game_objects/tiles.go) |

- **Jump pad** (`jump_pad`): a cell of a map that throws up who touches it. A `J` in the layout.
- **Spikes** (`spikes`): a cell of a map that kills who touches it. An `S` in the layout.

Each such cell is one object of its own. Its state has the cell's top left corner, `x` and `y`, and its size, `w` and `h` (20 px). Neither is solid and neither is a block, so players, arrows and items pass through them, and an arrow lands on the block behind. They never change and handle no events, so like the blocks they go out in full updates only.

- **Throw**: a living player whose circle overlaps a pad's cell after a tick, and that does not move up (`dy` is not below 0), gets a velocity of 30 m/s up (`JumpPadSpeedMetersPerSec`, the velocity cap). It keeps its `dx`. That counts as a landing, as a stomp's bounce does: the player gets its air moves back and a dash ends. It rises about 257 px, against 200 px for a jump. A player that jumps through a pad from below is not changed, and one that falls back onto the pad is thrown again. Each throw raises one `jump_pad_used` event, which a [cloak](#item) hides from the others.
- **Spikes**: a living player whose circle overlaps the cell of spikes without 4 px on each side (`SpikesInsetPx`) after a tick dies, so that a player next to the cell, or whose circle ends where the cell begins, lives. Nobody gets a kill: `player_died` has an empty `killerID` and the `cause` `spikes`, and the [SIEM event](#siem-events) has the cause `other`. A [shield](#item) saves once; a player that stays in the spikes dies once its grace is over. As any death does, it leaves an arrow if the player had one.
- The checks run after a tick on the stored positions, so a walk, a fall, a dash and the pull of a black hole all count (see [Event System](#event-system)).
- **Off**: with `jump_pads` off in the room's [settings](#matches) a pad throws nobody up and raises no `jump_pad_used`, and with `spikes` off spikes kill nobody: `Handle()` does not call `ResolveJumpPads()` or `ResolveSpikes()`. The cells stay in the map and in full updates, and players, arrows and items pass through them as before.

### Crumbling platform

| Item | Location |
|------|----------|
| `CrumbleGameObject`, `ResolveCrumbles()` | [crumble.go](../../backend/pkg/server/game_objects/crumble.go) |

A crumbling platform (`crumble`) is an unbroken run of `C` cells in one row of a layout, at least 4 (`CrumbleMinCells`): a player is 2 cells wide and stands on the corners of a gap, so it never falls through a gap of 1 cell, and only from the middle of one of 2. Its state has the corner points `pts`, like a block, `gone` (bool), and `goesMs`, the sim time in ms, in the unit of `simTimeMs`, at which it goes, or 0 while nobody has set it off. It is solid like a block until it is gone, for players and arrows alike, and a wall to wall jump off.

- **Set off**: after a tick, a living player at rest on the ground whose contact with the platform is from above (see [Collision Detection](#collision-detection)) sets it off: `goesMs` is 0.5 s later (`CrumbleGoSec`). The time runs on if the player leaves, as by jumping off at once. A touch of its side, as at a wall jump, or from below does not set it off.
- **Gone**: at `goesMs` the whole platform is gone: not solid, so players fall and arrows fly through. Every arrow that lay on it goes with it, a mine, an open black hole and a recall arrow that waits to fly back too, with an `object_destroyed` event each, and nothing explodes. An arrow lies on it when it has landed and the arrow, from its place, the tail, to its point along the way it flew as it landed, touches the platform, so an arrow stuck in a block beside the platform stays. An arrow that did not land from a flight of its own, such as one that a dying player drops at its centre, a radius above the ground, or one that a black hole or a magnet has moved since, or a recall arrow that lies at the feet of a shooter with no room for it, lies on it when its place is inside the platform or within 20 px of it.
- **Back**: 5 s after it went (`CrumbleBackSec`) it is back, not set off, unless a living player overlaps its place; then it waits until none does, so that nobody ends up inside it.
- **Updates**: each change goes out with the update of its tick, like that of any other object, and full updates carry the current `gone` and `goesMs`.
- **Restart**: a reset and the start of a round put every platform of the map back (`restartPlayers`).
- **Off**: with `crumbling_platforms` off in the room's [settings](#matches) no platform is set off, so each stays solid, a block in all but its `objectType`. A platform that is set off or gone already still goes and comes back (`ResolveCrumbles()` with `setOff` false).
- **Map**: no spawn location of a shipped map is straight above one, so nobody loses the ground at the start of a round, which a test checks (`TestCreateMapFromFile_CrumblingPlatforms`).
- Its times are on the room's sim clock, so two rooms with the same seed and inputs change the same platforms at the same sim times.

### Bullet

| Item | Location |
|------|----------|
| `BulletGameObject` | [bullet_game_object.go](../../backend/pkg/server/game_objects/bullet_game_object.go) |
| Bullet constants | [constants.go](../../backend/pkg/server/constants/constants.go) |

Fast projectile with short lifetime (0.1s, 1024px range).

## HTTP API

Entry point: [main.go](../../backend/main.go) builds the server and calls `RegisterRoutes()` in [routes.go](../../backend/pkg/server/routes.go), which registers every route on a `ServeMux`. Every `/api/rooms/{id}/...` path goes to `routeRoomRequest()` in the same file, which picks the handler by the path's suffix.

Handlers: [http_handlers.go](../../backend/pkg/server/http_handlers.go), [bot_lists.go](../../backend/pkg/server/bot_lists.go) for the lists of bots and models, and [settings_handlers.go](../../backend/pkg/server/settings_handlers.go) for the settings, the pause, the resume and the moves between teams

| Endpoint | Method | Handler | Purpose |
|----------|--------|---------|---------|
| `/health` | GET | `HandleHealth` | Health check: `{status: "ok", timestamp}` |
| `/ws` | GET | `HandleWebSocket` | WebSocket upgrade |
| `/api/maps` | GET | `HandleGetMaps` | List available maps |
| `/api/items` | GET | `HandleGetItems` | List the kinds of items that can drop |
| `/api/botModels` | GET | `HandleGetBotModels` | List the models that neural network bots can play, from the Bot Service |
| `/api/createGame` | POST | `HandleCreateGame` | Create new room |
| `/api/joinGame` | POST | `HandleJoinGame` | Join existing room |
| `/api/rooms/{id}/state` | GET | `HandleGetRoomState` | Get current game state, as the player of the token may see it (see the cloak under [Item](#item)) |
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
| `/api/training/step` | POST | `HandleTrainingStep` | Step many stepped rooms in one request (only with `TRAINING_STEP_API_ENABLED=true`; see [Training Step API](#training-step-api)) |
| `/internal/rooms` | GET | `handlePeerRooms` | Tell a peer whether this pod holds a room: 204 or 404 (only with `BACKEND_PEERS_HOST`; see [Several Pods](#several-pods)) |

**Authentication:** Player token via `X-Player-Token` header or `Authorization: Bearer <token>`. Only `/api/rooms/{id}/state` and `/api/rooms/{id}/stats` also accept the query param `playerToken`, which they read first. `/api/training/step` takes a player token per room in its body instead.

**Stepped rooms:** `POST /api/createGame` accepts `stepped` (bool) and `seed` (optional int64). `seed` seeds the room's random source (spawn locations, and the places and kinds of items); without it the room seeds itself from real entropy. `stepped: true` requires `trainingMode: true` and a server started with `TRAINING_STEP_API_ENABLED=true` (400 otherwise), and at most 256 stepped rooms may exist at once (429 beyond that). A stepped room accepts simulation input only through `/api/training/step`, and only with the token of the player who created it: `/api/rooms/{id}/players/{pid}/action` and `/api/rooms/{id}/reset` return 409 for it, and WebSocket `Key`, `Click` and `ClientState` messages for it are dropped. `/api/joinGame`, `/state` and `/stats` work as for any room.

**Settings of a stepped room:** with `stepped: true`, `POST /api/createGame` also accepts `itemDrops`, `itemKinds` and `itemDropIntervalSec` (see Item drops below), with or without `seed`; `disabledFeatures` naming `jump_pads`, `spikes` and `crumbling_platforms` (the match-only ones still need `roundsToWin`, which a training room cannot have); `suddenDeath` without `roundsToWin`, with `lavaDelaySec` (optional integer, 0 to 60): how many seconds after each reset the lava begins to rise, 40 when it is left out (see Sudden death under [Matches](#matches)); and `teams` without `roundsToWin` (see Teams in a stepped room under [Stepped Rooms](#stepped-rooms)). `lavaDelaySec` below 0, above 60, without `suddenDeath` or without `stepped` gets 400. A server older than these settings answers them with 400 and its validation message.

**Room limit:** at most 50 rooms, not counting stepped ones, may exist at once (`MaxRooms`). `POST /api/createGame` returns 503 with the error "The server is full, try again later" beyond that, until the cleanup removes a room. A server started with `TRAINING_STEP_API_ENABLED=true` is marked for training and has no room limit, only the one of 256 stepped rooms.

**Client limits:** with the [client limits](#client-limits) on, `POST /api/createGame` and `POST /api/joinGame` return 429 with the error "Too many requests, try again later" to a client that is over its rate, and `Retry-After` says in how many seconds the next request is allowed. A script in a browser can read that header only from its own origin: in tunnel mode, where the API has another one, it sees just the status and the error. `POST /api/createGame` also returns 429 to a client with 10 open rooms, with the error "You have too many open games" and no `Retry-After`.

**Training options:** with `trainingMode`, `POST /api/createGame` also accepts `maxGameDurationSec` (0 to 3600, 0 for no limit) and `maxKills` (0 or more, 0 for no limit); a value outside those gets 400 (see [Training Mode](#training-mode)).

**Accelerated rooms:** a training room with a `tickMultiplier` above 1 costs about as much as that many rooms. `POST /api/createGame` returns 400 for one unless the server was started with `TRAINING_STEP_API_ENABLED=true`. A `tickMultiplier` that is not between 1 and 20 gets 400 either way, and without `trainingMode` it is ignored.

**Player limit:** a room holds at most 16 players and spectators together (`MaxRoomPlayers`). Bots count as players. A player that lost its connection stays in the room and keeps its place, so a rejoin works in a full room too. Only a bot player leaves with its connection. A bot that is removed (`DELETE /api/rooms/{id}/bots/{botId}`) exits the room and frees its place. `/api/joinGame` and `POST /api/rooms/{id}/bots` return 409 with the error "Room is full" for a full room, the first only if the password is right. The second checks before it asks the Bot Service. The room can fill up before the bot joins, and then the bot's own join gets the 409.

**Bot players:** a bot player is a player that joined with `isBot: true`. `POST /api/joinGame` accepts `isBot` (bool, default false), and together with `isSpectator` it gets 400. The bots of the Bot Service set it. Training clients do not, so to the server they are ordinary players. It is the caller's own word, but it only takes rights away, so a lie gains nothing:
- Only people keep a room alive. Nothing a bot player does is activity of its room: no message, join, connection or disconnection. Adding and removing a bot through the API is.
- A room whose only players are bot players is empty, so the next cleanup removes it. A spectator is a person.
- A bot player that loses its last connection leaves the room at once. It never rejoins.
- A bot joins over HTTP before it connects. The cleanup removes a bot player that has no connection 30 s after its join (`BOT_CONNECT_TIMEOUT`).

**Bot Service URL:** the server reaches the Bot Service at `BOT_SERVICE_URL`, or `http://localhost:8080` when it is unset (`getBotServiceURL()` in [http_handlers.go](../../backend/pkg/server/http_handlers.go)), for adding, listing and removing bots and for the list of models.

**Adding a bot:** `POST /api/rooms/{id}/bots` asks the Bot Service (see [bot.md](bot.md#bot-service-service)) for a bot and answers once the bot has joined or was refused, with `{success, botId}` or `{success: false, error}`:

| Case | Status |
|------|--------|
| The bot is in the room | 200 |
| The server refuses by itself: an invalid request, a wrong token, a player that is not the game master, an unknown or full room | 400, 401, 403, 404, 409 |
| The Bot Service refuses, because the bot's join was refused, a limit of the service is reached, the model is unknown, or joining took too long | The status, error and `Retry-After` of the Bot Service. Without an error text in its answer, the error is "Bot Service error (status N)" |
| The answer of the Bot Service is no JSON, or is no success though its status says so | 502 |
| The Bot Service cannot be reached, or does not answer within 10 s | 503, "Bot Service unavailable" |

**Listing bots:** `GET /api/rooms/{id}/bots`, with the token of any player or spectator of the room, returns `{success: true, bots: [{botId, playerName}]}`: the room's bots, in the order they were added. It asks the Bot Service's `GET /bots` with the room's code as `room_code`, and leaves out any bot of another room in the answer. Neither the room's code nor its password is in the response. A missing token gets 401 and a token of nobody in the room 403, each reported as denied access with the operation `list_bots`, an unknown room 404, and a Bot Service that cannot be reached 503 "Bot Service unavailable". An error status or an answer that is no list of bots gets 502.

**Removing a bot** removes only a bot of the room: `DELETE /api/rooms/{id}/bots/{botId}` sends the room's code to the Bot Service as `room_code`, which answers 404 for a bot of another room, and the response is 404 "Bot not found". The bot plays on.

**Models:** `GET /api/botModels` needs no token, as `GET /api/items`. It returns `{models: [{modelId, generation}]}` from the Bot Service's `GET /bots/models`, and nothing else of their metadata, and `{models: []}` without models. The pod answers from the Bot Service's last answer for 30 s (`botModelsCacheTTL`), so a public endpoint sends the Bot Service, which also runs the live bots, at most one request per 30 s and pod; the Bot Service loads its models only when it starts. Requests that come while one to the Bot Service runs wait for it and share its answer, and one whose client gives up stops waiting. A failure is not cached. A Bot Service that cannot be reached gets 503 `{error: "Bot Service unavailable"}`, an error status or an answer that is no list of models 502.

**Only the game master manages bots:** `POST /api/rooms/{id}/bots` and `DELETE /api/rooms/{id}/bots/{botId}` answer 403 with the error "Only the game master can do that" to the token of any other player or spectator of the room (see [Game master](#game-master)). The check comes after that of the token, which answers 403 "Player token is not authorized for this room" to a token of nobody in the room, and before any request to the Bot Service. With [several pods](#several-pods) the owner of the room decides, as for every request about a room.

**Rounds:** `POST /api/createGame` accepts `roundsToWin`: 0 or absent is free play, and 1 to 10 makes a match room (see [Matches](#matches)). Any other value gets 400, and so does one above 0 together with `trainingMode`. `/api/rooms/{id}/reset` returns 409 for a match room, also one that the game master has switched to matches, and one whose switch to free play waits for the next round. `mapRotation` (bool, default false) gives every round but the first a new map, and `mapType` is then the map of the first round (see Map rotation under [Matches](#matches)). `suddenDeath` (bool, default false) gives a match room sudden death. `teams` (bool, default false) makes two teams play (see Teams under [Matches](#matches)). Without `roundsToWin` any of the three gets 400, except `suddenDeath` and `teams` in a stepped room (see Settings of a stepped room above); `teams` without either gets 400 "teams requires roundsToWin or stepped", also with `trainingMode`. A change of settings still refuses `teams` without `roundsToWin`, as a stepped room has no settings to change.

**Joining a team:** `POST /api/joinGame` accepts `team` (optional, 1 or 2). In a stepped room with teams the player joins that team; without `team` it joins the smaller team, and team 1 when both have as many. Any other value gets 400 "team must be 1 or 2", and so does `team` with `isSpectator` (400 "team cannot be combined with isSpectator"), before the room is looked up. In any other room, after the password is checked, `team` gets 400 "team requires a stepped room with teams". A refused join adds nobody.

**Optional features:** `POST /api/createGame` accepts `disabledFeatures`, a list of the names of the [optional features](#matches) that are off, such as `["awards", "spikes"]`. Absent or empty, every one is on, features added later included. An unknown name (names are case-sensitive), a repeated one, `comeback_shields`, `item_vote` or `awards` without `roundsToWin`, and a non-empty list together with `trainingMode` in a room that is not stepped get 400, and no room is created. An empty list with `trainingMode` is the same as none.

**Player names** have at most 64 characters (`MaxPlayerNameLength`). `/api/createGame`, `/api/joinGame` and `POST /api/rooms/{id}/bots` return 400 for a longer one. The first two do so for an empty one too, while a bot without a name is called "Bot".

**Room names** are required, may not be only spaces, and have at most 64 characters (`MaxRoomNameLength`), as player names. `/api/createGame` returns 400 for an empty, blank or longer `roomName` and creates no room, and so does `PUT /api/rooms/{id}/settings`, which then changes nothing. The game master renames a running room with `roomName` in its settings (see Changing the settings under [Matches](#matches)).

**Item drops:** `POST /api/createGame` accepts `itemDrops` (bool, default false), which makes items appear during play (see [GameRoom](#gameroom), Item drops). Together with `trainingMode` or `seed` it is refused with 400, unless the room is stepped: whoever picked the seed could work out where the next item drops, and which. A stepped room takes no WebSocket input and only the step API advances it, on training servers only, so its seed tells nobody anything they could use in a game that people play. `itemKinds` (optional list of kinds, such as `["bomb"]`) limits the drops to those kinds; without it every kind drops, kinds added later included. An unknown or repeated kind, an empty list, and `itemKinds` without `itemDrops: true` get 400. `itemDropIntervalSec` (optional integer, 1 to 60) is the wait for the next item in seconds; 0 or absent is the default of 10. Any other value, and one above 0 without `itemDrops: true`, gets 400. `GET /api/items` returns every kind as `{items: [{kind, type, name, description}]}`, where `type` is `arrow`, `player` or `room` (see [Item](#item)).

**Settings, pause and resume:** `PUT /api/rooms/{id}/settings` takes the whole settings as its body, as `settings` in a full update writes them (see [WebSocket Protocol](#websocket-protocol)), so sending back those of the last full update unchanged is a valid request that changes nothing. `roomName` may be left out, which keeps the room's name. `roomName` renames the room at once in any phase, a round included. `mapType` (optional) chooses a new map, a one-off choice that is not one of the settings (see A new map under [Matches](#matches)). During the rounds of a match the rest of the change waits for the next round (see Changing the settings under [Matches](#matches)), so a change is never refused for the phase. `teams` may change in a match room, which starts a new match with the players split at random into two teams, or without teams (see Changing teams under [Matches](#matches)). `POST /api/rooms/{id}/pause` and `POST /api/rooms/{id}/resume` take no body. Each answers `{success: true}` or `{success: false, error}`, and checks in the order of `POST /api/rooms/{id}/bots`, before it reads the body:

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

The denied accesses have the operation `change_settings`, `pause` or `resume`. There is no rate limit: only the game master can make them, in its own room, and settings that are not changed send nothing. During a rolling deploy a newer client may send a feature name that the pod holding the room does not know yet, and gets 400 until the deploy ends. A pod that predates `roomName` ignores it and answers 200 without renaming the room.

**Moving a player to a team:** `PUT /api/rooms/{id}/players/{pid}/team` takes `{"team": 1}` or `{"team": 2}` and answers `{success: true}` or `{success: false, error}` (see Teams under [Matches](#matches)). It is HTTP rather than a WebSocket message, so a move gets the checks, statuses and denied accesses of the other endpoints of the game master. It checks the method (405; a CORS preflight answers 200 with `PUT, OPTIONS`), the path (400), and then in this order:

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
| A [stepped room](#stepped-rooms), with or without teams | 409 "Teams are fixed in a training room" |
| A room without teams, free play and training rooms that are not stepped included | 409 "This room has no teams" |
| During `playing` | 409 "Teams change only between rounds" |
| The last player of its team, in any phase but `waiting` | 409 "A team cannot be left empty" |

The checks from the player on are one hold of `simLock`, after the game master is checked again in it. The denied accesses have the operation `set_team`. An accepted move is activity of the room.

**Rooms on other pods:** with `BACKEND_PEERS_HOST` set, `/api/joinGame` and every `/api/rooms/{id}/...` endpoint return the answer of the pod that holds the room, whichever pod the request reached. They return 503 with the error "Game server unavailable" if that pod cannot be found or reached (see [Several Pods](#several-pods)).

**Request/Response types:** `CreateGameHTTPRequest`, `JoinGameHTTPRequest` and the other `...HTTPRequest`/`...Response` types in [http_handlers.go](../../backend/pkg/server/http_handlers.go), and `TrainingStepRequest`, `TrainingStepResponse` and `HealthCheckResponse` in [http_types.go](../../backend/pkg/server/http_types.go)

## WebSocket Protocol

Message handlers: [message_handlers.go](../../backend/pkg/server/message_handlers.go)

**Connection URL:** a client opens one connection per game and names its room in the URL, as `/ws?roomId=<roomId>`. The `RejoinGame` message that follows joins the connection to the room. With [several pods](#several-pods), `roomId` takes the connection to the pod that holds the room, and the upgrade is refused with 503 if that pod cannot be found or reached. A client that leaves `roomId` out stays on the pod it reached, which works only if that pod holds the room.

**Client -> Server:**
| Type | Handler | Purpose |
|------|---------|---------|
| `RejoinGame` | `handleRejoinGame` | Reconnect to room |
| `Key` | `handleKeyStatus` | Movement input: `W`, `A`, `S`, `D` or `SPACE`, in any case |
| `ClientState` | `handleClientState` | Aim direction (radians) |
| `Click` | `handlePlayerClick` | Mouse input for shooting and catching |
| `SwitchTeam` | `handleSwitchTeam` | Move the sender to the other team of a match room with teams, with an empty payload, outside the rounds, the pause included (see Teams under [Matches](#matches)) |
| `ItemVote` | `handleItemVote` | A dead player's vote on the kind of the next item, as `{"kind": "bomb"}` (see [GameRoom](#gameroom), Item vote) |
| `ExitGame` | `handleExitGame` | Leave room |

**Server -> Client:**
| Type | Purpose |
|------|---------|
| `GameState` | Object states + events + training info or match + room effects, numbered by `seq` and timed by `simTimeMs` |
| `Spectators` | Spectator list update |
| `ExitGameResponse` | Answer to `ExitGame`, `{success, error}`, sent after the player and its connection have been removed from the room |
| `RejoinGameResponse` | Reconnection confirmation, with the room and player info and `mapTheme`, the theme of the room's map at the time of the rejoin (see [Maps](#maps)); full updates carry it too |
| `ErrorMessage` | Error notification |

**Order of updates:** each update is sent on goroutines of its own, so a slow client does not hold up the others, and two updates can arrive in the wrong order. Every `GameState` message carries `seq`, an integer that grows with each update of its room, from 1. It is taken in the same hold of the simulation lock as the states the message carries (`eventUpdate` and `fullUpdate`), so of two updates the one whose states were read later has the higher `seq`. A client may miss numbers, such as those of updates throttled for spectators. The game client drops what a message says about an object when it has applied a newer message about it (see [frontend.md](frontend.md#order-of-updates)). bot2 drops a full update older than the last full one it applied, and otherwise ignores `seq` (see [bot.md](bot.md#game-client-client)).

**Sim time:** every `GameState` message carries `simTimeMs`, the room's sim clock (see [Extrapolation](#extrapolation)) in milliseconds, read in the same hold of the simulation lock as its states. The response of `/api/rooms/{id}/state` carries it too. It is the time base of the `shts`, `shcd`, `dcd`, `ccd` and `fx` values in player states, so a client that needs to know how long a shot has been held, or what is left of a cooldown, compares them with it and never with its own clock. Live bots do (see [bot.md](bot.md#bot-implementations-bots)). The game client uses it for the time left of a player item, of a room effect and of a countdown, and for the surface of the lava.

**Map theme:** every full update carries `mapTheme`, the theme of the map whose blocks it carries (see [Maps](#maps)), so that the theme changes with the blocks when a round starts on another map. Other updates leave it out.

**Settings:** every full update of a room that is not a training room carries `settings`, the room's [settings](#matches), written as a request to create the room would write them, so that sending them back to `POST /api/createGame` unchanged asks for the same room:

```json
{ "roomName": "Friday", "roundsToWin": 3, "mapRotation": false, "suddenDeath": true, "teams": true, "itemDrops": true, "itemKinds": ["bomb", "shield"], "itemDropIntervalSec": 0, "disabledFeatures": ["awards", "spikes"] }
```

`roomName`, `mapRotation`, `suddenDeath` and `itemDrops` are always there. `roomName` is the room's name now, which the game master may have changed since `RejoinGameResponse` sent it. `roundsToWin` is there only in a match room, and `teams` only in a match room with teams. `itemKinds` is there only when the room was limited to some kinds, not when it was created with every kind listed. `itemDropIntervalSec` is 0 for the default, and neither of those two is there when `itemDrops` is false. `disabledFeatures`, sorted, is there only when a feature is off. Other updates, and every update of a training room, leave `settings` out. The update holds a copy, so a change of the room's settings does not change an update already read.

**Pending settings:** while the game master's change waits for the next round (see Changing the settings under [Matches](#matches)), every full update also carries `pendingSettings`, written as `settings` with the room's name, which the change already gave the room, and with `mapType` when a map waits. It is left out while nothing waits, and other updates always leave it out. The full update of the tick that puts them in effect carries the new `settings` and no `pendingSettings`.

**Game master:** every full update carries `gameMasterId`, the ID of the room's [game master](#game-master), and leaves it out while the room has none. Other updates always leave it out. A change of the role sends a full update at once. It names a player, which every update does anyway, so it tells nothing about where a cloaked one is.

**Room effects:** every `GameState` message carries `roomEffects` while a [room item](#item) acts, full updates included, so a player who joins sees it at once. It maps each kind to the sim time in milliseconds, in the unit of `simTimeMs`, at which it ends, as `{"lowgravity": 9280}`. It is left out when none acts, so a message without it says that none does.

**Match state:** every `GameState` message of a match room carries `match`, and no other room's does. After a switch to free play (see Switching modes under [Matches](#matches)) the full update of the tick that ends the match, and every update after it, leave `match` out, so a client clears the score and everything else of the match on a full update without it:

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

`round` counts from 1, and is 0 while `waiting`. `phase` is one of the phases under [Matches](#matches), `paused` included. `winnerId` and `winnerName` name the winner of the round or match that is over, also after it left, also while `paused`, unless the game master changed the teams during the pause; they are empty in a draw and in the other phases. During `countdown`, and in no other phase, `match` also carries `countdownEndMs`, the sim time in milliseconds, in the unit of `simTimeMs`, at which the countdown ends. During `match_over` and `paused`, and in no other phase, `match` carries `awards`, the [awards](#matches) of the match in the order of their table, each with its `kind`, the `playerId` and `name` of the player that got it, and its `count`, as in `"awards": [ { "kind": "shots", "playerId": "<playerId>", "name": "Ann", "count": 12 } ]`. It is left out when there are none, and is the same until the phase ends, unless the game master changes the teams during `paused`, which drops it. A client ignores a `kind` it does not know, so new kinds can be added. `scores` lists the players in the room in join order. A change of the phase always sends an update, also in a tick that changed no object, as when everybody is dead. It is a full one, and carries the events of its tick.

**Teams:** in a match room with teams each entry of `scores` also has `team`, 1 or 2, and its `wins` are those of the team. When a team wins a round or the match, `match` has `winnerTeam`, the team, and `winnerId` and `winnerName` are empty. In a round or match that is over, all three are empty only in a draw. A player's state has `team` too (see [Player](#player)). A room without teams sends none of these fields.

**Lava:** while `playing` in a room with [sudden death](#matches), `match` also carries `lava`, as `{"startMs": 45000, "endMs": 65000, "fromY": 640, "toY": -40}`. Its surface moves evenly from `fromY` at `startMs` to `toY` at `endMs`. The times are sim times in the unit of `simTimeMs`, so a client works out where the surface is, and a room where nothing happens needs no updates for it. It is there from the start of the round, so a client can announce the lava. In any other phase, and without sudden death, it is left out.

**Item vote:** while `playing` with an open [item vote](#gameroom), `match` also carries `itemVote`, as `{"kinds": ["bomb", "shield", "swap"], "endMs": 21800}`: `kinds` are the candidates in the order the keys 1 to 3 pick them, and `endMs` is the sim time in milliseconds, in the unit of `simTimeMs`, at which the item is due. It is left out otherwise. Everyone gets it, though only dead players can vote; the game client shows it to them and to spectators. It tells three kinds and when the next item drops, not where, so a changed client that shows it to a living player gains little. An accepted `ItemVote` changes nothing an update shows, so it sends no update.

An update is written to a connection only while that connection is in the room. So after a `RejoinGameResponse` a client gets no update of the room it was in before, whose `seq` would be unrelated.

**Event processing flow:** `applyEvent()` and `eventUpdate()` in [message_handlers.go](../../backend/pkg/server/message_handlers.go)

## Several Pods

The backend can run as several pods behind one address, and a game can be joined and played through any of them. Implemented in [peers.go](../../backend/pkg/server/peers.go).

- **Owner**: the backend pod whose memory holds a room. It is the pod that created it, for the room's whole life.
- **Peer**: any backend pod of the same deployment, the asking one included.
- **Pass on**: to send a request to the owner and return the owner's answer.

`BACKEND_PEERS_HOST` names a DNS name that resolves to the address of every peer; in Kubernetes that is the headless Service `backend-peers` (see [k8s/README.md](../../k8s/README.md#key-design-decisions)). All peers serve on port 4000. Without the variable, as under docker compose and in training, a server never looks beyond itself.

**Finding the owner:** a request for a room that the pod does not hold comes to `passOn` at the point where the answer would be "Room not found". All checks before that, such as of the method, the body of a join and the presence of a token, are made by the pod the request reached. The pod resolves the peers, asks all of them at once with `GET /internal/rooms?code=<code>` or `?id=<roomId>`, and takes the first that answers 204. A peer answers from its own memory only.

| Peers | Answer to the client |
|-------|----------------------|
| One holds the room | The owner's |
| All answer that they do not hold it | "Room not found", as from a single server |
| None holds it and one could not be asked, or the name does not resolve | 503, "Game server unavailable" |
| The owner cannot be reached, or closes the connection before it answers | 503, "Game server unavailable" |

**Passing on:** the body goes along whole, up to 1 MiB; a longer one gets 400. The request carries `X-Towerfall-Forwarded: 1`, and a pod that receives the header answers by itself, so a request is passed on at most once. Anyone can send the header, so it proves nothing about the sender. A passed-on request is never sent again: a join whose answer was lost may have added its player. A request that could not be passed on leaves one line in the log, without its query, which can hold a player token.

**WebSockets:** `/ws` does the same before the upgrade, for the room in `roomId`. The pod then copies the bytes of the connection both ways and reads no message. It logs one line when it passes a connection on and one when that ends. When either end closes, the other end closes too. If the owner is lost, the client sees a connection that ended without a close frame, and tries to connect again. If no peer holds the room, the pod takes the connection itself, and `RejoinGame` gets "Room not found".

| Timeout | Time |
|---------|------|
| Resolving and asking the peers, together | 2 s |
| Connecting to a peer | 1 s |
| The owner's start of its answer. Adding a bot may take it 10 s | 12 s |

**A lost pod** ends the games it owns, as rooms are only in memory. A player of another pod's game who plays through the lost pod loses the connection for a moment, and the client connects again through another pod. With N pods, about (N-1)/N of the players play through a second pod.

**DNS lags behind the pods**, by about 2 s in kind, whose CoreDNS does not cache the names of the cluster. Where it does, the lag can reach the time to live of the cached answer. Until a new pod is listed, its rooms are "Room not found" on the others. While a deleted one is still listed, an unknown room gets 503 instead of 404.

**What stays per pod:** the limit of 50 rooms, the [client limits](#client-limits), `/api/training/sessions` and `/api/training/step`. A refused request leaves its [SIEM event](#siem-events) on the pod that refused it, so one without a token for a room on another pod has no `room.id`.

`/internal/rooms` is not authenticated. With the Cloudflare tunnel, which routes every path of the API hostname to the backend, anyone can call it. It tells no more than `/api/joinGame` does, which answers 404 only for an unknown code.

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

A `key` is `W` (jump), `A` (left), `S` (fast-fall), `D` (right) or `SPACE` (dash), in any case; any other is rejected with 400. [Player](#player) says what each does.

Handler: [http_handlers.go](../../backend/pkg/server/http_handlers.go) (search for `HandleBotAction`)

## Training Step API

`POST /api/training/step` advances many stepped rooms in one request, for RL training. It is registered only when the server runs with `TRAINING_STEP_API_ENABLED=true` (404 otherwise). It is a training-only, unversioned API: the shapes below may still change. It sends no CORS headers; it is not a browser API.

Handler: `HandleTrainingStep` in [http_handlers.go](../../backend/pkg/server/http_handlers.go); request and response types in [http_types.go](../../backend/pkg/server/http_types.go).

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
        "<playerId>": { "kills": 0, "deaths": 0, "stompKills": 0, "catches": 0, "arrowsShot": 0, "dashes": 0 }
      }
    },
    { "roomId": "…", "errorCode": "not_found", "error": "room not found" }
  ]
}
```

**Per room**, in request order and one after another:
1. Validate everything before changing anything. The room must exist (`not_found`). `playerToken` must be the token of the player who created the room, the one `POST /api/createGame` returned (`forbidden`); a player that joined the room cannot step it. The room must be a stepped room; every key of `actions` must be a non-spectator player of the room; every action must be a valid `key`, `click` or `direction` action (the [Bot Action API](#bot-action-api) shapes); each player may send at most 16 actions; `actions` is not allowed with `reset`, `seed` only with `reset`, and neither of them nor `reset` with `close` (all `invalid`). A room that fails gets an entry with `errorCode` and `error` and is not changed.
2. With `reset: true`, reset the room for a new episode (reseeding its random source with `seed` when given) and advance no ticks.
3. With `close: true`, remove the room at once and advance no ticks. Its entry holds only `roomId`. A client that is done with its rooms closes them, so that they stop counting towards the 256 (`SteppedVecEnv.close()` does).
4. Otherwise apply each player's actions through the same event path as `HandleBotAction`, players in the order they joined, then `ticksPerStep` times advance the room's manual clock 20 ms and handle one game tick. Kills and deaths are recorded by the same code as for wall-clock rooms (`applyEvent` in [message_handlers.go](../../backend/pkg/server/message_handlers.go)), so `playerStats` covers everything that happened in the step.

**Player stats:** totals since the room's last reset, which clears them. In a match room the start of a match clears them too. A death or a new round does not. `kills` and `deaths` count `player_died` events. The player's game object counts the rest ([action_counts.go](../../backend/pkg/server/game_objects/action_counts.go)), each once, where the server applies the action: `stompKills` (the kills that were stomps; a kill by a [blast](#item) is not one), `catches` (arrows caught, also when the player had no room for them), `arrowsShot` (arrows fired, [special arrows](#arrow) included; a cancelled or broken shot fires none, and a dropped arrow is not shot) and `dashes` (dashes started; a refused one is not). `/api/rooms/{id}/stats` reports only `kills` and `deaths`.

**Response entries:** `simTimeMs` is the room's manual clock in milliseconds. It only increases, and a reset does not rewind it, so it shares a time base with the `shts`, `shcd`, `dcd` and `ccd` values in player state. `objectStates` carries the true states of the players, arrows, items and every crumbling platform on every step, and the map's blocks, jump pads and spikes only on a reset step, since they never change. `roomEffects` holds each acting room effect with the sim time in ms at which it ends, as on `GameUpdate`, and is left out when none acts. `lava` is the `LavaInfo` of a room with sudden death (when, after the last reset, and where its surface moves), on every step, and is left out otherwise. `cloaked` holds the hidden state of each cloaked player by its ID (see Cloak under [Item](#item)), and is left out when nobody is cloaked. A client that reads none of them sees what it saw before. `error` and `errorCode` are omitted on success; `errorCode` is one of `not_found`, `forbidden`, `invalid`. A room entry error still returns HTTP 200 with `success: true`.

**Request limits** (400 with `{"success": false, "error": "…"}`, and no room is stepped): `ticksPerStep` 1 to 50, 1 to 256 rooms, no room listed twice, body at most 1 MiB, malformed JSON. Methods other than POST get 405. If the response cannot be encoded as JSON (a room's state holds a NaN), the handler returns 500 with `{"success": false, "error": "…"}` naming the rooms whose state could not be encoded and the rooms whose entries failed validation; every other room in the request was stepped all the same.

**Concurrency:** a per-room step lock serialises two requests that name the same room. A step is room activity: a stepped room that receives no step for the room inactivity timeout (10 minutes) is removed by the usual cleanup.

**No per-step work besides the simulation:** the step path writes no log line per step or per room, and queues no WebSocket update (spectators of stepped rooms see only the 10-second periodic full update).

## Physics System

### Constants

| Constant | Location |
|----------|----------|
| Physics constants (`AccelerationDueToGravityMetersPerSec2`, `MaxVelocityMetersPerSec`, `PxPerMeter`, `CollisionAngleThreshold`) | [constants.go](../../backend/pkg/server/constants/constants.go) |
| Room constants (`RoomSizeMetersX`, `RoomSizeMetersY`, `RoomWrapDistancePx` and the rest of that block) | [constants.go](../../backend/pkg/server/constants/constants.go) |
| Object state keys (the `State...` constants, such as `StateID`) | [constants.go](../../backend/pkg/server/constants/constants.go) |

**Key values:**
- Gravity: 35 m/s² for players (`PlayerGravityMetersPerSec2`), 20 m/s² for arrows (`AccelerationDueToGravityMetersPerSec2`); both heavier than real
- Max velocity on each axis: 30 m/s for players (`MaxVelocityMetersPerSec`), 40 m/s for arrows (`ArrowMaxVelocityMetersPerSec`). A dash moves at 30 m/s, also on a diagonal
- Pixels per meter: 20
- Room size: 800x800 px (40x40 m)
- World wrap: 2m beyond edges
- Arrow launch speed: 15 m/s for a tap (`ArrowMinLaunchSpeedMetersPerSec`) to 40 m/s at full charge (`ArrowMaxLaunchSpeedMetersPerSec`)
- Arrow charge: full after 0.8 s (`ArrowMaxPowerTimeSec`); a charge held 1 s past full breaks (`ArrowOverchargeBreakSec`) and starts a 1 s shot cooldown (`ArrowBreakCooldownSec`); a release that fires starts a 0.5 s shot cooldown (`ArrowShotCooldownSec`)
- Crumbling platform: goes 0.5 s after a living player first rests on it (`CrumbleGoSec`) and is back 5 s later (`CrumbleBackSec`), once its place is free (see [Crumbling platform](#crumbling-platform))

### Collision Detection

| Item | Location |
|------|----------|
| Shape interface | [geo/shape.go](../../backend/pkg/server/geo/shape.go) |

Supported shapes: Circle, Line, Polygon

The player's response to solid objects is in [player_movement.go](../../backend/pkg/server/game_objects/player_movement.go). The solid objects are the blocks and the [crumbling platforms](#crumbling-platform) that are not gone, read from the room's objects on every move, so a platform that has gone is passable from the next move on. A player never ends a move overlapping a block:

- **Steps**: the player moves in steps of at most 10 px, half the normal radius, so a long tick cannot carry it through a wall.
- **Push-out**: after each step, the player is pushed out of the solids it overlaps, deepest first, away from the nearest point on the solid. Within 36° of an axis (`CollisionAngleThreshold`) the push and the stop are on that axis only, which gives a player footing on a platform's edge. Nearer the diagonal, the player slides around the corner and keeps its velocity. Two such corners that hold a [giant](#item) from both sides stop it together as a surface does, so it stands on a gap of three blocks.
- **Ground**: touching a surface below resets the air moves, ends a commitment and forgets the side of the last wall jump, unless the player is moving up.
- **Dash end**: a move that passes the end of a dash is split there. The player moves to the end time without gravity, the end rule sets its velocity, and it falls for the rest of the time. So a dash covers the same distance whatever the tick length.
- **Wall jump end**: a move that passes the end of the 0.2 s without steering after a wall jump is split there in the same way, so the player turns back at the same place whatever the tick length.
- **Giant's end**: a move that passes the end of a [giant's](#item) time is split there, and the rest goes on at the normal size.
- **Gravity change**: a move that passes the start or the end of the [low gravity](#item) is split there too, and each part falls with its own gravity.
- **Key input** moves the player up to the time of the key with the same response, before changing its velocity.
- **World wrap**: a wrap that would land more than 10 px inside a block is blocked. The player keeps the coordinate it started the move with on that axis and stops there, near the wrap line 2 m beyond the room's edge. A wrap lands inside a block where a block on the opposite edge, solid up to the wrap line (see [Block](#block)), is in the way, as for a player that crosses an edge beside a gap while moving sideways, or on a map with blocks outside its view, which no shipped one has. Key input applies the wrap too.
- **Resting state**: a player standing on the ground is reported with `dy` = 0 between ticks, since clients keep extrapolating from the last state they were sent. Its ticks still send updates, which live bots need to act.

### Extrapolation

Physics utilities: [game_objects/util.go](../../backend/pkg/server/game_objects/util.go)

Position and velocity are extrapolated from the time since an object's last location update. That `deltaTime` comes from the room's **sim clock**, never from `time.Now` directly:

- **Sim clock**: the per-room source of "now" for the simulation ([`Clock`](../../backend/pkg/server/game_objects/clock.go), `Now() time.Time`). Every game object in a room reads the same one, for movement, gravity, arrow charge, the over-charge break and shot cooldown, the dash end and dash cooldown, the 0.2 s after a wall jump, the catch window and catch cooldown, the grace after a shield, the end of feather boots, of a magnet, of a giant's time and of a hot potato's fuse, the times of crumbling platforms, respawn deadlines, item drops and training episode duration. Room bookkeeping that is not simulation (activity tracking, spectator throttling, room age, response timestamps) keeps using real time.
- **Wall-clock room**: a room whose sim clock follows real time ([`simclock.WallClock`](../../backend/pkg/server/simclock/simclock.go)): every room but the [stepped rooms](#stepped-rooms). The clock reads the server's wall clock once, when the room is made, and then adds the monotonic time that has passed. So setting the server's wall clock back or forward, as a time sync does, changes no charge, cooldown or movement, and leaves the sim clock apart from the wall clock by that much for the rest of the room's life. Compare sim times only with each other.
- **Manual clock**: a sim clock that only moves when it is told to advance by a duration ([`simclock.ManualClock`](../../backend/pkg/server/simclock/simclock.go), `Advance(d)`). It starts at the Unix epoch, so its `UnixMilli()` is milliseconds of sim time since the room was built; a player's shooting start time (`shts`), shot cooldown end (`shcd`), dash cooldown end (`dcd`) and catch cooldown end (`ccd`) are reported in that unit in a manually clocked room.

`GetExtrapolatedPosition` extrapolates arrows and bullets, and splits the move where the room's gravity changes. A player's `GetState` uses the code that moves it on a tick (`moveTo` in [player_movement.go](../../backend/pkg/server/game_objects/player_movement.go)) without the solids, so it splits the movement at the end of a dash, of the 0.2 s after a wall jump, of feather boots or of a giant's time, or at a change of gravity, the same way.

Each tick:
1. Update position: `pos += velocity * deltaTime`
2. Apply gravity: `dy += gravity * deltaTime`, with the player's or the arrow's gravity, times 0.4 during [low gravity](#item) (none for a player while it dashes, and less while one with [feather boots](#item) moves down; see Dash end under [Collision Detection](#collision-detection))
3. Cap velocity to the player's or the arrow's max on each axis
4. Check collisions (the move from step 1 is made in short steps; a contact cancels a player's velocity from steps 2-3, see Collision Detection, and grounds an arrow)
5. Apply world wrapping (players: unless a block is in the way)

## Training Mode

### Configuration

| Item | Location |
|------|----------|
| `TrainingOptions` struct | [game_room.go](../../backend/pkg/server/game_room.go) |
| `IsTrainingComplete()` | [game_room.go](../../backend/pkg/server/game_room.go) |
| `ShouldThrottleSpectatorUpdate()` (spectator throttling) | [game_room.go](../../backend/pkg/server/game_room.go) |

**Options:**
- `TickMultiplier` (1.0-20.0x) - Raises tick frequency (a 20ms tick becomes 20ms / multiplier). It does not change game speed: objects still move by velocity times sim-clock time elapsed, so in a wall-clock room a game runs at real-time speed whatever the multiplier; more ticks only sample it more often. A room with one above 1 is an **accelerated room**, which `POST /api/createGame` makes only on a server started with `TRAINING_STEP_API_ENABLED=true` (400 otherwise).
- `MaxGameDurationSec` - Auto-terminate after N seconds of sim time
- `DisableRespawnTimer` - Instant respawn (0s instead of 5s)
- `DisableRespawn` - A dead player stays dead until the room is reset, as in a round of a [match](#matches). `POST /api/createGame` accepts `disableRespawn` only with `stepped` (400 otherwise), and its response confirms it. It overrides `DisableRespawnTimer`
- `MaxKills` - End episode after N total kills

### Stepped Rooms

- **Stepped room**: a training room with a manual clock and no tick goroutine. It advances only through the [Training Step API](#training-step-api), and only with the token of the player who created it. Created with `stepped: true` on `POST /api/createGame` (requires `trainingMode` and `TRAINING_STEP_API_ENABLED=true`; at most 256 at once). Unlike other training rooms it can have item drops, hazards turned off, sudden death and teams (see Settings of a stepped room under [HTTP API](#http-api)); a reset clears the items and room effects, restarts the wait for the next item, and restarts the lava's clock.
- **Step**: one request's advance of one stepped room: apply its inputs, then run N ticks of 20 ms sim time each. A reset step resets the room instead, a close step removes it, and both run no ticks.
- **Ticks per step**: N above, 1 to 50 per request. It sets how often an agent decides: 4 ticks is 80 ms of sim time, 12.5 decisions per sim second.

**Teams in a stepped room:** a stepped room created with `teams` has two [teams](#matches) and no rounds, so a training client can put a teammate beside its agent. Its creator is on team 1. Each player who joins goes to the team its join names (`team` on `POST /api/joinGame`), or without one to the smaller team, and to team 1 if both have as many (`smallerTeam()`, in `addPlayer`). A reset keeps every player's team, and each player's state carries `team` in step and reset results. Nobody switches or is moved: `setTeamLocked()` refuses every change of team in a stepped room, so a player's `SwitchTeam` is dropped as any refused switch is, and the game master's move answers 409 "Teams are fixed in a training room". Nobody can harm a teammate, by the one rule of every room with teams (see Harm under [Player](#player)). Training scores its episodes itself, so the room has no team win.

Stepped rooms run as fast as they are stepped, independent of real time. `TickMultiplier` has no effect on them, and `MaxGameDurationSec` is measured on their manual clock.

| Item | Location |
|------|----------|
| `AsStepped()` room option, `IsStepped()` | [game_room.go](../../backend/pkg/server/game_room.go) |
| `HandleTrainingStep()`, `stepRoom()` | [http_handlers.go](../../backend/pkg/server/http_handlers.go) |
| `getSteppedState()` (what a step result carries, in one hold of `simLock`), `isCreatorToken()` | [game_room.go](../../backend/pkg/server/game_room.go) |
| `RoomManager.AddGameRoomBelowLimit()` (the 256 cap, and the [room limit](#http-api)) | [room_manager.go](../../backend/pkg/server/room_manager.go) |

### Spectator Throttling

At tick rates >1x, spectator updates are throttled to ~60 FPS (16ms minimum interval) to prevent overwhelming browser clients.

| Item | Location |
|------|----------|
| `SpectatorThrottler` struct | [game_room.go](../../backend/pkg/server/game_room.go) |
| `ShouldThrottleSpectatorUpdate()` | [game_room.go](../../backend/pkg/server/game_room.go) |

## Concurrency Model

| Scope | Lock | Location | Protects |
|-------|------|----------|----------|
| Server | `serverLock` | [server.go](../../backend/pkg/server/server.go) | Connection maps, activity tracking |
| Room | `simLock` | [game_room.go](../../backend/pkg/server/game_room.go) | The room's simulation: one event, reset, join, leave or state read at a time. Also its match, the pointer included, as the mode can change, its settings, its pending settings and its name |
| Room | `LockObject` | [game_room.go](../../backend/pkg/server/game_room.go) | Player list and the connections of its players, stats, kill count, episode and training start time, and the [game master](#game-master) |
| Stepped room | `stepLock` | [game_room.go](../../backend/pkg/server/game_room.go) | One step at a time per stepped room |
| Room spawn random | `lockedRand.mu` | [game_room.go](../../backend/pkg/server/game_room.go) | Per-room random source (`*rand.Rand` is not concurrency-safe) |
| Spectator throttling | `SpectatorThrottler.mu` | [game_room.go](../../backend/pkg/server/game_room.go) | The time of the last spectator update |
| Room manager | `roomLock` | [room_manager.go](../../backend/pkg/server/room_manager.go) | The room registry (`gameRooms`) and the count of stepped rooms, so the room limits are checked in the same hold that adds a room |
| Connection | `WriteMutex` | [server.go](../../backend/pkg/server/server.go) | Concurrent WebSocket writes |
| GameObject | `Mutex` | [base_game_object.go](../../backend/pkg/server/game_objects/base_game_object.go) | State read/write |
| Player | `eventMutex` | [player_game_object.go](../../backend/pkg/server/game_objects/player_game_object.go) | One event at a time per player: held keys, dash, wall jump, respawn deadline, and the state as a whole |
| ObjectManager | `Mutex` | [object_manager.go](../../backend/pkg/server/object_manager.go) | Object collection and its insertion order |
| EventManager | `mutex` | [event_manager.go](../../backend/pkg/server/event_manager.go) | Subscription lists |

**Simulation lock:** a lock per room (`simLock`). Its holder is the only one that advances or changes the room's simulation. The ticks and inputs of a wall-clock room arrive on separate goroutines, and these hold the lock from start to end:
- Handling an event with everything it raises and counts (`applyEvent` in [message_handlers.go](../../backend/pkg/server/message_handlers.go)), so two ticks never work on the same arrow. In a match room the change of phase that follows a tick belongs to it, so a round ends once and no arrow outlives it.
- A reset (`reset`), a join (`AddPlayer`) and a leave (`RemovePlayer`), with the win it may give in a match. An item vote (`castItemVote`) too. An event is applied before a reset or after it, never across it, so no arrow from before a reset survives it.
- Reading the states that go into an update and taking its `seq`: `eventUpdate` applies an event and reads the states it changed in one hold, `fullUpdate` reads all of them. `/state` and `/api/training/step` read theirs under it too.

When ticks fall behind, the waiting ones run one after another. Each moves the room to the sim clock's time by then, so a late one does little.

**Lock order:** `stepLock`, then `simLock`, then `LockObject`, then a player's `eventMutex`, then the ObjectManager's `Mutex`. Nothing that holds one of the later ones waits for `simLock`. No connection is written to while it is held: an update is queued after its release, and each connection is written to on a goroutine of its own (`writeToRoomConnection`), so one that stopped reading holds up only itself. A connection's `WriteMutex` comes before `serverLock`: `writeToRoomConnection` checks, holding both, that the connection is still in the room. So never write to a connection, or wait for its `WriteMutex`, while holding `serverLock`. `serverLock` comes before a room's `LockObject`: the cleanup asks a room whether it has people, and the server tells a room who has a connection, while holding it. So a holder of `LockObject` or `simLock` never waits for `serverLock`.

**One event at a time per player:** `Handle`, `GetState` and `Reset` of a player, and each step of the stomp check on it, hold its `eventMutex` from start to end, so a read that does not take the simulation lock sees no half-written state either. `Mutex` still guards each state value for readers that do not wait, such as another object's collision check. A player inside an event may take the ObjectManager's `Mutex` (a respawn looks for a free spawn location), so `GetState` is never called with that held, and an event never takes `simLock` or `LockObject` or calls a player's `GetState`. A respawn reads the other players through `Location()` instead. The stomp check after a tick takes one player's `eventMutex` at a time.

**Pattern:** Per-room tick goroutine (none for stepped rooms, which advance on the request goroutine of `/api/training/step`) + per-connection read goroutine + worker goroutines for update queues.

**Client limits:** `clientLimits.mu` guards what is remembered of the clients ([client_limits.go](../../backend/pkg/server/client_limits.go)). Its holder takes no other lock but that of the SIEM queue. The open rooms of a client are counted under the `RoomManager`'s `roomLock`, in the same hold that adds the room. The holder of `roomLock` never takes `clientLimits.mu`.

**SIEM events:** emitting one only puts a record into a queue in memory, so it is allowed while any lock is held. The queue's own lock comes last. A goroutine of its own sends what is queued (see [SIEM Events](#siem-events)).

## SIEM Events

The server reports what happens in its games to a SIEM (a security monitoring system), which derives its metrics from the events. It is off unless `OTEL_EXPORTER_OTLP_ENDPOINT` is set.

- **SIEM event**: one OTLP log record about something that happened in the game. Not a game event (`GameEvent`, see [Event System](#event-system)), which drives the simulation.
- **SIEM endpoint**: the base URL of an OTLP/HTTP receiver that feeds the SIEM, such as `http://collector.example.svc:4318`. The server posts to `<base>/v1/logs`.
- **Room mode**: `training` for a training room, else `match` for a [match room](#matches), else `free_play`, as the room is when the event is sent: the game master can switch a room between free play and matches (see Switching modes under [Matches](#matches)), so events of the same room may name either.
- **Denied access**: a request refused for a wrong room code, room password, player or player token, or for a player that is not the [game master](#game-master).

| Item | Location |
|------|----------|
| `siemEvents` (every event, one method each) | [siem_events.go](../../backend/pkg/server/siem_events.go) |
| `WithLoggerProvider()` server option | [server.go](../../backend/pkg/server/server.go) |
| `ServerOptions()`, `newLoggerProvider()` (endpoint check, batches, failure log) | [siemexport/export.go](../../backend/pkg/siemexport/export.go) |

The names and attributes are a contract with the SIEM's dashboards and rules. Adding one later is safe. Renaming or removing one is not.

| Event | Attributes | Sent when |
|---|---|---|
| `towerfall.server.started` | none | The server starts. Rooms of the process before it are gone |
| `towerfall.room.created` | `room.id`, `room.mode`, `room.map` | A room is created. `room.map` is the map it was created on: no other event carries a map, and none is sent when map rotation or the game master changes the map, or the game master switches the mode |
| `towerfall.room.removed` | `room.id`, `room.mode`, `reason` (`inactive`, `empty`, `unattended`, `closed`) | The cleanup removes a room, with everyone in it, or a client closes its stepped room (`closed`) |
| `towerfall.player.joined` | `room.id`, `room.mode`, `player.id`, `role` (`player`, `spectator`) | A create or a join succeeds. Bots are players. A rejoin sends nothing |
| `towerfall.player.left` | `room.id`, `room.mode`, `player.id` | A player exits, its connection moves to another player, or a [bot player](#http-api) has no connection left. A person that loses its connection sends nothing |
| `towerfall.player.died` | `room.id`, `room.mode`, `player.id`, `cause` (`opponent`, `other`), `killer.id` | A death outside training rooms, whose deaths at 20x speed would drown the rest. `opponent` is one that gives another player a kill, and only it has `killer.id`. A room sends at most 120 within any minute, also across resets, and further deaths only count in the stats |
| `towerfall.match.won` | `room.id`, `player.id`, `rounds`, `team` with teams | A match is won, also because the others left. `rounds` is how many were played. In a room with [teams](#matches) it is sent once, with `team`, the team that won, and `player.id` is the member of it that joined first |
| `towerfall.access.denied` | `operation`, `reason`, `room.id` if the room exists | Access is denied, and the client is not over its `access` [limit](#client-limits) |
| `towerfall.client.limited` | `limit` (`create`, `join`, `access`, `open_rooms`) | A client goes over a [client limit](#client-limits), and then at most once a minute for that client and limit while it stays over |

`operation` is `join`, `rejoin`, `state`, `stats`, `reset`, `action`, `list_bots`, `add_bot`, `remove_bot`, `change_settings`, `pause`, `resume` or `set_team`. `/api/training/step` sends no denied access. `reason` is one of:

- `room_not_found`: an unknown room code on a join. Other requests that get "Room not found" send nothing: clients make them after a room expires.
- `wrong_password`: on a join or a reset.
- `player_not_found`: an unknown player on a rejoin or a bot action.
- `missing_token`: no token, or an empty one. The token is checked before the room, so the room may not exist.
- `invalid_token`: a token that is not the player's, or no player's of the room.
- `not_game_master`: on `add_bot`, `remove_bot`, `change_settings`, `pause`, `resume` or `set_team`, a token of a player or spectator of the room that is not its [game master](#game-master).

Each record has the event name as its name and also as its body, for receivers that do not know the name field. Its time is wall-clock time, not sim time. Its severity is WARN for denied access and limited clients, and INFO for the rest. Records carry `service.name` `towerfall-backend` and a `service.instance.id` that is random for each process.

**No text from a request goes into an event:** no player or room name, room code, password, token or address, and no ID as the client sent it. Room and player IDs are random UUIDs made for one room and one join, and come from the room and player that were found. `room.map` is the name of one of the server's maps, the one the room was created with. With [map rotation](#matches) that is the map of its first round, and a map the game master chooses later changes no event.

**Order:** `room.created` and the `player.joined` of its creator come before any other event of the room. A create that fails sends nothing. Neither does a join to a full room: it is refused, but not denied access.

**Export:** events are sent as OTLP protobuf once a second, or as soon as 512 wait. At most 2048 wait, besides the batch being sent, and beyond that the oldest are dropped, so neither a slow nor a missing endpoint holds up a game. A batch that the endpoint answers with 429, 502, 503 or 504 is retried for up to 10 s, and holds back the next ones meanwhile. One that fails otherwise, or still fails then, is lost, and so is what is still queued when the process ends. The SIEM is not an exact record. Failed exports are logged at most once a minute, as one escaped and shortened line, since the error holds the receiver's response. With an invalid endpoint the server logs one error at the start, without the value, which could hold a password, and runs without an exporter.

**Before turning it on for a public backend:** creates, joins and denied access need no login, so anyone who reaches the server can cause events. Turn the [client limits](#client-limits) on first. Without them one client can fill the queue and push out other events, and the SIEM's volume has no bound. With them each client causes only so many, and what is left is an attack from many addresses, which is for the proxy or the network in front. Deaths are limited for each room, whether the client limits are on or off.

## Client Limits

The server limits how often one client creates and joins games and causes SIEM events, and how many games it has open. It is off unless `RATE_LIMIT_PROXY_HOPS` is set: behind a proxy every request comes from the proxy's address, and only the number of proxies tells the server where the client's is.

- **Client**: an IPv4 address, or the /64 network of an IPv6 address, that a request comes from. People behind one router are one client.
- **Proxy hops**: how many proxies between the internet and the backend add the address they were called from to `X-Forwarded-For`.
- **Client limit**: how often a client may do one thing: a burst, which fills up again at a steady rate.

| Item | Location |
|------|----------|
| `clientAddress()` (the client of a request), `RateLimitProxyHopsEnvVar` | [client_address.go](../../backend/pkg/server/client_address.go) |
| `clientLimits`, `ClientLimitOptions()`, `WithClientLimits()`, `MaxOpenRoomsPerClient` | [client_limits.go](../../backend/pkg/server/client_limits.go) |
| `AddGameRoomBelowLimit()` (the open rooms) | [room_manager.go](../../backend/pkg/server/room_manager.go) |
| `reportDenied()` (the `access` limit) | [http_handlers.go](../../backend/pkg/server/http_handlers.go) |

| Limit | Burst | Fills up by | Counts |
|---|---|---|---|
| `create` | 10 | 1 a minute | Each valid create |
| `join` | 20 | 20 a minute | Each valid join, also with a wrong code or password |
| `access` | 20 | 20 a minute | Each denied access event |

Besides, at most 10 rooms that one client created exist at once (`open_rooms`), training and stepped rooms included. A rate alone would not do: one message every 10 minutes keeps a room alive, so a client could collect every room the server has. A room password has 36^4 values, so trying half of them for one room takes a client about 27 days.

**Finding the client:** `RATE_LIMIT_PROXY_HOPS` is a whole number from 0 to 5, and any other value stops the server at the start. With 0 the client is the address of the connection. With `n` it is the `n`-th entry of `X-Forwarded-For` from the right, with all lines of the header joined. Each proxy adds one entry on the right, so the entries further left come from the client, and are never used. If there are too few entries, or that one is no IP address, the client is the address of the connection. A WebSocket connection keeps the client of the request that opened it.

**A wrong number of hops** cannot be detected. With too few, all players share the limits of a proxy. With too many, a client can choose its own address and has no limits. A caller inside the cluster that goes past the proxies can always choose its address.

**Over a limit:**
- `create` and `join`: the request gets 429 with `Retry-After` (see [HTTP API](#http-api)), and no room is made or looked up. A request counts after its validation, so an invalid one and `OPTIONS` count for nothing.
- `open_rooms`: a create gets 429 without `Retry-After`, until one of the client's rooms is removed. Joins still work. A client over both limits is told about the rate.
- `access`: the event is not sent. The response stays as it is. Only a join gets 429, by its own limit.
- A request that a client limit refuses does not count, so a client that keeps trying gets in as soon as the limit has filled up by one. A create that is refused because the server is full does count.
- `towerfall.client.limited` tells the SIEM, without the address.

**Several pods:** each [pod](#several-pods) counts for itself, so the limits grow with the pods. A join that is passed on counts on both pods. The pod that passes a request on sets `X-Forwarded-For` so that the owner finds the same client. With 0 hops the owner does not read that header and takes the address of the pod that passed the request on, so all its clients share their limits there. Do not combine 0 hops with several pods.

**Memory:** at most 10,000 clients are remembered. Once a minute the server forgets those whose limits are full again, unless they were reported to the SIEM within the last minute. Beyond 10,000 it forgets the one unseen for longest. Addresses are kept only in memory: none goes into the log of the limits or into an event.

**Bots** join from the address of the Bot Service, but a bot's join counts for the client that added the bot. `HandleAddBot` sends that client along as `X-Forwarded-For`, as a pod that passes a request on does, and the Bot Service puts the header on the bot's join. A bot over the client's joins is refused with the 429 and `Retry-After` of its join. With 0 hops no header is sent or read, and all bots share the joins of the Bot Service's address.

## Maps

| Item | Location |
|------|----------|
| `Map` interface | [game_maps/map.go](../../backend/pkg/server/game_maps/map.go) |
| `CreateMap()` factory | [game_maps/map_maker.go](../../backend/pkg/server/game_maps/map_maker.go) |
| Map metadata parsing | [game_maps/map_metadata.go](../../backend/pkg/server/game_maps/map_metadata.go) |
| Map definition files | [game_maps/meta/](../../backend/pkg/server/game_maps/meta/) |

Maps are defined as JSON metadata + ASCII layout files. Layout format: 'B' = block, 'J' = [jump pad](#jump-pad-and-spikes), 'S' = spikes, 'C' = a cell of a [crumbling platform](#crumbling-platform), '.' or any other character = empty. `GET /api/maps` sends each map's layout with `B`, `J`, `S`, `C` and `.`. A map with a run of fewer than 4 `C` cells in a row does not load.

A shipped layout is exactly the view's size, and each cell on an edge of it is like the one on the opposite edge: both `B`, or both not. No `C` is on an edge. A test checks all three (`TestShippedLayouts_OppositeEdgesMatch`). Whatever leaves the room at one edge comes back at the other, and a block on an edge is [solid up to the wrap line](#block), so a block on one edge only would block wraps there and leave a ledge out of sight, and a crumbling platform, which does not reach past the edge, would leave a way around the wall it is part of. A layout larger than the view would put blocks out of sight in the wrap area.

Eight maps are shipped. The Foundry (`foundry`, theme `castle`) is the one with jump pads, spikes and a crumbling platform: two pads on its floor that lift a player to the ledges beside them, spikes at each end of the floor, and in the middle of the floor a trapdoor of 6 cells, columns 17 to 22, with nothing under it. A player that falls through it wraps around the bottom of the room and lands on the platform in the middle. Cloud Castle (`cloud_castle`, theme `cloud`) is nearly all crumbling platforms: two blocks of 8×2 cells, each with a spawn location at either end, 120 px apart so that one player never holds both, and 14 clouds of 4 to 12 cells that go when stood on and come back 5 s later, with no floor, so a player who runs out of clouds wraps around the bottom of the room. The others have blocks only. Bots train on the Foundry and Cloud Castle as well as on the maps with blocks only: a run's [room settings](bot.md#stepped-vector-environment-gymstepped_envpy) spread its rooms over the maps it names, with item drops, hazards turned off and sudden death in its stepped rooms. A test checks that a player falling straight down from each spawn location of every map lands on a block and passes no pad and no spikes on the way (`TestCreateMapFromFile_ShippedMaps_FallFromSpawnMissesPadsAndSpikes`).

Every map has the same canvas size, 40×30 cells, which a test checks (`TestGetAllMapsMetadata_ShippedMaps_OneCanvasSize`): a room with [map rotation](#matches) plays them all, and its players and arrows wrap to one canvas, that of the map the room was created with.

The `theme` of the metadata names the art the game client draws the map with, a key of `ROOM_THEMES` in [RoomThemes.js](../../frontend/public/RoomThemes.js) (see [frontend.md](frontend.md#blocks-and-backdrop-blocklayerjs)). It changes nothing in the game. The client draws a theme it does not know as its default one, so a test on each side checks that every map names a known theme.

`CreateMapFromFile` merges `B` cells into rectangles with a greedy row-major scan (extend right, then down) and creates one block per rectangle, in scan order. Rectangles match bot2's `MapEncoder`, which reads each block as its bounding box. Then it creates one jump pad per `J` cell and one spikes object per `S` cell, in row-major order, and last one crumbling platform per run of `C` cells in a row, in row-major order, so a map without them builds as before. bot2 keeps jump pads, spikes and crumbling platforms in its game state, and its observation shows them in a hazard patch: spikes, jump pads and crumbling platforms that are set off, each 0 when the room's settings turn it off (see [bot.md](bot.md#egocentric-observation-observationegocentricpy)). The rule-based bot does not read them, so it can walk into spikes. bot2 counts a crumbling platform that is not gone as a block (see [bot.md](bot.md#game-state-modelsgame_statepy)).

## Extension Points

| To add... | Modify |
|-----------|--------|
| New game object type | Implement `GameObject` interface, add to `game_objects/`. One that a map places goes in `CreateMapFromFile()`, with a character of the layout, as the jump pads and spikes do, and in `ViewLayout()` if the map preview should show it |
| New kind of item | Add its kind to `constants.go` and its effect (for an arrow item, what an arrow with that `kind` does; for the others, what `takeItem()` starts), then list it in `item_kinds.go`, which makes it drop |
| New state key of a player | Add it to `constants.go`, and to `CloakedState()` in `cloak.go` if it tells where the player is or what it does |
| New HTTP endpoint | Add handler in `http_handlers.go`, register it in `RegisterRoutes()` in `routes.go`, or for a path under `/api/rooms/{id}/` in `routeRoomRequest()` there. If it makes something without a login, count it towards a [client limit](#client-limits) after its validation, as `HandleCreateGame` does |
| New WebSocket message | Add type to `types/api_types.go`, handler in `message_handlers.go`, and a `case` for it in the `switch msg.Type` of `handleConnection()` in `server.go` |
| New check of a token, password or player | Report a refusal with `reportDenied()`, as the handlers do, and list a new `operation` or `reason` in [SIEM Events](#siem-events) |
| New SIEM event | Add a method to `siemEvents` in `siem_events.go`, with no text from a request, and a row in [SIEM Events](#siem-events). If a client can cause it without a login, a [client limit](#client-limits) has to bound it |
| New event type | Add to `game_event.go`, subscribe in relevant objects, and add it to `isExternalEvent()` if clients need it. Then list any position of a player in it in `PlayerPositions()` in `cloak.go`. If all it tells is what a player does, add it to `tellsActionOf()` in `types/api_types.go` too, which finds the player by that entry |
| New map | Add JSON + layout file to `game_maps/meta/`, with a `theme` from `ROOM_THEMES` and the canvas size of the other maps. Rooms with map rotation play it too |
| New physics constant | Add to `constants/constants.go` |
