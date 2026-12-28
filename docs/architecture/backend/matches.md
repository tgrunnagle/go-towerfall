# Matches: rounds, phases and lava

> **Covers**: The terms of a match, the optional features, the phases of a match room, scoring, map
> rotation, sudden death, comeback shields, awards and pausing.
>
> **Code**: [`backend/pkg/server/settings.go`](../../../backend/pkg/server/settings.go),
> [`backend/pkg/server/match.go`](../../../backend/pkg/server/match.go),
> [`backend/pkg/server/game_objects/lava.go`](../../../backend/pkg/server/game_objects/lava.go),
> [`backend/pkg/server/game_room.go`](../../../backend/pkg/server/game_room.go),
> [`backend/pkg/server/types/api_types.go`](../../../backend/pkg/server/types/api_types.go),
> [`backend/pkg/server/game_objects/player_countdown.go`](../../../backend/pkg/server/game_objects/player_countdown.go)
>
> **Related**: [Match settings, mode switches, teams and the game master](match-settings.md),
> [Server, rooms and events](rooms.md), [HTTP API](http-api.md), [Blocks, jump pads, spikes and
> crumbling platforms](blocks-and-hazards.md), [Effects, replay, kill feed, match score and
> sounds](../frontend/effects.md)

## Matches

A room created with `roundsToWin` plays rounds. The last one standing scores, and the first to
`roundsToWin` wins the match. The next match starts by itself. In a room with teams the side that
counts is the team: the last team standing scores, and the first team to `roundsToWin` wins the
match (see Teams in [match-settings.md](match-settings.md)). In this section a player is one that is
not a spectator. One that becomes a spectator during a match counts as one that left, and a spectator
that becomes a player as one that joined (see [Role switch](rooms.md#role-switch)).

- **Free play**: a room with no rounds. Dead players respawn after 5 s, and nothing below applies.
- **Mode**: free play (`roundsToWin` 0) or matches (`roundsToWin` 1 to 10). The game master can
  switch a room between them (see Switching modes in [match-settings.md](match-settings.md)).
- **Round**: a fight in which a dead player stays dead. It ends when at most one player lives, or
  with teams when at most one team has a living player.
- **Countdown**: the time at the start of a round, 1.8 s (`roundCountdown`), in which the players
  are in place and nobody can act.
- **To act**: to walk, jump, dash, fall fast, shoot or catch. Aiming is not acting.
- **Match**: rounds until one player has won the set number of them.
- **Match room**: a room that plays rounds: created with them, or switched to them by the game
  master. A training room cannot be one.
- **Self-kill**: a death whose killer is the victim (see Counting kills in [Event
  System](rooms.md#event-system)).
- **Award**: a title for the one player with the most of something in a match.
- **Leader**: the one player with the most wins in the match. With a tie for the most, or before
  anybody has won, there is none. No message names it: clients work it out from the wins in `match`
  (see [frontend/effects.md](../frontend/effects.md#match-score-matchscorejs)).
- **Comeback shield**: the [shield](items.md#item) that a player far behind starts a round with.
- **Map rotation**: a setting of a match room that gives every round but the first a new map.
- **Sudden death**: a setting of a match room that makes lava rise in every round, so that a round
  ends in a fight for the high ground.
- **Lava**: what rises through the room in the last part of a round and kills who is below its
  surface.
- **Team**: one of the two sides, 1 (orange) and 2 (blue), of a match room with teams, created with
  them (`teams` on `POST /api/createGame`, `WithTeams()`) or switched to them by the game master
  (see Changing teams under Teams in [match-settings.md](match-settings.md)), or of a [stepped
  room](training-step.md#stepped-rooms) created with teams. Players of other rooms have none.
- **Teammate**: another player of the same team. Nobody can harm a teammate (see Harm under
  [Player](game-objects.md#player)).
- **Surface**: the height of the lava, as a `y` in px. `y` grows downwards.
- **Fundamental feature**: one every room has and nobody can turn off: walking, jumping, the wall
  jump, the fast-fall, the dash, shooting and its charge, catching, the stomp, arrows and their
  pickup, the room's wrap, death and respawn, and rounds with their countdown and time limit.
- **Optional feature**: a feature that a room's settings can turn off, named in `disabledFeatures`.
  Every one is on unless the settings name it, so features added later are on in rooms that do not
  know them.
- **Settings**: a room's choices: `roundsToWin`, `mapRotation`, `suddenDeath`, `teams`, `itemDrops`,
  `itemKinds`, `itemDropIntervalSec` and `disabledFeatures`, with the meaning each has on
  `POST /api/createGame` (see [HTTP API](http-api.md#http-api)), plus `roomName`, the room's name.
  The room keeps them in one value, `settings` on `GameRoom`
  ([settings.go](../../../backend/pkg/server/settings.go)), which `simLock` guards, and every check
  of an optional feature reads it there (`featureOff()`). The name is the exception: it is kept in
  `name` on `GameRoom`, which `simLock` also guards and `RoomName()` reads, since a training room
  has a name and no settings. Every full update carries them (see [WebSocket
  Protocol](websocket.md#websocket-protocol)). A training room has none, and every feature on,
  except a [stepped room](training-step.md#stepped-rooms), which keeps the `itemDrops`, `itemKinds`,
  `itemDropIntervalSec`, `suddenDeath`, `teams` and `disabledFeatures` it was created with; its
  updates carry no settings either, and nobody can change them. The [game
  master](match-settings.md#game-master) can change every one of them while the room runs (see
  Changing the settings in [match-settings.md](match-settings.md)), `teams` included (see Changing
  teams under Teams in [match-settings.md](match-settings.md)). The map is no setting: the game
  master chooses a new one with `mapType` in a change, a one-off choice that `settings` never
  carries, so an unrelated change never undoes a rotation.
- **Between rounds**: a match room in `waiting`, `round_over`, `match_over` or `paused`.
- **Next round**: the moment the wait of `round_over` or `match_over` ends, also when a resume or
  the loss of the pause's holder ends it early.
- **Pending settings**: settings that the game master changed during the rounds of a match, which
  wait for the next round (`pendingSettings` on `GameRoom`, guarded by `simLock`).
- **Pause**: the phase `paused`, in which a match room waits for its game master before the next
  match.

The optional features. Their names are published in requests and updates, so a name is never removed
or reused:

| Name | Match only | Off means | Checked in |
|---|---|---|---|
| `comeback_shields` | yes | No player starts a round with a comeback shield. | `giveComebackShields()` |
| `item_vote` | yes | The next item's kind is drawn as in free play, and there is no vote. | `restartItemDrops()`, before `openVote()` |
| `awards` | yes | `match` carries no awards at `match_over`. | `matchAwards()` |
| `jump_pads` | no | A pad throws nobody up and raises no `jump_pad_used`. | `Handle()`, which skips `ResolveJumpPads()` |
| `spikes` | no | Spikes kill nobody. | `Handle()`, which skips `ResolveSpikes()` |
| `crumbling_platforms` | no | No platform is set off, so each stays solid. | `ResolveCrumbles()`, told by `Handle()` |

A hazard that is off keeps its place in the map's layout, since bots train on the maps: turning it
off changes what it does, not the layout.

| Item | Location |
|------|----------|
| `match` struct, `advanceMatch()`, times | [match.go](../../../backend/pkg/server/match.go) |
| `smallerTeam()` (the team of a join), `setTeamLocked()` (the rules of a change of team), `switchTeam()` (a player switches), `movePlayerTeam()` (the game master moves a player), `applyQueuedTeams()` (the switches made during a round, at the start of the next), `fillEmptyTeam()` (the start of a match), `splitTeams()` (the random split when teams are turned on), `clearTeams()`, `winTeamRound()`, `winTeamMatch()` | [match.go](../../../backend/pkg/server/match.go) |
| `changeTeams()` (a change of `teams` in a match room), `applySettings()`, `applyPendingSettings()` | [settings.go](../../../backend/pkg/server/settings.go) |
| `lavaRoseAt()` (when the lava of a round or of a stepped room's episode begins to rise), `lavaInfo()` (when and where it rises), `resolveLava()` (where it is now) | [match.go](../../../backend/pkg/server/match.go) |
| `ResolveLava()` (whom it kills) | [lava.go](../../../backend/pkg/server/game_objects/lava.go) |
| `restartPlayers()` (clears the arrows and the item, places the players) | [game_room.go](../../../backend/pkg/server/game_room.go) |
| `MatchStateInfo` (the state clients get) | [api_types.go](../../../backend/pkg/server/types/api_types.go) |

`applyEvent` calls `advanceMatch()` after every game tick, when all deaths of that tick have
happened. It works out the phase from the players and the sim clock:

| Phase | Ends | Then |
|---|---|---|
| `waiting` | Two players are in the room | A new match, with the `countdown` of round 1 |
| `countdown` | After 1.8 s | `playing`, the same round |
| `playing` | At most one player lives (with teams, players of at most one team), or 60 s have passed | `round_over`, or `match_over` if that win was the last one needed |
| `round_over` | After 3 s, so that the client's [replay](../frontend/effects.md#replay-replayjs) of the winning kill fits | The `countdown` of the next round |
| `match_over` | After 6 s, unless the game master pauses it first | A new match, with the `countdown` of round 1, or `waiting` with fewer than two players. A pause makes it `paused` |
| `paused` | When the game master resumes, or the game master that paused no longer holds the role, has left, or has had no connection for 30 s | What the end of `match_over` does |

- **Score**: the one living player wins the round, or with teams the one team with living players.
  If nobody lives, or the 60 s ran out with several alive (with teams, players of both teams), the
  round is a draw and nobody scores. The limit keeps players who hide, or whose connection is lost,
  from holding everyone else dead. Kills after the round change no wins.
- **Map rotation**: in a room with map rotation (`mapRotation` on `POST /api/createGame`), the start
  of every round but the room's first, also of the first round of a later match, draws a map with
  the room's random source: any of the server's maps but the one just played, all equally likely.
  The map the room was created with is that of its first round. The room, as every room that is not
  a training room, reads all maps when it is created, so a round starts and the game master changes
  the map without reading a file, and it cannot be created if they differ in [canvas
  size](maps.md#maps). `changeMap()` draws the map, and `setMap()` takes the old map's blocks out of
  the room with their event subscriptions and puts the new map's in, before the players are placed.
  The [object manager](rooms.md#object-management) is the one owner of the room's map
  (`CurrentMap()`), and holds its lock while it swaps it, so a join, a rejoin or a state request can
  read the map while a round starts. The start of a round sends a full update, which carries the new
  blocks and their `mapTheme` (see [WebSocket Protocol](websocket.md#websocket-protocol)). A room
  without map rotation keeps its map. The game master can turn map rotation on and off (see Changing
  the settings).
- **Sudden death**: from 40 s to 60 s after `playing` began (`lavaDelay`, `roundTimeLimit`) the
  surface moves evenly from the lower wrap line of the room to the upper one, from `y` 640 to -40 at
  34 px/s on today's maps.
  - A living player whose centre is below the surface after a tick dies. So does one that has
    wrapped across the lower edge since the lava began to rise, wherever the surface is: the wrap
    happens inside the player's own move, and would otherwise carry it over the lava.
  - It is a death like any other, with the `cause` `lava`, and nobody gets a kill for it. A
    [shield](items.md#item) and its grace save from it, but the lava is still there after that.
  - Arrows and an item below the surface stay as they are, and no new item appears until the next
    round.
  - The lava is gone when the round is over. If it reaches the last living players in the same tick,
    they all die and the round is a draw. Without sudden death there is no lava.
  - **In a stepped room** created with `suddenDeath`, which has no rounds, the lava rises in every
    episode instead: from `lavaDelaySec` (default 40) after the room's last reset, or its creation,
    for 20 s at the same speed, from the same lower wrap line to the same upper one, where its
    surface then stays until the next reset (`lavaRoseAt()`, from `episodeStart`, which `reset()`
    sets). It kills as in a round, with a `player_died` of cause `lava` that `playerStats` counts as
    a death, and no item appears after it has begun to rise until the next reset. Each step result
    carries it in `lava` (see [Training Step API](training-step.md#training-step-api)).
- **Starting a round** starts its countdown. It places every player, alive, at a spawn location with
  4 arrows and no key held, and leaves no arrows on the map, nor an [item](items.md#item) in the
  arena or with anybody. Starting a match also clears the wins and the player stats (kills, deaths,
  self-kills and action counts). The stats otherwise add up over the match.
- **Comeback shields**: then, in a room with item drops, whatever kinds it drops, every player with
  at least 2 wins fewer than the player with the most (`comebackWinsBehind`), or with teams every
  player of a team that far behind the other, gets a shield (`giveComebackShields()`,
  `GiveShield()`). It is an ordinary one, in `fx`, that saves from one death. Who turned items off
  wants none. So at 2 to 0 the player with 0 wins has one, and at 2 to 1 nobody does. The start of
  the next round takes it away, used or not, and gives it again only to a player still 2 behind, so
  a player never has more than one. Round 1 of a match has no wins, so nobody gets one then. With
  `comeback_shields` off nobody gets one.
- **During the countdown** the physics run as always, so a player placed in the air falls to the
  ground, and the aim follows the input. Of the keys the server only remembers which of A and D are
  held, and when the countdown ends a player that holds one walks (`EndCountdown()`). A press of W,
  S, Space or a mouse button is dropped, not saved up
  ([player_countdown.go](../../../backend/pkg/server/game_objects/player_countdown.go)). Dropped and
  remembered input sends no update. The 60 s of the round and the wait for its first item start when
  the countdown ends.
- **Entering `waiting`** clears the wins and places the player that is left the same way.
- **Respawn**: a death sets no respawn deadline, except while `waiting`, where the player respawns
  after 5 s.
- **Joining** in any phase but `waiting`, a player is dead until the next round.
- **Leaving**: while players remain, the round goes on or ends by who lives. A leave that brings a
  match in `countdown`, `playing` or `round_over` down to one player makes that player, dead or
  alive, the winner of the match at once, in `RemovePlayer`. With teams the same goes for a leave
  that empties a team: the other team wins the match at once, and a leave that empties no team
  changes nothing, so teams of three and one play on. So nobody escapes a loss by leaving and
  joining again. It adds no round win. It also ends a countdown, so that the players that are left
  can act.
- **Reset**: `POST /api/rooms/{id}/reset` is refused, since any player may call it and it would undo
  a lost round. It follows the room's mode now: a room that has become a match refuses it, also
  while a switch to free play waits for the next round, and one switched to free play takes it
  again. `resetFreePlay()` checks the mode in the same hold of `simLock` as the reset, so a switch
  cannot come in between.
- **Awards**: when a match is won, also by a leave, the server gives the awards once, from the stats
  of that moment (`matchAwards()`). Each goes to the one player in the room with the highest count,
  so a player that has left gets none. With a tie for the highest count, or a count of 0, nobody
  gets it. With `awards` off there are none. They stay the same until `match_over` ends, also when a
  player leaves or goes on playing, and the next match starts its counts at 0.

  | `kind` | Most |
  |---|---|
  | `catches` | arrows caught |
  | `stomps` | kills by stomping |
  | `shots` | arrows shot |
  | `dashes` | dashes |
  | `self_kills` | self-kills |
- The server writes one log line per finished match, and none per round.
- **Pause**: `POST /api/rooms/{id}/pause` in `match_over` makes the phase `paused` (`pauseMatch()`),
  and `POST /api/rooms/{id}/resume` in `paused` ends it (`resumeMatch()`), as the end of
  `match_over` would (`endMatchOver()`). `paused` has no end time. It also ends in the first tick
  after the game master that paused it no longer holds the pause (`pauseHolderGone()`): the role has
  passed, it has left the room, or it has had no connection for 30 s (`GameMasterTimeout`), also
  when there is no candidate to take the role. During `paused` the room acts as in `match_over`:
  `match` keeps the winner and the awards, unless the game master changes the teams (see Changing
  teams under Teams in [match-settings.md](match-settings.md)), and a player that joins is dead
  until the next round. The pause keeps [pending settings](#matches) made in `match_over`, and its
  end puts them in effect. No item drops while it lasts, since it has no end time. Only the end of a
  match pauses. Teams may change during the pause, by a player's own switch and by a move of the
  game master (see Teams in [match-settings.md](match-settings.md)). Pausing and resuming send a
  full update at once.
