# Match settings, mode switches, teams and the game master

> **Covers**: Changing a room's settings, switching between free play and matches, teams, and the
> game master role.
>
> **Code**: [`backend/pkg/server/settings.go`](../../../backend/pkg/server/settings.go),
> [`backend/pkg/server/game_master.go`](../../../backend/pkg/server/game_master.go),
> [`backend/pkg/server/match.go`](../../../backend/pkg/server/match.go),
> [`backend/pkg/server/settings_handlers.go`](../../../backend/pkg/server/settings_handlers.go)
>
> **Related**: [Matches: rounds, phases and lava](matches.md), [Server, rooms and events](rooms.md),
> [HTTP API](http-api.md), [Bot players and the Bot Action API](bot-api.md), [WebSocket
> protocol](websocket.md)

**Changing the settings:** `PUT /api/rooms/{id}/settings` (see [HTTP API](http-api.md#http-api)) may
come at any time (`changeSettings()` in [settings.go](../../../backend/pkg/server/settings.go)). A
change that would disturb a round waits for the next one; the rest is in effect at once
(`applySettings()`). Each feature reads the settings in effect at its own check, so:
- **At once**: in free play, and in a match room in `waiting` or `paused`, a change is in effect
  when it is accepted, and drops any pending settings. A jump pad or spikes turned off act no more
  from the next tick. A crumbling platform already set off or gone when `crumbling_platforms` is
  turned off still goes and comes back; only new set-offs stop.
- **At the next round**: in a match room in `countdown`, `playing`, `round_over` or `match_over` a
  change becomes the pending settings, and the settings in effect stay as they are until the next
  round, so nothing about the round on changes: not its lava, its hazards, its items or the awards
  at its end. `applyPendingSettings()` puts them in effect at the next round, before `startRound()`
  and before `endMatchOver()` starts a new match (where `startMatch()` fills the teams and clears
  the wins) or enters `waiting`, so they hold in every step of the round's start: the map, the
  comeback shields and the item drops. A pause keeps them, and the resume applies them. The update
  of the tick that applies them is a full one (`fullUpdateOwed`).
- A second change replaces the pending settings. A change that equals the settings in effect cancels
  them, and one that equals them changes nothing.
- A new `roundsToWin` keeps the wins, and `match` carries it once it is in effect. The match ends at
  the next round win whose winner then has at least that many wins, so with first to 5 lowered to 2
  during a round in which a player has 3, that round still counts to 5, and the next round that
  player wins ends the match.
- Every room that is not a training room reads the maps of the rotation when it is created, also
  without map rotation, so turning it on later or choosing a map reads no file. Turning it off
  leaves the next round on the map the room is on.
- **A new map**: `mapType` in a change chooses one of the server's maps, named as on
  `POST /api/createGame`; a change without it keeps the map. At once (`chooseMap()`), the map's
  objects replace the old map's, the arrows and the item go, and every player is placed, alive, at
  one of its spawn locations, as at the start of a round. During the rounds of a match it waits with
  the pending settings, and `pendingSettings` carries it; at the next round it becomes
  `nextRoundMap`, which `startRound()` puts in place of a map that rotation would draw, so with map
  rotation on the chosen map is the next round's only. Entering `waiting` puts it in place at once,
  and the next round keeps it. A map chosen at once in `waiting` or `paused` is also the next
  round's. With a switch of mode the map goes with it: a switch to a match at once is placed on the
  map first, so round 1 counts down on it with the players held and rotation draws round 2, and a
  switch to free play, at once or at the next round, leaves the room on the chosen map.
- A room created with a `seed` refuses `itemDrops: true` in a change with 400, as
  `POST /api/createGame` refuses the two together (`validateSettings()`), so whoever picked the seed
  cannot turn items on later.
- Turning items on in a room that has none starts the wait for the first item at the change, with
  the new `itemKinds`. Turning them off leaves an item that lies in the room until it is taken, and
  drops no new one; without item drops there are no comeback shields either. A new interval or new
  kinds while items stay on leave the running wait as it is, and the next item is drawn from the new
  kinds.
- `roomName` renames the room at once in every phase, a round included, also when the rest of the
  change waits. A request without `roomName` keeps the name.
- The check of the game master, of the phase and the change are one hold of `simLock`, with
  `LockObject` taken inside it for the role, so the role or the phase cannot change in between. The
  rejoin, the create and the full update read the name under `simLock` too, so a rename races none
  of them. A change that changes nothing, neither the name, the settings in effect nor the pending
  settings, sends no update; any other sends a full update with the new `settings` and
  `pendingSettings`.

**Switching modes:** `roundsToWin` in a change may go from 0 to 1 to 10 and back (`startMatchMode()`
and `endMatchMode()`, called by `applySettings()`). The `match` pointer on `GameRoom` changes with
the mode, so `simLock` guards it too; `IsMatchRoom()` reads `matchRoom`, an atomic copy, for the
SIEM events, and whoever acts on the mode checks `match` again under `simLock`.
- **Free play to a match** is at once, as every change in free play: a new match starts, with the
  scores and the stats at 0. With `teams` the players are first split at random into two teams (see
  Changing teams under Teams below), so one change takes free play to a match of two teams. With two
  players the countdown of round 1 starts in the same hold, so the full update of the change shows
  it; with fewer the room waits for a second player.
- **A match to free play** takes effect at the next round, or at once in `waiting` or `paused`. The
  round on finishes as a round, with its `round_over`, and then, in place of the next round, the
  match ends, and with it its scores and its teams (every player's `team` becomes 0): every player is placed, alive, at a spawn location, as
  at the start of a round, and respawns after 5 s from then on. The next update is a full one
  without `match`. The choices of a match turn off with it: a change to free play must leave out
  `mapRotation`, `suddenDeath`, `teams` and the match-only features, as `POST /api/createGame`
  requires, which the window on the game page does.
- **The rule of respawn** of every player follows the mode at each death (`respawns()`, set at the
  join of each player), so players who joined before a switch, and bots, behave as those who joined
  after it. A player who joins during a match waits for the next round, as before.
- **Teams**: a room switched to free play has no teams, so a change to free play must leave `teams`
  out; `teams` with `roundsToWin` 0 gets 400 "teams requires roundsToWin or stepped", as on
  `POST /api/createGame`. A room switched to a match has teams when the change asks for them (see
  Changing teams under Teams below).
- `/api/rooms/{id}/reset` follows the mode (see Reset in [matches.md](matches.md)).

**Teams:** a match room with teams (created with `teams`, or switched to them by the game master)
plays two teams against each other. A player who joins is put on a team, and may then switch teams,
during a round for the next one, and the [game master](#game-master) may move any player, by the same rules. A
[stepped room](training-step.md#stepped-rooms) created with `teams` has teams too, with no rounds: a
join may name its team, and nobody switches (see Teams in a stepped room there).
- **Joining**: a player who joins goes to the smaller team, and to team 1 if both have as many
  players, also during a match, in which it waits for the next round as anybody does
  (`smallerTeam()`, in `newPlayerObject`). The sizes are those of the next round, with the queued
  switches done. A spectator has no team: a player who becomes one leaves
  its team, and a spectator who becomes a player goes to the smaller one (see [Role
  switch](rooms.md#role-switch)).
- **Switching**: a player sends `SwitchTeam` (see [WebSocket
  Protocol](websocket.md#websocket-protocol)) to move to the other team (`switchTeam()`).
  Outside the rounds (`waiting`, `countdown`, `round_over`, `match_over`, `paused`) it does so at
  once. While `playing`, dead or alive, the switch is queued (`QueueTeam()`): the player stays on its
  team, also in `round_over` or `match_over`, so the round is played, scored and replayed as it
  began, and changes team as the next round starts, before the comeback shields
  (`applyQueuedTeams()`). Until then `scores` has the new team as `nextTeam`, and another switch
  takes it back. A queued switch goes when its player leaves or spectates, and when the game master
  changes the teams. The choice is free, so a team
  may have more players than the other, as three against one. Only the last player of a team in the next
  round, with the queued switches done, cannot switch once a match is on, since a match needs both
  teams; while `waiting` anybody can. If a leave means that the queued switches would empty a team,
  the one of them who joined last stays on it. A switch in `round_over`, `match_over` or `paused`
  that would leave a team empty until the queued ones are done is queued too. A
  spectator cannot switch, nor can a player in a room without teams. A switch that is refused is
  dropped without an answer; one that is done sends a full update, with the new team in the player's
  state and in `scores`, or only `nextTeam` for a queued one. A switch in a countdown keeps the [comeback shields](matches.md#matches)
  that round started with: they go by the wins of the team the player had then.
- **Moving**: the game master puts any player of the room, itself, a person or a bot, on team 1 or 2
  with `PUT /api/rooms/{id}/players/{pid}/team` (see [HTTP API](http-api.md#http-api),
  `movePlayerTeam()`). A move obeys every rule of a switch: the queue during a round, the last player of a team,
  spectators and rooms without teams, the full update and the comeback shields. One function,
  `setTeamLocked()`, holds these rules for both, so they cannot disagree. A move to the team the
  player is on changes nothing and sends no update, also for the last player of that team, unless it
  takes back a queued switch. The check of the game master, of the player and the move are one hold of `simLock`,
  with `LockObject` taken inside it for the role and the player, so a role lost or a player gone
  meanwhile moves nobody. A move is no lock: a person may switch back with `SwitchTeam`. Rule-based
  bots read their team from each state, so they follow a move.
- **Changing teams**: the game master turns teams on or off in a match room with `teams` in a change
  of settings (see Changing the settings above), also in the same change as a switch from free play.
  The change follows the rule of the pending settings: in `waiting` and `paused` it is in effect at
  once, and in `countdown`, `playing`, `round_over` and `match_over` it waits for the next round, so
  the round on is played and scored as before. The wins of players and those of teams do not
  convert, so a change of teams clears the wins and starts a new match (`changeTeams()`, from
  `applySettings()`). At the end of `round_over` the next round is round 1 of a new match
  (`startNextMatch()`, in `advanceMatch()`, when `applyPendingSettings()` reports it), with all
  scores 0, the stats cleared and the [awards](matches.md#matches) counted afresh; at the end of
  `match_over` or of the pause the new match starts as always; in `waiting` the match starts once
  two players are in the room. A change in `paused` also drops the winner and the awards of the
  match that ended, which the scores no longer show. Turning teams on splits the room's players at
  random into two teams whose sizes differ by at most one (`splitTeams()`): it shuffles them with
  the room's random source (`spawnRand`, the one of the spawn locations and the map rotation, so
  rooms with different seeds can split the same players differently), and gives them team 1 and team
  2 in turn, so team 1 has the one more of an odd count. Turning it off takes every player off its
  team (`clearTeams()`), so the players' states carry `team` 0 and the scores none. Whoever joins
  after the split goes to the smaller team, as always. A spectator has no team. The change, the
  split and every other step are in one hold of `simLock`, as joins, leaves, switches, moves and the
  start of a round are, so none of them races it.
- **Teams stay as chosen**: a new match keeps the teams as they are, also when one is bigger. Only a
  team that has nobody gets the player of the other team that joined last (`fillEmptyTeam()`), so
  that a match always has both teams. So after both players of a team have left a match of two
  against two, the next match is one against one.
- **Rounds**: a round ends when at most one team has a living player, and that team wins it
  (`winTeamRound()`). The wins are those of the team, so a dead member scores with its team. A match
  is won by the first team to `roundsToWin` (`winTeamMatch()`). `match` names the team in
  `winnerTeam`, and `winnerId` and `winnerName` are empty (see [WebSocket
  Protocol](websocket.md#websocket-protocol)).
- **Harm**: nobody can harm a teammate (see Harm under [Player](game-objects.md#player)).
- **Awards** stay with players.
- **Not**: maps have no sides, so teammates spawn where anybody does, and a cloaked teammate is
  hidden like any other player.

## Game master

Each room has a game master, and only it may add and remove the room's bots, change the room's
settings, pause and resume a match room at the end of a match, and move players between teams (see
Pause under [Matches](matches.md#matches), and Changing the settings and Teams above). Implemented
in [game_master.go](../../../backend/pkg/server/game_master.go). The endpoints of the game master
in [settings_handlers.go](../../../backend/pkg/server/settings_handlers.go) share one check of the
request (`gameMasterRequestFor()`): the token, the room and whether the player is the game master,
in the order of the bot endpoints. For the settings, the pause and the resume,
`gameMasterRequest()` then refuses a training room (see the statuses under
[HTTP API](http-api.md#http-api) and [Bot players](bot-api.md#bot-players)).

- **Game master**: the player or spectator of a room who may manage its bots, change its
  [settings](matches.md#matches), pause a match at its end and move players between
  [teams](matches.md#matches). Not the owner of a room, which is the pod that holds it (see [Several
  Pods](concurrency.md#several-pods)), nor its creator, the client that the limit of open rooms
  counts (see [Client Limits](siem-and-limits.md#client-limits)).
- **Candidate**: who the role can pass to (`gameMasterCandidatesLocked()`): a player with an open
  connection that is no [bot player](bot-api.md#bot-players). Only while there is no such player, a
  spectator with an open connection. A bot player never is one, and in a training or stepped room a
  spectator never is: the room's client may drive it over HTTP without a connection, and whoever
  watches would take the role over after 30 s.

The server keeps no other role. A closed browser tab sends no exit, so its player or spectator stays
in the room without a connection, and the role also passes on after a time without one:

- The player who created the room is its game master from the start.
- The role passes to a random candidate when the game master exits (`RemovePlayer`), or has had no
  connection for 30 s (`GameMasterTimeout`). A creator that has not connected yet counts as without
  a connection from its join on. `runGameMasterChecks()` looks once a second, so the role passes 30
  to 31 s after the loss.
- Without a candidate, a game master that is still in the room keeps the role. After 30 s without a
  connection, the next candidate to connect gets it, which may be the same player.
- If the game master exits and there is no candidate, as when only bot players and people without a
  connection are left, the room has none. The next candidate to connect gets the role.
- A game master that switches between playing and spectating keeps the role, its rights and a pause
  that it holds (see [Role switch](rooms.md#role-switch)).
- A spectator that has the role keeps it when a player joins or connects. The role passes from it
  only as from a player.
- A player that lost the role and comes back is an ordinary player. A player that rejoins within 30
  s keeps it.
- Choosing and setting the role is one step, under `LockObject`, in the same hold that removes a
  player that exits. So two exits at the same moment leave exactly one game master, who is in the
  room.
- The role ends with the room. A reset of the room and a new match do not change it.
- A role that passes, or a game master that has had no connection for 30 s, ends a
  [pause](matches.md#matches) that it holds, and the next match starts.
- Every full update names the game master (`gameMasterId` and `gameMasterName`, see [WebSocket
  Protocol](websocket.md#websocket-protocol)), and a change of the role sends one at once.
- The room learns who has a connection from the server: after each change to `connectionsByRoom`,
  and under `serverLock`, the server hands it the set of players with a connection
  (`syncConnectedPlayersLocked()`), so the two never disagree, also when a connection moves to
  another player. It reads the wall clock for this, which tests replace (`withWallClock()`).
