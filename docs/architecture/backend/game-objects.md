# Game objects: player and arrow

> **Covers**: The `GameObject` interface, the player (moves, dash, wall jump, stomp, shooting,
> catching, harm) and the arrow.
>
> **Code**: [`backend/pkg/server/game_objects/`](../../../backend/pkg/server/game_objects/),
> [`backend/pkg/server/constants/`](../../../backend/pkg/server/constants/)
>
> **Related**: [Items: kinds, explosions and player items](items.md), [Blocks, jump pads, spikes,
> crumbling platforms and bullets](blocks-and-hazards.md), [Physics](physics.md)

## Game Objects

### GameObject Interface

All game entities implement this interface.

| Item | Location |
|------|----------|
| `GameObject` interface | [base_game_object.go](../../../backend/pkg/server/game_objects/base_game_object.go) |
| `BaseGameObject` struct | [base_game_object.go](../../../backend/pkg/server/game_objects/base_game_object.go) |
| `GameObjectHandleEventResult` | [base_game_object.go](../../../backend/pkg/server/game_objects/base_game_object.go) |

### Player

| Item | Location |
|------|----------|
| `PlayerGameObject` | [player_game_object.go](../../../backend/pkg/server/game_objects/player_game_object.go) |
| Player constants | [constants.go](../../../backend/pkg/server/constants/constants.go) |

**Properties:**
- Speed: 15 m/s (300 px/s) horizontal, 26.5 m/s (530 px/s) jump and fast-fall, 30 m/s (600 px/s)
  dash
- Gravity: 35 m/s² (`PlayerGravityMetersPerSec2`), stronger than an arrow's. A jump from flat ground
  rises about 200 px and lands about 1.5 s later
- Air moves: 2 (`PlayerMaxJumps`), each a jump or a dash, or 3 with [feather boots](items.md#item)
- Starting arrows: 4 (max 4), also after each respawn, whatever the player had when it died
- Respawn time: 5s (0 in training with instant respawn)
- Respawn (for a match room see [Matches](matches.md#matches)): death records a respawn deadline on
  the room's sim clock (death time + respawn time); the player respawns on the first game tick at or
  after it. There is no timer: a dead player stays dead until a tick sees the deadline. A respawn
  time of 0 respawns the player within the tick that killed them. `Reset()` clears a pending
  deadline. The respawn location avoids living players and landed mines when the map has a free one
  (see [GameRoom](rooms.md#gameroom), Spawn locations).
- Death: an arrow in flight shot by another player, or the player's own [bouncy
  arrow](items.md#item) after its first bounce, kills on contact, unless the player catches it (see
  Catching below) or it is a swap arrow (see [Item](items.md#item)), and so do a stomp (see Stomp
  below) and the blast of a bomb arrow, a mine or a hot potato (see [Item](items.md#item)) and the
  [lava](matches.md#matches) of a match with sudden death, which cannot be caught. So do
  [spikes](blocks-and-hazards.md#jump-pad-and-spikes). A [shield](items.md#item) saves the player
  from any of them once. A player dies at most once per tick: the first arrow that touches it, in
  the order the arrows entered the room, gets the kill, and the player takes no further part in that
  tick, also when it respawned at once. Other arrows that touch it fly on.
- Bounding shape: Circle (radius `rad`, 20 px, or 40 px for a [giant](items.md#item)), for arrows,
  stomps, pickups and blocks alike. Players pass through each other, except for a stomp
- **Harm**: one check says whether a player can harm another (`CanHarm()` in
  [teams.go](../../../backend/pkg/server/game_objects/teams.go)): always, unless the two are
  [teammates](matches.md#matches). Arrows, stomps, blasts, mines and hot potatoes all ask it. An
  arrow of any kind flies through the shooter's teammates, which cannot catch it either. A teammate
  does not stomp. A blast spares the teammates of its killer, and a mine does not react to those of
  its shooter. A hot potato is not passed to a teammate. What can kill its own shooter, such as its
  blast or its bouncy arrow after a bounce, still does. Black holes, the landing of a giant and low
  gravity move everyone, teammates too, and spikes and the lava kill everyone. Without teams
  everybody can harm everybody else

**Moving:** the server tracks which of W, A, S and D each player holds, and nothing about other
keys.
- **Steering**: A and D set `dx` to 15 m/s left or right, and releasing them sets it to 0. With both
  held the one pressed last wins, and releasing it gives the other one back. A repeated key-down of
  a held key sets `dx` again (a wall may have zeroed it) but does not make it the last pressed.
- **Air move**: a jump (W) or a dash (SPACE). A player has `PlayerMaxJumps` (2) of them until it
  next touches ground, or `FeatherBootsAirMoves` (3) while it wears [feather boots](items.md#item).
  `jc` counts them. Touching ground resets it to 0 at once, also during a dash, so a dash along the
  ground followed by a jump leaves one. A stomp resets it too. A wall jump sets it to 1 (see below).
- **Dash**: a short burst at a fixed velocity with no gravity: 30 m/s for 0.15 s
  (`PlayerDashDurationSec`), so 90 px. SPACE starts one if the player has an air move left and no
  dash cooldown is active; otherwise the press is dropped. Its release does nothing.
  - The direction comes from the held keys: the winning one of A and D, plus W for up and S for
    down, scaled to unit length. When they give none, it is the player's aim (`dir`).
  - The **dash cooldown** lasts 0.5 s from the start of the dash (`PlayerDashCooldownSec`): `dcd` is
    its end.
  - A dash ends at its exact end time, or at once when surfaces have stopped the player on every
    axis the dash moves along.
  - **End rule**: the velocity becomes half the dash velocity, with 0 on an axis that a surface
    stopped. Then, unless the player is committed, `dx` follows the held A or D, or is 0 with
    neither.
  - During a dash, A, D and S only update the held keys. W beside a wall is a wall jump (see below);
    otherwise, with an air move left, it ends the dash by the end rule and then jumps. Aiming and
    shooting work as usual, and an arrow kills a dashing player like any other.
- **Committed**: `jc` has reached the player's air moves (`PlayerMaxJumps`, or
  `FeatherBootsAirMoves` with [feather boots](items.md#item)), after a double jump as well as after
  a dash. The player cannot steer until it lands, makes a wall jump or loops through the room (see
  below): it keeps the `dx` it had when it committed, or the one its dash ended with, and A and D
  only update the held keys. Gravity and walls work as usual, so a player that meets a wall falls
  straight down. When ground ends the commitment, `dx` follows the held A or D, or is 0; during a
  dash the end rule does that instead.
  - **Loop**: a committed player that wraps across the top or bottom edge the same way as its last
    such wrap, with no landing (a stomp included), respawn or swap in between, has crossed the whole
    room. That ends the commitment as a wall jump does: `jc` becomes 1, which leaves one air move,
    or two with [feather boots](items.md#item), and `dx` follows the held A or D, or is 0 (during a
    dash the end rule does that). Otherwise a player falling through a gap with nothing under it
    would loop through the room, unable to steer out. The first wrap of a fall, out of the room,
    does not end it, nor does a wrap back the other way, a blocked one or one across a side edge.
    Each later loop ends a new commitment again.
- **Wall jump**: W in the air, with a block within 4 px (`PlayerWallJumpReachPx`) of the player's
  left or right, kicks it off that wall instead of a plain jump. It needs no air move, so a
  committed player can do it, and it ends a dash at once, without the end rule. On the ground W is
  always a plain jump. The room's wrap lines are not walls.
  - `dy` becomes 26.5 m/s up and `dx` 15 m/s away from the wall, and `jc` becomes 1. That ends a
    commitment and leaves one air move, which commits the player again, or two with [feather
    boots](items.md#item), of which only the last one does.
  - **Sides**: the side of the last kick does not count again until the player lands, on the ground
    or on another player. After a kick off a wall on its left, a player needs a wall on its right,
    so it can climb between two walls but not up one. With walls in reach on both sides, the one
    opposite the last kick counts; with no last kick the nearer one does, and the left one on a tie.
    At a wall that does not count, W is a plain jump, if an air move is left.
  - **No steering**: for 0.2 s after the kick (`PlayerWallJumpLockSec`), A and D only update the
    held keys, so a player that holds the key towards the wall still gets 60 px away. Then `dx`
    follows the held A or D, or is 0 with neither. A dash or a landing, a stomp included, ends the
    0.2 s early. So does a jump, which commits the player at the `dx` it has. With [feather
    boots](items.md#item) that jump leaves an air move, so `dx` then follows the held A or D, or is 0.
- **Fast-fall**: S in the air sets `dy` to at least 26.5 m/s down. It uses no air move and works
  while committed. On the ground it does nothing. The bots' control for it is called dive.
- **Pull**: an open [black hole](items.md#item) moves a player by a velocity of its own, apart from
  `dx` and `dy`, so the keys neither set nor drop it. `ResolveBlackHoles` moves the player by it
  after each tick, stopping at blocks and wrapping at the room's edges as above, and the player's
  own move is unchanged. A wrap across the top or bottom edge on that move counts as the player's
  own for the Loop rule.
- **Releasing the keys**: a death, a respawn, `Reset()`, the close of the player's last connection
  and a rejoin release every held key. The last two also set `dx` to 0 if the player can steer. In a
  stepped room connections release nothing. Respawn and `Reset()` also clear `jc`, the dash and its
  cooldown, and the side and the 0.2 s of a wall jump.

**Stomp:** a kill by landing on another player from above. After each game tick the room looks at
how every two players that lived through it moved relative to each other since the last check, as a
straight line (`ResolveStomps` in
[player_stomp.go](../../../backend/pkg/server/game_objects/player_stomp.go)). The first moment at
which they touch, when their centres are 40 px apart, decides, not where the tick ends, since two
players can close 24 px in a tick.
- **Conditions**: B stomps A when, at that moment, B's centre is at least 28 px above A's
  (`PlayerStompMinHeightPx`, so within about 45° of straight up) and B moves down relative to A, and
  B itself moved down at 5 m/s or more since the last check (`PlayerStompMinFallMetersPerSec`).
  Every other contact does nothing. "Relative to A" compares their speeds and leaves some slack for
  two players that fall together (8 px/s at a 20 ms tick): 1 px/s because in a wall-clock room each
  player reads the clock on its own, plus half of what gravity, low gravity included, adds to the
  speed since the last check, because an input between ticks, or the end of the 0.2 s after a wall
  jump, splits that player's move into shorter steps, which cover a little more. The slack stays
  below 5 m/s, so a fall that fast onto a standing player stomps at any tick length.
- **Giants**: with a [giant](items.md#item) the centres are as far apart as the two radii together,
  60 px, or 80 px for two giants. The 28 px grow in the same measure, to 42 and 56 px, so the angle
  stays the same. To grow or to shrink is not to rise or to fall.
- **Excluded**: players that overlapped at the last check already, and a player that respawned,
  crossed the room's edge or was moved by a swap or a blink (see [Item](items.md#item)) since then,
  which neither stomps nor is stomped in that check. Only the direct distance counts, not the one
  around the edge.
- **Death**: A dies as from an arrow, also while it dashes, is committed or has its catch window
  open, and B gets the kill. If two players stomp A at once it dies once, and the one that joined
  first gets the kill. A drops one arrow if it has any, out of its own count: an arrow that kills is
  used up and the dropped one replaces it, but a stomp uses up none.
- **Bounce**: B's `dy` becomes 20 m/s up (`PlayerStompBounceMetersPerSec`), which lifts it about 114
  px. A player that stomps two others at once bounces once. One that died in the same tick does not
  bounce, also when it respawned at once; if a stomp killed it, its own stomp still counts.
- **Counts as a landing**: B's `jc` becomes 0, and the side of its last wall jump is forgotten. A
  commitment, or the 0.2 s without steering after a wall jump, ends, and `dx` follows the held A or
  D, or is 0. A dash ends by its end rule. In every other case `dx` stays.

**Shooting:** a left-click press starts a charge (`sht` true, `shts` the press time) if the player
has an arrow and no shot cooldown is active; the release fires an arrow whose launch speed grows
with the charge time (see [Arrow](#arrow)). All times are on the room's sim clock, in milliseconds.
- **Full charge**: a shot held for at least `ArrowMaxPowerTimeSec` (0.8 s). Holding longer adds no
  speed.
- **Over-charge**: the time a shot is held past full charge.
- **Break**: when over-charge reaches `ArrowOverchargeBreakSec` (1.0 s), so 1.8 s after the press,
  the first game tick at or after that time ends the charge: `sht` goes false, no arrow is created,
  and the arrow count is unchanged. The tick reports the state as changed, so clients see it in the
  next broadcast. A release that reaches the server before that tick fires an arrow at full charge.
- **Shot cooldown**: the time after a release or a break during which a left-click press is dropped,
  active while the sim clock reads earlier than `shcd`. A release that fires an arrow starts a
  cooldown of `ArrowShotCooldownSec` (0.5 s): `shcd` becomes the release time plus 500 ms, one
  cooldown also for the three arrows of a split shot. A release that fires nothing, with no arrow
  left, starts none. A break starts a cooldown of `ArrowBreakCooldownSec` (1.0 s): `shcd` becomes
  the break tick's time plus 1,000 ms. A new player and `Reset()` set `shcd` to the clock's reading,
  so no cooldown is active.
- **Cancel**: a right-click while shooting ends the charge with no arrow, no arrow loss and no
  cooldown. It does not also start a catch.
- **Death** ends a charge the same way: a shot held through death is gone, with no break or cooldown
  on respawn.

**Catching** ([player_catch.go](../../../backend/pkg/server/game_objects/player_catch.go)): a
right-click press while the player is alive and not shooting opens the catch window, unless one is
open or a catch cooldown is active; then the press is dropped. The right button's release never does
anything. Times are on the room's sim clock.
- **Catch window**: the 0.15 s (`PlayerCatchWindowSec`) after a right click in which the player
  catches an arrow that touches it. `cth` is true while it is open.
- **A catch**: on a tick inside the window, another player's flying arrow that touches the player is
  destroyed instead of killing it, from whatever direction it comes, and raises one `arrow_caught`
  event. The player gets the arrow if it has fewer than 4; at 4 the catch still saves it and the
  arrow is lost. One window can catch several arrows. The player's own arrows pass through it as
  always, except for a [bouncy arrow](items.md#item) that has bounced, which it catches like any
  other.
- **Catch cooldown**: the time after a missed catch in which a new one cannot start. The press sets
  its end, `ccd`, to 0.75 s later (`PlayerCatchCooldownSec`), and a catch sets `ccd` to the time of
  the catch. So a window with a catch leaves no cooldown, and clicking without pause covers a fifth
  of the time.
- A left-click press that starts a shot ends the window, so an arrow then kills. The cooldown still
  applies.
- Catching works on the ground, in the air, while committed, during a dash and during a shot
  cooldown.
- A death and `Reset()` end the window and the cooldown, so neither outlives a respawn.

**State keys:** `x`, `y`, `dx`, `dy`, `dir`, `rad` (radius in px: 20, or 40 for a
[giant](items.md#item)), `h` (health), `dead`, `sht` (shooting), `shts` (shooting start time, sim
ms), `shcd` (end of the current or last shot cooldown, sim ms, same unit as `shts`), `ac` (arrow
count), `itm` (kind of the [arrow item](items.md#item) the player holds, or empty), `jc` (jump
count: the air moves used; touching ground or a stomp resets it to 0 and a wall jump sets it to 1),
`dsh` (dashing, worked out at the time of the read), `dcd` (dash cooldown end, sim ms, same unit as
`shcd`), `cth` (catch window open, worked out at the time of the read), `ccd` (catch cooldown end,
sim ms, same unit as `shcd`), `fx` (the active [player items](items.md#item): an object of kind to
the sim ms at which it ends, same unit as `shcd`, or 0 without an end), `clk` (true in what the
other players get of a player that a [cloak](items.md#item) hides, and false in the true state, also
of a cloaked player), `team` (the player's [team](matches.md#matches), 1 or 2, only in a match room
or a stepped room with teams, also in what the others get of it while it is cloaked)

### Arrow

| Item | Location |
|------|----------|
| `ArrowGameObject` | [arrow_game_object.go](../../../backend/pkg/server/game_objects/arrow_game_object.go) |
| Arrow constants | [constants.go](../../../backend/pkg/server/constants/constants.go) |

**States:**
- Flying: Line-segment collision, affected by arrow gravity (20 m/s²). Each tick's move is checked
  against the blocks in steps of at most the arrow's length, so a long tick cannot carry it through
  a wall, and the arrow lands at the first step that touches one. A [ghost arrow](items.md#item)
  passes through them for a while, and a [recall arrow](items.md#item) on its way back does too. One
  that a [magnet](items.md#item) dropped falls like any other but hits nobody, and a player with
  room that it touches picks it up. A tick that moves the arrow further than its length also hits
  another player anywhere along that move, even if the arrow has landed by the end of it, so a late
  tick cannot carry it past one
- Grounded (`ag=true`): Circle collision (10px radius), can be picked up unless it is a
  [mine](items.md#item), a black hole arrow or a recall arrow that is about to fly back. It lies
  still, unless a black hole or a [magnet](items.md#item) pulls it
- Destroyed (`d=true`): used up, too far outside the room, or lay too long (see Lifetime below).
  Removed from the game on its own next tick at the latest

**One use:** a player that picks up an arrow, catches it or is hit by it, also if a shield saves it,
marks it destroyed at once, and a destroyed arrow touches nobody. So one arrow gives one pickup, one
catch or one hit, also while it is still in the room.

**Launch speed:** the speed an arrow has when it is fired. It grows evenly with the charge time,
from 15 m/s (300 px/s, `ArrowMinLaunchSpeedMetersPerSec`) for a shot released at the press time to
40 m/s (800 px/s, `ArrowMaxLaunchSpeedMetersPerSec`) at full charge, 0.8 s after the press. An
arrow's velocity cap equals the fastest launch, so it never turns a shot off its aim; it only limits
how fast an arrow falls. A shot aimed at the shooter's own position has no direction, so its arrow
starts at rest. For the over-charge and the break, see [Player](#player).

**Lifetime:** a landed arrow that nobody takes vanishes 15 s of sim time after it landed
(`ArrowLandedLifetimeSec`), with an `object_destroyed` event. An extra arrow of a [split
shot](items.md#item) has 10 s. A [mine](items.md#item) has its own time, and 15 s more once it has
become an ordinary arrow. The time goes on while a magnet or a black hole moves the arrow.

**Dropped arrow:** a player killed with arrows left drops one where it died. It is grounded and at
rest from the start. So is the one that replaces an arrow that a [shield](items.md#item) absorbed,
or a swap arrow that hit. One that stands in for an extra arrow of a [split shot](items.md#item)
vanishes as that one would. One that stands in for a black hole arrow is a black hole arrow, which
opens the hole there, and lies there also when the player that it hit had no arrows.

**Special arrow:** an arrow fired by a player that held an [arrow item](items.md#item) has that
item's kind as its `kind`. With `bomb` it is a **bomb arrow**, which explodes once, with `swap` a
**swap arrow**, which trades places once, and with `bouncy` a **bouncy arrow**, which bounces before
it lands. With `split` it is the middle arrow of a **split shot**, whose other two arrows have none.
With `ghost` it is a **ghost arrow**, which passes through blocks. With `mine` it becomes a **mine**
when it lands, and its `arm` is true while that mine is armed (see [Item](items.md#item)). With
`blink` it is a **blink arrow**, which teleports its shooter once. With `blackhole` it is a **black
hole arrow**, which opens a **black hole** where it lands, and its `rch` is the hole's reach in px
while that is open, and 0 otherwise and for every other arrow. With `recall` it is a **recall
arrow**, which flies back to its shooter after it landed. The `kind` of every other arrow, of a bomb
arrow or a mine that has exploded, of a blink arrow that has hit or landed, of a mine whose time is
up, of a black hole that has closed, of a swap, bouncy or split arrow that has landed, of a ghost
arrow that has turned solid and of a recall arrow that has turned ordinary is empty.
