# Arrows

> **Covers**: The arrow: shooting it, flight, landing, picking up, catching, lifetime, the states it
> goes through, and its state keys. Special arrow kinds are in [Items: arrow kinds and low
> gravity](items-arrows.md).
>
> **Code**: [`backend/pkg/server/game_objects/arrow_game_object.go`](../../../backend/pkg/server/game_objects/arrow_game_object.go),
> [`backend/pkg/server/constants/constants.go`](../../../backend/pkg/server/constants/constants.go)
>
> **Related**: [Game objects: the player](game-objects.md), [Items: arrow kinds and low
> gravity](items-arrows.md), [Physics](physics.md), [Actions, data models and
> observation](../bot/actions-and-observation.md) (the bots read `own`)

## Arrow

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
  [mine](items.md#item), a bomb arrow that has not exploded yet, a blink arrow that has not moved
  its shooter yet, a black hole arrow or a recall arrow that is about to fly back. A swap, bouncy or
  split arrow that keeps its `kind` for one tick after a late tick can be picked up in that tick. It
  lies still, unless a black hole or a [magnet](items.md#item) pulls it
- Destroyed (`d=true`): used up, too far outside the room (see Wrap below), or lay too long (see Lifetime
  below).
  Removed from the game on its own next tick at the latest

**Wrap:** an arrow wraps at the room's edges like a player, at the wrap line 2 m
(`RoomWrapDistancePx`) beyond the map's canvas. It is destroyed as too far outside the room only
when one tick carries it more than 100 px (`ArrowDestroyDistancePx`) past the 800x800 px bound
(`RoomSizePixelsX`, `RoomSizePixelsY`, `isPastDestroyDistance`) before it wraps. On the left, right
and top of the 800x600 px canvas of every shipped map that is 60 px past the wrap line, and at the
bottom 300 px below the canvas (260 px past the wrap line). Only a long tick does that: at the
40 m/s cap, one of more than 75 ms (325 ms at the bottom).

**One use:** a player that picks up an arrow, catches it or is hit by it, also if a shield saves it,
marks it destroyed at once, and a destroyed arrow touches nobody. So one arrow gives one pickup, one
catch or one hit, also while it is still in the room.

**Launch speed:** the speed an arrow has when it is fired. It grows evenly with the charge time,
from 15 m/s (300 px/s, `ArrowMinLaunchSpeedMetersPerSec`) for a shot released at the press time to
40 m/s (800 px/s, `ArrowMaxLaunchSpeedMetersPerSec`) at full charge, 0.8 s after the press. An
arrow's velocity cap equals the fastest launch, so it never turns a shot off its aim; it only limits
how fast an arrow falls. A shot aimed at the shooter's own position has no direction, so its arrow
starts at rest. For the over-charge and the break, see [Player](game-objects.md#player).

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

**State keys** (`ArrowGameObject.GetState()`): `id`, `objectType` (`arrow`), `x`, `y` (the tail),
`dx`, `dy`, `llut` (the time of its last position update), `dir` (only while it flies with a
velocity, worked out at the time of the read; a bouncy arrow, or one that a magnet dropped, also
keeps the `dir` it landed with), `ag` (grounded), `d` (destroyed), `dAtX` and `dAtY` (where it was
used up or went too far outside the room), `own` (see below), `kind`, `arm` (an armed mine), `rch`
(the reach of its open black hole in px, otherwise 0), `bnc` (the bounces of a bouncy arrow, from
the first one on; see [Bounce](items-arrows.md)).
- **`own`**: the player ID of the shooter. A dropped arrow, and the one that replaces an arrow that
  hit a player, has the player that dropped it. Every arrow the server makes has one. Clients and
  bots tell from it whose arrow it is: the game client plays the arrow's sounds as that player's
  (`soundPlayerId()`), and bot2 reads it as `ArrowState.owner_id` and, together with the players'
  `team`, marks an arrow that can hurt the bot as an enemy's (`is_enemy_arrow()`, see [Actions, data
  models and observation](../bot/actions-and-observation.md)). A change to `own` breaks both.
