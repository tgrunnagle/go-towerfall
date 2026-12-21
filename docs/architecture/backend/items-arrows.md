# Items: arrow kinds and low gravity

> **Covers**: The swap, bouncy, mine, split, ghost, blink, black hole and recall arrows, and low
> gravity.
>
> **Code**:
> [`backend/pkg/server/game_objects/swap.go`](../../../backend/pkg/server/game_objects/swap.go),
> [`backend/pkg/server/game_objects/bouncy.go`](../../../backend/pkg/server/game_objects/bouncy.go),
> [`backend/pkg/server/game_objects/mine.go`](../../../backend/pkg/server/game_objects/mine.go),
> [`backend/pkg/server/game_objects/split.go`](../../../backend/pkg/server/game_objects/split.go),
> [`backend/pkg/server/game_objects/ghost.go`](../../../backend/pkg/server/game_objects/ghost.go),
> [`backend/pkg/server/game_objects/blink.go`](../../../backend/pkg/server/game_objects/blink.go),
> [`backend/pkg/server/game_objects/black_hole.go`](../../../backend/pkg/server/game_objects/black_hole.go),
> [`backend/pkg/server/game_objects/recall.go`](../../../backend/pkg/server/game_objects/recall.go),
> [`backend/pkg/server/game_objects/room_effects.go`](../../../backend/pkg/server/game_objects/room_effects.go)
>
> **Related**: [Items: kinds, explosions and player items](items.md), [Arrows](arrows.md), [Game
> objects: the player](game-objects.md), [Physics](physics.md)

**Swap:** a swap arrow that hits a player that does not catch it trades the places of that player,
the **target**, and the shooter. The hit kills nobody.
- **Keeps**: each player keeps its own velocity, held keys, air moves, dash and shot. Only the
  positions change (and for a [giant](items.md#item) sometimes its size).
- **No stomp**: a swap is not a fall, so the next stomp check skips both players, as after a room
  wrap.
- **No swap**: if the shooter or the target is dead at the end of the tick, also from a stomp, a
  blast or another arrow of the same tick, or if the shooter has left the room, nobody moves.
- **Arrow**: the hit uses up the swap arrow, and an ordinary one lies where the target was, also
  when nobody moves, so a swap costs the room no arrow. One that lands on a block becomes an
  ordinary arrow there. After a late tick it keeps its `kind` for one more tick, as a bomb arrow
  waits (see Explosion in [items.md](items.md)), but unlike a bomb arrow it can be picked up in that
  tick.
- **Shield**: a swap is no death, so a [shield](items.md#item) neither stops it nor pops. Each
  player keeps its own, and one that its shield saved earlier in the tick still swaps.
- **Caught**: the catcher gets the swap arrow item if its slot is empty (see Catching in
  [items.md](items.md)), and nobody moves.
- **Several in one tick** are applied one after another. Two players that hit each other at once end
  up where they were.

**Bounce:** a bouncy arrow bounces off the first three blocks it touches (`BouncyArrowBounces`), and
the fourth contact lands it.
- **At a bounce** its velocity is mirrored on the side of the block it hit, and it keeps 90% of its
  speed (`BouncyArrowSpeedRatio`). Its tail moves to the place its tip touched, so it points away
  from the block, and it flies on for the rest of the tick. One tick can have several bounces, as in
  a corner. At the end of a tick no part of a flying one is in a block.
- **Which side** it hits is where its line first enters a block. A side that lies against another
  block does not count, so it does not bounce off the joint between two blocks of one floor.
- **Its shooter** is safe until the first bounce, as from any arrow of its own. From then on the
  arrow kills the shooter too, which gets a death and no kill for it, and which can catch it. On a
  late tick only the part of the way after the first bounce counts for the shooter.
- **State**: `bnc` is the number of bounces so far. It is missing before the first one, and on every
  other arrow.
- **Landed** it is an ordinary arrow: `kind` is empty, and anybody can pick it up. Its state keeps a
  `dir`, unlike that of other landed arrows except one that a magnet dropped, since it can have bounced in the tick it landed. After
  a late tick it keeps its `kind` for one more tick, for the same reason as a bomb arrow waits.
- **Caught**: the catcher gets the item, with all three bounces, if its slot is empty (see Catching
  in [items.md](items.md)).

**Mine:** an arrow with the kind `mine` becomes a mine when it lands on a block. One that hits a
player kills it like an ordinary arrow and leaves no mine, and one that is caught gives the catcher
the item. `ResolveBlasts` checks the mines after every tick.
- **Arming**: a mine ignores players for 1 s (`MineArmTimeSec`) after it landed. Then it is armed,
  and its `arm` is true.
- **Going off**: an armed mine explodes at the first check that finds the centre of a living player
  within 50 px (`MineTriggerRadiusPx`) of its `x`, `y`, its shooter included, also one that was
  there before it armed. A teammate of its shooter does not set it off. The blast is that of a bomb
  arrow, with the same reach and kill credit. It does not set off other mines.
- **Pickup**: nobody can pick up a mine.
- **Spawning**: a landed mine occupies a spawn location near it, as a living player does, so players
  spawn there only if no location is free (see [GameRoom](rooms.md#gameroom), Spawn locations).
- **End**: a mine that exploded is an ordinary landed arrow (`kind` empty, `arm` false), and so is
  one that nobody set off within 30 s (`MineLifetimeSec`) of its landing. Either then lies for
  another 15 s (`ArrowLandedLifetimeSec`). `Reset()` and the start of a round remove mines with all
  other arrows.
**Split shot:** a player that holds a split arrow fires three arrows at once, for one arrow of its
own.
- **Where they fly**: the middle one where the player aimed, and one 12 degrees to each side
  (`SplitArrowAngleDeg`), all from the same place at the same speed. Each is an arrow of its own: it
  hits, is caught, lands and is picked up like any other. A player that several of them touch in one
  tick dies once, and a [shield](items.md#item) absorbs them all.
- **The item** is on the middle arrow only (`kind`), so only a catch of that one passes it on. Once
  it has landed it is an ordinary arrow, after a late tick one tick later.
- **The other two** vanish 10 s of sim time after they landed (`SplitArrowExtraLifetimeSec`) if
  nobody took them, sooner than other arrows (see Lifetime under [Arrow](arrows.md#arrow)).
  The arrow that takes the place of one that hit a player (see Dropped arrow under
  [Arrow](arrows.md#arrow)) vanishes in the same way.

**Ghost:** blocks do not stop a ghost arrow. It flies as any arrow otherwise: it wraps at the room's
edges, hits and is caught like one, and spares its shooter.
- **Turning solid**: 2 s after the shot (`GhostArrowDurationSec`), on the room's sim clock, it turns
  into an ordinary arrow in flight (`kind` empty) at the first place on its way where it touches no
  block, neither crossing a side of one nor lying inside it. Until then it stays a ghost. Its way in
  a tick is checked in steps of at most its length, so on a late tick it can turn solid and land
  within that tick.
- **Caught** while a ghost, it gives the catcher the item if its slot is empty (see Catching in
  [items.md](items.md)).

**Blink:** a blink arrow teleports its shooter to where it lands on a block, or to the player it
hits.
- **Landing**: the shooter goes to the nearest place on the arrow's way where a player fits among
  the blocks. The server tries where the arrow lies, and then places back along the way it flew, 1
  px apart (`BlinkArrowStepPx`), across room wraps too. It keeps the way of the last 500 ticks.
- **Fits**: a player fits at a place if pushing it out of the blocks there by at most its radius
  leaves it clear, and it goes to the pushed place. An arrow lies closer to a floor, wall or ceiling
  than that, so the shooter appears beside it, also after a level shot from a floor. Where no push
  fits, as in a gap lower than a player, it goes further back.
- **Hit**: the player that it hit dies as from any arrow, and the shooter goes to where that player
  was. A [shield](items.md#item) that saves the player does not stop the teleport.
- **The shooter** stops there: its velocity is zero, and its dash and wall jump lock end. It keeps
  its air moves, the keys it holds, its shot and its catch window. A held A or D does not walk it on
  until pressed again, except that a committed shooter follows the keys it holds when it lands, as
  after any commitment. The next stomp check skips it, as after a room wrap. Other players can
  overlap it.
- **No teleport**: if the shooter has died since it shot the arrow, also if it has respawned, or has
  left the room, nobody moves. A swap arrow, unlike this, asks only whether its shooter is alive.
- **Arrow**: a landed one lies there as an ordinary arrow (`kind` empty). Nobody can pick it up
  before it has moved its shooter. After a late tick it waits like a bomb (see Explosion in
  [items.md](items.md)). One that hit a player is used up as by any hit. One that a long tick
  carries too far outside the room without landing (see Wrap under [Arrow](arrows.md#arrow)) is
  destroyed and moves nobody.
- **Caught**: the catcher gets the blink arrow item if its slot is empty (see Catching in
  [items.md](items.md)), and nobody moves.

**Black hole:** a black hole arrow opens a black hole where it lands on a block, after a late tick
one tick later. One that hits a player kills it like an ordinary arrow, or a shield absorbs it, and
the arrow that lies in its place (see Dropped arrow under [Arrow](arrows.md#arrow)) opens the
hole there. One that is caught gives the catcher the item. `ResolveBlackHoles` runs the holes after
every tick.
- **Open**: for 2 s (`BlackHoleLifetimeSec`) from the check that opens it. Its centre is the arrow's
  `x`, `y`, and its reach 200 px (`BlackHoleReachPx`), which `rch` tells clients. Only the direct
  distance counts, not the one around the room's edge.
- **Players**: each living player whose centre is in reach, its shooter included, is accelerated
  towards the centre: 7200 px/s² there (`BlackHolePullPxPerSec2`), falling evenly to 0 at the edge.
  The pull velocity loses 6 times itself per second (`BlackHolePullDragPerSec`), so it settles at a
  speed that falls towards the edge, and it is never above 600 px/s (`BlackHoleMaxPullPxPerSec`), a
  dash's speed. Where that speed is below the walking speed, beyond 150 px, a player can walk out
  against it. Several holes add up.
- **Blocks** stop a pulled player as they stop its own move, and on an axis that one stopped the
  pull velocity is 0.
- **Escape**: a dashing player is not pulled, and its pull velocity is lost. A dash away from the
  centre from the outer half of the reach (100 px out or more) moves 90 px, and the player then
  moves on at 300 px/s, with the end rule's half dash or the key it holds, against a pull that
  starts again from 0 where it is weak, so it gets out.
- **End of the pull**: a player out of reach of every open hole has no pull velocity, so a player
  that leaves the reach, or whose hole closes, keeps only its own velocity. Death, a respawn,
  `Reset()`, the start of a round, a swap and a blink drop it too.
- **Arrows**: a landed arrow with no `kind` whose `x`, `y` is in reach slides straight towards the
  centre at 300 px/s (`BlackHoleArrowSpeedPxPerSec`) and stops there. It stops before its `x`, `y`
  would enter a block. Arrows in flight, mines, bomb arrows that have not exploded, other holes and
  items do not move.
- **Harmless**: the hole kills nobody.
- **Pickup**: nobody can pick up a landed black hole arrow, open or not. Two kinds lie unopened for
  a tick: one that landed on a late tick, and the arrow left in place of one that hit a player,
  which the room adds after `ResolveBlackHoles` has run. Each opens on the next tick.
- **End**: when its time is up the hole closes, and its arrow lies there as an ordinary landed arrow
  (`kind` empty, `rch` 0). `Reset()` and the start of a round remove holes with all other arrows.

**Recall:** a recall arrow flies back to its shooter after it landed. On its way out it is like any
arrow: one that hits a player kills it and is used up, and does not come back.
- **Waiting**: it lies where it landed for 0.5 s (`RecallArrowDelaySec`), with its `kind`, and
  nobody can pick it up, not even its shooter.
- **Return**: then it is an arrow in flight again (`ag` false). It flies at 25 m/s (500 px/s,
  `RecallArrowSpeedMetersPerSec`) straight towards where its shooter is, with no gravity, through
  blocks, and turns on each tick to follow the shooter. The way is the direct one, also when the one
  around the room's edge is shorter. On a late tick it leaves at its exact time, within that tick.
- **Kills**: on its way back it kills or is caught by any other player it touches, as on its way
  out, and that ends it. A kill is the shooter's.
- **Back**: once its tip touches the shooter it waits there for one tick, so that a player that it
  passed on a late tick is hit first (see Late tick in [items.md](items.md)). Then the shooter has
  one arrow more, and the arrow is used up. If the shooter has four already (`PlayerMaxArrows`), the
  arrow lies where the shooter is, as an ordinary one. `ResolveRecalls` does both.
- **End of the return**: 3 s after it left (`RecallArrowReturnSec`), or as soon as its shooter has
  died, also if it has respawned, or has left the room. From then on the arrow flies on under
  gravity, and it turns into an ordinary arrow as a ghost arrow does whose time is up: at the first
  place on its way where it touches no block. Its shooter cannot take it out of the air any more.
- **No return**: if the shooter has died since it shot the arrow, or has left the room, before the
  arrow leaves, it is an ordinary arrow where it landed, at once.
- **Caught**: the catcher gets the recall arrow item if its slot is empty (see Catching in
  [items.md](items.md)).

**Low gravity:** for 8 s of sim time from when its item is taken (`LowGravityDurationSec`), the
gravity of every player and arrow in the room is 40% of the normal one (`LowGravityRatio`): 14 m/s²
for players and 8 m/s² for arrows. Players in the air, arrows in flight, and players who join or
respawn meanwhile all fall that way.
- **Mid-tick**: a move that passes the start or the end is split there, as at the end of a dash (see
  [Collision Detection](physics.md#collision-detection)): it goes by the velocity at the start of
  each part, with the gravity of that part. The same holds for bouncy arrows, and for the gravity in
  the slack of the stomp check (see [Player](game-objects.md#player), Stomp).
- **Feather boots** multiply with it: their holder is pulled with 24% of the normal gravity while it
  moves down, and 40% while it moves up.
- **Again**: taking another one while it lasts makes it last 8 s from then.
- **End**: it ends after its time, at a `Reset()`, and at the start of a round.
