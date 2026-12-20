# Physics

> **Covers**: The physics constants, collision detection, the sim clock and extrapolation.
>
> **Code**:
> [`backend/pkg/server/constants/constants.go`](../../../backend/pkg/server/constants/constants.go),
> [`backend/pkg/server/geo/shape.go`](../../../backend/pkg/server/geo/shape.go),
> [`backend/pkg/server/game_objects/player_movement.go`](../../../backend/pkg/server/game_objects/player_movement.go),
> [`backend/pkg/server/game_objects/util.go`](../../../backend/pkg/server/game_objects/util.go),
> [`backend/pkg/server/game_objects/clock.go`](../../../backend/pkg/server/game_objects/clock.go),
> [`backend/pkg/server/simclock/simclock.go`](../../../backend/pkg/server/simclock/simclock.go)
>
> **Related**: [Game objects: the player](game-objects.md), [Arrows](arrows.md), [Blocks, jump
> pads, spikes and crumbling platforms](blocks-and-hazards.md), [Maps](maps.md), [Training step API
> and training mode](training-step.md)

## Physics System

### Constants

| Constant | Location |
|----------|----------|
| Physics constants (`AccelerationDueToGravityMetersPerSec2`, `MaxVelocityMetersPerSec`, `PxPerMeter`, `CollisionAngleThreshold`) | [constants.go](../../../backend/pkg/server/constants/constants.go) |
| Room constants (`RoomSizeMetersX`, `RoomSizeMetersY`, `RoomWrapDistancePx` and the rest of that block) | [constants.go](../../../backend/pkg/server/constants/constants.go) |
| Object state keys (the `State...` constants, such as `StateID`) | [constants.go](../../../backend/pkg/server/constants/constants.go) |

**Key values:**
- Gravity: 35 m/s² for players (`PlayerGravityMetersPerSec2`), 20 m/s² for arrows
  (`AccelerationDueToGravityMetersPerSec2`); both heavier than real
- Max velocity on each axis: 30 m/s for players (`MaxVelocityMetersPerSec`), 40 m/s for arrows
  (`ArrowMaxVelocityMetersPerSec`). A dash moves at 30 m/s, also on a diagonal
- Pixels per meter: 20
- Room size: the map's canvas, from its `view_size`: 800x600 px (40x30 cells of 20 px) for every
  shipped map (see [Maps](maps.md#maps)). The 800x800 px of `RoomSizePixelsX` and `RoomSizePixelsY`
  (`RoomSizeMetersX`/`Y`, 40 m) is not the room: it only bounds where a shot's press may click (see
  Shooting under [Player](game-objects.md#player)) and decides when an arrow is too far outside to
  live (see Wrap under [Arrow](arrows.md#arrow))
- World wrap: 2m beyond the canvas's edges
- Arrow launch speed: 15 m/s for a tap (`ArrowMinLaunchSpeedMetersPerSec`) to 40 m/s at full charge
  (`ArrowMaxLaunchSpeedMetersPerSec`)
- Arrow charge: full after 0.8 s (`ArrowMaxPowerTimeSec`); a charge held 1 s past full breaks
  (`ArrowOverchargeBreakSec`) and starts a 1 s shot cooldown (`ArrowBreakCooldownSec`); a release
  that fires starts a 0.5 s shot cooldown (`ArrowShotCooldownSec`)
- Crumbling platform: goes 0.5 s after a living player first rests on it (`CrumbleGoSec`) and is
  back 5 s later (`CrumbleBackSec`), once its place is free (see [Crumbling
  platform](blocks-and-hazards.md#crumbling-platform))

### Collision Detection

| Item | Location |
|------|----------|
| Shape interface | [geo/shape.go](../../../backend/pkg/server/geo/shape.go) |

Supported shapes: Circle, Line, Polygon

The player's response to solid objects is in
[player_movement.go](../../../backend/pkg/server/game_objects/player_movement.go). The solid objects
are the blocks and the [crumbling platforms](blocks-and-hazards.md#crumbling-platform) that are not
gone, read from the room's objects on every move, so a platform that has gone is passable from the
next move on. A player never ends a move overlapping a block:

- **Steps**: the player moves in steps of at most 10 px, half the normal radius, so a long tick
  cannot carry it through a wall.
- **Push-out**: after each step, the player is pushed out of the solids it overlaps, deepest first,
  away from the nearest point on the solid. Within 36° of an axis (`CollisionAngleThreshold`) the
  push and the stop are on that axis only, which gives a player footing on a platform's edge. Nearer
  the diagonal, the player slides around the corner and keeps its velocity. Two such corners that
  hold a [giant](items.md#item) from both sides stop it together as a surface does, so it stands on
  a gap of three blocks.
- **Ground**: touching a surface below resets the air moves, ends a commitment and forgets the side
  of the last wall jump, unless the player is moving up.
- **Dash end**: a move that passes the end of a dash is split there. The player moves to the end
  time without gravity, the end rule sets its velocity, and it falls for the rest of the time. So a
  dash covers the same distance whatever the tick length.
- **Wall jump end**: a move that passes the end of the 0.2 s without steering after a wall jump is
  split there in the same way, so the player turns back at the same place whatever the tick length.
- **Giant's end**: a move that passes the end of a [giant's](items.md#item) time is split there, and
  the rest goes on at the normal size.
- **Gravity change**: a move that passes the start or the end of the [low gravity](items.md#item) is
  split there too, and each part falls with its own gravity.
- **Key input** moves the player up to the time of the key with the same response, before changing
  its velocity.
- **World wrap**: a wrap that would land more than 10 px inside a block is blocked. The player keeps
  the coordinate it started the move with on that axis and stops there, near the wrap line 2 m
  beyond the room's edge. A wrap lands inside a block where a block on the opposite edge, solid up
  to the wrap line (see [Block](blocks-and-hazards.md#block)), is in the way, as for a player that
  crosses an edge beside a gap while moving sideways, or on a map with blocks outside its view,
  which no shipped one has. Key input applies the wrap too.
- **Resting state**: a player standing on the ground is reported with `dy` = 0 between ticks, since
  clients keep extrapolating from the last state they were sent. Its ticks still send updates, which
  live bots need to act.

### Extrapolation

Physics utilities: [game_objects/util.go](../../../backend/pkg/server/game_objects/util.go)

Position and velocity are extrapolated from the time since an object's last location update. That
`deltaTime` comes from the room's **sim clock**, never from `time.Now` directly:

- **Sim clock**: the per-room source of "now" for the simulation
  ([`Clock`](../../../backend/pkg/server/game_objects/clock.go), `Now() time.Time`). Every game
  object in a room reads the same one, for movement, gravity, arrow charge, the over-charge break
  and shot cooldown, the dash end and dash cooldown, the 0.2 s after a wall jump, the catch window
  and catch cooldown, the grace after a shield, the end of feather boots, of a magnet, of a giant's
  time and of a hot potato's fuse, the times of crumbling platforms, respawn deadlines, item drops
  and training episode duration. Room bookkeeping that is not simulation (activity tracking,
  spectator throttling, room age, response timestamps) keeps using real time.
- **Wall-clock room**: a room whose sim clock follows real time
  ([`simclock.WallClock`](../../../backend/pkg/server/simclock/simclock.go)): every room but the
  [stepped rooms](training-step.md#stepped-rooms). The clock reads the server's wall clock once,
  when the room is made, and then adds the monotonic time that has passed. So setting the server's
  wall clock back or forward, as a time sync does, changes no charge, cooldown or movement, and
  leaves the sim clock apart from the wall clock by that much for the rest of the room's life.
  Compare sim times only with each other.
- **Manual clock**: a sim clock that only moves when it is told to advance by a duration
  ([`simclock.ManualClock`](../../../backend/pkg/server/simclock/simclock.go), `Advance(d)`). It
  starts at the Unix epoch, so its `UnixMilli()` is milliseconds of sim time since the room was
  built; a player's shooting start time (`shts`), shot cooldown end (`shcd`), dash cooldown end
  (`dcd`) and catch cooldown end (`ccd`) are reported in that unit in a manually clocked room.

`GetExtrapolatedPosition` extrapolates arrows, and splits the move where the room's
gravity changes. A player's `GetState` uses the code that moves it on a tick (`moveTo` in
[player_movement.go](../../../backend/pkg/server/game_objects/player_movement.go)) without the
solids, so it splits the movement at the end of a dash, of the 0.2 s after a wall jump, of feather
boots or of a giant's time, or at a change of gravity, the same way.

Each tick:
1. Update position: `pos += velocity * deltaTime`
2. Apply gravity: `dy += gravity * deltaTime`, with the player's or the arrow's gravity, times 0.4
   during [low gravity](items.md#item) (none for a player while it dashes, and less while one with
   [feather boots](items.md#item) moves down; see Dash end under [Collision
   Detection](#collision-detection))
3. Cap velocity to the player's or the arrow's max on each axis
4. Check collisions (the move from step 1 is made in short steps; a contact cancels a player's
   velocity from steps 2-3, see Collision Detection, and grounds an arrow)
5. Apply world wrapping (players: unless a block is in the way)
