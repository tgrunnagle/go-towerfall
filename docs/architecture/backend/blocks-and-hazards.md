# Blocks, jump pads, spikes, crumbling platforms and bullets

> **Covers**: Blocks and edge blocks, jump pads and spikes, crumbling platforms, and the bullet.
>
> **Code**:
> [`backend/pkg/server/game_objects/block_game_object.go`](../../../backend/pkg/server/game_objects/block_game_object.go),
> [`backend/pkg/server/game_objects/tiles.go`](../../../backend/pkg/server/game_objects/tiles.go),
> [`backend/pkg/server/game_objects/crumble.go`](../../../backend/pkg/server/game_objects/crumble.go),
> [`backend/pkg/server/game_objects/bullet_game_object.go`](../../../backend/pkg/server/game_objects/bullet_game_object.go),
> [`backend/pkg/server/constants/constants.go`](../../../backend/pkg/server/constants/constants.go)
>
> **Related**: [Maps](maps.md), [Physics](physics.md), [Matches: rounds, phases and
> lava](matches.md)

## Block

| Item | Location |
|------|----------|
| `BlockGameObject` | [block_game_object.go](../../../backend/pkg/server/game_objects/block_game_object.go) |

Static geometry from the map layout: each block is one axis-aligned rectangle merged from adjacent
`B` cells, given as four corner points (top-left, top-right, bottom-right, bottom-left). Grid-based:
20px = 1 meter. Blocks never change. A [crumbling platform](#crumbling-platform) is solid like a
block but an object of its own, which does.

- **Edge block**: a block that touches an edge of the canvas is drawn as its cells (`pts`), but is
  solid past each edge it touches, up to the wrap line 2 m (`RoomWrapDistancePx`) beyond it
  (`NewEdgeBlockGameObject`, built by `solidCorners`). Players and arrows can be up to there, out of
  sight, before they wrap, so a wall that ended at the edge could be got around: a player could get
  under a floor at the bottom or onto a roof at the top, and from there past a full-height side
  wall, where it would fall and wrap for ever beside it. Collisions use the solid shape
  (`GetBoundingShape`); clients and bots get `pts` only, so they draw and see the same map as
  before. A block that already reaches the wrap line, or starts past it, keeps its own shape.

## Jump pad and spikes

| Item | Location |
|------|----------|
| `TileGameObject`, `ResolveJumpPads()`, `ResolveSpikes()` | [tiles.go](../../../backend/pkg/server/game_objects/tiles.go) |

- **Jump pad** (`jump_pad`): a cell of a map that throws up who touches it. A `J` in the layout.
- **Spikes** (`spikes`): a cell of a map that kills who touches it. An `S` in the layout.

Each such cell is one object of its own. Its state has the cell's top left corner, `x` and `y`, and
its size, `w` and `h` (20 px). Neither is solid and neither is a block, so players, arrows and items
pass through them, and an arrow lands on the block behind. They never change and handle no events,
so like the blocks they go out in full updates only.

- **Throw**: a living player whose circle overlaps a pad's cell after a tick, and that does not move
  up (`dy` is not below 0), gets a velocity of 30 m/s up (`JumpPadSpeedMetersPerSec`, the velocity
  cap). It keeps its `dx`. That counts as a landing, as a stomp's bounce does: the player gets its
  air moves back and a dash ends. It rises about 257 px, against 200 px for a jump. A player that
  jumps through a pad from below is not changed, and one that falls back onto the pad is thrown
  again. Each throw raises one `jump_pad_used` event, which a [cloak](items.md#item) hides from the
  others.
- **Spikes**: a living player whose circle overlaps the cell of spikes without 4 px on each side
  (`SpikesInsetPx`) after a tick dies, so that a player next to the cell, or whose circle ends where
  the cell begins, lives. Nobody gets a kill: `player_died` has an empty `killerID` and the `cause`
  `spikes`, and the [SIEM event](siem-and-limits.md#siem-events) has the cause `other`. A
  [shield](items.md#item) saves once; a player that stays in the spikes dies once its grace is over.
  As any death does, it leaves an arrow if the player had one.
- The checks run after a tick on the stored positions, so a walk, a fall, a dash and the pull of a
  black hole all count (see [Event System](rooms.md#event-system)).
- **Off**: with `jump_pads` off in the room's [settings](matches.md#matches) a pad throws nobody up
  and raises no `jump_pad_used`, and with `spikes` off spikes kill nobody: `Handle()` does not call
  `ResolveJumpPads()` or `ResolveSpikes()`. The cells stay in the map and in full updates, and
  players, arrows and items pass through them as before.

## Crumbling platform

| Item | Location |
|------|----------|
| `CrumbleGameObject`, `ResolveCrumbles()` | [crumble.go](../../../backend/pkg/server/game_objects/crumble.go) |

A crumbling platform (`crumble`) is an unbroken run of `C` cells in one row of a layout, at least 4
(`CrumbleMinCells`): a player is 2 cells wide and stands on the corners of a gap, so it never falls
through a gap of 1 cell, and only from the middle of one of 2. Its state has the corner points
`pts`, like a block, `gone` (bool), and `goesMs`, the sim time in ms, in the unit of `simTimeMs`, at
which it goes, or 0 while nobody has set it off. It is solid like a block until it is gone, for
players and arrows alike, and a wall to wall jump off.

- **Set off**: after a tick, a living player at rest on the ground whose contact with the platform
  is from above (see [Collision Detection](physics.md#collision-detection)) sets it off: `goesMs` is
  0.5 s later (`CrumbleGoSec`). The time runs on if the player leaves, as by jumping off at once. A
  touch of its side, as at a wall jump, or from below does not set it off.
- **Gone**: at `goesMs` the whole platform is gone: not solid, so players fall and arrows fly
  through. Every arrow that lay on it goes with it, a mine, an open black hole and a recall arrow
  that waits to fly back too, with an `object_destroyed` event each, and nothing explodes. An arrow
  lies on it when it has landed and the arrow, from its place, the tail, to its point along the way
  it flew as it landed, touches the platform, so an arrow stuck in a block beside the platform
  stays. An arrow that did not land from a flight of its own, such as one that a dying player drops
  at its centre, a radius above the ground, or one that a black hole or a magnet has moved since, or
  a recall arrow that lies at the feet of a shooter with no room for it, lies on it when its place
  is inside the platform or within 20 px of it.
- **Back**: 5 s after it went (`CrumbleBackSec`) it is back, not set off, unless a living player
  overlaps its place; then it waits until none does, so that nobody ends up inside it.
- **Updates**: each change goes out with the update of its tick, like that of any other object, and
  full updates carry the current `gone` and `goesMs`.
- **Restart**: a reset and the start of a round put every platform of the map back
  (`restartPlayers`).
- **Off**: with `crumbling_platforms` off in the room's [settings](matches.md#matches) no platform
  is set off, so each stays solid, a block in all but its `objectType`. A platform that is set off
  or gone already still goes and comes back (`ResolveCrumbles()` with `setOff` false).
- **Map**: no spawn location of a shipped map is straight above one, so nobody loses the ground at
  the start of a round, which a test checks (`TestCreateMapFromFile_CrumblingPlatforms`).
- Its times are on the room's sim clock, so two rooms with the same seed and inputs change the same
  platforms at the same sim times.

## Bullet

| Item | Location |
|------|----------|
| `BulletGameObject` | [bullet_game_object.go](../../../backend/pkg/server/game_objects/bullet_game_object.go) |
| Bullet constants | [constants.go](../../../backend/pkg/server/constants/constants.go) |

Fast projectile with short lifetime (0.1s, 1024px range).
