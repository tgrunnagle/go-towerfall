# Maps

> **Covers**: How maps are defined and loaded, and who reads them.
>
> **Code**: [`backend/pkg/server/game_maps/map.go`](../../../backend/pkg/server/game_maps/map.go),
> [`backend/pkg/server/game_maps/map_maker.go`](../../../backend/pkg/server/game_maps/map_maker.go),
> [`backend/pkg/server/game_maps/map_metadata.go`](../../../backend/pkg/server/game_maps/map_metadata.go),
> [`backend/pkg/server/game_maps/meta/`](../../../backend/pkg/server/game_maps/meta/),
> [`frontend/public/RoomThemes.js`](../../../frontend/public/RoomThemes.js)
>
> **Related**: [Blocks, jump pads, spikes and crumbling platforms](blocks-and-hazards.md),
> [Matches: rounds, phases and lava](matches.md), [Actions, data models and
> observation](../bot/actions-and-observation.md), [Rendering: sprites, blocks and render
> order](../frontend/rendering.md)

## Maps

| Item | Location |
|------|----------|
| `Map` interface | [game_maps/map.go](../../../backend/pkg/server/game_maps/map.go) |
| `CreateMap()` factory | [game_maps/map_maker.go](../../../backend/pkg/server/game_maps/map_maker.go) |
| Map metadata parsing | [game_maps/map_metadata.go](../../../backend/pkg/server/game_maps/map_metadata.go) |
| Map definition files | [game_maps/meta/](../../../backend/pkg/server/game_maps/meta/) |

Maps are defined as JSON metadata + ASCII layout files. The metadata (`MapMetadata` in
[map_metadata.go](../../../backend/pkg/server/game_maps/map_metadata.go)) has:
- `map_name`: the name players see.
- `theme`: the art the client draws the map with (see below).
- `layout_file`: the layout file, next to the JSON file in `meta/`.
- `view_size`: the canvas in cells of 20 px, `x` by `y`.
- `spawn_indices`: the spawn locations, as cells of the layout. Every shipped map has at least four,
  more than 100 px apart, so that a player at one does not
  [occupy](rooms.md#gameroom) another (`TestCreateMapFromFile_ShippedMaps_FourSpawnsApart`).
- `origin_index`: the cell of the layout at the canvas's top left corner. It must be (0, 0), as in
  every shipped map: `CreateMapFromFile` subtracts it from the spawn locations and `ViewLayout()`
  starts at it, but places the blocks, pads, spikes and crumbling platforms from row 0 and column 0,
  so any other origin would put the spawns and the map preview out of line with the blocks.

Layout format: 'B' = block, 'J' = [jump
pad](blocks-and-hazards.md#jump-pad-and-spikes), 'S' = spikes, 'C' = a cell of a [crumbling
platform](blocks-and-hazards.md#crumbling-platform), '.' or any other character = empty.
`GET /api/maps` sends each map's layout with `B`, `J`, `S`, `C` and `.`. A map with a run of fewer
than 4 `C` cells in a row does not load.

A shipped layout is exactly the view's size, and each cell on an edge of it is like the one on the
opposite edge: both `B`, or both not. No `C` is on an edge. A test checks all three
(`TestShippedLayouts_OppositeEdgesMatch`). Whatever leaves the room at one edge comes back at the
other, and a block on an edge is [solid up to the wrap line](blocks-and-hazards.md#block), so a
block on one edge only would block wraps there and leave a ledge out of sight, and a crumbling
platform, which does not reach past the edge, would leave a way around the wall it is part of. A
layout larger than the view would put blocks out of sight in the wrap area.

Eight maps are shipped. The Foundry (`foundry`, theme `castle`) is the one with jump pads, spikes
and a crumbling platform: two pads on its floor that lift a player to the ledges beside them, spikes
at each end of the floor, and in the middle of the floor a trapdoor of 6 cells, columns 17 to 22,
with nothing under it. A player that falls through it wraps around the bottom of the room and lands
on the platform in the middle. Cloud Castle (`cloud_castle`, theme `cloud`) is nearly all crumbling
platforms: two blocks of 8×2 cells, each with a spawn location at either end, 120 px apart so that
one player never holds both, and 14 clouds of 4 to 12 cells that go when stood on and come back 5 s
later, with no floor, so a player who runs out of clouds wraps around the bottom of the room. The
others have blocks only. Ready player one (`default`) is the simplest: one floor of 24 cells in the
middle of the room (row 15, columns 8 to 31), with two spawn locations above each half of it, and
open space all around, so a player who walks off it wraps around the room
(`TestCreateMapFromFile_Default_NarrowFloorInTheMiddle`). Bots train on the Foundry and Cloud Castle
as well as on the maps with blocks only: a run's [room settings](../bot/gym.md#stepped-vector-environment-gymstepped_envpy)
spread its rooms over the maps it names, with item drops, hazards turned off and sudden death in its
stepped rooms. A test checks that a player falling straight down from each spawn location of every
map lands on a block and passes no pad and no spikes on the way
(`TestCreateMapFromFile_ShippedMaps_FallFromSpawnMissesPadsAndSpikes`).

Most backend tests that build a room directly, as those of the items and of stomps do, use a map that
is not shipped, `testdata/flat.json` in
[game_maps/testdata/](../../../backend/pkg/server/game_maps/testdata/): a floor along the bottom of
the room. No request can name it, and it is in no rotation. Tests that create the room with a
request, as those of stepped rooms and training steps do, play on the shipped `default` map, so a
change of that map can break them.

Every map has the same canvas size, 40×30 cells (800×600 px), which a test checks
(`TestGetAllMapsMetadata_ShippedMaps_OneCanvasSize`): a room with [map rotation](matches.md#matches)
plays them all, and its players and arrows wrap to one canvas, that of the map the room was created
with.

The `theme` of the metadata names the art the game client draws the map with, a key of `ROOM_THEMES`
in [RoomThemes.js](../../../frontend/public/RoomThemes.js) (see
[frontend/rendering.md](../frontend/rendering.md#blocks-and-backdrop-blocklayerjs)). It changes
nothing in the game. The client draws a theme it does not know as its default one, so a test on each
side checks that every map names a known theme.

`CreateMapFromFile` merges `B` cells into rectangles with a greedy row-major scan (extend right,
then down) and creates one block per rectangle, in scan order. Rectangles match bot2's `MapEncoder`,
which reads each block as its bounding box. Then it creates one jump pad per `J` cell and one spikes
object per `S` cell, in row-major order, and last one crumbling platform per run of `C` cells in a
row, in row-major order, so a map without them builds as before. bot2 keeps jump pads, spikes and
crumbling platforms in its game state, and its observation shows them in a hazard patch: spikes,
jump pads and crumbling platforms that are set off, each 0 when the room's settings turn it off (see
[bot/actions-and-observation.md](../bot/actions-and-observation.md#egocentric-observation-observationegocentricpy)).
The rule-based bot does not read them, so it can walk into spikes. bot2 counts a crumbling platform
that is not gone as a block (see
[bot/actions-and-observation.md](../bot/actions-and-observation.md#game-state-modelsgame_statepy)).
