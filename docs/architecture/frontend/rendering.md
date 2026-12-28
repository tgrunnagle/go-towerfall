# Rendering: sprites, blocks and render order

> **Covers**: Sprites, the player sprite, blocks and the backdrop, the render loop and the render
> order.
>
> **Code**: in `frontend/public/`: [`Sprites.js`](../../../frontend/public/Sprites.js),
> [`PlayerPose.js`](../../../frontend/public/PlayerPose.js),
> [`BlockLayer.js`](../../../frontend/public/BlockLayer.js),
> [`MapPreview.js`](../../../frontend/public/MapPreview.js),
> [`RoomThemes.js`](../../../frontend/public/RoomThemes.js)
> and [`frontend/scripts/`](../../../frontend/scripts/)
>
> **Related**: [Game engine and state](engine.md), [Game objects and items](objects.md), [Effects,
> replay, kill feed, match score and sounds](effects.md), [Maps](../backend/maps.md)

## Sprites ([Sprites.js](../../../frontend/public/Sprites.js))

The art is PNG sheets in `frontend/public/sprites/`: `player.png`, `items.png`, `tiles.png`,
`crown.png`, `cues.png`, and a backdrop per room theme. They are at one image pixel per **art
pixel**, with every pixel fully opaque or fully transparent. An art pixel is drawn as 2×2 canvas
pixels in game coordinates (`ART_SCALE`), without smoothing. `FRAMES` names each sprite's rectangle
in its sheet. A backdrop has no frames: it is drawn whole. `player.png` and `items.png` are drawn by
hand. `scripts/generate-room-art.js` writes `tiles.png` and the backdrops, and
`scripts/generate-art.js` writes `crown.png` and `cues.png`, so a change made to those files by hand
is lost on its next run.

The shared `sprites` instance:

| Method | Purpose |
|--------|---------|
| `load()` | Starts loading the sheets, once, from `Game.initGame()` or the first `whenLoaded()`. A sheet that fails logs one error |
| `whenLoaded()` | Resolves once a sheet loads, never if it fails. Starts loading; used by the lobby's item icons and map preview |
| `isLoaded()` | Whether the named sheets can be drawn |
| `draw()` | Draws a frame, optionally mirrored, tinted or bigger |
| `tintedFrame()` | A frame multiplied by a colour, cached per frame and colour |
| `reset()` | Drops the tinted frames, from `GameStateManager.reset()` |

**Plain-shape fallback.** The game never waits for art. Until a sheet loads, or if it fails,
whatever needs it draws a plain shape: a circle with velocity and aim lines for a player (which
needs both `player.png` and `items.png`), a triangle or 'X' for an arrow, a ring with ticks for the
reticle, a disc with a fuse for a bomb, a blue shape with a point at the bottom for a shield, two
triangles that point opposite ways for a swap arrow item, a disc with a band for a bouncy arrow's
item, a half disc on a striped base for a mine, three strokes that fan out for a split arrow's item,
a little ghost for a ghost arrow's, a four-pointed spark for a blink arrow's item, a black disc in a
violet ring for a black hole's item, a loop with an arrowhead for a recall arrow's item, a boot with
a wing at its heel for feather boots, a red horseshoe with pale tips for a magnet, half a yellow
disc on a stem for the giant item, a hood over a cape for a cloak, a red box with a ribbon and a bow
for a hot potato, which looks like a present, a pale disc with two craters for the low gravity item,
a disc with a rim for an item of an unknown kind (also once the sheets are loaded), a coloured
square that shrinks for a shot cue, an outline of the player's circle for a catch cue, a flat green
polygon for a block, a plain colour for the backdrop.

`nginx.conf` serves `.png` with `Cache-Control: no-cache`, so browsers check for a new sheet on each
load and new code does not draw an old sheet.

## Player sprite ([PlayerPose.js](../../../frontend/public/PlayerPose.js))

The archer is 20×20 art pixels, centred on the player's position like its hitbox. They are drawn for
a player of the normal size, `PLAYER_RADIUS_PX` (20). For a [giant](objects.md#items) `drawArcher()`
draws the figure, its dash trail and its bow as many times bigger as the player's `rad` is. Legs
show how the player moves, and head, torso and bow show where it aims, so the two can face opposite
ways.

- **Legs** show a pose: idle, run (4 frames), rise or fall. They face the direction of travel, or
  the body's side when `dx` is 0.
- **Head and torso** face the left or right half of the aim (`bodySide()`). Within
  `PLAYER_SIDE_MIN_COS` of vertical they keep their last side.
- **Bow and arm** turn around the player's position to the nearest of 32 angles (`snapAim()`). While
  a shot is charging (`shotIndicator`, see [Shot cues](effects.md#shot-cues-playergameobjectjs)),
  the string is drawn back in three steps, the last at full charge (`bowPullStep()`), and over the
  last `SHOT_SHAKE_SEC` (0.3 s) before an over-charged shot breaks, the bow moves an art pixel up
  and down by turns every `SHOT_SHAKE_STEP_MS` (40 ms) (`bowShake()`).

**Pose rule** (`nextPose()`). A player that dashes (`dsh`) or has made an air move since it touched
ground (`jc` above 0) is in the air or about to be. A player that walked off a ledge has neither,
and `dy` alone misleads: it flickers between 0 and about 14 px/s on a standing player, and stays
within ±30 px/s for about 85 ms at the top of a jump. So the pose is worked out from the state, the
previous pose and the time:

1. `|dy|` above `PLAYER_AIRBORNE_SPEED_PX_SEC` (30) means airborne: rise or fall by its sign.
2. Within that range, a dashing player shows rise, also along the ground, and one with `jc` above 0
   keeps its last airborne pose, or rise if it had none. So neither ever shows idle or run.
3. After a dash or an air move, a player lands as soon as `dsh` is false and `jc` is back to 0. A
   player airborne without either, such as one that walked off a ledge, lands when `dy` goes from
   falling to within that range, or has stayed within it for `PLAYER_LANDED_AFTER_MS` (200).
4. A player that is not airborne runs when `dx` is not 0, and is idle otherwise.

A state without `dsh` counts as not dashing, and one without `jc` as 0.

## Blocks and backdrop ([BlockLayer.js](../../../frontend/public/BlockLayer.js))

`BlockLayer` draws the backdrop and every block once to an offscreen canvas, which `render()` copies
to the screen each frame. It redraws only when the blocks' points, the canvas size, the theme or
the cells taken by jump pads, spikes and crumbling platforms change, or the tile sheet or the theme's backdrop loads, so the periodic full update does not redraw
it.

**Theme.** `ROOM_THEMES` in [RoomThemes.js](../../../frontend/public/RoomThemes.js) lists the themes
a room can be drawn with. Each map of the server names one, which arrives as `mapTheme` in
`RejoinGameResponse` and in every full update, and goes to `setTheme()`. A full update carries the
theme of the blocks it carries, so the theme changes with them when a [match
room](../backend/matches.md#matches) with map rotation starts a round on another map.
`handleGameStateUpdate()` ignores the `mapTheme` of a full update older than the last full one it
applied, like its blocks (see [Order of updates](protocol.md#order-of-updates)). A name this client does not know, or none, gives
`DEFAULT_THEME`. `GameStateManager.reset()` forgets the theme. Until it is known the backdrop is
`BACKDROP_COLOR`, and until its sheet loads the theme's own `backdropColor`, which also fills the
edges that a shake uncovers.

**Backdrop.** 400×300 art pixels, the 800×600 px of every current map. A room of another size
stretches it. Its colours are pale, since arrows, the aim line and names are dark:
`generate-room-art.js` fails on one that is too dark.

**Tiles.** Each 20 px cell of a block is a 10×10 art pixel tile from the theme's row of `tiles.png`,
whose columns are `TILES` in Sprites.js. The server merges cells into rectangles, so one platform
can be several blocks: `tileCells()` gives a cell a top, such as grass or snow, only when no block
has the cell above it. It also puts decorations in some free cells above and below blocks. They are
only for show, and the choice depends on nothing but the cell's position, so every player sees the
same ones. `gridCells()` returns null for a block that is not a rectangle on the grid, and it gets a
flat fill instead.

**Jump pads and spikes.** The cells of a map that do something to a player, `jump_pad` and `spikes`
objects with the top left corner `x`, `y` and the size `w`, `h` of their cell (see
[backend/blocks-and-hazards.md](../backend/blocks-and-hazards.md#jump-pad-and-spikes)). They come in
full updates, like the blocks. Their tiles are the last columns of `TILES`, `JumpPad`, `JumpPadUp`
and `Spikes`, which `generate-room-art.js` draws from `PLAY_TILE_ART` in
[room-tiles.js](../../../frontend/scripts/room-tiles.js), the same in every theme's row, so a player
knows them on any map. `GameStateManager.drawWorld()` draws them each frame, after the block layer
and before every other object, and passes their cells to `BlockLayer.render()`, whose decorations
keep out of them. Until the tile sheet loads a pad is a grey foot under an orange plate, and spikes
are three grey triangles. On `jump_pad_used`, `handleJumpPadUsed()` opens the pad at the event's `x`
and `y`: it shows `JumpPadUp`, its plate up, for `JUMP_PAD_OPEN_MS` (250 ms), and the `jumpPad`
sound plays. The server does not send the event to the others while a cloak hides the player.

**Crumbling platforms.** A `crumble` object is a run of cells in one row that is solid until a
player has rested on it, then gone for a while (see
[backend/blocks-and-hazards.md](../backend/blocks-and-hazards.md#crumbling-platform)). Its state has
the corner points `pts`, like a block's, `gone`, and `goesMs`, the sim time at which it goes, or 0
while nobody has set it off. Unlike the blocks it changes, so `BlockLayer` does not draw it, and an
update carries it whenever it changes. `GameStateManager.drawWorld()` draws it each frame with
`CrumbleGameObject.drawCrumble()`, after the jump pads and spikes and before every other object, and
passes its cells to `BlockLayer.render()` too, whose decorations keep out of them. Its cells are the
theme's `CrumbleLeft`, `Crumble0` and `Crumble1` in turn, and `CrumbleRight`
(`CrumbleGameObject.cellTiles()`), with a crack through each cell, or plain brown cells with cracks
until the tile sheet loads. A theme without `crumbles` in `TILE_ART` gets its two top tiles in those
columns; the `cloud` theme draws its platforms as clouds, which keep out the cracks
(`crumbleCracks: false` in `ROOM_THEMES`) and are outlined in blue, unlike the soft, outline-free
clouds of its backdrop. A theme's `crumbleOutlineColor` replaces `CRUMBLE_OUTLINE_COLOR` for the
outline of one that is gone. While `goesMs` is ahead of the server's sim clock, worked out from
`simTimeMs` and the time since the update that carried its state, it shakes left and right by
`CRUMBLE_SHAKE_PX` every `CRUMBLE_SHAKE_STEP_MS`, also for a client that joined after it was set
off, as a full update carries `goesMs`. With reduced motion it does not shake. While it is gone only
its outline is drawn, and as it goes the `crumble` sound plays.

**Map preview.** `drawMapPreview()` in [MapPreview.js](../../../frontend/public/MapPreview.js) draws
the layout of `GET /api/maps` in the lobby: `B` as blocks, `J` and `S` with the same tiles, `C` as
crumbling platforms in place, one per run in a row, drawn as in the arena (`layoutCrumbles()`), and
any other character as open space.

## Rendering

### Render Loop

Once per display frame via `requestAnimationFrame` ([GameModule.js](../../../frontend/public/GameModule.js)):

```javascript
animate(timestamp) {
    if (!this.isRunning) return;
    const padChanges = this.updatePad();
    this.updateAim(timestamp);
    // isPadDash: whether the pad pressed a dash in this frame
    this.sendDirection(timestamp, { immediately: isPadDash });
    if (padChanges) this.sendPadChanges(padChanges, timestamp);
    this.updateCanvasScale();
    this.updateCursor();
    this.gameStateManager.render(this.ctx, timestamp);
    this.animationFrame = requestAnimationFrame(this.animate);
}
```

### Render Order ([GameStateManager.js](../../../frontend/public/GameStateManager.js))

Steps 1 to 3 are the world, which a kill can shake, and hold still as one picture (see [Kill
effects](effects.md#kill-effects-killeffectsjs)). During a [replay](effects.md#replay-replayjs) a
picture from before and its label are drawn instead. In a match the world is kept as a picture after
step 3, before the overlays.

1. Copy the cached backdrop and block layer, which covers the whole canvas, and tint it while a room
   effect lasts
2. Draw the jump pads and spikes, then the crumbling platforms, then render all other game objects
3. Render the lava over the blocks and all of these, then the animations, so that a death in it is
   seen
4. Draw spectator list - top-left
5. Draw the match score - top centre
6. Draw the banners of the room effects - top centre, below the match score
7. Announce the lava - centre, in the upper half
8. Draw the team-switch hint while the current player may switch teams, during a round only when it is
   dead (`drawTeamSwitchHint()`),
   then above it the pause hint for the game master (`drawPauseHint()`, see Pause under
   [GamePage](react-app.md#gamepage-pagesgamepagejs)) -
   bottom centre
9. Draw the item vote whenever this client only watches (`isWatching()`: a spectator, or a player
   that is dead), with votes only for a dead player - bottom centre, above the
   team-switch hint
10. Draw training info overlay, then the kill feed below it - top-right
11. Draw the countdown of a round - centre
12. Draw the reticle at the pointer, over everything else
