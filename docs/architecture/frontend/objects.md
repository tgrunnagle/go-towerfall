# Game objects and items

> **Covers**: The game object classes, each object, the dash and commitment, and items.
>
> **Code**: in `frontend/public/`: [`game_objects/`](../../../frontend/public/game_objects/),
> [`ItemKinds.js`](../../../frontend/public/ItemKinds.js),
> [`ItemIcon.js`](../../../frontend/public/ItemIcon.js),
> [`ItemVote.js`](../../../frontend/public/ItemVote.js),
> [`RoomEffects.js`](../../../frontend/public/RoomEffects.js)
>
> **Related**: [Game engine and state](engine.md), [Effects, replay, kill feed, match score and
> sounds](effects.md), [Items: kinds, explosions and player items](../backend/items.md)

## GameObject Classes ([game_objects/](../../../frontend/public/game_objects/))

Base class hierarchy with dual state management:

```
GameObject                        # Server/client state separation
├── ItemGameObject                # Item that bobs in place
├── TileGameObject                # Cell of a map, drawn by GameStateManager over the blocks
│   ├── JumpPadGameObject         # Jump pad, which opens when it throws somebody
│   └── SpikesGameObject          # Spikes
├── CrumbleGameObject             # Crumbling platform, drawn by GameStateManager over the blocks
└── GameObjectWithPosition        # Drawn position and direction
    ├── PlayerGameObject          # Archer + name + arrow icons + shot indicator
    ├── ArrowGameObject           # Grounded/flying arrow
    └── BlockGameObject           # Static polygon, drawn by BlockLayer
```

**State management pattern** ([GameObject.js](../../../frontend/public/game_objects/GameObject.js)):
- `serverState` - Authoritative state from server
- `clientState` - Local predictions and UI state (initialized via `defaultClientState()`)
- `getStatePreferClient()` - Returns client state if set, else server state
- `setServerState()` - Updates server state, and the time it arrived
- `setClientState()` - Updates client state
- `changeSounds()`, `soundPlayerId()` - The sounds of a change of server state, and the player who
  causes them (see [Sounds](effects.md#sounds-soundsjs))

**Drawn position** (`interpPosition()` in [GameObject.js](../../../frontend/public/game_objects/GameObject.js)):
- Each server update snaps the drawn position to the server's
- Until the next update, the position is extrapolated by `dx`,`dy` from when the update arrived
- Returns `{predictedX, predictedY}` for rendering

**Drawn direction** (`interpDirection()` in [GameObject.js](../../../frontend/public/game_objects/GameObject.js)):
- Current player uses client-side direction (immediate mouse and controller response)
- Other players take the server's `dir` at once, which `wrapAngle()` (Aim.js) wraps into [-π, π]
  in constant time, since the server accepts any finite direction
- An update without a `dir` keeps the last direction
- Arrow sprites do not use it: they point along the exact `dir` last received

## Individual Game Objects

| Class | File | Purpose |
|-------|------|---------|
| **PlayerGameObject** | [PlayerGameObject.js](../../../frontend/public/game_objects/PlayerGameObject.js) | Renders as an archer (`drawArcher()`, see [Player sprite](rendering.md#player-sprite-playerposejs)) tinted by `getPlayerColor()`, which turns the player ID into a hue at a fixed saturation and lightness, or in a match with teams gives every player of a team the hue of its team (`sideColor()`, `TEAM_HUES`: orange for team 1, blue for team 2), or with most of that colour gone while it is committed (see Dash and commitment below). Around and above it: the shot and catch cues (see [Shot cues](effects.md#shot-cues-playergameobjectjs) and [Catch cues and flash](effects.md#catch-cues-and-flash-playergameobjectjs)), the name, and an icon per arrow. Only the current player gets a marker above its name and a short dotted line from the bow at the exact aim. The leader of a match wears a crown above that (see [Match score](effects.md#match-score-matchscorejs)). Death animation with blinking where the player died, for 3 s or until the player lives again: `setServerState()` ignores the velocity of a dead player, which a full update reports as falling. |
| **ArrowGameObject** | [ArrowGameObject.js](../../../frontend/public/game_objects/ArrowGameObject.js) | Renders as a sprite with its tail at the position and its tip 20 px ahead, like the server's hitbox, turned to the last `dir` the server sent. A landed arrow's state has no `dir`, except that of a bouncy arrow, so it keeps that angle, and one first seen landed points straight down (`flightDir`, set in the constructor and kept by `setServerState()`). One seen landing **quivers**: `quiverAngle()` turns it by up to `ARROW_QUIVER_MAX_RAD` (8 degrees) around its tip, settling within `ARROW_QUIVER_TIME_SEC` (0.25 s). A state with `d` (destroyed) true is not drawn. Destroy animation shows an expanding 'X' for `ARROW_DESTROY_ANIMATION_TIME`. |
| **ItemGameObject** | [ItemGameObject.js](../../../frontend/public/game_objects/ItemGameObject.js) | An item that lies in the arena, drawn by its kind (see Items below). No animations. |
| **JumpPadGameObject**, **SpikesGameObject** | [TileGameObject.js](../../../frontend/public/game_objects/TileGameObject.js) | A jump pad and spikes, cells of a map (see [Blocks and backdrop](rendering.md#blocks-and-backdrop-blocklayerjs)). Keep the base class's empty `render()`: `drawTile()` draws them. |
| **CrumbleGameObject** | [CrumbleGameObject.js](../../../frontend/public/game_objects/CrumbleGameObject.js) | A crumbling platform (see [Blocks and backdrop](rendering.md#blocks-and-backdrop-blocklayerjs)). Keeps the base class's empty `render()`: `GameStateManager.drawWorld()` calls `drawCrumble()`, which draws its cells with cracks (unless its theme leaves them out), shaking until `goesMs`, or only its outline while it is gone. `changeSounds()` plays `crumble` as it goes. |
| **BlockGameObject** | [BlockGameObject.js](../../../frontend/public/game_objects/BlockGameObject.js) | Static polygon from a points array. Keeps the base class's empty `render()`: `BlockLayer` tiles it, or calls `drawFlat()` for a flat green fill. No animations. |

## Dash and commitment ([PlayerGameObject.js](../../../frontend/public/game_objects/PlayerGameObject.js))

The server decides both (see [backend/game-objects.md](../backend/game-objects.md#player)); every
client draws them for every player from its state.

- **Dash trail.** While `dsh` is true, `recordDashTrail()` keeps the figure just drawn (legs, head
  and torso, without the bow) at most every `DASH_TRAIL_INTERVAL_MS` (40), the last
  `DASH_TRAIL_COPIES` (3) of them. `drawDashTrail()` draws them under the player, each fading out
  over `DASH_TRAIL_FADE_MS` (200) from when it was kept, so the trail is gone 0.2 s after the dash.
  Copies stand only where the player was drawn, so a move across the room's wrap line leaves none in
  between. A death clears them.
- **Faded tint.** A player is committed while `jc` is at least `PLAYER_MAX_AIR_MOVES` (2), the
  server's `PlayerMaxJumps`, or with [feather boots](#items) `BOOTS_AIR_MOVES` (3)
  (`isCommitted()`): it cannot steer until it lands, kicks off a wall or loops through the room.
  Meanwhile `getBodyColor()` tints it in its own hue at `PLAYER_COMMITTED_SATURATION_PCT`, one more
  tinted frame per player in the sprite cache. Its name, arrow icons and shot and catch cues do not
  change. A committed player cannot dash, so the `dashReady` sound waits until it can move again
  (see [Sounds](effects.md#sounds-soundsjs)).

Until the sprites load, the plain circle has the same tint and no trail.

## Items

The server decides everything about items (see [backend/items.md](../backend/items.md#item)). Every
client draws them for every player.

`ITEM_KINDS` in [ItemKinds.js](../../../frontend/public/ItemKinds.js) has an entry per kind: the
frames for the item, for the icon over its holder and for an arrow with its power, what is drawn
without sprites, what a player item draws while it acts on a player and how opaque it makes the
player's body, for one with a time limit how long that is and the colour of its bar, and the banner
name and tint of a room item while it acts on everyone. An arrow item has the icon and the arrow, a
player item its drawing and, with a time limit, its bar, and a room item its name and tint.
`itemKind(kind)` looks one up. A kind it does not have, from a newer server, gets a plain marker, a
light disc with a rim.

- **Item.** `ItemGameObject` draws the item, which bobs by `ITEM_BOB_PX` (3 px) around its place,
  which does not move.
- **Holder.** While a player's `itm` is not empty, `drawArrowIcons()` adds a small icon of that kind
  after its arrow icons, also when it has none.
- **Special arrow.** While an arrow has a `kind`, it is drawn with that kind's `arrowFrame`
  (`ArrowGameObject.isSpecial()`). A bomb arrow, a mine, and an arrow of an unknown kind have the
  `specialArrow` frame, a glowing head on red fletching. Another kind can use it too, so it needs no
  arrow art of its own. A swap arrow does not kill, so it has a frame of its own, `swapArrow`, with
  a blue head on violet fletching. A bouncy arrow endangers its shooter too, so it has one as well,
  `bouncyArrow`, in green. The middle arrow of a split shot has `splitArrow`, in orange, so that
  players see which of the three carries the item. The other two have no `kind` and look like any
  other arrow. A ghost arrow passes through blocks, so it has `ghostArrow`, in pale blue, and it is
  drawn half transparent (the kind's `arrowAlpha`, `GHOST_ARROW_ALPHA`), with and without sprites,
  so that players see when it turns solid. A blink arrow, which brings its shooter along, has
  `blinkArrow`, with a pink head. A black hole arrow has `blackHoleArrow`, a dark head on violet
  fletching. A recall arrow is dangerous on two trips, so it has `recallArrow`, in lime, on its way
  out, on the ground and on its way back. Until the sprites load, its triangle is the kind's
  `arrowPlainColor`, for a bomb `SPECIAL_ARROW_PLAIN_COLOR`, a yellow, for a swap arrow
  `SWAP_COLOR`, a blue, for a bouncy arrow `BOUNCY_PLAIN_COLOR`, a green, for a split arrow
  `SPLIT_PLAIN_COLOR`, an orange, for a ghost arrow `GHOST_PLAIN_COLOR`, a pale blue, for a blink
  arrow `BLINK_COLOR`, a pink, for a black hole arrow `BLACK_HOLE_PLAIN_COLOR`, a violet, and for a
  recall arrow `RECALL_COLOR`, a lime. Once a bomb arrow or a mine has exploded, a swap, bouncy or
  split arrow has landed, a ghost arrow has turned solid, a blink arrow has moved its shooter, a
  black hole has closed or a recall arrow has turned ordinary it looks like any other.
- **Explosion.** An `explosion` event draws a ring, faintly filled, that grows to exactly the
  event's `radius` in `EXPLOSION_GROW_SEC` (0.12 s), so that players learn its reach, and fades
  until `EXPLOSION_TIME_SEC` (0.3 s). It is `createExplosionRing()` in
  [AnimationsManager.js](../../../frontend/public/AnimationsManager.js).
- **Shield.** While a player's `fx` has a `shield`, `drawEffects()` draws a bubble around it,
  `SHIELD_BUBBLE_OFFSET_PX` (14 px) outside its body and so outside the corners of a catch cue. Its
  rim is the `shieldBubble` frame, or a ring until the sprites load. A `shield_popped` event draws a
  ring that starts as the bubble, grows and fades in `SHIELD_POP_TIME_SEC` (0.3 s),
  `createShieldPop()` in [AnimationsManager.js](../../../frontend/public/AnimationsManager.js), and
  plays the `shieldPop` sound. The pop has an event because a room reset and a new round take the
  shield away without one. Nothing shows the 0.5 s after the pop in which the player cannot die.
- **Swap.** A `swap` event draws a ring at each of its two places that closes in and fades in
  `SWAP_RING_TIME_SEC` (0.4 s), `createSwapRing()` in the same file. The players need nothing
  special: an object is drawn at the position of a new update at once, not on a way there.
- **Blink.** A `blink` event draws a puff where the shooter was and where it went:
  `BLINK_PUFF_CLOUDS` (6) clouds that drift out, shrink and fade in `BLINK_PUFF_TIME_SEC` (0.4 s),
  `createBlinkPuff()` in [AnimationsManager.js](../../../frontend/public/AnimationsManager.js). Like
  a swap, it needs nothing special of the player.
- **Low gravity.** Every `GameState` message carries `roomEffects` while a room item acts, each kind
  with the sim time at which it ends (see
  [backend/websocket.md](../backend/websocket.md#websocket-protocol)). `RoomEffects` in
  [RoomEffects.js](../../../frontend/public/RoomEffects.js) times each end from when the message
  arrived, `simTimeMs` before it, since the client keeps no sim clock, so it is off by the network
  latency. While the low gravity lasts, `drawBanners()` draws a banner at the top centre, below the
  score of a match if there is one, with the moon, "Low gravity" and the whole seconds left, and
  `drawTint()` lays `LOW_GRAVITY_TINT_COLOR`, a translucent violet, over the backdrop and the
  blocks, under everything else. The moon is the `lowGravity` frame, or until the sprites load a
  pale disc with two craters, as on the item. A message without `roomEffects` ends them, as after a
  reset or a new round, and so does `reset()`. The players and arrows need nothing else: they are
  drawn where the server says, which already falls more slowly.
- **Mine.** A landed arrow of the kind `mine` also has a red light at its position, where the server
  measures the distance to players (`drawOnLanded` of the kind, the `mineLight` and `mineLightOff`
  frames, or a disc until the sprites load). The light is steady until the arrow's `arm` is true,
  and then goes off and on every `MINE_BLINK_MS` (250 ms).
- **Black hole.** While a landed arrow of the kind `blackhole` has an `rch` above 0, the hole is
  open, and `drawOnLanded` of the kind draws it over the arrow: a faintly shaded disc with a violet
  ring of exactly the radius `rch`, so that everyone sees the reach the server pulls in, and a dark
  core with two violet arcs that turn `BLACK_HOLE_SWIRL_HZ` (0.75) times a second. The core is one
  of the four `blackHoleCore` frames, each an eighth of a turn further, or plain arcs around a disc
  of `BLACK_HOLE_CORE_RADIUS_PX` (12 px) until the sprites load. A landed one with `rch` 0, before
  the server opens it, draws nothing more. The players and the arrows it pulls need nothing special:
  they are drawn at the positions of each update.
- **Recall arrow.** A landed arrow of the kind `recall` is about to fly back, and nobody can pick it
  up. `drawOnLanded` of the kind marks it with a small lime loop with an arrowhead over the arrow:
  the `recallMark` frame, or a plain one (`RECALL_MARK_RADIUS_PX`, 9 px) until the sprites load.
  When it leaves, its `ag` is false again, so it is drawn as any arrow in flight, along the `dir`
  the server sends.
- **Feather boots.** While a player's `fx` has `boots`, `drawEffects()` draws a white wing at each
  of its feet, for every viewer: the `bootWing` frame, or a plain wing until the sprites load. The
  player is drawn as committed after 3 air moves instead of 2 (see Dash and commitment above).
- **Magnet.** While a player's `fx` has `magnet`, `drawEffects()` draws two red arcs at each side of
  it, one outside the other and both outside a shield's bubble (`MAGNET_ARC_OFFSETS_PX`, 18 and 24
  px from its body), for every viewer: the `magnetArcs` frame, mirrored on the left, or plain arcs
  until the sprites load. The arrows it pulls need nothing special: they are landed arrows, drawn at
  the positions of each update. One that falls at the end has `ag` false and a `dir`, so it points
  down and makes the landing sound.
- **Cloak.** The server hides a cloaked player from the other players: it sends them the place of
  its last shimmer, with `clk` true (see [backend/items.md](../backend/items.md#item)).
  `renderInternal()` then draws nothing but `drawShimmer()`: a faint outline of the player's circle
  at that place, which starts when the `llut` of the state changes and fades in
  `CLOAK_SHIMMER_FADE_MS` (800 ms). So it shows once a second, also when the player stands still,
  the same with and without sprites. There is no name, arrow icon, effect, dash trail, shot or catch
  cue, and no sound except the ticks of a hot potato's fuse and the shot that ends the cloak (see
  [Sounds](effects.md#sounds-soundsjs)). The client needs no rule about who
  sees what: the player itself and spectators get the true state, with `clk` false, and draw its
  body and effects half transparent (the kind's `wearerAlpha`, `CLOAK_WEARER_ALPHA`) while its `fx`
  has `cloak`. When the player shows again in the middle of a draw, it shows no shot cue until its
  next draw, since nobody else knows when that draw started.
- **Giant.** Nothing is drawn for the `giant` in a player's `fx` besides the holder's time left: the
  player is as big as its `rad` says, 40 instead of 20 px, from the moment the server finds room for
  it. With sprites the archer is scaled (see [Player
  sprite](rendering.md#player-sprite-playerposejs)), and without them the circle has that radius.
  Everything around a player, such as the shot and catch cues, the shield's bubble, the name and the
  start of the aim line, keeps its distance from the edge of the body. The server moves `y` as it
  changes `rad`, so the feet stay where they are. A landing that throws players up has no event and
  no effect of its own: the players are drawn on their way up.
- **Hot potato.** The item is drawn as a wrapped present (the `present` frame), so a new player
  finds out what it is by taking it. While a player's `fx` has `hotpotato`, `drawHotPotato()` in
  [ItemKinds.js](../../../frontend/public/ItemKinds.js) draws it in the player's hands for every
  viewer, except while a cloak hides the holder: three red sticks of dynamite with a watch on them (the `dynamite` frame), or a red box
  with a watch until the sprites are loaded. The picture does not move. A bar shows the holder the
  time left, and a red glow around the holder (`HOT_POTATO_GLOW_OFFSET_PX`, 12 px outside its body)
  grows stronger until the end. The glow does not flash. A [giant](#items) has a bomb twice as big,
  and the glow is around all of it. `fuseTicks()` works out from the time left how often the fuse
  has ticked: 2 times a second when it is lit (`HOT_POTATO_FIRST_TICKS_PER_SEC`), rising evenly to
  10 at the end (`HOT_POTATO_LAST_TICKS_PER_SEC`). Each tick makes a sound (see
  [Sounds](effects.md#sounds-soundsjs)), also the first one at a player who was just given it. No
  event tells of a pass: the bomb is drawn at whoever has it in `fx`. An `explosion` event draws the
  blast as for a bomb.
- **Item vote.** In a match with item drops the dead players vote on the kind of the next item (see
  [backend/rooms.md](../backend/rooms.md#gameroom)). While a vote is open, `match` carries
  `itemVote` with the candidates and the sim time at which the item is due, `endMs`. `ItemVote` in
  [ItemVote.js](../../../frontend/public/ItemVote.js) times that end from when the message arrived,
  the earliest of a vote counting, as for the countdown. While the current player is dead, and for a
  spectator, `draw()` draws the candidates as a row of slots centred at the bottom of the canvas,
  each with the kind's icon (`drawItemAt()` in [ItemIcon.js](../../../frontend/public/ItemIcon.js),
  as in the banner of a room item), and above the row "Next item" with the whole seconds left. For a
  dead player each slot has the number of its key, 1 to 3 (`ITEM_VOTE_KEYS`), and the one it chose
  has a yellow frame. A spectator gets no numbers, since it cannot vote. The keys 1 to 3, and on a
  controller D-pad left, up and right, send `ItemVote` with that candidate (`voteForItem()` in
  GameModule.js); the D-pad does that instead of moving while the player is dead
  (`readPad(pad, previous, { votes })` in [Gamepad.js](../../../frontend/public/Gamepad.js)). For a
  living player, or once the vote has ended, they send nothing. The row goes when the vote ends,
  when an update has no `itemVote`, and when the player lives again. The vote on the next item
  starts with no choice marked, and so does that of a player who comes back from spectating.
- **Time left.** `drawEffectBars()` draws a bar under the current player for each entry of its `fx`
  whose kind has a time limit (`effectSec`), one below the other, that shrinks to nothing as the
  time runs out. Nobody else's is drawn. The end in `fx` is on the server's sim clock, so
  `effectLeftMs()` compares it with the `simTimeMs` of the last update that had the player, plus the
  time since that update came. So it is right too after a reload of the page, off by network
  latency.

**Sprites or shapes.** Whatever an item looks like is a sprite, with a plain shape until the sheet
loads. Shapes stay for what marks an exact reach, fades or is see-through: the rings of an
explosion, a pop and a swap, the puff of a blink, the reach of a black hole, the fill of a shield's
bubble, the glow of a hot potato, the shimmer of a cloak and the bars with the time left.

A bounce plays a sound (see [Sounds](effects.md#sounds-soundsjs)). An explosion, a swap, a blink and
a taken item have none of their own; the kills of a blast sound like any other.
