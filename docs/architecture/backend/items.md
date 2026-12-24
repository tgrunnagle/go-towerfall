# Items: kinds, explosions and player items

> **Covers**: Where each item kind lives, the item types, taking, firing and catching items, the
> bomb explosion, the shield, feather boots, magnet, cloak, giant and hot potato.
>
> **Code**:
> [`item_kinds.go`](../../../backend/pkg/server/game_objects/item_kinds.go),
> [`item_game_object.go`](../../../backend/pkg/server/game_objects/item_game_object.go),
> [`bomb.go`](../../../backend/pkg/server/game_objects/bomb.go),
> [`player_shield.go`](../../../backend/pkg/server/game_objects/player_shield.go),
> [`player_effects.go`](../../../backend/pkg/server/game_objects/player_effects.go),
> [`player_boots.go`](../../../backend/pkg/server/game_objects/player_boots.go),
> [`magnet.go`](../../../backend/pkg/server/game_objects/magnet.go),
> [`cloak.go`](../../../backend/pkg/server/game_objects/cloak.go),
> [`giant.go`](../../../backend/pkg/server/game_objects/giant.go),
> [`hot_potato.go`](../../../backend/pkg/server/game_objects/hot_potato.go) (all in
> `backend/pkg/server/game_objects/`),
> [`backend/pkg/server/types/api_types.go`](../../../backend/pkg/server/types/api_types.go),
> [`backend/pkg/server/constants/constants.go`](../../../backend/pkg/server/constants/constants.go)
>
> **Related**: [Items: arrow kinds and low gravity](items-arrows.md), [Game objects: the
> player](game-objects.md), [Arrows](arrows.md), [Server, rooms and events](rooms.md), [the game
> client's objects and items](../frontend/objects.md)

## Item

| Item | Location |
|------|----------|
| `ItemKinds()`, the list of kinds | [item_kinds.go](../../../backend/pkg/server/game_objects/item_kinds.go) |
| `ItemGameObject`, `takeItem()` | [item_game_object.go](../../../backend/pkg/server/game_objects/item_game_object.go) |
| `ResolveBlasts()` | [bomb.go](../../../backend/pkg/server/game_objects/bomb.go) |
| `absorbDeath()` | [player_shield.go](../../../backend/pkg/server/game_objects/player_shield.go) |
| `startTimedEffect()`, `expireEffects()` | [player_effects.go](../../../backend/pkg/server/game_objects/player_effects.go) |
| `wearBoots()`, `pulledDown()` | [player_boots.go](../../../backend/pkg/server/game_objects/player_boots.go) |
| `ResolveMagnets()` | [magnet.go](../../../backend/pkg/server/game_objects/magnet.go) |
| `CloakedState()`, `PlayerPositions()` | [cloak.go](../../../backend/pkg/server/game_objects/cloak.go) |
| `grow()`, `expireGiant()`, `ResolveShakes()` | [giant.go](../../../backend/pkg/server/game_objects/giant.go) |
| `ResolveHotPotatoes()` | [hot_potato.go](../../../backend/pkg/server/game_objects/hot_potato.go) |
| `ResolveSwaps()` | [swap.go](../../../backend/pkg/server/game_objects/swap.go) |
| `flyBouncy()` | [bouncy.go](../../../backend/pkg/server/game_objects/bouncy.go) |
| `splitExtras()`, `splitExtraLifetime`, `replaceArrow()` | [split.go](../../../backend/pkg/server/game_objects/split.go) |
| `expired()` | [arrow_game_object.go](../../../backend/pkg/server/game_objects/arrow_game_object.go) |
| `updateMine()` | [mine.go](../../../backend/pkg/server/game_objects/mine.go) |
| `flyBack()`, `ResolveRecalls()` | [recall.go](../../../backend/pkg/server/game_objects/recall.go) |
| `flyGhost()` | [ghost.go](../../../backend/pkg/server/game_objects/ghost.go) |
| `ResolveBlinks()` | [blink.go](../../../backend/pkg/server/game_objects/blink.go) |
| `ResolveBlackHoles()`, `pullTowards()` | [black_hole.go](../../../backend/pkg/server/game_objects/black_hole.go) |
| `RoomEffects`, `gravityPhases()` | [room_effects.go](../../../backend/pkg/server/game_objects/room_effects.go) |
| Item constants | [constants.go](../../../backend/pkg/server/constants/constants.go) |

- **Item**: an object (`item`) a player takes by touching it. Its **kind** says what it does. It
  does not move: `x`, `y`, `rad` (12 px, `ItemRadius`) and `kind` never change.
  [GameRoom](rooms.md#gameroom) says when one appears. `ItemKinds()` lists every kind that can drop,
  with its type, a display name and a one-line description. A kind is in the list once it works.
- **Types**: the type of a kind says when it acts, and on what.
  - **Arrow item** (`arrow`): waits in the holder's one slot (`itm`) and changes the next arrow it
    fires, like the bomb.
  - **Player item** (`player`): acts on the player at once when taken. It does not use the slot.
    While it lasts it is in the player's `fx`, which death, `Reset()` and the start of a round
    clear.
  - **Room item** (`room`): acts on everyone at once when taken. It does not use the slot. While it
    lasts it is in the room's `RoomEffects`, which `Reset()` and the start of a round clear, and
    every update carries it (see `roomEffects` under [WebSocket
    Protocol](websocket.md#websocket-protocol)).
- **Timed effect**: a player item with a time limit. Its end in `fx` is the sim time in ms at which
  it stops acting, and it is gone from `fx` from then on. Taking the same item again starts its time
  again. One that changes how the player moves splits the move of a tick at its end, so that it
  lasts exactly its time.
- **Taking**: a living player that touches an item on a tick takes it, and the item leaves the room.
  The kind of an arrow item becomes the player's `itm`. A player that holds one already leaves
  another arrow item there, but still takes player and room items. One that has a shield or a hot
  potato leaves another of the same there, but one that has feather boots, a magnet, a cloak or the
  giant item takes a new one. An item is marked destroyed as soon as it is taken, so one item goes
  to one player: of two that touch it in the same tick, the one that joined first.
- **Firing** moves an arrow item from the slot to the arrow: the arrow's `kind` is the item's, and
  `itm` becomes empty. The shot uses up one of the holder's arrows like any other. A cancelled or
  broken shot keeps the item. Death, `Reset()` and the start of a round lose it.
- **Catching** an arrow with a `kind` puts that kind into the catcher's slot, besides the arrow if
  it has room for it. A catcher that holds an arrow item already keeps its own, and the caught one
  is lost.
- **Bomb** (`bomb`): an arrow item. It makes the arrow a **bomb arrow**.
- **Shield** (`shield`): a player item without a time limit. It saves its holder from one death.
- **Swap arrow** (`swap`): an arrow item. It makes the arrow a **swap arrow**.
- **Bouncy arrow** (`bouncy`): an arrow item. It makes the arrow a **bouncy arrow**.
- **Sticky mine** (`mine`): an arrow item. It makes the arrow a **mine** where it lands.
- **Split arrow** (`split`): an arrow item. It makes the shot a **split shot** of three arrows.
- **Ghost arrow** (`ghost`): an arrow item. It makes the arrow a **ghost arrow**.
- **Blink arrow** (`blink`): an arrow item. It makes the arrow a **blink arrow**.
- **Black hole** (`blackhole`): an arrow item. It makes the arrow a **black hole arrow**.
- **Recall arrow** (`recall`): an arrow item. It makes the arrow a **recall arrow**.
- **Feather boots** (`boots`): a player item with a time limit of 8 s (`FeatherBootsDurationSec`).
  They give their holder one more air move and a slower fall.
- **Magnet** (`magnet`): a player item with a time limit of 5 s (`MagnetDurationSec`). It pulls the
  arrows on the ground to its holder.
- **Cloak** (`cloak`): a player item with a time limit of 6 s (`CloakDurationSec`). The server hides
  its holder from the other players.
- **Giant** (`giant`): a player item with a time limit of 8 s (`GiantDurationSec`). It makes its
  holder a **giant**.
- **Hot potato** (`hotpotato`): a player item with a time limit of 6 s (`HotPotatoFuseSec`), its
  fuse. It looks like a present, and kills its holder when the time is up, unless the holder passes
  it on.
- **Low gravity** (`lowgravity`): a room item. It gives everyone in the room **low gravity** for a
  while.

**Explosion:** a bomb arrow explodes once, when it lands on a block or hits a player that does not
catch it.
- **Blast**: the kill zone of a bomb arrow, a mine or a [hot potato](#item), 80 px
  (`BombBlastRadiusPx`) around the arrow's `x`, `y` once it has landed, or around the centre of the
  player it hit or who holds the potato. It kills every living player whose centre is that close,
  through walls too, also one whose catch window is open, but not a teammate of the player the kills
  count for (see Harm under [Player](game-objects.md#player)). Only the direct distance counts, not
  the one around the room's edge.
- **Kills** count for the shooter, also when it is dead already. The shooter is not spared, but gets
  no kill for itself.
- **Arrows**: a victim of the blast drops one arrow if it has any, out of its own count, as after a
  stomp. The player that the arrow itself hit drops one as from any arrow. A landed bomb arrow then
  lies there as an ordinary arrow (`kind` empty), so a blast costs the room no arrow. Nobody can
  pick it up before it has exploded.
- **Caught**: a bomb arrow that is caught does not explode. The catcher gets the bomb if its slot is
  empty (see Catching above).
- **Too far outside**: a bomb arrow wraps at the room's edges like any arrow. One that a long tick
  carries too far outside the room without landing (see Wrap under [Arrow](arrows.md#arrow)) is
  destroyed without a blast.
- **Late tick**: an arrow that flew further than its length in its last tick can have passed a
  player that handled that tick before it. That player finds out one tick later (see
  [Arrow](arrows.md#arrow)), so the bomb waits for that tick before it explodes where it
  landed.

**Absorbed death:** what would kill a player that has a shield pops the shield instead, whatever it
is: an arrow, a stomp, the [lava](matches.md#matches),
[spikes](blocks-and-hazards.md#jump-pad-and-spikes) or a blast, its own included. The shield leaves
`fx`, a `shield_popped` event says so, and the player carries on where it is, with its arrows, its
shot and its movement as they were. It is no death and no kill, and no stomp kill either.
- **Arrow**: the arrow that hit is used up as by a kill, and an ordinary one lies there instead, so
  the room loses no arrow. It does not come out of the player's own count. A bomb arrow explodes as
  on any hit.
- **Stomp**: the stomper bounces as after a kill. A player that its shield saved from a stomp also
  bounces off one that it stomped itself at that moment.
- **Grace**: for 0.5 s after the pop (`PlayerShieldGraceSec`), on the room's sim clock, the player
  cannot die. Hits in that time are absorbed in the same way, with no pop, and do not use up a new
  shield. Without it the blast of a bomb arrow would kill the player that just absorbed its hit, in
  the same tick.
- **Catching** goes first: an arrow caught in an open catch window does not use up the shield.
- `Reset()` and the start of a round take the shield away without a pop, and end the grace. A player
  far behind in a match then starts the round with a new one (see [Matches](matches.md#matches)).

**Feather boots:** for 8 s of sim time from the tick that took them, the player moves by other
rules.
- **Air moves**: it has 3 (`FeatherBootsAirMoves`) instead of 2, so it is committed only once `jc`
  is 3. A wall jump, and a loop through the room, still set `jc` to 1, which leaves it two.
- **Fall**: while it moves down, 60% of its gravity (`FeatherBootsFallGravityRatio`) speeds it up.
  While it moves up all of it acts, so a jump is as high as before, and a fast-fall starts as fast.
- **Taken while committed**: a player that had used 2 air moves has one left again, so it can steer,
  and `dx` follows the held A or D, or is 0. During a dash the end rule does that.
- **The end in the air**: a player that has used 2 or more air moves is committed from then on, with
  the `dx` it has, until a landing, a wall jump or a loop ends that as usual. With fewer it has the
  rest of its 2.
- A death, `Reset()` and the start of a round end them.

**Magnet:** for 5 s of sim time from the tick that took it, every loose arrow in the room flies to
the holder.
- **Arrows**: a loose arrow is a landed one with no `kind`, anywhere in the room. Mines, black hole
  arrows, recall arrows that wait to fly back, bomb arrows that have not exploded and arrows in
  flight do not move.
- **Way**: it moves at 15 m/s (300 px/s, `MagnetArrowSpeedMetersPerSec`) straight towards where the
  holder is, through blocks, and turns on each tick to follow the holder. The way is the direct one,
  also when the one around the room's edge is shorter. It stays a landed arrow (`ag` true), so it
  hurts nobody.
- **Pickup**: it stops at the first player with room for an arrow that it touches, the holder or
  another one, also on a late tick. That player picks it up in its next tick, like any landed arrow.
  It passes players that have four already.
- **Full**: a holder that has four arrows (`PlayerMaxArrows`) pulls nothing, and the arrows on their
  way wait where they are.
- **Two magnets**: an arrow goes to the nearest holder that has room.
- **End**: after its time, also within a late tick, or when the holder dies or leaves the room. Once
  no magnet acts in the room any more, the arrows on their way drop: each falls under the arrows'
  gravity until it lands on a block. One inside a block first goes back to the last place on its way
  that was in none. A falling arrow hits nobody, and a player with room that it touches picks it up,
  its shooter too. So it is not lost where the room is open from top to bottom and it falls without
  end. It still vanishes 15 s after it first landed (10 s for an extra arrow of a split shot), also
  while it falls.
- `Reset()` and the start of a round end it, and remove the arrows as usual.

**Cloak:** for 6 s of sim time from the tick that took it, the other players do not get where its
holder is, or what it does. The server leaves that out of what it sends to a player's own connection
and token, so a changed client shows no more. That does not cover a player who spectates
(see below).
- **Shimmer**: the place that the others get. It is where the holder was at the end of the tick that
  took the cloak, and from then on it is renewed once a second (`CloakShimmerIntervalSec`), at the
  end of a tick.
- **Hidden state**: what the others get in place of the holder's state (`CloakedState()`). It has
  every key, so that clients and bots can read it. `clk` is true, `x` and `y` are the last shimmer,
  `rad` is the radius that the holder had there, and `llut` is its time, so a new `llut` means a new
  shimmer. `dx`, `dy`, `jc`, `shts`, `shcd`, `dcd` and `ccd` are 0, `sht`, `dsh` and `cth` are
  false, and `dir` points straight up. The name, the arrow count, the held item and `fx` stay true.
- **Who gets what**: the holder and spectators get the true state, and every other player the hidden
  one. Of two cloaked players each gets its own true state and the other's hidden one. A spectator
  could tell a player where the holder is, and a changed client can join as one by itself, with the
  room code and password that every player has. A player can also spectate for a moment on its own
  connection ([role switch](rooms.md#role-switch)), at the price of its place in the round or a
  respawn. That is accepted.
- **Ways out**: updates for events, full updates and `GET /api/rooms/{id}/state` all do this. An
  update holds the true states, and the hidden ones of the cloaked players in `Cloaked`, read in the
  same hold of the simulation lock. `GameUpdate.For(playerID)` makes what one player may see of it.
  `sendGameUpdate` marshals an update once while nobody is cloaked, and otherwise once for the
  players without a cloak, once for each with one, and once for spectators. A [training
  step](training-step.md#training-step-api) result goes to the room's client, which plays every
  seat, so it carries the true states in `objectStates` and the hidden ones beside them in
  `cloaked`, as an update holds them, read in the same hold of the simulation lock. Only the token
  of the player who created a stepped room may step it, so a player that joins one cannot read the
  true states that way.
- **Events**: the others do not get the holder's `collision`, `arrow_caught` and `jump_pad_used`
  events, which only tell what it does: `tellsActionOf()` in
  [api_types.go](../../../backend/pkg/server/types/api_types.go) says which are left out. Its
  positions in `shield_popped`, `swap` and `blink` events are its last shimmer for them.
  `PlayerPositions()` says which those are. A new event with the position of a player must be listed
  there, and one that only tells what a player does in both.
- **The end**: firing an arrow ends it, and the update of that shot has the true state for
  everybody. Drawing, cancelling and a broken shot do not. A death, `Reset()` and the start of a
  round end it too.
- **Still shows**: arrows and items are not hidden, so these tell where the holder is or was, or
  that it did something. A hit kills as usual.
  - An arrow or item that it takes vanishes, and so does an arrow that it catches, which also raises
    its arrow count. An arrow that hits it stops there, and after a swap or a popped shield an arrow
    lies where it was.
  - A swap puts the holder where the other player was, and that player where the holder was, and
    both places are visible. A blink arrow that it shot before it took the cloak ends where the
    holder then is, or close to it.
  - A [recall arrow](#item) that comes back flies straight at it and stops with its tip at the
    holder's edge (its place 40 px from the holder's centre, 60 px for a giant). If the
    holder has no room for the arrow, it then lies where the holder is.
  - A [crumbling platform](blocks-and-hazards.md#crumbling-platform) that it stands on is set off,
    shakes and goes, like one under any player. Accepted, like the arrows that a magnet pulls.
  - A hard landing of a holder that is a [giant](#item) too throws up the players near it.
  - The arrows on the ground that a [magnet](#item) pulls fly straight at its holder, and stop where
    they touch it.
  - A hot potato explodes where its holder is, also if a shield saves the holder. Who holds it is in
    `fx`, so a pass tells that the two touched.
  - A room sends an update at once for each input, so the others can tell when the holder gave one,
    but not which.

**Giant:** for 8 s of sim time from the tick that took the item, the player is twice as big: its
radius `rad` is 40 px (`GiantRadiusPx`) instead of 20 px, for arrows, stomps, pickups and blocks
alike.
- **Growing**: from its feet up, at the end of its tick, if it overlaps no block there and is not
  past the room's wrap line. It is never pushed aside to make room: where it does not fit, as under
  a ceiling lower than 80 px or beside a wall, it stays small and tries again on each tick, and the
  time runs on.
- **Blocks** stop it as they stop any player, so it cannot enter gaps narrower than 80 px. One that
  stands over a gap that its two corners are too close for stands on them as on ground. That matters
  for a gap of three blocks, whose corners are each too steep to stand on.
- **Shake**: when a giant that has grown lands on the ground and came down at 10 m/s or more
  (`GiantShakeMinFallMetersPerSec`), by a fall, a fast-fall or a dash, every other living player
  that stands on the ground with its centre within 160 px (`GiantShakeReachPx`) of the giant's is
  thrown up: its `dy` becomes 12 m/s up (`GiantThrowSpeedMetersPerSec`). The speed is the one it had
  before the gravity of that tick. Being thrown costs no air move, the player can steer, and a dash
  ends by its end rule. It kills nobody. Only the direct distance counts, not the one around the
  room's edge. Two giants that land together throw each other. A giant that was thrown up shakes
  nothing when it lands from that, or two giants would throw each other in turn until their time
  ends; after a jump, a dash, a fast-fall or a stomp on the way the fall is its own again, and it
  shakes. A stomp is no landing on the ground, so it shakes nothing.
- **Kills and dies** like everyone: by stomp (see [Player](game-objects.md#player), Stomp, for the
  height), arrow and blast. An arrow in flight hits it also when it lies wholly inside its circle.
- **End**: after its time, at that exact moment of a move (but at the end of a dash's part of a
  tick), it shrinks towards its feet, which always fits. A death, `Reset()` and the start of a round
  end it too.
- **Swap**: the two players trade the places of their feet. A giant that does not fit where the
  other one was is small there until it does.
- **Blink**: a giant goes to the nearest place on the arrow's way where a giant fits.

**Hot potato:** whoever takes it holds it, and 6 s of sim time later (`HotPotatoFuseSec`) it
explodes at whoever holds it then.
- **Touch**: a holder that touches another living player at the end of a tick passes the potato on
  to it. They touch if their circles overlap: if their centres are less than 40 px apart, or 60 px
  if one of the two is a [giant](#item), or 80 px if both are. It is gone from the `fx` of the one
  and in that of the other, with the same end, as the fuse burns on. Of several players that it
  touches the one whose circle is nearest gets it. A potato moves at most once per tick.
- **Not back at once**: nobody can give a potato to a player that has passed one on in the last 0.5
  s (`HotPotatoReturnDelaySec`). Two that stay in touch after that give it back and forth every 0.5
  s, and among three it stays with the last one until the first can have it again.
- **Not to** a player that holds one already, that has died in the tick, or that is a teammate of
  the holder. [Stomps](game-objects.md#player) count first, so a holder that stomps a player to
  death keeps its potato. If a shield saves the stomped player, the touch passes it on. The shake of
  a giant that lands comes after the pass, so whoever it gave the potato to is thrown up with it.
- **The end**: the blast is that of a bomb arrow (see Explosion above), around the holder, who dies
  in it. In the tick that the fuse ends the potato explodes and is not passed on.
- **Kills** count for the player who last passed it on, also if it is dead or has left the room. If
  nobody did they count for the holder. Nobody gets a kill for its own death, so the passer gets
  none for itself if it is still in reach.
- **Shield**: a [shield](#item) saves the holder, and so does its grace. The blast still happens,
  and the potato is gone.
- **No blast**: if the holder dies before the end, also in the tick that the fuse ends, or leaves
  the room, the potato is gone with it. `Reset()` and the start of a round remove it too.
