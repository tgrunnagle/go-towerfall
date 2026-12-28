# Actions, data models and observation

> **Covers**: The controls (actions), the data models (constants, game objects, game state, API and
> WebSocket models), and the egocentric observation.
>
> **Code**: [`controls.py`](../../../bot2/src/bot/controls.py),
> [`teams.py`](../../../bot2/src/bot/teams.py), [`geometry.py`](../../../bot2/src/bot/geometry.py),
> [`bot2/src/bot/models/`](../../../bot2/src/bot/models/),
> [`bot2/src/bot/observation/`](../../../bot2/src/bot/observation/)
>
> **Related**: [Gym environment and reward](gym.md), [Termination](termination.md), [Game client, bots and Bot
> Service](bots-and-service.md), [Game objects: the player](../backend/game-objects.md),
> [Arrows](../backend/arrows.md),
> [Maps](../backend/maps.md), [WebSocket protocol](../backend/websocket.md)

## Actions (`controls.py`)

**Controls** are what a player is holding this step: move (none, left, right), jump (up, down), dive
(up, down), dash (up, down), shoot (release, hold, cancel), and an aim bucket (0 to 15, each 22.5
degrees, bucket 0 pointing along +x and bucket 4 along +y). A policy chooses controls; its action
space is `MultiDiscrete(CONTROL_DIMS)` = `MultiDiscrete([3, 2, 2, 2, 3, 16])`, in that order. The
shoot control is the `Shoot` enum: `RELEASE` 0, `HOLD` 1, `CANCEL` 2.

The **control mapping** is the function from the previous controls, the wanted controls and the
player's observed state to the key, click and direction events that make the game match what is
wanted. It is pure (no I/O, and the caller supplies the time in milliseconds), and training and the
live `NeuralNetBot` both use it. The server tracks which move keys a player holds: each key-down
sets the velocity again, and the held key takes over when a dash, a commitment or the 0.2 s after a
wall jump ends, during which keys steer nothing (see
[backend/game-objects.md](../backend/game-objects.md#player)). A wall still zeroes velocity until
the next key-down. A death, a respawn or a lost connection releases every key. Input for a dead
player, a click outside the server's 800×800 px bound (`RoomSizePixelsX/Y`, larger than the
800×600 canvas), a shot with no arrows, a press during a shot cooldown, or a catch
during a catch window or cooldown is dropped. So the mapping reconciles against the observed player:

- Move: key-down for the held direction every step while held; key-up on release or flip.
- Jump and dive (the server's fast-fall): key-down when the control goes from up to down, key-up
  when it goes back.
- Dash: the same edges of `space`. A dash held down dashes once; the server drops a press during the
  dash cooldown or with no air move left, and the control has to go up before it can press again.
- Shoot: on hold, a left click-down when the player is not shooting; on release, a left click-up
  when it is. A dropped click is retried next step.
- Cancel: a right-click at the player's position. While the player is shooting it ends the charge
  with no arrow, no arrow lost and no cooldown. Otherwise it starts a catch (see
  [backend/game-objects.md](../backend/game-objects.md#player), Catching), and is sent only when no
  catch window is open (`cth`) and the catch cooldown is over (`ccd` against the supplied time), so
  a policy that keeps choosing it does not flood the server.
- Aim: a `("direction", radians)` event when the bucket changes, or when the observed direction
  differs from the bucket's angle (the server resets it on spawn and respawn).
- Click target: the player's position plus up to 100 px along the aim, shortened to stay inside the
  room's canvas (stricter than the server's bound). With no such point a click-down is skipped and tried again next step; a click-up, which the
  server accepts anywhere, goes to the unshortened point so the arrow still flies along the aim.
- Order: the move, jump and dive keys, then the direction event, then `space`, then the click. The
  server sets a dash's direction on the press, from the held keys or else the aim, so the dash goes
  the way this step chose.
- Nothing is sent for a dead player.
- Previous controls: after each step the caller keeps `controls_in_effect(wanted, player)` as the
  next step's previous controls. It is `wanted`, except that jump, dive and dash count as released
  while the player is dead, so one of them held through death is pressed again on respawn, and a
  cancel is recorded as released, since nothing is held after it. A hold after a cancel presses
  again because the player is observed not shooting. The observation is built with `wanted` itself,
  so the policy sees that it cancelled. The training environment also releases the three after a
  death that no state shows (`controls_after_death`), as a player can die and respawn within one
  server step: see [Termination](termination.md#termination-gymterminationpy).

| Reference | Description |
|-----------|-------------|
| [controls.py](../../../bot2/src/bot/controls.py) | `Move`, `Shoot` - Horizontal movement and shoot controls |
| [controls.py](../../../bot2/src/bot/controls.py) | `CONTROL_DIMS = (3, 2, 2, 2, 3, 16)` |
| [controls.py](../../../bot2/src/bot/controls.py) | `Controls` - Held controls, `from_action()` / `to_action()` |
| [controls.py](../../../bot2/src/bot/controls.py) | `click_target()` - Click point along the aim, inside the room |
| [controls.py](../../../bot2/src/bot/controls.py) | `controls_in_effect()` - Previous controls for the next step |
| [controls.py](../../../bot2/src/bot/controls.py) | `map_controls()` - The control mapping |

---

## Data Models (`models/`)

Pydantic v2 models for type-safe game state serialization. The models of the server's messages and
states, from `Point` and `BaseObjectState` in [base.py](../../../bot2/src/bot/models/base.py) on,
use `model_config = ConfigDict(populate_by_name=True)` with field aliases for snake_case/camelCase
mapping. Not all do: `GameConstants` is a plain `BaseModel`, and `RoomSettings`, `ScenarioSpec` and
`ScenarioSettings` are frozen and refuse unknown keys (`ConfigDict(frozen=True, extra="forbid")`).

`ModelMetadata`, the registry's record of a trained model (with its `decision_ticks` and, for a
champion, its `difficulty` and `champion` number), is under [Model
Registry](registry.md#model-registry-trainingregistry).

### Game Constants (`models/constants.py`)

| Reference | Description |
|-----------|-------------|
| [constants.py](../../../bot2/src/bot/models/constants.py) | `GameConstants` - Physics and game parameters |
| [constants.py](../../../bot2/src/bot/models/constants.py) | `GAME_CONSTANTS` - Module-level instance |
| [constants.py](../../../bot2/src/bot/models/constants.py) | `TICK_MS`, `DEFAULT_TICKS_PER_STEP` - Length of a training step, shared by training and live bots |
| [constants.py](../../../bot2/src/bot/models/constants.py) | `MAX_TICKS_PER_STEP` - 50 (1 s): the most ticks one decision may span, as the server allows per training step |
| [constants.py](../../../bot2/src/bot/models/constants.py) | `SHIELD_KIND`, `LOW_GRAVITY_KIND`, `FEATURE_JUMP_PADS`, `FEATURE_SPIKES`, `FEATURE_CRUMBLING_PLATFORMS` - The item and feature names the observation keys on |
| [scenarios.py](../../../bot2/src/bot/models/scenarios.py) | `MAP_TYPES` - The shipped maps, which a spec's `scenarios.maps` may name. `TestMapTypes.test_match_backend` compares it with the backend's `game_maps/meta/` files |
| [constants.py](../../../bot2/src/bot/models/constants.py) | `ITEM_KINDS`, `ARROW_ITEM_KINDS` - The item kinds in the order of the backend's `ItemKinds()`, which the observation one-hot encodes. `TestItemKinds.test_match_backend` in bot2 and `TestItemKinds_MatchBotObservation` in the backend both compare the two lists, so a kind added on one side fails until the other follows |

**Key constants:** Tick rate 50 Hz, gravity 35 m/s² for players and 20 m/s² for arrows, player speed
15 m/s, jump speed 26.5 m/s, max 4 arrows. Every shipped map's canvas is 800×600 px (40×30 cells of 20 px,
see [Maps](../backend/maps.md)); bots and the observation read it from the game state
(`canvas_size_x/y`). `GameConstants.ROOM_SIZE_PIXELS_X/Y` (800×800) mirror the server's
`RoomSizePixelsX/Y`, which only bound clicks and decide when an arrow is destroyed

### Game Objects (`models/game_objects.py`)

| Reference | Description |
|-----------|-------------|
| [game_objects.py](../../../bot2/src/bot/models/game_objects.py) | `PlayerState` - Player character state, with its `team` (1 or 2) in a room with teams (a match room, or a stepped room created with `teams`) and `None` in other rooms, the arrow item it holds (`item`, from `itm`, `""` for none), its player items (`effects`, from `fx`: kind to the sim time in ms at which it ends, 0 for a shield) and `cloaked` (`clk`, true for the [hidden state](../backend/items.md#item) of a cloaked player) |
| [game_objects.py](../../../bot2/src/bot/models/game_objects.py) | `ArrowState` - Arrow projectile state, with the arrow item whose power it has (`kind`), `armed` (`arm`, a mine that players set off), `reach` (`rch`, of an open black hole) and `bounces` (`bnc`) |
| [game_objects.py](../../../bot2/src/bot/models/game_objects.py) | `BlockState` - Static platform with bounds |
| [game_objects.py](../../../bot2/src/bot/models/game_objects.py) | `ItemState`, `TileState` (a jump pad or spikes), `CrumbleState` (a crumbling platform, with `gone` and `goes_ms`) |

### Game State (`models/game_state.py`)

| Reference | Description |
|-----------|-------------|
| [game_state.py](../../../bot2/src/bot/models/game_state.py) | `GameUpdate` - WebSocket update message, with `roomEffects`, the `lava` of `match` (`MatchUpdate`) and the `disabledFeatures` of `settings` (`RoomSettingsUpdate`) |
| [game_state.py](../../../bot2/src/bot/models/game_state.py) | `LavaInfo` - When and where the lava of sudden death rises: `risen(now_ms)`, `surface_y(now_ms)` |
| [game_state.py](../../../bot2/src/bot/models/game_state.py) | `GameState` - High-level state container |
| [game_state.py](../../../bot2/src/bot/models/game_state.py) | `GameState.from_update()` - Parse GameUpdate |

`from_update()` keeps objects of the types `player`, `arrow`, `block`, `item`, `jump_pad`, `spikes`
and `crumble`, in `players`, `arrows`, `blocks`, `items`, `jump_pads`, `spikes` and `crumbles`, and
skips the others. An item marked destroyed (taken) leaves `items`. It also keeps
the update's `roomEffects` in `room_effects` and the `lava` of its `match` in `lava`, each of which
an update leaves out when there is none, so a state built from an update without them has none.
`disabled_features` is the `disabledFeatures` of the update's `settings`, which only full updates of
rooms that are not training rooms carry; an update without `settings` keeps the disabled features of
the state it updates. Every new field has a default, so a state without them parses. A [crumbling
platform](../backend/blocks-and-hazards.md#crumbling-platform) (`crumble`) is in `crumbles` whether
or not it is gone, and one that is not gone is one of the `blocks` too, kept under its ID with its
`pts`, so bots do not aim through it or step into its gap, and one that is gone is not: a full
update or any other update that carries it with `gone` true takes it out, and one with `gone` false
puts it back. A `goesMs` that is set changes nothing until it goes. Updates apply in the order they
arrive, so a late one can show a bot an old `gone` until the next full update, at most 10 s later.
The [stepped environment](gym.md#stepped-vector-environment-gymstepped_envpy) builds its states from
step results instead, with the same rules for crumbling platforms and items.

### API Models (`models/api.py`)

Request/response models for REST API: `CreateGameRequest`, `JoinGameRequest`,
`GetGameStateResponse`, `BotActionRequest`, etc. The stepped environment builds its room requests as
plain dicts (`RoomSettings.create_fields`), not from these models.

### WebSocket Models (`models/websocket.py`)

Models of the messages of the [WebSocket protocol](../backend/websocket.md#websocket-protocol) that
the game client speaks: `KeyStatusRequest` (`Key`), `PlayerClickRequest` (`Click`),
`ClientStateRequest` (`ClientState`), `RejoinGameRequest/Response`, `ExitGameRequest/Response`, and
the server's `ErrorMessage`. `GameClient` builds and reads these messages as plain dicts, and
ignores an `ErrorMessage`.

---

## Observation Builder (`observation/`)

Converts `GameState` to a normalized observation vector. The egocentric builder is the only one;
training and the live `NeuralNetBot` share it.

### Egocentric observation (`observation/egocentric.py`)

| Reference | Description |
|-----------|-------------|
| [egocentric.py](../../../bot2/src/bot/observation/egocentric.py) | `OWN_FEATURES`, `PLAYER_FEATURES`, `ARROW_FEATURES`, `ITEM_FEATURES` - Section layouts |
| [egocentric.py](../../../bot2/src/bot/observation/egocentric.py) | `EgocentricObservationConfig` - Slots and patch size; `total_size`; `feature_names`, a name per value; `sections()`, a batch split by section |
| [input_groups.py](../../../bot2/src/bot/observation/input_groups.py) | `INPUT_GROUPS`, `ALWAYS_VISIBLE` - The features the [hiding test](hiding-test.md) hides together, by name |
| [egocentric.py](../../../bot2/src/bot/observation/egocentric.py) | `EgocentricObservationBuilder` - `build(state, player_id, now_ms, previous_controls)` |

Built from any player's point of view, given its ID. The layout, in order. Each section has the
features it had before items, hazards, lava, teams and cloaks first, in the same order, and the new
ones after them:

- Own state (`OWN_FEATURES`, 42): position (room mapped to [-1, 1]), velocity (over 600 px/s), aim as sine and
  cosine, dead, shooting, charge, over-charge and cooldown fractions, catching (catch window open)
  and the catch cooldown fraction, jump count (1 when committed), dashing, dash cooldown fraction,
  arrow count, and the six controls chosen on the previous step (move as -1/0/1, jump, dive, dash,
  shoot as 0 for release, 1 for hold and -1 for cancel, aim as sine and cosine). Then a one-hot of
  the arrow item it holds over the 9 arrow item kinds (`item_<kind>`, all 0 for none), `shield`, the
  time left of `boots`, `magnet`, `cloak`, `giant` and `hotpotato`, each over its whole duration (8,
  5, 6, 8 and 6 s), `low_gravity` (the time left of the room's low gravity over 8 s), `lava_active`
  (1 once the lava has begun to rise) and `lava_rel_y` (then the lava's surface minus the player's
  `y` over the room height, clipped, positive while the lava is below; 0 before it rises)
- Other players (`max_other_players` slots of `PLAYER_FEATURES`, 27 each, nearest first): presence,
  position relative to the player (x over room width, y over room height), velocity, aim as sine and
  cosine, dead, shooting, catching, dashing, committed (it has used both air moves and cannot steer
  until it lands), charge, arrow count, shot cooldown, catch cooldown, dash cooldown and jump count
  (scaled as in the own state), distance over the room diagonal. Then `teammate` (1 when both
  players have a `team` and it is the same), `cloaked` (1 for the hidden state of a cloaked player,
  whose place is that of its last shimmer: the builder reads `clk` and does not guess the true
  place), `has_item` (it holds an arrow item), `shield`, and the time left of `boots`, `magnet`,
  `giant` and `hotpotato`, scaled as in the own state
- Arrows (`max_tracked_arrows` slots of `ARROW_FEATURES`, 22 each, nearest first): presence,
  relative position, velocity (over `MAX_ARROW_VELOCITY` 1000 px/s, while the server caps an arrow
  at 800 px/s per axis, so it stays within ±0.8), direction as sine and cosine, grounded, own, distance. Then a one-hot
  of its `kind` over the 9 arrow item kinds (all 0 for an ordinary arrow), `armed` (an armed mine),
  `reach` (an open black hole's reach over 200 px), and last `enemy` (1 for an enemy arrow, 0 for
  the player's own and its teammates'). `own` stays, so a model can still tell its own arrow, which
  can hit it after a bounce
- Items (`max_tracked_items` slots of `ITEM_FEATURES`, default 2, 20 each, nearest first): presence,
  relative position, distance, and a one-hot of its kind over the 16 kinds of `GET /api/items`
  (`ITEM_KINDS`)
- Map: an 11 × 11 occupancy patch of 40 px cells centred on the player's cell, from the `MapEncoder`
  rasteriser at the room's real size (1 solid, -1 empty, 0 outside the room)
- Hazards: an 11 × 11 hazard patch over the same cells: 1 for spikes, -1 for a jump pad, 0.5 for a
  crumbling platform that is set off (`goes_ms` set) and not gone, and 0 elsewhere, outside the room
  included. Where two share a cell, spikes win over a jump pad, and a jump pad over a crumbling
  platform. A hazard that the room's settings turn off (its [optional
  feature](../backend/matches.md#matches) is in `disabled_features`) is 0, as it acts on nobody. A
  crumbling platform with `crumbling_platforms` off still stays solid in the occupancy patch while
  it is there, as the server keeps it

Of two objects as far away the leftmost comes first, then the topmost. Positions relative to the
player, distances and the nearest-first order use `wrapped_displacement()`
([geometry.py](../../../bot2/src/bot/geometry.py)), as the rule-based bot does: on each axis the
shorter of the way across the room and the way around its edge. The map patches do not wrap.

**Enemy arrow:** an arrow whose owner (`ArrowState.owner_id`, from the server's
[`own`](../backend/arrows.md#arrow)) is neither the player whose view it is
nor a teammate of it (another player of the same team: both have a `team` and it is the same). An
arrow whose owner is not in the state, such as one who left the room, counts as an enemy's, and in a
room without teams so does every other player's arrow. In a room with teams (a match room, or a
stepped room created with `teams`) no arrow hurts its
shooter's teammates, bounced or not (`CanHarm` on the server). `is_enemy_arrow()`
([teams.py](../../../bot2/src/bot/teams.py)) decides it for the observation and the rule-based bot's
dodge alike.

Flags and presence are 0 or 1, and an empty slot is all zeros. Every value lies in [-1, 1].

**Size:** derived from the config, never written as a constant:
`EgocentricObservationConfig().total_size` (581 with the defaults: 42 + 3 × 27 + 8 × 22 + 2 × 20 + 2
× 121). A change of the layout makes every trained model unusable (see [Bot
Service](bots-and-service.md#bot-service-service)).

**Teams and training:** a lineup run's team lineups and 2v2 evaluations (see Teams under [Stepped
vector environment](gym.md#stepped-vector-environment-gymstepped_envpy)) play stepped rooms with
teams, so a model trained on them sees `teammate` 1 for its teammate and `enemy` 0 on its teammate's
arrows. Its other rooms, and every other training, have no teams: there `teammate` is 0 and `enemy`
is 1 on every arrow but the player's own.

**Supplied time:** the builder never reads a clock. The caller passes the current time in
milliseconds on the same time base as the `shts` (shooting start time), `shcd` (shot cooldown end),
`ccd` (catch cooldown end), `dcd` (dash cooldown end), `fx` (effect ends), `roomEffects` and `lava`
times the server reports. The time left of each effect and of low gravity, and the lava's surface,
use it as below. Five own-state features use it, each clamped to [0, 1]. Every one but `overcharge`
is in the other-player slots too, computed by the same code:

- `charge`: `(now_ms - shts) / 800` while shooting, 0 otherwise. 1 is a full charge.
- `overcharge`: `(now_ms - shts - 800) / 1000` while shooting, 0 otherwise. At 1 the shot breaks.
- `cooldown`: `(shcd - now_ms) / 1000`, and 0 when the player has no `shcd`. Presses are dropped
  while it is above 0. It starts at 0.5 after a release that fires and at 1.0 after a break, in the
  own state and in each other-player slot alike.
- `catch_cooldown`: `(ccd - now_ms) / 750`, and 0 when the player has no `ccd`. A catch cannot start
  while it is above 0.
- `dash_cooldown`: `(dcd - now_ms) / 500`, and 0 when the player has no `dcd`. Dashes are dropped
  while it is above 0.

Training passes the simulated clock; the live bot passes the sim time of the state it decides on
(`GameState.sim_time_ms`).

### Map encoding and normalization

| Reference | Description |
|-----------|-------------|
| [map_encoder.py](../../../bot2/src/bot/observation/map_encoder.py) | `MapEncodingConfig`, `MapEncoder` - Block→occupancy grid, used for the occupancy patch |
| [egocentric.py](../../../bot2/src/bot/observation/egocentric.py) | `_hazard_grid()` - Jump pads, spikes and set-off crumbling platforms → hazard grid, used for the hazard patch; each object's box marks every cell it overlaps |
| [normalizer.py](../../../bot2/src/bot/observation/normalizer.py) | `NormalizationConstants` - The scales of velocities, counts, charge and cooldown times |

---
