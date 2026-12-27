# Game client, bots and Bot Service

> **Covers**: The async game client, the rule-based and neural network bots, and the Bot Service
> that runs bots in live rooms.
>
> **Code**: [`bot2/src/bot/client/`](../../../bot2/src/bot/client/),
> [`bot2/src/bot/bots/`](../../../bot2/src/bot/bots/), [`geometry.py`](../../../bot2/src/bot/geometry.py),
> [`teams.py`](../../../bot2/src/bot/teams.py), [`bot2/src/bot/service/`](../../../bot2/src/bot/service/),
> [`bot2/Dockerfile`](../../../bot2/Dockerfile), [`bot2/models/`](../../../bot2/models/),
> [`k8s/`](../../../k8s/)
>
> **Related**: [Actions, data models and observation](actions-and-observation.md), [Model registry
> and metrics](registry.md), [HTTP API](../backend/http-api.md), [Bot players and Bot Action
> API](../backend/bot-api.md), [WebSocket
> protocol](../backend/websocket.md)

## Game Client (`client/`)

Async communication with the Go backend.

| Reference | Description |
|-----------|-------------|
| [game_client.py](../../../bot2/src/bot/client/game_client.py) | `ClientMode` enum - WEBSOCKET or REST mode |
| [game_client.py](../../../bot2/src/bot/client/game_client.py) | `GameClient` - Unified HTTP/WebSocket client |
| [http_client.py](../../../bot2/src/bot/client/http_client.py) | `GameHTTPClient` - Low-level REST wrapper |

**WebSocket URL:** in WebSocket mode the client opens one connection per game, to `ws_url` with
`roomId=<room ID>` added to its query. A query that `ws_url` has already is kept. A dropped
connection is not opened again.

**Order of full updates:** updates can arrive in another order than the server read their states in
(see [backend/websocket.md](../backend/websocket.md#websocket-protocol)). The client drops a full
update whose `seq` is lower than that of the last full one it applied to its cached state, so a late
one cannot bring back the blocks of a map the room has left in a [match with map
rotation](../backend/matches.md#matches). It still passes the message to its handlers, which read
the cached state. Other updates apply whatever their `seq`: they carry no blocks, only the
[crumbling platforms](actions-and-observation.md#game-state-modelsgame_statepy) that changed. A new
connection starts the order again.

**Key methods:** `connect()`, `create_game()`, `join_game()`, `get_game_state()`,
`wait_for_game_state()`, `send_keyboard_input()`, `send_mouse_input()`, `send_direction()`,
`register_message_handler()` / `unregister_message_handler()`, `get_stats()`,
`exit_game()`, `wait_closed()`, `close()`. It has no step method: the stepped environment steps
rooms itself (below).

**Key endpoints:** `/api/createGame`, `/api/joinGame`, `/api/rooms/{id}/state`,
`/api/rooms/{id}/players/{pid}/action`. The stepped environment calls `/api/createGame`,
`/api/joinGame` and `/api/training/step` itself, with one synchronous `httpx.Client`. In REST mode
`get_game_state()` polls `/api/rooms/{id}/state`, which carries no `trainingComplete`, `roomEffects`
or `lava`, so such a state is never over and has no low gravity or lava.

---

## Bot Implementations (`bots/`)

| Reference | Description |
|-----------|-------------|
| [base_bot.py](../../../bot2/src/bot/bots/base_bot.py) | `BaseBot` ABC - Abstract base class |
| [rule_based_bot.py](../../../bot2/src/bot/bots/rule_based_bot.py) | `RuleBasedBot`, `RuleBasedBotConfig`, `LIVE_RULE_BASED_CONFIG`, `RuleBasedBotRunner` - Heuristic opponent for training and live rooms |
| [rule_based_controls.py](../../../bot2/src/bot/bots/rule_based_controls.py) | `RuleBasedControls` - What the rule-based bot would choose in a policy's place, as controls, for [imitation](lineups.md#lineup-trainer-traininglineups) |
| [neural_net_bot.py](../../../bot2/src/bot/bots/neural_net_bot.py) | `NeuralNetBot`, `NeuralNetBotRunner` - Plays an SB3 model trained on controls |
| [shooting_utils.py](../../../bot2/src/bot/bots/shooting_utils.py) | `solve_aim()`, `arc_is_clear()` - Aiming over the server's arrow flight |
| [geometry.py](../../../bot2/src/bot/geometry.py) | `wrapped_displacement()` - The shorter way to a point, across the room or around its edge |
| [teams.py](../../../bot2/src/bot/teams.py) | `are_teammates()`, `is_enemy_arrow()` - Who is a teammate, and whose arrow can hit a player |
| [dodging.py](../../../bot2/src/bot/bots/dodging.py) | `choose_dodge()` - Which move makes an arrow miss |

**BaseBot methods:** `update_state()`, `decide_actions()` (abstract), `get_own_player()`,
`get_enemies()`

**Teams:** in a room with teams (a [match](../backend/matches.md#matches) with teams, or a [stepped
room](../backend/training-step.md#stepped-rooms) created with `teams`) `get_enemies()` leaves out the
bot's teammates, the living players whose `team` is its own, since nobody can harm a teammate. So a
rule-based bot closes in on, aims at and shoots only players of the other team, also when a teammate
is nearer, and it dodges only [enemy
arrows](actions-and-observation.md#egocentric-observation-observationegocentricpy), never a
teammate's. Neural network bots see teams in their observation (`teammate` in each player slot,
`enemy` in each arrow slot); a lineup run's team lineups train on them, as the runs of the shipped
medium and hard models did.

**RuleBasedBot** closes in on the nearest living enemy, keeps shooting and dodges arrows.
`decide(now_sec)` returns events, not intents: exactly what to send, in order, so its callers (the
live `RuleBasedBotRunner` and the training opponent) forward every one. Like the control mapping it
reconciles against the observed player, with one difference: it presses a move key again only when
it observes that it is not moving that way, because a live server broadcasts every key event and
each broadcast prompts another decision. The server steers by the held keys, so the bot remembers
the move key it holds and releases it before it presses the other one, and when it stops. While it
is committed or dashing it cannot steer, so it presses a key only to change direction, never to
repeat it, and the server walks that way once it lands. The runner also skips a state from less than
20 ms of sim time after that of its last decision. A dead bot sends nothing.

It never reads a clock. A shot's charge is the supplied time minus the observed `shts`, so a press
the server dropped is simply pressed again. It does not press while the observed `shcd` is later
than the supplied time, since the server drops a press during a shot cooldown. `decide_actions()`,
which the live runner calls, passes the sim time of the current state; the training opponent passes
the room's sim time.

Terms:

- **Wrapped displacement**: the shorter of the direct and the around-the-edge vector between two
  points. The wrap period is the room size plus 80 px on each axis, because the server wraps at 40
  px past each edge. Every distance and direction the bot uses is one.
- **Standoff**: the horizontal distance at which the bot stops approaching an enemy it has a clear
  shot at.
- **Minimum charge**: the shortest time the bot holds a shot.
- **Aim error**: the standard deviation, in degrees, of a normal rotation applied to each shot.
- **Reference config**: `RuleBasedBotConfig()`, the fixed setting every evaluation against
  `rule_based` uses. Changing it makes the win rates recorded against `rule_based` incomparable with
  later ones, so a unit test pins its values.

| `RuleBasedBotConfig` field | Reference config | `LIVE_RULE_BASED_CONFIG` |
|---|---|---|
| `min_charge_sec` (minimum charge) | 0.25 | 0.6 |
| `aim_error_deg` (aim error) | 0 | 6 |
| `standoff_px` (standoff) | 250 | 250 |
| `dodges` (dodge enemy arrows) | on | on |

The bot service gives live bots `LIVE_RULE_BASED_CONFIG`, which people can beat, with the settings
of the [difficulty map](#bot-service-service) laid over it for a bot added by difficulty. The aim
error is drawn from the generator passed to the bot (`rng`), which nothing else uses.

- **Shooting**: with a living enemy and an arrow it presses whenever it is neither shooting nor in a
  shot cooldown, at its own position clamped into the room. `solve_aim()` steps the arrow as the
  server does (per-axis cap of 800 px/s, 20 m/s² gravity) against the target's wrapped displacement
  and motion (an airborne target falls at the players' 35 m/s², up to their cap of 600 px/s, and a
  dashing one keeps its velocity with no gravity), with the charge held now. The bot releases once
  the minimum charge has passed, the solver has an answer with a flight of at most 0.5 s, and no
  block cuts the arc (`arc_is_clear()`). At full charge it releases anyway: along an arc of up to
  1.5 s, else straight at the enemy. So a shot never reaches the break. When no enemy is alive it
  releases straight down, where the arrow can be picked up.
- **Moving**: it walks along the wrapped displacement, across the room's edges, until it is within
  the standoff and has a clear shot, meaning that a fully charged arrow would reach the enemy within
  0.5 s. With no arrows it walks to the nearest grounded one, and with no enemy to the room's
  centre.
- **Jumping**: it jumps when the enemy is more than 60 px above, when the arrow it fetches is more
  than 20 px above (it can be out of reach from the ground), or when it is blocked (still standing
  after a decision to walk, whatever it walks toward; while committed or dashing, standing still
  does not count as blocked). The server jumps once per key-down it receives, while a jump is left,
  and holding `w` does nothing more. So the bot presses `w` again only when it is no longer rising
  and has a jump left, and it releases the key on the decision after each press. The bot does not
  plan wall jumps, but a press beside a wall in the air can make one (see
  [backend/game-objects.md](../backend/game-objects.md#player)).

- **Dodging** (`dodging.py`): it dodges an [enemy
  arrow](actions-and-observation.md#egocentric-observation-observationegocentricpy) in flight (one
  whose owner is not the bot or a teammate of it, as `is_enemy_arrow()` decides; an arrow whose
  owner is not in the state is dodged) that will come within 30 px of it in the next 0.3 s, if it has an air move left. An arrow touches a player at 20 px.
  - `choose_dodge()` steps the arrow and the bot as the server does, blocks, room wrap and the end
    of a dash included, for three moves: dash left, dash right and jump. A dash is open only when
    the dash cooldown (`dcd`) is over at the supplied time and no block level with the bot is within
    90 px, the length of a dash, on that side. It takes the move that keeps the arrow furthest away
    over the next 0.5 s, if that is at least 30 px, and otherwise does nothing. A dash cannot outrun
    a fast level arrow, so it usually jumps over those; from a slower one it can dash away.
  - The dodge's key events take the place of the walk and the usual jump for that decision; shooting
    goes on. For a dash it releases W, S and the other move key, presses the chosen one and then
    `space`, so that the dash is level, and it releases `space` on the next decision.
  - For the 0.5 s the move was chosen for, or until the arrow is gone, it keeps the same move key
    held and does not walk or jump as usual, which could take it back into the arrow. It can still
    dodge another arrow.
  - It dodges each arrow at most once.

It does not find a way around platforms or dash to attack.

**Sim time of live bots:** the server sends its sim clock as `simTimeMs` with every update and room
state (see [backend/websocket.md](../backend/websocket.md#websocket-protocol)), and
`GameState.sim_time_ms` holds it. Both bots time shots and cooldowns from it, never from a clock of
their own: the server's sim clock can be apart from any wall clock. A state without it raises a
`ValueError`.

**Bot actions:** `decide_actions()` returns `(key, pressed)`, `("mouse_left", pressed, x, y)`,
`("mouse_right", pressed, x, y)` (cancel or catch) and `("direction", radians)` tuples.

**NeuralNetBot** takes an SB3 model (anything with `predict(observation, deterministic=...)`, the
`ControlsModel` protocol). Each step it builds the egocentric observation at the sim time of the
state and with the controls it chose last, takes controls from the model (deterministically by
default), returns the control mapping's events, and keeps `controls_in_effect()` as the next
previous controls; `NeuralNetBotRunner` sends every one of them. The bot service
(`service/bot_manager.py`) loads neural network bots with `ModelRegistry.get_sb3_model()`, which
refuses a native entry before reading weights (`LegacyModelError`: it predates the SB3 format) and an
SB3 model whose spaces differ from the current ones (`ModelSpaceMismatchError`, see [Model
Registry](registry.md#model-registry-trainingregistry)); the service leaves such a model out with
one log line. Rule-based bots are unaffected.

**Decision interval:** the least wall time between two decisions of a live bot. `NeuralNetBotRunner`
skips a state that arrives sooner than that after its last decision, sends nothing for it, and
leaves the previous controls unchanged; it decides on the first state after the interval, and at
once after `reset()`. The interval is `NeuralNetBotConfig.decision_interval_ms`, timed on a
monotonic clock. Each model's interval is its own: the Bot Service sets it to `20 × decision_ticks`
ms of the model's metadata (`ModelMetadata.decision_interval_ms`, see [Model
Registry](registry.md#model-registry-trainingregistry)), 80 ms for every model whose metadata
predates the field. It equals one decision of the model's training
(`TICK_MS * ticks_per_step * decision_steps`), so the policy decides at close to the cadence it was
trained at, and a jump or dive edge lasts a whole decision. The config's own default, used where no
model's metadata is at hand, is 80 ms (`TICK_MS * DEFAULT_TICKS_PER_STEP`). It is a minimum, checked
only when a state arrives: a state that comes slightly early is skipped, and the next interval
starts from the decision that was made, so a live step runs somewhat longer than a training step,
about 90 ms on average in a local room. It also breaks a feedback loop: the server broadcasts a
state for every key event, so a bot that decided on every state and re-sent its held move key each
time would prompt its own next decision without limit.

---

## Bot Service (`service/`)

The Bot Service runs live bots: it joins games with them and plays until they leave. Players reach
it only through the backend, whose `GET` and `POST /api/rooms/{id}/bots`,
`DELETE /api/rooms/{id}/bots/{botId}` and `GET /api/botModels` ask it (see
[backend/bot-api.md](../backend/bot-api.md#bot-players)). It has no authentication, so it must not be
public. `task bot2:service` starts it, and `task bot2:service:dev` with auto-reload on
`127.0.0.1` only, both with `bot2/models/` as the registry unless `MODEL_REGISTRY_PATH` is set.

| Reference | Description |
|-----------|-------------|
| [bot_service.py](../../../bot2/src/bot/service/bot_service.py) | The HTTP API (FastAPI) |
| [bot_manager.py](../../../bot2/src/bot/service/bot_manager.py) | `BotManager` - Adds and removes bots, and keeps the limits |
| [difficulties.py](../../../bot2/src/bot/service/difficulties.py) | `DifficultyMap`, `load_difficulty_map()` - Which bot plays each difficulty |
| [websocket_bot.py](../../../bot2/src/bot/service/websocket_bot.py) | `WebSocketBotClient` - The connection of one bot |
| [\_\_main\_\_.py](../../../bot2/src/bot/service/__main__.py) | Entry point, reads the environment variables |

| Endpoint | Method | Purpose |
|----------|--------|---------|
| `/bots/spawn` | POST | Add a bot to a room |
| `/bots/{bot_id}` | DELETE | Remove a bot from its room; with `room_code`, only a bot of that room |
| `/bots`, `/bots/{bot_id}` | GET | The bots that have joined, in the order they joined, with `room_code` only those of that room; and one of them (404 while it is still starting) |
| `/bots/models` | GET | The models that loaded |
| `/health` | GET | Health check |

| Variable | Default | Meaning |
|----------|---------|---------|
| `BOT_SERVICE_HOST`, `BOT_SERVICE_PORT` | `0.0.0.0`, `8080` | Where the service listens |
| `GAME_SERVER_HTTP_URL`, `GAME_SERVER_WS_URL` | `http://localhost:4000`, `ws://localhost:4000/ws` | The game server |
| `MODEL_REGISTRY_PATH` | none | The [model registry](registry.md#model-registry-trainingregistry). Without it, or with a registry of no usable model, there are only rule-based bots, so the service starts only with no difficulty map or one of rule-based bots only (a map that names a model that did not load stops it). The image sets it to its [shipped models](#bot-service-service). The [difficulty map](#bot-service-service) is read from it too |
| `DEFAULT_DEVICE` | `cpu` | Where neural network bots run. The image has no CUDA |

**Models** are loaded once, when the service starts, and all bots of a model share it. A model that
does not load, or does not fit the observation and the controls, is left out with one line in the
log, as is one whose metadata does not validate, such as a `decision_ticks` outside 1 to 50. Each
bot decides at its model's [decision interval](#bot-implementations-bots), `20 × decision_ticks` ms
of the model's metadata, and `/bots/models` returns each model's `decision_ticks`, `difficulty` and
`champion` as part of its `ModelMetadata` (the game server reads none of the last two). A model
added to the registry later is not seen until a restart. Reading a registry writes nothing, so it
can be on a read-only filesystem. The process uses one torch thread, as one process has one CPU.

**Difficulty map:** `difficulties.yaml` in the registry's directory says which bot plays each
difficulty, `easy`, `medium` and `hard`. An entry is the rule-based bot, with any fields of
`RuleBasedBotConfig` under `rule_based`, which lay over `LIVE_RULE_BASED_CONFIG`, or a loaded model, as `{bot_type: neural_network, model_id: <id>}`. The shipped map,
[`bot2/models/difficulties.yaml`](../../../bot2/models/difficulties.yaml), changes only through a
reviewed PR, like the models. Without a registry, or with one that has no such file, the service
uses `BUILT_IN_DIFFICULTY_MAP`, whose entries are all rule-based, and logs that. The shipped map has
each difficulty play its shipped model (see Shipped model below). The built-in map has the
rule-based bot at every difficulty, with these settings:

| Difficulty | `min_charge_sec` | `aim_error_deg` | `standoff_px` | `dodges` |
|---|---|---|---|---|
| `easy` | 0.9 | 12 | 250 | off |
| `medium` (`LIVE_RULE_BASED_CONFIG`) | 0.6 | 6 | 250 | on |
| `hard` | 0.35 | 2 | 250 | on |

The map
is read once, at the start, after the models. The service does not start with a file that is not a
valid map, with an error that names the file and the difficulty (`DifficultyMapError`): a missing
difficulty, an unknown key, a value of another type or out of range (`aim_error_deg` is at least 0,
`min_charge_sec` and `standoff_px` above 0, and all are finite), a key of the other `bot_type`, or a
model that did not load. So a bot's mark never names a difficulty that it does not play.

**Shipped model:** a trained model in `bot2/models/`, a model registry in the repository that the
service's image contains. Three ship, `ppo_gen_000`, `ppo_gen_001` and `ppo_gen_002`: the champions
0, 1 and 2 of one lineage of `config/mechanics.yaml`, which decides every 80 ms (`decision_ticks` 4), tagged `easy`, `medium` and
`hard`, each as champion 0, in their metadata, which the shipped difficulty map plays at those difficulties. Each passed
the [champion gate](champion-gate.md), so it beats the rule-based bot of the reference config, in one
life and first to 5 kills, and every combination of the easier ones, on every map and scenario. `/bots/models` lists the three, and adding a `neural_network` bot of any other model answers
400, "Model '<id>' is not available". Loading a model can run code from its file, so models come
only through a reviewed PR, which copies one there from the registry it was trained in (see the
[bot2 README](../../../bot2/README.md#shipping-a-model)). `TestShippedModels` fails if one does not
load or fit, if the shipped map does not have each difficulty play a shipped model of that
difficulty, or if a model's recorded gate does not show, by the 95% Wilson interval, that it beats the
rule-based bot and every easier model. The model files are stored in Git LFS, and the image build fails when one is an
LFS pointer rather than the model; it builds with no models, and fails without
`bot2/models/index.yaml`.

**Deployment:** `task compose` and the [kind deployment](../../../k8s/README.md) run the image built
from `bot2/Dockerfile` and set `BOT_SERVICE_URL` on the backend. It is never published to a host
port or routed to by the tunnel. A release publishes the image as `bot2`, with the shipped models in
it; [Running the Bot Service from a
Release](../../../k8s/README.md#running-the-bot-service-from-a-release) says what a cluster has to
set.

**Adding a bot:** the body of `/bots/spawn` is `room_code`, `room_password` (default `""`) and
`bot_config`: `player_name` (default `Bot`) and either `difficulty`, or `bot_type` (`rule_based` or
`neural_network`) with `model_id` or else `generation` (the first loaded model of that generation).
With `difficulty` the bot of the difficulty map plays, and the service appends the **difficulty
mark**, ` (E)`, ` (M)` or ` (H)` (`DIFFICULTY_MARKS`), to the name. A bot is described (`BotInfo`) by
`bot_id`, `bot_type`, `model_id`, `difficulty` (null for a bot added by `bot_type`), `player_name`
(with its mark), `room_code` and `is_connected`; for a bot added by difficulty, `bot_type` and
`model_id` are those of the map's entry.
`/bots/spawn` answers once the bot has joined (its WebSocket connection included)
or was refused, and after 8 s at the latest (`SPAWN_TIMEOUT_SEC`), below the 10 s for which the
backend waits. A bot that has not joined by then is given up, and what it holds is closed after the
answer. If its join did succeed, the server removes the player that never connected. The join is
sent once and never retried, as a lost answer may hide a join that succeeded. A refusal has the body
`{"success": false, "bot_id": null, "error": "..."}`:

| Case | Status |
|------|--------|
| The bot joined | 200 |
| The bot's join was refused | That of the join, with its error and `Retry-After` |
| A limit of the service | 409 for the room, 503 for the service |
| A model that did not load or does not exist, or no loaded model of the `generation` | 400 |
| A model for a rule-based bot, or none for a neural network bot; both or neither of `difficulty` and `bot_type`; a `difficulty` with a model, or an unknown one | 422, FastAPI's own answer, without `error` |
| Any other failure | 500, "The bot could not be added" |
| Joining took over 8 s, or the game server did not answer | 504 |

Any other exception is only logged, as its text can hold internal addresses.

**Limits:** at most 4 bots in a room (`MAX_BOTS_PER_ROOM`) and 50 in all (`MAX_BOTS`). A bot holds
its place from the start of the spawn until the spawn fails or the bot leaves. A spawn that timed
out frees its place with its answer, so for a moment the game server can hold a player more than the
limits allow. That one never plays: the cleanup of the spawn or of the server removes it.

**The room of a request:** `GET /bots` and `DELETE /bots/{bot_id}` take an optional query parameter
`room_code`, which the backend always sends with the code of the room the request is for. With it,
`GET /bots` lists only the bots of that room, and `DELETE` answers 404 for a bot of another room,
which plays on. The code matches in any case, as the game server finds a room by its code in any
case.

**When a bot leaves:** a bot joins with `isBot: true`, as a [bot
player](../backend/bot-api.md#bot-players), so it does not keep its room alive. It leaves the service
when it is removed, when its connection closes, or when it got no `GameState` for 30 s
(`GAME_STATE_TIMEOUT_SEC`). The server sends every room a full update each 10 s, and removing a room
closes no connection, so that is how a bot notices that its room is gone.

**The client of a join:** the bot's join carries the `X-Forwarded-For` of the spawn request, so that
it counts for the client that added the bot (see [Client
Limits](../backend/siem-and-limits.md#client-limits)). The header holds an address, so it is logged
nowhere. uvicorn runs without proxy headers for that reason: with them it would write the address
into its access log.

---
