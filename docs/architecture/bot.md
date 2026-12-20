# bot2/ Architecture - ML Training Framework

Python-based reinforcement learning framework for training TowerFall bots using PPO (Proximal Policy Optimization).

## Project Summary

This module provides infrastructure for training neural network agents to play TowerFall via the game server API. It trains Stable-Baselines3's PPO on a stepped vector environment, in which the server's training rooms advance only when stepped, and includes metrics logging and model versioning.

**Key capabilities:**
- PPO training with Stable-Baselines3, configured from `PPOConfig`
- A stepped vector environment: one HTTP request steps every room
- Self-play: one learner trained against a pool of its own snapshots
- The lineup trainer: one learner trained on many lineups of 1v1 and free-for-all rooms at once, in worker processes, from a spec file
- Model registry with versioning and metadata tracking
- TensorBoard integration and dashboard visualization

## Directory Structure

```
bot2/src/bot/
├── atomic_file.py          # Whole-file replace and read, for files processes share
├── controls.py             # Controls and the control mapping (training and live bots)
├── geometry.py             # Displacement in a room whose edges wrap (bots and observation)
├── teams.py                # Teammates and enemy arrows (bots and observation)
├── bots/                   # Bot implementations (rule-based, trained)
├── cli/                    # Typer CLI commands
│   └── utils/              # Output and progress helpers of the commands
├── client/                 # Game server communication (HTTP/WebSocket)
├── config/                 # Configuration models (Pydantic/YAML)
├── dashboard/              # Training metrics visualization
├── gym/                    # Stepped vector environment, opponents, reward, termination
├── models/                 # Pydantic data models for game state
│   ├── base.py             # Point and BaseObjectState, the base of the object models
│   └── room_settings.py    # RoomSettings: the maps and settings a run's rooms are created with
├── observation/            # State-to-observation conversion
├── service/                # The Bot Service: live bots, over an HTTP API
└── training/               # Orchestration, metrics, model registry
    ├── server_manager.py   # GameServerManager and TrainingGameConfig: the training games' settings
    ├── exceptions.py       # GameServerError and its subclasses, the errors of GameServerManager
    ├── lineups/            # The lineup trainer: lineup specs, worker processes, snapshots
    ├── metrics/            # Logging infrastructure
    └── registry/           # Model persistence and versioning

bot2/models/                # The shipped models: a registry with none until one is trained on the current observation
bot2/scripts/
├── coverage_table.py       # Per-package Markdown table from a coverage.py JSON report (task bot2:test:unit:cover)
├── train_lineups.py        # Runs a lineup spec (bot.training.lineups); parses arguments only
├── train_pipeline.py       # Runs the champion pipeline (bot.training.champion_pipeline); parses arguments only
└── train_free_for_all.py   # How ppo_gen_002 was made; takes the registry of its starting models
```

## Core Components

### Actions (`controls.py`)

**Controls** are what a player is holding this step: move (none, left, right), jump (up, down), dive (up, down), dash (up, down), shoot (release, hold, cancel), and an aim bucket (0 to 15, each 22.5 degrees, bucket 0 pointing along +x and bucket 4 along +y). A policy chooses controls; its action space is `MultiDiscrete(CONTROL_DIMS)` = `MultiDiscrete([3, 2, 2, 2, 3, 16])`, in that order. The shoot control is the `Shoot` enum: `RELEASE` 0, `HOLD` 1, `CANCEL` 2.

The **control mapping** is the function from the previous controls, the wanted controls and the player's observed state to the key, click and direction events that make the game match what is wanted. It is pure (no I/O, and the caller supplies the time in milliseconds), and training and the live `NeuralNetBot` both use it. The server tracks which move keys a player holds: each key-down sets the velocity again, and the held key takes over when a dash, a commitment or the 0.2 s after a wall jump ends, during which keys steer nothing (see [backend.md](backend.md#player)). A wall still zeroes velocity until the next key-down. A death, a respawn or a lost connection releases every key. Input for a dead player, a click outside the room, a shot with no arrows, a press during a shot cooldown, or a catch during a catch window or cooldown is dropped. So the mapping reconciles against the observed player:

- Move: key-down for the held direction every step while held; key-up on release or flip.
- Jump and dive (the server's fast-fall): key-down when the control goes from up to down, key-up when it goes back.
- Dash: the same edges of `space`. A dash held down dashes once; the server drops a press during the dash cooldown or with no air move left, and the control has to go up before it can press again.
- Shoot: on hold, a left click-down when the player is not shooting; on release, a left click-up when it is. A dropped click is retried next step.
- Cancel: a right-click at the player's position. While the player is shooting it ends the charge with no arrow, no arrow lost and no cooldown. Otherwise it starts a catch (see [backend.md](backend.md#player), Catching), and is sent only when no catch window is open (`cth`) and the catch cooldown is over (`ccd` against the supplied time), so a policy that keeps choosing it does not flood the server.
- Aim: a `("direction", radians)` event when the bucket changes, or when the observed direction differs from the bucket's angle (the server resets it on spawn and respawn).
- Click target: the player's position plus up to 100 px along the aim, shortened to stay inside the room. With no such point a click-down is skipped and tried again next step; a click-up, which the server accepts anywhere, goes to the unshortened point so the arrow still flies along the aim.
- Order: the move, jump and dive keys, then the direction event, then `space`, then the click. The server sets a dash's direction on the press, from the held keys or else the aim, so the dash goes the way this step chose.
- Nothing is sent for a dead player.
- Previous controls: after each step the caller keeps `controls_in_effect(wanted, player)` as the next step's previous controls. It is `wanted`, except that jump, dive and dash count as released while the player is dead, so one of them held through death is pressed again on respawn, and a cancel is recorded as released, since nothing is held after it. A hold after a cancel presses again because the player is observed not shooting. The observation is built with `wanted` itself, so the policy sees that it cancelled.

| Reference | Description |
|-----------|-------------|
| [controls.py](../../bot2/src/bot/controls.py) | `Move`, `Shoot` - Horizontal movement and shoot controls |
| [controls.py](../../bot2/src/bot/controls.py) | `CONTROL_DIMS = (3, 2, 2, 2, 3, 16)` |
| [controls.py](../../bot2/src/bot/controls.py) | `Controls` - Held controls, `from_action()` / `to_action()` |
| [controls.py](../../bot2/src/bot/controls.py) | `click_target()` - Click point along the aim, inside the room |
| [controls.py](../../bot2/src/bot/controls.py) | `controls_in_effect()` - Previous controls for the next step |
| [controls.py](../../bot2/src/bot/controls.py) | `map_controls()` - The control mapping |

---

### Learner (Stable-Baselines3)

Training uses Stable-Baselines3's `PPO` with `MlpPolicy`: separate policy and value MLPs over the egocentric observation, a `MultiDiscrete` action distribution over the controls, GAE with time-limit bootstrapping (from `infos[i]["TimeLimit.truncated"]` and `terminal_observation`), and clipped policy updates. `PPOConfig` (see Configuration) supplies every hyperparameter. Two slow-marked tests in [test_sb3_learning.py](../../bot2/tests/unit/test_sb3_learning.py) fail unless it learns (`task bot2:test:unit:slow`). There is no in-repo network or trainer.

---

### Data Models (`models/`)

Pydantic v2 models for type-safe game state serialization. The models of the server's messages and states, from `Point` and `BaseObjectState` in [base.py](../../bot2/src/bot/models/base.py) on, use `model_config = ConfigDict(populate_by_name=True)` with field aliases for snake_case/camelCase mapping. Not all do: `GameConstants` is a plain `BaseModel`, and `RoomSettings`, `ScenarioSpec` and `ScenarioSettings` are frozen and refuse unknown keys (`ConfigDict(frozen=True, extra="forbid")`).

`ModelMetadata`, the registry's record of a trained model (with its `decision_ticks` and, for a champion, its `difficulty` and `champion` number), is under [Model Registry](#model-registry-trainingregistry).

#### Game Constants (`models/constants.py`)

| Reference | Description |
|-----------|-------------|
| [constants.py](../../bot2/src/bot/models/constants.py) | `GameConstants` - Physics and game parameters |
| [constants.py](../../bot2/src/bot/models/constants.py) | `GAME_CONSTANTS` - Module-level instance |
| [constants.py](../../bot2/src/bot/models/constants.py) | `ObjectTypes` - Type constants |
| [constants.py](../../bot2/src/bot/models/constants.py) | `StateKeys` - Short names from server |
| [constants.py](../../bot2/src/bot/models/constants.py) | `TICK_MS`, `DEFAULT_TICKS_PER_STEP` - Length of a training step, shared by training and live bots |
| [scenarios.py](../../bot2/src/bot/models/scenarios.py) | `MAP_TYPES` - The shipped maps, which a spec's `scenarios.maps` may name. `TestMapTypes.test_match_backend` compares it with the backend's `game_maps/meta/` files |
| [constants.py](../../bot2/src/bot/models/constants.py) | `ITEM_KINDS`, `ARROW_ITEM_KINDS` - The item kinds in the order of the backend's `ItemKinds()`, which the observation one-hot encodes. `TestItemKinds.test_match_backend` in bot2 and `TestItemKinds_MatchBotObservation` in the backend both compare the two lists, so a kind added on one side fails until the other follows |

**Key constants:** Tick rate 50 Hz, gravity 35 m/s² for players and 20 m/s² for arrows, player speed 15 m/s, jump speed 26.5 m/s, max 4 arrows, room 800×800 px

#### Game Objects (`models/game_objects.py`)

| Reference | Description |
|-----------|-------------|
| [game_objects.py](../../bot2/src/bot/models/game_objects.py) | `PlayerState` - Player character state, with its `team` (1 or 2) in a match with teams and `None` in other rooms, the arrow item it holds (`item`, from `itm`, `""` for none), its player items (`effects`, from `fx`: kind to the sim time in ms at which it ends, 0 for a shield) and `cloaked` (`clk`, true for the [hidden state](backend.md#item) of a cloaked player) |
| [game_objects.py](../../bot2/src/bot/models/game_objects.py) | `ArrowState` - Arrow projectile state, with the arrow item whose power it has (`kind`), `armed` (`arm`, a mine that players set off), `reach` (`rch`, of an open black hole) and `bounces` (`bnc`) |
| [game_objects.py](../../bot2/src/bot/models/game_objects.py) | `BlockState` - Static platform with bounds |
| [game_objects.py](../../bot2/src/bot/models/game_objects.py) | `ItemState`, `TileState` (a jump pad or spikes), `CrumbleState` (a crumbling platform, with `gone` and `goes_ms`) |

#### Game State (`models/game_state.py`)

| Reference | Description |
|-----------|-------------|
| [game_state.py](../../bot2/src/bot/models/game_state.py) | `GameUpdate` - WebSocket update message, with `roomEffects`, the `lava` of `match` (`MatchUpdate`) and the `disabledFeatures` of `settings` (`RoomSettingsUpdate`) |
| [game_state.py](../../bot2/src/bot/models/game_state.py) | `LavaInfo` - When and where the lava of sudden death rises: `risen(now_ms)`, `surface_y(now_ms)` |
| [game_state.py](../../bot2/src/bot/models/game_state.py) | `GameState` - High-level state container |
| [game_state.py](../../bot2/src/bot/models/game_state.py) | `GameState.from_update()` - Parse GameUpdate |

`from_update()` keeps objects of the types `player`, `arrow`, `block`, `bullet`, `item`, `jump_pad`, `spikes` and `crumble`, in `players`, `arrows`, `blocks`, `bullets`, `items`, `jump_pads`, `spikes` and `crumbles`, and skips the others. An item marked destroyed (taken) leaves `items`. It also keeps the update's `roomEffects` in `room_effects` and the `lava` of its `match` in `lava`, each of which an update leaves out when there is none, so a state built from an update without them has none. `disabled_features` is the `disabledFeatures` of the update's `settings`, which only full updates of rooms that are not training rooms carry; an update without `settings` keeps the disabled features of the state it updates. Every new field has a default, so a state without them parses. A [crumbling platform](backend.md#crumbling-platform) (`crumble`) is in `crumbles` whether or not it is gone, and one that is not gone is one of the `blocks` too, kept under its ID with its `pts`, so bots do not aim through it or step into its gap, and one that is gone is not: a full update or any other update that carries it with `gone` true takes it out, and one with `gone` false puts it back. A `goesMs` that is set changes nothing until it goes. Updates apply in the order they arrive, so a late one can show a bot an old `gone` until the next full update, at most 10 s later. The [stepped environment](#stepped-vector-environment-gymstepped_envpy) builds its states from step results instead, with the same rules for crumbling platforms and items.

#### API Models (`models/api.py`)

Request/response models for REST API: `CreateGameRequest`, `JoinGameRequest`, `GetGameStateResponse`, `BotActionRequest`, etc.

#### WebSocket Models (`models/websocket.py`)

Message types for real-time communication: `KeyStatusRequest`, `SpectatorUpdate`, `CreateGameWSRequest/Response`, etc.

---

### Game Client (`client/`)

Async communication with the Go backend.

| Reference | Description |
|-----------|-------------|
| [game_client.py](../../bot2/src/bot/client/game_client.py) | `ClientMode` enum - WEBSOCKET or REST mode |
| [game_client.py](../../bot2/src/bot/client/game_client.py) | `GameClient` - Unified HTTP/WebSocket client |
| [http_client.py](../../bot2/src/bot/client/http_client.py) | `GameHTTPClient` - Low-level REST wrapper |

**WebSocket URL:** in WebSocket mode the client opens one connection per game, to `ws_url` with `roomId=<room ID>` added to its query. A query that `ws_url` has already is kept. A dropped connection is not opened again.

**Order of full updates:** updates can arrive in another order than the server read their states in (see [backend.md](backend.md#websocket-protocol)). The client drops a full update whose `seq` is lower than that of the last full one it applied to its cached state, so a late one cannot bring back the blocks of a map the room has left in a [match with map rotation](backend.md#matches). It still passes the message to its handlers, which read the cached state. Other updates apply whatever their `seq`: they carry no blocks, only the [crumbling platforms](#game-state-modelsgame_statepy) that changed. A new connection starts the order again.

**Key methods:** `connect()`, `create_game()`, `join_game()`, `get_game_state()`, `wait_for_game_state()`, `send_keyboard_input()`, `send_mouse_input()`, `send_direction()`, `register_message_handler()` / `unregister_message_handler()`, `reset_game()`, `get_stats()`, `exit_game()`, `wait_closed()`, `close()`. It has no step method: the stepped environment steps rooms itself (below).

**Key endpoints:** `/api/createGame`, `/api/joinGame`, `/api/rooms/{id}/state`, `/api/rooms/{id}/players/{pid}/action`. The stepped environment calls `/api/createGame`, `/api/joinGame` and `/api/training/step` itself, with one synchronous `httpx.Client`.

---

### Gymnasium Environments (`gym/`)

One environment, built on the server's stepped rooms. The server must run with `TRAINING_STEP_API_ENABLED=true`.

#### Stepped vector environment (`gym/stepped_env.py`)

| Reference | Description |
|-----------|-------------|
| [stepped_env.py](../../bot2/src/bot/gym/stepped_env.py) | `SteppedVecEnv` - SB3 `VecEnv` over stepped rooms |
| [stepped_env.py](../../bot2/src/bot/gym/stepped_env.py) | `reset()` - Create rooms on first use, then one reset step |
| [stepped_env.py](../../bot2/src/bot/gym/stepped_env.py) | `step_wait()` - One step request per server step of a decision, then one reset request for ended envs |
| [opponents.py](../../bot2/src/bot/gym/opponents.py) | `Opponent` Protocol, `StationaryOpponent`, `RuleBasedOpponent`, `VariedRuleBasedOpponent`, `make_opponent()`, `evaluation_stage()` |
| [stepped_env.py](../../bot2/src/bot/gym/stepped_env.py) | `SteppedEnvError` and its subclasses `TrainingStepAPIDisabledError`, `RoomStepError`, `SimTimeMismatchError` |
| [stepped_env.py](../../bot2/src/bot/gym/stepped_env.py) | `CoalescingTransport` - Sends each request in one write |
| [scenarios.py](../../bot2/src/bot/models/scenarios.py) | `ScenarioSpec`, `ScenarioSettings`, `Scenario`, `build_scenarios()`, `ScenarioDeck` - The scenarios a run's rooms draw, and the deck that deals them |

**Spaces:** `action_space = MultiDiscrete(CONTROL_DIMS)` = `MultiDiscrete([3, 2, 2, 2, 3, 16])`; `observation_space = Box([-1, 1], shape=(EgocentricObservationConfig().total_size,))`, 581 with the defaults.

**Rooms.** Each env is one stepped room created through `POST /api/createGame` with `trainingMode`, `stepped`, `disableRespawnTimer`, a `seed` and the run's room settings, with an opponent player joined through `POST /api/joinGame`. Rooms are created on the first `reset()` and reused afterwards, except that a room drawing scenarios (see Scenarios below) is created again for each new card. Every room seed derives from the run seed, the env index and the episode number (`derive_seed`), so two environments with the same run seed and the same actions see the same games. Creation and joining retry only a request that never reached the server (`httpx.ConnectError`, `ConnectTimeout` or `PoolTimeout`), as a lost answer may hide a create or join that succeeded: retrying it would leave an orphan room or join a second opponent. Any other transport error stops the run. A step result with a player the env did not join, in its object states or its player stats, stops the run too. `close()` asks the server to remove the rooms, which count towards its limit of 256 stepped rooms; if that fails it logs a warning, and the server removes them after 10 idle minutes.

**Room settings.** A run's **room settings** (`RoomSettings`, [room_settings.py](../../bot2/src/bot/models/room_settings.py)) are the maps, item drops, item kinds, item interval, sudden death, lava delay and disabled features its rooms are created with: `map_types` (a list) or `map_type` (one map, the same as `map_types: [map_type]`; setting both is refused), `item_drops`, `item_kinds`, `item_drop_interval_sec` (1 to 60), `sudden_death`, `lava_delay_sec` (0 to 60) and `disabled_features` (`jump_pads`, `spikes`, `crumbling_platforms`), with the meaning each has on [`POST /api/createGame`](backend.md#http-api). `item_kinds` or `item_drop_interval_sec` without `item_drops`, `lava_delay_sec` without `sudden_death`, an unknown or repeated item kind or feature, and an empty list are refused, naming the field. Room i of an env plays `map_types[i % len(map_types)]` for the whole run, so 16 rooms on two maps have 8 on each; a run of one room sees one map, so spread maps across rooms or lineups. Its lava rises `lava_delay_sec` after each reset. A setting at its default adds nothing to the create request, so a run that sets none creates the rooms it did before them, on the `default` map. A server that predates a setting answers 400, and the env stops with a `SteppedEnvError` that quotes the server's message and adds that, if the message names one of the settings the run sends, the server may predate it. `SteppedVecEnv` takes `room_settings` (or `map_type` alone); `OrchestratorConfig.game_config` and `LineupSpec` carry the fields flat, and every training and evaluation room of a run, and `bot model evaluate --config`, uses them.

**Scenarios.** Instead of fixed room settings, a run's rooms can draw scenarios from a deck. A **scenario** is a map plus room settings: item drops on or off, sudden death on or off, and jump pads, spikes and crumbling platforms each on or off. Each of those five on/off settings is a **switch**. `ScenarioSpec` ([scenarios.py](../../bot2/src/bot/models/scenarios.py)) lists `maps` (default: every map of `GET /api/maps`; a name not in `MAP_TYPES`, the shipped maps, or one listed twice is refused) and, for each switch, `on`, `off` or `either` (default `either`; YAML's bare `on` and `off`, which it reads as booleans, are taken as `on` and `off`). `ScenarioSettings` adds `item_kinds`, `item_drop_interval_sec` and `lava_delay_sec`, with #423's meaning, for every scenario that has items or sudden death; each is refused if its switch is `off`. `SteppedVecEnv` takes `scenarios` (a `ScenarioSettings`, refused together with `map_type` or room settings other than the default ones) and `scenario_episodes` (default 20). On its first `reset()` it reads `GET /api/maps` and builds every scenario the spec allows (`build_scenarios`): a hazard switch varies only on a map whose layout has that hazard (`J`, `S`, `C`), so no two scenarios are the same game, and on a map without one the scenario has it on, as the room does. With every switch `either`, the six maps without hazards have 4 scenarios each, Cloud Castle, whose only hazard is its crumbling platforms, 8, and the Foundry 32: 64 in all. A map the server does not list, or a server that sends no layouts, stops the env with a `SteppedEnvError`.

The **scenario deck** (`ScenarioDeck`) deals them in a shuffled order that gives each map an equal share: in rounds of one card per map, in a new shuffled order each round, each map from its own pile of its scenarios, dealt without replacement and reshuffled when empty. So with every switch `either` every 256 cards hold each of the Foundry's 32 scenarios once, each of Cloud Castle's 8 scenarios 4 times and each other map's 4 scenarios 8 times. The deck's order derives from the run seed. Each room takes a card when it is created, in env order, and again after every `scenario_episodes` of its episodes: a new card closes the room and creates a new one with that scenario, in the auto-reset path of `step_wait()`, before the reset request, and joins the opponents, whose player IDs are then the new room's. The close comes first, so the env never holds more than `num_envs` rooms. The new room continues the env's episode count, which its create and reset seeds derive from, so its seeds do not repeat earlier episodes'. A failed close logs one warning per room and the run goes on (the server removes the room after 10 idle minutes); a failed create stops the run as the first one does. Each room's observation reads `disabled_features` from its own scenario. A new card costs a close, a create and the joins, in series inside one `step_wait()`: at 20 episodes per card, one per several thousand steps per room. Only a lineup spec takes `scenarios`; the CLI orchestrator keeps fixed room settings.

Instead of a deck, `room_scenarios` gives each room a list of scenarios up front, as the [champion gate](#evaluation-trainingpolicy_rolloutpy) deals them: room i plays `room_scenarios[i]`, one episode per scenario in order, and keeps its last scenario after the list ends. A room is closed and created again, as for a new card, only when its next episode's scenario differs from its current one. `scenarios`, if given with it, supplies the item and lava settings; no deck is built and `GET /api/maps` is not read. It is refused with `map_type` or room settings other than the default ones, and unless it holds a non-empty list for each room. `map_layouts()` reads `GET /api/maps` and returns each map's layout by map type, creating no room; it raises `SteppedEnvError` when the maps cannot be read or the server sends no layouts.

**State.** A reset result carries the map's blocks, jump pads and spikes, which never change, and later results do not, so they are kept from the reset. Every result carries the players, arrows, items and every crumbling platform: the state's `items` are the result's, without a taken one, a crumbling platform is in `crumbles`, and in `blocks` while it is not gone, so it leaves the blocks on the step it is reported gone and comes back on the step it is reported not gone. `room_effects` and `lava` are the result's top-level `roomEffects` and `lava`, and `disabled_features` are those the room was created with (the run's room settings, or the room's scenario), since a stepped room's results carry no settings, so the observation shows a hazard that is off as absent.

**Per-player views.** A result carries the true states of every player, and in `cloaked` the hidden state of each cloaked one (see Cloak under [Item](backend.md#item)). Each player sees what the server would show it: its **view** is the room's state with the hidden state in place of every other cloaked player. The learner's observation is built from the agent's view, and each opponent gets its own view of each room, so a cloaked opponent is at its last shimmer with `cloaked` 1 in the learner's observation while its own policy sees its true state. The control mapping and the inspection method `game_state()` use the true state.

**Steps.** `ticks_per_step` (default 4, 80 ms of sim time) sets how far each server step advances every room. Each server step is one `POST /api/training/step` covering every room, and a vector step is one decision of `decision_steps` server steps (see Decision steps below): on its first server step the agent's controls go through the control mapping, and on every server step the opponent (see [Opponents](#opponents)) adds its events. The response's object states (see State below) become each room's `GameState`, the observation is built with the room's `simTimeMs` as the current time, and reward and termination come from `StandardRewardFunction` and `TerminationTracker`, fed from the response's player stats. Each episode starts with every control released.

**Decision steps.** `decision_steps` (default 1) is how many server steps one env step spans: one env step is one decision of the agent, and "server step" is one step request. With `decision_steps` k, `step_wait()` sends k requests. The agent's controls go through the control mapping on the decision's first server step only, and it sends nothing on the other k − 1, as a live bot sends nothing between decisions. That is narrower than holding its controls: the mapping is not run again, so a wall stop (the move key is pressed every mapped step, since a wall zeroes velocity) or a click the server dropped is corrected only at the next decision. The opponents are called, and send events, on every server step, so the agent trains against full-speed play. The env step's reward is the sum of its server steps' rewards, so the timestep penalty per second of sim time does not change, and each room's sim time rises by k × `ticks_per_step` × 20 ms per env step. A room whose episode ends inside a decision still takes the decision's remaining server steps, with no agent events, and what they return is ignored: its terminal observation, reward and info come from the server step it ended on, and it is reset at the end of `step_wait()`, so every room takes the same requests. Episode limits (`max_episode_steps`, the termination config's `max_timesteps`) and `infos[i]["episode"]["l"]` count server steps, so an episode lasts at most 60 s of sim time at any interval. `ticks_per_step × decision_steps` is the decision interval in ticks, at most 50 (1 s): it is what a run's models record as `decision_ticks`.

**Free-for-all.** `extra_opponents` adds an opponent player per entry, each played by an opponent of its own. Such a room is created with `disableRespawn`, so the dead stay dead as in a round of a match (a server whose response does not confirm it raises a `SteppedEnvError`), and by default it uses `TerminationConfig.last_one_standing()`; a `last_standing` config for another number of opponents is refused. Which of the players the agent is, is drawn for each episode: players are placed in the order they joined, and on a map with fewer spawn locations than players (the default map has two) the last one starts on top of another and dies first more often, so an agent that always joined first would have an easier game than its opponents. The draw depends only on the run seed, the env and the episode. `bot model evaluate --num-opponents 2` plays one, and a comma-separated `--opponent ppo_gen_001,ppo_gen_002` names a different opponent for each seat. Training through the CLI has one opponent.

**Auto-reset.** An env whose episode ended is reset within the same step, in SB3's convention: one more request resets only the ended rooms; the returned observation is the new episode's first; `infos[i]["terminal_observation"]` holds the ended episode's last; `infos[i]["TimeLimit.truncated"]` is true when the time limit cut it off rather than a termination rule; and `infos[i]["episode"]` holds its return (`r`, the sum of its rewards), length in server steps (`l`), kills, deaths, outcome (`win`, `loss` or `draw`) and its `cause` (`arrow`, `stomp`, `other`, or `None` for a draw or a free-for-all won without a kill), whether it was a `trade` (see [Termination](#termination-gymterminationpy)), the agent's `catches`, `shots` and `dashes`, and its `scenario`: the map (`map`) and the five switches (`item_drops`, `sudden_death`, `jump_pads`, `spikes`, `crumbling_platforms`, each true or false) it was played with, those of the run's room settings when the rooms draw no scenarios. The opponent is reset for the ended envs.

**Errors stop the run.** A step is not idempotent (replaying one advances the room twice), so it is sent exactly once. A transport failure, a non-200 response, a room entry with an `errorCode`, or a `simTimeMs` that did not rise by exactly 20 ms × `ticks_per_step` raises a `SteppedEnvError` naming the room and the values; no observation is returned. So do player stats without `stompKills`, `catches`, `arrowsShot` or `dashes`: the server predates them, and reading them as 0 would record its stomps as arrow kills and the agent's actions as none. A server without the step API fails at reset with `TrainingStepAPIDisabledError`, whose message names `TRAINING_STEP_API_ENABLED`.

**Throughput.** Against a local server, 8 envs with random actions run at well over the 1,000 env-steps per second floor (`tests/integration/test_stepped_env.py::TestThroughput`, slow). httpx writes a request's headers and body separately; behind Docker Desktop's port proxy the second write waited for a delayed ACK, about 40 ms per request, so `CoalescingTransport` buffers a request's writes and sends them together.

#### Reward Function (`gym/reward.py`)

| Reference | Description |
|-----------|-------------|
| [reward.py](../../bot2/src/bot/gym/reward.py) | `RewardConfig` - Reward parameters |
| [reward.py](../../bot2/src/bot/gym/reward.py) | `RewardFunction` Protocol |
| [reward.py](../../bot2/src/bot/gym/reward.py) | `StandardRewardFunction` - Default implementation |

**Defaults:** kill_reward=1.0, death_penalty=-1.0, timestep_penalty=-0.001, stomp_kill_reward=None (a stomp earns `kill_reward`). A training config's `stomp_kill_reward` sets the last one; a value below 1.0 trains a bot that wins more by arrow and less by landing on the opponent. `win_reward` (0.0), which the environment adds when the agent wins the episode, is for free-for-alls, where a kill is not yet a win.

#### Termination (`gym/termination.py`)

| Reference | Description |
|-----------|-------------|
| [termination.py](../../bot2/src/bot/gym/termination.py) | `TerminationConfig` - Episode end conditions; `one_life()` preset |
| [termination.py](../../bot2/src/bot/gym/termination.py) | `TerminationTracker` - Track and check conditions |
| [termination.py](../../bot2/src/bot/gym/termination.py) | `episode_outcome()` - Win, loss or draw from an episode's kills and deaths |

**Defaults:** max_timesteps=10000, max_deaths=5, use_game_over_signal=True. A termination condition met on the step that also reaches `max_timesteps` terminates the episode rather than truncating it.

**One-life episodes.** Training and evaluation use `TerminationConfig.one_life(max_timesteps)`: the episode terminates at the first agent death or the first opponent death, and is truncated at the step limit: `OrchestratorConfig.max_episode_steps` (750 steps with the defaults) in training, and `min(max_episode_steps, max_eval_episode_steps)` in the orchestrator's evaluations (`max_eval_episode_steps` defaults to 10,000, so it only matters when set lower). `bot model evaluate` uses its `--max-steps` (default 750). The rooms respawn a killed player within the tick (`disableRespawnTimer`), and the room is reset for the next episode. Because one step spans several ticks, the step that ends an episode can report the opponent killed, respawned and killed again; kills past `max_opponent_deaths` (or `target_kills`) and deaths past `max_deaths` happen after the episode ended, so they earn no reward and are not counted. A one-life win therefore counts one kill.

**Last one standing.** `TerminationConfig.last_one_standing(opponents, max_timesteps)` is for free-for-alls: the episode terminates when the agent or every opponent is dead. It is a loss if the agent died, also together with the last opponent, a win if every opponent died, whoever killed them, and a draw at the step limit. A win without a kill has no cause.

**Cause and trades.** The server counts stomp kills apart from kills, so `TerminationTracker` knows what decided an episode: in a win the agent's last kill, in a loss its last death, each an `arrow`, a `stomp` or, for a death, `other`. When one step reports several kills the step's order is unknown, and it counts as a stomp if any of them was one. **Cause `other`** is the cause of a death that no opponent is credited with, such as spikes, lava or the agent's own bomb: a step in which the agent's deaths rise and no opponent's kills do (the environment passes the opponents' new kills as `new_opponent_kills`; without them a death is an `arrow` as before). A blast credited to an opponent stays an `arrow`. With several opponents, one opponent killing another in the step the agent dies in the lava makes that death an `arrow`. The outcome rules do not change: the agent's death is a loss whatever its cause, and an opponent death the agent did not cause, as on spikes, is a draw in 1v1. A `trade` is an episode in which the agent and the opponent died in the same step. A one-life trade is a loss, by whatever killed the agent.

- **Outcome**: how an episode ended for the agent. `win`: the agent killed the opponent, with an arrow or a stomp, or in a free-for-all outlived every opponent. `loss`: the agent died; a step in which both players die is a loss, so trading lives is not rewarded. `draw`: the step limit was reached (or, rarely, the opponent died to its own arrow). With several lives, the agent won when it killed more often than it died.
- **Win rate**: wins divided by completed episodes, draws counted as not won.
- **Decisive win rate**: wins divided by wins plus losses, draws left out. Used to compare two policies; `bot model evaluate` prints it with its 95% Wilson interval.

The reward is unchanged (+1 per kill, -1 per death, -0.001 per step), so a win after `n` steps returns `1 - 0.001 n`, a loss `-1 - 0.001 n` and a draw `-0.001 n`.

#### Opponents

| Reference | Description |
|-----------|-------------|
| [opponents.py](../../bot2/src/bot/gym/opponents.py) | `Opponent` Protocol; `unknown_opponent_message()` |
| [opponents.py](../../bot2/src/bot/gym/opponents.py) | `StationaryOpponent`, `stationary_opponent` |
| [opponents.py](../../bot2/src/bot/gym/opponents.py) | `RuleBasedOpponent` - One `RuleBasedBot` per env |
| [opponents.py](../../bot2/src/bot/gym/opponents.py) | `VariedRuleBasedOpponent` - The same, with settings drawn per episode |
| [opponents.py](../../bot2/src/bot/gym/opponents.py) | `make_opponent(stage, seed)` |
| [opponents.py](../../bot2/src/bot/gym/opponents.py) | `evaluation_stage(opponent)` - The stage a training run is evaluated against |
| [model_opponent.py](../../bot2/src/bot/gym/model_opponent.py) | `ModelOpponent` - Registry models as the opponent, one per episode |

The opponent is passed to `SteppedVecEnv`. It is a callable from the batch of game states, each room's opponent player ID and each room's sim time (ms) to one list of events per room, and it has `reset(env_indices)`, which the environment calls for the envs whose episode ended (and for every env on `reset()`). Its events go in the same step request as the agent's, so the environment still makes one request per server step. It is called on every server step, also between the agent's decisions.

A **stage** is the opponent the agent currently trains against, chosen with `OrchestratorConfig.opponent` (and `--opponent` on `bot train start`, `bot train resume` and `bot model evaluate`):

- `stationary` (default): sends nothing; the opponent stands where it spawns.
- `rule_based`: `RuleBasedOpponent` runs one `RuleBasedBot` per env, with the reference config, decides at the room's sim time (`RuleBasedBot.decide(now_sec)`), and forwards the bot's events unfiltered, as the live runner does. An env's bot is replaced when its episode ends.
- `rule_based_varied`, the **varied stage**: the rule-based bot with its three settings drawn per episode (`VariedRuleBasedOpponent`), so that an agent cannot learn one bot's habits. It always dodges. Each setting is uniform over its range, a constant in `opponents.py`:

  | Setting | Range |
  |---|---|
  | `min_charge_sec` (minimum charge) | 0.1 to 0.8 |
  | `aim_error_deg` (aim error) | 0 to 12 |
  | `standoff_px` (standoff) | 60 to 280, inside the 400 px a full-charge arrow covers level in the bot's 0.5 s flight limit |

  An episode's settings and its bot's aim error come from a generator seeded with `make_opponent`'s seed, the env index and the episode number, so they do not depend on the order in which envs end. The orchestrator and `bot model evaluate` pass the seed they give the environment; without one the draws are random. A resumed run counts episodes from 0 again, so with the same configured seed it meets its first bots again, as it does its first room seeds.

A run trained on the varied stage or by self-play is evaluated against `rule_based` (`evaluation_stage()`), because a win rate against drawn opponents would move with the draws. The other stages are evaluated against themselves.

Win rates against `rule_based` recorded before the bot aimed ballistically and wrapped around edges (#168) cannot be compared with later ones: the earlier bot never killed a player who stood still on the default map. Neither can win rates recorded before the 0.8 s full charge and the 15 to 40 m/s launch speed (#262), or before the bot dodged arrows (#225). Nothing in the metadata marks the first two. Models trained before #225 no longer load, since their observation size and action dims differ.

A single run keeps its opponent: the stage is switched by config, not by progress. A curriculum advances by itself:

- **Curriculum**: an ordered list of curriculum steps, trained one after another, each starting from the last one's model.
- **Curriculum step**: one entry of it: an opponent (a stage or `self_play`), a number of environment steps, and optionally a gate. It is trained as one ordinary [run](#cli-cli).
- **Gate**: the lowest win rate a step's model must be shown to reach before the next step starts. It is compared with the lower bound of the 95% Wilson interval in the first evaluation of the model, so with 100 evaluation episodes a gate of 0.8 takes 88 wins.

`train curriculum` trains one from a file; see [Curricula](#cli-cli).

**Model opponent.** `ModelOpponent` plays the opponent player with frozen policies from the registry. Each env's episode has one model, chosen when the episode starts, or the rule-based bot. Each model plays at its own decision interval, its metadata's `decision_ticks` (`FrozenPolicies.decision_ticks`): it decides for a room when the sim time since the room's episode began is a multiple of 20 × `decision_ticks` ms, and sends nothing for that room otherwise. A 12-tick model in rooms of 4 ticks per step decides on server steps 1, 4, 7 and so on of each episode. The rule-based bot decides every server step. On a step where models decide it:

1. builds the opponent player's observation for each env a model decides in, with the builder the agent uses, so the model sees the game from its own player's side;
2. runs one batched forward pass per distinct model, with `predict(deterministic=False)`;
3. turns the sampled controls into events through the control mapping.

Its policies are loaded once (`FrozenPolicies`), kept on the training device, and take no part in the PPO update. A model whose `decision_ticks` is not a multiple of the rooms' `ticks_per_step` cannot play at its own interval there: one named as a fixed opponent (`opponent_model_id`, a lineup seat or extra evaluation, `bot model evaluate --opponent`) is refused at setup, before any room is made, with a message naming the model and both values (`DecisionIntervalError` from `fixed_model_opponent`, `LineupSpecError` from `check_spec`), and `OpponentPool` leaves such a model out, with one log line per model. Two settings use it: `opponent_model_id` plays one registry model in every episode, in place of the stage, and the run is evaluated against that model; `opponent: self_play` draws from the opponent pool (see [Self-Play](#self-play-trainingself_playpy)).

---

### Observation Builder (`observation/`)

Converts `GameState` to a normalized observation vector. The egocentric builder is the only one; training and the live `NeuralNetBot` share it.

#### Egocentric observation (`observation/egocentric.py`)

| Reference | Description |
|-----------|-------------|
| [egocentric.py](../../bot2/src/bot/observation/egocentric.py) | `OWN_FEATURES`, `PLAYER_FEATURES`, `ARROW_FEATURES`, `ITEM_FEATURES` - Section layouts |
| [egocentric.py](../../bot2/src/bot/observation/egocentric.py) | `EgocentricObservationConfig` - Slots and patch size; `total_size` |
| [egocentric.py](../../bot2/src/bot/observation/egocentric.py) | `EgocentricObservationBuilder` - `build(state, player_id, now_ms, previous_controls)` |

Built from any player's point of view, given its ID. The layout, in order. Each section has the features it had before items, hazards, lava, teams and cloaks first, in the same order, and the new ones after them:

- Own state (`OWN_FEATURES`, 42): position (room mapped to [-1, 1]), velocity, aim as sine and cosine, dead, shooting, charge, over-charge and cooldown fractions, catching (catch window open) and the catch cooldown fraction, jump count (1 when committed), dashing, dash cooldown fraction, arrow count, and the six controls chosen on the previous step (move as -1/0/1, jump, dive, dash, shoot as 0 for release, 1 for hold and -1 for cancel, aim as sine and cosine). Then a one-hot of the arrow item it holds over the 9 arrow item kinds (`item_<kind>`, all 0 for none), `shield`, the time left of `boots`, `magnet`, `cloak`, `giant` and `hotpotato`, each over its whole duration (8, 5, 6, 8 and 6 s), `low_gravity` (the time left of the room's low gravity over 8 s), `lava_active` (1 once the lava has begun to rise) and `lava_rel_y` (then the lava's surface minus the player's `y` over the room height, clipped, positive while the lava is below; 0 before it rises)
- Other players (`max_other_players` slots of `PLAYER_FEATURES`, 27 each, nearest first): presence, position relative to the player (x over room width, y over room height), velocity, aim as sine and cosine, dead, shooting, catching, dashing, committed (it has used both air moves and cannot steer until it lands), charge, arrow count, shot cooldown, catch cooldown, dash cooldown and jump count (scaled as in the own state), distance over the room diagonal. Then `teammate` (1 when both players have a `team` and it is the same), `cloaked` (1 for the hidden state of a cloaked player, whose place is that of its last shimmer: the builder reads `clk` and does not guess the true place), `has_item` (it holds an arrow item), `shield`, and the time left of `boots`, `magnet`, `giant` and `hotpotato`, scaled as in the own state
- Arrows (`max_tracked_arrows` slots of `ARROW_FEATURES`, 22 each, nearest first): presence, relative position, velocity, direction as sine and cosine, grounded, own, distance. Then a one-hot of its `kind` over the 9 arrow item kinds (all 0 for an ordinary arrow), `armed` (an armed mine), `reach` (an open black hole's reach over 200 px), and last `enemy` (1 for an enemy arrow, 0 for the player's own and its teammates'). `own` stays, so a model can still tell its own arrow, which can hit it after a bounce
- Items (`max_tracked_items` slots of `ITEM_FEATURES`, default 2, 20 each, nearest first): presence, relative position, distance, and a one-hot of its kind over the 16 kinds of `GET /api/items` (`ITEM_KINDS`)
- Map: an 11 × 11 occupancy patch of 40 px cells centred on the player's cell, from the `MapEncoder` rasteriser at the room's real size (1 solid, -1 empty, 0 outside the room)
- Hazards: an 11 × 11 hazard patch over the same cells: 1 for spikes, -1 for a jump pad, 0.5 for a crumbling platform that is set off (`goes_ms` set) and not gone, and 0 elsewhere, outside the room included. Where two share a cell, spikes win over a jump pad, and a jump pad over a crumbling platform. A hazard that the room's settings turn off (its [optional feature](backend.md#matches) is in `disabled_features`) is 0, as it acts on nobody. A crumbling platform with `crumbling_platforms` off still stays solid in the occupancy patch while it is there, as the server keeps it

Positions relative to the player, distances and the nearest-first order use `wrapped_displacement()` ([geometry.py](../../bot2/src/bot/geometry.py)), as the rule-based bot does: on each axis the shorter of the way across the room and the way around its edge. The map patches do not wrap.

**Enemy arrow:** an arrow whose owner (`ArrowState.owner_id`) is neither the player whose view it is nor a teammate of it (another player of the same team: both have a `team` and it is the same). An arrow whose owner is not in the state, such as one who left the room, counts as an enemy's, and in a room without teams so does every other player's arrow. In a match with teams no arrow hurts its shooter's teammates, bounced or not (`CanHarm` on the server). `is_enemy_arrow()` ([teams.py](../../bot2/src/bot/teams.py)) decides it for the observation and the rule-based bot's dodge alike.

Flags and presence are 0 or 1, and an empty slot is all zeros. Every value lies in [-1, 1].

**Size:** derived from the config, never written as a constant: `EgocentricObservationConfig().total_size` (581 with the defaults: 42 + 3 × 27 + 8 × 22 + 2 × 20 + 2 × 121). A change of the layout makes every trained model unusable (see [Bot Service](#bot-service-service)).

**Teams and training:** training creates no stepped rooms with teams yet, so it never sets `teammate`, and `enemy` is 1 on every arrow but the player's own: a model never sees `enemy` 0 on another player's arrow. A live team room gives the policy an input it never learned. Team training will resolve it.

**Supplied time:** the builder never reads a clock. The caller passes the current time in milliseconds on the same time base as the `shts` (shooting start time), `shcd` (shot cooldown end), `ccd` (catch cooldown end), `dcd` (dash cooldown end), `fx` (effect ends), `roomEffects` and `lava` times the server reports. The time left of each effect and of low gravity, and the lava's surface, use it as below. Five own-state features use it, each clamped to [0, 1]. Every one but `overcharge` is in the other-player slots too, computed by the same code:

- `charge`: `(now_ms - shts) / 800` while shooting, 0 otherwise. 1 is a full charge.
- `overcharge`: `(now_ms - shts - 800) / 1000` while shooting, 0 otherwise. At 1 the shot breaks.
- `cooldown`: `(shcd - now_ms) / 1000`, and 0 when the player has no `shcd`. Presses are dropped while it is above 0. It starts at 0.5 after a release that fires and at 1.0 after a break, in the own state and in each other-player slot alike.
- `catch_cooldown`: `(ccd - now_ms) / 750`, and 0 when the player has no `ccd`. A catch cannot start while it is above 0.
- `dash_cooldown`: `(dcd - now_ms) / 500`, and 0 when the player has no `dcd`. Dashes are dropped while it is above 0.

Training passes the simulated clock; the live bot passes the sim time of the state it decides on (`GameState.sim_time_ms`).

#### Map encoding and normalization

| Reference | Description |
|-----------|-------------|
| [map_encoder.py](../../bot2/src/bot/observation/map_encoder.py) | `MapEncodingConfig`, `MapEncoder` - Block→occupancy grid, used for the occupancy patch |
| [egocentric.py](../../bot2/src/bot/observation/egocentric.py) | `_hazard_grid()` - Jump pads, spikes and set-off crumbling platforms → hazard grid, used for the hazard patch; each object's box marks every cell it overlaps |
| [normalizer.py](../../bot2/src/bot/observation/normalizer.py) | `NormalizationConstants` and normalization utilities |

---

### Training Orchestration (`training/`)

High-level training coordination and self-play.

#### Main Orchestrator (`training/orchestrator.py`)

| Reference | Description |
|-----------|-------------|
| [orchestrator.py](../../bot2/src/bot/training/orchestrator.py) | `TrainingOrchestrator` - Builds and trains the SB3 model |
| [orchestrator.py](../../bot2/src/bot/training/orchestrator.py) | `_TrainingCallback` - SB3 callback feeding the orchestrator |
| [orchestrator.py](../../bot2/src/bot/training/orchestrator.py) | `EnvSpec`, `EnvFactory`, `stepped_env_factory` - How the environments are built |
| [orchestrator.py](../../bot2/src/bot/training/orchestrator.py) | `load_checkpoint()` - Resume from an SB3 archive |
| [policy_rollout.py](../../bot2/src/bot/training/policy_rollout.py) | `run_policy_episodes()` - Play whole episodes with a policy; `wilson_interval()` |

**Key methods:** `setup()`, `train()`, `load_checkpoint()`, `register_callback()`, `register_step_callback()`, `stop()`, `cleanup()`

`setup()` builds the training environment through the env factory (the stepped environment by default), an SB3 `PPO("MlpPolicy", env, seed=config.seed, **config.ppo_config.to_sb3_kwargs())`, the metrics logger and the registry. `train()` is a coroutine, so its CLI callers await it, but it runs `PPO.learn` synchronously: training blocks the event loop until it ends, and nothing else runs on that loop. Logging, checkpoints and evaluation run as an SB3 callback:

- **Episodes**: each completed episode's `infos[i]["episode"]` (return, length, kills, deaths, outcome, cause, trade, catches, shots, dashes) is logged once to `MetricsLogger` as `EpisodeMetrics`, with `win` true for a `win` outcome and one of `win_by_arrow`, `win_by_stomp`, `loss_by_arrow`, `loss_by_stomp` and `loss_by_other` true unless it was a draw or a free-for-all won without a kill. Nothing is written per env step.
- **Updates**: PPO's update metrics (policy loss, value loss, entropy, approximate KL, clip fraction, learning rate) are read from SB3's logger once per update and logged as `TrainingStepMetrics`.
- **Progress**: every `log_interval` steps, a log line, a `progress` callback event, and the `perf/fps`, `rollout/win_rate` and `rollout/draw_rate` scalars. The rates cover the last 100 completed episodes (`ROLLING_OUTCOME_WINDOW`); before any episode completes they are absent (`None` in the event, not written), not 0. The two rates are logged at the env step, like `eval/*`; `perf/fps` is logged at the update count.
- **Checkpoints**: every `checkpoint_interval` steps, `PPO.save` writes `checkpoint_<steps>.zip` in `checkpoint_dir`, renamed into place once whole. Relative metrics directories are inside it too.
- **Evaluation**: every `eval_interval` steps, `eval_episodes` (default 100) one-life episodes against the configured stage or `opponent_model_id`'s model, or against `rule_based` when training on `rule_based_varied` or by self-play, sampling actions from the policy (`deterministic=False`) as in training. Each evaluation builds its own environment (`min(num_envs, eval_episodes)` rooms, seeded from `seed + 1`) and closes it, so the training rooms are neither stepped nor reset. The episodes are shared evenly between the evaluation rooms, each room counting its first ones to end, so short episodes do not crowd out draws. It reports wins, losses, draws, the win rate and its 95% Wilson interval (`wilson_interval()` in `policy_rollout.py`), and the play counts (see [Evaluation](#evaluation-trainingpolicy_rolloutpy)) in an `evaluation` callback event, a log line and one `eval/*` record in the metrics files at the step it measured.

**Starting weights.** A new run's learner is a new network or, with `init_model_id`, a copy of a registry model's weights, whatever the opponent. Only the weights are copied: the optimiser and the step count start afresh. `train()` loads them before the first rollout, and fails, naming the model, if the registry does not hold it or if its network differs from `ppo_config.network`. A resumed run keeps its checkpoint's weights and never loads that model again, so it may have been deleted since.

`bot train resume` loads a checkpoint with `PPO.load` and continues to `total_timesteps` with the step count preserved. `--config`, `--opponent`, `--timesteps`, `--server`, `--registry` and `--checkpoint-dir` (the last two only with `--checkpoint`) change what it continues with, such as moving a stationary-stage model on to `rule_based`. `--run-id` continues the run in its own recorded checkpoint directory and registry; `--checkpoint` starts a new [run](#cli-cli), with a run directory of its own. The seed is the configuration's (random if unset), not the checkpoint's, for the rooms, the opponent and PPO. The checkpoint's PPO hyperparameters are kept, apart from the device: when a `--config` file's `ppo_config` differs, the CLI warns and lists the fields, and the registered metadata records the values the model trained with. A checkpoint already at `total_timesteps` has nothing to train and is refused, except on a plain `--run-id` resume, which evaluates and registers a run whose final evaluation failed. A resumed run records its new checkpoints, so it can be resumed again. A file that is not an SB3 archive (such as a checkpoint written by the in-repo PPO this replaced) is refused with an error saying it predates the SB3 format. When training stops on an error, an environment error included, the orchestrator saves a checkpoint, logs the error once and re-raises it, and the CLI exits non-zero. **Only a run that reaches its total steps registers its model at the end**: one stopped earlier (`stop()`) saves a checkpoint and registers nothing, and can be resumed to its total, and a `KeyboardInterrupt` ends training at once with neither. At its total the model is evaluated and registered as an SB3 model, whose generation the run's record then names, except in self-play, which registers only snapshots (see [Self-Play](#self-play-trainingself_playpy)): its `TrainingMetrics.win_rate` is the final evaluation's, `total_episodes` counts the training episodes completed, and `ModelMetadata.evaluations` holds the final evaluation (the opponent evaluated against, episodes, wins, losses, draws, win rate, interval and play counts).

#### Configuration (`training/orchestrator_config.py`)

| Reference | Description |
|-----------|-------------|
| [orchestrator_config.py](../../bot2/src/bot/training/orchestrator_config.py) | `MetricsLoggerConfig` |
| [orchestrator_config.py](../../bot2/src/bot/training/orchestrator_config.py) | `OrchestratorConfig` - Full training config |

`ticks_per_step` (default 4) sets the environment's server step length. `decision_steps` (default 1) is how many server steps each decision of the learner spans (see [Decision steps](#stepped-vector-environment-gymstepped_envpy)); a value below 1, or a `ticks_per_step × decision_steps` above 50 (1 s), is refused naming `decision_steps`. Training and every evaluation the run records step at it, and the run's models record `ticks_per_step × decision_steps` (`OrchestratorConfig.decision_ticks`) as `decision_ticks`. Every step count of a run counts decisions: `total_timesteps`, `ppo_config.core.n_steps`, and the checkpoint, evaluation, log and snapshot intervals. So at `decision_steps: 3` the same settings cover three times the sim time and send three times the requests, and `gamma` discounts per decision; no default changes with it. The episode's time limit is `game_config.max_game_duration_sec` of sim time (`max_episode_steps`, 750 server steps with the defaults, at any `decision_steps`); the stepped environment also reads `game_config`'s room settings (see [Room settings](#stepped-vector-environment-gymstepped_envpy): `map_type` or `map_types`, `item_drops`, `item_kinds`, `item_drop_interval_sec`, `sudden_death`, `lava_delay_sec`, `disabled_features`; refused naming the field when they break a rule), for training and every evaluation, and `disable_respawn_timer`. `to_dict` leaves the room settings at their defaults out. A config that sets `tick_multiplier` or `max_kills` (fields `GameServerManager` still uses) is rejected. `opponent` is the stage trained against (`stationary`, `rule_based` or `rule_based_varied`) or `self_play`; see Opponents for the stage each is evaluated against. `opponent_model_id` names one registry model to train against instead, and cannot be combined with `self_play`. `checkpoint_dir` is unset by default: the CLI then keeps checkpoints in the run directory, and an orchestrator built without the CLI uses `./checkpoints` (`resolved_checkpoint_dir`). `init_model_id` names the registry model whose weights a new run starts from, with any opponent (unset: a new network; see [Main Orchestrator](#main-orchestrator-trainingorchestratorpy)). `snapshot_interval` (default 500,000) and `opponent_sampling` (`latest` 0.5, `earlier` 0.3, `rule_based` 0.2, which must sum to 1) apply to self-play.

#### Self-Play (`training/self_play.py`)

| Reference | Description |
|-----------|-------------|
| [self_play.py](../../bot2/src/bot/training/self_play.py) | `SelfPlayTrainer` - The orchestrator for `opponent: self_play` |
| [opponent_pool.py](../../bot2/src/bot/training/opponent_pool.py) | `OpponentPool` - Draws each episode's opponent; `FrozenPolicies` - Loads the models' policies |

- **Learner**: the one network being trained. A self-play run owns one SB3 `PPO` for its whole length; it is never re-initialised between generations.
- **Snapshot**: a frozen copy of the learner's weights, registered in the model registry.
- **Generation**: the registry's number for a model, assigned in order of registration. It is not a separate training run.
- **Opponent pool**: every model in the run's registry, plus the rule-based bot. An episode's opponent is drawn from it.

**Snapshots.** The learner's weights change only at update boundaries, so a snapshot is taken at the first update boundary at or after each multiple of `snapshot_interval` env steps. Every snapshot is registered, whatever its strength. Before it is registered it plays `eval_episodes` episodes against `rule_based`, and as many against the pool's latest model if there is one. Both results go in the metadata's `evaluations` (the second under that model's ID) and in the metrics files, as `snapshot/vs_rule_based/*` and `snapshot/vs_previous/*`. `TrainingMetrics`, K/D ratio included, comes from the `rule_based` evaluation, so it compares across generations. `opponent_model_id` records the pool's latest model when the snapshot was taken.

**The pool is the registry.** It holds every SB3 model whose observation size and `action_dims` match the learner's, and whose `decision_ticks` is a multiple of the run's `ticks_per_step`, so that it can play at its own interval; a model left out is logged once. Each drawn model plays at its own interval (see [Model opponent](#opponents)); a snapshot plays at the run's, `ticks_per_step × decision_steps`. Nothing else records membership, so a self-play run needs a registry directory of its own: unrelated models of the same architecture would be drawn too. At the start of an env's episode its opponent is the latest model with probability 0.5, a uniformly random earlier model with 0.3, and the rule-based bot, with settings drawn as in the varied stage, with 0.2 (`opponent_sampling`). With an empty pool it is always the rule-based bot, and with one model the earlier share goes to that model. A draw depends only on the seed, the env index, the episode number and the pool. If the pool's models were trained at different commits, the run warns once at startup and names them: the game's physics may have changed between them without changing the observation size. None is refused, and a model whose commit is unknown does not count as different. Only the models already registered are compared, not the commit the run trains at, which the run logs at startup.

**Starting and resuming.** `init_model_id` gives the learner a registry model's weights, as in any run; that model is in the pool like any other. `bot train resume` restores the learner, its optimiser and the step count from the SB3 checkpoint, and the pool from the registry. If the last snapshot due by the checkpoint's step is not in the registry, because its evaluation failed or the run stopped within a rollout, it is taken before training continues. A registry model counts as that snapshot if its step count is between the multiple it was due at and the checkpoint's, and it was registered after the starting model. The models before it are from other runs, such as a curriculum's earlier steps, whose step counts also start at 0. If the run has no starting model, or it has been deleted, every model in the registry is looked at. `--run-id` keeps the run's registry and checkpoint directory; `--checkpoint` uses the config's `registry_path` and `checkpoint_dir` unless `--registry` and `--checkpoint-dir` name others, and the defaults (`./model_registry`, the new run's directory) when neither does. Starting or resuming fails if any registry entry's model file is missing, naming the model.

**The end of a run.** Nothing but snapshots is registered. A run that ends or is stopped saves a checkpoint, which holds the steps since the last snapshot, and a run stopped with steps or a snapshot left can be resumed by its run ID. The run record's generation is the last one the run registered, shown as `-` before the first.

Every snapshot stays in the registry and, once drawn, in memory on the training device: two per million steps at the default interval.

#### Lineup Trainer (`training/lineups/`)

| Reference | Description |
|-----------|-------------|
| [spec.py](../../bot2/src/bot/training/lineups/spec.py) | `LineupSpec`, `load_spec()`, `check_spec()` - The lineup spec and its checks |
| [seats.py](../../bot2/src/bot/training/lineups/seats.py) | `SeatChooser` - Who plays a seat in each episode |
| [numpy_policy.py](../../bot2/src/bot/training/lineups/numpy_policy.py) | `NumpyPolicy`, `export_weights()` - Frozen policies in numpy |
| [worker.py](../../bot2/src/bot/training/lineups/worker.py) | `run_worker()` - A worker process, stepping one lineup's rooms |
| [vec_env.py](../../bot2/src/bot/training/lineups/vec_env.py) | `LineupVecEnv` - The parent's `VecEnv` over the workers |
| [trainer.py](../../bot2/src/bot/training/lineups/trainer.py) | `LineupTrainer` - Learner, snapshots, checkpoints and resume |
| [train_lineups.py](../../bot2/scripts/train_lineups.py) | The script that runs a spec |

The CLI trains against one opponent in one process. The lineup trainer trains one learner on 1v1 and free-for-all rooms at once, against frozen models, the rule-based bots and its own snapshots, with each kind of room in a worker process of its own. It is the design of `scripts/train_free_for_all.py`, which made `ppo_gen_002`, driven by a spec file and registering snapshots as self-play does. The learner, snapshots, generations and the opponent pool are those of [Self-Play](#self-play-trainingself_playpy).

- **Seat**: one opponent player in a room. A seat lists the opponents that may play it; each episode draws one, uniformly, so a name listed twice is drawn twice as often. An entry is a registry model ID, `rule_based`, `rule_based_varied`, `stationary` (a player that sends no events and stands where it spawns), `latest` (the run's newest snapshot when the episode starts, or the starting model before the first) or `pool` (a draw from the opponent pool with `opponent_sampling`, as `OpponentPool.draw` makes it, whose rule-based share plays `rule_based_varied`). A seat holds at most one of the two rule-based stages, `pool` counting as `rule_based_varied`. An episode keeps the model it drew until it ends.
- **Lineup**: the seats of one worker's rooms. One seat is a 1v1 room, with one-life episodes; more than one is a free-for-all, which the last one standing wins (`TerminationConfig.last_one_standing`).
- **Lineup spec**: a YAML file naming a run's starting model (`init_model_id`, a registry ID in the run's registry) or a new network (`network`, the hidden sizes and activation as `PPOConfig.network` takes them), lineups, rooms per worker, room settings (the fields of [Room settings](#stepped-vector-environment-gymstepped_envpy), flat, which every worker's rooms and every evaluation are created with) or `scenarios` (a [`ScenarioSpec`](#stepped-vector-environment-gymstepped_envpy) block, which every worker's rooms and every evaluation draw from a deck, a room taking a new card every `scenario_episodes`, default 20, of its episodes; refused together with `map_type`, `map_types`, `item_drops`, `sudden_death` and `disabled_features`, while `item_kinds`, `item_drop_interval_sec` and `lava_delay_sec` apply to every scenario with items or sudden death; `scenario_episodes` without `scenarios` is refused), decision steps (default 1; the learner decides every `decision_steps` server steps of the rooms' 4 ticks, at most 12, and every step count of the spec counts decisions), planned steps, stop step, seed, learning-rate and entropy schedules, PPO settings, 1v1 and free-for-all rewards, snapshot interval (default 1,000,000), checkpoint interval, evaluation episodes (default 200), extra evaluations, a `gate` (see Gate below) and notes. It is read with `yaml.safe_load` and validated by Pydantic, which refuses unknown keys, an empty lineup or seat, a seat with both rule-based stages, a `decision_steps` below 1 or above 12, room settings that break a rule, a stop step past the planned steps, `network` together with `init_model_id`, neither of them, `latest` in a seat or an extra evaluation without `init_model_id` (a new learner has no model before its first snapshot), a gate whose `ticks_per_step` does not divide the learner's `4 × decision_steps`, and a gate's `previous` that names more than 3 champions, an empty name or one twice. `check_spec` then refuses, naming the field, a model the run's registry does not hold, a model whose observation size, action dims or activation differ from the learner's (the starting model's; for a new network the current observation's and controls' and the network's activation), a model whose `decision_ticks` is not a multiple of the rooms' 4 ticks per step (naming the model and both values), a previous champion whose `decision_ticks` is not a multiple of the gate's `ticks_per_step`, `network` with `--init-model-id`, and a stop step not above the starting model's steps (0 for a new network). The PPO settings it leaves out are the starting model's, or for a new network `PPOConfig`'s defaults.
- **Scenario**, **switch** and **scenario deck**: a map plus room settings (item drops, sudden death, and each of the three hazards on or off), one of those five on/off settings, and the scenarios a run allows dealt in a shuffled order that gives each map an equal share; see Scenarios under [Stepped vector environment](#stepped-vector-environment-gymstepped_envpy).
- **Lineup trainer**: `LineupTrainer`, the multi-process trainer that runs a spec. `train_lineups.py` parses the arguments and calls it: the spec, `--url` (the game server's base URL), `--registry`, `--out` (the checkpoint directory), `--resume` (a checkpoint of the run to continue) and `--device` (the learner's torch device, default `auto`) are its own; `--init-model-id` and `--stop-after <steps>` (counted from the starting model's steps) override the spec, for short runs.

**Schedules.** The learning rate falls linearly from `learning_rate.start` to 0 at the planned steps and never below `floor` times its start; the entropy coefficient moves linearly from `entropy.start` to `entropy.end`. Both are measured from the starting model's steps, not from 0 and not from a checkpoint's, so a resumed run continues on them.

**Workers.** One worker process per lineup steps its rooms (`rooms_per_worker`, seeded with the spec's seed plus the worker's index) on the parent's commands, through `LineupVecEnv`, whose envs are every worker's rooms in the order of the lineups. A worker's frozen policies run in numpy (`NumpyPolicy`, a copy of an SB3 actor of any `hidden_sizes` and activation in `ACTIVATION_FUNCTIONS`), and its entry module imports neither torch nor Stable-Baselines3: `run_worker` replaces both with stubs before it imports the environment, which needs only SB3's `VecEnv` base class. A worker's error reaches the parent as `WorkerError`, with the worker's traceback, and so does a worker that sends no reply to a step or reset within 600 seconds (`REPLY_TIMEOUT_SEC`), such as one stuck on a game-server request. Every 50 rollouts the run logs its step rate and each lineup's win rate and episode length over its last 3,000 episodes, and with `scenarios`, how many scenarios its episodes have played, on how many maps, and its episodes by map (also when it stops). `LineupRunResult.scenarios` counts the training episodes of each scenario. An evaluation's rooms draw from a deck of their own, seeded with the evaluation seed, so every evaluation of a run deals its rooms the same cards.

**Draws by step count.** The parent owns the pool, and workers never read the registry or a weights file during a run: the parent sends each worker the weights and `decision_ticks` of every model its seats may draw when it starts (`WorkerConfig`), and at each snapshot the new snapshot's weights and `decision_ticks` and the pool's membership (`SnapshotUpdate`), before the next rollout starts. Each model a seat draws plays at its own interval, and the worker's rooms step the learner at the spec's `decision_steps`. Each draw depends only on the seed, the worker, the seat, the env index, the episode number and the snapshots registered, so two seats of one room draw independently and two runs with the same seed draw and train alike. (`train_free_for_all.py` reloads its self-play weights by file time, so its runs do not repeat.)

**A new network.** Without `init_model_id` the learner is a new `MlpPolicy` of the spec's `network`, at step 0, built with `PPOConfig`'s defaults for every PPO setting the spec leaves out, the schedules' start values and the spec's seed. Its step base is 0: the schedules run from 0 to the planned steps, and `--stop-after` counts from 0. On resume, the run's snapshots are every model in its registry whose metadata names its spec.

**Snapshots.** As in self-play, at the first update boundary at or after each multiple of `snapshot_interval` the learner is evaluated and registered as the registry's next generation, whatever its strength; its ID is whatever generation the registry gives it. It plays `eval_episodes` episodes against `rule_based`, against the model that was `latest` (also its `opponent_model_id`) and against each of the spec's extra evaluations (an opponent, which may be `latest`, and a number of opponents), all recorded in `evaluations` with their `num_opponents`. `TrainingMetrics` comes from the `rule_based` evaluation. A new network's first snapshot has no model before it, so it is evaluated against `rule_based` and the extra evaluations only, and its `opponent_model_id` is None. Every evaluation plays the learner at the spec's `decision_steps`, and the snapshot records `4 × decision_steps` as its `decision_ticks`. The metadata's `hyperparameters` hold the PPO settings, the schedules, the rewards and `lineup_spec` (the spec's name and SHA-256), `notes` are the spec's notes, and `total_episodes` and `training_duration_seconds` count the training episodes and wall-clock seconds of the process that took it. The snapshot joins the pool and becomes `latest`.

**Gate.** A spec's `gate` (`LineupGate`) holds a gate config (`config`, a `GateConfig`) and the previous champions' IDs (`previous`, newest first, at most 3; none for champion 0). With it, at each snapshot the [champion gate](#evaluation-trainingpolicy_rolloutpy) replaces the snapshot evaluations: the learner is gated as the registry's next generation, at the spec's decision interval in rooms of the gate's `ticks_per_step`, each previous champion at its own, the rooms reading the maps' layouts from the server once when the run starts (`server_layouts`). The snapshot is registered only once the gate has finished, whether it passed or failed. Its `evaluations` are the gate's opponent cells that ran, in order (one per cell, `num_opponents` its seats), and its `TrainingMetrics` comes from the rule-based cell. The full report (`GateResult.to_dict`, as `bot model gate --report` writes it) goes to `<out>/gates/<model_id>.json`. A snapshot that passes stops the run, which saves a checkpoint, and `LineupRunResult.passed` names it; one that fails joins the pool and becomes `latest` as any snapshot does. A STOP file seen before a map of a cell or after a cell cuts the gate short, as Ctrl+C does: nothing is registered and no report written, the run stops and saves a checkpoint, and `--resume` takes that snapshot again and gates it before the next rollout.

**The run's registry.** `--registry` is any registry that holds the run's starting model and the models its lineups name, such as one that `bot train start` or a curriculum trained into. No trained model is committed, so a run starts from one trained that way. The trainer refuses `bot2/models/`, the shipped models, compared as resolved paths, before any worker starts, telling the user to train into a registry of their own. As in self-play, the pool is the registry, so a run uses a registry of its own.

**Stopping and resuming.** A run stops at its stop step, once a file named `STOP` is in its output directory (`LineupRunResult.stopped`; another file can stand in for it, `stop_file`, as the champion pipeline's does), on Ctrl+C, at a snapshot that passes its gate, and on an error (a worker's, or a failed evaluation, which registers nothing). Each time it saves `checkpoint_<steps>.zip` in `--out`, and closes every worker within 15 seconds, killing any still running. It also saves one every `checkpoint_interval` steps. `--resume <checkpoint>` restores the learner, its optimiser and its step count; `latest` is the newest snapshot registered after the starting model by a run of the same spec (by the spec name its metadata records; a registry can hold later generations that are not this run's), and a snapshot due by the checkpoint's step and not registered is taken at the first update boundary, before the next rollout.

#### Champion Pipeline (`training/champion_pipeline.py`)

| Reference | Description |
|-----------|-------------|
| [champion_pipeline.py](../../bot2/src/bot/training/champion_pipeline.py) | `PipelineConfig`, `load_pipeline_config()`, `ChampionPipeline`, `challenger_lineups()` - The champion pipeline |
| [train_pipeline.py](../../bot2/scripts/train_pipeline.py) | The script that runs a pipeline config |
| [pipeline.yaml](../../bot2/config/pipeline.yaml) | The pipeline config, with the defaults |

The lineup trainer registers every snapshot, whatever its strength. The champion pipeline trains a line of models that each beat the last, one difficulty after another. Difficulty, champion and champion gate are as [Evaluation](#evaluation-trainingpolicy_rolloutpy) defines them; run, snapshot, seat, lineup and lineup spec as the [Lineup Trainer](#lineup-trainer-traininglineups) does. Its own terms:

- **Lineage**: the champions of one difficulty, in order from champion 0.
- **Challenger run**: one lineup trainer run that tries to produce the next champion of a lineage. It stops at the first snapshot that passes the champion gate.
- **Champion pipeline**: the process that trains the lineages, one difficulty after another (`ChampionPipeline`, run by `scripts/train_pipeline.py <config> --url <server> --out <dir> [--resume] [--device <d>]`).

**The pipeline config** (`PipelineConfig`, read with `yaml.safe_load` and validated by Pydantic with `extra="forbid"`, `load_pipeline_config`) holds `difficulties` (in training order, each a `name`, `easy`, `medium` or `hard`, its `decision_steps`, and optional `gate` values laid over the pipeline's gate for it only), `champions_per_lineage` (default 5), `budget_decisions` (default 30,000,000), `seed` (default 0; a run's seed is it plus 1,000 per difficulty before its own, plus its champion number), `scenarios` (a [`ScenarioSpec`](#stepped-vector-environment-gymstepped_envpy) that every run's rooms and every gate draw), `gate` (the `GateConfig` defaults, without `scenarios`) and `challenger`, the template of every run's lineup spec: a lineup spec without the fields the pipeline sets (`init_model_id`, `lineups`, `seed`, `gate`, `decision_steps`, `planned_steps`, `stop_step`, `scenarios` and the fixed room settings it replaces), whose `network` is champion 0's new network. An unknown key, a difficulty outside the three, a difficulty listed twice, a `4 × decision_steps` above 50, a gate override that does not make a gate config, a template field the pipeline sets, or a template that does not make a valid spec for champion 0 or a later champion is refused with `PipelineConfigError`, naming the file and the field, before any room is created. [bot2/config/pipeline.yaml](../../bot2/config/pipeline.yaml) is the maintainer's pipeline: easy at 6 decision steps (480 ms), medium at 3 (240 ms) and hard at 1 (80 ms).

**The runs.** For each difficulty in turn, the pipeline runs challenger runs until its lineage ends. Run *k* of a difficulty, for its champion *k*, lives in `<out>/<difficulty>/challenger-<k>/`: its checkpoints, its gate reports in `gates/`, its spec in `spec.yaml` (named `<difficulty>-champion-<k>` in its snapshots' metadata), and its scratch registry in `registry/`, which starts as a copy of its lineage's champions (`copy_model`), so the lineage plays only its own champions and each run has a registry of its own, as "the pool is the registry" needs. Its spec is the template with the difficulty's `decision_steps`, the scenarios, its seed, its lineups, and a `gate` of the difficulty's gate config and the lineage's newest three champions, newest first. Its stop step is `budget_decisions` past its starting model's steps, which is also its planned step, where its schedules end. Each lineup has one seat unless noted (`challenger_lineups`):

| Run | Starts from | Lineups |
|---|---|---|
| Champion 0 | A new network of the template's `network` | `[stationary]`, `[rule_based]`, `[rule_based_varied]`, and a free-for-all of two `[rule_based_varied]` seats |
| Champion *k* | Champion *k*-1 | `[latest]`, a seat listing champions *k*-1 to *k*-3 that exist, `[pool]`, `[rule_based_varied]`, and a free-for-all of seats `[champion k-1]` and `[pool]` |

**Promotion** registers the passing snapshot in `<out>/champions/`, the champions registry every difficulty shares so IDs never collide, as that registry's next generation (`register_copy`). Its metadata carries `difficulty`, `champion` (its number in the lineage), the snapshot's `decision_ticks` (`4 × decision_steps`), its evaluations (the gate's cells) and training metrics, and in `notes` the source run (relative to `--out`) and snapshot ID, before the spec's notes. The gate report is first copied to `<out>/champions/<difficulty>-<k>.json`. A second promotion of the same difficulty and number is refused with `PromotionError`.

**How a lineage ends.** `complete` after `champions_per_lineage` champions, `plateau` when a run after champion 0 spends its budget without a pass, or `failed` when champion 0's run does. The pipeline always goes on to the next difficulty. It exits 0 when every lineage has its champion 0, 1 otherwise, 2 when the config, the arguments or the output directory refuse the run, and 3 when it was stopped.

**State.** `<out>/pipeline.json`, replaced whole on each change, records each lineage's champions (their IDs in the champions registry) and end, and the current run (`difficulty` and `champion`). A pipeline holds `<out>/pipeline.lock` (a `filelock` lock) while it runs, so a second one on the same `--out` is refused. An `--out` that holds a `pipeline.json` is refused without `--resume`.

**Stopping and resuming.** A `STOP` file in `<out>` is passed on to the current run (its `stop_file`), which stops at the next step, or cuts its gate short, and saves a checkpoint; the pipeline then exits 3. A `STOP` file there when a pipeline starts is refused, so remove it first. `--resume` first adopts any champion in the champions registry that `pipeline.json` does not list (left by a stop between registering a champion and recording it), so it is not promoted again. It then continues the current run from its newest checkpoint, or promotes its passing snapshot if one was registered before the stop; a run whose newest checkpoint is at its stop step (stopped in its last rollout) has spent its budget, and ends its lineage without training; a run with no checkpoint is started again in a fresh directory. Every later run starts fresh. A `pipeline.json` that does not parse, a second promotion and a file that cannot be written exit 2, with the error.

#### Evaluation (`training/policy_rollout.py`)

| Reference | Description |
|-----------|-------------|
| [policy_rollout.py](../../bot2/src/bot/training/policy_rollout.py) | `run_policy_episodes()`, `PolicyEvaluation` - Play and summarise episodes: outcomes, win rate, decisive win rate, Wilson intervals, play counts, and each episode's scenario |
| [champion_gate.py](../../bot2/src/bot/training/champion_gate.py) | `GateConfig`, `load_gate_config()`, `ChampionGate`, `GateCell`, `CellResult`, `GateResult`, `EnvCellPlayer`, `load_gate_player()`, `server_layouts()` - The champion gate |

**No pretrained models.** `bot2/pretrained/`, the committed registry of five models trained outside the repository's registries, and the lineup specs and config that trained on from them, were removed when the observation changed (#422): each was built for the 282 values of the observation before it. Training starts from scratch.

`bot model evaluate <id>` loads the SB3 model (a registry model ID, or the path of an SB3 checkpoint such as `checkpoint_2000000.zip`, so a model can be evaluated at a chosen step count) and plays it at its decision interval: a registry model at the `decision_ticks` its metadata records, in steps of `--ticks-per-step` (default 4), which must divide it or the model is refused; a checkpoint, whose interval nothing records, every `--decision-steps` server steps (default 1; refused for a registry model). It prints the interval it played at, and an `--opponent` model plays at its own interval, refused as above if `--ticks-per-step` does not divide it. It plays `--episodes` (default 100) one-life episodes on `--num-envs` (default 4) stepped rooms against `--opponent`, a stage (default `stationary`) or a registry model's ID, sampling actions from the policy, and prints the wins, losses, draws, the win rate and the decisive win rate with their 95% Wilson intervals, then the play counts, the share of the episodes each cause decided (`Cause Shares`: arrow, stomp and other; draws and wins without a kill have none), kills, deaths, K/D ratio and rewards. `--config <training config>` creates the rooms with that config's room settings, so a model is evaluated on the maps, items and hazards it trained on; without it the rooms play the default map with none. It records nothing in the registry, whatever the opponent.

**Champion gate.** Nothing decides on its own whether a lineup snapshot is better than the champions before it; the champion gate does, and `bot model gate` runs it on any registry model. It records nothing in the registry; a lineup spec's `gate` runs it at each snapshot (see [Lineup Trainer](#lineup-trainer-traininglineups)), and the [champion pipeline](#champion-pipeline-trainingchampion_pipelinepy) promotes the snapshots that pass. The terms:

- **Difficulty**: `easy`, `medium` or `hard`, a name for a decision interval (`ModelMetadata.difficulty`).
- **Champion**: a model the pipeline promoted. Champion *k* is the *k*-th of its difficulty, from 0 (`ModelMetadata.champion`). Each difficulty is judged against its own champions.
- **Champion gate**: the cells a model must all pass to become the next champion.
- **Cell**: one measured rate, its episodes, its threshold and its result.

A gate for a model with previous champions *P* (newest first, up to 3; none for champion 0) has these cells, run in this order (`ChampionGate.plan`). It stops at the first cell that fails, and lists the rest as not run:

| Cell | Opponents | Episodes (default) | Rate | Threshold (default) |
|---|---|---|---|---|
| rule-based | 1v1, `rule_based` | 224; 3,584 for champion 0 (`rule_based_main`) | decisive | 0.80 |
| previous | 1v1, *P*[0] | 3,584 | decisive | 0.55 |
| older | 1v1, each of *P*[1] and *P*[2] that exist | 224 each | decisive | 0.55 |
| crowd | free-for-all, two of *P*[0]; two `rule_based` for champion 0 | 224 | win rate | 0.40 |
| mixed crowd | free-for-all, *P*[0] and *P*[1], when *P*[1] exists | 224 | win rate | 0.40 |
| per map | the main cell's episodes on each map | as dealt (448 per map on eight maps) | decisive | 0.50 |
| per switch | the main cell's episodes with each switch on, and with it off | as dealt | decisive | 0.50 |

The **main cell** is the previous cell, or the rule-based cell for champion 0. 1v1 cells use the decisive win rate (0.5 is even), and free-for-all cells the win rate (1/3 is even). A hazard switch counts only the main cell's episodes on maps whose layout has that hazard; items and sudden death count all of them. With the eight maps of `MAP_TYPES`, of which the Foundry has jump pads, spikes and crumbling platforms and Cloud Castle crumbling platforms only, the previous cell's 3,584 episodes are 448 per map: the jump pad and spikes switches count the Foundry's 448 episodes, 224 per side, the crumbling platforms switch the 896 of the Foundry and Cloud Castle, 448 per side, and items and sudden death all 3,584, 1,792 per side. A gate with three previous champions has 6 opponent cells, a per-map cell for each map of the deck and 10 per-switch cells, about 4,700 episodes; the cheap rule-based cell comes first. A map added to the game joins the deck, so each map's share of a cell shrinks unless its episode counts are raised.

Each cell compares the 95% Wilson lower bound of its rate with its threshold, as a curriculum's [gate](#opponents) does, and passes at or above it. A cell with no decisive episode fails. A per-switch side with no episodes, because the switch is fixed (`spikes: on`) or no map has the hazard, is reported as `skipped` and does not fail.

Each cell's episodes are split evenly between the scenario deck's maps (`build_scenarios`' order, which is sorted), any remainder going to the first maps (`split_episodes`). Each map is played in turn, in an eval env of that map's scenarios (`SteppedVecEnv` with `room_scenarios`): its cards are dealt up front from a deck of that map alone and split round-robin across the env's rooms, at most `num_envs` (`deal_rooms`), and each room plays its cards, one episode each, grouped by scenario so a room is created again only when its scenario changes. A map's share is so spread evenly over its scenarios: on the eight maps, the previous cell's 3,584 episodes are 448 per map, the Foundry's 14 per scenario (of 32), Cloud Castle's 56 (of 8) and each other map's 112 (of 4). Each map's env, and its deck, is seeded from the config's seed, the cell and the map (`derive_seed`).

The gated model plays at its own `decision_ticks`, and so does each previous champion, in rooms of the config's `ticks_per_step` (default 4): a 12-tick model plays every 3 server steps. A model whose interval the step does not divide is refused before any room is created, naming the model and both values (`DecisionIntervalError` from `load_gate_player`), as `bot model evaluate` refuses one. Episodes are one-life 1v1 or last-one-standing free-for-alls, actions sampled from the policies.

A **gate config** (`GateConfig`, a YAML file read with `yaml.safe_load` and validated by Pydantic with `extra="forbid"`, `load_gate_config`) holds `thresholds` (`rule_based`, `previous`, `older`, `crowd`, `mixed_crowd`, `per_map`, `per_switch`, each in [0, 1]), `episodes` (`rule_based`, `rule_based_main`, `previous`, `older`, `crowd`, `mixed_crowd`, each at least 1), `scenarios` (a [`ScenarioSpec`](#stepped-vector-environment-gymstepped_envpy), default every map with every switch `either`), `num_envs` (default 16, at least 1), `max_episode_steps` (default 750, at least 1), `ticks_per_step` (default 4, 1 to 50) and `seed` (default 0, at least 0), with the defaults in the table. An unknown key or a value outside its bounds (such as a threshold outside [0, 1] or an episode count of 0) is refused with `GateConfigError`, naming the file and the field. An empty file is the defaults.

`bot model gate <id> --config <gate.yaml> [--registry <r>] [--previous <id>,<id>,<id>] [--server <url>] [--report <file>]` runs the gate. Only `--config` is required: `--registry` defaults to `./model_registry`, and `--server` to `GAME_SERVER_HTTP_URL`, else `http://localhost:4000`, a game server started with `TRAINING_STEP_API_ENABLED=true`. `--previous` lists the previous champions newest first; more than 3, an empty or repeated name, or the gated model itself is refused. It reads the maps' layouts from the server (`server_layouts`), prints each cell as it is judged, then a table of every cell run (opponents, episodes, wins, losses, draws, rate, lower bound, threshold and result) and of the cells not run. `--report` writes the same as JSON: `model_id`, `previous`, `result` (`pass` or `fail`), `cells` (each with `name`, `opponents`, `rate`, `threshold`, `episodes`, `wins`, `losses`, `draws`, `value`, `lower_bound` and `result`) and `not_run`. It exits 0 when the gate passes, 1 when it fails and 2 on an error (a bad config or `--previous`, a model that is not in the registry or does not fit the step, a server that cannot be read, or a run that fails).

**Play counts** (`PlayCounts`) say how the episodes were decided and what the agent did in them: wins by arrow, by stomp and, in free-for-alls, without a kill (which sum to the wins), losses by arrow, by stomp and by other (which sum to the losses; `losses_by_other` is 0 in metadata written before it), trades, and the agent's catches, shots and dashes per episode. They tell a policy that wins by shooting from one that wins by falling on its opponent.

A registered model's metadata names the stage its final evaluation played, which for a model trained on `rule_based_varied` is `rule_based`, so its win rate can be compared with other runs'. A self-play snapshot has two evaluations, against `rule_based` and against the model before it (see Self-Play).

#### Model Registry (`training/registry/`)

| Reference | Description |
|-----------|-------------|
| [model_registry.py](../../bot2/src/bot/training/registry/model_registry.py) | `ModelRegistry` - Versioned model storage; `check_model_spaces()`, `check_checkpoint_spaces()`; `ModelNotFoundError`, `ModelFileMissingError`, `ModelAlreadyExistsError`, `LegacyModelError`, `ModelSpaceMismatchError` |
| [model_metadata.py](../../bot2/src/bot/training/registry/model_metadata.py) | `ModelMetadata`, `ModelFormat`, `Difficulty`, `NetworkArchitecture`, `TrainingMetrics`, `OpponentEvaluation`, `PlayCounts` |
| [code_version.py](../../bot2/src/bot/training/registry/code_version.py) | `checkout_commit()` - The commit of the checkout the process runs from |
| [storage_backend.py](../../bot2/src/bot/training/registry/storage_backend.py) | `StorageBackend` - File-based persistence |

**Errors:** `ModelNotFoundError` for an ID the registry does not hold, `ModelFileMissingError` (a `FileNotFoundError`) for an entry whose model file is not on disk, `ModelAlreadyExistsError` for an ID that is taken, `LegacyModelError` for loading a native entry, and `ModelSpaceMismatchError` (see Space checks on load below).

**Key methods:** `register_sb3_model()`, `get_sb3_model()`, `get_metadata()`, `get_best_metadata()`, `get_latest_metadata()`, `list_models()`, `get_next_generation()`, `check_model_files()`, `copy_model()`, `register_copy()`, `delete_model()`

**Copying:** `copy_model()` (`bot model copy`) copies a model's file and metadata to another registry under the same ID. A target that has that ID refuses it with `ModelAlreadyExistsError`. `register_copy(source, model_id, notes=, difficulty=, champion=)`, as the champion pipeline promotes a champion, registers a copy of another registry's SB3 model as this registry's next generation, under the registry's lock: the file and metadata are kept, apart from the ID, generation, file path, registration time, notes, difficulty and champion number.

**Model ID format:** `ppo_gen_XXX`

**Layout.** A registry directory holds `index.yaml` and `models/<id>/`, which holds the model's file (`model.zip`, or `model.pt` for a native model) and its `metadata.json`. `index.yaml` lists only the IDs of the registry's models, in order of registration; each model's metadata is only in its own `metadata.json`. A model directory the index does not name is not part of the registry. Listing reads the index and then each listed model's metadata file; a listed model whose file is missing is logged and left out. A model's metadata file is written before its ID enters the index, and its ID leaves the index before its directory is removed, so the index on disk never names a model without its metadata. A listing takes no lock, so one that overlaps a delete can still find a listed model gone; it logs that model and leaves it out, as it does one whose metadata file cannot be read. An `index.yaml` with no `models` list, or one that lists a model twice, is refused rather than read as empty. A registry written before `index.yaml` has an `index.json` instead, which held a copy of every model's metadata: it reads as it is, its models' IDs taken from it, and the first change to its index replaces it with `index.yaml` (writing the `metadata.json` of any model that lacks one from the old copy first). Stop every process that uses a registry before upgrading across that change: older code locks `index.json.lock`, so it does not wait for newer code, and after the conversion it writes an `index.json` that newer code does not read, so the model it registers would not list (its files stay on disk).

**Generations** are assigned at registration, in order of registration, so runs can share a registry. `register_sb3_model()` without a `generation` (as the orchestrator calls it) holds the registry's file lock (`index.yaml.lock`) from choosing the number until the entry is in the index. The next number is above every indexed model and every model directory on disk: a trainer killed between writing its archive and the index leaves a directory with no entry, which does not list and whose number is not used again. An explicit `generation` that exists raises `ModelAlreadyExistsError`. A new registry's index is created under the same lock, and every write of the index replaces the file whole.

**Model formats.** Each entry's `ModelMetadata.format` says how its weights are stored:

- **SB3 model** (`format: sb3`): the archive written by Stable-Baselines3's `PPO.save`, stored as `models/<id>/model.zip`. It is the only format that can be registered or loaded: `register_sb3_model(model: PPO, ...)` and `get_sb3_model(model_id, env=None)`, which returns `(PPO, ModelMetadata)`. Pass a vector env (or a gymnasium env) to `get_sb3_model` to continue training the loaded model.
- **Native model** (`format: native`): a checkpoint of the in-repo network this project used before SB3, stored as `models/<id>/model.pt`. Every entry written before the `format` field existed parses as native. Native entries still parse and list (`bot model list`, `show`, `compare`); loading one raises `LegacyModelError`, naming the model ID and saying it predates the SB3 format.

**Space checks on load.** A model plays only with the observation and controls it was trained with, so loading one compares its observation size and action dims with the current `EgocentricObservationConfig().total_size` and `CONTROL_DIMS`. A model that differs, such as one trained with an earlier layout, is refused with a `ModelSpaceMismatchError` that names the model and gives the expected and found shapes; there is no conversion, so train a new one. `get_sb3_model()` checks the entry's metadata before it reads any weights, and the spaces of the model itself after, which covers the live bot and `bot model evaluate <id>`. `check_checkpoint_spaces(path)` reads the spaces stored in an SB3 archive, for `bot train resume` and for `bot model evaluate` on a checkpoint file. All of these compare through `check_model_spaces(name, observation_size, action_dims)`, which raises the error. Every path checks before any game is created or joined. Such models can still be registered, listed and compared.

`get_latest_metadata()` and `get_best_metadata()` read only the index and the metadata files, no weights (optionally filtered to one `model_format`), and `bot model list --latest/--best` uses them. Both formats share generation numbering, model IDs and `ModelAlreadyExistsError`.

`ModelMetadata.evaluations` is a list of `OpponentEvaluation` (opponent, how many of it played in each room as `num_opponents`, episodes, wins, losses, draws, win rate, Wilson interval, and the play counts as `play`); metadata written before it existed loads with an empty list, and an evaluation written before `play` existed loads with `None` there. One without `num_opponents` had one opponent. When the seats had different opponents, `opponent` lists them comma-separated, one per seat, as `bot model evaluate --opponent` takes them (`ppo_gen_001,ppo_gen_002`), and `num_opponents` is the length of the list; `opponent_label` shows it as `ppo_gen_001 + ppo_gen_002`.

`ModelMetadata.decision_ticks` (**decision ticks**) is the model's decision interval in 20 ms ticks: a live bot of it decides at most every `20 × decision_ticks` ms (`decision_interval_ms`; see [Decision interval](#bot-implementations-bots)). It is 1 to 50 (1 s, the ceiling `ticks_per_step` has); metadata with a value outside that fails validation, so the model does not load, and a listing leaves it out with one line in the log. Metadata written before it existed loads with 4 (80 ms), the step every model of that time was trained at; a local model trained with another `ticks_per_step` before then loads as 4 too. Every registration writes the interval the run trained its learner at, `ticks_per_step × decision_steps`: the orchestrator and self-play take both from the run's config, and the lineup trainer, whose rooms step at the default 4 ticks, writes `4 × decision_steps` from its spec. `bot model show` prints it in ms as `Decision Interval`.

`ModelMetadata.difficulty` and `ModelMetadata.champion` tag a **champion**, a model the pipeline promoted. `difficulty` (`Difficulty`) is `easy`, `medium` or `hard`, a name for a decision interval; `champion` is its number among the champions of its difficulty, from 0 (champion *k* is the *k*-th). Both are None for a model that is not a champion, and in metadata written before they existed; any other `difficulty`, or a negative `champion`, fails validation. `register_sb3_model()` takes both (`difficulty=`, `champion=`). `bot model show` prints each when set, as `Difficulty` and `Champion`, and `bot model list` adds a `Champion` column (such as `medium 2`, blank for other models) when the registry holds a champion. The [champion pipeline](#champion-pipeline-trainingchampion_pipelinepy) promotes them (`register_copy()`), once the [champion gate](#evaluation-trainingpolicy_rolloutpy) has passed them.

`ModelMetadata.git_commit` is the commit of the checkout that trained the model, read once per process when training is set up. It is `None` when git or the repository is not there, as in the bot's container image, and in metadata written before it existed. It does not say whether the checkout had uncommitted changes.

`NetworkArchitecture.action_dims` (SB3 entries) lists the choices per action component, read from the model's `MultiDiscrete` (or `Discrete`) action space. `action_size` is the total number of logits, the sum of `action_dims`. For an SB3 model `observation_size` is read from its observation space, and `hidden_size`, `actor_hidden` and `critic_hidden` keep their defaults and do not describe its network.

#### Metrics Logging (`training/metrics/`)

| Reference | Description |
|-----------|-------------|
| [logger.py](../../bot2/src/bot/training/metrics/logger.py) | `MetricsLogger` - Main logging class |
| [models.py](../../bot2/src/bot/training/metrics/models.py) | `EpisodeMetrics`, `TrainingStepMetrics`, `AggregateMetrics` |
| [aggregators.py](../../bot2/src/bot/training/metrics/aggregators.py) | `RollingAggregator` - Rolling statistics |
| [writers/base.py](../../bot2/src/bot/training/metrics/writers/base.py) | `MetricsWriter` abstract base class (ABC) |
| [writers/file_writer.py](../../bot2/src/bot/training/metrics/writers/file_writer.py) | `FileWriter` - JSON/CSV output |
| [writers/tensorboard_writer.py](../../bot2/src/bot/training/metrics/writers/tensorboard_writer.py) | `TensorBoardWriter` |

---

### Bot Implementations (`bots/`)

| Reference | Description |
|-----------|-------------|
| [base_bot.py](../../bot2/src/bot/bots/base_bot.py) | `BaseBot` ABC - Abstract base class |
| [rule_based_bot.py](../../bot2/src/bot/bots/rule_based_bot.py) | `RuleBasedBot`, `RuleBasedBotConfig`, `LIVE_RULE_BASED_CONFIG`, `RuleBasedBotRunner` - Heuristic opponent for training and live rooms |
| [neural_net_bot.py](../../bot2/src/bot/bots/neural_net_bot.py) | `NeuralNetBot`, `NeuralNetBotRunner` - Plays an SB3 model trained on controls |
| [shooting_utils.py](../../bot2/src/bot/bots/shooting_utils.py) | `solve_aim()`, `arc_is_clear()` - Aiming over the server's arrow flight |
| [geometry.py](../../bot2/src/bot/geometry.py) | `wrapped_displacement()` - The shorter way to a point, across the room or around its edge |
| [teams.py](../../bot2/src/bot/teams.py) | `are_teammates()`, `is_enemy_arrow()` - Who is a teammate, and whose arrow can hit a player |
| [dodging.py](../../bot2/src/bot/bots/dodging.py) | `choose_dodge()` - Which move makes an arrow miss |

**BaseBot methods:** `update_state()`, `decide_actions()` (abstract), `get_own_player()`, `get_enemies()`

**Teams:** in a match with [teams](backend.md#matches) `get_enemies()` leaves out the bot's teammates, the living players whose `team` is its own, since nobody can harm a teammate. So a rule-based bot closes in on, aims at and shoots only players of the other team, also when a teammate is nearer, and it dodges only [enemy arrows](#egocentric-observation-observationegocentricpy), never a teammate's. Neural network bots see teams in their observation (`teammate` in each player slot, `enemy` in each arrow slot), but no shipped training has taught a model to use them.

**RuleBasedBot** closes in on the nearest living enemy, keeps shooting and dodges arrows. `decide(now_sec)` returns events, not intents: exactly what to send, in order, so its callers (the live `RuleBasedBotRunner` and the training opponent) forward every one. Like the control mapping it reconciles against the observed player, with one difference: it presses a move key again only when it observes that it is not moving that way, because a live server broadcasts every key event and each broadcast prompts another decision. The server steers by the held keys, so the bot remembers the move key it holds and releases it before it presses the other one, and when it stops. While it is committed or dashing it cannot steer, so it presses a key only to change direction, never to repeat it, and the server walks that way once it lands. The runner also skips a state from less than 20 ms of sim time after that of its last decision. A dead bot sends nothing.

It never reads a clock. A shot's charge is the supplied time minus the observed `shts`, so a press the server dropped is simply pressed again. It does not press while the observed `shcd` is later than the supplied time, since the server drops a press during a shot cooldown. `decide_actions()`, which the live runner calls, passes the sim time of the current state; the training opponent passes the room's sim time.

Terms:

- **Wrapped displacement**: the shorter of the direct and the around-the-edge vector between two points. The wrap period is the room size plus 80 px on each axis, because the server wraps at 40 px past each edge. Every distance and direction the bot uses is one.
- **Standoff**: the horizontal distance at which the bot stops approaching an enemy it has a clear shot at.
- **Minimum charge**: the shortest time the bot holds a shot.
- **Aim error**: the standard deviation, in degrees, of a normal rotation applied to each shot.
- **Reference config**: `RuleBasedBotConfig()`, the fixed setting every evaluation against `rule_based` uses. Changing it makes the win rates recorded against `rule_based` incomparable with later ones, so a unit test pins its values.

| `RuleBasedBotConfig` field | Reference config | `LIVE_RULE_BASED_CONFIG` |
|---|---|---|
| `min_charge_sec` (minimum charge) | 0.25 | 0.6 |
| `aim_error_deg` (aim error) | 0 | 6 |
| `standoff_px` (standoff) | 250 | 250 |
| `dodges` (dodge enemy arrows) | on | on |

The bot service gives live bots `LIVE_RULE_BASED_CONFIG`, which people can beat. The aim error is drawn from the generator passed to the bot (`rng`), which nothing else uses.

- **Shooting**: with a living enemy and an arrow it presses whenever it is neither shooting nor in a shot cooldown, at its own position clamped into the room. `solve_aim()` steps the arrow as the server does (per-axis cap of 800 px/s, 20 m/s² gravity) against the target's wrapped displacement and motion (an airborne target falls at the players' 35 m/s², up to their cap of 600 px/s, and a dashing one keeps its velocity with no gravity), with the charge held now. The bot releases once the minimum charge has passed, the solver has an answer with a flight of at most 0.5 s, and no block cuts the arc (`arc_is_clear()`). At full charge it releases anyway: along an arc of up to 1.5 s, else straight at the enemy. So a shot never reaches the break. When no enemy is alive it releases straight down, where the arrow can be picked up.
- **Moving**: it walks along the wrapped displacement, across the room's edges, until it is within the standoff and has a clear shot, meaning that a fully charged arrow would reach the enemy within 0.5 s. With no arrows it walks to the nearest grounded one, and with no enemy to the room's centre.
- **Jumping**: it jumps when the enemy is more than 60 px above, when the arrow it fetches is more than 20 px above (it can be out of reach from the ground), or when it is blocked (still standing after a decision to walk, whatever it walks toward; while committed or dashing, standing still does not count as blocked). The server jumps once per key-down it receives, while a jump is left, and holding `w` does nothing more. So the bot presses `w` again only when it is no longer rising and has a jump left, and it releases the key on the decision after each press. The bot does not plan wall jumps, but a press beside a wall in the air can make one (see [backend.md](backend.md#player)).

- **Dodging** (`dodging.py`): it dodges an [enemy arrow](#egocentric-observation-observationegocentricpy) in flight (one whose owner is not the bot or a teammate of it, as `is_enemy_arrow()` decides; an arrow whose owner is not in the state is dodged) that will come within 30 px of it in the next 0.3 s, if it has an air move left. An arrow touches a player at 20 px.
  - `choose_dodge()` steps the arrow and the bot as the server does, blocks, room wrap and the end of a dash included, for three moves: dash left, dash right and jump. A dash is open only when the dash cooldown (`dcd`) is over at the supplied time and no block level with the bot is within 90 px, the length of a dash, on that side. It takes the move that keeps the arrow furthest away over the next 0.5 s, if that is at least 30 px, and otherwise does nothing. A dash cannot outrun a fast level arrow, so it usually jumps over those; from a slower one it can dash away.
  - The dodge's key events take the place of the walk and the usual jump for that decision; shooting goes on. For a dash it releases W, S and the other move key, presses the chosen one and then `space`, so that the dash is level, and it releases `space` on the next decision.
  - For the 0.5 s the move was chosen for, or until the arrow is gone, it keeps the same move key held and does not walk or jump as usual, which could take it back into the arrow. It can still dodge another arrow.
  - It dodges each arrow at most once.

It does not find a way around platforms or dash to attack.

**Sim time of live bots:** the server sends its sim clock as `simTimeMs` with every update and room state (see [backend.md](backend.md#websocket-protocol)), and `GameState.sim_time_ms` holds it. Both bots time shots and cooldowns from it, never from a clock of their own: the server's sim clock can be apart from any wall clock. A state without it raises a `ValueError`.

**Bot actions:** `decide_actions()` returns `(key, pressed)`, `("mouse_left", pressed, x, y)`, `("mouse_right", pressed, x, y)` (cancel or catch) and `("direction", radians)` tuples.

**NeuralNetBot** takes an SB3 model (anything with `predict(observation, deterministic=...)`, the `ControlsModel` protocol). Each step it builds the egocentric observation at the sim time of the state and with the controls it chose last, takes controls from the model (deterministically by default), returns the control mapping's events, and keeps `controls_in_effect()` as the next previous controls; `NeuralNetBotRunner` sends every one of them. The bot service (`service/bot_manager.py`) loads neural network bots with `ModelRegistry.get_sb3_model()`. Before loading weights it checks the registry entry: a native model is refused with an error naming the model ID and saying its format predates the controls format, and `get_sb3_model()` refuses an SB3 model whose spaces differ from the current ones (see [Model Registry](#model-registry-trainingregistry)). Rule-based bots are unaffected.

**Decision interval:** the least wall time between two decisions of a live bot. `NeuralNetBotRunner` skips a state that arrives sooner than that after its last decision, sends nothing for it, and leaves the previous controls unchanged; it decides on the first state after the interval, and at once after `reset()`. The interval is `NeuralNetBotConfig.decision_interval_ms`, timed on a monotonic clock. Each model's interval is its own: the Bot Service sets it to `20 × decision_ticks` ms of the model's metadata (`ModelMetadata.decision_interval_ms`, see [Model Registry](#model-registry-trainingregistry)), 80 ms for every model whose metadata predates the field. It equals one decision of the model's training (`TICK_MS * ticks_per_step * decision_steps`), so the policy decides at close to the cadence it was trained at, and a jump or dive edge lasts a whole decision. The config's own default, used where no model's metadata is at hand, is 80 ms (`TICK_MS * DEFAULT_TICKS_PER_STEP`). It is a minimum, checked only when a state arrives: a state that comes slightly early is skipped, and the next interval starts from the decision that was made, so a live step runs somewhat longer than a training step, about 90 ms on average in a local room. It also breaks a feedback loop: the server broadcasts a state for every key event, so a bot that decided on every state and re-sent its held move key each time would prompt its own next decision without limit.

---

### Bot Service (`service/`)

The Bot Service runs live bots: it joins games with them and plays until they leave. Players reach it only through the backend, whose `GET` and `POST /api/rooms/{id}/bots`, `DELETE /api/rooms/{id}/bots/{botId}` and `GET /api/botModels` ask it (see [backend.md](backend.md#http-api)). It has no authentication, so it must not be public. `task bot2:service` starts it.

| Reference | Description |
|-----------|-------------|
| [bot_service.py](../../bot2/src/bot/service/bot_service.py) | The HTTP API (FastAPI) |
| [bot_manager.py](../../bot2/src/bot/service/bot_manager.py) | `BotManager` - Adds and removes bots, and keeps the limits |
| [websocket_bot.py](../../bot2/src/bot/service/websocket_bot.py) | `WebSocketBotClient` - The connection of one bot |
| [\_\_main\_\_.py](../../bot2/src/bot/service/__main__.py) | Entry point, reads the environment variables |

| Endpoint | Method | Purpose |
|----------|--------|---------|
| `/bots/spawn` | POST | Add a bot to a room |
| `/bots/{bot_id}` | DELETE | Remove a bot from its room; with `room_code`, only a bot of that room |
| `/bots`, `/bots/{bot_id}` | GET | The bots that have joined, in the order they joined, with `room_code` only those of that room; and one of them |
| `/bots/models` | GET | The models that loaded |
| `/health` | GET | Health check |

| Variable | Default | Meaning |
|----------|---------|---------|
| `BOT_SERVICE_HOST`, `BOT_SERVICE_PORT` | `0.0.0.0`, `8080` | Where the service listens |
| `GAME_SERVER_HTTP_URL`, `GAME_SERVER_WS_URL` | `http://localhost:4000`, `ws://localhost:4000/ws` | The game server |
| `MODEL_REGISTRY_PATH` | none | The [model registry](#model-registry-trainingregistry). Without it, or with a registry of no usable model, there are only rule-based bots. The image sets it to its [shipped models](#bot-service-service) |
| `DEFAULT_DEVICE` | `cpu` | Where neural network bots run. The image has no CUDA |

**Models** are loaded once, when the service starts, and all bots of a model share it. A model that does not load, or does not fit the observation and the controls, is left out with one line in the log, as is one whose metadata does not validate, such as a `decision_ticks` outside 1 to 50. Each bot decides at its model's [decision interval](#bot-implementations-bots), `20 × decision_ticks` ms of the model's metadata, and `/bots/models` returns each model's `decision_ticks`, `difficulty` and `champion` as part of its `ModelMetadata` (the game server reads none of the last two). A model added to the registry later is not seen until a restart. Reading a registry writes nothing, so it can be on a read-only filesystem. The process uses one torch thread, as one process has one CPU.

**Shipped model:** a trained model in `bot2/models/`, a model registry in the repository that the service's image contains. **None ships**: the models trained before the observation changed (#422) were removed, and `bot2/models/` is a registry with no models until one is trained on the current observation. Until then the service lists no models (`/bots/models` is empty), the game offers the rule-based bot only, and adding a `neural_network` bot answers 400, "Model '<id>' is not available". Loading a model can run code from its file, so models come only through a reviewed PR, which copies one there from the registry it was trained in (see the [bot2 README](../../bot2/README.md#shipping-a-model)). `TestShippedModels` fails if one does not load or fit, and checks today that none ships. The model files are stored in Git LFS, and the image build fails when one is an LFS pointer rather than the model; it builds with no models, and fails without `bot2/models/index.yaml`.

**Deployment:** `task compose` and the [kind deployment](../../k8s/README.md) run the image built from `bot2/Dockerfile` and set `BOT_SERVICE_URL` on the backend. It is never published to a host port or routed to by the tunnel. A release publishes the image as `bot2`, with the shipped models in it; [Running the Bot Service from a Release](../../k8s/README.md#running-the-bot-service-from-a-release) says what a cluster has to set.

**Adding a bot:** `/bots/spawn` answers once the bot has joined (its WebSocket connection included) or was refused, and after 8 s at the latest (`SPAWN_TIMEOUT_SEC`), below the 10 s for which the backend waits. A bot that has not joined by then is given up, and what it holds is closed after the answer. If its join did succeed, the server removes the player that never connected. The join is sent once and never retried, as a lost answer may hide a join that succeeded. A refusal has the body `{"success": false, "bot_id": null, "error": "..."}`:

| Case | Status |
|------|--------|
| The bot joined | 200 |
| The bot's join was refused | That of the join, with its error and `Retry-After` |
| A limit of the service | 409 for the room, 503 for the service |
| A model that did not load or does not exist | 400 |
| A model for a rule-based bot, or none for a neural network bot | 422, FastAPI's own answer, without `error` |
| Any other failure | 500, "The bot could not be added" |
| Joining took over 8 s, or the game server did not answer | 504 |

Any other exception is only logged, as its text can hold internal addresses.

**Limits:** at most 4 bots in a room (`MAX_BOTS_PER_ROOM`) and 50 in all (`MAX_BOTS`). A bot holds its place from the start of the spawn until the spawn fails or the bot leaves. A spawn that timed out frees its place with its answer, so for a moment the game server can hold a player more than the limits allow. That one never plays: the cleanup of the spawn or of the server removes it.

**The room of a request:** `GET /bots` and `DELETE /bots/{bot_id}` take an optional query parameter `room_code`, which the backend always sends with the code of the room the request is for. With it, `GET /bots` lists only the bots of that room, and `DELETE` answers 404 for a bot of another room, which plays on. The code matches in any case, as the game server finds a room by its code in any case.

**When a bot leaves:** a bot joins with `isBot: true`, as a [bot player](backend.md#http-api), so it does not keep its room alive. It leaves the service when it is removed, when its connection closes, or when it got no `GameState` for 30 s (`GAME_STATE_TIMEOUT_SEC`). The server sends every room a full update each 10 s, and removing a room closes no connection, so that is how a bot notices that its room is gone.

**The client of a join:** the bot's join carries the `X-Forwarded-For` of the spawn request, so that it counts for the client that added the bot (see [Client Limits](backend.md#client-limits)). The header holds an address, so it is logged nowhere. uvicorn runs without proxy headers for that reason: with them it would write the address into its access log.

---

### Configuration (`config/`)

| Reference | Description |
|-----------|-------------|
| [ppo_config.py](../../bot2/src/bot/config/ppo_config.py) | `PPOCoreConfig` - Algorithm parameters |
| [ppo_config.py](../../bot2/src/bot/config/ppo_config.py) | `NetworkConfig` - `MlpPolicy` hidden sizes, activation, orthogonal init |
| [ppo_config.py](../../bot2/src/bot/config/ppo_config.py) | `TrainingConfig` - Device, advantage normalization, target KL |
| [ppo_config.py](../../bot2/src/bot/config/ppo_config.py) | `PPOConfig` - Complete config with YAML support |
| [ppo_config.py](../../bot2/src/bot/config/ppo_config.py) | `to_sb3_kwargs()` - SB3 `PPO` arguments, one per field |

Every `PPOConfig` field maps to an argument of SB3's `PPO`; unknown keys are rejected, so a config in an older shape fails instead of being ignored. Total timesteps, the seed, logging and checkpoint intervals live on `OrchestratorConfig`. A lineup spec's `network` is a `NetworkConfig`, for a run that starts from a new network, and its learner takes `PPOConfig`'s defaults for the PPO settings the spec leaves out.

`bot2/config/` also holds the YAML files the scripts and the CLI read: `training.yaml` and `curriculum.yaml`, and `pipeline.yaml`, the [champion pipeline](#champion-pipeline-trainingchampion_pipelinepy)'s config.

**Device.** `TrainingConfig.device` defaults to `cpu`; `cuda` and `auto` (CUDA when present) stay valid, a run resumed with `--run-id` keeps the value it recorded, and `--checkpoint` takes the `--config` file's, else `cpu`. A CLI training process whose model is on the CPU sets PyTorch to **one thread** (`CPU_TRAINING_THREADS` in [run_session.py](../../bot2/src/bot/cli/run_session.py)). Both are because the default network is small: on a 24-thread machine with an RTX 5090, one 8,192-step iteration took 25.3 s on the GPU, 13.8 s on the CPU with 24 threads and 9.8 s with one, and three runs at once took 17.0 s each with 24 threads each against 9.7 s with one each. A larger network may repay more threads (at 256x256, four were about 8% faster than one).

**Configuration hierarchy:**
```
OrchestratorConfig
├── PPOConfig (core, network, training: SB3 PPO arguments)
├── MetricsLoggerConfig
├── OpponentSampling
└── TrainingGameConfig
```

---

### CLI (`cli/`)

| Reference | Description |
|-----------|-------------|
| [main.py](../../bot2/src/bot/cli/main.py) | Main Typer application entry point |
| [commands/train.py](../../bot2/src/bot/cli/commands/train.py) | Training commands (start, resume, status, stop, running, list) |
| [commands/curriculum.py](../../bot2/src/bot/cli/commands/curriculum.py) | `train curriculum` commands (start, resume, status) |
| [commands/model.py](../../bot2/src/bot/cli/commands/model.py) | Model registry commands (list, show, compare, evaluate, gate, copy, export, delete) |
| [commands/config.py](../../bot2/src/bot/cli/commands/config.py) | Config commands (validate, generate, show, diff) |
| [dashboard/cli.py](../../bot2/src/bot/dashboard/cli.py) | `dashboard` commands (generate, summary, compare), see [Dashboard](#dashboard-dashboard) |
| [utils/](../../bot2/src/bot/cli/utils/) | `output.py` and `progress.py`, the commands' tables, messages and progress display |
| [run_session.py](../../bot2/src/bot/cli/run_session.py) | `RunSession` - Trains one run from start to final state; spawns background trainers |
| [run_tracker.py](../../bot2/src/bot/cli/run_tracker.py) | Training run records, the trainer lock and stop requests |
| [curriculum_session.py](../../bot2/src/bot/cli/curriculum_session.py) | `CurriculumSession` - Trains a curriculum's steps in order, checks gates, resumes |
| [curriculum_tracker.py](../../bot2/src/bot/cli/curriculum_tracker.py) | Curriculum records and their lock |
| [curriculum_config.py](../../bot2/src/bot/training/curriculum_config.py) | `CurriculumFile`, `CurriculumStep` - The curriculum file and its checks |

**Entry point:** `python -m bot.cli` (`uv run python -m bot.cli` from `bot2/`). The package installs no `bot` script: in this document `bot ...`, such as `bot train start`, is shorthand for `python -m bot.cli ...`.

`train running` lists the runs that have a trainer, with process ID, progress and elapsed time; `train list` lists recent runs and their state (`--limit`, `--status`). `config diff` compares two configuration files.

**Runs.** A **run** is one training with its resumes, named by a run ID. `train start` and `train resume --checkpoint` each make one, and a [curriculum](#opponents) one per step. Its **run directory**, `.training_runs/<run-id>/` under the directory the CLI is run from, holds its record (`run.json`), its log (`train.log`), its trainer's lock (`trainer.lock`), a stop request if one was made (`stop.request`) and, by default, its checkpoints (`checkpoints/`) and metrics (`checkpoints/metrics/`), so runs going on side by side share no file. A save writes a temporary file and renames it over the record; Windows refuses to replace a file another process has open, so saves and reads retry for a few seconds on `PermissionError` ([atomic_file.py](../../bot2/src/bot/atomic_file.py)). `train start` and `train resume --checkpoint` take `checkpoint_dir` and `registry_path` from the command-line option, else the config file, else the default (the run directory's `checkpoints`, and `./model_registry`). Runs may share a registry, apart from self-play runs, which need one of their own; the runs of one curriculum share one by design, self-play included. Deleting a run directory discards the run.

**Trainer.** A run's **trainer** is the process that is training it. Every trainer, for a new or resumed run, in the foreground or background, is one `RunSession`. A run is recorded as `pending` until a trainer takes its first environment step, then as `running`, and the trainer records the final state: `completed`, `stopped` or `failed`. The record holds the trainer's process ID from when it takes the run until it ends. While the trainer lives, nobody else writes the record.

**The lock is the sign of life.** The trainer holds a file lock on `trainer.lock` for as long as it lives, and the operating system releases it when the process ends, however it ends. `train status`, `running`, `list` and `resume`, `train stop` without `--run-id`, and `train curriculum status` and `resume` record a run as `failed`, with its last checkpoint kept, if its record names a trainer but its lock is free. They read the record again while they hold the lock, so a trainer that has just ended keeps its final state. A pending run without a process ID is still starting and is left alone, but `train resume --run-id` accepts it, in case its trainer died before it took the run; if both trainers come, one takes the run and the other is refused. Each start or resume records an attempt ID on the run, so a command whose trainer ends before it takes the run fails the run only if no other attempt has queued it too. A run whose lock is held cannot be resumed. Testing a lock means taking it for a moment, so a starting trainer retries for a few seconds, and commands that test locks take turns through `.training_runs/checks.lock`. File locks can be unreliable on network drives: keep run directories on a local disk.

**Stop request.** `train stop` writes a **stop request**, the file `stop.request` in the run directory. The trainer looks for it at most once per second, while it steps, then stops as `TrainingOrchestrator.stop()` does: after the current step (an evaluation or PPO update in progress ends first), with a checkpoint and no registered model. `train status` shows `stopping` until the trainer has ended. SIGTERM, where there is one, and a first Ctrl-C stop the trainer in the same way but write no request, so `train status` does not show `stopping` then; a second Ctrl-C ends training at once, and the run is `stopped` at its last checkpoint. A trainer removes a leftover request after it has taken the lock and before it records its process ID, and `train stop` is refused until that ID is recorded, so no request is lost. `train stop --force` kills the trainer, which it identifies by a held lock and a recorded ID, waits for it to end, and records the run as `stopped`.

**Log.** Every run appends the `bot` logger's INFO records to `train.log`, resumes included. The root logger is not used, because `httpx` logs every request, one per environment step. A background trainer's stdout and stderr go to the same file, but those of a curriculum's background process go to its `curriculum.log`. In the foreground, warnings and errors are shown on the terminal too. `train start --background` and `train resume --background` return once the run is `running`. If it fails first they exit non-zero and print the end of the log. A resumed run that completes with no step left to take is reported as ended, with exit code 0. After 60 seconds they return, say that the run is still starting and name the log.

**Curricula.** `train curriculum start FILE` trains a [curriculum](#opponents) in one process, each step through a `RunSession` of its own. The YAML file names the base training config (`config`, relative to the file) and lists the `steps`, each with `opponent`, `timesteps` and optionally `min_win_rate`, its gate. A step's run takes the base config with its own opponent and total steps, and has a run directory like any other. The first step starts from the base config's `init_model_id`, if it is set, and each later one from the model the one before it registered last; in self-play that is the last snapshot. `--server`, `--seed` and `--background` work as on `train start`; `--registry` replaces the curriculum's own registry.

The file is checked whole before any run is created. Refused are unknown keys, an unknown opponent, an empty list, a base config that sets `opponent_model_id`, an `init_model_id` that the named registry does not hold, a gate above the bound that `eval_episodes` wins in as many episodes would show (0.963 for 100 episodes), and a self-play step with fewer steps than `snapshot_interval` if it has a gate or another step follows it, since it could end without a model.

A curriculum's directory, `.training_curricula/<curriculum-id>/`, holds its record (`curriculum.json`), its lock (`curriculum.lock`), the log of background processes (`curriculum.log`; each run writes its own log too) and, unless `--registry` names another, its registry (`registry/`), so self-play meets only this curriculum's models. The base config's `registry_path` and `checkpoint_dir` do not apply. The record holds the checked steps, the whole base config and each started step's run ID, so editing either file does not change a curriculum under way.

A run that fails or a gate that is not passed ends the curriculum as `failed`, with a non-zero exit code. Stopping the current run, by `train stop`, SIGTERM or Ctrl-C, ends it as `stopped`, also when the request comes during the run's final evaluation, when the run itself still completes. `train stop --force` kills the curriculum's process with the run, so the curriculum shows as `INTERRUPTED`; it can be resumed in the same way. `train curriculum resume ID` skips the steps that have passed, checks the gate of a completed run that was not checked yet, resumes an unfinished run from its checkpoint (or starts it again if it has none), and goes on. `--server` replaces the recorded server, for that run and later ones. A curriculum that a live process holds, whose current run another process trains, that has completed, or that failed a gate is refused. To go on from a model that failed its gate, start a new curriculum whose base config sets `init_model_id` to it, with `--registry` naming its registry. `train curriculum status ID` lists the steps with their run, state, progress, win rate and gate, and shows a curriculum whose process died as `INTERRUPTED`.

---

### Dashboard (`dashboard/`)

| Reference | Description |
|-----------|-------------|
| [cli.py](../../bot2/src/bot/dashboard/cli.py) | Dashboard CLI commands |
| [data_aggregator.py](../../bot2/src/bot/dashboard/data_aggregator.py) | Metrics aggregation from files |
| [models.py](../../bot2/src/bot/dashboard/models.py) | Dashboard data structures |
| [visualizer.py](../../bot2/src/bot/dashboard/visualizer.py) | Chart generation (matplotlib, `Agg` backend) |

---

## Data Flow

### Training Loop
```
OrchestratorConfig
    ↓
TrainingOrchestrator.setup()
    ├── SteppedVecEnv (num_envs stepped rooms)
    ├── PPO("MlpPolicy", env, **PPOConfig.to_sb3_kwargs())
    └── MetricsLogger
    ↓
PPO.learn(callback=_TrainingCallback)
    each completed episode: return, length, outcome → EpisodeMetrics
    each log interval:      fps, rolling win/draw rate (last 100 episodes)
    each update:            policy/value loss, entropy, approx KL → MetricsLogger
    each eval interval:     eval_episodes one-life episodes vs the stage → win rate, Wilson interval
    each checkpoint interval: PPO.save (.zip)
    ↓
total steps reached: final evaluation → ModelRegistry.register_sb3_model(evaluations=[...])
stopped before that: PPO.save (.zip), no model registered
```

### Environment Step
```
SteppedVecEnv.step(actions)                      # one decision
    ├── for each of decision_steps server steps:
    │   ├── map_controls(previous, wanted, player)   # agent's events, first server step only
    │   ├── opponent(views, opponent_ids, sim_times)  # opponent's events from its own view, every server step
    │   ├── POST /api/training/step                  # one request, every room, sent once
    │   ├── check each room: errorCode, simTimeMs    # any failure raises
    │   ├── StandardRewardFunction.calculate()       # from player stats, summed over the decision
    │   └── TerminationTracker.check_termination()   # an ended room only keeps pace after
    ├── EgocentricObservationBuilder.build(agent's view, now_ms=simTimeMs)
    ├── POST /api/training/step (reset)          # only if episodes ended
    └── opponent.reset(ended)
    ↓
Returns: (obs, rewards, dones, infos)  # SB3 auto-reset convention
```

### Self-Play
```
SelfPlayTrainer.setup()
    ├── ModelRegistry → OpponentPool (matching models)
    └── learner: new network, or init_model_id's weights
    ↓
PPO.learn, one learner throughout
    each episode start:   pool.draw() → latest 50%, earlier 30%, rule-based 20%
    each update boundary at or after a multiple of snapshot_interval:
        evaluate vs rule_based, and vs the latest model
        → ModelRegistry.register_sb3_model() as the next generation
        → the snapshot joins the pool, the learner trains on
    ↓
checkpoint (no further registration)
```

### Lineup Trainer
```
train_lineups.py spec.yaml --registry <registry of its starting model>
    ↓
load_spec() → check_spec() against the run's registry
    ↓
LineupVecEnv: one worker process per lineup (numpy policies, no torch)
    each step: actions split by worker → SteppedVecEnv.step in each → results joined
    ↓
PPO.load(starting model or --resume checkpoint), or a new PPO of the spec's network;
PPO.learn, one learner throughout
    each rollout start: entropy from the spec's schedule
    each update boundary at or after a multiple of snapshot_interval:
        evaluate vs rule_based, the latest model and the extra evaluations,
        or with a gate: ChampionGate.run → <out>/gates/<model_id>.json
        → ModelRegistry.register_sb3_model() as the next generation
        → passed the gate: stop
        → the snapshot's weights and the pool → every worker, before the next rollout
    each checkpoint interval: PPO.save (.zip)
    ↓
stop step, STOP file, a passing snapshot, Ctrl+C or an error: checkpoint, workers closed
```

### Champion Pipeline
```
train_pipeline.py pipeline.yaml --out <dir>
    ↓
load_pipeline_config() → every difficulty's specs built and validated
    ↓
for each difficulty, in order, until its lineage ends:
    <out>/<difficulty>/challenger-<k>/: registry/ ← copy_model(the lineage's champions)
                                         spec.yaml ← the template, lineups, gate
    LineupTrainer.run() (new network for k = 0, else from champion k-1)
        passed → register_copy() into <out>/champions/ with difficulty and champion k
        budget spent → lineage ends: failed (k = 0) or plateau
        STOP or Ctrl+C → exit 3; --resume continues the run from its newest checkpoint
    k = champions_per_lineage → lineage complete
    ↓
<out>/pipeline.json after every change; exit 0 if every lineage has champion 0, else 1
```

---

## Key Defaults

| Parameter | Value | Location |
|-----------|-------|----------|
| Tick rate | 50 Hz | [constants.py](../../bot2/src/bot/models/constants.py) |
| Observation size | 581 dims, derived from `EgocentricObservationConfig` | [egocentric.py](../../bot2/src/bot/observation/egocentric.py) |
| Action space | `MultiDiscrete([3, 2, 2, 2, 3, 16])` | [controls.py](../../bot2/src/bot/controls.py) |
| Room size | 800×800 px | [constants.py](../../bot2/src/bot/models/constants.py) |
| Ticks per step | 4 (80 ms of sim time) | [constants.py](../../bot2/src/bot/models/constants.py) |
| Decision steps | 1 (the learner decides every server step); `ticks_per_step × decision_steps` at most 50 (1 s) | [orchestrator_config.py](../../bot2/src/bot/training/orchestrator_config.py), [spec.py](../../bot2/src/bot/training/lineups/spec.py) |
| Live decision interval | The model's `20 × decision_ticks` ms of wall time, one decision of its training (`ticks_per_step × decision_steps` ticks); 80 ms for models whose metadata predates `decision_ticks` | [bot_manager.py](../../bot2/src/bot/service/bot_manager.py), [model_metadata.py](../../bot2/src/bot/training/registry/model_metadata.py) |
| Episode limit | `max_game_duration_sec` 60 s of sim time, a field of `TrainingGameConfig` (`OrchestratorConfig.game_config`): 750 server steps, at any `decision_steps` | [server_manager.py](../../bot2/src/bot/training/server_manager.py) |
| PPO steps/rollout (per env) | 2048 | [ppo_config.py](../../bot2/src/bot/config/ppo_config.py) |
| PPO epochs | 10 | [ppo_config.py](../../bot2/src/bot/config/ppo_config.py) |
| Learning rate | 3e-4 | [ppo_config.py](../../bot2/src/bot/config/ppo_config.py) |
| Discount (γ) | 0.99 | [ppo_config.py](../../bot2/src/bot/config/ppo_config.py) |
| GAE lambda | 0.95 | [ppo_config.py](../../bot2/src/bot/config/ppo_config.py) |
| Clip range (ε) | 0.2 | [ppo_config.py](../../bot2/src/bot/config/ppo_config.py) |
| Num environments | 4 | [orchestrator_config.py](../../bot2/src/bot/training/orchestrator_config.py) |
| Episode termination (training and evaluation) | One life: first death on either side | [termination.py](../../bot2/src/bot/gym/termination.py) |
| Room settings | The `default` map, no item drops, no sudden death, every hazard on; room i plays `map_types[i % len(map_types)]` | [room_settings.py](../../bot2/src/bot/models/room_settings.py) |
| Scenarios | Every map, every switch `either`; a room takes a new card every `scenario_episodes` 20 of its episodes | [scenarios.py](../../bot2/src/bot/models/scenarios.py) |
| Self-play snapshot interval | 500,000 env steps | [orchestrator_config.py](../../bot2/src/bot/training/orchestrator_config.py) |
| Self-play opponents | latest 50%, earlier 30%, rule-based 20% | [orchestrator_config.py](../../bot2/src/bot/training/orchestrator_config.py) |
| Opponent stage | `stationary` | [orchestrator_config.py](../../bot2/src/bot/training/orchestrator_config.py) |
| Evaluation episodes | 100 | [orchestrator_config.py](../../bot2/src/bot/training/orchestrator_config.py) |
| Lineup spec network | None: the starting model's; without `init_model_id`, `network` is required (`NetworkConfig`, default 64 × 64 tanh) | [spec.py](../../bot2/src/bot/training/lineups/spec.py) |
| Lineup spec gate | None: snapshots are evaluated, not gated | [spec.py](../../bot2/src/bot/training/lineups/spec.py) |
| Pipeline difficulties | easy 6 decision steps (480 ms), medium 3 (240 ms), hard 1 (80 ms), in that order | [pipeline.yaml](../../bot2/config/pipeline.yaml) |
| Champions per lineage | 5 | [champion_pipeline.py](../../bot2/src/bot/training/champion_pipeline.py) |
| Challenger budget | 30,000,000 decisions past the run's starting model, where its schedules end | [champion_pipeline.py](../../bot2/src/bot/training/champion_pipeline.py) |

---

## Key Patterns

1. **Pydantic v2**: `model_config = ConfigDict(...)`, `Field(alias="...")`, `model_validate()`
2. **Async/await**: Game client and bot service I/O is async, with `async with` context managers; the stepped environment is synchronous
3. **Protocols and ABCs**: `Opponent`, `RewardFunction` and `Policy` are Protocols, for duck typing; `MetricsWriter` is an abstract base class that writers subclass
4. **Frozen dataclasses**: Immutable configuration objects
5. **Factory functions**: `stepped_env_factory()` (the orchestrator's `EnvFactory`), config `from_yaml()` methods

---

## Dependencies

The project's own dependencies are what the Bot Service needs:

- **torch**: Neural networks
- **gymnasium**: RL environment interface
- **numpy**: Observations and actions, and the numpy policies of the lineup trainer's workers
- **stable-baselines3**: The PPO learner (installed without the Atari/OpenCV extras)
- **fastapi/uvicorn**: The Bot Service's HTTP API
- **httpx**: HTTP client (async for the game client, sync for the stepped environment)
- **websockets**: The game client's connection
- **pydantic**: Data validation
- **filelock**: The model registry's lock between processes
- **pyyaml**: The model registry's `index.yaml`, and the training and lineup configuration files

The **`training` dependency group** has what only training and the command line use:

- **httpcore**: httpx's transport layer, used directly by `CoalescingTransport`
- **typer/rich**: CLI framework
- **tensorboard**: Metrics visualization
- **matplotlib**: Dashboard charts

`uv sync` installs `training` and `dev` by default. The Bot Service's image has neither, so code that the service imports must not need them: `bot.training` imports nothing itself, so that `bot.training.registry` can be imported alone. `TestServiceWithoutTraining` runs the service with these packages blocked.

**Two builds of torch.** `uv.lock` holds the same version of torch as a CUDA build, which the `training` group selects on Linux and Windows, and as a CPU build, which the `cpu` group selects. The two groups exclude each other. The image is installed with `uv sync --no-default-groups --group cpu`. The lock file also has the build on PyPI, which the `training` group selects on macOS (the Apple Silicon build: PyTorch has no CUDA build for macOS and no build for Intel Macs), and which an install with neither group gets. The exact version in `pyproject.toml` keeps the builds the same, so both indexes must have a version before it can be raised.

---

## Extension Points

| To add... | Implement/Modify |
|-----------|------------------|
| New reward function | Implement `RewardFunction` Protocol in [gym/reward.py](../../bot2/src/bot/gym/reward.py) |
| New opponent type | Implement the `Opponent` Protocol in [gym/opponents.py](../../bot2/src/bot/gym/opponents.py) and pass it to `SteppedVecEnv` |
| New observation features | Add a name to a feature list and its value in `EgocentricObservationBuilder` in [observation/egocentric.py](../../bot2/src/bot/observation/egocentric.py) |
| New termination condition | Modify `TerminationTracker` in [gym/termination.py](../../bot2/src/bot/gym/termination.py) |
| New metrics writer | Subclass the `MetricsWriter` ABC in [training/metrics/writers/](../../bot2/src/bot/training/metrics/writers/) |
| New CLI command | Add to appropriate module in [cli/commands/](../../bot2/src/bot/cli/commands/) |
