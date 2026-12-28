# Architecture docs

How the game server, the bot2 training framework and the frontend work, in topic files of at most
25 KB. Each topic file starts with a header that says what it covers, the code it describes, and
its related topics. Find the topic below, by component, by task, or by term, and read that file.

When a change alters behaviour that a topic file describes, update that file in the same change.
`task docs:check` checks every relative link in the repository's markdown files, refuses line
anchors (`#L<n>`, which go stale), and checks each topic file's size and header.

`backend.md`, `bot.md` and `frontend.md` are stubs that list where each section of the old single
files went.

## Backend

The Go game server in `backend/` is authoritative: it holds every room in memory, runs each room's
physics in a tick loop (50 Hz by default), and sends state to clients over WebSocket. Players and
the Bot Service's bots send inputs over WebSocket; training sends the inputs of every room of an
environment over HTTP, in one training step request. A room plays free play or matches of rounds, has a game
master who manages its settings and bots, and can be a training room that runs faster than real
time or a stepped room that advances only when the trainer steps it.

- [Backend overview and directory tree](backend/overview.md): summary, tech stack, source tree,
  extension points
- [Server, rooms and events](backend/rooms.md): `Server`, `GameRoom` lifecycle and tick loop,
  spawning, item drops and the item vote, the event system, object management
- [Matches: rounds, phases and lava](backend/matches.md): match terms, optional features, phases,
  scoring, map rotation, sudden death, awards, pausing
- [Match settings, mode switches, teams and the game master](backend/match-settings.md)
- [Game objects: the player](backend/game-objects.md): moves, dash, wall jump, stomp,
  shooting, catching, harm, state keys
- [Arrows](backend/arrows.md): flight, landing, pickup, lifetime, states, state keys
- [Items: kinds, explosions and player items](backend/items.md): item types, bomb, shield,
  feather boots, magnet, cloak, giant, hot potato
- [Items: arrow kinds and low gravity](backend/items-arrows.md): swap, bouncy, mine, split,
  ghost, blink, black hole, recall, low gravity
- [Blocks, jump pads, spikes and crumbling platforms](backend/blocks-and-hazards.md)
- [HTTP API](backend/http-api.md): every REST endpoint, room codes and passwords, creating,
  joining and resetting rooms, request and response types
- [Bot players and the Bot Action API](backend/bot-api.md): bot players, adding bots through the
  Bot Service, the bot action API with its responses and status codes
- [WebSocket protocol](backend/websocket.md): client and server messages, updates
- [Concurrency model and several pods](backend/concurrency.md): locks, goroutines, passing
  requests to the pod that owns a room
- [Training step API and training mode](backend/training-step.md): `POST /api/training/step`,
  training rooms, stepped rooms
- [Physics](backend/physics.md): constants, collision detection, sim clock, extrapolation
- [SIEM events and client limits](backend/siem-and-limits.md)
- [Maps](backend/maps.md)

## bot2

The Python framework in `bot2/` trains bots with Stable-Baselines3's PPO on a stepped vector
environment: one HTTP request steps every room of the environment. A learner trains against
the rule-based bot, against snapshots of itself (self-play), or on many lineups at once in worker
processes (the lineup trainer). The champion pipeline runs lineup training until a snapshot passes
the champion gate, the balance evaluation plays the difficulties' champions against each other, and
the hiding test shows which parts of its observation a model uses.
Models live in a versioned registry, and the Bot Service plays them, or the
rule-based bot, in live rooms.

- [bot2 overview, directory tree and data flow](bot/overview.md): summary, source tree, the
  learner, data flow, key defaults, patterns, dependencies, extension points
- [Actions, data models and observation](bot/actions-and-observation.md): controls, data models,
  the egocentric observation
- [Gym environment and reward](bot/gym.md): the stepped vector environment, scenarios, reward
- [Termination, match formats and outcomes](bot/termination.md): when an episode ends and who won it:
  one life, last one standing, kill target
- [Training orchestration, self-play and opponents](bot/training.md): orchestrator and its config,
  network kinds, self-play and the opponent pool, opponents and curricula
- [Lineup trainer](bot/lineups.md): seats, lineups, specs, workers, snapshots, the gate
- [Evaluation and champion pipeline](bot/evaluation-and-champions.md)
- [Champion gate](bot/champion-gate.md): the cells a model must pass to become a champion
- [Hiding test](bot/hiding-test.md): which inputs a model uses, the input groups, how to read a
  result
- [Balance evaluation](bot/balance.md): the champions of different difficulties playing each other,
  verdicts and recommendations
- [Model registry and metrics](bot/registry.md)
- [Game client, bots and Bot Service](bot/bots-and-service.md): the async game client, the
  rule-based and neural network bots, the Bot Service
- [CLI, configuration and dashboard](bot/cli-and-config.md)

## Frontend

The client in `frontend/` is a hybrid: React (`frontend/src/`) renders the lobby, forms and
routing, and a vanilla JavaScript game engine (`frontend/public/`) owns the WebSocket, input and
the canvas. They meet in the `GameWrapper` component, which hands its canvas to the game
module's `initGame()`.

- [Frontend overview, directory tree and quick reference](frontend/overview.md): tech stack,
  source tree, the hybrid design, key code locations, extension points
- [Game engine and state](frontend/engine.md): `GameModule`, `GameStateManager`, aiming,
  animations, constants
- [Game objects and items](frontend/objects.md)
- [Rendering: sprites, blocks and render order](frontend/rendering.md)
- [Effects, replay, kill feed, match score and sounds](frontend/effects.md)
- [React application](frontend/react-app.md): routing, landing page, game page, panels
- [API client and WebSocket communication](frontend/protocol.md)
- [Build configuration](frontend/build.md)

## Where to look

| Task | Topic file | Code entry point |
|---|---|---|
| Add or change an HTTP endpoint | [backend/http-api.md](backend/http-api.md) | `backend/pkg/server/routes.go`, `http_handlers.go` |
| Change bot players, adding bots or the Bot Action API | [backend/bot-api.md](backend/bot-api.md) | `backend/pkg/server/http_handlers.go`, `bot_lists.go` |
| Add or change a WebSocket message | [backend/websocket.md](backend/websocket.md), [frontend/protocol.md](frontend/protocol.md) | `backend/pkg/server/message_handlers.go`, `frontend/public/GameModule.js` |
| Change how a room ticks, spawns or drops items | [backend/rooms.md](backend/rooms.md) | `backend/pkg/server/game_room.go`, `item_drops.go` |
| Change how people switch between playing and spectating | [backend/rooms.md](backend/rooms.md#role-switch), [frontend/react-app.md](frontend/react-app.md) | `backend/pkg/server/role_switch.go`, `frontend/public/GameModule.js` |
| Change rounds, phases, scoring or lava | [backend/matches.md](backend/matches.md) | `backend/pkg/server/match.go` |
| Change room settings, teams or the game master | [backend/match-settings.md](backend/match-settings.md) | `backend/pkg/server/settings.go`, `settings_handlers.go`, `game_master.go` |
| Change player movement, shooting or catching | [backend/game-objects.md](backend/game-objects.md), [backend/arrows.md](backend/arrows.md), [backend/physics.md](backend/physics.md) | `backend/pkg/server/game_objects/player_game_object.go` |
| Add or change an item | [backend/items.md](backend/items.md), [backend/items-arrows.md](backend/items-arrows.md), [frontend/objects.md](frontend/objects.md), [bot/actions-and-observation.md](bot/actions-and-observation.md) | `backend/pkg/server/game_objects/item_kinds.go`, `bot2/src/bot/models/constants.py`, `frontend/public/ItemKinds.js` |
| Add or change a hazard or a block | [backend/blocks-and-hazards.md](backend/blocks-and-hazards.md) | `backend/pkg/server/game_objects/` |
| Add or change a map | [backend/maps.md](backend/maps.md) | `backend/pkg/server/game_maps/`, `bot2/src/bot/models/scenarios.py` |
| Change locking or multi-pod routing | [backend/concurrency.md](backend/concurrency.md) | `backend/pkg/server/server.go`, `peers.go`, `room_directory.go` |
| Change a deployment (compose or kind) | [backend/concurrency.md](backend/concurrency.md#several-pods), [bot/bots-and-service.md](bot/bots-and-service.md#bot-service-service) | `docker-compose.yaml`, `k8s/README.md`, `Taskfile.yml` |
| Change the training step API or stepped rooms | [backend/training-step.md](backend/training-step.md), [bot/gym.md](bot/gym.md) | `backend/pkg/server/http_handlers.go`, `bot2/src/bot/gym/stepped_env.py` |
| Add or change a SIEM event or a client limit | [backend/siem-and-limits.md](backend/siem-and-limits.md) | `backend/pkg/server/siem_events.go`, `client_limits.go` |
| Change the observation or the controls | [bot/actions-and-observation.md](bot/actions-and-observation.md) | `bot2/src/bot/observation/egocentric.py`, `bot2/src/bot/controls.py` |
| Change the reward, episode end or match formats | [bot/gym.md](bot/gym.md), [bot/termination.md](bot/termination.md) | `bot2/src/bot/gym/reward.py`, `self_landing.py`, `termination.py` |
| Change training, self-play or opponents | [bot/training.md](bot/training.md) | `bot2/src/bot/training/orchestrator.py`, `self_play.py` |
| Change the lineup trainer | [bot/lineups.md](bot/lineups.md) | `bot2/src/bot/training/lineups/` |
| Change evaluation, the champion gate or the pipeline | [bot/evaluation-and-champions.md](bot/evaluation-and-champions.md), [bot/champion-gate.md](bot/champion-gate.md) | `bot2/src/bot/training/policy_rollout.py`, `champion_gate.py`, `champion_pipeline.py`, `recipe.py` |
| See or change which inputs a model uses (the hiding test) | [bot/hiding-test.md](bot/hiding-test.md) | `bot2/src/bot/training/hiding_test.py`, `bot2/src/bot/observation/input_groups.py` |
| Change or add a network kind | [bot/training.md](bot/training.md#network-kinds-slot_networkpy) | `bot2/src/bot/slot_network.py`, `bot2/src/bot/config/ppo_config.py`, `bot2/src/bot/training/lineups/numpy_policy.py` |
| Change the balance evaluation | [bot/balance.md](bot/balance.md) | `bot2/src/bot/training/balance.py`, `bot2/config/balance.yaml` |
| Change the model registry | [bot/registry.md](bot/registry.md) | `bot2/src/bot/training/registry/` |
| Change training metrics or the dashboard | [bot/registry.md](bot/registry.md#metrics-logging-trainingmetrics), [bot/cli-and-config.md](bot/cli-and-config.md#dashboard-dashboard) | `bot2/src/bot/training/metrics/`, `bot2/src/bot/dashboard/` |
| Change the rule-based bot, bot2's game client or the Bot Service | [bot/bots-and-service.md](bot/bots-and-service.md) | `bot2/src/bot/bots/`, `bot2/src/bot/client/`, `bot2/src/bot/service/` |
| Add or change a CLI command | [bot/cli-and-config.md](bot/cli-and-config.md) | `bot2/src/bot/cli/` |
| Change how the client applies updates | [frontend/engine.md](frontend/engine.md) | `frontend/public/GameStateManager.js` |
| Change the client's input, gamepad or aiming | [frontend/engine.md](frontend/engine.md) | `frontend/public/GameModule.js`, `Gamepad.js`, `Aim.js` |
| Change the client's HTTP calls | [frontend/protocol.md](frontend/protocol.md) | `frontend/src/Api.js` |
| Change drawing, sprites, room themes or render order | [frontend/rendering.md](frontend/rendering.md) | `frontend/public/Sprites.js`, `BlockLayer.js`, `RoomThemes.js` |
| Change effects, the replay, the kill feed or sounds | [frontend/effects.md](frontend/effects.md) | `frontend/public/KillEffects.js`, `Replay.js`, `Sounds.js` |
| Change the lobby or the game page | [frontend/react-app.md](frontend/react-app.md) | `frontend/src/pages/` |
| Change the frontend build or its config | [frontend/build.md](frontend/build.md) | `frontend/package.json`, `frontend/craco.config.js` |

## Glossary

Each term links to the section that defines it.

- **Match**: rounds until one player, or one team, has won the set number of them; a **match
  room** plays them ([matches](backend/matches.md#matches)).
- **Free play**: a room with no rounds, where dead players respawn
  ([matches](backend/matches.md#matches)).
- **Round**: a fight in which a dead player stays dead ([matches](backend/matches.md#matches)).
- **Team**: one of the two sides of a match room with teams (created with them or switched to them
  by the game master) or of a stepped room created with teams
  ([matches](backend/matches.md#matches), [match settings](backend/match-settings.md)).
- **Enemy arrow**: an arrow shot by neither the player whose view it is nor a teammate of it; the
  bots' observation marks it and the rule-based bot dodges only it
  ([egocentric observation](bot/actions-and-observation.md#egocentric-observation-observationegocentricpy)).
- **Settings** and **optional features**: a room's choices, which the game master can change,
  and the features they can turn off ([matches](backend/matches.md#matches),
  [match settings](backend/match-settings.md)).
- **Game master**: the player or spectator of a room who may manage its bots, change its settings,
  pause a match at its end and move players between teams ([match settings](backend/match-settings.md#game-master)).
- **Spectator**: a person in a room without a player object, who watches; it joined as one or
  switched to it ([role switch](backend/rooms.md#role-switch)).
- **Role switch**: a person in a room changes between playing and spectating, on the same connection
  ([role switch](backend/rooms.md#role-switch)).
- **Item** and **kind**: an object a player takes by touching it, and what it does
  ([items](backend/items.md#item)).
- **Bot player**: a player that joined with `isBot: true` ([bot players](backend/bot-api.md#bot-players)).
- **Training room**: a room created with training options, which may run faster than real time
  ([training mode](backend/training-step.md#training-mode)).
- **Stepped room**: a training room with a manual clock that advances only through the training
  step API; a **step** applies inputs and runs a number of ticks
  ([stepped rooms](backend/training-step.md#stepped-rooms)).
- **Sim clock**: a room's source of "now" for the simulation
  ([physics](backend/physics.md#extrapolation)).
- **Owner** and **peer**: the backend pod that holds a room, and any pod of the same deployment
  ([several pods](backend/concurrency.md#several-pods)).
- **Room directory**: what a backend pod knows about which peer owns which rooms
  ([room directory](backend/concurrency.md#room-directory)). Not a map, which is a level.
- **SIEM event** and **client limit**: an OTLP log record about the game, and how often one
  client may do one thing ([SIEM events and client limits](backend/siem-and-limits.md)).
- **Learner**, **snapshot**, **generation** and **opponent pool**: the network being trained, a
  frozen copy of it in the registry, the registry's number for a model, and the models an
  episode's opponent is drawn from
  ([self-play](bot/training.md#self-play-trainingself_playpy)).
- **Curriculum** and **curriculum gate**: ordered training steps against opponents, and the win
  rate a step's model must reach before the next ([opponents](bot/training.md#opponents)). Not the
  champion gate, which a lineup spec's `gate` names.
- **Scenario** and **switch**: a map plus room settings that a training room draws, and one of its
  on/off settings ([stepped vector environment](bot/gym.md#stepped-vector-environment-gymstepped_envpy)).
- **Outcome** and **win rate**: how an episode ended for the agent, and wins over completed
  episodes ([termination](bot/termination.md#termination-gymterminationpy)).
- **Match format** and **kill-target match**: how a training room plays an episode (one life, last one
  standing or kill target), and a match in which players respawn and the first player to a set number
  of kills wins ([termination](bot/termination.md#termination-gymterminationpy)). Not a match's round
  wins, "first to N" in the live game.
- **Arrows-held reward** and **self-landing**: a reward for the change in the arrows a bot holds, and
  an ordinary arrow that comes to rest beside its shooter, which can cost a penalty
  ([reward function](bot/gym.md#reward-function-gymrewardpy)).
- **Slot network**: a policy network with one shared encoder per kind of observation slot (players,
  arrows, items) and a small convolution over the two map patches, chosen with `network.kind: slots`
  ([network kinds](bot/training.md#network-kinds-slot_networkpy)).
- **Seat**, **lineup** and **lineup spec**: one opponent player in a room, the seats of one
  worker's rooms, and the YAML file a lineup trainer run reads
  ([lineup trainer](bot/lineups.md#lineup-trainer-traininglineups)).
- **Lineage** and **challenger run**: the champions of one difficulty, and one lineup run that
  tries to produce the next champion ([champion pipeline](bot/evaluation-and-champions.md#champion-pipeline-trainingchampion_pipelinepy)).
- **Recipe** and **recipe version**: the settings that decide how a lineage's models are trained
  (network, PPO settings, schedules, rewards, opponent sampling, scenarios and their episodes, item
  and lava settings, decision steps and episode limit, but not the gate, seed, budget, room count,
  snapshot and checkpoint intervals, evaluation settings or notes), and the number the pipeline
  config gives them
  ([champion pipeline](bot/evaluation-and-champions.md#champion-pipeline-trainingchampion_pipelinepy)).
- **Champion**, **champion gate** and **cell**: a model the champion pipeline promoted, the cells
  a model must all pass to become the next champion, and one measured rate in it
  ([champion gate](bot/champion-gate.md#champion-gate-trainingchampion_gatepy)).
- **Difficulty**: `easy`, `medium` or `hard`. In the champion pipeline, the name of a decision
  interval ([champion gate](bot/champion-gate.md#champion-gate-trainingchampion_gatepy)); for
  a live bot, the level a game master picks ([Bot Service](bot/bots-and-service.md#bot-service-service)).
- **Difficulty map** and **difficulty mark**: which bot the Bot Service plays for each difficulty,
  and the end of such a bot's name, such as " (H)"
  ([Bot Service](bot/bots-and-service.md#bot-service-service)).
- **Pairing** and **balance evaluation**: two difficulties, the harder and the easier, whose
  champions play each other 1v1, and one run over the configured pairings with a verdict for each
  ([balance evaluation](bot/balance.md#balance-evaluation-trainingbalancepy)).
- **Hiding test** and **input group**: matches between a model and an unmodified copy of itself in
  which one input group of the model's observation is set to 0, and the named set of observation
  features that is hidden together ([hiding test](bot/hiding-test.md#hiding-test-traininghiding_testpy)).
- **Winning kill** and **replay**: the death that ends a round with a winner, and the last moments
  around it shown again ([replay](frontend/effects.md#replay-replayjs)).
