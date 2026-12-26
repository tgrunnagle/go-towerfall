# bot2 overview, directory tree and data flow

> **Covers**: What `bot2/` does, its source tree, the learner, the data flow of training, key
> defaults, patterns, dependencies and extension points.
>
> **Code**: [`bot2/`](../../../bot2/)
>
> **Related**: [Gym environment and reward](gym.md), [Training orchestration, self-play
> and opponents](training.md), [Lineup trainer](lineups.md), [Architecture index](../README.md)

Python-based reinforcement learning framework for training TowerFall bots using PPO (Proximal Policy
Optimization).

## Project Summary

This module provides infrastructure for training neural network agents to play TowerFall via the
game server API. It trains Stable-Baselines3's PPO on a stepped vector environment, in which the
server's training rooms advance only when stepped, and includes metrics logging and model
versioning.

**Key capabilities:**
- PPO training with Stable-Baselines3, configured from `PPOConfig`
- A stepped vector environment: one HTTP request steps every room of the environment
- Self-play: one learner trained against a pool of its own snapshots
- The lineup trainer: one learner trained on many lineups of 1v1, free-for-all and 2v2 team rooms at
  once, in worker processes, from a spec file
- Model registry with versioning and metadata tracking
- TensorBoard integration and dashboard visualization

## Directory Structure

```
bot2/src/bot/
├── atomic_file.py          # Whole-file replace and read, for files processes share
├── controls.py             # Controls and the control mapping (training and live bots)
├── slot_network.py         # SlotExtractor: the encoders of the slot network
├── geometry.py             # Displacement in a room whose edges wrap (bots and observation)
├── teams.py                # Teammates and enemy arrows (bots and observation)
├── bots/                   # Bot implementations (rule-based, trained)
├── cli/                    # Typer CLI
│   ├── commands/           # The commands: train, curriculum, model, config
│   └── utils/              # Output and progress helpers of the commands
├── client/                 # Game server communication (HTTP/WebSocket)
├── config/                 # Configuration models (Pydantic/YAML)
├── dashboard/              # Training metrics visualization
├── gym/                    # Stepped vector environment, opponents, reward, termination
│   └── model_opponent.py   # ModelOpponent: a registry model as the opponent
├── models/                 # Pydantic data models for game state
│   ├── base.py             # Point and BaseObjectState, the base of the object models
│   ├── room_settings.py    # RoomSettings: the maps and settings a run's rooms are created with
│   └── scenarios.py        # MAP_TYPES, ScenarioSpec, ScenarioDeck: the scenarios rooms switch between
├── observation/            # State-to-observation conversion
│   ├── egocentric.py       # EgocentricObservationBuilder: the observation
│   ├── input_groups.py     # The groups of inputs the hiding test hides
│   ├── map_encoder.py      # MapEncoder: blocks to an occupancy grid
│   └── normalizer.py       # NormalizationConstants: the observation's scales
├── service/                # The Bot Service: live bots, over an HTTP API
└── training/               # Orchestration, metrics, model registry
    ├── orchestrator.py     # TrainingOrchestrator: one learner against one opponent
    ├── orchestrator_config.py # OrchestratorConfig and TrainingGameConfig: a run's settings and its rooms' settings
    ├── self_play.py        # SelfPlayTrainer: training against the learner's own snapshots
    ├── opponent_pool.py    # OpponentPool: the snapshots self-play draws from
    ├── policy_rollout.py   # run_policy_episodes: evaluation episodes, win rates
    ├── champion_gate.py    # ChampionGate: the gate a champion must pass
    ├── champion_pipeline.py # ChampionPipeline: lineages of champions
    ├── recipe.py           # The settings that train a lineage's models, and their fingerprint
    ├── hiding_test.py      # HidingTest: which inputs a model uses
    ├── balance.py          # BalanceEvaluation: the difficulties' champions against each other
    ├── lineups/            # The lineup trainer: lineup specs, worker processes, snapshots
    ├── metrics/            # Logging infrastructure
    └── registry/           # Model persistence and versioning

bot2/models/                # The shipped models (one per difficulty) and the difficulty map
bot2/scripts/
├── coverage_table.py       # Per-package Markdown table from a coverage.py JSON report (task bot2:test:unit:cover)
├── train_lineups.py        # Runs a lineup spec (bot.training.lineups); parses arguments only
├── train_pipeline.py       # Runs the champion pipeline (bot.training.champion_pipeline); parses arguments only
└── train_free_for_all.py   # How ppo_gen_002 and 003 were made (models that predate the current observation)
```

## Learner (Stable-Baselines3)

Training uses Stable-Baselines3's `PPO` with `MlpPolicy`: separate policy and value networks, which
read the egocentric observation directly (`mlp`) or through encoders of its slots (`slots`, see
[network kinds](training.md#network-kinds-slot_networkpy)), a `MultiDiscrete` action distribution
over the controls, GAE with time-limit bootstrapping (from `infos[i]["TimeLimit.truncated"]` and
`terminal_observation`), and clipped policy updates. `PPOConfig` (see
[Configuration](cli-and-config.md#configuration-config)) supplies every hyperparameter. Two
slow-marked tests in [test_sb3_learning.py](../../../bot2/tests/unit/test_sb3_learning.py) fail
unless it learns (`task bot2:test:unit:slow`). The PPO algorithm is Stable-Baselines3's; of the
networks, only the slot encoders (`slot_network.py`) are in this repository.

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
train_pipeline.py pipeline.yaml --difficulty <d> --url <its own server> --out <dir>
    (one process per difficulty; several may share <dir> at once)
    ↓
load_pipeline_config() → every difficulty's specs built and validated
<d> not listed, <dir>/pipeline.json or <dir>/STOP there → exit 2
    ↓
hold <dir>/<d>/pipeline.lock
the config's recipe or network does not fit the lineage's (see Champion Pipeline) → exit 2
    ↓
until the lineage ends:
    <dir>/<d>/challenger-<k>/: registry/ ← copy_model(the lineage's champions)
                               spec.yaml ← the template, lineups, gate, recipe
    LineupTrainer.run() (new network for k = 0, else from champion k-1)
        passed → register_copy() into <dir>/champions/ (shared, under its lock)
                 with difficulty and champion k
        budget spent → lineage ends: failed (k = 0) or plateau
        <dir>/<d>/STOP or Ctrl+C → exit 3; --resume continues the run from its
                 newest checkpoint
    k = champions_per_lineage → lineage complete
    ↓
<dir>/<d>/lineage.json after every change; exit 0 if the lineage has champion 0, else 1
```

---

## Key Defaults

| Parameter | Value | Location |
|-----------|-------|----------|
| Tick rate | 50 Hz | [constants.py](../../../bot2/src/bot/models/constants.py) |
| Observation size | 581 dims, derived from `EgocentricObservationConfig` | [egocentric.py](../../../bot2/src/bot/observation/egocentric.py) |
| Action space | `MultiDiscrete([3, 2, 2, 2, 3, 16])` | [controls.py](../../../bot2/src/bot/controls.py) |
| Room size | 800×600 px on every shipped map (40×30 cells of 20 px), read from the game state's canvas size; the 800×800 of `ROOM_SIZE_PIXELS_X/Y` only mirrors the server's click and arrow bound | [Maps](../backend/maps.md), [constants.py](../../../bot2/src/bot/models/constants.py) |
| Ticks per step | 4 (80 ms of sim time) | [constants.py](../../../bot2/src/bot/models/constants.py) |
| Decision steps | 1 (the learner decides every server step); `ticks_per_step × decision_steps` at most 50 (1 s) | [orchestrator_config.py](../../../bot2/src/bot/training/orchestrator_config.py), [spec.py](../../../bot2/src/bot/training/lineups/spec.py) |
| Live decision interval | The model's `20 × decision_ticks` ms of wall time, one decision of its training (`ticks_per_step × decision_steps` ticks); 80 ms for models whose metadata predates `decision_ticks` | [bot_manager.py](../../../bot2/src/bot/service/bot_manager.py), [model_metadata.py](../../../bot2/src/bot/training/registry/model_metadata.py) |
| Episode limit | `max_game_duration_sec` 60 s of sim time, a field of `TrainingGameConfig` (`OrchestratorConfig.game_config`): 750 server steps, at any `decision_steps` | [orchestrator_config.py](../../../bot2/src/bot/training/orchestrator_config.py) |
| PPO steps/rollout (per env) | 2048 | [ppo_config.py](../../../bot2/src/bot/config/ppo_config.py) |
| PPO epochs | 10 | [ppo_config.py](../../../bot2/src/bot/config/ppo_config.py) |
| Learning rate | 3e-4 | [ppo_config.py](../../../bot2/src/bot/config/ppo_config.py) |
| Discount (γ) | 0.99 | [ppo_config.py](../../../bot2/src/bot/config/ppo_config.py) |
| GAE lambda | 0.95 | [ppo_config.py](../../../bot2/src/bot/config/ppo_config.py) |
| Clip range (ε) | 0.2 | [ppo_config.py](../../../bot2/src/bot/config/ppo_config.py) |
| Num environments | 4 | [orchestrator_config.py](../../../bot2/src/bot/training/orchestrator_config.py) |
| Episode termination (training and evaluation) | One life in 1v1 (first death on either side); last one standing in free-for-alls; a lineup, a gate cell or a hiding test can play to a [kill target](termination.md#termination-gymterminationpy) | [termination.py](../../../bot2/src/bot/gym/termination.py) |
| Room settings | The `default` map, no item drops, no sudden death, every hazard on; room i plays `map_types[i % len(map_types)]` | [room_settings.py](../../../bot2/src/bot/models/room_settings.py) |
| Scenarios | Every map, every switch `either`; a room takes a new card every `scenario_episodes` 20 of its episodes | [scenarios.py](../../../bot2/src/bot/models/scenarios.py) |
| Self-play snapshot interval | 500,000 env steps | [orchestrator_config.py](../../../bot2/src/bot/training/orchestrator_config.py) |
| Self-play opponents | latest 50%, earlier 30%, rule-based 20% | [orchestrator_config.py](../../../bot2/src/bot/training/orchestrator_config.py) |
| Opponent stage | `stationary` | [orchestrator_config.py](../../../bot2/src/bot/training/orchestrator_config.py) |
| Evaluation episodes | 100 | [orchestrator_config.py](../../../bot2/src/bot/training/orchestrator_config.py) |
| Lineup spec network | None: the starting model's; without `init_model_id`, `network` is required (`NetworkConfig`, default a 64 × 64 tanh `mlp`) | [spec.py](../../../bot2/src/bot/training/lineups/spec.py) |
| Lineup spec gate | None: snapshots are evaluated, not gated | [spec.py](../../../bot2/src/bot/training/lineups/spec.py) |
| Pipeline difficulties | easy 6 decision steps (480 ms), medium 3 (240 ms), hard 1 (80 ms); one per run. `mechanics.yaml` has hard alone, at 3 | [pipeline.yaml](../../../bot2/config/pipeline.yaml), [mechanics.yaml](../../../bot2/config/mechanics.yaml) |
| Champions per lineage | 5 | [champion_pipeline.py](../../../bot2/src/bot/training/champion_pipeline.py) |
| Challenger budget | 30,000,000 decisions past the run's starting model, where its schedules end | [champion_pipeline.py](../../../bot2/src/bot/training/champion_pipeline.py) |
| Balance targets | medium-easy 0.75, hard-medium 0.75, hard-easy 0.90, each ± 0.05; 3,584 episodes per pairing, half from each side (`bot model balance`) | [balance.py](../../../bot2/src/bot/training/balance.py), [balance.yaml](../../../bot2/config/balance.yaml) |

---

## Key Patterns

1. **Pydantic v2**: `model_config = ConfigDict(...)`, `Field(alias="...")`, `model_validate()`
2. **Async/await**: Game client and bot service I/O is async, with `async with` context managers;
   the stepped environment is synchronous
3. **Protocols and ABCs**: `Opponent`, `RewardFunction` and `Policy` are Protocols, for duck typing;
   `MetricsWriter` is an abstract base class that writers subclass
4. **Immutable value objects**: frozen dataclasses (`Controls`, `EgocentricObservationConfig`,
   `RuleBasedBotConfig`) and frozen Pydantic models (`RoomSettings`, `ScenarioSpec`, `PPOConfig`)
5. **Factory functions**: `stepped_env_factory()` (the orchestrator's `EnvFactory`), config
   `from_yaml()` methods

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

`uv sync` installs `training` and `dev` by default. The Bot Service's image has neither, so code
that the service imports must not need them: `bot.training` imports nothing itself, so that
`bot.training.registry` can be imported alone. `TestServiceWithoutTraining` runs the service with
these packages blocked.

**Two builds of torch.** `uv.lock` holds the same version of torch as a CUDA build, which the
`training` group selects on Linux and Windows, and as a CPU build, which the `cpu` group selects.
The two groups exclude each other. The image is installed with
`uv sync --no-default-groups --group cpu`. The lock file also has the build on PyPI, which the
`training` group selects on macOS (the Apple Silicon build: PyTorch has no CUDA build for macOS and
no build for Intel Macs), and which an install with neither group gets. The exact version in
`pyproject.toml` keeps the builds the same, so both indexes must have a version before it can be
raised.

---

## Extension Points

| To add... | Implement/Modify |
|-----------|------------------|
| New reward function | Implement `RewardFunction` Protocol in [gym/reward.py](../../../bot2/src/bot/gym/reward.py) |
| New opponent type | Implement the `Opponent` Protocol in [gym/opponents.py](../../../bot2/src/bot/gym/opponents.py) and pass it to `SteppedVecEnv` |
| New observation features | Add a name to a feature list and its value in `EgocentricObservationBuilder` in [observation/egocentric.py](../../../bot2/src/bot/observation/egocentric.py), and place it in an [input group](hiding-test.md) or `ALWAYS_VISIBLE` in [observation/input_groups.py](../../../bot2/src/bot/observation/input_groups.py) |
| New termination condition | Modify `TerminationTracker` in [gym/termination.py](../../../bot2/src/bot/gym/termination.py) |
| New metrics writer | Subclass the `MetricsWriter` ABC in [training/metrics/writers/](../../../bot2/src/bot/training/metrics/writers/) |
| New CLI command | Add to appropriate module in [cli/commands/](../../../bot2/src/bot/cli/commands/) |
