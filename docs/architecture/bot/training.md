# Training orchestration, self-play and opponents

> **Covers**: The training orchestrator and its configuration, network kinds, self-play and the
> opponent pool, opponents and curricula.
>
> **Code**: [`bot2/src/bot/training/`](../../../bot2/src/bot/training/),
> [`bot2/src/bot/gym/`](../../../bot2/src/bot/gym/)
>
> **Related**: [Gym environment and reward](gym.md), [Lineup trainer](lineups.md),
> [Model registry and metrics](registry.md), [Evaluation and champion
> pipeline](evaluation-and-champions.md), [CLI and configuration](cli-and-config.md)

## Training Orchestration (`training/`)

High-level training coordination and self-play.

### Main Orchestrator (`training/orchestrator.py`)

| Reference | Description |
|-----------|-------------|
| [orchestrator.py](../../../bot2/src/bot/training/orchestrator.py) | `TrainingOrchestrator` - Builds and trains the SB3 model |
| [orchestrator.py](../../../bot2/src/bot/training/orchestrator.py) | `_TrainingCallback` - SB3 callback feeding the orchestrator |
| [orchestrator.py](../../../bot2/src/bot/training/orchestrator.py) | `EnvSpec`, `EnvFactory`, `stepped_env_factory` - How the environments are built |
| [orchestrator.py](../../../bot2/src/bot/training/orchestrator.py) | `load_checkpoint()` - Resume from an SB3 archive |
| [policy_rollout.py](../../../bot2/src/bot/training/policy_rollout.py) | `run_policy_episodes()` - Play whole episodes with a policy; `wilson_interval()` |

**Key methods:** `setup()`, `train()`, `load_checkpoint()`, `register_callback()`,
`register_step_callback()`, `stop()`, `cleanup()`

`setup()` builds the training environment through the env factory (the stepped environment by
default), an SB3 `PPO("MlpPolicy", env, seed=config.seed, **config.ppo_config.to_sb3_kwargs())`, the
metrics logger and the registry. `train()` is a coroutine, so its CLI callers await it, but it runs
`PPO.learn` synchronously: training blocks the event loop until it ends, and nothing else runs on
that loop. Logging, checkpoints and evaluation run as an SB3 callback:

- **Episodes**: each completed episode's `infos[i]["episode"]` (return, length, kills, deaths,
  outcome, cause, trade, catches, shots, dashes, arrow and item pickups) is logged once to
  `MetricsLogger` as `EpisodeMetrics`, with `win` true for a `win` outcome and one of
  `win_by_arrow`, `win_by_stomp`, `loss_by_arrow`, `loss_by_stomp` and `loss_by_other` true unless
  it was a draw or a free-for-all won without a kill. Nothing is written per env step.
- **Updates**: PPO's update metrics (policy loss, value loss, entropy, approximate KL, clip
  fraction, learning rate) are read from SB3's logger once per update and logged as
  `TrainingStepMetrics`.
- **Progress**: every `log_interval` steps, a log line, a `progress` callback event, and the
  `perf/fps`, `rollout/win_rate` and `rollout/draw_rate` scalars. The rates cover the last 100
  completed episodes (`ROLLING_OUTCOME_WINDOW`); before any episode completes they are absent
  (`None` in the event, not written), not 0. The two rates are logged at the env step, like
  `eval/*`; `perf/fps` is logged at the update count.
- **Checkpoints**: every `checkpoint_interval` steps, `PPO.save` writes `checkpoint_<steps>.zip` in
  `checkpoint_dir`, renamed into place once whole. Relative metrics directories are inside it too.
- **Evaluation**: every `eval_interval` steps, `eval_episodes` (default 100) one-life episodes
  against the configured stage or `opponent_model_id`'s model, or against `rule_based` when training
  on `rule_based_varied` or by self-play, sampling actions from the policy (`deterministic=False`)
  as in training. Each evaluation builds its own environment (`min(num_envs, eval_episodes)` rooms,
  seeded from `seed + 1`) and closes it, so the training rooms are neither stepped nor reset. The
  episodes are shared evenly between the evaluation rooms, each room counting its first ones to end,
  so short episodes do not crowd out draws. It reports wins, losses, draws, the win rate and its 95%
  Wilson interval (`wilson_interval()` in `policy_rollout.py`), and the play counts (see
  [Evaluation](evaluation-and-champions.md#evaluation-trainingpolicy_rolloutpy)) in an `evaluation`
  callback event, a log line and one `eval/*` record in the metrics files at the step it measured.

**Starting weights.** A new run's learner is a new network or, with `init_model_id`, a copy of a
registry model's weights, whatever the opponent. Only the weights are copied: the optimiser and the
step count start afresh. `train()` loads them before the first rollout, and fails, naming the model,
if the registry does not hold it or if its network differs from `ppo_config.network`. A resumed run
keeps its checkpoint's weights and never loads that model again, so it may have been deleted since.

`bot train resume` loads a checkpoint with `PPO.load` and continues to `total_timesteps` with the
step count preserved. `--opponent`, `--timesteps` and `--server`, and with `--checkpoint` only,
`--config`, `--registry` and `--checkpoint-dir`, change what it continues with, such as
moving a stationary-stage model on to `rule_based`. `--run-id` continues the run in its own recorded
checkpoint directory and registry; `--checkpoint` starts a new [run](cli-and-config.md#cli-cli),
with a run directory of its own. The seed is the configuration's (random if unset), not the
checkpoint's, for the rooms, the opponent and PPO. The checkpoint's PPO hyperparameters are kept,
apart from the device: when a `--config` file's `ppo_config` differs, the CLI warns and lists the
fields, and the registered metadata records the values the model trained with. A checkpoint already
at `total_timesteps` has nothing to train and is refused, except on a plain `--run-id` resume, which
evaluates and registers a run whose final evaluation failed. A resumed run records its new
checkpoints, so it can be resumed again. A run or curriculum recorded with the settings of the removed
`arrow_pickup_reward` resumes without them if that reward was 0 (`OrchestratorConfig.from_record`), and
is refused, saying why, if it was not. A file that is not an SB3 archive (such as a checkpoint
written by the in-repo PPO this replaced) is refused with an error saying it predates the SB3
format. When training stops on an error, an environment error included, the orchestrator saves a
checkpoint, logs the error once and re-raises it, and the CLI exits non-zero. **Only a run that
reaches its total steps registers its model at the end**: one stopped earlier (`stop()`) saves a
checkpoint and registers nothing, and can be resumed to its total, and a `KeyboardInterrupt` ends
training at once with neither. At its total the model is evaluated and registered as an SB3 model,
whose generation the run's record then names, except in self-play, which registers only snapshots
(see [Self-Play](#self-play-trainingself_playpy)). The registered model's `TrainingMetrics.win_rate` is the final
evaluation's, `total_episodes` counts the training episodes completed, and
`ModelMetadata.evaluations` holds the final evaluation (the opponent evaluated against, episodes,
wins, losses, draws, win rate, interval and play counts). Its `hyperparameters` hold PPO's and, under
`reward`, the settings of the rooms' `RewardConfig`.

### Configuration (`training/orchestrator_config.py`)

| Reference | Description |
|-----------|-------------|
| [orchestrator_config.py](../../../bot2/src/bot/training/orchestrator_config.py) | `MetricsLoggerConfig` |
| [orchestrator_config.py](../../../bot2/src/bot/training/orchestrator_config.py) | `OrchestratorConfig` - Full training config |
| [orchestrator_config.py](../../../bot2/src/bot/training/orchestrator_config.py) | `TrainingGameConfig` - The training rooms' settings (`game_config`) |

`ticks_per_step` (default 4) sets the environment's server step length. `decision_steps` (default 1)
is how many server steps each decision of the learner spans (see [Decision
steps](gym.md#stepped-vector-environment-gymstepped_envpy)); a value below 1, or a
`ticks_per_step × decision_steps` above 50 (1 s), is refused naming `decision_steps`. Training and
every evaluation the run records step at it, and the run's models record
`ticks_per_step × decision_steps` (`OrchestratorConfig.decision_ticks`) as `decision_ticks`. Every
step count of a run counts decisions: `total_timesteps`, `ppo_config.core.n_steps`, and the
checkpoint, evaluation, log and snapshot intervals. So at `decision_steps: 3` the same settings
cover three times the sim time and send three times the requests, and `gamma` discounts per
decision; no default changes with it. The episode's time limit is
`game_config.max_game_duration_sec` of sim time (`max_episode_steps`, 750 server steps with the
defaults, at any `decision_steps`); the stepped environment also reads `game_config`'s room settings
(see [Room settings](gym.md#stepped-vector-environment-gymstepped_envpy): `map_type` or `map_types`,
`item_drops`, `item_kinds`, `item_drop_interval_sec`, `sudden_death`, `lava_delay_sec`,
`disabled_features`; refused naming the field when they break a rule), for training and every
evaluation, and `disable_respawn_timer`. `to_dict` leaves the room settings at their defaults out. A
config that sets `tick_multiplier` or `max_kills` (not fields of `TrainingGameConfig`) is
rejected. `opponent` is the stage trained against (`stationary`, `rule_based` or
`rule_based_varied`) or `self_play`; see Opponents for the stage each is evaluated against.
`opponent_model_id` names one registry model to train against instead, and cannot be combined with
`self_play`. `checkpoint_dir` is unset by default: the CLI then keeps checkpoints in the run
directory, and an orchestrator built without the CLI uses `./checkpoints`
(`resolved_checkpoint_dir`). `init_model_id` names the registry model whose weights a new run starts
from, with any opponent (unset: a new network; see [Main
Orchestrator](#main-orchestrator-trainingorchestratorpy)). `snapshot_interval` (default 500,000) and
`opponent_sampling` (`latest` 0.5, `earlier` 0.3, `rule_based` 0.2, which must sum to 1) apply to
self-play.

### Network kinds (`slot_network.py`)

| Reference | Description |
|-----------|-------------|
| [ppo_config.py](../../../bot2/src/bot/config/ppo_config.py) | `NetworkConfig` - `kind`, `hidden_sizes`, `activation` |
| [slot_network.py](../../../bot2/src/bot/slot_network.py) | `SlotExtractor` - The slot network's encoders, an SB3 features extractor |
| [numpy_policy.py](../../../bot2/src/bot/training/lineups/numpy_policy.py) | `NumpyPolicy` - Both kinds in numpy, for [lineup workers](lineups.md#lineup-trainer-traininglineups) |

`network.kind` says what the actor and the critic, which share no weights, are made of:

- **`mlp`** (the default, and what a config or model without a `kind` is): the hidden layers of
  `hidden_sizes` read the whole observation.
- **`slots`**, the **slot network**: the hidden layers read the output of encoders. Each slot goes
  through its kind's encoder (players, arrows, items; two ReLU layers of 64), whose output is
  multiplied by the slot's `present`, so an empty slot adds nothing. The three players' encodings are
  kept in order, the two nearest arrows' too, and all eight arrows' are summed, as are the items'.
  The two map patches go through 3 × 3 convolutions of 16 and 32 channels without padding, the second
  with stride 2, then a layer of 128. The own features join them unencoded. The activation is ReLU
  throughout: any other, the default `tanh` included, is refused.

`SlotExtractor` is built for the observation of `EgocentricObservationConfig()` and splits it with
its `sections()`. A model saved with it needs the module to load
([model formats](registry.md#model-registry-trainingregistry)), and `numpy_policy.py` repeats its
forward pass, so the two change together.

`config/mechanics.yaml` trains a `slots` network of 256 × 2 with relu, the kind that did best against
the rule-based bot in the comparison below. `config/pipeline.yaml` trains an `mlp` of 256 × 2 with
tanh, because no candidate met the rule for replacing it: win more
one-life matches than it loses in every pairing of its models with the 256 × 2 ones, after equal
runs of `config/network_base.yaml` (three seeds a network, 20 million decisions each). Slots was
ahead in 5 of the 9 pairings (50.3% of the decisive matches) and 512 × 2 with tanh in 6 (50.8%).
Both did better in matches to 5 kills, about 55%, and slots did best against the rule-based bot. By
the same rule, a `gamma` of 0.998 (ahead in 7 of 9) and a learning rate starting at 1.5e-4 (ahead in
none) did not replace the 0.995 and 3e-4 of that spec (`mechanics.yaml` uses 0.998, as it decides three
times as often). The results, training
curves and six of the models are in
[`bot2/reference/network_comparison/`](../../../bot2/reference/network_comparison/README.md), to
measure new runs against.

### Self-Play (`training/self_play.py`)

| Reference | Description |
|-----------|-------------|
| [self_play.py](../../../bot2/src/bot/training/self_play.py) | `SelfPlayTrainer` - The orchestrator for `opponent: self_play` |
| [opponent_pool.py](../../../bot2/src/bot/training/opponent_pool.py) | `OpponentPool` - Draws each episode's opponent; `FrozenPolicies` - Loads the models' policies |

- **Learner**: the one network being trained. A self-play run owns one SB3 `PPO` for its whole
  length; it is never re-initialised between generations.
- **Snapshot**: a frozen copy of the learner's weights, registered in the model registry.
- **Generation**: the registry's number for a model, assigned in order of registration. It is not a
  separate training run.
- **Opponent pool**: every model in the run's registry, plus the rule-based bot. An episode's
  opponent is drawn from it.

**Snapshots.** The learner's weights change only at update boundaries, so a snapshot is taken at the
first update boundary at or after each multiple of `snapshot_interval` env steps. Every snapshot is
registered, whatever its strength. Before it is registered it plays `eval_episodes` episodes against
`rule_based`, and as many against the pool's latest model if there is one. Both results go in the
metadata's `evaluations` (the second under that model's ID) and in the metrics files, as
`snapshot/vs_rule_based/*` and `snapshot/vs_previous/*`. `TrainingMetrics`, K/D ratio included,
comes from the `rule_based` evaluation, so it compares across generations. `opponent_model_id`
records the pool's latest model when the snapshot was taken.

**The pool is the registry.** It holds every SB3 model whose observation size and `action_dims`
match the learner's, and whose `decision_ticks` is a multiple of the run's `ticks_per_step`, so that
it can play at its own interval; a model left out is logged once. Each drawn model plays at its own
interval (see [Model opponent](#opponents)); a snapshot plays at the run's,
`ticks_per_step × decision_steps`. Nothing else records membership, so a self-play run needs a
registry directory of its own: unrelated models of the same architecture would be drawn too. At the
start of an env's episode its opponent is the latest model with probability 0.5, a uniformly random
earlier model with 0.3, and the rule-based bot, with settings drawn as in the varied stage, with 0.2
(`opponent_sampling`). With an empty pool it is always the rule-based bot, and with one model the
earlier share goes to that model. A draw depends only on the seed, the env index, the episode number
and the pool. If the pool's models were trained at different commits, the run warns once at startup
and names them: the game's physics may have changed between them without changing the observation
size. None is refused, and a model whose commit is unknown does not count as different. Only the
models already registered are compared, not the commit the run trains at, which the run logs at
startup.

**Starting and resuming.** `init_model_id` gives the learner a registry model's weights, as in any
run; that model is in the pool like any other. `bot train resume` restores the learner, its
optimiser and the step count from the SB3 checkpoint, and the pool from the registry. If the last
snapshot due by the checkpoint's step is not in the registry, because its evaluation failed or the
run stopped within a rollout, it is taken before training continues. A registry model counts as that
snapshot if its step count is between the multiple it was due at and the checkpoint's, and it was
registered after the starting model. The models before it are from other runs, such as a
curriculum's earlier steps, whose step counts also start at 0. If the run has no starting model, or
it has been deleted, every model in the registry is looked at. `--run-id` keeps the run's registry
and checkpoint directory; `--checkpoint` uses the config's `registry_path` and `checkpoint_dir`
unless `--registry` and `--checkpoint-dir` name others, and the defaults (`./model_registry`, the
new run's directory) when neither does. Starting or resuming fails if any registry entry's model
file is missing, naming the model.

**The end of a run.** Nothing but snapshots is registered. A run that ends or is stopped saves a
checkpoint, which holds the steps since the last snapshot, and a run stopped with steps or a
snapshot left can be resumed by its run ID. The run record's generation is the last one the run
registered, shown as `-` before the first.

Every snapshot stays in the registry and, once drawn, in memory on the training device: two per
million steps at the default interval.

## Opponents

| Reference | Description |
|-----------|-------------|
| [opponents.py](../../../bot2/src/bot/gym/opponents.py) | `Opponent` Protocol; `DeathListener` Protocol, an opponent told which of its players died in a step ([why](termination.md#termination-gymterminationpy)); `unknown_opponent_message()` |
| [opponents.py](../../../bot2/src/bot/gym/opponents.py) | `StationaryOpponent`, `stationary_opponent` |
| [opponents.py](../../../bot2/src/bot/gym/opponents.py) | `RuleBasedOpponent` - One `RuleBasedBot` per env |
| [opponents.py](../../../bot2/src/bot/gym/opponents.py) | `VariedRuleBasedOpponent` - The same, with settings drawn per episode |
| [opponents.py](../../../bot2/src/bot/gym/opponents.py) | `make_opponent(stage, seed)` |
| [opponents.py](../../../bot2/src/bot/gym/opponents.py) | `evaluation_stage(opponent)` - The stage a training run is evaluated against |
| [model_opponent.py](../../../bot2/src/bot/gym/model_opponent.py) | `ModelOpponent` - Registry models as the opponent, one per episode |

The opponent is passed to `SteppedVecEnv`. It is a callable from the batch of game states, each
room's opponent player ID and each room's sim time (ms) to one list of events per room, and it has
`reset(env_indices)`, which the environment calls for the envs whose episode ended (and for every
env on `reset()`). Its events go in the same step request as the agent's, so the environment still
makes one request per server step. It is called on every server step, also between the agent's
decisions.

A **stage** is the opponent the agent currently trains against, chosen with
`OrchestratorConfig.opponent` (and `--opponent` on `bot train start`, `bot train resume` and
`bot model evaluate`):

- `stationary` (default): sends nothing; the opponent stands where it spawns.
- `rule_based`: `RuleBasedOpponent` runs one `RuleBasedBot` per env, with the reference config,
  decides at the room's sim time (`RuleBasedBot.decide(now_sec)`), and forwards the bot's events
  unfiltered, as the live runner does. An env's bot is replaced when its episode ends.
- `rule_based_varied`, the **varied stage**: the rule-based bot with its three settings drawn per
  episode (`VariedRuleBasedOpponent`), so that an agent cannot learn one bot's habits. It always
  dodges. Each setting is uniform over its range, a constant in `opponents.py`:

  | Setting | Range |
  |---|---|
  | `min_charge_sec` (minimum charge) | 0.1 to 0.8 |
  | `aim_error_deg` (aim error) | 0 to 12 |
  | `standoff_px` (standoff) | 60 to 280, inside the 400 px a full-charge arrow covers level in the bot's 0.5 s flight limit |

  An episode's settings and its bot's aim error come from a generator seeded with `make_opponent`'s
  seed, the env index and the episode number, so they do not depend on the order in which envs end.
  The orchestrator and `bot model evaluate` pass the seed they give the environment; without one the
  draws are random. A resumed run counts episodes from 0 again, so with the same configured seed it
  meets its first bots again, as it does its first room seeds.

A run trained on the varied stage or by self-play is evaluated against `rule_based`
(`evaluation_stage()`), because a win rate against drawn opponents would move with the draws. The
other stages are evaluated against themselves.

Win rates against `rule_based` recorded before the bot aimed ballistically and wrapped around edges
(#168) cannot be compared with later ones: the earlier bot never killed a player who stood still on
the default map. Neither can win rates recorded before the 0.8 s full charge and the 15 to 40 m/s
launch speed (#262), or before the bot dodged arrows (#225), nor, on the default map, any recorded
while its floor spanned the bottom of the room with a spawn location at each end. Nothing in the
metadata marks these. Models trained before #225 no longer load, since their observation size and
action dims differ.

A single run keeps its opponent: the stage is switched by config, not by progress. A curriculum
advances by itself:

- **Curriculum**: an ordered list of curriculum steps, trained one after another, each starting from
  the last one's model.
- **Curriculum step**: one entry of it: an opponent (a stage or `self_play`), a number of
  environment steps, and optionally a gate. It is trained as one ordinary
  [run](cli-and-config.md#cli-cli).
- **Gate**: the lowest win rate a step's model must be shown to reach before the next step starts.
  It is compared with the lower bound of the 95% Wilson interval in the first evaluation of the
  model, so with 100 evaluation episodes a gate of 0.8 takes 88 wins.

`train curriculum` trains one from a file; see [Curricula](cli-and-config.md#cli-cli).

**Model opponent.** `ModelOpponent` plays the opponent player with frozen policies from the
registry. Each env's episode has one model, chosen when the episode starts, or the rule-based bot.
Each model plays at its own decision interval, its metadata's `decision_ticks`
(`FrozenPolicies.decision_ticks`): it decides for a room when the sim time since the room's episode
began is a multiple of 20 × `decision_ticks` ms, and sends nothing for that room otherwise. A
12-tick model in rooms of 4 ticks per step decides on server steps 1, 4, 7 and so on of each
episode. The rule-based bot decides every server step. On a step where models decide it:

1. builds the opponent player's observation for each env a model decides in, with the builder the
   agent uses, so the model sees the game from its own player's side;
2. runs one batched forward pass per distinct model, with `predict(deterministic=False)`;
3. turns the sampled controls into events through the control mapping.

Its policies are loaded once (`FrozenPolicies`), kept on the training device, and take no part in
the PPO update. A model whose `decision_ticks` is not a multiple of the rooms' `ticks_per_step`
cannot play at its own interval there: one named as a fixed opponent (`opponent_model_id`, a lineup
seat or extra evaluation, `bot model evaluate --opponent`) is refused at setup, before any room is
made, with a message naming the model and both values (`DecisionIntervalError` from
`fixed_model_opponent`, `LineupSpecError` from `check_spec`), and `OpponentPool` leaves such a model
out, with one log line per model. Two settings use it: `opponent_model_id` plays one registry model
in every episode, in place of the stage, and the run is evaluated against that model;
`opponent: self_play` draws from the opponent pool (see
[Self-Play](#self-play-trainingself_playpy)).

---
