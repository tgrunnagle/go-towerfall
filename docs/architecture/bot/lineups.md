# Lineup trainer

> **Covers**: Lineups, seats, lineup specs, workers, snapshots, a spec's champion gate, and stopping
> and resuming a lineup run.
>
> **Code**: [`bot2/src/bot/training/lineups/`](../../../bot2/src/bot/training/lineups/),
> [`bot2/scripts/`](../../../bot2/scripts/)
>
> **Related**: [Training orchestration, self-play and opponents](training.md), [Champion
> gate](champion-gate.md), [Evaluation and champion pipeline](evaluation-and-champions.md), [Model registry and
> metrics](registry.md)

## Lineup Trainer (`training/lineups/`)

| Reference | Description |
|-----------|-------------|
| [spec.py](../../../bot2/src/bot/training/lineups/spec.py) | `LineupSpec`, `load_spec()`, `check_spec()` - The lineup spec and its checks |
| [seats.py](../../../bot2/src/bot/training/lineups/seats.py) | `SeatChooser` - Who plays a seat in each episode |
| [numpy_policy.py](../../../bot2/src/bot/training/lineups/numpy_policy.py) | `NumpyPolicy`, `export_weights()` - Frozen policies in numpy |
| [worker.py](../../../bot2/src/bot/training/lineups/worker.py) | `run_worker()` - A worker process, stepping one lineup's rooms |
| [vec_env.py](../../../bot2/src/bot/training/lineups/vec_env.py) | `LineupVecEnv` - The parent's `VecEnv` over the workers |
| [trainer.py](../../../bot2/src/bot/training/lineups/trainer.py) | `LineupTrainer` - Learner, snapshots, checkpoints and resume |
| [imitation.py](../../../bot2/src/bot/training/imitation.py) | `ImitationPPO`, `imitation_loss()` - PPO that first copies the rule-based bot |
| [imitation_labels.py](../../../bot2/src/bot/training/imitation_labels.py) | `ImitationLabels` - The labels, made in the workers |
| [train_lineups.py](../../../bot2/scripts/train_lineups.py) | The script that runs a spec |

The CLI trains against one opponent in one process. The lineup trainer trains one learner on 1v1,
free-for-all and 2v2 team rooms at once, against frozen models, the rule-based bots and its own snapshots, with
each kind of room in a worker process of its own. It is the design of
`scripts/train_free_for_all.py`, which made the former pretrained `ppo_gen_002` and `ppo_gen_003`
(removed in #422), driven by a spec file and registering
snapshots as self-play does. The learner, snapshots, generations and the opponent pool are those of
[Self-Play](training.md#self-play-trainingself_playpy).

- **Seat**: one opponent player in a room. A seat lists the opponents that may play it; each episode
  draws one, uniformly, so a name listed twice is drawn twice as often. An entry is a registry model
  ID, `rule_based`, `rule_based_varied`, `stationary` (a player that sends no events and stands
  where it spawns), `latest` (the run's newest snapshot when the episode starts, or the starting
  model before the first) or `pool` (a draw from the opponent pool with `opponent_sampling`, as
  `OpponentPool.draw` makes it, whose rule-based share plays `rule_based_varied`). A seat holds at
  most one of the two rule-based stages, `pool` counting as `rule_based_varied`. An episode keeps
  the model it drew until it ends.
- **Lineup**: the seats of a worker's rooms. One seat is a 1v1 room, with one-life episodes; more
  than one is a free-for-all, which the last one standing wins
  (`TerminationConfig.last_one_standing`).
- **Kill-target lineup** (`SeatLineup`): a lineup of seats written as a mapping, `{seats: [seat, ...],
  kill_target: true}`, whose rooms play [kill-target
  matches](termination.md#termination-gymterminationpy), 1v1 or free-for-all. Without `kill_target`
  the mapping is the same as the list. The spec's `kill_target` block (`KillTargetSettings`) holds
  `kills` (default 5), `max_episode_steps` (default 1,500 server steps) and `reward`, with the fields
  of the other rewards and a `win_reward` of 1.0 unless the spec sets it, also when it sets other
  fields. The rooms have no lava: they draw the spec's scenarios with `sudden_death` off and without
  `lava_delay_sec` (`kill_target_scenario_settings`), and their episodes' infos show it off. Refused,
  naming the field: a kill-target lineup without the block or in a spec with sudden death `on`, a team
  lineup with `kill_target`, and `kills` below 1. Snapshot evaluations stay one life and last one
  standing. Logs and `LineupRunResult.lineups` label such a lineup `first to 5: <seats>`.
- **Teammate seat**: a seat whose player is on the learner's team. It takes every seat entry and
  draws as a seat does, with the seat index after the two opponent seats (2), so the three seats of a
  room draw independently.
- **Team lineup** (`TeamLineup`): a lineup whose rooms have teams, two against two (see Teams under
  [Stepped vector environment](gym.md#stepped-vector-environment-gymstepped_envpy)), written as a
  mapping `{teammates: [seat], opponents: [seat, seat]}` in place of a list of seats. `opponents` is
  required and `teammates` defaults to none; it needs exactly one teammate seat and two opponent seats,
  and refuses unknown keys, each naming the lineup. Every walk over a lineup's seats (`named_models`,
  `uses_pool`, `uses_latest`, the models sent to workers) takes the teammate seat too, so a teammate
  seat's `latest` or `pool` sends those weights to its worker. Its rooms reward with `team_reward`.
- **Lineup spec**: a YAML file naming a run's starting model (`init_model_id`, a registry ID in the
  run's registry) or a new network (`network`, the kind, hidden sizes and activation
  as `PPOConfig.network` takes them), lineups (lists of seats, kill-target lineups or team lineups),
  the `kill_target` block of its kill-target lineups, if any, rooms per worker
  (default 16), room settings (the fields of [Room
  settings](gym.md#stepped-vector-environment-gymstepped_envpy), flat, which every worker's rooms
  and every evaluation are created with) or `scenarios` (a
  [`ScenarioSpec`](gym.md#stepped-vector-environment-gymstepped_envpy) block, which every worker's
  rooms and every evaluation draw from a deck, a room taking a new card every `scenario_episodes`,
  default 20, of its episodes; refused together with `map_type`, `map_types`, `item_drops`,
  `sudden_death` and `disabled_features`, while `item_kinds`, `item_drop_interval_sec` and
  `lava_delay_sec` apply to every scenario with items or sudden death; `scenario_episodes` without
  `scenarios` is refused), decision steps (default 1; the learner decides every `decision_steps`
  server steps of the rooms' 4 ticks, at most 12, and every step count of the spec but
  `max_episode_steps` counts decisions), planned steps, stop step, seed, `max_episode_steps` (default 750, the server steps before a draw,
  in workers and evaluations; kill-target lineups use `kill_target.max_episode_steps` instead), learning-rate and entropy schedules, PPO settings, 1v1,
  free-for-all and team rewards (`team_reward`, whose `teammate_kill_reward` is 0.25 unless the spec
  sets it, also when it sets other fields, and the rest as the others'), snapshot interval (default
  1,000,000), checkpoint interval (default 2,000,000), `opponent_sampling` (the latest, earlier and
  rule-based shares of a `pool` seat's draws, default 0.5, 0.3 and 0.2, which must sum to 1),
  evaluation episodes (default 200), extra evaluations (each an `opponent` and `num_opponents`, 1 to
  3, and an optional `teammate`, see Snapshots below), a `gate` (the champion gate, see Gate below)
  notes, and the `recipe` its snapshots record (see Snapshots below). It is read with
  `yaml.safe_load` and validated by Pydantic, which refuses unknown keys, an empty lineup or seat, a
  seat with both rule-based stages, a `decision_steps` below 1 or above 12, room settings that break
  a rule, a stop step past the planned steps, `network` together with `init_model_id`, neither of
  them, `latest` in a seat or an extra evaluation without `init_model_id` (a new learner has no
  model before its first snapshot), a gate whose `ticks_per_step` does not divide the learner's
  `4 × decision_steps`, and a gate's `previous` that names more than 3 champions, an empty name or
  one twice. `check_spec` then refuses, naming the field, a model the run's registry does not hold or
  that is not an SB3 model,
  a model whose observation size or action dims differ from the learner's (the starting model's; for a
  new network the current observation's and controls'),
  a model whose `decision_ticks` is not a multiple of the rooms' 4 ticks per step (naming the model
  and both values), a previous champion whose `decision_ticks` is not a multiple of the gate's
  `ticks_per_step`, `network` with `--init-model-id`, and a stop step not above the starting model's
  steps (0 for a new network). The PPO settings it leaves out are the starting model's, or for a new
  network `PPOConfig`'s defaults.
- **Scenario**, **switch** and **scenario deck**: a map plus room settings (item drops, sudden
  death, and each of the three hazards on or off), one of those five on/off settings, and the
  scenarios a run allows dealt in a shuffled order that gives each map an equal share; see Scenarios
  under [Stepped vector environment](gym.md#stepped-vector-environment-gymstepped_envpy).
- **Lineup trainer**: `LineupTrainer`, the multi-process trainer that runs a spec.
  `train_lineups.py` parses the arguments and calls it: the spec, `--url` (a game server's base
  URL, repeatable to spread the workers over several servers), `--registry`, `--out` (the checkpoint directory), `--resume` (a checkpoint of the run to
  continue) and `--device` (the learner's torch device, default `auto`) are its own;
  `--init-model-id` and `--stop-after <steps>` (counted from the starting model's steps) override
  the spec, for short runs (`--stop-after` must be at least 1). It exits 2 on bad arguments, an
  invalid spec (`LineupSpecError`) or the shipped registry (`CommittedRegistryError`), and 0 once
  the run ends: at its stop step, a snapshot that passes its gate, a STOP file or Ctrl+C; any other
  error ends it with a traceback. It gives torch 2 threads, as the worker processes are the
  parallelism, and quiets `httpx`'s log to warnings.

**Schedules.** The learning rate falls linearly from `learning_rate.start` to 0 at the planned steps
and never below `floor` times its start; the entropy coefficient moves linearly from `entropy.start`
to `entropy.end`. Both are measured from the starting model's steps, not from 0 and not from a
checkpoint's, so a resumed run continues on them.

**Imitation.** With `imitation` in its spec (`ImitationSettings`; refused with `init_model_id`), a new
network first learns to play as the rule-based bot does. The learner plays every step itself, and
its workers label each with the controls the bot would have chosen there: `RuleBasedControls`, the
bot asked at the learner's decision with the keys the learner holds, its aim rounded to the nearest
bucket. For the first `steps` the policy learns from the labels alone (`imitation_loss`, the labels'
negative log-likelihood per control; the aim counts only where the bot lets a shot go, and a dead
player has no label), while the value function learns from the returns. Over the next `fade_steps`
PPO's own loss is on too and the labels' weight falls linearly from `weight` (default 1.0) to 0.
Then the workers stop labelling and the run is plain PPO. The learner is an `ImitationPPO` in every
run, and saves an ordinary PPO model.

**Workers.** `workers_per_lineup` worker processes (default 1) step each lineup's rooms
(`rooms_per_worker` each, seeded with the spec's seed plus the worker's index) on the parent's commands, through `LineupVecEnv`, whose envs
are every worker's rooms in the order of the lineups. The workers are dealt to the `--url` servers in
turn, and the last server also runs the evaluations and gates; a run that would put more than
`MAX_SERVER_ROOMS` (256) rooms on one is refused before any worker starts (`LineupSpecError`). A worker's frozen policies run in numpy
(`NumpyPolicy`, a copy of an SB3 actor of either
[network kind](training.md#network-kinds-slot_networkpy), any `hidden_sizes` and activation in
`ACTIVATION_FUNCTIONS`; for a slot network `PolicyWeights.slots` holds the encoders). Each copy
carries its own kind and activation, so a run may mix them. The worker's entry module imports
neither torch nor Stable-Baselines3: `run_worker` replaces both with stubs before it imports the
environment, which needs only SB3's `VecEnv` base class. A worker's error reaches the parent as
`WorkerError`, with the worker's traceback, and so does a worker that sends no reply to a step or
reset within 600 seconds (`REPLY_TIMEOUT_SEC`), such as one stuck on a game-server request. Every 50
rollouts the run logs its step rate and each lineup's win rate, and mean kills, deaths and episode
length, over its last 3,000 episodes (a team lineup labelled `2v2: <opponent seats> with <teammate
seat>`, a kill-target one `first to <kills>: <seats>`), and with `scenarios`, how many scenarios its
episodes have played, on how many maps, and its episodes by map (also when it stops).
`LineupRunResult.scenarios` counts the training episodes of each scenario. An evaluation's rooms
draw from a deck of their own, seeded with the evaluation seed, so every evaluation of a run deals
its rooms the same cards.

**Draws by step count.** The parent owns the pool, and workers never read the registry or a weights
file during a run: the parent sends each worker the weights and `decision_ticks` of every model its
seats may draw when it starts (`WorkerConfig`), and at each snapshot the new snapshot's weights and
`decision_ticks` and the pool's membership (`SnapshotUpdate`), before the next rollout starts. Each
model a seat draws plays at its own interval, and the worker's rooms step the learner at the spec's
`decision_steps`. Each draw depends only on the seed, the worker, the seat, the env index, the
episode number and the snapshots registered, so two seats of one room draw independently and two
runs with the same seed draw and train alike. (`train_free_for_all.py` reloads its self-play weights
by file time, so its runs do not repeat.)

**A new network.** Without `init_model_id` the learner is a new network, the spec's `network`,
at step 0, built with `PPOConfig`'s defaults for every PPO setting the spec leaves out, the
schedules' start values and the spec's seed. Its step base is 0: the schedules run from 0 to the
planned steps, and `--stop-after` counts from 0. On resume, the run's snapshots are every model in
its registry whose metadata names its spec.

**Snapshots.** As in self-play, at the first update boundary at or after each multiple of
`snapshot_interval` the learner is evaluated and registered as the registry's next generation,
whatever its strength; its ID is whatever generation the registry gives it. It plays `eval_episodes`
episodes against `rule_based`, against the model that was `latest` (also its `opponent_model_id`)
and against each of the spec's extra evaluations (an opponent, which may be `latest`, and a number
of opponents), all recorded in `evaluations` with their `num_opponents`. An extra evaluation's
`teammate`, a seat entry as `opponent` is (a model ID, `rule_based`, `rule_based_varied` or
`latest`), makes its rooms 2v2 with teams, `opponent` playing both opponents; it needs
`num_opponents` 2, else the spec is refused naming the evaluation, and `check_spec` checks its
model as an opponent's. Such an evaluation is recorded and logged with its `teammate`, as
`rule_based x2 with latest`. `TrainingMetrics` comes
from the `rule_based` evaluation. A new network's first snapshot has no model before it, so it is
evaluated against `rule_based` and the extra evaluations only, and its `opponent_model_id` is None.
Every evaluation plays the learner at the spec's `decision_steps`, and the snapshot records
`4 × decision_steps` as its `decision_ticks`. The metadata's `hyperparameters` hold the PPO
settings, the schedules, the rewards (`team_reward` among them, and the `kill_target` block if the spec has one) and `lineup_spec` (the spec's name and SHA-256), `recipe` is the
spec's (a version and fingerprint, which the
[champion pipeline](evaluation-and-champions.md#champion-pipeline-trainingchampion_pipelinepy) sets;
a spec run by hand may leave it out), `notes` are the spec's notes, and `total_episodes` and `training_duration_seconds` count the training episodes
and wall-clock seconds of the process that took it. The snapshot joins the pool and becomes
`latest`.

**Gate.** A spec's `gate` (`LineupGate`) is a champion gate, not the curriculum gate of
[Opponents](training.md#opponents). It holds a gate config (`config`, a `GateConfig`) and the
previous champions' IDs (`previous`, newest first, at most 3; none for champion 0). With it, at each
snapshot the [champion gate](champion-gate.md#champion-gate-trainingchampion_gatepy)
replaces the snapshot evaluations: the learner is gated as the registry's next generation (the
number is chosen when the gate starts, so nothing else may register in the run's registry
meanwhile), at the
spec's decision interval in rooms of the gate's `ticks_per_step`, each previous champion at its own,
the rooms reading the maps' layouts from the server once when the run starts (`server_layouts`). The
snapshot is registered only once the gate has finished, whether it passed or failed. Its
`evaluations` are the gate's opponent cells that ran, in order (one per cell, `num_opponents` its
seats; a 2v2 cell's has `teammate` `itself` and counts the whole team's results, and a kill-target
cell's has `kill_target`, its kills), and its `TrainingMetrics` comes from the rule-based cell. The full report
(`GateResult.to_dict`, as `bot model gate --report` writes it) goes to
`<out>/gates/<model_id>.json`. A snapshot that passes stops the run, which saves a checkpoint, and
`LineupRunResult.passed` names it; one that fails joins the pool and becomes `latest` as any
snapshot does. A STOP file seen before a map of a cell or after a cell cuts the gate short, as
Ctrl+C does: nothing is registered and no report written, the run stops and saves a checkpoint, and
`--resume` takes that snapshot again and gates it before the next rollout.

**The run's registry.** `--registry` is any registry that holds the run's starting model and the
models its lineups name, such as one that `bot train start` or a curriculum trained into. A run starts
from a model in its own registry, trained there or copied from `bot2/models/` with `bot model copy`,
or from a new network (`network`), with a registry that may be empty. The trainer refuses `bot2/models/`,
the shipped models, compared as resolved paths, before any worker starts, telling the user to train
into a registry of their own. As in self-play, the pool is the registry, so a run uses a registry of
its own.

**Stopping and resuming.** A run stops at its stop step, once a file named `STOP` is in its output
directory (`LineupRunResult.stopped`; another file can stand in for it, `stop_file`, as the champion
pipeline's does), on Ctrl+C, at a snapshot that passes its gate, and on an error (a worker's, or a
failed evaluation, which registers nothing). Each time it saves `checkpoint_<steps>.zip` in `--out`,
and closes every worker within 15 seconds, killing any still running. It also saves one every
`checkpoint_interval` steps. `--resume <checkpoint>` restores the learner, its optimiser and its
step count; `latest` is the newest snapshot registered after the starting model by a run of the same
spec (by the spec name its metadata records; a registry can hold later generations that are not this
run's), and a snapshot due by the checkpoint's step and not registered is taken at the first update
boundary, before the next rollout.
