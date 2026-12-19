# bot2 - ML Reinforcement Learning Bot

A PPO-based reinforcement learning agent for the go-towerfall game. This module provides the training infrastructure for training ML bots to play TowerFall through the game server API: a stepped vector environment and Stable-Baselines3's PPO as the learner.

For detailed architecture information, see [docs/architecture/bot.md](../docs/architecture/bot.md).

## Quick Start

### Installation

```bash
task bot2:install
```

This installs the project with its `dev` and `training` dependency groups, which uv
installs by default, and the CUDA build of torch on Linux and Windows. The `training`
group has what only training and the command line use. Put a package there if the Bot
Service does not import it: the service's image ([Dockerfile](Dockerfile)) is installed
without both groups, with the CPU build of torch from the `cpu` group:

```bash
uv sync --no-default-groups --group cpu
```

That command changes `.venv` in a checkout too; `task bot2:install` changes it back.

The pretrained models (`pretrained/models/*/model.zip`) and the shipped models
(`models/models/*/model.zip`) are stored in Git LFS. Install
[Git LFS](https://git-lfs.com) and run `git lfs install` once before cloning, or run
`git lfs pull` in a clone made without it. Without them the model files are small text
pointers: loading a model, the unit tests, the image build, `task compose` and the e2e
tests all fail. The unit and integration tests stop at the start, before running any
test, with a message naming each `model.zip` that is not a zip archive and saying to run
`git lfs pull`.

### Running Training

Training runs on **stepped rooms**: training rooms that advance only when the
environment steps them, all rooms in one `POST /api/training/step` request per
step. The game server must be started with `TRAINING_STEP_API_ENABLED=true`;
without it, training fails at its first reset with a message naming the flag.

Start the game server with `task compose` (see the root README), which sets the
flag and gives the backend a free port:

```bash
task compose
```

`task be:run` also works, on port 4000 (bot2's default), if you set the flag
yourself: `TRAINING_STEP_API_ENABLED=true task be:run`. With `task compose`, point
bot2 at the backend URL the task prints, or at `DEPLOY_BACKEND_PORT` in
`.compose-deployment.env`:

```bash
export GAME_SERVER_HTTP_URL=http://localhost:<port>
export GAME_SERVER_WS_URL=ws://localhost:<port>/ws
export TOWERFALL_SERVER_URL=http://localhost:<port>   # read by the integration tests
```

Each server step (one step request) advances every room by `ticks_per_step` 20 ms
ticks (default 4, so 80 ms of sim time), and the learner decides every
`decision_steps` server steps (default 1); set both in the training config
(`config/training.yaml`). Between its decisions the learner sends nothing, while the
opponent keeps deciding every server step, and a decision's reward is the sum of its
server steps'. `ticks_per_step × decision_steps` is the learner's decision interval
in ticks, at most 50 (1 s): at `decision_steps: 3` it decides every 240 ms, about 4
times a second, which makes an easier bot. The registered model records the interval
as `decision_ticks`, and the Bot Service plays the model live at that cadence;
evaluation and model opponents play each model at its own interval too.

Every step count of a run counts decisions: `total_timesteps`, `ppo_config.core.n_steps`,
and the checkpoint, evaluation, log and snapshot intervals. So at `decision_steps: 3`
the same settings cover three times the sim time and send three times the requests,
and `gamma` discounts per decision. Episode limits count server steps, so an episode
still lasts at most 60 s of sim time.

Episodes are **one-life**: each ends at the first death on either side, with an
outcome: a **win** when the agent kills the opponent, with an arrow or a stomp, a
**loss** when the agent dies (both dying on one step is a loss), and a **draw** at
the episode limit (`game_config.max_game_duration_sec`, 60 s of sim time). Training
logs each episode and a rolling win rate over the last 100 episodes; each evaluation plays
`eval_episodes` (default 100) episodes and reports the win rate with a 95% Wilson
interval, which the registered model's metadata keeps.

The opponent is a **stage**, set with `opponent` in the config or `--opponent`:

- `stationary` (default): stands where it spawns. Learn this stage first.
- `rule_based`: the rule-based bot, which walks toward the agent, shoots and dodges arrows.
- `rule_based_varied`: the rule-based bot with its minimum charge, aim error and
  standoff drawn anew for each episode, so the agent cannot learn one bot's habits.
  Training on it is evaluated against `rule_based`, so win rates stay comparable.

To train against one registry model instead of a stage, set `opponent_model_id` in
the config; the run is then evaluated against that model. To start a run from a
registry model's weights, set `init_model_id` (or `--init-model-id`), with any opponent.

### Curriculum

`train curriculum start` trains through several stages from one command. Its file
([config/curriculum.yaml](config/curriculum.yaml) is an example) names a base training
config and lists the steps:

```yaml
config: training.yaml          # base training config, relative to this file
steps:
  - {opponent: stationary, timesteps: 500000, min_win_rate: 0.8}
  - {opponent: rule_based_varied, timesteps: 5000000}
  - {opponent: self_play, timesteps: 5000000}
```

```bash
uv run python -m bot.cli train curriculum start config/curriculum.yaml --background
uv run python -m bot.cli train curriculum status <curriculum-id>
uv run python -m bot.cli train curriculum resume <curriculum-id>
```

Each step is an ordinary run, which `train list` shows, and starts from the model the
one before it registered last. The whole file is checked before anything is trained.
`--server`, `--seed` and `--background` work as on `train start`, and `--registry` names
a registry to use in place of the curriculum's own.

`min_win_rate` is an optional **gate**: the lower bound of the 95% interval of the model's
win rate must be at least this, or the curriculum ends there as failed. With the default
100 evaluation episodes, 0.8 takes 88 wins. There is no retry. To train on from a model
that failed its gate, start a new curriculum with `init_model_id` set to it in the base
config and `--registry` naming its registry; the failure message gives both.

Stopping the current run, with `train stop` or Ctrl-C, stops the curriculum.
`train stop --force` kills its process, and its status is then `INTERRUPTED`.
`train curriculum resume` continues it, also after a failed run or a killed process:
completed steps are not trained again, and the unfinished run goes on from its
checkpoint. It uses the steps and the config recorded at the start, whatever the files
say now; `--server` gives it another server.

The record, the background log and, unless `--registry` names another registry, the
models (in `registry/`) are in `.training_curricula/<curriculum-id>/`. The base
config's `registry_path` and `checkpoint_dir` do not apply, and it must not set
`opponent_model_id`.

### Self-play

`opponent: self_play` trains one learner against a pool of its own snapshots. At the
first PPO update at or after each `snapshot_interval` steps (default 500,000) the
learner is evaluated against `rule_based` and against the latest model in the
registry, and a copy of it is registered as the next generation. Each episode's
opponent is the latest model (50%), a random earlier one (30%) or the rule-based bot
with varied settings (20%); change the shares with `opponent_sampling`.

**A self-play run needs a registry directory of its own**: every model in the registry
with the same observation and action spaces is in the pool. The `--registry` option
or the config's `registry_path` sets it. A [curriculum](#curriculum) has one by default,
and trains the models that its self-play step starts from into it. To start self-play
alone, from a model in that registry:

```bash
uv run python -m bot.cli train start --config config/training.yaml --registry ./self_play_registry \
    --opponent self_play --init-model-id ppo_gen_000 --timesteps 5000000
uv run python -m bot.cli model evaluate ppo_gen_010 --opponent ppo_gen_000 \
    --registry ./self_play_registry --episodes 200
```

Only snapshots are registered. A run that ends or is stopped saves a checkpoint with
the steps since the last one. Resume a stopped or failed run with
`train resume --run-id <run-id>`, which keeps its registry and checkpoint directory.
To go on from a checkpoint file, for example to train a completed run further, name
the registry again: without `--registry`, `train resume --checkpoint` uses the
config's `registry_path`, else `./model_registry`.

```bash
uv run python -m bot.cli train resume \
    --checkpoint .training_runs/<run-id>/checkpoints/checkpoint_<steps>.zip \
    --config config/training.yaml --opponent self_play --registry ./self_play_registry \
    --timesteps 10000000
```

### Training on from the pretrained models

[pretrained/](pretrained/) is a committed registry with five models. Win rates (with 95%
CI) are over 1,000 one-life episodes each on the default map:

| Model | Steps | vs `rule_based` | vs `rule_based_varied` | Wins by stomp |
|---|---|---|---|---|
| `ppo_gen_000` | 16M | 86.5% (84.2% to 88.5%) | 68.5% (65.6% to 71.3%) | 99% |
| `ppo_gen_001` | 29M | 99.7% (99.1% to 99.9%) | 96.2% (94.8% to 97.2%) | 0.2% and 3% |
| `ppo_gen_002` | 60M | 99.5% (98.8% to 99.8%) | 99.1% (98.3% to 99.5%) | 0.2% and 0.5% |
| `ppo_gen_003` | 80M | 92.3% (90.5% to 93.8%) | 94.6% (93.0% to 95.8%) | 0.4% and 0.3% |
| `ppo_gen_013` | 100M | 99.2% (98.4% to 99.6%) | 99.3% (98.6% to 99.7%) | 0% and 0.3% |

`ppo_gen_001` was trained on from `ppo_gen_000` with `stomp_kill_reward: 0.2`, where an
arrow kill earns 1.0, and wins by shooting. It beats `ppo_gen_000` in 60.7% of episodes
(57.6% to 63.7%), and nearly all its losses there are to stomps, which the rule-based bots
hardly use.

`ppo_gen_002` was trained on from `ppo_gen_001`, alone and in free-for-alls, against both
earlier models, the rule-based bots and itself. It beats `ppo_gen_001` in 98.5% of episodes
(97.5% to 99.1%) and `ppo_gen_000` in 98.1% (97.1% to 98.8%), and is the last one standing
in 92.7% (90.9% to 94.2%) of free-for-alls against two `ppo_gen_001`, where an equal player
would win about a third. The CLI trains against one opponent only, so this model was made
with [scripts/train_free_for_all.py](scripts/train_free_for_all.py), in two phases that its
docstring describes. It writes checkpoints and registers nothing; the
[lineup trainer](#the-lineup-trainer) below runs the same design from a spec file and
registers its snapshots.

`ppo_gen_003` was trained on from `ppo_gen_002` by the script's phase 3, mostly against
`ppo_gen_002`: alone, two of it, and with `ppo_gen_001`. Its win rates in the formats it
was trained for:

| Opponents | `ppo_gen_003` (95% CI) | `ppo_gen_002` |
|---|---|---|
| `ppo_gen_002` | 83.6% (81.2% to 85.8%) | about 50% |
| Two `ppo_gen_002`, free-for-all | 84.3% (81.9% to 86.4%) | about a third |
| `ppo_gen_001` and `ppo_gen_002`, free-for-all | 81.4% (78.9% to 83.7%) | 32.0% (200 episodes) |
| Two `ppo_gen_001`, free-for-all | 85.1% (82.8% to 87.2%) | 92.7% |

It beats `ppo_gen_001` in 96.2% of episodes and `ppo_gen_000` in 97.4%. Phase 3 had no
room against `rule_based`, and its win rate there fell from 99.5% to 92.3%.

`ppo_gen_013` was trained on from `ppo_gen_003` by the [lineup trainer](#the-lineup-trainer),
from the spec [config/lineups/ppo_gen_013.yaml](config/lineups/ppo_gen_013.yaml): 15 lineups
of 16 rooms, 1v1 and free-for-all with two opponents, mostly against `ppo_gen_003` (alone and
two of it), with rooms against the run's latest snapshot and its pool, the earlier pretrained
models, and both rule-based stages, two of them against `rule_based`. It trained for 20M
steps, from 80.1M to 100.0M, in 46 minutes, and registered a snapshot every 2M steps,
`ppo_gen_004` to `ppo_gen_013`. Every snapshot already beat `ppo_gen_003`; the run was
stopped by hand with a `STOP` file at 100M, since the spec's stop step is a ceiling, not a
budget, and its last snapshot is this model. It keeps the ID its run gave it, so the next copy
numbers on from it. Its metadata records the spec's SHA-256 under `lineup_spec`, with the
name the file had during the run (`gen3_milestone`), and
[Reproducing `ppo_gen_013`](#reproducing-ppo_gen_013) has the commands. Its win rates,
sampling the actions of both sides with seed 389, which no snapshot evaluation used:

| Opponents | `ppo_gen_013` (95% CI) | `ppo_gen_003` |
|---|---|---|
| `ppo_gen_003` | 81.0% (78.5% to 83.3%) | about 50% |
| Two `ppo_gen_003`, free-for-all | 77.9% (75.2% to 80.4%) | about a third |
| `ppo_gen_002` | 82.5% (80.0% to 84.7%) | 83.6% |
| `ppo_gen_001` | 95.2% (93.7% to 96.4%) | 96.2% |
| `ppo_gen_000` | 96.2% (94.8% to 97.2%) | 97.4% |

A run registers its models beside the one it starts from, so train in a copy. The copy's
directory must not exist yet, or `cp -r` puts the copy inside it:

```bash
cp -r pretrained from_pretrained_registry
uv run python -m bot.cli train start --config config/from_pretrained.yaml
```

[config/from_pretrained.yaml](config/from_pretrained.yaml) starts from `ppo_gen_001`, sets
its network size, which a run that starts from it must have, and trains against
`rule_based_varied`. For self-play, which draws all the models as opponents, give the run a
copy of its own:

```bash
cp -r pretrained self_play_registry
uv run python -m bot.cli train start --config config/from_pretrained.yaml \
    --opponent self_play --registry ./self_play_registry
```

To measure a model, name it as the ID. An opponent given by its ID comes from the same
registry, so play a new model against a pretrained one in the copy:

```bash
uv run python -m bot.cli model evaluate ppo_gen_001 --registry ./pretrained \
    --opponent rule_based --episodes 500
uv run python -m bot.cli model evaluate ppo_gen_004 \
    --registry ./from_pretrained_registry --opponent ppo_gen_001 --episodes 500
```

#### The lineup trainer

The lineup trainer trains one model on many kinds of room at once, 1v1 and free-for-all,
against frozen models, the rule-based bots and its own snapshots. Each **lineup**, the
seats of one kind of room, is stepped in a worker process of its own, and a **lineup
spec** (a YAML file) names the run's starting model, lineups, schedules, rewards,
intervals and seed. Like self-play, it registers a snapshot, evaluated against
`rule_based`, its latest model and the spec's extra evaluations, at each multiple of the
snapshot interval, and draws `latest` and `pool` seats from them. The game server needs
`TRAINING_STEP_API_ENABLED=true`, which `task compose` sets; its port is the backend's.

A run registers its snapshots in its registry, so give it a copy; it refuses
`pretrained/` itself. [config/lineups/](config/lineups/) holds `ppo_gen_002`'s two phases
as specs, and the spec that made `ppo_gen_013`. Run the second, stopped 2,000,000 steps
after its starting model, with a snapshot every 1,000,000:

```bash
cp -r pretrained lineup_registry
uv run python scripts/train_lineups.py config/lineups/ppo_gen_002_phase2.yaml \
    --url http://localhost:<backend port> --registry ./lineup_registry \
    --out checkpoints/phase2 --stop-after 2000000
uv run python -m bot.cli model show ppo_gen_004 --registry ./lineup_registry
```

To write a spec, copy one of those and change it. Each lineup is a list of seats, and
each seat a list of what may play it, drawn per episode: a model ID from the registry,
`rule_based`, `rule_based_varied`, `latest` (the run's newest snapshot) or `pool` (drawn
from the registry's models and the rule-based bot as self-play draws). A lineup of one
seat is a 1v1 room; more seats make a free-for-all. `decision_steps` (default 1, at most
12) sets how many of the rooms' 4-tick steps each decision of the learner spans; its
snapshots record `4 × decision_steps` as `decision_ticks`, and every step count of the
spec counts decisions. Each model a seat plays decides at its own interval. A spec that
names a model the registry does not hold, one whose network does not fit the starting
model, or one whose interval is not a multiple of 4 ticks, is refused with the field
named. `--init-model-id` starts from another registry model, such as a
snapshot of an earlier run, and `--stop-after` stops a number of steps after it.

The run saves a checkpoint in `--out` when it reaches the stop step, on Ctrl+C, on an
error, and once a file named `STOP` is there. Stop it and continue from its last
checkpoint, which takes any snapshot that was due and not registered first:

```bash
touch checkpoints/phase2/STOP     # stops at the next step
rm checkpoints/phase2/STOP
uv run python scripts/train_lineups.py config/lineups/ppo_gen_002_phase2.yaml \
    --url http://localhost:<backend port> --registry ./lineup_registry \
    --out checkpoints/phase2 --stop-after 2000000 \
    --resume checkpoints/phase2/checkpoint_<steps>.zip
```

The learning rate and entropy continue on the spec's schedules, measured from the
starting model's steps. A snapshot's recorded episodes and training duration count only
the process that took it, so after a resume they start again from 0.

A game server steps at most 256 rooms. A run takes `rooms_per_worker` rooms for each
lineup, and each snapshot evaluation opens `rooms_per_worker` more, so a spec's lineups
times its rooms per worker, plus one more worker's rooms, must fit in 256. The full phase-2
run has 14 lineups of 16 rooms, 224 stepped rooms. A run that fills the server leaves no
rooms for `model evaluate`, so measure snapshots against a second game server while it
trains. `checkpoints/` is gitignored, so a run's registry and checkpoints can live there.

##### Reproducing `ppo_gen_013`

[config/lineups/ppo_gen_013.yaml](config/lineups/ppo_gen_013.yaml) sets everything the run
trained with, its seed (3890) included: 15 lineups of 16 rooms, 240 stepped rooms, plus 16
for each snapshot evaluation, which is all 256 rooms of one server. Start a server with
`task compose` and use the backend port that it prints. Copy `pretrained/` to a working
registry and delete `ppo_gen_013` from the copy. It was not in the registry when the run
started, and a `pool` seat would draw it as an opponent:

```bash
mkdir -p checkpoints
cp -r pretrained checkpoints/run1_registry
uv run python -m bot.cli model delete ppo_gen_013 --registry ./checkpoints/run1_registry --force
uv run python scripts/train_lineups.py config/lineups/ppo_gen_013.yaml \
    --url http://localhost:<backend port> --registry ./checkpoints/run1_registry \
    --out checkpoints/run1
```

It trains on from `ppo_gen_003` at 80,085,568 steps and registers a snapshot at the first
update at or after each multiple of 2,000,000 steps (`ppo_gen_004` at 82.0M and so on).
The spec's stop step, 200M, is only a ceiling. The run behind `ppo_gen_013` was stopped
once the checkpoint after its 100M snapshot was written (`checkpoint_100360768.zip`), with
a `STOP` file. It saved one last checkpoint at the next step and exited:

```bash
touch checkpoints/run1/STOP
```

To continue a run that stopped, remove `STOP` and resume from its last checkpoint:

```bash
rm checkpoints/run1/STOP
uv run python scripts/train_lineups.py config/lineups/ppo_gen_013.yaml \
    --url http://localhost:<backend port> --registry ./checkpoints/run1_registry \
    --out checkpoints/run1 --resume checkpoints/run1/checkpoint_<steps>.zip
```

While the run trained, its snapshots were screened on a second game server. Its last
snapshot, at 100,022,848 steps, is `ppo_gen_013`. Once the run had stopped, `ppo_gen_013`
was measured over 1,000 episodes per opponent, with seed 389. No snapshot evaluation uses
that seed (they use the spec's seed plus 1). It was then copied into `pretrained/` under
its own ID, which carries its metadata and its spec's SHA-256 with it. The two
`ppo_gen_003` evaluations and the copy:

```bash
uv run python -m bot.cli model evaluate ppo_gen_013 --registry ./checkpoints/run1_registry \
    --server http://localhost:<backend port> --opponent ppo_gen_003 --episodes 1000 \
    --num-envs 16 --seed 389
uv run python -m bot.cli model evaluate ppo_gen_013 --registry ./checkpoints/run1_registry \
    --server http://localhost:<backend port> --opponent ppo_gen_003 --num-opponents 2 \
    --episodes 1000 --num-envs 16 --seed 389
uv run python -m bot.cli model delete ppo_gen_013 --registry ./pretrained --force
uv run python -m bot.cli model copy ppo_gen_013 --registry ./checkpoints/run1_registry \
    --to ./pretrained
```

`model copy` refuses an ID that the target registry already holds, and this checkout's
`pretrained/` already holds the committed `ppo_gen_013`. To replace it with a rerun's model,
delete it from `pretrained/` first, as above. To keep the committed model, skip both lines.

The `latest` and `pool` seats change weights by step count, not by wall-clock time. Still,
expect a rerun to give a model like `ppo_gen_013`, not a byte-for-byte copy: the learner
ran on the GPU (`--device` defaults to `auto`), and GPU arithmetic is not guaranteed to
repeat exactly.

The files in `pretrained/` are registry output; don't edit them by hand. `.gitattributes`
puts each `model.zip` in Git LFS, so `git add` stores a new model there with no extra step.
A change to the observation or the controls makes the models unusable: replace or remove
them.
`tests/unit/training/test_pretrained.py` fails if the observation's size or the controls'
dimensions change, but not if a feature changes its meaning at the same size.

### Shipping a model

A **shipped model** is a trained model in [models/](models/), which the image of the Bot
Service contains. Live bots can play only these in a deployment. The image ships
`ppo_gen_002` and `ppo_gen_003`, copied from [pretrained/](#training-on-from-the-pretrained-models):
`ppo_gen_003` is the stronger of the two, and `ppo_gen_002`, which it beats 84% of the time
one on one, is a somewhat easier opponent. `ppo_gen_013`, which beats `ppo_gen_003`, is in
`pretrained/` only. `pretrained/` stays separate: its models are a start
for training. To add a model, copy it from the registry it was trained in, or from
`pretrained/`, and commit the result in a PR of its own:

```bash
uv run python -m bot.cli model copy ppo_gen_003 --registry ./pretrained --to ./models
```

The copy keeps its ID and metadata. `.gitattributes` puts each `model.zip` in `models/` in
Git LFS, so `git add` stores it there with no extra step, and the image build needs the LFS
objects: it fails, naming the file, when a `model.zip` is an LFS pointer, and when it finds
no `model.zip` at all.
`tests/unit/service/test_shipped_models.py` fails if a model in `models/` does not load or
does not fit the live game, so replace or remove it after a change to the observation or
the controls. Two things to know before adding one:

- Loading a model can run code from its file. Add only models trained by this project.
- Each model is in the image and fetched by every job that builds it. The shipped models
  have two layers of 256, about 4 MB each.

### Stopping and resuming

`train stop --run-id <run-id>` asks a run to stop, on every platform. It stops after
the step it is on, or after the evaluation or update it is in, and saves a checkpoint
there. In the foreground, Ctrl-C does the same; a second Ctrl-C ends the run at once, at
its last checkpoint. After `train stop`, though not after Ctrl-C, `train status` shows
the run as `stopping` until it has ended. `train stop --force` kills the run, which loses
the steps since its last checkpoint.

A run stopped before its total steps registers no model. Continue it with `train resume
--run-id <run-id>`, and it registers one when it reaches its total, or measure it as it
is with `model evaluate <checkpoint>`. A run whose process died is shown as `failed` and
is resumed in the same way, from its last checkpoint. A run that ended before its first
checkpoint cannot be resumed; start a new one.

A resumed run keeps the checkpoint's PPO hyperparameters. Changing `ppo_config` in
the `--config` file has no effect, except for `device`, and the CLI warns when the
values differ. The seed comes from the config (random if unset), not from the
checkpoint. Resuming a checkpoint that is already at the total number of steps is
refused; pass a larger `--timesteps`.

### Managing runs

```bash
# Validate configuration
uv run python -m bot.cli config validate config/training.yaml

# Start training
uv run python -m bot.cli train start --config config/training.yaml

# Start training in background
uv run python -m bot.cli train start --background --config config/training.yaml

# Check training status
uv run python -m bot.cli train status

# Stop training gracefully, leaving a checkpoint
uv run python -m bot.cli train stop --run-id <run-id>

# Continue a stopped or failed run in background
uv run python -m bot.cli train resume --background --run-id <run-id>
```

With `--background`, `train start` and `train resume` return once the run has taken its
first step. If it fails before that, for example because the server is unreachable, they
print the end of its log and exit non-zero.

Each run keeps its record, log, checkpoints and metrics in `.training_runs/<run-id>/`
(under the directory `train` is run from), so several runs can go side by side:

```
.training_runs/<run-id>/
├── run.json                      # The run's record, which `train status` reads
├── train.log                     # Progress, evaluations and errors, in the foreground too
├── trainer.lock                  # Locked while a process trains the run
├── stop.request                  # Written by `train stop`
└── checkpoints/
    ├── checkpoint_<steps>.zip
    └── metrics/                  # TensorBoard and JSON metrics
```

`checkpoint_dir` (or `--checkpoint-dir`) puts the checkpoints and metrics elsewhere;
two runs given the same directory overwrite each other's files. `train status
--run-id <run-id> --verbose` shows where a run's are, and `train list` lists the
run IDs. Delete a run's directory to discard it. Runs
may share a registry, since generations are numbered in the order models are
registered. Self-play runs are the exception: each needs a registry of its own.

Training uses the CPU by default, with one PyTorch thread per run, which is faster
than the GPU for this network. Set `ppo_config.training.device` to `cuda` or `auto`
to use a GPU.

### Running Tests

```bash
# Run unit tests (no server required, excluding slow tests)
task bot2:test:unit

# Run only the slow unit tests: the Stable-Baselines3 learning tests.
# CI runs these nightly, not on PRs; run them in any change that touches the
# learner or its configuration and paste the result in the PR.
task bot2:test:unit:slow

# Run integration tests (requires a running server with TRAINING_STEP_API_ENABLED=true)
task bot2:test:integration

# Run all tests including slow tests
task bot2:test:all
```

### Running Checks

```bash
# Run all checks (lint, format, typecheck, unit tests)
task bot2:check

# Individual checks
task bot2:lint        # Linting with ruff
task bot2:lint:fix    # Auto-fix lint issues
task bot2:format      # Format code with ruff
task bot2:typecheck   # Type checking with ty
```

## CLI Commands

### Training

```bash
uv run python -m bot.cli train start --config config/training.yaml  # Start training
uv run python -m bot.cli train resume --run-id <id>                 # Resume from its last checkpoint
uv run python -m bot.cli train resume --run-id <id> --background    # The same, in background
uv run python -m bot.cli train resume --checkpoint <file>.zip       # Resume from an SB3 checkpoint
uv run python -m bot.cli train start --config config/training.yaml --opponent rule_based  # Train against the rule-based stage (or rule_based_varied)
uv run python -m bot.cli train status                               # Check status
uv run python -m bot.cli train stop --run-id <id>                   # Stop gracefully, leaving a checkpoint
uv run python -m bot.cli train stop --run-id <id> --force           # Kill the run
uv run python -m bot.cli train list                                 # List all runs
uv run python -m bot.cli train curriculum start config/curriculum.yaml  # Train several stages in order
uv run python -m bot.cli train curriculum status <id>               # Its steps, with runs, states and win rates
uv run python -m bot.cli train curriculum resume <id>               # Continue it after a stop or a failure
```

### Models

```bash
uv run python -m bot.cli model list                     # List all models
uv run python -m bot.cli model show <model-id>          # Show model details
uv run python -m bot.cli model compare <id1> <id2>      # Compare models
uv run python -m bot.cli model evaluate <id>            # Win rate (95% CI), and wins by arrow and by stomp, over 100 one-life episodes vs stationary
uv run python -m bot.cli model evaluate <id> --opponent rule_based --episodes 200  # vs the rule-based stage
uv run python -m bot.cli model evaluate .training_runs/<run-id>/checkpoints/checkpoint_2000000.zip --episodes 200  # Evaluate a checkpoint
uv run python -m bot.cli model evaluate <checkpoint>.zip --decision-steps 3  # A checkpoint trained at 3 decision steps (a registry model plays at the interval it records)
uv run python -m bot.cli model evaluate <id> --opponent <other-id> --episodes 200  # vs another registry model
uv run python -m bot.cli model evaluate <id> --opponent <other-id> --num-opponents 2  # free-for-all against two of them; the last one standing wins
uv run python -m bot.cli model evaluate <id> --opponent <id-a>,<id-b>  # free-for-all against two different opponents
uv run python -m bot.cli model export <id> --output model.zip  # Export model
uv run python -m bot.cli model copy <id> --registry <from> --to <registry>  # Copy a model to another registry
```

### Configuration

```bash
uv run python -m bot.cli config validate config/training.yaml    # Validate config
uv run python -m bot.cli config generate config/new.yaml --preset quick  # Generate config
uv run python -m bot.cli config show config/training.yaml        # Show config
```

### Dashboard

```bash
uv run python -m bot.cli dashboard summary                       # Show generation metrics in terminal
uv run python -m bot.cli dashboard generate --output ./reports   # Generate HTML dashboard
uv run python -m bot.cli dashboard generate --format both        # Generate HTML and PNG files
uv run python -m bot.cli dashboard compare 0 1                   # Compare two generations side-by-side
```
