# bot2 - ML Reinforcement Learning Bot

A PPO-based reinforcement learning agent for the go-towerfall game. This module provides the training infrastructure for training ML bots to play TowerFall through the game server API: a stepped vector environment and Stable-Baselines3's PPO as the learner.

For detailed architecture information, see the bot2 topic files in [docs/architecture/](../docs/architecture/README.md#bot2).

## Quick Start

### Installation

```bash
task bot2:install
```

This installs the project with its `dev` and `training` dependency groups, which uv
installs by default, and the CUDA build of torch on Linux and Windows, or on macOS the
Apple Silicon build from PyPI (PyTorch has no CUDA build for macOS, and no build at all
for Intel Macs, where the Bot Service runs only in Docker). The `training`
group has what only training and the command line use. Put a package there if the Bot
Service does not import it: the service's image ([Dockerfile](Dockerfile)) is installed
without both groups, with the CPU build of torch from the `cpu` group:

```bash
uv sync --no-default-groups --group cpu
```

That command changes `.venv` in a checkout too; `task bot2:install` changes it back.

Shipped models (`models/models/*/model.zip`, see [Shipping a model](#shipping-a-model))
are stored in Git LFS, so install [Git LFS](https://git-lfs.com) and run `git lfs install`
once before cloning, or run `git lfs pull` in a clone made without it. Without them the model files are small text
pointers: loading a model, the image build and `task compose` fail, and the unit and
integration tests stop at the start, before running any test, with a message naming each
`model.zip` that is not a zip archive and saying to run `git lfs pull`.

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

Episodes stay one-life on every map. A death that no opponent is credited with
(spikes, lava, the agent's own bomb) is a loss with cause **other**; an opponent dying
so is a draw, which earns the learner nothing. Training logs `loss_by_other` beside the
arrow and stomp counts, and evaluations count `losses_by_other`.

#### Room settings

By default every room plays the `default` map with no items and every hazard on. The
**room settings** in `game_config` change that for training and every evaluation of
the run:

```yaml
game_config:
  room_name: "Training"
  map_types: [foundry, default]   # room i plays map_types[i % 2]: 2 of 4 rooms each
  item_drops: true                # items drop (every kind unless item_kinds names some)
  item_kinds: [bomb, shield]      # needs item_drops
  item_drop_interval_sec: 5       # 1 to 60, default 10; needs item_drops
  sudden_death: true              # the lava rises in every episode
  lava_delay_sec: 30              # 0 to 60 s after each reset, default 40; needs sudden_death
  disabled_features: [spikes]     # jump_pads, spikes and crumbling_platforms
```

`map_type: foundry` is the same as `map_types: [foundry]`; setting both is refused.
With fixed room settings, each room keeps its map for the whole run, so a run of one
room sees one map. A setting
that breaks a rule is refused at load with the field named, and a game server that
predates one answers 400, which stops the run with the server's message; rebuild it
with `task compose`. A config that sets none creates the rooms it always did. A lineup
spec takes the same fields at its top level, or `scenarios` in their place (see The
lineup trainer below). Each player sees what the server would
show it: a cloaked opponent is where it last shimmered in the learner's observation.
`model evaluate --config config/training.yaml` evaluates on the same settings.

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

Every step trains on the base config's room settings (see Room settings above), so a
curriculum whose base config sets `map_types`, `item_drops` and `sudden_death` trains on
those maps and mechanics from scratch.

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

### Starting models

A change to the observation or the controls makes every trained model unusable, so the
models trained before the observation changed in #422 were removed rather than kept
alongside. Train a new model from scratch with `bot train start`, a
[curriculum](#curriculum), [self-play](#self-play) or the
[champion pipeline](#the-champion-pipeline), or start from one of the
[shipped models](#shipping-a-model). The lineup trainer and `scripts/train_free_for_all.py`
start from a model in a registry, so register one with one of those first. The lineup
trainer refuses `models/` as its registry, so copy a shipped model into a registry of your
own before starting from it:
`uv run python -m bot.cli model copy <model id> --registry ./models --to <your registry>`.

### The lineup trainer

The lineup trainer trains one model on many kinds of room at once, 1v1, free-for-all and
2v2 with teams, against frozen models, the rule-based bots and its own snapshots. Each
**lineup**, the seats of one kind of room, is stepped in a worker process of its own, and
a **lineup spec** (a YAML file) names the run's starting model, lineups, schedules,
rewards, intervals and seed. A lineup is a list of seats (one is 1v1, more a
free-for-all) or a team lineup, `{teammates: [seat], opponents: [seat, seat]}`: the
learner and its teammate against two opponents. Team lineups reward with `team_reward`,
whose `teammate_kill_reward` (0.25 unless set) pays the learner for each of its
teammate's kills, and an extra evaluation's `teammate` (with `num_opponents: 2`) plays
its rooms 2v2, recorded as, for example, `rule_based x2 with latest`. A lineup written as
`{seats: [seat, ...], kill_target: true}` plays to a kill target (see below). Like self-play, it registers a snapshot, evaluated against
`rule_based`, its latest model and the spec's extra evaluations, at each multiple of the
snapshot interval, and draws `latest` and `pool` seats from them. The game server needs
`TRAINING_STEP_API_ENABLED=true`, which `task compose` sets; its port is the backend's.

A run registers its snapshots in its registry, so give it a registry that holds its
starting model and every model its lineups name, such as one that `bot train start` or a
curriculum trained into. No spec is committed: the specs of the earlier runs named the
models removed in #422. A spec's fields are those of `LineupSpec` in
[spec.py](src/bot/training/lineups/spec.py), with the room settings (see Room settings
above) at its top level for every worker's rooms and every evaluation. Run one, stopped 2,000,000 steps after its
starting model:

```bash
uv run python scripts/train_lineups.py <spec>.yaml \
    --url http://localhost:<backend port> --registry ./lineup_registry \
    --out checkpoints/run1 --stop-after 2000000
```

Each lineup is a list of seats, and
each seat a list of what may play it, drawn per episode: a model ID from the registry,
`rule_based`, `rule_based_varied`, `stationary` (a player that stands still and sends
nothing), `latest` (the run's newest snapshot) or `pool` (drawn
from the registry's models and the rule-based bot as self-play draws). A lineup of one
seat is a 1v1 room; more seats make a free-for-all. `decision_steps` (default 1, at most
12) sets how many of the rooms' 4-tick steps each decision of the learner spans; its
snapshots record `4 × decision_steps` as `decision_ticks`, and every step count of the
spec counts decisions. Each model a seat plays decides at its own interval. A spec that
names a model the registry does not hold, one trained with another observation or other
controls, or one whose interval is not a multiple of 4 ticks, is refused with the field
named. `--init-model-id` starts from another registry model, such as a
snapshot of an earlier run, and `--stop-after` stops a number of steps after it.

Episodes are one-life in a 1v1 lineup, and the last one standing wins a free-for-all or a
2v2. In a **kill-target lineup** players respawn instead, and the first to a number of kills
wins, or the leader at the step limit, so matches last long enough for items to matter. Mark
the lineup, and set the block, whose defaults are these:

```yaml
kill_target:
  kills: 5
  max_episode_steps: 1500   # 120 s
  reward: {kill_reward: 1.0, death_penalty: -1.0, win_reward: 1.0, timestep_penalty: -0.001}
lineups:
  - {seats: [[latest]], kill_target: true}           # 1v1, first to 5
  - {seats: [[pool], [rule_based]], kill_target: true}  # free-for-all, first to 5
  - [[rule_based]]                                   # one life
```

Its rooms have no sudden death: a scenario's `sudden_death: either` is off for them, and `on`
is refused, and so is a 2v2 lineup with `kill_target`. The log names such a lineup
`first to 5: latest`.

A spec can start from a new network instead of a registry model: leave out
`init_model_id` and give the network. The run then starts at step 0, with the PPO
defaults of `PPOConfig` for the settings the spec leaves out, and its registry can be
empty. `latest` cannot be named without a starting model, since there is no model to
play before the first snapshot:

```yaml
network:
  hidden_sizes: [64, 64]
  activation: tanh      # tanh, relu or elu
```

`network.kind` is `mlp` by default: the hidden layers read the whole observation. `slots` puts
a **slot network** before them, which reads every player, arrow and item slot with one shared
encoder per kind, and the map patches with a small convolution. It needs `relu`:

```yaml
network:
  kind: slots
  hidden_sizes: [256, 256]   # the layers after the encoders
  activation: relu
```

`config/mechanics.yaml` trains the network above. `config/pipeline.yaml` trains an `mlp` with
`[256, 256]` and `tanh` (`hidden_sizes` left out is `[64, 64]`). `slots` and an `mlp` with
`[512, 512]` were compared with it in equal runs of three seeds and 20 million decisions. To replace
it, a network had to win more one-life matches than it lost in every one of the 9 pairings of its
three models with the three `[256, 256]` ones. `slots` did so in 5 (50.3% of all decisive matches)
and `[512, 512]` in 6 (50.8%). Both did better in matches to 5 kills (55.1% and 54.8%) and against
the rule-based bot, where `slots` was the best of the three.
`config/network_base.yaml` is the spec to repeat the comparison with, and
[reference/network_comparison/](reference/network_comparison/README.md) has its results, training
curves and the `[256, 256]` and `slots` models, to measure a new run against.

A run's models may have different kinds, sizes and activations: each plays with its own.

A spec's `gate` runs the champion gate (see below) at each snapshot, in place of its
evaluations. The snapshot is registered once its gate has finished, with the gate's
cells as its evaluations, the report goes to `<out>/gates/<model id>.json`, and the
first snapshot that passes stops the run. A STOP during a gate registers nothing, and
`--resume` gates that snapshot again:

```yaml
gate:
  config:              # a gate config, as `model gate --config` reads it
    episodes:
      rule_based_main: 512
  previous: [ppo_gen_007, ppo_gen_004]   # the previous champions, newest first
```

Instead of fixed room settings, a spec can have its rooms draw **scenarios** from a
deck, so one run trains on every map and every combination of items, sudden death and
hazards. A scenario is a map plus five switches; each switch is `on`, `off` or `either`:

```yaml
scenarios:
  maps: [default, foundry, keep]  # default: every map the server lists
  item_drops: either              # on, off or either (the default)
  sudden_death: either
  jump_pads: either               # the hazard switches vary only on a map
  spikes: off                     #   that has the hazard (only foundry has
                                  #   pads and spikes, and cloud_castle only
                                  #   crumbling platforms)
  crumbling_platforms: either
scenario_episodes: 20             # a room takes a new card every 20 of its episodes
item_kinds: [bomb, shield]        # optional, for every scenario with items
lava_delay_sec: 30                # optional, for every scenario with sudden death
```

The deck deals one card per map in each round, in a shuffled order, so every map gets
an equal share, and each map's scenarios come up in turn: with every switch `either`
the six maps without hazards have 4 scenarios each, Cloud Castle, whose only hazard is
its crumbling platforms, 8, and the Foundry 32. A room that
takes a new card is closed and created again with it. `scenarios` cannot be set
together with `map_type`, `map_types`, `item_drops`, `sudden_death` or
`disabled_features`, and `scenario_episodes` without `scenarios` is refused;
`item_kinds`, `item_drop_interval_sec` and `lava_delay_sec` apply to every scenario
with items or sudden death. The game server's `GET /api/maps` must send each map's
layout, which tells which maps have hazards; a server that predates layouts stops the
run, so rebuild it with `task compose`. Each episode's info holds its
`scenario`, and the run logs its episodes by map. Evaluations draw from the deck too.

The run saves a checkpoint in `--out` when it reaches the stop step, on Ctrl+C, on an
error, and once a file named `STOP` is there. Stop it and continue from its last
checkpoint, which takes any snapshot that was due and not registered first:

```bash
touch checkpoints/run1/STOP     # stops at the next step
rm checkpoints/run1/STOP
uv run python scripts/train_lineups.py <spec>.yaml \
    --url http://localhost:<backend port> --registry ./lineup_registry \
    --out checkpoints/run1 --stop-after 2000000 \
    --resume checkpoints/run1/checkpoint_<steps>.zip
```

The learning rate and entropy continue on the spec's schedules, measured from the
starting model's steps. A snapshot's recorded episodes and training duration count only
the process that took it, so after a resume they start again from 0.

A game server steps at most 256 rooms. A run takes `rooms_per_worker` rooms for each
lineup, and each snapshot evaluation opens `rooms_per_worker` more, so a spec's lineups
times its rooms per worker, plus one more worker's rooms, must fit in 256: 14 lineups of
16 rooms take 224 stepped rooms. To use more cores, set `workers_per_lineup` in the spec,
which multiplies the rooms, and start several game servers, giving `--url` once for each:
the workers are shared between them, and the last also runs the evaluations. A run that
does not fit is refused at the start. A run that fills the server leaves no
rooms for `model evaluate`, so measure snapshots against a second game server while it
trains. `checkpoints/` is gitignored, so a run's registry and checkpoints can live there.

### The champion gate

The **champion gate** decides whether a model may become the next **champion** of its
difficulty: it must pass every **cell**, a minimum win rate against the rule-based bot and
the previous champions, 1v1 and in free-for-alls, on every map, and with each switch on and
off. `model gate` runs it on any registry model and records nothing in the registry:

```bash
uv run python -m bot.cli model gate <id> --registry <registry> \
    --previous <newest champion>,<the one before>,<the one before that> \
    --config gate.yaml --server http://localhost:<port> --report gate.json
```

`--previous` lists up to three previous champions, newest first; leave it out for champion
0, which plays the rule-based bot at 3,584 episodes and a crowd of two rule-based bots
instead. The cells run in this order and the gate stops at the first that fails: rule-based,
previous, older (each earlier champion), crowd (two of the newest champion), mixed crowd
(the two newest), then the main cell's episodes (the previous cell's, or the rule-based
cell's for champion 0) per map and per switch side. Each cell compares the 95% Wilson
lower bound of its rate with its threshold. It prints every cell and the cells not run, and
exits 0 on pass, 1 on fail and 2 on an error. Every model plays at its own decision interval,
which the config's `ticks_per_step` must divide.

A gate config, every field optional (these are the defaults):

```yaml
thresholds:          # the least 95% Wilson lower bound of each cell's rate
  rule_based: 0.80   # decisive win rate (wins over wins plus losses)
  previous: 0.55
  older: 0.55
  crowd: 0.40        # free-for-alls: win rate (wins over episodes)
  mixed_crowd: 0.40
  per_map: 0.50
  per_switch: 0.50
episodes:            # spread evenly over the maps, and each map's over its scenarios
  rule_based: 224
  rule_based_main: 3584  # the rule-based cell of champion 0, its main cell
  previous: 3584
  older: 224
  crowd: 224
  mixed_crowd: 224
scenarios:           # a lineup spec's scenarios block: maps, and each switch on, off or either
  # maps: [default, foundry]  # default: every map of the server
  item_drops: either
  sudden_death: either
  jump_pads: either
  spikes: either
  crumbling_platforms: either
num_envs: 16         # rooms each map's eval env plays at once
max_episode_steps: 750
ticks_per_step: 4
seed: 0
```

A full gate of champion 3 or later is about 4,700 episodes. Lower the episode counts for a
quick look: the hazard switch cells, which count only the main cell's episodes on maps
with that hazard, are already the tightest. Each map's share of a cell shrinks as maps are
added, so raise the counts with them. See `docs/architecture/bot/champion-gate.md` for every rule.

With a `combinations` block, a model with previous champions is gated on every
**combination** of 1 to n opponents (repeats included) from the last m of them, in place
of every cell above but the rule-based one. Each cell needs the 95% Wilson lower bound of
its win rate to reach the target for its number of opponents and for how many generations
back its newest opponent is. Left out (the default), the cells above are played:

```yaml
combinations:
  generations: 2             # m, at most 3
  targets:                   # a row for each number of opponents, 1 to n (at most 3)
    # g-1   g-2                and a column for each generation back
    - [0.55, 0.56]           # 1v1, decisive win rate: 0.50 is even
    - [0.38, 0.39]           # 2 opponents, a free-for-all: 0.33 is even
    - [0.28, 0.29]           # 3 opponents, a free-for-all: 0.25 is even
  team_targets: [0.55, 0.56] # optional, 2v2: decisive win rate, 0.50 is even
  episodes: 448              # per combination
```

`team_targets` adds 2v2 cells: the gated model and a copy of itself against every pair from
those generations. The team wins when both opponents are dead and one of its own lives.
Such a gate has no per-map or hazard switch cell. The block above is 5,600 episodes (224,
then 448 for each of 12 combinations); three opponents from three generations with 2v2 is
about 11,400.

With a `kill_target` block, the gate ends with 1v1 **kill-target matches**, in which players
respawn and the first to a number of kills wins: against the rule-based bot if the block has
a `rule_based` threshold, for champion 0 too, and against the newest previous champion, if
there is one. Their scenarios are the gate's without sudden death. Left out (the default),
there are no such cells:

```yaml
kill_target:
  kills: 5
  threshold: 0.55          # decisive win rate, 0.50 is even
  episodes: 448
  max_episode_steps: 1500  # 120 s; then the player with more kills wins
```

A lineup spec's `gate` runs it at each snapshot, and the champion pipeline below promotes
the snapshots that pass.

### The champion pipeline

The **champion pipeline** trains champion after champion for one difficulty per run
(easy, medium or hard, each listed in [config/pipeline.yaml](config/pipeline.yaml)). Each
**challenger run** is a lineup trainer run that stops at the first snapshot passing the
champion gate; that snapshot is promoted into `<out>/champions/`, tagged with its
difficulty and number, and the next run starts from it. Champion 0 of each difficulty
starts from a new network (unless `start_models` are set, see below), against the
rule-based bots and, without `imitation`, a stationary player, and each later champion trains against its own snapshots, its lineage's newest three
champions and its pool, so a **lineage** (the champions of one difficulty) plays only
its own champions. A lineage ends `complete` after `champions_per_lineage` champions
(5), `plateau` when a run spends `budget_decisions` (30,000,000) without a pass, or
`failed` when champion 0's run does. Run it against a server with
`TRAINING_STEP_API_ENABLED=true`, such as `task compose`, naming the difficulty, which the
config must list:

```bash
uv run python scripts/train_pipeline.py config/pipeline.yaml --difficulty easy \
    --url http://localhost:<backend port> --out checkpoints/pipeline
```

Running all three is three commands, in turn or at once. Runs of different difficulties
can share one `--out` at the same time: they promote into its one champions registry, and
each keeps its own state, lock and `STOP` file. Give each its own game server, as one run
on the committed config uses up to 176 of the 256 stepped rooms a server allows:

```bash
task compose DEPLOY_NAME=easy     # and medium, hard; each prints its backend port
uv run python scripts/train_pipeline.py config/pipeline.yaml --difficulty easy \
    --url http://localhost:<easy backend port> --out checkpoints/pipeline
# the same for medium and hard, each with its own deployment's port
```

The config's fields are documented in [config/pipeline.yaml](config/pipeline.yaml):
the recipe version (see below), the difficulties with their decision steps, optional gate overrides and start models, the
champions per lineage, the budget, the scenarios every run and gate draws, the gate's defaults,
and `challenger`, the lineup spec every run starts from without the fields the pipeline
sets (its starting model, lineups, seed, gate, decision steps, planned and stop steps,
scenarios and recipe). With a `kill_target` block in `challenger`, a run plays its lineups to
the kill target, except the previous champions' seat, the free-for-all with the most
opponents and 2v2; with `combinations` in the gate too, a run after champion 0 has eight
lineups, one of them one life against the rule-based bot, which fit in one server with one
worker each and `rooms_per_worker` at most 30. Unknown keys and invalid values are refused, naming the field, before
any room is created. The output directory holds:

- `champions/`: the champions registry, every difficulty's, and each champion's gate
  report as `<difficulty>-<k>.json`. List them with
  `uv run python -m bot.cli model list --registry <out>/champions`; the `Champion`
  column shows each one's difficulty and number.
- `<difficulty>/lineage.json`: the lineage's champions with their recipes, end and start models. Its current run is the
  challenger after its last champion.
- `<difficulty>/pipeline.lock`: held while that difficulty's pipeline runs.
- `<difficulty>/challenger-<k>/`: each run's checkpoints, `gates/` reports, `spec.yaml`
  and scratch `registry/`.

To stop a run, `touch <out>/<difficulty>/STOP`: its current run stops at its next step,
or cuts its gate short, and saves a checkpoint, and its pipeline exits 3; the other
difficulties' runs go on. Remove the file and continue with `--resume`, which continues
that run from its newest checkpoint and loses no champion: one registered just before a
stop is adopted, not promoted again. A second pipeline of the same difficulty on the same
`--out` is refused while one runs, and so is a finished or stopped one without `--resume`.
A pipeline refuses to start while its `STOP`, or an `<out>/STOP`, is there, and refuses an
`--out` made by the earlier pipeline that trained every difficulty in turn (it holds a
`pipeline.json`). Upgrade every checkout that uses an `--out` first: an older one would
start fresh there and delete live runs' directories. The pipeline exits 0 when its lineage
has its champion 0 (`complete` or `plateau`), 1 when it ended `failed`, 2 on an error in
the config, the arguments or `--out`, and 3 when stopped.

A full lineage is up to 5 runs of up to 30,000,000 decisions, plus a gate of up to about
5,150 episodes with `pipeline.yaml` (more with `combinations`) at each snapshot. For a quick look, lower
`champions_per_lineage`, `budget_decisions`, the template's `snapshot_interval` and the gate's episodes and
thresholds in a copy of the config.

#### Training on the game's mechanics

[config/mechanics.yaml](config/mechanics.yaml) trains the three shipped bots: one lineage that
decides every 80 ms, whose champions 0, 1 and 2 are easy, medium and hard. Its gate has each
beat the rule-based bot, in one life and first to 5 kills, and every combination of the
champions before it. A run steps 720 rooms in 24 worker processes, so give it 4 game servers:

```bash
uv run python scripts/train_pipeline.py config/mechanics.yaml --difficulty hard \
    --url http://localhost:<port 1> --url http://localhost:<port 2> \
    --url http://localhost:<port 3> --url http://localhost:<port 4> \
    --out checkpoints/mechanics
```

Champion 0 is a new network that starts with `imitation`: its rooms ask the rule-based bot
what it would do in the learner's place, and for the first 6 million decisions the network
learns only to do the same. Over the next 10 million the usual training takes over:

```yaml
imitation:
  steps: 6000000
  fade_steps: 10000000
```

Game servers started with `GOGC=800` in their environment step rooms faster, for some memory.

Most of its matches are first to 5 kills with respawns, for up to 120 s, and an item drops
every 3 s. The matches' `reward` pays for items picked up (`item_pickup_reward`) and for the
first two arrows held (`arrows_held_reward`, `arrows_held_cap`; losing one takes it back), and
charges time and each ordinary arrow of its own that lands beside it, nearer to it than to any
opponent (`self_landing_penalty`, `self_landing_radius_px`), so neither stalling nor shooting at its own feet pays.
[config/pipeline.yaml](config/pipeline.yaml) trains its difficulties on the same matches and
rewards. The gate's rooms keep the server's 10 s between items, as live matches do.

#### The recipe version

The config's **recipe** is the settings that decide how its models are trained: the network,
PPO settings, schedules, rewards, opponent sampling, scenarios and their episodes, item and
lava settings, decision steps and episode limit. `recipe_version` numbers it, and every
model a pipeline trains records that number and a fingerprint of the settings, which
`model show` prints:

```yaml
recipe_version: 2   # required, an integer from 1
```

Raise it by one when any of those settings changes. A lineage refuses to go on, with exit
code 2 and before any run starts, when a setting changed and the version did not (the error
names each one with its old and new value), when the version is lower than the lineage's
newest, and when it is higher while a run is unfinished: finish that run on the old config,
or delete its `challenger-<k>/` to train that champion again. The next champion then records
the new recipe. The gate, seed, budget, rooms per worker, snapshot and checkpoint intervals,
evaluation settings and notes are not part of the recipe, so they can change under the same
version.

A lineage keeps its network whatever the version, so train another one in a new `--out`. A
lineage from before recipe versions goes on: its champions, and the one of the run it was
training, stay `unversioned`, and later ones record the recipe.

#### Continuing from shipped models

A difficulty's `start_models` list shipped models, oldest first, that begin its lineage as
its first champions, so its first run trains the champion after them. They count towards
`champions_per_lineage` and must decide at the difficulty's interval. Set the list when the
lineage begins: a champion number the lineage already holds is not copied again, and a run
whose list differs from the one its lineage began with is refused:

```yaml
difficulties:
  - name: hard
    decision_steps: 1
    start_models: [ppo_gen_000, ppo_gen_001, ppo_gen_002]
```

A snapshot is gated each `snapshot_interval` on the same seeded games until one passes, so
a pass favours a lucky snapshot. Measure a promoted champion again with `model gate` and
another `seed` before relying on it.

### Balancing the difficulties

Each lineage's champions are judged only against their own lineage and the rule-based bot,
so nothing there says whether medium beats easy, or by how much. The **balance evaluation**
does: `model balance` plays the easy, medium and hard champions against each other, 1v1, and
compares the harder bot's decisive win rate in each **pairing** with a target: 0.75 for
medium against easy, 0.75 for hard against medium and 0.90 for hard against easy, each
± 0.05. Run it on the champions registry the pipelines made, against a server with
`TRAINING_STEP_API_ENABLED=true`:

```bash
uv run python -m bot.cli model balance --config config/balance.yaml \
    --registry checkpoints/pipeline/champions \
    --server http://localhost:<backend port> --report balance.json
```

Each difficulty plays its newest champion, or the one `--easy`, `--medium` or `--hard`
names. Each pairing is played from both sides, the harder bot as the agent in half its
episodes, and an episode goes to the bot left alive, whatever killed the other; both dying
in one step, and the step limit, are draws. Each pairing gets a verdict from the 95% Wilson
interval of its rate: `on_target` (inside the band), `too_high`, `too_low`, or
`inconclusive` (across an edge, or no decisive episode). The command prints a line per
pairing, a table, each difficulty's signal (positive is too strong, negative too weak) and a
recommendation: `train <difficulty>` or `downgrade <difficulty>`, naming the earlier
champion to play, sometimes with an alternative, or that the pairings contradict each other.
It exits 0 when every pairing is on target, 1 otherwise and 2 on an error.
[config/balance.yaml](config/balance.yaml) documents the targets, tolerance, episodes and
rooms. A run at the defaults is 10,752 episodes and cannot be resumed; a config naming one
pairing in `targets` remeasures only that one. An `inconclusive` pairing needs more
`episodes`.

Acting on the report changes one difficulty at a time, then runs the evaluation again:

- **Downgrade**: ship the earlier champion the report names in place of the one played (see
  Shipping a model below), and pass it to `--<difficulty>` on the next run. The evaluation
  replaces no champion itself.
- **Train a `complete` lineage further**: raise `champions_per_lineage` in a copy of the
  pipeline config, remove `<out>/<difficulty>/lineage.json` and run the pipeline again
  without `--resume`. It adopts the champions already registered and trains the next one.
- **Train a `plateau` lineage further**: the same, with a larger `budget_decisions` too.
  This restarts its last run from its newest champion and deletes that run's directory,
  `<out>/<difficulty>/challenger-<k>/`, so copy it somewhere first if you want to keep it.
- When a champion is too strong and the one before it too weak, no champion of that lineage
  fits: keep the one closer to its band, or train the other difficulties instead.

See `docs/architecture/bot/balance.md` for every rule.

### Which inputs a model uses

The **hiding test** plays a model 1v1 against an unmodified copy of itself while one group of
its inputs is set to 0, and reports how far its decisive win rate falls below the row that
hides nothing. A group the model relies on costs it matches:

```bash
uv run python -m bot.cli model hiding-test ppo_gen_002 --registry models \
    --server http://localhost:<backend port> --report hiding.json
```

`--group items --group terrain` plays only those groups, beside `nothing`, which is always
played. The groups are `items`, `powers`, `hazards`, `room_effects`, `mechanics` (those four
together, and other players' `cloaked`), `arrows` and `terrain`. The default is 1,792 matches per group on every map and
scenario, which shows a difference of about 3.3 points or more; a smaller one, and one in a
mechanic that hardly came up (the second table), stays invisible. With seven groups about
one table in three shows a difference by chance, so repeat a surprising row with another
`--seed`. A one-life match often ends before the first item drops, so
`--kill-target 5` plays matches with respawns to that many kills instead, without sudden
death. It is a diagnostic: it records nothing, and no gate reads it. See
`docs/architecture/bot/hiding-test.md` for the groups and every column.

### Shipping a model

A **shipped model** is a trained model in [models/](models/), which the image of the Bot
Service contains. Live bots can play only these in a deployment. Three ship, one per
difficulty: the champions 0, 1 and 2 of one lineage of
[config/mechanics.yaml](config/mechanics.yaml), which decides every 80 ms (4 ticks),
registered here as `ppo_gen_000`, `ppo_gen_001` and `ppo_gen_002`.
[models/difficulties.yaml](models/difficulties.yaml) has easy play `ppo_gen_000`, medium
`ppo_gen_001` and hard `ppo_gen_002`. Each passed the champion gate, whose results its
metadata records: it beats the rule-based bot in one life and first to 5 kills, and every
combination of the easier models. In a balance evaluation of 3,584 one-life matches a
pairing, medium won 70% of its decided matches against easy, and hard 63% against medium and
77% against easy, which is less than the 75%, 75% and 90% that evaluation aims for. A
difficulty is here a champion of one lineage rather than a decision interval. Each was copied
with its difficulty and champion 0 as tags, as the first champion of a difficulty is, so that
`bot model balance` and `bot model list` treat it as its difficulty's champion.
To add a model, copy it from the registry it was trained in, and commit the result in a PR
of its own.

Before shipping champions, run the balance evaluation above on the ones about to ship
(name each with `--easy`, `--medium` and `--hard`), so the difficulties a player can choose
are in step. Then copy each one:

```bash
uv run python -m bot.cli model copy <model id> --registry <training registry> --to ./models
```

The copy keeps its ID and metadata. `.gitattributes` puts each `model.zip` in `models/` in
Git LFS, so `git add` stores it there with no extra step, and the image build needs the LFS
objects: it fails, naming the file, when a `model.zip` is an LFS pointer.
`tests/unit/service/test_shipped_models.py` fails if a model in `models/` does not load or
does not fit the live game, so replace or remove it after a change to the observation or
the controls. It also checks that the difficulty map has each difficulty play a shipped
model of that difficulty, and that by their recorded gates each model beats the rule-based
bot and every easier model, so a PR that changes a model or the map keeps the order. Two
things to know before adding one:

- Loading a model can run code from its file. Add only models trained by this project.
- Each model is in the image and fetched by every job that builds it. A model of two layers
  of 256 is about 6 MB.

To ship a model as a difficulty, name its ID in
[models/difficulties.yaml](models/difficulties.yaml) in the same PR, as the entry of `easy`,
`medium` or `hard`:

```yaml
hard:
  bot_type: neural_network
  model_id: <model id>
```

The Bot Service plays that model for every bot added with the difficulty. It does not start when
the file names a model that does not load, so change the entry before you remove its model.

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
to use a GPU. The CUDA build of torch (CUDA 13.2) needs NVIDIA driver 580 or later:
with an older driver torch finds no GPU, and `auto` trains on the CPU.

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
# Run lint, format and typecheck (not the tests)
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
uv run python -m bot.cli model evaluate <id>            # Win rate (95% CI), wins and losses by cause and each cause's share, over 100 one-life episodes vs stationary
uv run python -m bot.cli model evaluate <id> --opponent rule_based --config config/training.yaml  # On the config's maps, items and hazards
uv run python -m bot.cli model evaluate <id> --opponent rule_based --episodes 200  # vs the rule-based stage
uv run python -m bot.cli model evaluate .training_runs/<run-id>/checkpoints/checkpoint_2000000.zip --episodes 200  # Evaluate a checkpoint
uv run python -m bot.cli model evaluate <checkpoint>.zip --decision-steps 3  # A checkpoint trained at 3 decision steps (a registry model plays at the interval it records)
uv run python -m bot.cli model evaluate <id> --opponent <other-id> --episodes 200  # vs another registry model
uv run python -m bot.cli model evaluate <id> --opponent <other-id> --num-opponents 2  # free-for-all against two of them; the last one standing wins
uv run python -m bot.cli model evaluate <id> --opponent <id-a>,<id-b>  # free-for-all against two different opponents
uv run python -m bot.cli model gate <id> --previous <id-a>,<id-b> --config gate.yaml  # The champion gate: every cell, pass or fail (exit 0 or 1)
uv run python -m bot.cli model gate <id> --config gate.yaml --report gate.json  # Champion 0's gate, its cells also written as JSON
uv run python -m bot.cli model hiding-test <id> --registry models --report hiding.json  # Which inputs it uses: win rate against itself with one group of them hidden at a time
uv run python -m bot.cli model balance --config config/balance.yaml --registry <champions>  # Easy, medium and hard champions against each other: verdicts and what to change (exit 0 when balanced)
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
