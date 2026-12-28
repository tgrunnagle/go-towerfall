# Evaluation and champion pipeline

> **Covers**: The champion pipeline and its lineages, policy evaluation and play counts.
>
> **Code**:
> [`bot2/src/bot/training/champion_pipeline.py`](../../../bot2/src/bot/training/champion_pipeline.py),
> [`bot2/scripts/train_pipeline.py`](../../../bot2/scripts/train_pipeline.py),
> [`bot2/config/pipeline.yaml`](../../../bot2/config/pipeline.yaml),
> [`bot2/config/mechanics.yaml`](../../../bot2/config/mechanics.yaml),
> [`bot2/src/bot/training/policy_rollout.py`](../../../bot2/src/bot/training/policy_rollout.py)
>
> **Related**: [Champion gate](champion-gate.md), [Lineup trainer](lineups.md), [Model registry and metrics](registry.md), [Training
> orchestration, self-play and opponents](training.md), [Balance evaluation](balance.md),
> [Hiding test](hiding-test.md)

## Champion Pipeline (`training/champion_pipeline.py`)

| Reference | Description |
|-----------|-------------|
| [champion_pipeline.py](../../../bot2/src/bot/training/champion_pipeline.py) | `PipelineConfig`, `load_pipeline_config()`, `ChampionPipeline`, `challenger_lineups()` - The champion pipeline |
| [recipe.py](../../../bot2/src/bot/training/recipe.py) | `NOT_RECIPE`, `recipe_settings()`, `recipe_fingerprint()`, `changed_settings()` - The recipe and its fingerprint |
| [train_pipeline.py](../../../bot2/scripts/train_pipeline.py) | The script that runs a pipeline config |
| [pipeline.yaml](../../../bot2/config/pipeline.yaml) | The pipeline config, with the defaults |
| [mechanics.yaml](../../../bot2/config/mechanics.yaml) | The config that trains the shipped bots: one lineage of three champions |

The lineup trainer registers every snapshot, whatever its strength. The champion pipeline trains a
line of models that each beat the last, for one difficulty per run. Difficulty, champion and
champion gate are as [Champion gate](champion-gate.md) defines them; run, snapshot,
seat, lineup and lineup spec as the [Lineup Trainer](lineups.md#lineup-trainer-traininglineups)
does. Its own terms:

- **Lineage**: the champions of one difficulty, in order from champion 0.
- **Challenger run**: one lineup trainer run that tries to produce the next champion of a lineage.
  It stops at the first snapshot that passes the champion gate.
- **Champion pipeline**: the process that trains one difficulty's lineage. Pipelines of different
  difficulties may share an output directory and run at once (`ChampionPipeline`, run by
  `scripts/train_pipeline.py <config> --difficulty <d> --url <server> [--url <server> ...] --out <dir> [--resume]
  [--device <d>]`, which gives torch 2 threads, as the worker processes are the parallelism, and
  quiets `httpx`'s log to warnings).

**The pipeline config** (`PipelineConfig`, read with `yaml.safe_load` and validated by Pydantic with
`extra="forbid"`, `load_pipeline_config`) holds `recipe_version` (required, an integer from 1; see
"The recipe" below), `difficulties` (the difficulties a run may train,
each a `name`, `easy`, `medium` or `hard`, its `decision_steps`, optional `gate` values laid
over the pipeline's gate for it only, and optional `start_models`), `champions_per_lineage` (default 5), `budget_decisions`
(default 30,000,000), `seed` (default 0; a run's seed is `seed + 1000 × i + champion`, where `i` is
its difficulty's place in `easy`, `medium`, `hard`, whatever the config lists, so for a config
listing all three in that order it is 1,000 per difficulty before its own), `scenarios` (a
[`ScenarioSpec`](gym.md#stepped-vector-environment-gymstepped_envpy) that every run's rooms and
every gate draw), `gate` (the `GateConfig` defaults, without `scenarios`) and `challenger`, the
template of every run's lineup spec: a lineup spec without the fields the pipeline sets
(`init_model_id`, `lineups`, `seed`, `gate`, `decision_steps`, `planned_steps`, `stop_step`,
`scenarios`, `recipe` and the fixed room settings `scenarios` replaces), whose `network` is champion 0's new network.
An unknown key, a difficulty outside the three, a difficulty listed twice, a `4 × decision_steps`
above 50, a gate override that does not make a gate config, a template field the pipeline sets, or a
template that does not make a valid spec for champion 0 or a later champion is refused with
`PipelineConfigError`, naming the file and the field, before any room is created. The config is
validated whole, so one file serves the runs of every difficulty it lists. `--difficulty` (required:
`easy`, `medium` or `hard`) names the run's difficulty; one the config does not list is refused
before `--out` is touched, naming it and the config file, and the script exits 2.
[bot2/config/pipeline.yaml](../../../bot2/config/pipeline.yaml) is the maintainer's pipeline: easy
at 6 decision steps (480 ms), medium at 3 (240 ms) and hard at 1 (80 ms).
[bot2/config/mechanics.yaml](../../../bot2/config/mechanics.yaml) trains one lineage of three
champions, the shipped easy, medium and hard bots, at 1 decision step (80 ms), with a budget of
200,000,000 decisions for champion 0 and 80,000,000 for the others. Champion 0 is a new `slots` network that starts by
[imitation](lineups.md#lineup-trainer-traininglineups), and the gate has `combinations` and a
`rule_based` threshold in its `kill_target` block. It has `recipe_version` 3 and `pipeline.yaml` 2.
Both have a `kill_target` block (first to 5 kills, at most 120 s) whose [reward](gym.md#reward-function-gymrewardpy) pays for items and arrows held and charges
time and self-landings, `item_drop_interval_sec: 3`, and a kill-target cell in the gate. A match
stalled to its limit returns less than one lost 4 to 5 in half the time.

**The gate keeps the server's item timing.** `item_drop_interval_sec` is a field of the challenger's
template, not of `GateConfig`: the challenger's rooms with items drop one every 3 s, so it meets many
more of them, while the gate's rooms ask for no interval and keep the server's 10 s. The gate judges
a model on the matches it will play live.

**Start models.** A difficulty's `start_models` are shipped models (IDs in `bot2/models/`), oldest
first, that begin its lineage: they are copied into the champions registry as champions 0, 1 and so
on, and the first run trains the champion after them. A number the registry already holds a champion
of is skipped, so a later start copies nothing again, and one cut short is finished. `lineage.json`
records the list. Before anything is copied, `PipelineStateError` refuses a model that is not
shipped or whose `decision_ticks` is not the difficulty's, a list other than the recorded one, a
held champion whose file is not a copy of the model at its number, and, for a `lineage.json` without
the record (an older one), a list with a model not yet held. One listed twice, or more of them than
`champions_per_lineage`, is a config error.

**The recipe** is the settings that decide how a lineage's models are trained: every field of champion
0's lineup spec apart from `NOT_RECIPE` (the gate, seed, budget, rooms per worker, workers per lineup, intervals,
evaluations, notes, lineups and starting model), so a field added to the spec is in it unless listed
there. `recipe_version` numbers it. The **fingerprint** is the SHA-256 of the settings that differ
from their default, as sorted JSON, so a setting added to the code later leaves it as it was, and a
default changed in the code is not seen by it.
Both go into each run's `spec.yaml`, and from there into its snapshots' and champion's
[metadata](registry.md#model-registry-trainingregistry). `lineage.json` records them for each
champion, with the settings. Every start compares the config with the newest recipe recorded, the
current run's if `--resume` continues one, else the newest champion's, before anything is written
(`_check_recipe`); a refusal is a `PipelineStateError`:

| Found | Result |
|---|---|
| Same version, same fingerprint | Goes on |
| Same version, another fingerprint | Refused, naming each changed setting with its old and new value |
| Lower version | Refused |
| Higher version, no unfinished run | Goes on; the next champion records the new recipe |
| Higher version, a run unfinished | Refused, naming the run's directory: finish it on the old config, or delete it |
| `network` differs from the newest champion's (or an unversioned champion 0 run's), at any version | Refused: it needs a new lineage |
| No recipe recorded (an older lineage) | Goes on, and records the recipe of each run it starts; a run it resumes stays unversioned |

An unfinished run is one with a checkpoint and no snapshot that passed: without a checkpoint it is
started again, and one that passed is promoted under its own recipe. Its passing snapshot, and start
models still to be copied, count as champions here. A champion's settings come from its run's
`spec.yaml`; without it, the refusal says that they were not recorded.

**The runs.** The pipeline runs challenger runs of its difficulty until its lineage ends.
Run *k* of a difficulty, for its champion *k*, lives in `<out>/<difficulty>/challenger-<k>/`: its
checkpoints, its gate reports in `gates/`, its spec in `spec.yaml` (named
`<difficulty>-champion-<k>` in its snapshots' metadata), and its scratch registry in `registry/`,
which starts as a copy of its lineage's champions (`copy_model`), so the lineage plays only its own
champions and each run has a registry of its own, as "the pool is the registry" needs. Its spec is
the template with the difficulty's `decision_steps`, the scenarios, its seed, its lineups, its recipe, and a
`gate` of the difficulty's gate config and the lineage's newest three champions, newest first. Its
stop step is `budget_decisions` (after champion 0 `later_budget_decisions`, if set) past its starting model's steps, which is also its planned step,
where its schedules end. Each lineup has one seat unless noted (`challenger_lineups`):

| Run | Starts from | Lineups |
|---|---|---|
| Champion 0 | A new network of the template's `network` | `[stationary]`, `[rule_based]`, `[rule_based_varied]`, and a free-for-all of two `[rule_based_varied]` seats |
| Champion *k* | Champion *k*-1 | `[latest]`, a seat listing champions *k*-1 to *k*-3 that exist, `[pool]`, `[rule_based_varied]`, and a free-for-all of seats `[champion k-1]` and `[pool]` |

With a `kill_target` block in the template (see [Lineup
Trainer](lineups.md#lineup-trainer-traininglineups)) a run plays its lineups to the kill target,
except those of a format its gate plays, and a gate with `combinations`, which plays free-for-alls of
up to three opponents and 2v2, gives a run after champion 0 three more lineups:

| Run | Kill target | One life or last standing |
|---|---|---|
| Champion 0 | `[stationary]`, `[rule_based]`, `[rule_based_varied]` | the free-for-all |
| Champion *k* | `[latest]`, `[pool]`, `[rule_based_varied]` | the previous champions' seat, the free-for-all |
| Champion *k*, gate with `combinations` | `[latest]`, `[pool]`, `[rule_based_varied]`, the free-for-all of `[champion k-1]` and `[pool]` | the previous champions' seat, `[rule_based]`, a free-for-all of `[champion k-1]`, `[champion k-2]` (*k*-1 without one) and `[pool]`, and 2v2 with teammate `[latest]` against `[champion k-1]` and `[pool]` |

With `imitation` in the template, champion 0's `[stationary]` lineup is `[rule_based]` for one life
instead, and later runs, which start from a model, do not imitate. The one-life `[rule_based]` lineup
keeps up what the gate's first cell asks: without one in its mix, a run gets better first to 5 and
against the champions, and worse at one life against the rule-based bot.

Without the block, `combinations` does not change the lineups. The block is part of the recipe, but
the gate and the lineups are not, so adding `combinations` beside the block, or taking it away,
changes the lineups of the next champions under the same `recipe_version`: raise the version by hand
to mark it. With the block, scenarios with sudden death `on` are refused.

**Promotion** registers the passing snapshot in `<out>/champions/`, the champions registry every
difficulty shares so IDs never collide, as that registry's next generation (`register_copy`). Its
metadata carries `difficulty`, `champion` (its number in the lineage), the snapshot's
`decision_ticks` (`4 × decision_steps`), its evaluations (the gate's cells) and training metrics,
and in `notes` the source run (relative to `--out`) and snapshot ID, before the spec's notes. The
gate report is first copied to `<out>/champions/<difficulty>-<k>.json`. A second promotion of the
same difficulty and number is refused with `PromotionError`.

**How a lineage ends.** `complete` after `champions_per_lineage` champions, `plateau` when a run
after champion 0 spends its budget without a pass, or `failed` when champion 0's run does. The exit
code is the lineage's (`PipelineExit`): 0 when it has its champion 0 (`complete` or `plateau`), 1
when it ended `failed`, 2 when the config, the arguments or the output directory refuse the run, and
3 when it was stopped. The script prints the lineage's champions and end.

**State.** Each difficulty keeps its state, lock and stop file in `<out>/<difficulty>/`, beside its
challenger runs. `lineage.json`, replaced whole on each change, records the lineage's champions
(their IDs in the champions registry), end, start models and recipes; while `end` is unset, the current run is challenger
`len(champions)`. A pipeline holds `<out>/<difficulty>/pipeline.lock` (a `filelock` lock) while it
runs, so a second pipeline of the same difficulty on the same `--out` is refused with
`PipelineLockedError`, naming the difficulty; one of another difficulty starts. A difficulty whose
`lineage.json` exists is refused without `--resume`, naming the file; other difficulties' state does
not count. An `--out` holding a `pipeline.json`, the state of the earlier pipeline that trained
every difficulty in turn, is refused, naming the file: nothing is migrated.

**Parallel runs.** Pipelines of different difficulties may run at once in one `--out`. They share
the champions registry, where `register_copy` chooses the next generation under the registry's file
lock, so champions promoted at once get distinct IDs, and each lineage plays only its own champions,
from a fresh champion 0, so no lineage depends on another. Give each run its own game server, such as
a `task compose DEPLOY_NAME=<difficulty>` deployment for its `--url`: a run on `pipeline.yaml`
uses 4 × 32 + 16 = 144 stepped rooms for champion 0 and 5 × 32 + 16 = 176 after, and one server
holds at most 256 ([HTTP API](../backend/http-api.md)). Eight lineups, with `kill_target` and
`combinations`, fit only with a `rooms_per_worker` of at most 30 (8 × 30 + 16 = 256). A run with
more workers takes several servers, a `--url` for each: `mechanics.yaml` has 3 workers per lineup, 720
rooms from champion 1 on, for 4 servers.

> **Warning.** Upgrade every checkout that uses an `--out` before using it with this layout. A
> checkout from before recipes refuses a `lineage.json` that has them, as an unknown key. A still
> older checkout locks only `<out>/pipeline.lock` and finds no `pipeline.json`, so it
> takes no per-difficulty lock, starts fresh, and deletes the challenger directories of runs that
> are live (as [Model Registry](registry.md#model-registry-trainingregistry) warns for its index
> change).

**Stopping and resuming.** A `STOP` file in `<out>/<difficulty>/` is passed on to that difficulty's
current run (its `stop_file`), which stops at the next step, or cuts its gate short, and saves a
checkpoint; the pipeline then exits 3. Other difficulties' runs go on: stopping all three is three
files. A `STOP` file there when a pipeline starts is refused, so remove it first, and so is a
leftover `<out>/STOP`, which no pipeline reads, naming the per-difficulty path. Every start, not
only `--resume`, first adopts any champion of its difficulty in the champions registry that `lineage.json` does not list
(left by a stop between registering a champion and recording it), so it is not promoted again;
another difficulty's champions are neither adopted nor an error. So a fresh lineage in an `--out`
whose champions registry already holds champions of its difficulty continues from them. `--resume`
then continues the current run
from its newest checkpoint, or promotes its passing snapshot if one was registered before the stop;
a run whose newest checkpoint is at its stop step (stopped in its last rollout) has spent its
budget, and ends its lineage without training; a run with no checkpoint is started again in a fresh
directory. Every later run starts fresh. A `lineage.json` that does not parse (`PipelineStateError`,
naming the file), a second promotion and a file that cannot be written exit 2, with the error.

## Evaluation (`training/policy_rollout.py`)

| Reference | Description |
|-----------|-------------|
| [policy_rollout.py](../../../bot2/src/bot/training/policy_rollout.py) | `run_policy_episodes()`, `PolicyEvaluation` - Play and summarise episodes: outcomes, win rate, decisive win rate, Wilson intervals, play counts, and each episode's scenario |

`bot model evaluate <id>` loads the SB3 model (a registry model ID, or the path of an SB3 checkpoint
such as `checkpoint_2000000.zip`, so a model can be evaluated at a chosen step count) and plays it
at its decision interval: a registry model at the `decision_ticks` its metadata records, in steps of
`--ticks-per-step` (default 4), which must divide it or the model is refused; a checkpoint, whose
interval nothing records, every `--decision-steps` server steps (default 1; refused for a registry
model). It prints the interval it played at, and an `--opponent` model plays at its own interval,
refused as above if `--ticks-per-step` does not divide it. It plays `--episodes` (default 100)
one-life episodes on `--num-envs` (default 4) stepped rooms against `--opponent`, a stage (default
`stationary`) or a registry model's ID, sampling actions from the policy. A comma-separated
`--opponent` names one opponent per seat of a free-for-all, and `--num-opponents` (1 to 3) repeats a
single one; with more than one seat the rooms play last one standing and the table adds wins without
a kill. `--seed` seeds the rooms, the opponents (each seat's with `seed + seat`) and the sampled
actions; `--max-steps` (default 750) is the step limit, whatever `--config` sets; `--registry` and
`--server` name the registry and the game server. It prints the wins,
losses, draws, the win rate and the decisive win rate with their 95% Wilson intervals, then the play
counts, the share of the episodes each cause decided (`Cause Shares`: arrow, stomp and other; draws
and wins without a kill have none), kills, deaths, K/D ratio and rewards.
`--config <training config>` creates the rooms with that config's room settings, so a model is
evaluated on the maps, items and hazards it trained on; without it the rooms play the default map
with none. It records nothing in the registry, whatever the opponent.

`bot model hiding-test <id>` says which parts of its observation a model uses, by playing it against
itself with one input group hidden at a time: see [Hiding test](hiding-test.md).

The **champion gate** judges whether a model beats the champions before it, over evaluations like
these: see [Champion gate](champion-gate.md).

**Play counts** (`PlayCounts`) say how the episodes were decided and what the agent did in them:
wins by arrow, by stomp and, in free-for-alls, without a kill (which sum to the wins), losses by
arrow, by stomp and by other (which sum to the losses; `losses_by_other` is 0 in metadata written
before it), trades, and the agent's catches, shots, dashes, and arrow and item pickups per episode
(the pickups are 0 in metadata written before them). They tell a policy that
wins by shooting from one that wins by falling on its opponent.

A registered model's metadata names the stage its final evaluation played, which for a model trained
on `rule_based_varied` is `rule_based`, so its win rate can be compared with other runs'. A
self-play snapshot has two evaluations, against `rule_based` and, when the pool has one, against
the model before it (see [Self-Play](training.md#self-play-trainingself_playpy)).
