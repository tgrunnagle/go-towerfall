# CLI, configuration and dashboard

> **Covers**: The configuration models, the `bot` CLI and its commands, and the dashboard.
>
> **Code**: [`bot2/src/bot/config/`](../../../bot2/src/bot/config/),
> [`bot2/src/bot/cli/`](../../../bot2/src/bot/cli/),
> [`bot2/src/bot/cli/commands/`](../../../bot2/src/bot/cli/commands/),
> [`bot2/src/bot/dashboard/`](../../../bot2/src/bot/dashboard/),
> [`bot2/src/bot/cli/utils/`](../../../bot2/src/bot/cli/utils/),
> [`bot2/src/bot/training/curriculum_config.py`](../../../bot2/src/bot/training/curriculum_config.py),
> [`bot2/src/bot/atomic_file.py`](../../../bot2/src/bot/atomic_file.py)
>
> **Related**: [Training orchestration, self-play and opponents](training.md), [Model registry and
> metrics](registry.md), [bot2 overview, directory tree and data flow](overview.md)

## Configuration (`config/`)

| Reference | Description |
|-----------|-------------|
| [ppo_config.py](../../../bot2/src/bot/config/ppo_config.py) | `PPOCoreConfig` - Algorithm parameters |
| [ppo_config.py](../../../bot2/src/bot/config/ppo_config.py) | `NetworkConfig` - `MlpPolicy` kind (`mlp` or `slots`), hidden sizes, activation, orthogonal init; `policy_kwargs()` |
| [ppo_config.py](../../../bot2/src/bot/config/ppo_config.py) | `TrainingConfig` - Device, advantage normalization, target KL |
| [ppo_config.py](../../../bot2/src/bot/config/ppo_config.py) | `PPOConfig` - Complete config with YAML support |
| [ppo_config.py](../../../bot2/src/bot/config/ppo_config.py) | `to_sb3_kwargs()` - SB3 `PPO` arguments, one per field |

Every `PPOConfig` field maps to an argument of SB3's `PPO`; unknown keys are rejected, so a config
in an older shape fails instead of being ignored. Total timesteps, the seed, logging and checkpoint
intervals live on `OrchestratorConfig`. A lineup spec's `network` is a `NetworkConfig`, for a run
that starts from a new network, and its learner takes `PPOConfig`'s defaults for the PPO settings
the spec leaves out.

`bot2/config/` also holds the YAML files the scripts and the CLI read: `training.yaml` and
`curriculum.yaml`, `pipeline.yaml` and `mechanics.yaml`, the [champion
pipeline](evaluation-and-champions.md#champion-pipeline-trainingchampion_pipelinepy)'s configs,
`network_base.yaml`, the [lineup spec](lineups.md) that networks are compared with in equal runs, and
`balance.yaml`, the [balance evaluation](balance.md)'s config, which `bot model balance --config`
reads.

**Device.** `TrainingConfig.device` defaults to `cpu`; `cuda` and `auto` (CUDA when present) stay
valid, a run resumed with `--run-id` keeps the value it recorded, and `--checkpoint` takes the
`--config` file's, else `cpu`. A CLI training process whose model is on the CPU sets PyTorch to
**one thread** (`CPU_TRAINING_THREADS` in
[run_session.py](../../../bot2/src/bot/cli/run_session.py)). Both are because the default network is
small: on a 24-thread machine with an RTX 5090, one 8,192-step iteration took 25.3 s on the GPU,
13.8 s on the CPU with 24 threads and 9.8 s with one, and three runs at once took 17.0 s each with
24 threads each against 9.7 s with one each. A larger network may repay more threads (at 256x256,
four were about 8% faster than one).

**Configuration hierarchy:**
```
OrchestratorConfig
├── PPOConfig (core, network, training: SB3 PPO arguments)
├── MetricsLoggerConfig
├── OpponentSampling
└── TrainingGameConfig
```

---

## CLI (`cli/`)

| Reference | Description |
|-----------|-------------|
| [main.py](../../../bot2/src/bot/cli/main.py) | Main Typer application entry point |
| [commands/train.py](../../../bot2/src/bot/cli/commands/train.py) | Training commands (start, resume, status, stop, running, list) |
| [commands/curriculum.py](../../../bot2/src/bot/cli/commands/curriculum.py) | `train curriculum` commands (start, resume, status) |
| [commands/model.py](../../../bot2/src/bot/cli/commands/model.py) | Model registry commands (list, show, compare, evaluate, gate, hiding-test, balance, copy, export, delete); `hiding-test` runs the [hiding test](hiding-test.md) (`bot.training.hiding_test`) and `balance` the [balance evaluation](balance.md) (`bot.training.balance`) |
| [commands/config.py](../../../bot2/src/bot/cli/commands/config.py) | Config commands (validate, generate, show, diff) |
| [dashboard/cli.py](../../../bot2/src/bot/dashboard/cli.py) | `dashboard` commands (generate, summary, compare), see [Dashboard](#dashboard-dashboard) |
| [utils/](../../../bot2/src/bot/cli/utils/) | `output.py` and `progress.py`, the commands' tables, messages and progress display |
| [run_session.py](../../../bot2/src/bot/cli/run_session.py) | `RunSession` - Trains one run from start to final state; spawns background trainers |
| [run_tracker.py](../../../bot2/src/bot/cli/run_tracker.py) | Training run records, the trainer lock and stop requests |
| [curriculum_session.py](../../../bot2/src/bot/cli/curriculum_session.py) | `CurriculumSession` - Trains a curriculum's steps in order, checks gates, resumes |
| [curriculum_tracker.py](../../../bot2/src/bot/cli/curriculum_tracker.py) | Curriculum records and their lock |
| [curriculum_config.py](../../../bot2/src/bot/training/curriculum_config.py) | `CurriculumFile`, `CurriculumStep` - The curriculum file and its checks |

**Entry point:** `python -m bot.cli` (`uv run python -m bot.cli` from `bot2/`). The package installs
no `bot` script: in this document `bot ...`, such as `bot train start`, is shorthand for
`python -m bot.cli ...`.

`train start` takes `--config/-c`, `--num-envs/-n`, `--timesteps/-t`, `--server/-s`,
`--opponent/-o`, `--init-model-id`, `--checkpoint-dir`, `--registry`, `--seed` and
`--background/-b`. An `--opponent`, on `train start` or `train resume`, clears the config's
`opponent_model_id`; on `train resume`, an `--opponent` other than `self_play` also clears
`init_model_id`. `train running` lists the runs that have a trainer, with process ID, progress and
elapsed time; `train list` lists recent runs and their state (`--limit`, `--status`).
`config generate --preset default|quick|full` writes a config file, and `config diff` compares two.
`model list --generation/-g` filters by generation, `model delete --force` skips the confirmation,
and `model export --output` names the file.

**Runs.** A **run** is one training with its resumes, named by a run ID. `train start` and
`train resume --checkpoint` each make one, and a [curriculum](training.md#opponents) one per step.
Its **run directory**, `.training_runs/<run-id>/` under the directory the CLI is run from, holds its
record (`run.json`), its log (`train.log`), its trainer's lock (`trainer.lock`), a stop request if
one was made (`stop.request`) and, by default, its checkpoints (`checkpoints/`) and metrics
(`checkpoints/metrics/`), so runs going on side by side share no file. A save writes a temporary
file and renames it over the record; Windows refuses to replace a file another process has open, so
saves and reads retry for a few seconds on `PermissionError`
([atomic_file.py](../../../bot2/src/bot/atomic_file.py)). `train start` and
`train resume --checkpoint` take `checkpoint_dir` and `registry_path` from the command-line option,
else the config file, else the default (the run directory's `checkpoints`, and `./model_registry`).
Runs may share a registry, apart from self-play runs, which need one of their own; the runs of one
curriculum share one by design, self-play included. Deleting a run directory discards the run.

**Trainer.** A run's **trainer** is the process that is training it. Every trainer, for a new or
resumed run, in the foreground or background, is one `RunSession`. A run is recorded as `pending`
until a trainer takes its first environment step, then as `running`, and the trainer records the
final state: `completed`, `stopped` or `failed`. The record holds the trainer's process ID from when
it takes the run until it ends. While the trainer lives, nobody else writes the record.

**The lock is the sign of life.** The trainer holds a file lock on `trainer.lock` for as long as it
lives, and the operating system releases it when the process ends, however it ends. `train status`,
`running`, `list` and `resume`, `train stop` without `--run-id`, and `train curriculum status` and
`resume` record a run as `failed`, with its last checkpoint kept, if its record names a trainer but
its lock is free. They read the record again while they hold the lock, so a trainer that has just
ended keeps its final state. A pending run without a process ID is still starting and is left alone,
but `train resume --run-id` accepts it, in case its trainer died before it took the run; if both
trainers come, one takes the run and the other is refused. Each start or resume records an attempt
ID on the run, so a command whose trainer ends before it takes the run fails the run only if no
other attempt has queued it too. A run whose lock is held cannot be resumed. Testing a lock means
taking it for a moment, so a starting trainer retries for a few seconds, and commands that test
locks take turns through `.training_runs/checks.lock`. File locks can be unreliable on network
drives: keep run directories on a local disk.

**Stop request.** `train stop` writes a **stop request**, the file `stop.request` in the run
directory. The trainer looks for it at most once per second, while it steps, then stops as
`TrainingOrchestrator.stop()` does: after the current step (an evaluation or PPO update in progress
ends first), with a checkpoint and no registered model. `train status` shows `stopping` until the
trainer has ended. SIGTERM, where there is one, and a first Ctrl-C stop the trainer in the same way
but write no request, so `train status` does not show `stopping` then; a second Ctrl-C ends training
at once, and the run is `stopped` at its last checkpoint. A trainer removes a leftover request after
it has taken the lock and before it records its process ID, and `train stop` is refused until that
ID is recorded, so no request is lost. `train stop --force` kills the trainer, which it identifies
by a held lock and a recorded ID, waits for it to end, and records the run as `stopped`.

**Log.** Every run appends the `bot` logger's INFO records to `train.log`, resumes included. The
root logger is not used, because `httpx` logs every request, one per environment step. A background
trainer's stdout and stderr go to the same file, but those of a curriculum's background process go
to its `curriculum.log`. In the foreground, warnings and errors are shown on the terminal too.
`train start --background` and `train resume --background` return once the run is `running`. If it
fails first they exit non-zero and print the end of the log. A resumed run that completes with no
step left to take is reported as ended, with exit code 0. After 60 seconds they return, say that the
run is still starting and name the log.

**Curricula.** `train curriculum start FILE` trains a [curriculum](training.md#opponents) in one
process, each step through a `RunSession` of its own. The YAML file names the base training config
(`config`, relative to the file) and lists the `steps`, each with `opponent`, `timesteps` and
optionally `min_win_rate`, its curriculum gate. A step's run takes the base config with its own opponent and
total steps, and has a run directory like any other. The first step starts from the base config's
`init_model_id`, if it is set, and each later one from the model the one before it registered last;
in self-play that is the last snapshot. `--server`, `--seed` and `--background` work as on
`train start`; `--registry` replaces the curriculum's own registry.

The file is checked whole before any run is created. Refused are unknown keys, an unknown opponent,
an empty list, a base config that sets `opponent_model_id`, an `init_model_id` that the named
registry does not hold, a gate above the bound that `eval_episodes` wins in as many episodes would
show (0.963 for 100 episodes), and a self-play step with fewer steps than `snapshot_interval` if it
has a gate or another step follows it, since it could end without a model.

A curriculum's directory, `.training_curricula/<curriculum-id>/`, holds its record
(`curriculum.json`), its lock (`curriculum.lock`), the log of background processes
(`curriculum.log`; each run writes its own log too) and, unless `--registry` names another, its
registry (`registry/`), so self-play meets only this curriculum's models. The base config's
`registry_path` and `checkpoint_dir` do not apply. The record holds the checked steps, the whole
base config and each started step's run ID, so editing either file does not change a curriculum
under way.

A run that fails or a gate that is not passed ends the curriculum as `failed`, with a non-zero exit
code. Stopping the current run, by `train stop`, SIGTERM or Ctrl-C, ends it as `stopped`, also when
the request comes during the run's final evaluation, when the run itself still completes.
`train stop --force` kills the curriculum's process with the run, so the curriculum shows as
`INTERRUPTED`; it can be resumed in the same way. `train curriculum resume ID` skips the steps that
have passed, checks the gate of a completed run that was not checked yet, resumes an unfinished run
from its checkpoint (or starts it again if it has none), and goes on. `--server` replaces the
recorded server, for that run and later ones. A curriculum that a live process holds, whose current
run another process trains, that has completed, or that failed a gate is refused. To go on from a
model that failed its gate, start a new curriculum whose base config sets `init_model_id` to it,
with `--registry` naming its registry. `train curriculum status ID` lists the steps with their run,
state, progress, win rate and gate, and shows a curriculum whose process died as `INTERRUPTED`.

---

## Dashboard (`dashboard/`)

| Reference | Description |
|-----------|-------------|
| [cli.py](../../../bot2/src/bot/dashboard/cli.py) | Dashboard CLI commands |
| [data_aggregator.py](../../../bot2/src/bot/dashboard/data_aggregator.py) | Metrics aggregation from files |
| [models.py](../../../bot2/src/bot/dashboard/models.py) | Dashboard data structures |
| [visualizer.py](../../../bot2/src/bot/dashboard/visualizer.py) | Chart generation (matplotlib, `Agg` backend) |

---
