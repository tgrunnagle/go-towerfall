# Model registry and metrics

> **Covers**: The model registry (layout, IDs, generations, formats, space checks) and metrics
> logging.
>
> **Code**: [`bot2/src/bot/training/registry/`](../../../bot2/src/bot/training/registry/),
> [`bot2/src/bot/training/metrics/`](../../../bot2/src/bot/training/metrics/),
> [`bot2/src/bot/training/metrics/writers/`](../../../bot2/src/bot/training/metrics/writers/)
>
> **Related**: [Training orchestration, self-play and opponents](training.md), [CLI, configuration
> and dashboard](cli-and-config.md), [Game client, bots and Bot Service](bots-and-service.md)

## Model Registry (`training/registry/`)

| Reference | Description |
|-----------|-------------|
| [model_registry.py](../../../bot2/src/bot/training/registry/model_registry.py) | `ModelRegistry` - Versioned model storage; `check_model_spaces()`, `check_checkpoint_spaces()`; `ModelNotFoundError`, `ModelFileMissingError`, `ModelAlreadyExistsError`, `LegacyModelError`, `ModelSpaceMismatchError` |
| [model_metadata.py](../../../bot2/src/bot/training/registry/model_metadata.py) | `ModelMetadata`, `ModelFormat`, `Difficulty`, `RecipeVersion`, `NetworkArchitecture`, `TrainingMetrics`, `OpponentEvaluation`, `PlayCounts` |
| [code_version.py](../../../bot2/src/bot/training/registry/code_version.py) | `checkout_commit()` - The commit of the checkout the process runs from |
| [storage_backend.py](../../../bot2/src/bot/training/registry/storage_backend.py) | `StorageBackend`, `RegistryIndex` - File-based persistence and the index |

**Errors:** `ModelNotFoundError` for an ID the registry does not hold, `ModelFileMissingError` (a
`FileNotFoundError`) for an entry whose model file is not on disk, `ModelAlreadyExistsError` for an
ID that is taken, `LegacyModelError` for loading a native entry, and `ModelSpaceMismatchError` (see
Space checks on load below).

**Key methods:** `register_sb3_model()`, `get_sb3_model()`, `get_metadata()`, `get_best_metadata()`,
`get_latest_metadata()`, `list_models()`, `get_next_generation()`, `check_model_files()`,
`copy_model()`, `register_copy()`, `delete_model()`, `is_better_than()` (a higher K/D ratio of its
training metrics)

**Copying:** `copy_model()` (`bot model copy`) copies a model's file and metadata to another
registry under the same ID. A target that has that ID refuses it with `ModelAlreadyExistsError`.
`register_copy(source, model_id, notes=, difficulty=, champion=)`, as the champion pipeline promotes
a champion, registers a copy of another registry's SB3 model as this registry's next generation,
under the registry's lock: the file and metadata are kept, apart from the ID, generation, file path,
registration time, notes, difficulty and champion number.

**Model ID format:** `ppo_gen_XXX`

**Layout.** A registry directory holds `index.yaml` and `models/<id>/`, which holds the model's file
(`model.zip`, or `model.pt` for a native model) and its `metadata.json`. `index.yaml` lists only the
IDs of the registry's models, in order of registration; each model's metadata is only in its own
`metadata.json`. A model directory the index does not name is not part of the registry. Listing
reads the index and then each listed model's metadata file; a listed model whose metadata file is
missing or unreadable is logged and left out (a missing model file is found only by
`check_model_files()` or loading). A model's metadata file is written before its ID enters the index, and its ID
leaves the index before its directory is removed, so the index on disk never names a model without
its metadata. A listing takes no lock, so one that overlaps a delete can still find a listed model
gone; it logs that model and leaves it out, as it does one whose metadata file cannot be read. An
`index.yaml` with no `models` list, or one that lists a model twice, is refused rather than read as
empty. A registry written before `index.yaml` has an `index.json` instead, which held a copy of
every model's metadata: it reads as it is, its models' IDs taken from it, and the first change to
its index replaces it with `index.yaml` (writing the `metadata.json` of any model that lacks one
from the old copy first). Stop every process that uses a registry before upgrading across that
change: older code locks `index.json.lock`, so it does not wait for newer code, and after the
conversion it writes an `index.json` that newer code does not read, so the model it registers would
not list (its files stay on disk).

**Generations** are assigned at registration, in order of registration, so runs can share a
registry. `register_sb3_model()` without a `generation` (as the orchestrator calls it) holds the
registry's file lock (`index.yaml.lock`) from choosing the number until the entry is in the index.
The next number is above every indexed model and every model directory on disk: a trainer killed
between writing its archive and the index leaves a directory with no entry, which does not list and
whose number is not used again. An explicit `generation` that exists raises
`ModelAlreadyExistsError`. A new registry's index is created under the same lock, and every write of
the index replaces the file whole.

**Model formats.** Each entry's `ModelMetadata.format` says how its weights are stored:

- **SB3 model** (`format: sb3`): the archive written by Stable-Baselines3's `PPO.save`, stored as
  `models/<id>/model.zip`. It is the only format that can be registered or loaded:
  `register_sb3_model(model: PPO, ...)` and `get_sb3_model(model_id, env=None)`, which returns
  `(PPO, ModelMetadata)`. Pass a vector env (or a gymnasium env) to `get_sb3_model` to continue
  training the loaded model. Without one the model is for inference, and its learning-rate schedules
  are replaced (`_INFERENCE_SCHEDULES`) instead of unpickled: the lineup trainer saves its
  `LearningRate` schedule in its checkpoints, and the Bot Service's image, which has no training
  dependencies, cannot import it. An archive of a [slot
  network](training.md#network-kinds-slot_networkpy) names the class `bot.slot_network.SlotExtractor`,
  which loading imports: a registered or shipped slot model needs that module, under that name and
  with that shape, for as long as it is to load. The module needs no training dependencies.
- **Native model** (`format: native`): a checkpoint of the in-repo network this project used before
  SB3, stored as `models/<id>/model.pt`. Every entry written before the `format` field existed
  parses as native. Native entries still parse and list (`bot model list`, `show`, `compare`);
  loading one raises `LegacyModelError`, naming the model ID and saying it predates the SB3 format.

**Space checks on load.** A model plays only with the observation and controls it was trained with,
so loading one compares its observation size and action dims with the current
`EgocentricObservationConfig().total_size` and `CONTROL_DIMS`. A model that differs, such as one
trained with an earlier layout, is refused with a `ModelSpaceMismatchError` that names the model and
gives the expected and found shapes; there is no conversion, so train a new one. `get_sb3_model()`
checks the entry's metadata before it reads any weights, and the spaces of the model itself after,
which covers the live bot and `bot model evaluate <id>`. `check_checkpoint_spaces(path)` reads the
spaces stored in an SB3 archive, for `bot train resume` and for `bot model evaluate` on a checkpoint
file. All of these compare through `check_model_spaces(name, observation_size, action_dims)`, which
raises the error. Every path checks before any game is created or joined. Such models can still be
registered, listed and compared.

`get_latest_metadata()` and `get_best_metadata()` read only the index and the metadata files, no
weights (optionally filtered to one `model_format`), and `bot model list --latest/--best` uses them.
Latest is the most recently registered; best is the highest `training_metrics.kills_deaths_ratio`,
which for a lineup or self-play snapshot comes from its rule-based evaluation.
Both formats share generation numbering, model IDs and `ModelAlreadyExistsError`.

`ModelMetadata.evaluations` is a list of `OpponentEvaluation` (opponent, how many of it played in
each room as `num_opponents`, episodes, wins, losses, draws, win rate, Wilson interval, and the play
counts as `play`); metadata written before it existed loads with an empty list, and an evaluation
written before `play` existed loads with `None` there. One without `num_opponents` had one opponent.
When the seats had different opponents, `opponent` lists them comma-separated, one per seat, as
`bot model evaluate --opponent` takes them (`ppo_gen_001,ppo_gen_002`), and `num_opponents` is the
length of the list; `opponent_label` shows it as `ppo_gen_001 + ppo_gen_002`. `teammate` names who
played the model's teammate in a 2v2 room with teams (a lineup run's evaluation with a teammate, or
`itself`, a copy of the model, in a champion gate's 2v2 cell, whose wins, losses and draws are the
whole team's), or is `None` (also in metadata written before it existed); `opponent_label` adds it
after `with`, as `rule_based x2 with latest`. `kill_target` is the kills a champion gate's
[kill-target cell](champion-gate.md#champion-gate-trainingchampion_gatepy) was played to, or `None`
for one-life and last-one-standing matches; the label adds it, as `ppo_gen_000, first to 5`.

`ModelMetadata.decision_ticks` (**decision ticks**) is the model's decision interval in 20 ms ticks:
a live bot of it decides at most every `20 × decision_ticks` ms (`decision_interval_ms`; see
[Decision interval](bots-and-service.md#bot-implementations-bots)). It is 1 to 50 (1 s, the ceiling
`ticks_per_step` has); metadata with a value outside that fails validation, so the model does not
load, and a listing leaves it out with one line in the log. Metadata written before it existed loads
with 4 (80 ms), the step every model of that time was trained at; a local model trained with another
`ticks_per_step` before then loads as 4 too. Every registration writes the interval the run trained
its learner at, `ticks_per_step × decision_steps`: the orchestrator and self-play take both from the
run's config, and the lineup trainer, whose rooms step at the default 4 ticks, writes
`4 × decision_steps` from its spec. `bot model show` prints it in ms as `Decision Interval`.

`ModelMetadata.difficulty` and `ModelMetadata.champion` tag a **champion**, a model the pipeline
promoted. `difficulty` (`Difficulty`) is `easy`, `medium` or `hard`, a name for a decision interval;
`champion` is its number among the champions of its difficulty, from 0 (champion *k* is the *k*-th).
Both are None for a model that is not a champion, and in metadata written before they existed; any
other `difficulty`, or a negative `champion`, fails validation. `register_sb3_model()` takes both
(`difficulty=`, `champion=`). `bot model show` prints each when set, as `Difficulty` and `Champion`,
and `bot model list` adds a `Champion` column (such as `medium 2`, blank for other models) when the
registry holds a champion. The [champion
pipeline](evaluation-and-champions.md#champion-pipeline-trainingchampion_pipelinepy) promotes them
(`register_copy()`), once the [champion
gate](champion-gate.md#champion-gate-trainingchampion_gatepy) has passed them. The
[shipped models](bots-and-service.md#bot-service-service) are the exception: three snapshots of one
run that the pipeline did not promote, each copied with its difficulty and champion 0 as tags, so
that [balance](balance.md) and `bot model list` treat it as its difficulty's champion.

`ModelMetadata.recipe` (`RecipeVersion`) is the
[recipe](evaluation-and-champions.md#champion-pipeline-trainingchampion_pipelinepy) that trained the
model: `version`, the pipeline config's `recipe_version`, and `fingerprint`, the SHA-256 of its
settings. The lineup trainer copies it from its spec (`register_sb3_model(recipe=)`), so every
snapshot of a pipeline run has it, and `register_copy()` keeps it, so a champion has its snapshot's.
It is `None` for a model trained without one, such as by `bot train start` or a lineup spec that
leaves it out, and in metadata written before it existed, the shipped models' included; it is not
part of the model's ID. `bot model list` prints the version in its `Recipe` column and
`bot model show` the version and fingerprint as `Recipe Version`; both print `unversioned` for
`None`.

`ModelMetadata.git_commit` is the commit of the checkout that trained the model, read once per
process: at setup for the CLI orchestrator, and at the first registration for the lineup trainer and
the champion pipeline, which may be hours after the run started. `register_copy()` keeps the source's
commit, so a champion has its snapshot's. It is `None` when git or the repository is not there, as in the
bot's container image, and in metadata written before it existed. It does not say whether the
checkout had uncommitted changes.

`NetworkArchitecture.action_dims` (SB3 entries) lists the choices per action component, read from
the model's `MultiDiscrete` (or `Discrete`) action space. `action_size` is the total number of
logits, the sum of `action_dims`. For an SB3 model `observation_size` is read from its observation
space, and `hidden_size`, `actor_hidden` and `critic_hidden` keep their defaults (256, 128 and 128)
and do not describe its network. Its network is in its `hyperparameters` (`network`), from which
`bot model show` prints `Network`, the kind (`mlp` for a model recorded before there were kinds), and
`Hidden Sizes` (each `unknown` if not recorded); for a native model it prints the three fields.

## Metrics Logging (`training/metrics/`)

| Reference | Description |
|-----------|-------------|
| [logger.py](../../../bot2/src/bot/training/metrics/logger.py) | `MetricsLogger` - Main logging class |
| [models.py](../../../bot2/src/bot/training/metrics/models.py) | `EpisodeMetrics`, `TrainingStepMetrics`, `AggregateMetrics` |
| [aggregators.py](../../../bot2/src/bot/training/metrics/aggregators.py) | `RollingAggregator` - Rolling statistics |
| [writers/base.py](../../../bot2/src/bot/training/metrics/writers/base.py) | `MetricsWriter` abstract base class (ABC) |
| [writers/file_writer.py](../../../bot2/src/bot/training/metrics/writers/file_writer.py) | `FileWriter` - JSON/CSV output |
| [writers/tensorboard_writer.py](../../../bot2/src/bot/training/metrics/writers/tensorboard_writer.py) | `TensorBoardWriter` |

---
