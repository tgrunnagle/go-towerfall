"""The champion pipeline: champion after champion, for one difficulty.

A **lineage** is the champions of one difficulty, in order from champion 0. A
**challenger run** is one lineup trainer run that tries to produce the next
champion of a lineage: it stops at the first snapshot that passes the champion
gate. The **champion pipeline** trains one difficulty's lineage, and promotes each
passing snapshot into a champions registry that every difficulty shares, tagged
with its difficulty and number. Pipelines of different difficulties may share an
output directory and run at once.

A pipeline config (`PipelineConfig`, read by `load_pipeline_config`) names the
difficulties a run may train, each with its decision steps and optional gate
overrides, the champions per lineage, the decisions a challenger run may spend, a
challenger template (a lineup spec without its starting model, lineups, seed or
gate), the gate's defaults and the scenarios. `ChampionPipeline` runs one of its
difficulties in an output directory:

    <out>/champions/                         the champions registry
    <out>/champions/<difficulty>-<k>.json    each champion's gate report
    <out>/<difficulty>/lineage.json          the lineage's champions and end
    <out>/<difficulty>/pipeline.lock         held while its pipeline runs
    <out>/<difficulty>/STOP                  stops its pipeline
    <out>/<difficulty>/challenger-<k>/       a challenger run's checkpoints and gates
    <out>/<difficulty>/challenger-<k>/registry/   its scratch registry
    <out>/<difficulty>/challenger-<k>/spec.yaml   its lineup spec

Without `start_models`, champion 0 of a difficulty starts from a new network, against
a stationary seat, the rule-based bots and a crowd of two varied rule-based bots. Champion k starts
from champion k-1, against its own latest snapshot, the lineage's newest three
champions, the pool and the varied rule-based bot. A difficulty's `start_models`,
shipped models, are its lineage's first champions, so its first run trains the
champion after them. A challenger run's scratch registry starts as a copy of its
lineage's champions, so the lineage plays only its own champions.

The settings that decide how a lineage's models are trained are its **recipe**, which
the config numbers (`recipe_version`). Every snapshot, champion and lineage records
the version and a fingerprint of the settings (see `bot.training.recipe`), and a start
whose recipe changed without a higher version is refused.
"""

from __future__ import annotations

import filecmp
import json
import logging
import shutil
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Any, Literal, Protocol, get_args

import filelock
import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from bot.atomic_file import move_into_place, read_text, replace_text
from bot.models import DEFAULT_TICKS_PER_STEP, MAX_TICKS_PER_STEP
from bot.models.scenarios import ScenarioSpec
from bot.training.champion_gate import MAX_PREVIOUS, GateConfig
from bot.training.lineups.seats import (
    LATEST,
    POOL,
    RULE_BASED,
    RULE_BASED_VARIED,
    STATIONARY,
)
from bot.training.lineups.spec import (
    SCENARIO_REPLACES,
    LineupSpec,
    LineupSpecError,
    SpecFile,
    load_spec,
)
from bot.training.lineups.trainer import (
    COMMITTED_REGISTRY_DIR,
    GATES_DIR,
    STOP_FILE,
    LineupRunResult,
    LineupTrainer,
)
from bot.training.recipe import changed_settings, recipe_fingerprint, recipe_settings
from bot.training.registry import (
    Difficulty,
    ModelMetadata,
    ModelNotFoundError,
    ModelRegistry,
    RecipeVersion,
    StorageBackend,
)

logger = logging.getLogger(__name__)

DIFFICULTIES: tuple[str, ...] = get_args(Difficulty)
"""The difficulties a pipeline may train, in the order run seeds count them."""

LINEAGE_FILE = "lineage.json"
"""A lineage's state in `<out>/<difficulty>/`, replaced whole on each change."""

SPEC_FILE = "spec.yaml"
"""A challenger run's lineup spec, in its directory."""

LOCK_FILE = "pipeline.lock"
"""Held in `<out>/<difficulty>/` by the pipeline of that difficulty."""

SEQUENTIAL_PIPELINE_FILE = "pipeline.json"
"""The state an earlier, sequential version of the pipeline kept in `<out>`; an
output directory holding it is refused."""

CHAMPIONS_DIR = "champions"
"""The champions registry, in the output directory."""

TEMPLATE_SET_BY_PIPELINE: tuple[str, ...] = (
    "init_model_id",
    "lineups",
    "seed",
    "gate",
    "decision_steps",
    "planned_steps",
    "stop_step",
    "scenarios",
    "recipe",
    *SCENARIO_REPLACES,
)
"""The lineup spec fields the pipeline sets for each run, refused in its template."""

LineageEnd = Literal["complete", "plateau", "failed"]
"""How a lineage ended: with its champions per lineage, at a run that spent its
budget after champion 0, or at a champion 0 run that spent its budget."""


class PipelineConfigError(ValueError):
    """A pipeline config that cannot be run; the message names the file and the field."""


class PipelineLockedError(RuntimeError):
    """Another pipeline of the same difficulty is running on the output directory."""


class PipelineStateError(RuntimeError):
    """The output directory's state does not allow the run asked for."""


class PromotionError(RuntimeError):
    """A champion of that difficulty and number is already in the champions registry."""


class PipelineExit(IntEnum):
    """The exit codes of `scripts/train_pipeline.py`, for its one lineage.

    Attributes:
        COMPLETE: The lineage has its champion 0 (it ended complete or plateau)
        FAILED_LINEAGE: The lineage ended failed, without a champion 0
        ERROR: The config, the arguments or the output directory refused the run
        STOPPED: A STOP file or Ctrl+C stopped it; continue with --resume
    """

    COMPLETE = 0
    FAILED_LINEAGE = 1
    ERROR = 2
    STOPPED = 3


def _merge(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """`base` with `overrides` laid over it, nested mappings merged key by key."""
    merged = dict(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = value
    return merged


class DifficultyConfig(BaseModel):
    """One difficulty of the pipeline.

    Attributes:
        name: easy, medium or hard
        decision_steps: Server steps of 4 ticks each decision of its learner spans
        gate: Gate config values laid over the pipeline's gate for this
            difficulty only, such as `{thresholds: {rule_based: 0.7}}`
        start_models: Shipped models (IDs in `bot2/models/`) that are the lineage's
            first champions, oldest first; none starts it from a new network
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: Difficulty
    decision_steps: int = Field(ge=1)
    gate: dict[str, Any] = Field(default_factory=dict)
    start_models: list[str] = Field(default_factory=list)

    @property
    def decision_ticks(self) -> int:
        """The difficulty's decision interval in 20 ms ticks."""
        return DEFAULT_TICKS_PER_STEP * self.decision_steps


class PipelineConfig(BaseModel):
    """A champion pipeline, as its YAML file gives it.

    Attributes:
        recipe_version: The number of its recipe, the settings that decide how its
            models are trained; raised when one of them changes
        difficulties: The difficulties a run may train, one per run
        champions_per_lineage: Champions after which a lineage is complete
        budget_decisions: Decisions a challenger run may train past its starting
            model before its lineage ends; also where its schedules end
        later_budget_decisions: The same for the runs after champion 0, which start
            from a model and need a shorter schedule than a new network (None:
            budget_decisions)
        seed: The first run's seed; each run adds 1000 times its difficulty's
            place in easy, medium and hard, and its champion number
        scenarios: The scenarios every challenger run's rooms and every gate draw
        gate: The champion gate's config, apart from its scenarios
        challenger: The lineup spec every challenger run starts from, without the
            fields the pipeline sets (`TEMPLATE_SET_BY_PIPELINE`)
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    recipe_version: int = Field(ge=1, strict=True)
    difficulties: list[DifficultyConfig] = Field(min_length=1)
    champions_per_lineage: int = Field(5, ge=1)
    budget_decisions: int = Field(30_000_000, ge=1)
    later_budget_decisions: int | None = Field(None, ge=1)
    seed: int = Field(0, ge=0)
    scenarios: ScenarioSpec = Field(default_factory=ScenarioSpec)
    gate: GateConfig = Field(default_factory=GateConfig)
    challenger: dict[str, Any]

    @model_validator(mode="after")
    def _check(self) -> PipelineConfig:
        seen: set[str] = set()
        for i, difficulty in enumerate(self.difficulties):
            field = f"difficulties[{i}]"
            if difficulty.name in seen:
                raise ValueError(
                    f"{field}.name: {difficulty.name} is listed more than once"
                )
            seen.add(difficulty.name)
            if difficulty.decision_ticks > MAX_TICKS_PER_STEP:
                raise ValueError(
                    f"{field}.decision_steps: {difficulty.decision_steps} steps of "
                    f"{DEFAULT_TICKS_PER_STEP} ticks is a decision every "
                    f"{difficulty.decision_ticks} ticks, above the "
                    f"{MAX_TICKS_PER_STEP} (1 s) a model can record"
                )
            if len(set(difficulty.start_models)) != len(difficulty.start_models):
                raise ValueError(f"{field}.start_models: a model is listed twice")
            if len(difficulty.start_models) > self.champions_per_lineage:
                raise ValueError(
                    f"{field}.start_models: {len(difficulty.start_models)} models, "
                    f"above champions_per_lineage {self.champions_per_lineage}"
                )
            if "scenarios" in difficulty.gate:
                raise ValueError(
                    f"{field}.gate.scenarios: the gate draws the pipeline's scenarios"
                )
            try:
                self.gate_config(difficulty.name)
            except ValidationError as e:
                raise ValueError(f"{field}.gate: {e}") from None
        if "scenarios" in self.gate.model_fields_set:
            raise ValueError("gate.scenarios: the gate draws the pipeline's scenarios")
        for name in TEMPLATE_SET_BY_PIPELINE:
            if name in self.challenger:
                raise ValueError(
                    f"challenger.{name}: the pipeline sets it for each run"
                )
        for difficulty in self.difficulties:
            # Both shapes of run, with made-up champions, so that a template that
            # cannot make a spec is refused before any room is created.
            for champion in (0, 1):
                previous = [f"ppo_gen_{i:03d}" for i in range(champion)]
                try:
                    self.challenger_spec(difficulty.name, champion, previous, 0)
                except ValidationError as e:
                    raise ValueError(f"challenger: {e}") from None
        return self

    def difficulty(self, name: str) -> DifficultyConfig:
        """A difficulty's config.

        Raises:
            KeyError: If the pipeline has no such difficulty
        """
        for difficulty in self.difficulties:
            if difficulty.name == name:
                return difficulty
        raise KeyError(name)

    def gate_config(self, name: str) -> GateConfig:
        """The gate of a difficulty: the pipeline's, its overrides, and the scenarios.

        Raises:
            ValidationError: If the overrides do not make a gate config
        """
        values = _merge(self.gate.model_dump(mode="json"), self.difficulty(name).gate)
        values["scenarios"] = self.scenarios.model_dump(mode="json")
        return GateConfig.model_validate(values)

    def budget(self, champion: int) -> int:
        """The decisions the run of a champion may train past its start."""
        if champion > 0 and self.later_budget_decisions is not None:
            return self.later_budget_decisions
        return self.budget_decisions

    def run_seed(self, name: Difficulty, champion: int) -> int:
        """The seed of a difficulty's challenger run for a champion.

        It counts the difficulty's place in easy, medium and hard
        (`DIFFICULTIES`), not in the config's list, so a run's seed does not
        depend on which difficulties the config lists or in what order.
        """
        return self.seed + 1000 * DIFFICULTIES.index(name) + champion

    def recipe_spec(self, name: Difficulty) -> LineupSpec:
        """The lineup spec a difficulty's recipe is read from: that of its champion
        0's run, which has every recipe setting, the network included.

        Raises:
            ValidationError: If the template does not make a valid spec
        """
        return LineupSpec.model_validate(self._run_values(name, 0, [], 0))

    def recipe(self, name: Difficulty) -> RecipeVersion:
        """A difficulty's recipe version and fingerprint, the same for each of its
        runs.

        Raises:
            ValidationError: If the template does not make a valid spec
        """
        return RecipeVersion(
            version=self.recipe_version,
            fingerprint=recipe_fingerprint(self.recipe_spec(name)),
        )

    def challenger_values(
        self, name: Difficulty, champion: int, champions: list[str], start_steps: int
    ) -> dict[str, Any]:
        """The lineup spec of a challenger run, as the values of its YAML file.

        Args:
            name: The difficulty
            champion: The number of the champion the run tries to produce
            champions: The lineage's champions so far, from champion 0; the run
                needs the first `champion` of them
            start_steps: The steps of its starting model (0 for champion 0)

        Raises:
            ValidationError: If the template does not make a valid spec
        """
        values = self._run_values(name, champion, champions, start_steps)
        values["recipe"] = self.recipe(name).model_dump(mode="json")
        return values

    def _run_values(
        self, name: Difficulty, champion: int, champions: list[str], start_steps: int
    ) -> dict[str, Any]:
        """`challenger_values` without the recipe."""
        previous = champions[:champion][::-1][:MAX_PREVIOUS]
        gate = self.gate_config(name)
        budget = self.budget(champion)
        values = dict(self.challenger)
        values.update(
            decision_steps=self.difficulty(name).decision_steps,
            planned_steps=start_steps + budget,
            stop_step=start_steps + budget,
            seed=self.run_seed(name, champion),
            scenarios=self.scenarios.model_dump(mode="json"),
            lineups=challenger_lineups(
                previous,
                kill_target=self.challenger.get("kill_target") is not None,
                combinations=gate.combinations is not None,
                imitation=self.challenger.get("imitation") is not None,
            ),
            gate={
                "config": gate.model_dump(mode="json"),
                "previous": previous,
            },
        )
        if champion > 0:
            values.pop("network", None)
            values.pop("imitation", None)
            values["init_model_id"] = previous[0]
        return values

    def challenger_spec(
        self, name: Difficulty, champion: int, champions: list[str], start_steps: int
    ) -> LineupSpec:
        """`challenger_values`, validated as a lineup spec.

        Raises:
            ValidationError: If they are not a valid spec
        """
        return LineupSpec.model_validate(
            self.challenger_values(name, champion, champions, start_steps)
        )


LineupValue = list[list[str]] | dict[str, Any]
"""A lineup as a spec file has it: its seats, or a mapping (a kill-target lineup or a
team lineup)."""


def challenger_lineups(
    previous: list[str],
    *,
    kill_target: bool = False,
    combinations: bool = False,
    imitation: bool = False,
) -> list[LineupValue]:
    """A challenger run's lineups, as the values of its spec file.

    Champion 0: a stationary seat, the rule-based bot, the varied rule-based bot,
    and a free-for-all of two varied rule-based bots. With imitation, the network has no
    need of a standing target to learn from, and plays one life against the rule-based
    bot, as the gate does, in place of the stationary seat. Champion k: the run's latest
    snapshot, a seat of the newest three champions, the pool, the varied
    rule-based bot, and a free-for-all of champion k-1 and the pool.

    With a kill target every lineup plays to it except those of a format the gate
    plays: the previous champions' seat, the rule-based bot's in the runs below, the
    free-for-all with the most opponents, and 2v2. A run that never plays one life
    against the rule-based bot loses the strength in it that its gate asks for (#513).
    A gate with combinations plays free-for-alls of up to three opponents and
    2v2, so champion k's run then has three more lineups: the rule-based bot, a
    free-for-all of champion k-1, champion k-2 (k-1 again without one) and the pool,
    and 2v2 with the run's latest snapshot against champion k-1 and the pool.

    Args:
        previous: The lineage's previous champions, newest first (none for
            champion 0)
        kill_target: Whether the run's spec has a `kill_target` block
        combinations: Whether the run's gate has `combinations`; without a kill
            target it changes nothing
        imitation: Whether champion 0 starts by imitating the rule-based bot
    """

    def to_target(*seats: list[str]) -> LineupValue:
        """A lineup that plays to the kill target, if there is one."""
        return {"seats": list(seats), "kill_target": True} if kill_target else [*seats]

    if not previous:
        return [
            [[RULE_BASED]] if imitation else to_target([STATIONARY]),
            to_target([RULE_BASED]),
            to_target([RULE_BASED_VARIED]),
            [[RULE_BASED_VARIED], [RULE_BASED_VARIED]],
        ]
    newest, second = previous[0], previous[min(1, len(previous) - 1)]
    more = kill_target and combinations
    lineups: list[LineupValue] = [
        to_target([LATEST]),
        [list(previous)],
        to_target([POOL]),
        to_target([RULE_BASED_VARIED]),
        to_target([newest], [POOL]) if more else [[newest], [POOL]],
    ]
    if more:
        lineups += [
            [[RULE_BASED]],
            [[newest], [second], [POOL]],
            {"teammates": [[LATEST]], "opponents": [[newest], [POOL]]},
        ]
    return lineups


def load_pipeline_config(path: str | Path) -> PipelineConfig:
    """Read and validate a pipeline config file, with `yaml.safe_load`.

    Raises:
        PipelineConfigError: If the file is not valid YAML or not a valid config;
            the message names the file and the field
        OSError: If the file cannot be read
    """
    path = Path(path)
    try:
        values = yaml.safe_load(path.read_bytes())
    except yaml.YAMLError as e:
        raise PipelineConfigError(f"{path}: not valid YAML: {e}") from e
    try:
        return PipelineConfig.model_validate(values or {})
    except ValidationError as e:
        raise PipelineConfigError(f"{path}: {e}") from e


class LineageRecipe(RecipeVersion):
    """The recipe of one of a lineage's champions.

    Attributes:
        settings: Every setting of the recipe (`recipe_settings`), to name what
            changed since; None if the champion's run is not there to read them from
    """

    settings: dict[str, Any] | None = None

    def is_recipe(self, recipe: RecipeVersion) -> bool:
        """Whether it has a recipe's version and fingerprint."""
        return (self.version, self.fingerprint) == (recipe.version, recipe.fingerprint)


class LineageState(BaseModel):
    """A lineage, as `<out>/<difficulty>/lineage.json` records it.

    While `end` is unset, the current run is challenger `len(champions)`.

    Attributes:
        champions: Its champions' IDs in the champions registry, from champion 0
        end: How it ended, or None while it goes on
        start_models: The difficulty's `start_models` when it began, or None in a
            file written before they were recorded
        recipes: Each champion's recipe, in the order of `champions`; None for one
            that records none. A file written before they were recorded has none
    """

    model_config = ConfigDict(extra="forbid")

    champions: list[str] = Field(default_factory=list)
    end: LineageEnd | None = None
    start_models: list[str] | None = None
    recipes: list[LineageRecipe | None] = Field(default_factory=list)

    @model_validator(mode="after")
    def _one_recipe_per_champion(self) -> LineageState:
        missing = len(self.champions) - len(self.recipes)
        if missing < 0:
            raise ValueError(
                f"recipes: {len(self.recipes)} for {len(self.champions)} champions"
            )
        self.recipes.extend([None] * missing)
        return self

    @property
    def newest_recipe(self) -> LineageRecipe | None:
        """The recipe of its newest champion that records one."""
        return next((r for r in reversed(self.recipes) if r is not None), None)


@dataclass(frozen=True)
class ChallengerRun:
    """What a trainer factory gets for one challenger run.

    Attributes:
        difficulty: The lineage's difficulty
        champion: The number of the champion it tries to produce
        directory: Its output directory, `<out>/<difficulty>/challenger-<k>`
        registry_path: Its scratch registry
        spec_file: Its lineup spec, named `<difficulty>-champion-<k>`
        resume: The checkpoint it continues from, or None for a new run
        stop_file: The pipeline's STOP file, `<out>/<difficulty>/STOP`, which
            stops the run too
    """

    difficulty: str
    champion: int
    directory: Path
    registry_path: Path
    spec_file: SpecFile
    resume: Path | None
    stop_file: Path


class ChallengerTrainer(Protocol):
    """A challenger run's trainer, such as `LineupTrainer`."""

    def run(self) -> LineupRunResult: ...


TrainerFactory = Callable[[ChallengerRun], ChallengerTrainer]
"""Builds the trainer of a challenger run (a fake one in tests)."""


def lineup_trainer_factory(
    server_url: str | Sequence[str], device: str = "auto", **options: Any
) -> TrainerFactory:
    """The default trainer: a `LineupTrainer` on the game server.

    Args:
        server_url: The game server's base URL, or several servers' (`LineupTrainer`)
        device: Torch device of the learner
        options: More of `LineupTrainer`'s keyword arguments, such as fake
            environments in tests
    """

    def make(run: ChallengerRun) -> ChallengerTrainer:
        return LineupTrainer(
            run.spec_file,
            registry_path=run.registry_path,
            out_dir=run.directory,
            server_url=server_url,
            resume=run.resume,
            device=device,
            stop_file=run.stop_file,
            **options,
        )

    return make


def checkpoint_steps(path: Path) -> int:
    """The steps a `checkpoint_<steps>.zip` was saved at, or -1 for another name."""
    steps = path.stem.removeprefix("checkpoint_")
    return int(steps) if steps.isdigit() else -1


def newest_checkpoint(directory: Path) -> Path | None:
    """The checkpoint of a run's directory at the most steps, if it has one."""
    checkpoints = [
        p for p in directory.glob("checkpoint_*.zip") if checkpoint_steps(p) >= 0
    ]
    return max(checkpoints, key=checkpoint_steps, default=None)


def spec_name(difficulty: str, champion: int) -> str:
    """The name a challenger run's spec is recorded under in its snapshots."""
    return f"{difficulty}-champion-{champion}"


class ChampionPipeline:
    """Runs one difficulty of a pipeline config in an output directory: its
    lineage, promotion and resume.

    Pipelines of different difficulties may run at once on the same directory:
    they share its champions registry, and each keeps its state, lock and STOP
    file in `<out>/<difficulty>/`. A second pipeline of the same difficulty is
    refused while one runs. A STOP file there stops the current run, which saves
    a checkpoint, and then the pipeline. With `resume`, the pipeline continues
    the current run from its newest checkpoint; a champion of its difficulty
    found in the champions registry and not in `lineage.json`, left by a stop
    between the two, is adopted, not promoted again.
    """

    def __init__(
        self,
        config: PipelineConfig,
        out_dir: str | Path,
        trainer_factory: TrainerFactory,
        *,
        difficulty: str,
        resume: bool = False,
        shipped_models: str | Path = COMMITTED_REGISTRY_DIR,
    ) -> None:
        """
        Args:
            shipped_models: The registry of the difficulty's `start_models`, which
                is only read

        Raises:
            PipelineConfigError: If the config does not list the difficulty;
                nothing is written
        """
        try:
            self.difficulty = config.difficulty(difficulty)
        except KeyError:
            listed = ", ".join(d.name for d in config.difficulties)
            raise PipelineConfigError(
                f"difficulties: {difficulty} is not listed (it lists {listed})"
            ) from None
        self.config = config
        self.out_dir = Path(out_dir)
        self._trainer_factory = trainer_factory
        self._resume = resume
        self._shipped_models = Path(shipped_models)
        self.lineage = LineageState()

    @property
    def name(self) -> Difficulty:
        """The difficulty the pipeline trains."""
        return self.difficulty.name

    @property
    def lineage_dir(self) -> Path:
        """`<out>/<difficulty>/`: the lineage's state, lock, STOP file and runs."""
        return self.out_dir / self.name

    @property
    def lineage_file(self) -> Path:
        return self.lineage_dir / LINEAGE_FILE

    @property
    def stop_file(self) -> Path:
        return self.lineage_dir / STOP_FILE

    @property
    def champions_path(self) -> Path:
        return self.out_dir / CHAMPIONS_DIR

    def run_dir(self, champion: int) -> Path:
        """A challenger run's output directory."""
        return self.lineage_dir / f"challenger-{champion}"

    def run(self) -> PipelineExit:
        """Train the lineage, or stop on a STOP file or Ctrl+C.

        Raises:
            PipelineLockedError: If another pipeline of the difficulty runs on the
                directory
            PipelineStateError: If the directory was made by the sequential
                pipeline, holds a STOP file, holds the lineage and resume is
                not set, or holds a lineage the config's recipe does not fit
            PromotionError: If a champion would be promoted twice
            Whatever a run raises, after it saved its checkpoint
        """
        sequential = self.out_dir / SEQUENTIAL_PIPELINE_FILE
        if sequential.exists():
            raise PipelineStateError(
                f"{sequential} is there: an earlier version of the pipeline, which "
                "trained every difficulty in turn, made this directory; choose "
                "another --out"
            )
        self.lineage_dir.mkdir(parents=True, exist_ok=True)
        lock = filelock.FileLock(str(self.lineage_dir / LOCK_FILE), timeout=0)
        try:
            lock.acquire()
        except filelock.Timeout:
            raise PipelineLockedError(
                f"Another {self.name} pipeline is running on {self.out_dir}"
            ) from None
        try:
            return self._run_locked()
        finally:
            lock.release()

    # ------------------------------------------------------------------
    # State
    # ------------------------------------------------------------------

    def _load_state(self) -> None:
        path = self.lineage_file
        if not path.exists():
            self.lineage = LineageState()
            return
        if not self._resume:
            raise PipelineStateError(
                f"{path} is there: {self.out_dir} already holds the {self.name} "
                "lineage; continue it with --resume or choose another --out"
            )
        try:
            self.lineage = LineageState.model_validate_json(read_text(path))
        except ValidationError as e:
            raise PipelineStateError(f"{path} cannot be read: {e}") from None

    def _save_state(self) -> None:
        replace_text(
            self.lineage_file,
            json.dumps(self.lineage.model_dump(mode="json"), indent=2) + "\n",
        )

    def _missing_start_models(self, champions: ModelRegistry) -> list[tuple[int, str]]:
        """The difficulty's start models the champions registry does not hold yet as
        the lineage's first champions, each with its champion number.

        Raises:
            PipelineStateError: If a start model is not a shipped model, or decides
                at another interval than the difficulty, or the lineage did not
                begin with these start models
        """
        start_models = self.difficulty.start_models
        recorded = self.lineage.start_models
        if recorded is not None and recorded != start_models:
            raise PipelineStateError(
                f"start_models: the {self.name} lineage in {self.out_dir} began with "
                f"{recorded}, not {start_models}; restore the list or choose another "
                "--out"
            )
        shipped = ModelRegistry(self._shipped_models)
        for model_id in start_models:
            try:
                ticks = shipped.get_metadata(model_id).decision_ticks
            except ModelNotFoundError:
                raise PipelineStateError(
                    f"start_models: {model_id} is not in {self._shipped_models}"
                ) from None
            if ticks != self.difficulty.decision_ticks:
                raise PipelineStateError(
                    f"start_models: {model_id} decides every {ticks} ticks, "
                    f"{self.name} every {self.difficulty.decision_ticks}"
                )
        held = {
            m.champion: m for m in champions.list_models() if m.difficulty == self.name
        }
        missing: list[tuple[int, str]] = []
        for number, model_id in enumerate(start_models):
            champion = held.get(number)
            if champion is None:
                missing.append((number, model_id))
            elif not filecmp.cmp(
                shipped.registry_path / shipped.get_metadata(model_id).checkpoint_path,
                champions.registry_path / champion.checkpoint_path,
                shallow=False,
            ):
                raise PipelineStateError(
                    f"start_models: {self.name} champion {number} in "
                    f"{champions.registry_path}, {champion.model_id}, is not a copy "
                    f"of {model_id}; restore the list or choose another --out"
                )
        if missing and recorded is None and self.lineage_file.exists():
            raise PipelineStateError(
                f"start_models: the {self.name} lineage in {self.out_dir} began "
                f"without {missing[0][1]}; remove the list or choose another --out"
            )
        return missing

    def _copy_start_models(
        self, champions: ModelRegistry, missing: list[tuple[int, str]]
    ) -> None:
        """Record the difficulty's start models as the lineage's, and copy the missing
        ones into the champions registry as its first champions."""
        shipped = ModelRegistry(self._shipped_models)
        # Recorded before the first copy, so a start cut short here is finished by
        # the next one.
        self.lineage.start_models = list(self.difficulty.start_models)
        self._save_state()
        for number, model_id in missing:
            champions.register_copy(
                shipped,
                model_id,
                notes=f"{self.name} champion {number}, the shipped {model_id}",
                difficulty=self.name,
                champion=number,
            )

    def _adopt_champions(self, champions: ModelRegistry) -> None:
        """Add the lineage's champions the registry holds and the lineage does not,
        without saving it. Other difficulties' champions are left alone."""
        by_number: dict[int | None, ModelMetadata] = {
            m.champion: m for m in champions.list_models() if m.difficulty == self.name
        }
        while len(self.lineage.champions) in by_number:
            metadata = by_number[len(self.lineage.champions)]
            logger.info(
                "Adopting %s champion %d, %s, from the champions registry",
                self.name,
                len(self.lineage.champions),
                metadata.model_id,
            )
            self._add_champion(metadata)

    def _add_champion(self, metadata: ModelMetadata) -> None:
        """Add the lineage's next champion, with its recipe, without saving it."""
        self.lineage.recipes.append(
            self._recorded_recipe(len(self.lineage.champions), metadata.recipe)
        )
        self.lineage.champions.append(metadata.model_id)

    # ------------------------------------------------------------------
    # The recipe
    # ------------------------------------------------------------------

    def _recorded_recipe(
        self, k: int, recipe: RecipeVersion | None
    ) -> LineageRecipe | None:
        """A champion's recipe with the settings of its run, read from the run's
        spec if that is there and of the same recipe."""
        if recipe is None:
            return None
        run = self._run_recipe(k)
        if run is not None and run.is_recipe(recipe):
            return run
        return LineageRecipe(**recipe.model_dump())

    def _run_recipe(self, k: int) -> LineageRecipe | None:
        """The recipe in the spec of a challenger run, with its settings; None if the
        run is not there, records none, or has a spec that is not valid any more
        (resuming the run refuses that one)."""
        path = self.run_dir(k) / SPEC_FILE
        try:
            spec = load_spec(path).spec
        except (FileNotFoundError, LineupSpecError):
            return None
        if spec.recipe is None:
            return None
        return LineageRecipe(**spec.recipe.model_dump(), settings=recipe_settings(spec))

    def _check_recipe(
        self, champions: ModelRegistry, missing: list[tuple[int, str]]
    ) -> None:
        """Refuse a config whose recipe does not fit the lineage's: other settings
        under the same version, a lower version, a higher one while a run is
        unfinished, or another network than its newest champion's. A lineage that
        records no recipe is only held to the network, that of its champion 0's run
        included while that is unfinished.

        A run is unfinished if --resume would train it on: it has a checkpoint and no
        snapshot that passed. One without a checkpoint is started again, and one that
        passed waits only for its promotion.

        Args:
            champions: The champions registry
            missing: The start models still to be copied there

        Raises:
            PipelineStateError: Naming what changed; nothing was written
        """
        k = len(self.lineage.champions)
        directory = self.run_dir(k)
        champion, newest, unfinished = self._newest_recorded(champions, missing)
        if champion is not None:
            self._check_network(
                champion.hyperparameters.get("network"),
                f"its newest champion or passing snapshot, {champion.model_id}",
            )
        if newest is None:
            if unfinished:
                if champion is None and (directory / SPEC_FILE).is_file():
                    # Champion 0's run from before recipes, with no champion yet:
                    # only its spec holds the network.
                    spec = load_spec(directory / SPEC_FILE).spec
                    network = spec.network and spec.network.model_dump(mode="json")
                    self._check_network(network, f"the unfinished run in {directory}")
                logger.info(
                    "%s began before recipe versions: it goes on with the settings of "
                    "its %s, and its champion will be unversioned",
                    directory,
                    SPEC_FILE,
                )
            return

        recipe = self.config.recipe(self.name)
        where = f"the {self.name} lineage in {self.out_dir}"
        if recipe.version < newest.version:
            raise PipelineStateError(
                f"recipe_version: {recipe.version} is lower than {newest.version}, the "
                f"newest of {where}; restore that recipe, or raise the version above it"
            )
        if recipe.version == newest.version:
            if newest.is_recipe(recipe):
                return
            raise PipelineStateError(
                f"recipe_version: {where} was trained with other settings under version "
                f"{recipe.version}: {self._describe_change(newest)}. Restore the "
                "settings, or raise recipe_version"
                + (f" once the run in {directory} is finished" if unfinished else "")
            )
        if unfinished:
            raise PipelineStateError(
                f"recipe_version: raised to {recipe.version} with a run unfinished in "
                f"{directory}: finish it on the config it began with, or delete the "
                f"directory to train champion {k} again"
            )

    def _newest_recorded(
        self, champions: ModelRegistry, missing: list[tuple[int, str]]
    ) -> tuple[ModelMetadata | None, LineageRecipe | None, bool]:
        """What a config is compared with: the lineage's newest champion, the newest
        recipe recorded, and whether the current run is unfinished (`_check_recipe`).

        A start model still to be copied, and the current run's snapshot that passed,
        count as champions. The recipe is the current run's if it is unfinished and
        records one.
        """
        newest = self.lineage.newest_recipe
        if missing:
            number, model_id = missing[-1]
            start = ModelRegistry(self._shipped_models).get_metadata(model_id)
            return start, self._recorded_recipe(number, start.recipe) or newest, False

        k = len(self.lineage.champions)
        by_id = {m.model_id: m for m in champions.list_models()}
        champion = by_id.get(self.lineage.champions[-1]) if k else None
        if not self._resume or self.lineage.end is not None:
            return champion, newest, False
        directory = self.run_dir(k)
        passed = self._passed_snapshot(directory, k)
        if passed is not None:
            return passed, self._recorded_recipe(k, passed.recipe) or newest, False
        if newest_checkpoint(directory) is None:
            return champion, newest, False
        return champion, self._run_recipe(k) or newest, True

    def _describe_change(self, recorded: LineageRecipe) -> str:
        """The settings that differ from a recorded recipe's, with both values."""
        if recorded.settings is None:
            return "its settings were not recorded, only their fingerprint"
        changes = changed_settings(
            recorded.settings, self.config.recipe_spec(self.name)
        )
        if not changes:
            return (
                "every setting has its recorded value, so a default changed in the code"
            )
        return "; ".join(changes)

    def _check_network(self, recorded: Any, owner: str) -> None:
        """Refuse a config whose network is not the one a lineage has, which every
        later champion keeps.

        Args:
            recorded: The lineage's network, as a model's hyperparameters hold it;
                anything but a mapping, as where none was recorded, is not checked
            owner: What it is the network of, for the error

        Raises:
            PipelineStateError: Naming each value that differs
        """
        network = self.config.recipe_spec(self.name).network
        if not isinstance(recorded, dict) or network is None:
            return
        # A network recorded before there were kinds is an mlp.
        recorded = {"kind": "mlp", **recorded}
        changes = [
            f"{name} {json.dumps(recorded[name])} -> {json.dumps(value)}"
            for name, value in network.model_dump(mode="json").items()
            if name in recorded and recorded[name] != value
        ]
        if changes:
            raise PipelineStateError(
                f"network: {', '.join(changes)}: the {self.name} lineage in "
                f"{self.out_dir} keeps the network of {owner}, whatever the "
                "recipe_version; restore it, or choose another --out for a new lineage"
            )

    # ------------------------------------------------------------------
    # The lineage
    # ------------------------------------------------------------------

    def _check_stop_files(self) -> None:
        old = self.out_dir / STOP_FILE
        if old.exists():
            raise PipelineStateError(
                f"{old} is there, which no pipeline reads any more: a pipeline is "
                f"stopped by {self.stop_file}; remove it first"
            )
        if self.stop_file.exists():
            raise PipelineStateError(
                f"{self.stop_file} is there, which would stop the pipeline at once; "
                "remove it first"
            )

    def _run_locked(self) -> PipelineExit:
        self._check_stop_files()
        self._load_state()
        champions = ModelRegistry(self.champions_path)
        # Nothing is written before every check has passed.
        missing = self._missing_start_models(champions)
        self._adopt_champions(champions)
        self._check_recipe(champions, missing)
        self._copy_start_models(champions, missing)
        # Adds the start models just copied.
        self._adopt_champions(champions)
        self._save_state()
        name, lineage = self.name, self.lineage
        # The first run is the one a stop left, continued; every later one is new.
        resume_run = self._resume

        while lineage.end is None:
            k = len(lineage.champions)
            if k >= self.config.champions_per_lineage:
                lineage.end = "complete"
                logger.info("The %s lineage is complete: %d champions", name, k)
                self._save_state()
                break
            result = self._run_challenger(champions, k, resume_run)
            resume_run = False
            if result.passed is not None:
                model_id = self._promote(champions, k, result.passed)
                self._add_champion(champions.get_metadata(model_id))
                self._save_state()
            elif result.stopped or result.interrupted:
                logger.info("Stopped in %s; continue with --resume", self.run_dir(k))
                return PipelineExit.STOPPED
            else:
                lineage.end = "failed" if k == 0 else "plateau"
                logger.info(
                    "The %s lineage ends %s: champion %d's run spent its budget of "
                    "%s decisions without a pass",
                    name,
                    lineage.end,
                    k,
                    f"{self.config.budget(k):,}",
                )
                self._save_state()

        if not lineage.champions:
            logger.info("No %s champion 0", name)
            return PipelineExit.FAILED_LINEAGE
        return PipelineExit.COMPLETE

    def _run_challenger(
        self, champions: ModelRegistry, k: int, resume: bool
    ) -> LineupRunResult:
        """Run (or continue) the challenger run for the lineage's champion k."""
        name = self.name
        directory = self.run_dir(k)
        lineage = self.lineage.champions
        if resume:
            passed = self._passed_snapshot(directory, k)
            if passed is not None:
                logger.info(
                    "%s already passed its gate at %s", directory, passed.model_id
                )
                return LineupRunResult(passed=passed)
        checkpoint = newest_checkpoint(directory) if resume else None
        if checkpoint is None and directory.exists():
            # An earlier attempt that saved no checkpoint: start it again.
            shutil.rmtree(directory)
        directory.mkdir(parents=True, exist_ok=True)

        registry_path = directory / "registry"
        scratch = ModelRegistry(registry_path)
        held = {m.model_id for m in scratch.list_models()}
        for model_id in lineage:
            if model_id not in held:
                champions.copy_model(model_id, scratch)

        spec_path = directory / SPEC_FILE
        if checkpoint is None or not spec_path.exists():
            start_steps = (
                0
                if k == 0
                else champions.get_metadata(
                    lineage[k - 1]
                ).training_metrics.total_timesteps
            )
            values = self.config.challenger_values(name, k, lineage, start_steps)
            replace_text(spec_path, yaml.safe_dump(values, sort_keys=False))
        spec_file = load_spec(spec_path, name=spec_name(name, k))
        if (
            checkpoint is not None
            and checkpoint_steps(checkpoint) >= spec_file.spec.stop_step
        ):
            # Stopped in its last rollout: its budget is spent.
            logger.info("%s is at its stop step already", checkpoint)
            return LineupRunResult(checkpoint=checkpoint)
        logger.info(
            "%s champion %d: %s %s",
            name,
            k,
            "resuming from" if checkpoint else "starting",
            checkpoint.name if checkpoint else directory,
        )
        trainer = self._trainer_factory(
            ChallengerRun(
                difficulty=name,
                champion=k,
                directory=directory,
                registry_path=registry_path,
                spec_file=spec_file,
                resume=checkpoint,
                stop_file=self.stop_file,
            )
        )
        return trainer.run()

    def _passed_snapshot(self, directory: Path, k: int) -> ModelMetadata | None:
        """The snapshot of a run that passed its gate and was registered, if any."""
        registry_path = directory / "registry"
        if not StorageBackend.holds_registry(registry_path):
            return None
        for metadata in reversed(ModelRegistry(registry_path).list_models()):
            if metadata.hyperparameters.get("lineup_spec", {}).get("name") != spec_name(
                self.name, k
            ):
                continue
            report = directory / GATES_DIR / f"{metadata.model_id}.json"
            if not report.is_file():
                continue
            if json.loads(read_text(report)).get("result") == "pass":
                return metadata
        return None

    # ------------------------------------------------------------------
    # Promotion
    # ------------------------------------------------------------------

    def _promote(
        self, champions: ModelRegistry, k: int, snapshot: ModelMetadata
    ) -> str:
        """Register a passing snapshot as the lineage's champion k.

        The gate report is copied first, so a champion in the registry always
        has its report beside it.

        Raises:
            PromotionError: If the registry already holds that champion
        """
        name = self.name
        for metadata in champions.list_models():
            if metadata.difficulty == name and metadata.champion == k:
                raise PromotionError(
                    f"{name} champion {k} is already {metadata.model_id} in "
                    f"{champions.registry_path}"
                )
        directory = self.run_dir(k)
        report = directory / GATES_DIR / f"{snapshot.model_id}.json"
        target = self.champions_path / f"{name}-{k}.json"
        partial = target.with_name(f".{target.name}.tmp")
        try:
            shutil.copyfile(report, partial)
            move_into_place(partial, target)
        finally:
            partial.unlink(missing_ok=True)
        source = directory.relative_to(self.out_dir).as_posix()
        notes = f"{name} champion {k}, promoted from snapshot {snapshot.model_id} of {source}"
        if snapshot.notes:
            notes = f"{notes}. {snapshot.notes}"
        model_id = champions.register_copy(
            ModelRegistry(directory / "registry"),
            snapshot.model_id,
            notes=notes,
            difficulty=name,
            champion=k,
        )
        logger.info("Promoted %s as %s champion %d", model_id, name, k)
        return model_id
