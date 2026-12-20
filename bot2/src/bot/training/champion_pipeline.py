"""The champion pipeline: champion after champion, for each difficulty in turn.

A **lineage** is the champions of one difficulty, in order from champion 0. A
**challenger run** is one lineup trainer run that tries to produce the next
champion of a lineage: it stops at the first snapshot that passes the champion
gate. The **champion pipeline** trains the lineages, one difficulty after another,
and promotes each passing snapshot into a champions registry that every difficulty
shares, tagged with its difficulty and number.

A pipeline config (`PipelineConfig`, read by `load_pipeline_config`) names the
difficulties in order, each with its decision steps and optional gate overrides,
the champions per lineage, the decisions a challenger run may spend, a challenger
template (a lineup spec without its starting model, lineups, seed or gate), the
gate's defaults and the scenarios. `ChampionPipeline` runs it in an output
directory:

    <out>/pipeline.json                      the lineages and the current run
    <out>/champions/                         the champions registry
    <out>/champions/<difficulty>-<k>.json    each champion's gate report
    <out>/<difficulty>/challenger-<k>/       a challenger run's checkpoints and gates
    <out>/<difficulty>/challenger-<k>/registry/   its scratch registry
    <out>/<difficulty>/challenger-<k>/spec.yaml   its lineup spec

Champion 0 of a difficulty starts from a new network, against a stationary seat,
the rule-based bots and a crowd of two varied rule-based bots. Champion k starts
from champion k-1, against its own latest snapshot, the lineage's newest three
champions, the pool and the varied rule-based bot. Its scratch registry starts as a
copy of its lineage's champions, so the lineage plays only its own champions.
"""

from __future__ import annotations

import json
import logging
import shutil
from collections.abc import Callable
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
    SpecFile,
    load_spec,
)
from bot.training.lineups.trainer import (
    GATES_DIR,
    STOP_FILE,
    LineupRunResult,
    LineupTrainer,
)
from bot.training.registry import (
    Difficulty,
    ModelMetadata,
    ModelRegistry,
    StorageBackend,
)

logger = logging.getLogger(__name__)

DIFFICULTIES: tuple[str, ...] = get_args(Difficulty)
"""The difficulties a pipeline may train."""

PIPELINE_FILE = "pipeline.json"
"""The pipeline's state in its output directory, replaced whole on each change."""

LOCK_FILE = "pipeline.lock"
"""Held by the pipeline running in an output directory."""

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
    *SCENARIO_REPLACES,
)
"""The lineup spec fields the pipeline sets for each run, refused in its template."""

LineageEnd = Literal["complete", "plateau", "failed"]
"""How a lineage ended: with its champions per lineage, at a run that spent its
budget after champion 0, or at a champion 0 run that spent its budget."""


class PipelineConfigError(ValueError):
    """A pipeline config that cannot be run; the message names the file and the field."""


class PipelineLockedError(RuntimeError):
    """Another pipeline is running on the output directory."""


class PipelineStateError(RuntimeError):
    """The output directory's state does not allow the run asked for."""


class PromotionError(RuntimeError):
    """A champion of that difficulty and number is already in the champions registry."""


class PipelineExit(IntEnum):
    """The exit codes of `scripts/train_pipeline.py`.

    Attributes:
        COMPLETE: Every lineage has its champion 0
        FAILED_LINEAGE: A lineage ended without a champion 0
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
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: Difficulty
    decision_steps: int = Field(ge=1)
    gate: dict[str, Any] = Field(default_factory=dict)

    @property
    def decision_ticks(self) -> int:
        """The difficulty's decision interval in 20 ms ticks."""
        return DEFAULT_TICKS_PER_STEP * self.decision_steps


class PipelineConfig(BaseModel):
    """A champion pipeline, as its YAML file gives it.

    Attributes:
        difficulties: The difficulties, trained in this order
        champions_per_lineage: Champions after which a lineage is complete
        budget_decisions: Decisions a challenger run may train past its starting
            model before its lineage ends; also where its schedules end
        seed: The first run's seed; each run adds 1000 times its difficulty's
            place in easy, medium and hard, and its champion number
        scenarios: The scenarios every challenger run's rooms and every gate draw
        gate: The champion gate's config, apart from its scenarios
        challenger: The lineup spec every challenger run starts from, without the
            fields the pipeline sets (`TEMPLATE_SET_BY_PIPELINE`)
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    difficulties: list[DifficultyConfig] = Field(min_length=1)
    champions_per_lineage: int = Field(5, ge=1)
    budget_decisions: int = Field(30_000_000, ge=1)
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

    def run_seed(self, name: Difficulty, champion: int) -> int:
        """The seed of a difficulty's challenger run for a champion.

        It counts the difficulty's place in easy, medium and hard
        (`DIFFICULTIES`), not in the config's list, so a run's seed does not
        depend on which difficulties the config lists or in what order.
        """
        return self.seed + 1000 * DIFFICULTIES.index(name) + champion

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
        """
        previous = champions[:champion][::-1][:MAX_PREVIOUS]
        values = dict(self.challenger)
        values.update(
            decision_steps=self.difficulty(name).decision_steps,
            planned_steps=start_steps + self.budget_decisions,
            stop_step=start_steps + self.budget_decisions,
            seed=self.run_seed(name, champion),
            scenarios=self.scenarios.model_dump(mode="json"),
            lineups=challenger_lineups(previous),
            gate={
                "config": self.gate_config(name).model_dump(mode="json"),
                "previous": previous,
            },
        )
        if champion > 0:
            values.pop("network", None)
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


def challenger_lineups(previous: list[str]) -> list[list[list[str]]]:
    """A challenger run's lineups, from the lineage's previous champions, newest
    first (none for champion 0).

    Champion 0: a stationary seat, the rule-based bot, the varied rule-based bot,
    and a free-for-all of two varied rule-based bots. Champion k: the run's latest
    snapshot, a seat of the newest three champions, the pool, the varied
    rule-based bot, and a free-for-all of champion k-1 and the pool.
    """
    if not previous:
        return [
            [[STATIONARY]],
            [[RULE_BASED]],
            [[RULE_BASED_VARIED]],
            [[RULE_BASED_VARIED], [RULE_BASED_VARIED]],
        ]
    return [
        [[LATEST]],
        [list(previous)],
        [[POOL]],
        [[RULE_BASED_VARIED]],
        [[previous[0]], [POOL]],
    ]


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


class LineageState(BaseModel):
    """A lineage, as `pipeline.json` records it.

    Attributes:
        champions: Its champions' IDs in the champions registry, from champion 0
        end: How it ended, or None while it goes on
    """

    model_config = ConfigDict(extra="forbid")

    champions: list[str] = Field(default_factory=list)
    end: LineageEnd | None = None


class CurrentRun(BaseModel):
    """The challenger run the pipeline is on."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    difficulty: Difficulty
    champion: int = Field(ge=0)


class PipelineState(BaseModel):
    """`pipeline.json`: each lineage's champions and end, and the current run."""

    model_config = ConfigDict(extra="forbid")

    lineages: dict[str, LineageState] = Field(default_factory=dict)
    current: CurrentRun | None = None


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
        stop_file: The pipeline's STOP file, which stops the run too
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
    server_url: str, device: str = "auto", **options: Any
) -> TrainerFactory:
    """The default trainer: a `LineupTrainer` on the game server.

    Args:
        server_url: The game server's base URL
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
    """Runs a pipeline config in an output directory: the lineages, promotion and
    resume.

    A second pipeline on the same directory is refused while one runs. A STOP
    file in the directory stops the current run, which saves a checkpoint, and
    then the pipeline. With `resume`, the pipeline continues the current run from
    its newest checkpoint; a champion found in the champions registry and not in
    `pipeline.json`, left by a stop between the two, is adopted, not promoted
    again.
    """

    def __init__(
        self,
        config: PipelineConfig,
        out_dir: str | Path,
        trainer_factory: TrainerFactory,
        *,
        resume: bool = False,
    ) -> None:
        self.config = config
        self.out_dir = Path(out_dir)
        self._trainer_factory = trainer_factory
        self._resume = resume
        self.state = PipelineState()

    @property
    def stop_file(self) -> Path:
        return self.out_dir / STOP_FILE

    @property
    def champions_path(self) -> Path:
        return self.out_dir / CHAMPIONS_DIR

    def run_dir(self, difficulty: str, champion: int) -> Path:
        """A challenger run's output directory."""
        return self.out_dir / difficulty / f"challenger-{champion}"

    def run(self) -> PipelineExit:
        """Train every lineage, or stop on a STOP file or Ctrl+C.

        Raises:
            PipelineLockedError: If another pipeline runs on the directory
            PipelineStateError: If the directory has a pipeline and resume is not
                set, or holds a STOP file
            PromotionError: If a champion would be promoted twice
            Whatever a run raises, after it saved its checkpoint
        """
        self.out_dir.mkdir(parents=True, exist_ok=True)
        lock = filelock.FileLock(str(self.out_dir / LOCK_FILE), timeout=0)
        try:
            lock.acquire()
        except filelock.Timeout:
            raise PipelineLockedError(
                f"Another pipeline is running on {self.out_dir}"
            ) from None
        try:
            return self._run_locked()
        finally:
            lock.release()

    # ------------------------------------------------------------------
    # State
    # ------------------------------------------------------------------

    def _load_state(self) -> None:
        path = self.out_dir / PIPELINE_FILE
        if not path.exists():
            self.state = PipelineState()
            return
        if not self._resume:
            raise PipelineStateError(
                f"{self.out_dir} already holds a pipeline; continue it with --resume "
                "or choose another --out"
            )
        try:
            self.state = PipelineState.model_validate_json(read_text(path))
        except ValidationError as e:
            raise PipelineStateError(f"{path} cannot be read: {e}") from None

    def _save_state(self) -> None:
        replace_text(
            self.out_dir / PIPELINE_FILE,
            json.dumps(self.state.model_dump(mode="json"), indent=2) + "\n",
        )

    def _lineage(self, difficulty: str) -> LineageState:
        return self.state.lineages.setdefault(difficulty, LineageState())

    def _adopt_champions(self, champions: ModelRegistry) -> None:
        """Add the champions the registry holds and `pipeline.json` does not."""
        by_number: dict[tuple[str | None, int | None], str] = {
            (m.difficulty, m.champion): m.model_id for m in champions.list_models()
        }
        for difficulty in self.config.difficulties:
            lineage = self._lineage(difficulty.name)
            while (difficulty.name, len(lineage.champions)) in by_number:
                model_id = by_number[(difficulty.name, len(lineage.champions))]
                logger.info(
                    "Adopting %s champion %d, %s, from the champions registry",
                    difficulty.name,
                    len(lineage.champions),
                    model_id,
                )
                lineage.champions.append(model_id)
        self._save_state()

    # ------------------------------------------------------------------
    # The lineages
    # ------------------------------------------------------------------

    def _run_locked(self) -> PipelineExit:
        if self.stop_file.exists():
            raise PipelineStateError(
                f"{self.stop_file} is there, which would stop the pipeline at once; "
                "remove it first"
            )
        self._load_state()
        champions = ModelRegistry(self.champions_path)
        self._adopt_champions(champions)
        resuming = self.state.current if self._resume else None

        for difficulty in self.config.difficulties:
            name = difficulty.name
            lineage = self._lineage(name)
            while lineage.end is None:
                k = len(lineage.champions)
                if k >= self.config.champions_per_lineage:
                    lineage.end = "complete"
                    logger.info("The %s lineage is complete: %d champions", name, k)
                    self._save_state()
                    break
                current = CurrentRun(difficulty=name, champion=k)
                resume_run = current == resuming
                self.state.current = current
                self._save_state()
                result = self._run_challenger(champions, name, k, resume_run)
                resuming = None
                if result.passed is not None:
                    model_id = self._promote(champions, name, k, result.passed)
                    lineage.champions.append(model_id)
                    self._save_state()
                elif result.stopped or result.interrupted:
                    logger.info(
                        "Stopped in %s; continue with --resume",
                        self.run_dir(name, k),
                    )
                    return PipelineExit.STOPPED
                else:
                    lineage.end = "failed" if k == 0 else "plateau"
                    logger.info(
                        "The %s lineage ends %s: champion %d's run spent its "
                        "budget of %s decisions without a pass",
                        name,
                        lineage.end,
                        k,
                        f"{self.config.budget_decisions:,}",
                    )
                    self._save_state()

        self.state.current = None
        self._save_state()
        missing = [
            d.name
            for d in self.config.difficulties
            if not self._lineage(d.name).champions
        ]
        if missing:
            logger.info("No champion 0 for: %s", ", ".join(missing))
            return PipelineExit.FAILED_LINEAGE
        return PipelineExit.COMPLETE

    def _run_challenger(
        self, champions: ModelRegistry, name: Difficulty, k: int, resume: bool
    ) -> LineupRunResult:
        """Run (or continue) the challenger run for a lineage's champion k."""
        directory = self.run_dir(name, k)
        lineage = self._lineage(name).champions
        if resume:
            passed = self._passed_snapshot(directory, name, k)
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

        spec_path = directory / "spec.yaml"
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

    def _passed_snapshot(
        self, directory: Path, name: Difficulty, k: int
    ) -> ModelMetadata | None:
        """The snapshot of a run that passed its gate and was registered, if any."""
        registry_path = directory / "registry"
        if not StorageBackend.holds_registry(registry_path):
            return None
        for metadata in reversed(ModelRegistry(registry_path).list_models()):
            if metadata.hyperparameters.get("lineup_spec", {}).get("name") != spec_name(
                name, k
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
        self,
        champions: ModelRegistry,
        name: Difficulty,
        k: int,
        snapshot: ModelMetadata,
    ) -> str:
        """Register a passing snapshot as a lineage's champion k.

        The gate report is copied first, so a champion in the registry always
        has its report beside it.

        Raises:
            PromotionError: If the registry already holds that champion
        """
        for metadata in champions.list_models():
            if metadata.difficulty == name and metadata.champion == k:
                raise PromotionError(
                    f"{name} champion {k} is already {metadata.model_id} in "
                    f"{champions.registry_path}"
                )
        directory = self.run_dir(name, k)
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
