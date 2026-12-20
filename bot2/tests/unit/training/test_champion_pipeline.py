"""Unit tests for the champion pipeline (issue #427, scenario 2).

Challenger runs are fakes: each registers scripted snapshots in its scratch
registry, writes their gate reports and checkpoints, and passes, spends its
budget, stops or is killed as a test says. The champions registry is a temporary
directory.

Tests cover:
- The pipeline config and what it refuses
- Each run's spec: its lineups, starting model, decision steps and gate
- Promotion, chaining from champion to champion, and how a lineage ends
- Resume: a champion registered and not recorded, a run killed mid-way, STOP,
  and the lock that refuses a second pipeline
"""

import functools
import json
import os
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import filelock
import pytest
import yaml
from stable_baselines3 import PPO

from bot.training.champion_pipeline import (
    CHAMPIONS_DIR,
    LOCK_FILE,
    PIPELINE_FILE,
    ChallengerRun,
    ChampionPipeline,
    PipelineConfig,
    PipelineConfigError,
    PipelineExit,
    PipelineLockedError,
    PipelineStateError,
    PromotionError,
    TrainerFactory,
    lineup_trainer_factory,
    load_pipeline_config,
)
from bot.training.lineups.trainer import (
    GATES_DIR,
    STOP_FILE,
    LineupRunResult,
    LineupTrainer,
)
from bot.training.registry import ModelMetadata, ModelRegistry, TrainingMetrics
from tests.unit.fixed_spaces_env import FixedSpacesEnv
from tests.unit.training.gate_fakes import (
    ScriptedGates,
    gate_layouts,
    small_gate,
    write_stop,
)
from tests.unit.training.lineup_fakes import fake_worker_env
from tests.unit.training.lineup_specs import fresh_spec_values

_BOT2 = Path(__file__).resolve().parents[3]

SNAPSHOT_STEPS = 100
"""The steps between a fake run's snapshots."""


def template() -> dict[str, Any]:
    """The test lineup spec, without the fields the pipeline sets."""
    values = fresh_spec_values()
    for name in ("lineups", "seed", "planned_steps", "stop_step"):
        del values[name]
    return values


def config_values(
    difficulties: tuple[str, ...] = ("easy",),
    champions_per_lineage: int = 3,
    **overrides: Any,
) -> dict[str, Any]:
    steps = {"easy": 6, "medium": 3, "hard": 1}
    values: dict[str, Any] = {
        "difficulties": [{"name": d, "decision_steps": steps[d]} for d in difficulties],
        "champions_per_lineage": champions_per_lineage,
        "budget_decisions": 1000,
        "gate": small_gate(),
        "challenger": template(),
    }
    values.update(overrides)
    return values


def make_config(**options: Any) -> PipelineConfig:
    return PipelineConfig.model_validate(config_values(**options))


_MODEL: PPO | None = None


def _model() -> PPO:
    """One small PPO model, which every fake snapshot saves."""
    global _MODEL
    if _MODEL is None:
        _MODEL = PPO(
            "MlpPolicy",
            FixedSpacesEnv(),
            device="cpu",
            n_steps=8,
            batch_size=8,
            policy_kwargs={"net_arch": [16]},
        )
    return _MODEL


@dataclass
class Plan:
    """What a fake run does: a snapshot for each entry of `snapshots`, passing
    where it is True, then `end` if none passed: "budget" (returns having spent
    it), "stop" (a STOP file), "interrupt" (Ctrl+C) or "kill" (raises after a
    checkpoint)."""

    snapshots: list[bool] = field(default_factory=lambda: [False, True])
    end: str = "budget"


class Killed(BaseException):
    """A kill of the pipeline's process, at a chosen point."""


class FakeTrainers:
    """A trainer factory of fake runs, following a plan per (difficulty, champion).

    Attributes:
        runs: Every run it was asked for, in order
    """

    def __init__(self, plans: dict[tuple[str, int], Plan] | None = None) -> None:
        self.plans = plans or {}
        self.runs: list[ChallengerRun] = []
        self.registered_at_start: list[list[str]] = []

    def __call__(self, run: ChallengerRun) -> "FakeTrainer":
        self.runs.append(run)
        self.registered_at_start.append(
            [m.model_id for m in ModelRegistry(run.registry_path).list_models()]
        )
        return FakeTrainer(run, self.plans.get((run.difficulty, run.champion), Plan()))


class FakeTrainer:
    def __init__(self, run: ChallengerRun, plan: Plan) -> None:
        self.run_ = run
        self.plan = plan

    def run(self) -> LineupRunResult:
        run, spec = self.run_, self.run_.spec_file.spec
        registry = ModelRegistry(run.registry_path)
        start = (
            0
            if spec.init_model_id is None
            else registry.get_metadata(
                spec.init_model_id
            ).training_metrics.total_timesteps
        )
        result = LineupRunResult()
        steps = start
        if run.resume is not None:
            steps = int(run.resume.stem.removeprefix("checkpoint_"))
        for passes in self.plan.snapshots:
            steps += SNAPSHOT_STEPS
            metadata = self._snapshot(registry, steps, passes)
            result.snapshots.append(metadata)
            if passes:
                result.passed = metadata
                result.checkpoint = self._checkpoint(steps)
                return result
        steps += SNAPSHOT_STEPS
        result.checkpoint = self._checkpoint(steps)
        if self.plan.end == "stop":
            result.stopped = True
        elif self.plan.end == "interrupt":
            result.interrupted = True
        elif self.plan.end == "kill":
            raise Killed
        return result

    def _snapshot(
        self, registry: ModelRegistry, steps: int, passes: bool
    ) -> ModelMetadata:
        run, spec = self.run_, self.run_.spec_file.spec
        model_id = registry.register_sb3_model(
            model=_model(),
            opponent_model_id=spec.init_model_id,
            training_metrics=TrainingMetrics(
                total_episodes=1,
                total_timesteps=steps,
                average_reward=0.0,
                average_episode_length=1.0,
                win_rate=1.0 if passes else 0.0,
                average_kills=0.0,
                average_deaths=0.0,
                kills_deaths_ratio=0.0,
            ),
            hyperparameters={"lineup_spec": {"name": run.spec_file.name}},
            training_duration_seconds=1.0,
            notes=spec.notes,
            decision_ticks=spec.decision_ticks,
        )
        report = run.directory / GATES_DIR / f"{model_id}.json"
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(
            json.dumps(
                {
                    "model_id": model_id,
                    "previous": spec.gate.previous if spec.gate else [],
                    "result": "pass" if passes else "fail",
                }
            ),
            encoding="utf-8",
        )
        return registry.get_metadata(model_id)

    def _checkpoint(self, steps: int) -> Path:
        path = self.run_.directory / f"checkpoint_{steps}.zip"
        path.write_bytes(b"checkpoint")
        return path


def run_pipeline(
    out: Path,
    trainers: TrainerFactory,
    resume: bool = False,
    **options: Any,
) -> tuple[PipelineExit, ChampionPipeline]:
    pipeline = ChampionPipeline(make_config(**options), out, trainers, resume=resume)
    return pipeline.run(), pipeline


def champions(out: Path) -> list[ModelMetadata]:
    return ModelRegistry(out / CHAMPIONS_DIR).list_models()


def state(out: Path) -> dict[str, Any]:
    return json.loads((out / PIPELINE_FILE).read_text(encoding="utf-8"))


class TestPipelineConfig:
    @pytest.mark.parametrize(
        ("change", "field"),
        [
            (lambda v: v.update(colour="red"), "colour"),
            (
                lambda v: v["difficulties"].append(
                    {"name": "brutal", "decision_steps": 2}
                ),
                "difficulties.1.name",
            ),
            (
                lambda v: v["difficulties"].append(
                    {"name": "easy", "decision_steps": 2}
                ),
                "difficulties[1].name: easy is listed more than once",
            ),
            (
                lambda v: v["difficulties"][0].update(decision_steps=13),
                "difficulties[0].decision_steps: 13",
            ),
            (
                lambda v: v["difficulties"][0].update(colour="red"),
                "difficulties.0.colour",
            ),
            (
                lambda v: v["difficulties"][0].update(
                    gate={"thresholds": {"previous": 2}}
                ),
                "difficulties[0].gate",
            ),
            (lambda v: v["gate"].update(colour="red"), "gate.colour"),
            (lambda v: v["challenger"].update(lineups=[]), "challenger.lineups"),
            (lambda v: v["challenger"].update(seed=1), "challenger.seed"),
            (
                lambda v: v["challenger"].update(init_model_id="ppo_gen_000"),
                "challenger.init_model_id",
            ),
            (
                lambda v: v["challenger"].update(colour="red"),
                "challenger: 1 validation",
            ),
            (lambda v: v["challenger"].update(colour="red"), "colour"),
            (lambda v: v["challenger"].pop("network"), "network"),
            (lambda v: v.update(champions_per_lineage=0), "champions_per_lineage"),
        ],
    )
    def test_validation(
        self, tmp_path: Path, change: Callable[[dict[str, Any]], Any], field: str
    ) -> None:
        """AC2.7: an unknown key, a difficulty outside easy, medium and hard, a
        repeated difficulty, or 4 x decision_steps above 50 is refused, naming
        the field, before any room is created."""
        values = config_values(("easy",))
        change(values)
        path = tmp_path / "pipeline.yaml"
        path.write_text(yaml.safe_dump(values), encoding="utf-8")
        with pytest.raises(PipelineConfigError) as error:
            load_pipeline_config(path)
        assert field in str(error.value)
        assert str(path) in str(error.value)

    def test_decision_steps_bound(self) -> None:
        """AC2.7: 12 steps of 4 ticks (48) fits in 50; 13 does not."""
        values = config_values(("easy",))
        values["difficulties"][0]["decision_steps"] = 12
        assert (
            PipelineConfig.model_validate(values).difficulty("easy").decision_ticks
            == 48
        )
        values["difficulties"][0]["decision_steps"] = 13
        with pytest.raises(ValueError, match=r"difficulties\[0\]\.decision_steps: 13"):
            PipelineConfig.model_validate(values)

    def test_exit_codes(self) -> None:
        """The script's exit codes, as its docstring and the docs give them."""
        assert [int(code) for code in PipelineExit] == [0, 1, 2, 3]
        assert PipelineExit.COMPLETE == 0
        assert PipelineExit.FAILED_LINEAGE == 1
        assert PipelineExit.ERROR == 2
        assert PipelineExit.STOPPED == 3

    def test_committed_config_loads(self) -> None:
        """bot2/config/pipeline.yaml is the issue's pipeline."""
        config = load_pipeline_config(_BOT2 / "config" / "pipeline.yaml")
        assert [(d.name, d.decision_steps) for d in config.difficulties] == [
            ("easy", 6),
            ("medium", 3),
            ("hard", 1),
        ]
        assert [d.decision_ticks for d in config.difficulties] == [24, 12, 4]
        assert config.champions_per_lineage == 5
        assert config.budget_decisions == 30_000_000
        spec = config.challenger_spec("easy", 0, [], 0)
        assert spec.stop_step == spec.planned_steps == 30_000_000

    @pytest.mark.parametrize(
        "listed",
        [("easy", "medium", "hard"), ("medium",), ("hard", "medium")],
    )
    def test_run_seed(self, listed: tuple[str, ...]) -> None:
        """AC1.5: medium champion 2's run has seed + 1002 whatever difficulties
        the config lists, and in what order."""
        config = make_config(difficulties=listed, seed=7)
        assert config.run_seed("medium", 2) == 7 + 1002
        assert config.challenger_spec("medium", 2, ["a", "b"], 0).seed == 7 + 1002

    def test_committed_config_seeds(self) -> None:
        """AC1.5: with the committed config every seed is what the order of its
        list gave before: 1000 per difficulty before it, plus the champion."""
        config = load_pipeline_config(_BOT2 / "config" / "pipeline.yaml")
        for index, difficulty in enumerate(config.difficulties):
            for champion in range(config.champions_per_lineage):
                assert (
                    config.run_seed(difficulty.name, champion)
                    == config.seed + 1000 * index + champion
                )

    def test_gate_overrides(self) -> None:
        """A difficulty's gate overrides lay over the pipeline's gate, for it
        only, and every gate draws the pipeline's scenarios."""
        values = config_values(("easy", "hard"), scenarios={"spikes": "off"})
        values["difficulties"][0]["gate"] = {"thresholds": {"rule_based": 0.7}}
        config = PipelineConfig.model_validate(values)
        easy, hard = config.gate_config("easy"), config.gate_config("hard")
        assert easy.thresholds.rule_based == 0.7
        assert easy.thresholds.previous == 0.55
        assert hard.thresholds.rule_based == 0.80
        assert easy.episodes.previous == small_gate()["episodes"]["previous"]
        assert easy.scenarios.spikes == hard.scenarios.spikes == "off"
        spec = config.challenger_spec("easy", 0, [], 0)
        assert spec.scenarios is not None and spec.scenarios.spikes == "off"


class TestChampionPipeline:
    def test_lineups(self) -> None:
        """AC2.2: champion 0's spec has the four lineups and no init_model_id;
        champion 3's has the five, with champions 2, 1 and 0 in its champion
        seat."""
        config = make_config()
        zero = config.challenger_spec("easy", 0, [], 0)
        assert zero.init_model_id is None
        assert zero.network is not None
        assert zero.lineups == [
            [["stationary"]],
            [["rule_based"]],
            [["rule_based_varied"]],
            [["rule_based_varied"], ["rule_based_varied"]],
        ]
        assert zero.gate is not None and zero.gate.previous == []

        lineage = ["ppo_gen_000", "ppo_gen_004", "ppo_gen_009"]
        three = config.challenger_spec("easy", 3, lineage, 5000)
        assert three.init_model_id == "ppo_gen_009"
        assert three.network is None
        assert three.lineups == [
            [["latest"]],
            [["ppo_gen_009", "ppo_gen_004", "ppo_gen_000"]],
            [["pool"]],
            [["rule_based_varied"]],
            [["ppo_gen_009"], ["pool"]],
        ]
        assert three.gate is not None
        assert three.gate.previous == ["ppo_gen_009", "ppo_gen_004", "ppo_gen_000"]
        # The budget is counted from its start, which is where its schedules end.
        assert three.stop_step == three.planned_steps == 6000
        # Champion 5 plays the newest three only.
        five = config.challenger_spec(
            "easy", 5, [f"ppo_gen_00{i}" for i in range(5)], 0
        )
        assert five.lineups[1] == [["ppo_gen_004", "ppo_gen_003", "ppo_gen_002"]]

    def test_promotes_and_chains(self, tmp_path: Path) -> None:
        """AC2.1: a run whose second snapshot passes is promoted as champion 1;
        the next run starts from it, with champions 0 and 1 in its scratch
        registry."""
        trainers = FakeTrainers({("easy", 0): Plan([True])})
        code, _ = run_pipeline(tmp_path, trainers)
        assert code == PipelineExit.COMPLETE
        promoted = champions(tmp_path)
        assert [(m.difficulty, m.champion) for m in promoted] == [
            ("easy", 0),
            ("easy", 1),
            ("easy", 2),
        ]
        zero, one, _ = promoted
        assert [r.champion for r in trainers.runs] == [0, 1, 2]
        first, second, third = trainers.runs
        assert first.spec_file.spec.init_model_id is None
        assert trainers.registered_at_start[0] == []
        # Champion 1's run started from champion 0, which its registry held.
        assert second.spec_file.spec.init_model_id == zero.model_id
        assert trainers.registered_at_start[1] == [zero.model_id]
        # Its second snapshot passed; champion 2's run starts from it.
        assert one.training_metrics.total_timesteps == 3 * SNAPSHOT_STEPS
        assert third.spec_file.spec.init_model_id == one.model_id
        assert sorted(trainers.registered_at_start[2]) == sorted(
            [zero.model_id, one.model_id]
        )
        assert third.spec_file.name == "easy-champion-2"
        assert third.directory == tmp_path / "easy" / "challenger-2"
        assert third.registry_path == tmp_path / "easy" / "challenger-2" / "registry"
        written = yaml.safe_load((third.directory / "spec.yaml").read_text())
        assert written["init_model_id"] == one.model_id
        recorded = state(tmp_path)
        assert recorded["lineages"]["easy"] == {
            "champions": [m.model_id for m in promoted],
            "end": "complete",
        }
        assert recorded["current"] is None

    def test_lineups_stay_in_difficulty(self, tmp_path: Path) -> None:
        """AC2.3: a medium run's lineups name only medium champions, its spec has
        decision_steps 3, and its champion has decision_ticks 12."""
        trainers = FakeTrainers()
        code, pipeline = run_pipeline(
            tmp_path, trainers, difficulties=("easy", "medium"), champions_per_lineage=2
        )
        assert code == PipelineExit.COMPLETE
        lineages = pipeline.state.lineages
        easy, medium = set(lineages["easy"].champions), lineages["medium"].champions
        [run] = [
            r for r in trainers.runs if (r.difficulty, r.champion) == ("medium", 1)
        ]
        spec = run.spec_file.spec
        assert spec.decision_steps == 3
        named = {name for lineup in spec.lineups for seat in lineup for name in seat}
        assert medium[0] in named
        assert not named & easy
        assert spec.gate is not None and spec.gate.previous == [medium[0]]
        # Its scratch registry holds only medium champions.
        held = {m.model_id for m in ModelRegistry(run.registry_path).list_models()}
        assert medium[0] in held and not held & easy
        by_id = {m.model_id: m for m in champions(tmp_path)}
        assert [by_id[m].decision_ticks for m in medium] == [12, 12]
        assert {by_id[m].decision_ticks for m in easy} == {24}
        assert {by_id[m].difficulty for m in medium} == {"medium"}

    def test_lineage_ends(self, tmp_path: Path) -> None:
        """AC2.4: a run that spends its budget with no pass ends its lineage
        plateau, or failed for champion 0; the next difficulty starts, and a
        pipeline with a failed lineage exits 1."""
        trainers = FakeTrainers(
            {
                ("easy", 1): Plan([False, False]),
                ("medium", 0): Plan([False]),
            }
        )
        code, pipeline = run_pipeline(
            tmp_path,
            trainers,
            difficulties=("easy", "medium", "hard"),
            champions_per_lineage=2,
        )
        assert code == PipelineExit.FAILED_LINEAGE
        assert [(r.difficulty, r.champion) for r in trainers.runs] == [
            ("easy", 0),
            ("easy", 1),
            ("medium", 0),
            ("hard", 0),
            ("hard", 1),
        ]
        lineages = state(tmp_path)["lineages"]
        assert lineages["easy"]["end"] == "plateau"
        assert len(lineages["easy"]["champions"]) == 1
        assert lineages["medium"] == {"champions": [], "end": "failed"}
        assert lineages["hard"]["end"] == "complete"
        assert len(lineages["hard"]["champions"]) == 2

        # Every lineage with its champion 0 exits 0, even after a plateau.
        other = tmp_path / "other"
        code, _ = run_pipeline(
            other,
            FakeTrainers({("easy", 1): Plan([False])}),
            champions_per_lineage=2,
        )
        assert code == PipelineExit.COMPLETE
        assert state(other)["lineages"]["easy"]["end"] == "plateau"

    def test_promotion(self, tmp_path: Path) -> None:
        """AC2.5: the champions registry holds medium champion 2 with its tags,
        and its gate report; easy and medium champions have different IDs; a
        second promotion of one difficulty and number is refused."""
        code, pipeline = run_pipeline(
            tmp_path, FakeTrainers(), difficulties=("easy", "medium")
        )
        assert code == PipelineExit.COMPLETE
        promoted = champions(tmp_path)
        assert len({m.model_id for m in promoted}) == len(promoted) == 6
        [two] = [m for m in promoted if (m.difficulty, m.champion) == ("medium", 2)]
        assert two.model_id == pipeline.state.lineages["medium"].champions[2]
        assert two.decision_ticks == 12
        assert two.notes is not None
        assert "promoted from snapshot" in two.notes
        assert "medium/challenger-2" in two.notes
        assert str(tmp_path) not in two.notes
        report = tmp_path / CHAMPIONS_DIR / "medium-2.json"
        assert json.loads(report.read_text())["result"] == "pass"
        # The snapshot's evaluations and training carry over.
        source = ModelRegistry(tmp_path / "medium" / "challenger-2" / "registry")
        [snapshot] = [
            m
            for m in source.list_models()
            if m.hyperparameters.get("lineup_spec", {}).get("name")
            == "medium-champion-2"
            and m.training_metrics.win_rate == 1.0
        ]
        assert two.training_metrics == snapshot.training_metrics
        assert two.evaluations == snapshot.evaluations
        easy = set(pipeline.state.lineages["easy"].champions)
        assert not easy & set(pipeline.state.lineages["medium"].champions)

        with pytest.raises(PromotionError, match="medium champion 2 is already"):
            pipeline._promote(
                ModelRegistry(tmp_path / CHAMPIONS_DIR), "medium", 2, snapshot
            )
        assert len(champions(tmp_path)) == 6

    def test_resume(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """AC2.6: a pipeline killed after registering a champion and before
        writing pipeline.json adopts it on --resume and does not register it
        twice; one killed during a run resumes it from its newest checkpoint."""
        register_copy = ModelRegistry.register_copy
        calls: list[int | None] = []

        def killed_after(self: ModelRegistry, *args: Any, **kwargs: Any) -> str:
            model_id = register_copy(self, *args, **kwargs)
            calls.append(kwargs.get("champion"))
            if kwargs.get("champion") == 1:
                raise Killed
            return model_id

        monkeypatch.setattr(ModelRegistry, "register_copy", killed_after)
        with pytest.raises(Killed):
            run_pipeline(tmp_path, FakeTrainers())
        # Registered, and not recorded.
        assert [(m.difficulty, m.champion) for m in champions(tmp_path)] == [
            ("easy", 0),
            ("easy", 1),
        ]
        assert len(state(tmp_path)["lineages"]["easy"]["champions"]) == 1
        assert state(tmp_path)["current"] == {"difficulty": "easy", "champion": 1}

        # Without --resume, the directory is refused.
        with pytest.raises(PipelineStateError, match="--resume"):
            run_pipeline(tmp_path, FakeTrainers())

        # Champion 2's run is killed after its first checkpoints.
        trainers = FakeTrainers({("easy", 2): Plan([False, False], end="kill")})
        with pytest.raises(Killed):
            run_pipeline(tmp_path, trainers, resume=True)
        assert [r.champion for r in trainers.runs] == [2]
        assert calls == [0, 1]
        lineage = state(tmp_path)["lineages"]["easy"]["champions"]
        assert lineage == [m.model_id for m in champions(tmp_path)]
        run_dir = tmp_path / "easy" / "challenger-2"
        # Champion 1 at 400 steps; snapshots at 500 and 600, a checkpoint at 700.
        newest = run_dir / f"checkpoint_{7 * SNAPSHOT_STEPS}.zip"
        assert newest.is_file()

        trainers = FakeTrainers({("easy", 2): Plan([True])})
        code, _ = run_pipeline(tmp_path, trainers, resume=True)
        assert code == PipelineExit.COMPLETE
        [resumed] = trainers.runs
        assert resumed.resume == newest
        # Its snapshots from before the kill are still in its registry.
        assert len(trainers.registered_at_start[0]) == 2 + 2
        assert [(m.difficulty, m.champion) for m in champions(tmp_path)] == [
            ("easy", 0),
            ("easy", 1),
            ("easy", 2),
        ]
        assert calls == [0, 1, 2]

    def test_stop_and_resume(self, tmp_path: Path) -> None:
        """A run stopped by STOP stops the pipeline, which exits 3 with the run
        as its current one; a STOP left in place is refused; --resume continues
        the run from its newest checkpoint and loses no champion."""
        trainers = FakeTrainers({("easy", 1): Plan([False], end="stop")})
        code, _ = run_pipeline(tmp_path, trainers)
        assert code == PipelineExit.STOPPED
        assert trainers.runs[-1].stop_file == tmp_path / STOP_FILE
        assert state(tmp_path)["current"] == {"difficulty": "easy", "champion": 1}
        assert len(champions(tmp_path)) == 1

        (tmp_path / STOP_FILE).write_text("")
        with pytest.raises(PipelineStateError, match="remove it first"):
            run_pipeline(tmp_path, FakeTrainers(), resume=True)
        (tmp_path / STOP_FILE).unlink()

        trainers = FakeTrainers()
        code, _ = run_pipeline(tmp_path, trainers, resume=True)
        assert code == PipelineExit.COMPLETE
        assert trainers.runs[0].champion == 1
        assert trainers.runs[0].resume is not None
        assert trainers.runs[0].resume.name.startswith("checkpoint_")
        # Champion 2's run is new.
        assert trainers.runs[1].resume is None
        assert len(champions(tmp_path)) == 3

    def test_passed_run_is_promoted_on_resume(self, tmp_path: Path) -> None:
        """A run that passed, killed before its promotion, is promoted on resume
        without training again."""

        def kill_promotion(*args: Any, **kwargs: Any) -> str:
            raise Killed

        pipeline = ChampionPipeline(make_config(), tmp_path, FakeTrainers())
        pipeline._promote = kill_promotion  # type: ignore[method-assign]
        with pytest.raises(Killed):
            pipeline.run()
        assert champions(tmp_path) == []

        trainers = FakeTrainers()
        code, _ = run_pipeline(tmp_path, trainers, resume=True)
        assert code == PipelineExit.COMPLETE
        assert [r.champion for r in trainers.runs] == [1, 2]
        assert len(champions(tmp_path)) == 3

    def test_interrupted_run_stops_the_pipeline(self, tmp_path: Path) -> None:
        """A run ended by Ctrl+C stops the pipeline, which exits 3."""
        trainers = FakeTrainers({("easy", 0): Plan([False], end="interrupt")})
        code, _ = run_pipeline(tmp_path, trainers)
        assert code == PipelineExit.STOPPED == 3
        assert state(tmp_path)["current"] == {"difficulty": "easy", "champion": 0}
        assert state(tmp_path)["lineages"]["easy"] == {"champions": [], "end": None}

    def test_run_without_checkpoint_starts_again(self, tmp_path: Path) -> None:
        """On --resume, a current run that saved no checkpoint starts again in a
        fresh directory."""
        trainers = FakeTrainers({("easy", 1): Plan([False], end="kill")})
        with pytest.raises(Killed):
            run_pipeline(tmp_path, trainers)
        run_dir = tmp_path / "easy" / "challenger-1"
        for checkpoint in run_dir.glob("checkpoint_*.zip"):
            checkpoint.unlink()
        (run_dir / "leftover.txt").write_text("from the attempt before")

        trainers = FakeTrainers()
        code, _ = run_pipeline(tmp_path, trainers, resume=True)
        assert code == PipelineExit.COMPLETE
        first = trainers.runs[0]
        assert (first.champion, first.resume) == (1, None)
        assert not (run_dir / "leftover.txt").exists()
        # Its registry holds champion 0 again, and not the old attempt's snapshot.
        assert len(trainers.registered_at_start[0]) == 1

    def test_run_stopped_at_its_stop_step_spends_its_budget(
        self, tmp_path: Path
    ) -> None:
        """On --resume, a run whose newest checkpoint is at its stop step ends its
        lineage as if it had spent its budget, without training."""
        # Champion 0 at 200 steps; champion 1's stop step is 1,200: nine failing
        # snapshots, then a STOP with its checkpoint at 1,200.
        trainers = FakeTrainers({("easy", 1): Plan([False] * 9, end="stop")})
        code, _ = run_pipeline(tmp_path, trainers)
        assert code == PipelineExit.STOPPED
        assert (tmp_path / "easy" / "challenger-1" / "checkpoint_1200.zip").is_file()

        trainers = FakeTrainers()
        code, _ = run_pipeline(tmp_path, trainers, resume=True)
        assert code == PipelineExit.COMPLETE
        assert trainers.runs == []
        assert state(tmp_path)["lineages"]["easy"]["end"] == "plateau"

    def test_unreadable_state_is_refused(self, tmp_path: Path) -> None:
        """A pipeline.json that does not parse is refused, naming the file, and
        the script exits 2."""
        tmp_path.mkdir(exist_ok=True)
        (tmp_path / PIPELINE_FILE).write_text('{"lineages": 3}', encoding="utf-8")
        with pytest.raises(PipelineStateError, match="pipeline.json cannot be read"):
            run_pipeline(tmp_path, FakeTrainers(), resume=True)

        config = tmp_path / "pipeline.yaml"
        config.write_text(yaml.safe_dump(config_values()), encoding="utf-8")
        result = subprocess.run(  # noqa: S603  argv is fixed, no shell
            [
                sys.executable,
                str(_BOT2 / "scripts" / "train_pipeline.py"),
                str(config),
                "--url",
                "http://127.0.0.1:9",
                "--out",
                str(tmp_path),
                "--resume",
            ],
            cwd=_BOT2,
            env={**os.environ, "PYTHONPATH": "src"},
            capture_output=True,
            text=True,
            timeout=300,
        )
        assert result.returncode == 2
        assert "cannot be read" in result.stderr

    def test_with_the_lineup_trainer(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The default trainer factory builds a LineupTrainer on the run's
        registry, spec, checkpoint and STOP file: a real champion 0 run passes its
        gate, registers in its scratch registry under its spec's name and is
        promoted; a stop before promotion promotes on --resume without
        training again; and the pipeline's STOP stops a real run."""
        fakes: dict[str, Any] = {
            "worker_env_factory": functools.partial(fake_worker_env),
            "gate_layouts": gate_layouts,
        }
        gates = ScriptedGates([True])
        factory = lineup_trainer_factory(
            "http://fake", "cpu", gate_player_factory=gates, **fakes
        )
        runs: list[ChallengerRun] = []

        def recording(run: ChallengerRun) -> Any:
            runs.append(run)
            trainer = factory(run)
            assert isinstance(trainer, LineupTrainer)
            return trainer

        def kill_promotion(*args: Any, **kwargs: Any) -> str:
            raise Killed

        pipeline = ChampionPipeline(
            make_config(champions_per_lineage=1, budget_decisions=3000),
            tmp_path,
            recording,
        )
        monkeypatch.setattr(pipeline, "_promote", kill_promotion)
        with pytest.raises(Killed):
            pipeline.run()
        [run] = runs
        scratch = ModelRegistry(run.registry_path).list_models()
        assert [m.hyperparameters["lineup_spec"]["name"] for m in scratch] == [
            "easy-champion-0"
        ]
        assert scratch[0].decision_ticks == 24
        assert gates.decision_steps == [6]
        assert (run.directory / GATES_DIR / f"{scratch[0].model_id}.json").is_file()
        # Four lineups of two rooms: rollouts of 800, so the first snapshot at 1,600.
        assert (run.directory / "checkpoint_1600.zip").is_file()

        code, _ = run_pipeline(
            tmp_path,
            recording,
            resume=True,
            champions_per_lineage=1,
            budget_decisions=3000,
        )
        assert code == PipelineExit.COMPLETE
        assert len(runs) == 1
        [champion] = champions(tmp_path)
        assert (champion.difficulty, champion.champion) == ("easy", 0)

        # A STOP in the pipeline's directory stops the real run of the next
        # champion, which is outside the run's own directory.
        other = tmp_path / "other"
        other.mkdir()
        gates = ScriptedGates([False], on_play=write_stop(other))
        factory = lineup_trainer_factory(
            "http://fake", "cpu", gate_player_factory=gates, **fakes
        )
        code, _ = run_pipeline(
            other, factory, champions_per_lineage=1, budget_decisions=3000
        )
        assert code == PipelineExit.STOPPED
        run_dir = other / "easy" / "challenger-0"
        assert not (run_dir / STOP_FILE).exists()
        assert ModelRegistry(run_dir / "registry").list_models() == []
        assert (run_dir / "checkpoint_1600.zip").is_file()

    def test_second_pipeline_is_refused(self, tmp_path: Path) -> None:
        """A second pipeline on the same directory is refused while one runs."""
        tmp_path.mkdir(exist_ok=True)
        lock = filelock.FileLock(str(tmp_path / LOCK_FILE))
        trainers = FakeTrainers()
        with lock, pytest.raises(PipelineLockedError, match="Another pipeline"):
            run_pipeline(tmp_path, trainers)
        assert trainers.runs == []

    def test_script_refuses_a_bad_config(self, tmp_path: Path) -> None:
        """AC2.7: the script exits 2 on a bad config, before any room."""
        values = config_values()
        values["difficulties"][0]["decision_steps"] = 13
        config = tmp_path / "pipeline.yaml"
        config.write_text(yaml.safe_dump(values), encoding="utf-8")
        result = subprocess.run(  # noqa: S603  argv is fixed, no shell
            [
                sys.executable,
                str(_BOT2 / "scripts" / "train_pipeline.py"),
                str(config),
                "--url",
                "http://127.0.0.1:9",
                "--out",
                str(tmp_path / "out"),
            ],
            cwd=_BOT2,
            env={**os.environ, "PYTHONPATH": "src"},
            capture_output=True,
            text=True,
            timeout=300,
        )
        assert result.returncode == PipelineExit.ERROR
        assert "difficulties[0].decision_steps" in result.stderr
        assert not (tmp_path / "out").exists()
