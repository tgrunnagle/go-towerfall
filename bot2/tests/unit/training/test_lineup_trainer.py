"""Unit tests for the lineup trainer's snapshots and resume (issue #388, scenario 3).

Workers are real processes on `FakeTrainingServer`; evaluations play scripted
episodes. The learner starts at 0 steps, rollouts are 400 steps and snapshots are
due every 1,000.

Tests cover:
- Snapshots on the interval, their evaluations and metadata
- Resuming: the next snapshot, `latest` and the schedules
- A failed evaluation, and the missed snapshot taken on resume
- The committed registry, refused before any worker starts
"""

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from bot.gym import SteppedVecEnv
from bot.models import RoomSettings
from bot.training.lineups.spec import load_spec
from bot.training.lineups.trainer import (
    COMMITTED_REGISTRY_DIR,
    CommittedRegistryError,
    LineupRunResult,
    LineupTrainer,
    stepped_eval_env_factory,
)
from bot.training.registry import ModelMetadata, ModelRegistry
from tests.unit.registry_models import add_sb3_model
from tests.unit.training.lineup_fakes import read_records
from tests.unit.training.lineup_helpers import (
    ScriptedEvaluations,
    make_trainer,
    record_updates,
)
from tests.unit.training.lineup_specs import EVAL_EPISODES, make_registry, write_spec

_BOT2 = Path(__file__).resolve().parents[3]


@pytest.fixture(scope="module")
def run(tmp_path_factory: pytest.TempPathFactory) -> tuple[LineupRunResult, Path]:
    """One run of 3,600 steps; its result and directory."""
    directory = tmp_path_factory.mktemp("run")
    return make_trainer(directory).run(), directory


def new_models(directory: Path) -> list[ModelMetadata]:
    """The models registered after the starting model."""
    return ModelRegistry(directory / "registry").list_models()[1:]


class TestLineupTrainer:
    def test_snapshot_records_decision_ticks(self, tmp_path: Path) -> None:
        """AC2.1: a run of 3 decision steps (of the rooms' 4 ticks) takes snapshots
        that decide every 12 ticks, and evaluates them at 3 decision steps."""
        evaluations = ScriptedEvaluations()
        result = make_trainer(
            tmp_path,
            spec=write_spec(tmp_path / "spec.yaml", decision_steps=3),
            evaluations=evaluations,
            stop_after=1600,
        ).run()
        assert [m.decision_ticks for m in result.snapshots] == [12]
        stored = ModelRegistry(tmp_path / "registry").get_metadata("ppo_gen_001")
        assert stored.decision_ticks == 12
        assert [spec.decision_steps for spec in evaluations.specs] == [3, 3, 3]
        # The default evaluation environment steps at that interval too.
        env = stepped_eval_env_factory("http://fake")(evaluations.specs[0])
        assert isinstance(env, SteppedVecEnv)
        assert env.decision_steps == 3
        env.close()

    def test_room_settings_reach_workers_and_evaluations(self, tmp_path: Path) -> None:
        """A spec's room settings create every worker's rooms and every
        evaluation's (#423)."""
        settings = {
            "map_types": ["foundry", "default"],
            "item_drops": True,
            "sudden_death": True,
            "lava_delay_sec": 30,
            "disabled_features": ["spikes"],
        }
        evaluations = ScriptedEvaluations()
        records = tmp_path / "records"
        records.mkdir()
        make_trainer(
            tmp_path,
            spec=write_spec(tmp_path / "spec.yaml", **settings),
            evaluations=evaluations,
            record_dir=records,
            stop_after=1600,
        ).run()
        expected = load_spec(tmp_path / "spec.yaml").spec.room_settings
        assert expected.maps == ("foundry", "default")
        written = read_records(records, "settings")
        assert sorted(written) == [0, 1]
        assert all(entries == [expected.model_dump()] for entries in written.values())
        assert evaluations.specs
        assert all(spec.room_settings == expected for spec in evaluations.specs)
        env = stepped_eval_env_factory("http://fake")(evaluations.specs[0])
        assert isinstance(env, SteppedVecEnv)
        assert env.room_settings == expected
        env.close()

    def test_scenarios_reach_workers_and_evaluations(self, tmp_path: Path) -> None:
        """A spec's scenarios and scenario_episodes reach every worker's rooms and
        every evaluation's, and the run counts its episodes' scenarios (#425)."""
        evaluations = ScriptedEvaluations()
        records = tmp_path / "records"
        records.mkdir()
        result = make_trainer(
            tmp_path,
            spec=write_spec(
                tmp_path / "spec.yaml",
                scenarios={"spikes": "off"},
                scenario_episodes=2,
                item_kinds=["bomb"],
            ),
            evaluations=evaluations,
            record_dir=records,
            stop_after=1600,
        ).run()
        spec = load_spec(tmp_path / "spec.yaml").spec
        expected = spec.scenario_settings
        assert expected is not None
        assert expected.item_kinds == ["bomb"]
        written = read_records(records, "scenarios")
        assert sorted(written) == [0, 1]
        assert all(
            entries == [{"scenarios": expected.model_dump(), "scenario_episodes": 2}]
            for entries in written.values()
        )
        assert evaluations.specs
        assert all(
            (s.scenarios, s.scenario_episodes, s.room_settings)
            == (expected, 2, RoomSettings())
            for s in evaluations.specs
        )
        env = stepped_eval_env_factory("http://fake")(evaluations.specs[0])
        assert isinstance(env, SteppedVecEnv)
        assert (env.scenarios, env.scenario_episodes) == (expected, 2)
        env.close()
        # The fake server's two maps both played, never with spikes on Foundry.
        assert {s.map_type for s in result.scenarios} == {"default", "foundry"}
        assert all(s.spikes for s in result.scenarios if s.map_type == "default")
        assert not any(s.spikes for s in result.scenarios if s.map_type == "foundry")
        assert sum(result.scenarios.values()) == sum(result.episodes)

    def test_snapshots_on_interval(self, run: tuple[LineupRunResult, Path]) -> None:
        """AC3.1: three new generations at 1,200, 2,000 and 3,200 steps."""
        result, directory = run
        models = new_models(directory)
        assert [m.model_id for m in models] == [
            "ppo_gen_001",
            "ppo_gen_002",
            "ppo_gen_003",
        ]
        assert [m.training_metrics.total_timesteps for m in models] == [
            1200,
            2000,
            3200,
        ]
        assert [m.model_id for m in result.snapshots] == [m.model_id for m in models]
        assert result.checkpoint == directory / "out" / "checkpoint_3600.zip"
        assert result.checkpoint.is_file()
        assert all(episodes > 0 for episodes in result.episodes)

    def test_snapshot_evaluations_recorded(
        self, run: tuple[LineupRunResult, Path]
    ) -> None:
        """AC3.2: rule_based, the latest model, and each extra evaluation."""
        _, directory = run
        latest = "ppo_gen_000"
        for model in new_models(directory):
            evaluations = model.evaluations
            assert [(e.opponent, e.num_opponents) for e in evaluations] == [
                ("rule_based", 1),
                (latest, 1),
                ("ppo_gen_000", 2),
            ]
            for e in evaluations:
                assert e.episodes == EVAL_EPISODES
                assert e.wins + e.losses + e.draws == e.episodes
            assert model.opponent_model_id == latest
            latest = model.model_id

    def test_metadata_records_the_spec(self, run: tuple[LineupRunResult, Path]) -> None:
        """AC3.3: episodes and duration trained, and the spec's name and SHA-256."""
        _, directory = run
        spec = load_spec(directory / "spec.yaml")
        for model in new_models(directory):
            assert model.training_metrics.total_episodes > 0
            assert model.training_duration_seconds > 0
            assert model.hyperparameters["lineup_spec"] == {
                "name": "spec",
                "sha256": spec.sha256,
            }
            assert model.hyperparameters["core"]["n_steps"] == 100
            assert model.notes == "A test run."
            # #412: its rooms step at the default 4 ticks
            assert model.decision_ticks == 4

    def test_resume_continues_snapshots_and_schedules(
        self, tmp_path: Path, run: tuple[LineupRunResult, Path]
    ) -> None:
        """AC3.4: the next snapshot, after the second; schedules as if never stopped."""
        _, uninterrupted = run
        with pytest.MonkeyPatch.context() as monkeypatch:
            full = record_updates(monkeypatch)
            make_trainer(tmp_path / "full").run()

        stopped = make_trainer(tmp_path, stop_after=2400).run()
        assert [m.training_metrics.total_timesteps for m in stopped.snapshots] == [
            1200,
            2000,
        ]
        assert stopped.checkpoint == tmp_path / "out" / "checkpoint_2400.zip"

        with pytest.MonkeyPatch.context() as monkeypatch:
            resumed_updates = record_updates(monkeypatch)
            trainer = make_trainer(tmp_path, resume=stopped.checkpoint)
            resumed = trainer.run()
        assert [m.model_id for m in resumed.snapshots] == ["ppo_gen_003"]
        third = resumed.snapshots[0]
        assert third.training_metrics.total_timesteps == 3200
        assert third.opponent_model_id == "ppo_gen_002"
        assert third.evaluations[1].opponent == "ppo_gen_002"

        first_resumed = resumed_updates[0]
        assert first_resumed.timesteps == 2800
        at_that_step = next(u for u in full if u.timesteps == 2800)
        assert first_resumed.lr == pytest.approx(at_that_step.lr, rel=1e-12)
        assert first_resumed.ent_coef == pytest.approx(at_that_step.ent_coef, rel=1e-12)
        # And both follow the spec's schedules from the starting model's 0 steps.
        assert at_that_step.ent_coef == pytest.approx(
            0.003 + 0.007 * (1 - 2400 / 10_000)
        )
        assert at_that_step.lr == pytest.approx(3e-4 * (1 - 2800 / 10_000))
        assert new_models(uninterrupted)[-1].training_metrics.total_timesteps == 3200

    def test_latest_is_this_runs(self, tmp_path: Path) -> None:
        """`latest` starts at the starting model, though the registry holds a later
        generation, and a resumed run's is its own last snapshot."""
        registry = make_registry(tmp_path / "registry")
        later = add_sb3_model(registry, seed=4)
        first = make_trainer(tmp_path, stop_after=1600).run()
        [snapshot] = first.snapshots
        assert snapshot.model_id != later
        assert snapshot.opponent_model_id == "ppo_gen_000"
        assert snapshot.evaluations[1].opponent == "ppo_gen_000"

        assert first.checkpoint is not None
        resumed = make_trainer(tmp_path, stop_after=2400, resume=first.checkpoint).run()
        [second] = resumed.snapshots
        assert second.training_metrics.total_timesteps == 2000
        assert second.opponent_model_id == snapshot.model_id

    def test_failed_evaluation_snapshot_taken_on_resume(self, tmp_path: Path) -> None:
        """AC3.5: nothing registered, a checkpoint, an error; the snapshot on resume."""
        with pytest.raises(RuntimeError, match="evaluation room lost"):
            make_trainer(tmp_path, evaluations=ScriptedEvaluations(fail=1)).run()
        assert new_models(tmp_path) == []
        checkpoint = tmp_path / "out" / "checkpoint_1200.zip"
        assert checkpoint.is_file()

        evaluations = ScriptedEvaluations()
        trainer = make_trainer(
            tmp_path, evaluations=evaluations, resume=checkpoint, stop_after=1600
        )
        result = trainer.run()
        # Taken before the next rollout: still at the checkpoint's step.
        assert [m.training_metrics.total_timesteps for m in result.snapshots] == [1200]
        assert [m.model_id for m in new_models(tmp_path)] == ["ppo_gen_001"]

    def test_failed_evaluation_stops_the_script(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """AC3.5: a failed evaluation escapes the script's main, so it exits non-zero."""
        import importlib.util

        path = _BOT2 / "scripts" / "train_lineups.py"
        spec = importlib.util.spec_from_file_location("train_lineups", path)
        assert spec is not None and spec.loader is not None
        script = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(script)

        built: list[LineupTrainer] = []
        received: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

        def failing_trainer(*args: Any, **kwargs: Any) -> LineupTrainer:
            received.append((args, kwargs))
            built.append(
                make_trainer(tmp_path, evaluations=ScriptedEvaluations(fail=1))
            )
            return built[-1]

        monkeypatch.setattr(
            "bot.training.lineups.trainer.LineupTrainer", failing_trainer
        )
        # main limits the process's torch threads, which is not for the other tests.
        monkeypatch.setattr("torch.set_num_threads", lambda threads: None)
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "train_lineups.py",
                str(write_spec(tmp_path / "spec.yaml")),
                "--url",
                "http://fake",
                "--registry",
                str(tmp_path / "registry"),
                "--out",
                str(tmp_path / "out"),
                "--init-model-id",
                "ppo_gen_000",
                "--stop-after",
                "3000",
                "--resume",
                str(tmp_path / "checkpoint.zip"),
                "--device",
                "cpu",
            ],
        )
        with pytest.raises(RuntimeError, match="evaluation room lost"):
            script.main()
        assert len(built) == 1
        # The arguments reach the trainer.
        [(args, kwargs)] = received
        assert args[0].name == "spec"
        assert kwargs == {
            "registry_path": tmp_path / "registry",
            "out_dir": tmp_path / "out",
            "server_url": "http://fake",
            "init_model_id": "ppo_gen_000",
            "stop_after": 3000,
            "resume": tmp_path / "checkpoint.zip",
            "device": "cpu",
        }
        assert new_models(tmp_path) == []
        assert (tmp_path / "out" / "checkpoint_1200.zip").is_file()

    def test_failed_worker_exits_non_zero(self, tmp_path: Path) -> None:
        """The script exits non-zero, naming the worker, when a worker fails."""
        spec = write_spec(tmp_path / "spec.yaml")
        make_registry(tmp_path / "registry")
        result = subprocess.run(  # noqa: S603  argv is fixed, no shell
            [
                sys.executable,
                str(_BOT2 / "scripts" / "train_lineups.py"),
                str(spec),
                "--url",
                "http://127.0.0.1:9",
                "--registry",
                str(tmp_path / "registry"),
                "--out",
                str(tmp_path / "out"),
                "--device",
                "cpu",
            ],
            cwd=_BOT2,
            env={**os.environ, "PYTHONPATH": os.pathsep.join(["src", "."])},
            capture_output=True,
            text=True,
            timeout=300,
        )
        assert result.returncode != 0
        assert "Worker 0 failed" in result.stderr

    @pytest.mark.parametrize(
        "path",
        [
            COMMITTED_REGISTRY_DIR,
            Path(os.path.relpath(COMMITTED_REGISTRY_DIR)),
            COMMITTED_REGISTRY_DIR / ".." / "models",
            Path(str(COMMITTED_REGISTRY_DIR) + os.sep),
        ],
        ids=["absolute", "relative", "dotted", "trailing-separator"],
    )
    def test_committed_registry_is_refused(
        self, tmp_path: Path, path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """AC3.6: bot2/models/, the shipped models, is refused before any worker
        starts."""
        started: list[Any] = []
        monkeypatch.setattr(
            "bot.training.lineups.trainer.LineupVecEnv",
            lambda *args, **kwargs: started.append(args),
        )
        with pytest.raises(CommittedRegistryError, match="registry of your own"):
            LineupTrainer(
                load_spec(write_spec(tmp_path / "spec.yaml")),
                registry_path=path,
                out_dir=tmp_path / "out",
                server_url="http://fake",
            ).run()
        assert started == []

    def test_committed_registry_is_refused_by_the_script(self, tmp_path: Path) -> None:
        """AC3.6: from bot2/, `--registry models` fails with the message."""
        result = subprocess.run(  # noqa: S603  argv is fixed, no shell
            [
                sys.executable,
                str(_BOT2 / "scripts" / "train_lineups.py"),
                str(write_spec(tmp_path / "spec.yaml")),
                "--url",
                "http://127.0.0.1:9",
                "--registry",
                "models",
                "--out",
                str(tmp_path / "out"),
            ],
            cwd=_BOT2,
            env={**os.environ, "PYTHONPATH": "src"},
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert result.returncode == 2
        assert "registry of your own" in result.stderr
        assert not (tmp_path / "out").exists()
