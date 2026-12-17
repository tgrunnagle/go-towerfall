"""Integration test for `train curriculum` through the CLI (issue #309).

The server must run with TRAINING_STEP_API_ENABLED=true (`task compose`
sets it).
"""

import re
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

import pytest
import yaml

from bot.cli.curriculum_tracker import Curriculum, CurriculumTracker
from bot.cli.run_tracker import RunTracker, TrainingRun
from bot.config import PPOConfig, PPOCoreConfig
from bot.training.orchestrator import checkpoint_timesteps
from bot.training.orchestrator_config import OrchestratorConfig
from bot.training.registry import ModelRegistry
from bot.training.server_manager import TrainingGameConfig
from tests.conftest import requires_server

NUM_ENVS = 2
N_STEPS = 64
ROLLOUT = NUM_ENVS * N_STEPS
"""Env steps per PPO update, and between log lines."""

OPPONENTS = ["stationary", "rule_based", "self_play"]

COMMAND_TIMEOUT_SECONDS = 180


def _write_curriculum(workdir: Path, rollouts: list[int]) -> None:
    """A step per opponent, each of the given number of rollouts."""
    OrchestratorConfig(
        num_envs=NUM_ENVS,
        ppo_config=PPOConfig(
            core=PPOCoreConfig(n_steps=N_STEPS, batch_size=64, n_epochs=1)
        ),
        game_config=TrainingGameConfig(room_name="Curriculum", max_game_duration_sec=4),
        checkpoint_interval=10**9,
        log_interval=ROLLOUT,
        eval_interval=10**9,
        eval_episodes=2,
        snapshot_interval=ROLLOUT,
        seed=1,
    ).to_yaml(workdir / "training.yaml")
    steps = [
        {"opponent": opponent, "timesteps": count * ROLLOUT}
        for opponent, count in zip(OPPONENTS, rollouts, strict=True)
    ]
    (workdir / "curriculum.yaml").write_text(
        yaml.safe_dump({"config": "training.yaml", "steps": steps})
    )


def _train(workdir: Path, *arguments: str) -> str:
    """Run a train command as a user does, and return what it printed."""
    result = subprocess.run(  # noqa: S603  argv is sys.executable plus our CLI args, no shell
        [sys.executable, "-m", "bot.cli", "train", *arguments],
        cwd=workdir,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=COMMAND_TIMEOUT_SECONDS,
    )
    output = result.stdout.decode(errors="replace")
    assert result.returncode == 0, output
    return output


def _curriculum(workdir: Path) -> tuple[CurriculumTracker, Curriculum]:
    """The only curriculum under a directory."""
    tracker = CurriculumTracker(workdir / ".training_curricula")
    [directory] = [p for p in tracker.curricula_dir.iterdir() if p.is_dir()]
    curriculum = tracker.get(directory.name)
    assert curriculum is not None
    return tracker, curriculum


def _runs(workdir: Path, curriculum: Curriculum) -> list[TrainingRun]:
    """The runs of the steps that have been started."""
    tracker = RunTracker(workdir / ".training_runs")
    runs = [tracker.get_run(s.run_id) for s in curriculum.steps if s.run_id]
    return [run for run in runs if run is not None]


def _shorten_step(
    workdir: Path, curriculum: Curriculum, index: int, timesteps: int
) -> None:
    """Give a stopped curriculum's step and its run another total."""
    record = curriculum.steps[index]
    record.step = record.step.model_copy(update={"timesteps": timesteps})
    CurriculumTracker(workdir / ".training_curricula").save(curriculum)
    run = _runs(workdir, curriculum)[index]
    run.total_timesteps = timesteps
    run.config_snapshot["total_timesteps"] = timesteps
    RunTracker(workdir / ".training_runs").save_run(run)


def _wait_for(
    workdir: Path, reached: Callable[[Curriculum], bool], alive: bool
) -> Curriculum:
    """Wait for something in the record; `alive` if a process is to be there."""
    deadline = time.monotonic() + COMMAND_TIMEOUT_SECONDS
    while True:
        tracker, curriculum = _curriculum(workdir)
        if reached(curriculum):
            return curriculum
        log = tracker.log_path(curriculum.curriculum_id)
        text = log.read_text(encoding="utf-8")
        assert not alive or curriculum.state == "running", text
        assert time.monotonic() < deadline, text
        time.sleep(0.1)


@pytest.mark.integration
class TestCurriculum:
    """Three stages from one command, against stepped rooms."""

    @requires_server
    def test_trains_through_the_stages(self, tmp_path: Path, server_url: str) -> None:
        """AC1.1: three completed runs, and their models in order."""
        _write_curriculum(tmp_path, [2, 2, 2])
        output = _train(
            tmp_path, "curriculum", "start", "curriculum.yaml", "--server", server_url
        )
        _, curriculum = _curriculum(tmp_path)
        assert curriculum.registry_path in output
        assert curriculum.state == "completed"
        runs = _runs(tmp_path, curriculum)
        assert [(r.state, r.config_snapshot["opponent"]) for r in runs] == [
            ("completed", opponent) for opponent in OPPONENTS
        ]
        assert [r.config_snapshot["init_model_id"] for r in runs] == [
            None,
            "ppo_gen_000",
            "ppo_gen_001",
        ]
        models = ModelRegistry(tmp_path / curriculum.registry_path).list_models()
        assert [
            (m.evaluations[0].opponent, m.training_metrics.total_timesteps)
            for m in models
        ] == [
            ("stationary", 2 * ROLLOUT),
            ("rule_based", 2 * ROLLOUT),
            ("rule_based", ROLLOUT),
            ("rule_based", 2 * ROLLOUT),
        ]
        listed = _train(tmp_path, "list")
        assert all(run.run_id in listed for run in runs)

    @requires_server
    def test_stop_and_resume(self, tmp_path: Path, server_url: str) -> None:
        """AC3.1: stopped in the second run, in the background."""
        # The second run cannot end by itself, however slow the stop is to come.
        _write_curriculum(tmp_path, [2, 10**6, 2])
        _train(
            tmp_path,
            *("curriculum", "start", "curriculum.yaml"),
            *("--server", server_url, "--background"),
        )

        def second_run_is_under_way(curriculum: Curriculum) -> bool:
            runs = _runs(tmp_path, curriculum)
            return len(runs) == 2 and runs[1].timesteps >= 2 * ROLLOUT

        try:
            curriculum = _wait_for(tmp_path, second_run_is_under_way, alive=True)
            curriculum_id = curriculum.curriculum_id
            _train(tmp_path, "stop", "--run-id", curriculum.steps[1].run_id or "")
            stopped = _wait_for(tmp_path, lambda c: c.state != "running", alive=False)
        finally:
            subprocess.run(  # noqa: S603  argv is sys.executable plus our CLI args, no shell
                [sys.executable, "-m", "bot.cli", "train", "stop", "--force"],
                cwd=tmp_path,
                stdin=subprocess.DEVNULL,
                check=False,
            )
        assert stopped.state == "stopped"
        first, second = _runs(tmp_path, stopped)
        assert (first.state, second.state) == ("completed", "stopped")
        steps = second.timesteps
        assert steps >= 2 * ROLLOUT
        assert checkpoint_timesteps(tmp_path / (second.last_checkpoint or "")) == steps
        status = _train(tmp_path, "curriculum", "status", curriculum_id)
        assert "STOPPED" in status and "NOT STARTED" in status

        total = steps + 2 * ROLLOUT
        _shorten_step(tmp_path, stopped, 1, total)
        _train(tmp_path, "curriculum", "resume", curriculum_id)
        _, curriculum = _curriculum(tmp_path)
        assert curriculum.state == "completed"
        runs = _runs(tmp_path, curriculum)
        assert [run.state for run in runs] == ["completed"] * 3
        assert runs[0] == first
        assert runs[1].run_id == second.run_id
        log = RunTracker(tmp_path / ".training_runs").log_path(second.run_id)
        loaded = re.findall(
            r"Loaded checkpoint from .* at timestep (\d+)",
            log.read_text(encoding="utf-8"),
        )
        assert loaded == [str(steps)]
        models = ModelRegistry(tmp_path / curriculum.registry_path).list_models()
        assert [m.evaluations[0].opponent for m in models] == [
            "stationary",
            *["rule_based"] * 3,
        ]
        assert models[1].training_metrics.total_timesteps >= total
