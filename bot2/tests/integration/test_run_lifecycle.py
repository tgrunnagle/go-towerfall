"""Integration test for stopping and resuming background runs through the CLI.

The server must run with TRAINING_STEP_API_ENABLED=true (`task compose`
sets it). Criteria are those of issue #308.
"""

import json
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

import pytest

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

COMMAND_TIMEOUT_SECONDS = 120
RUN_TIMEOUT_SECONDS = 180


def _write_config(path: Path) -> None:
    """A run that goes on until it is stopped."""
    OrchestratorConfig(
        num_envs=NUM_ENVS,
        total_timesteps=10**7,
        ppo_config=PPOConfig(
            core=PPOCoreConfig(n_steps=N_STEPS, batch_size=64, n_epochs=1)
        ),
        game_config=TrainingGameConfig(
            room_name="RunLifecycle", max_game_duration_sec=4
        ),
        checkpoint_interval=10**9,
        log_interval=ROLLOUT,
        eval_interval=2 * ROLLOUT,
        eval_episodes=2,
        seed=1,
    ).to_yaml(path)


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


def _wait_for(
    tracker: RunTracker, run_id: str, reached: Callable[[TrainingRun], bool]
) -> TrainingRun:
    deadline = time.monotonic() + RUN_TIMEOUT_SECONDS
    while True:
        run = tracker.get_run(run_id)
        assert run is not None
        if reached(run):
            return run
        log = tracker.log_path(run_id).read_text(encoding="utf-8")
        assert run.pid is not None or run.state == "pending", log
        assert time.monotonic() < deadline, log
        time.sleep(0.1)


def _copy_run(tracker: RunTracker, run: TrainingRun, run_id: str) -> TrainingRun:
    """The same stopped run under another ID, with a registry of its own."""
    shutil.copytree(tracker.run_dir(run.run_id), tracker.run_dir(run_id))
    record = json.dumps({**run.to_dict(), "registry_path": f"registry_{run_id}"})
    copy = TrainingRun.from_dict(json.loads(record.replace(run.run_id, run_id)))
    copy.config_snapshot["registry_path"] = copy.registry_path
    tracker.save_run(copy)
    return copy


def _lasting(run: TrainingRun) -> dict[str, object]:
    """What a run's record says apart from its IDs, its times and its speed."""
    record = json.loads(json.dumps(run.to_dict()).replace(run.run_id, "<run-id>"))
    for name in ("start_time", "end_time", "fps", "attempt"):
        assert record.pop(name) is not None
    return record


@pytest.mark.integration
class TestRunLifecycle:
    """A background run is stopped and resumed, against stepped rooms."""

    @requires_server
    def test_stop_and_resume_in_background(
        self, tmp_path: Path, server_url: str
    ) -> None:
        """AC1.1, AC3.1 and AC3.4 of #308."""
        config = tmp_path / "training.yaml"
        _write_config(config)
        tracker = RunTracker(tmp_path / ".training_runs")
        _train(tmp_path, "start", "-b", "--config", str(config), "--server", server_url)
        [run] = tracker.list_runs()
        try:
            # `start` returned after the first step.
            assert run.state == "running"
            _wait_for(tracker, run.run_id, lambda r: r.timesteps >= 3 * ROLLOUT)
            _train(tmp_path, "stop", "--run-id", run.run_id)
            stopped = _wait_for(tracker, run.run_id, lambda r: r.pid is None)
        finally:
            subprocess.run(  # noqa: S603  argv is sys.executable plus our CLI args, no shell
                [sys.executable, "-m", "bot.cli", "train", "stop", "--force"],
                cwd=tmp_path,
                stdin=subprocess.DEVNULL,
                check=False,
            )

        assert stopped.state == "stopped"
        steps = stopped.timesteps
        assert steps >= 3 * ROLLOUT
        checkpoint = tmp_path / (stopped.last_checkpoint or "")
        assert checkpoint.name == f"checkpoint_{steps}.zip"
        assert checkpoint_timesteps(checkpoint) == steps
        assert ModelRegistry(tmp_path / "model_registry").list_models() == []

        # Progress and evaluation lines, and nothing per step or per request.
        log = tracker.log_path(run.run_id).read_text(encoding="utf-8")
        assert log.count("Timesteps: ") >= 3
        assert "Evaluation vs stationary at 256 steps" in log
        assert "/api/training/step" not in log
        assert len(log.splitlines()) < steps // NUM_ENVS

        # The same stopped run, resumed in the background and in the foreground.
        twin = _copy_run(tracker, stopped, "f0f0f0f0")
        total = str(steps + 2 * ROLLOUT)
        _train(tmp_path, "resume", "--run-id", run.run_id, "-t", total, "--background")
        resumed = _wait_for(tracker, run.run_id, lambda r: r.pid is None)
        _train(tmp_path, "resume", "--run-id", twin.run_id, "-t", total)
        foreground = tracker.get_run(twin.run_id)
        assert foreground is not None

        assert resumed.state == "completed"
        assert resumed.generation == 0
        [model] = ModelRegistry(tmp_path / "model_registry").list_models()
        assert model.training_metrics.total_timesteps == resumed.timesteps
        assert resumed.timesteps >= steps + 2 * ROLLOUT

        foreground.registry_path = resumed.registry_path
        foreground.config_snapshot["registry_path"] = resumed.registry_path
        assert _lasting(foreground) == _lasting(resumed)

        # Appended to the same log, from the step where the run had stopped.
        whole_log = tracker.log_path(run.run_id).read_text(encoding="utf-8")
        assert whole_log.startswith(log)
        loaded = re.search(r"Loaded checkpoint from .* at timestep (\d+)", whole_log)
        assert loaded is not None
        assert int(loaded[1]) == steps
