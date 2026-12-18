"""Integration test for two CLI training runs going side by side.

The server must run with TRAINING_STEP_API_ENABLED=true (`task compose`
sets it). Criteria are those of issue #307.
"""

import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pytest
from stable_baselines3.common.save_util import load_from_zip_file

from bot.cli.run_tracker import RunTracker, TrainingRun
from bot.config import PPOConfig, PPOCoreConfig
from bot.training.orchestrator_config import OrchestratorConfig
from bot.training.registry import ModelRegistry
from bot.training.server_manager import TrainingGameConfig
from tests.conftest import requires_server

NUM_ENVS = 2
N_STEPS = 64
ROLLOUT = NUM_ENVS * N_STEPS
"""Env steps per PPO update, and between checkpoints."""

# Each run's total differs, so that everything it writes says whose it is. Both
# are many rollouts, so that training dwarfs any skew between the processes'
# starts and the runs overlap.
TOTAL_TIMESTEPS = (6 * ROLLOUT, 8 * ROLLOUT)
RUN_TIMEOUT_SECONDS = 300


def _write_config(path: Path) -> None:
    """A short run that sets no directory: paths are the defaults."""
    OrchestratorConfig(
        num_envs=NUM_ENVS,
        ppo_config=PPOConfig(
            core=PPOCoreConfig(n_steps=N_STEPS, batch_size=64, n_epochs=1)
        ),
        game_config=TrainingGameConfig(
            room_name="ParallelRuns", max_game_duration_sec=4
        ),
        checkpoint_interval=ROLLOUT,
        log_interval=ROLLOUT,
        eval_interval=10**9,
        eval_episodes=2,
    ).to_yaml(path)


def _run_together(workdir: Path, server_url: str) -> None:
    """Start both runs at once from one directory and wait for them."""
    config = workdir / "training.yaml"
    _write_config(config)
    processes: list[subprocess.Popen[bytes]] = []
    logs = [workdir / f"run_{number}.log" for number in range(len(TOTAL_TIMESTEPS))]
    try:
        for seed, (total, log) in enumerate(zip(TOTAL_TIMESTEPS, logs), start=1):
            with open(log, "wb") as output:
                processes.append(
                    subprocess.Popen(  # noqa: S603  argv is sys.executable plus our CLI args, no shell
                        [
                            sys.executable,
                            "-m",
                            "bot.cli",
                            "train",
                            "start",
                            "--config",
                            str(config),
                            "--server",
                            server_url,
                            "--timesteps",
                            str(total),
                            "--seed",
                            str(seed),
                        ],
                        cwd=workdir,
                        stdin=subprocess.DEVNULL,
                        stdout=output,
                        stderr=subprocess.STDOUT,
                    )
                )
        for process, log in zip(processes, logs):
            exit_code = process.wait(timeout=RUN_TIMEOUT_SECONDS)
            assert exit_code == 0, log.read_text(errors="replace")
    finally:
        for process in processes:
            if process.poll() is None:
                process.kill()
                process.wait()


def _assert_holds_only_its_own(run_dir: Path, run: TrainingRun) -> None:
    """The run directory holds this run's checkpoints and metrics, and no other's."""
    checkpoints = run_dir / "checkpoints"
    steps = range(ROLLOUT, run.total_timesteps + 1, ROLLOUT)
    assert sorted(p.name for p in checkpoints.glob("*.zip")) == sorted(
        f"checkpoint_{step}.zip" for step in steps
    )
    for path in checkpoints.glob("*.zip"):
        data, _, _ = load_from_zip_file(path, device="cpu")
        assert data is not None
        assert data["seed"] == run.config_snapshot["seed"], path

    metrics = checkpoints / "metrics"
    # A second writer would have added a second event file.
    assert len(list((metrics / "tensorboard").glob("events.out.tfevents.*"))) == 1
    [metrics_file] = (metrics / "files").iterdir()
    records = [json.loads(line) for line in metrics_file.read_text().splitlines()]
    evaluated_at = {r["step"] for r in records if r["tag"] == "eval/win_rate"}
    assert evaluated_at == {run.total_timesteps}


@pytest.mark.integration
class TestParallelRuns:
    """Two runs started together from one checkout, against stepped rooms."""

    @requires_server
    def test_runs_started_together_keep_apart(
        self, tmp_path: Path, server_url: str
    ) -> None:
        """AC1.1 and AC2.2 of #307: each run has its own files and its own model in the
        registry they share."""
        _run_together(tmp_path, server_url)

        tracker = RunTracker(tmp_path / ".training_runs")
        runs = sorted(tracker.list_runs(), key=lambda run: run.total_timesteps)
        assert [run.total_timesteps for run in runs] == list(TOTAL_TIMESTEPS)
        assert [run.state for run in runs] == ["completed", "completed"]
        first, second = (
            (
                datetime.fromisoformat(run.start_time or ""),
                datetime.fromisoformat(run.end_time or ""),
            )
            for run in runs
        )
        assert first[0] < second[1] and second[0] < first[1], "the runs did not overlap"

        for run in runs:
            run_dir = tracker.run_dir(run.run_id)
            assert tmp_path / run.checkpoint_dir == run_dir / "checkpoints"
            _assert_holds_only_its_own(run_dir, run)
        assert not (tmp_path / "checkpoints").exists()

        registry = ModelRegistry(tmp_path / "model_registry")
        models = {m.generation: m for m in registry.list_models()}
        assert sorted(models) == [0, 1]
        assert sorted(run.generation for run in runs if run.generation is not None) == [
            0,
            1,
        ]
        for run in runs:
            assert run.generation is not None
            model = models[run.generation]
            assert model.training_metrics.total_timesteps == run.total_timesteps
