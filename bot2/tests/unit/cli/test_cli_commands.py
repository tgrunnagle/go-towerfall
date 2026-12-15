"""Unit tests for CLI commands."""

import re
import tempfile
from functools import partial
from pathlib import Path
from typing import Literal
from unittest.mock import patch

import pytest
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecEnv
from typer.testing import CliRunner

from bot.cli.commands.train import _make_orchestrator
from bot.cli.main import app
from bot.cli.run_tracker import RunTracker, TrainingRun
from bot.config import PPOConfig, PPOCoreConfig, TrainingConfig
from bot.training.orchestrator import EnvSpec, TrainingOrchestrator
from bot.training.orchestrator_config import OrchestratorConfig
from bot.training.registry import ModelRegistry
from tests.unit.fake_game_env import FakeGameEnv

runner = CliRunner()


def strip_ansi(text: str) -> str:
    """Remove ANSI escape codes from text."""
    ansi_escape = re.compile(r"\x1b\[[0-9;]*m")
    return ansi_escape.sub("", text)


class TestMainApp:
    """Tests for the main CLI application."""

    def test_help_output(self) -> None:
        """Test that --help works."""
        result = runner.invoke(app, ["--help"])
        assert result.exit_code == 0
        assert "TowerFall" in result.stdout or "towerfall" in result.stdout.lower()

    def test_no_args_shows_help(self) -> None:
        """Test that running without arguments shows help."""
        result = runner.invoke(app, [])
        # Typer with no_args_is_help=True returns exit code 0 or 2 depending on version
        # The important thing is that help is shown
        assert "train" in result.stdout.lower()
        assert "model" in result.stdout.lower()
        assert "config" in result.stdout.lower()


class TestTrainCommands:
    """Tests for train subcommands."""

    def test_train_help(self) -> None:
        """Test train --help works."""
        result = runner.invoke(app, ["train", "--help"])
        assert result.exit_code == 0
        assert "start" in result.stdout
        assert "status" in result.stdout

    def test_train_start_help(self) -> None:
        """Test train start --help works."""
        result = runner.invoke(app, ["train", "start", "--help"])
        assert result.exit_code == 0
        stdout = strip_ansi(result.stdout)
        assert "--config" in stdout
        assert "--timesteps" in stdout

    def test_train_list_empty(self) -> None:
        """Test train list with no runs."""
        with tempfile.TemporaryDirectory() as tmpdir:
            with patch("bot.cli.commands.train.DEFAULT_RUNS_DIR", tmpdir):
                result = runner.invoke(app, ["train", "list"])
                assert result.exit_code == 0
                assert "No training runs found" in result.stdout

    def test_train_status_no_runs(self) -> None:
        """Test train status with no runs."""
        with tempfile.TemporaryDirectory() as tmpdir:
            with patch("bot.cli.commands.train.DEFAULT_RUNS_DIR", tmpdir):
                result = runner.invoke(app, ["train", "status"])
                assert result.exit_code == 0
                assert "No training runs found" in result.stdout

    def test_train_status_unknown_run(self) -> None:
        """Test train status with unknown run ID."""
        with tempfile.TemporaryDirectory() as tmpdir:
            with patch("bot.cli.commands.train.DEFAULT_RUNS_DIR", tmpdir):
                result = runner.invoke(app, ["train", "status", "--run-id", "unknown"])
                assert result.exit_code == 1
                assert "not found" in result.stdout.lower()

    def test_train_start_background_saves_run_id(self) -> None:
        """Test that background mode saves run ID for later status checks."""
        with tempfile.TemporaryDirectory() as tmpdir:
            with patch("bot.cli.commands.train.DEFAULT_RUNS_DIR", tmpdir):
                # Mock subprocess.Popen to avoid actually spawning
                mock_process = patch("bot.cli.commands.train.subprocess.Popen").start()
                mock_process.return_value.pid = 12345

                result = runner.invoke(app, ["train", "start", "--background"])

                # Verify output contains run ID and helpful messages
                assert result.exit_code == 0
                assert "Training started in background" in result.stdout
                assert "Run ID:" in result.stdout
                assert "Process ID:" in result.stdout
                assert "12345" in result.stdout
                assert "train status" in result.stdout
                assert "train stop" in result.stdout

                # Verify run was saved and can be retrieved
                from bot.cli.run_tracker import RunTracker

                tracker = RunTracker(tmpdir)
                runs = tracker.list_runs()
                assert len(runs) == 1
                run = runs[0]
                assert run.state == "running"
                assert run.pid == 12345

                patch.stopall()

    def test_train_start_background_run_queryable(self) -> None:
        """Test that background run can be queried by run ID."""
        with tempfile.TemporaryDirectory() as tmpdir:
            with patch("bot.cli.commands.train.DEFAULT_RUNS_DIR", tmpdir):
                # Mock subprocess.Popen
                mock_process = patch("bot.cli.commands.train.subprocess.Popen").start()
                mock_process.return_value.pid = 54321

                # Start background training
                result = runner.invoke(app, ["train", "start", "--background"])
                assert result.exit_code == 0

                # Extract run ID from output
                from bot.cli.run_tracker import RunTracker

                tracker = RunTracker(tmpdir)
                runs = tracker.list_runs()
                run_id = runs[0].run_id

                # Query status by run ID - mock os.kill to avoid checking real PID
                with patch("os.kill"):
                    result = runner.invoke(app, ["train", "status", "--run-id", run_id])
                    assert result.exit_code == 0
                    assert run_id in result.stdout
                    # State should show as running
                    assert "running" in result.stdout.lower()

                patch.stopall()

    def test_run_background_command_not_found(self) -> None:
        """Test run-background command with unknown run ID."""
        with tempfile.TemporaryDirectory() as tmpdir:
            with patch("bot.cli.commands.train.DEFAULT_RUNS_DIR", tmpdir):
                result = runner.invoke(
                    app, ["train", "run-background", "--run-id", "unknown"]
                )
                assert result.exit_code == 1

    def test_run_background_command_wrong_state(self) -> None:
        """Test run-background command with non-running state."""
        with tempfile.TemporaryDirectory() as tmpdir:
            with patch("bot.cli.commands.train.DEFAULT_RUNS_DIR", tmpdir):
                # Create a run in pending state
                from bot.cli.run_tracker import RunTracker

                tracker = RunTracker(tmpdir)
                run = tracker.create_run(total_timesteps=1000)
                # Run is in 'pending' state, not 'running'

                result = runner.invoke(
                    app, ["train", "run-background", "--run-id", run.run_id]
                )
                assert result.exit_code == 1

    def test_train_running_no_sessions(self) -> None:
        """Test train running with no active sessions."""
        with tempfile.TemporaryDirectory() as tmpdir:
            with patch("bot.cli.commands.train.DEFAULT_RUNS_DIR", tmpdir):
                result = runner.invoke(app, ["train", "running"])
                assert result.exit_code == 0
                assert "No training runs are currently running" in result.stdout

    def test_train_running_with_sessions(self) -> None:
        """Test train running with active sessions."""
        with tempfile.TemporaryDirectory() as tmpdir:
            with patch("bot.cli.commands.train.DEFAULT_RUNS_DIR", tmpdir):
                # Create a running session
                from bot.cli.run_tracker import RunTracker

                tracker = RunTracker(tmpdir)
                run = tracker.create_run(total_timesteps=100000)
                run.start(pid=12345)
                run.update_progress(timesteps=5000, generation=1)
                tracker.save_run(run)

                # Mock os.kill to avoid checking real PID
                with patch("os.kill"):
                    result = runner.invoke(app, ["train", "running"])
                    assert result.exit_code == 0
                    assert "1 running training session" in result.stdout
                    assert run.run_id in result.stdout
                    assert "5,000" in result.stdout  # timesteps
                    assert "12345" in result.stdout  # PID


class TestTrainStartupErrors:
    """`train start` and `train resume` fail with clear messages."""

    def test_train_start_with_model_opponent_fails(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """--opponent names a stage or self-play; a model has its own setting."""
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr("bot.cli.commands.train.DEFAULT_RUNS_DIR", str(tmp_path))
        result = runner.invoke(app, ["train", "start", "--opponent", "ppo_gen_000"])
        assert result.exit_code == 1
        output = " ".join(strip_ansi(result.stdout).split())
        assert "choose one of stationary, rule_based" in output
        assert "set opponent_model_id in the config" in output

    def test_train_resume_legacy_checkpoint_fails(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """AC3.6: resuming a pre-SB3 checkpoint exits non-zero with the reason."""
        import torch

        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr("bot.cli.commands.train.DEFAULT_RUNS_DIR", str(tmp_path))
        legacy = tmp_path / "checkpoint_50000.pt"
        torch.save({"network_state_dict": {}, "total_timesteps": 50_000}, legacy)

        result = runner.invoke(app, ["train", "resume", "--checkpoint", str(legacy)])
        assert result.exit_code == 1
        output = " ".join(strip_ansi(result.stdout).split())
        assert "predates the SB3 format" in output

    def test_training_error_reported_once(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """AC2.5: an env error exits non-zero and its text shows once.

        The orchestrator logs it; without a logging setup Python prints that
        record to stderr, so the CLI's own line does not repeat the text.
        Here pytest captures the log, so output and log are counted together.
        """
        from functools import partial

        from stable_baselines3.common.vec_env import DummyVecEnv, VecEnv, VecEnvWrapper
        from stable_baselines3.common.vec_env.base_vec_env import (
            VecEnvObs,
            VecEnvStepReturn,
        )

        from bot.gym.stepped_env import SteppedEnvError
        from bot.training.orchestrator import TrainingOrchestrator
        from tests.unit.fake_game_env import FakeGameEnv

        error_text = "Room room-3 failed to step with error code 'not_found'"

        class FailingEnv(VecEnvWrapper):
            def reset(self) -> VecEnvObs:
                return self.venv.reset()

            def step_wait(self) -> VecEnvStepReturn:
                raise SteppedEnvError(error_text)

        def failing_factory(config: object, spec: object) -> VecEnv:
            return FailingEnv(DummyVecEnv([FakeGameEnv for _ in range(2)]))

        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr("bot.cli.commands.train.DEFAULT_RUNS_DIR", str(tmp_path))
        monkeypatch.setattr(
            "bot.cli.commands.train.TrainingOrchestrator",
            partial(TrainingOrchestrator, env_factory=failing_factory),
        )

        result = runner.invoke(
            app, ["train", "start", "--num-envs", "2", "--timesteps", "64"]
        )

        assert result.exit_code == 1
        output = strip_ansi(result.output)
        logged = [r.getMessage() for r in caplog.records]
        assert output.count(error_text) + sum(error_text in m for m in logged) == 1
        assert "Training failed; the error is logged above" in output
        [run] = RunTracker(str(tmp_path)).list_runs()
        assert list(Path(run.checkpoint_dir).glob("checkpoint_*.zip"))

    def test_checkpoint_save_failure_is_printed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An error after the logged one (a failed checkpoint save) is shown."""
        from functools import partial

        from stable_baselines3 import PPO
        from stable_baselines3.common.vec_env import DummyVecEnv, VecEnv, VecEnvWrapper
        from stable_baselines3.common.vec_env.base_vec_env import (
            VecEnvObs,
            VecEnvStepReturn,
        )

        from bot.gym.stepped_env import SteppedEnvError
        from bot.training.orchestrator import TrainingOrchestrator
        from tests.unit.fake_game_env import FakeGameEnv

        class FailingEnv(VecEnvWrapper):
            def reset(self) -> VecEnvObs:
                return self.venv.reset()

            def step_wait(self) -> VecEnvStepReturn:
                raise SteppedEnvError("Room room-3 failed to step")

        def failing_factory(config: object, spec: object) -> VecEnv:
            return FailingEnv(DummyVecEnv([FakeGameEnv for _ in range(2)]))

        def failing_save(self: PPO, path: object, **kwargs: object) -> None:
            raise OSError("No space left on device")

        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr("bot.cli.commands.train.DEFAULT_RUNS_DIR", str(tmp_path))
        monkeypatch.setattr(
            "bot.cli.commands.train.TrainingOrchestrator",
            partial(TrainingOrchestrator, env_factory=failing_factory),
        )
        monkeypatch.setattr(PPO, "save", failing_save)

        result = runner.invoke(
            app, ["train", "start", "--num-envs", "2", "--timesteps", "64"]
        )

        assert result.exit_code == 1
        output = " ".join(strip_ansi(result.output).split())
        assert "Training failed: No space left on device" in output

    def test_setup_failure_prints_its_text(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An error the orchestrator did not log is printed in full."""
        from bot.training.orchestrator import TrainingOrchestrator

        async def failing_setup(self: TrainingOrchestrator) -> None:
            raise RuntimeError("registry path is read-only")

        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr("bot.cli.commands.train.DEFAULT_RUNS_DIR", str(tmp_path))
        monkeypatch.setattr(TrainingOrchestrator, "setup", failing_setup)

        result = runner.invoke(app, ["train", "start", "--timesteps", "64"])

        assert result.exit_code == 1
        output = " ".join(strip_ansi(result.output).split())
        assert "Training failed: registry path is read-only" in output
        assert "logged above" not in output

    def test_resume_training_error_reported_once(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """`train resume` reports a logged training error once, like `start`."""
        from functools import partial

        from stable_baselines3 import PPO
        from stable_baselines3.common.vec_env import DummyVecEnv, VecEnv, VecEnvWrapper
        from stable_baselines3.common.vec_env.base_vec_env import (
            VecEnvObs,
            VecEnvStepReturn,
        )

        from bot.gym.stepped_env import SteppedEnvError
        from bot.training.orchestrator import TrainingOrchestrator
        from tests.unit.fake_game_env import FakeGameEnv

        error_text = "Room room-5 failed to step with error code 'not_found'"

        class FailingEnv(VecEnvWrapper):
            def reset(self) -> VecEnvObs:
                return self.venv.reset()

            def step_wait(self) -> VecEnvStepReturn:
                raise SteppedEnvError(error_text)

        def failing_factory(config: object, spec: object) -> VecEnv:
            return FailingEnv(DummyVecEnv([FakeGameEnv for _ in range(4)]))

        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr("bot.cli.commands.train.DEFAULT_RUNS_DIR", str(tmp_path))
        monkeypatch.setattr(
            "bot.cli.commands.train.TrainingOrchestrator",
            partial(TrainingOrchestrator, env_factory=failing_factory),
        )
        checkpoint = tmp_path / "checkpoint_64.zip"
        PPO("MlpPolicy", DummyVecEnv([FakeGameEnv]), device="cpu").save(checkpoint)

        result = runner.invoke(
            app, ["train", "resume", "--checkpoint", str(checkpoint)]
        )

        assert result.exit_code == 1
        output = strip_ansi(result.output)
        logged = [r.getMessage() for r in caplog.records]
        assert output.count(error_text) + sum(error_text in m for m in logged) == 1
        assert "Training failed; the error is logged above" in output

    def test_resume_missing_checkpoint_file_is_rejected(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr("bot.cli.commands.train.DEFAULT_RUNS_DIR", str(tmp_path))
        missing = tmp_path / "checkpoint_9.zip"

        result = runner.invoke(app, ["train", "resume", "--checkpoint", str(missing)])

        assert result.exit_code == 2  # typer: the file does not exist
        output = " ".join(strip_ansi(result.output).split())
        assert "does not exist" in output
        assert "predates" not in output

    def test_resume_run_with_missing_checkpoint_fails(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr("bot.cli.commands.train.DEFAULT_RUNS_DIR", str(tmp_path))
        missing = tmp_path / "checkpoint_500.zip"
        run_id = self._stopped_run(tmp_path, missing, OrchestratorConfig().to_dict())

        result = runner.invoke(app, ["train", "resume", "--run-id", run_id])

        assert result.exit_code == 1
        output = " ".join(strip_ansi(result.output).split())
        assert "Checkpoint not found" in output

    @staticmethod
    def _stopped_run(runs_dir: Path, checkpoint: Path, snapshot: dict) -> str:
        from bot.cli.run_tracker import RunTracker

        tracker = RunTracker(str(runs_dir))
        run = tracker.create_run(config_snapshot=snapshot, total_timesteps=1000)
        run.start()
        run.update_progress(timesteps=500, checkpoint=str(checkpoint))
        run.stop()
        tracker.save_run(run)
        return run.run_id

    def test_train_resume_run_recorded_before_sb3_fails(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A run recorded by the in-repo PPO is refused, not a traceback."""
        import torch

        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr("bot.cli.commands.train.DEFAULT_RUNS_DIR", str(tmp_path))
        legacy = tmp_path / "checkpoint_500.pt"
        torch.save({"network_state_dict": {}}, legacy)
        old_snapshot = {"ppo_config": {"num_steps": 2048, "minibatch_size": 64}}
        run_id = self._stopped_run(tmp_path, legacy, old_snapshot)

        result = runner.invoke(app, ["train", "resume", "--run-id", run_id])
        assert result.exit_code == 1
        assert result.exception is None or isinstance(result.exception, SystemExit)
        output = " ".join(strip_ansi(result.stdout).split())
        assert "predates the SB3 format" in output

    def test_train_resume_run_with_old_config_fails(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An old-format config snapshot is reported, not raised."""
        from stable_baselines3 import PPO

        from tests.unit.multi_choice_env import MultiChoiceTargetEnv

        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr("bot.cli.commands.train.DEFAULT_RUNS_DIR", str(tmp_path))
        checkpoint = tmp_path / "checkpoint_500.zip"
        PPO("MlpPolicy", MultiChoiceTargetEnv(), device="cpu").save(checkpoint)
        old_snapshot = {"ppo_config": {"num_steps": 2048, "minibatch_size": 64}}
        run_id = self._stopped_run(tmp_path, checkpoint, old_snapshot)

        result = runner.invoke(app, ["train", "resume", "--run-id", run_id])
        assert result.exit_code == 1
        assert result.exception is None or isinstance(result.exception, SystemExit)
        output = " ".join(strip_ansi(result.stdout).split())
        assert "cannot be resumed" in output
        assert "Extra inputs are not permitted" in output


class TestModelCommands:
    """Tests for model subcommands."""

    def test_model_help(self) -> None:
        """Test model --help works."""
        result = runner.invoke(app, ["model", "--help"])
        assert result.exit_code == 0
        assert "list" in result.stdout
        assert "evaluate" in result.stdout

    def test_model_list_empty(self) -> None:
        """Test model list with empty registry."""
        with tempfile.TemporaryDirectory() as tmpdir:
            result = runner.invoke(app, ["model", "list", "--registry", tmpdir])
            assert result.exit_code == 0
            assert "No models" in result.stdout

    def test_model_show_not_found(self) -> None:
        """Test model show with unknown model."""
        with tempfile.TemporaryDirectory() as tmpdir:
            result = runner.invoke(
                app, ["model", "show", "ppo_gen_999", "--registry", tmpdir]
            )
            assert result.exit_code == 1
            assert "not found" in result.stdout.lower()


class TestConfigCommands:
    """Tests for config subcommands."""

    def test_config_help(self) -> None:
        """Test config --help works."""
        result = runner.invoke(app, ["config", "--help"])
        assert result.exit_code == 0
        assert "validate" in result.stdout
        assert "generate" in result.stdout

    def test_config_validate_valid(self) -> None:
        """Test validating a valid config file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = Path(tmpdir) / "config.yaml"
            OrchestratorConfig().to_yaml(config_path)

            result = runner.invoke(app, ["config", "validate", str(config_path)])
            assert result.exit_code == 0
            assert "valid" in result.stdout.lower()

    def test_config_validate_invalid_yaml(self) -> None:
        """Test validating an invalid YAML file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = Path(tmpdir) / "config.yaml"
            config_path.write_text("invalid: yaml: content:")

            result = runner.invoke(app, ["config", "validate", str(config_path)])
            assert result.exit_code == 1
            assert "error" in result.stdout.lower()

    def test_config_validate_empty(self) -> None:
        """Test validating an empty config file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = Path(tmpdir) / "config.yaml"
            config_path.write_text("")

            result = runner.invoke(app, ["config", "validate", str(config_path)])
            assert result.exit_code == 1
            assert "empty" in result.stdout.lower()

    def test_config_validate_with_warnings(self) -> None:
        """Test validating a config that generates warnings."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = Path(tmpdir) / "config.yaml"
            # Low timesteps should generate a warning
            config = OrchestratorConfig(total_timesteps=100)
            config.to_yaml(config_path)

            result = runner.invoke(app, ["config", "validate", str(config_path)])
            assert result.exit_code == 0
            assert "warning" in result.stdout.lower()

    def test_config_validate_warns_of_a_run_without_snapshots(
        self, tmp_path: Path
    ) -> None:
        for opponent, warned in (("self_play", True), ("rule_based", False)):
            config_path = tmp_path / f"{opponent}.yaml"
            OrchestratorConfig(
                opponent=opponent,
                total_timesteps=100_000,
                snapshot_interval=200_000,
            ).to_yaml(config_path)
            result = runner.invoke(app, ["config", "validate", str(config_path)])
            assert result.exit_code == 0
            output = " ".join(strip_ansi(result.output).split())
            assert ("will register no model" in output) == warned

    def test_config_validate_verbose(self) -> None:
        """Test verbose validation output."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = Path(tmpdir) / "config.yaml"
            OrchestratorConfig().to_yaml(config_path)

            result = runner.invoke(
                app, ["config", "validate", str(config_path), "--verbose"]
            )
            assert result.exit_code == 0
            assert "PPO Hyperparameters" in result.stdout

    def test_config_generate(self) -> None:
        """Test generating a config file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "generated.yaml"

            result = runner.invoke(app, ["config", "generate", str(output_path)])
            assert result.exit_code == 0
            assert output_path.exists()

            # Verify it's valid
            config = OrchestratorConfig.from_yaml(output_path)
            assert config.total_timesteps > 0
            assert config.eval_episodes == OrchestratorConfig().eval_episodes == 100
            # Left unset, so each run keeps checkpoints in its own directory.
            assert "checkpoint_dir" not in output_path.read_text()

    def test_config_generate_preset_quick(self) -> None:
        """Test generating a quick preset config."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "quick.yaml"

            result = runner.invoke(
                app, ["config", "generate", str(output_path), "--preset", "quick"]
            )
            assert result.exit_code == 0

            config = OrchestratorConfig.from_yaml(output_path)
            assert config.total_timesteps == 50_000
            assert config.num_envs == 2

    def test_config_generate_preset_full(self) -> None:
        """Test generating a full preset config."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "full.yaml"

            result = runner.invoke(
                app, ["config", "generate", str(output_path), "--preset", "full"]
            )
            assert result.exit_code == 0

            config = OrchestratorConfig.from_yaml(output_path)
            assert config.total_timesteps == 5_000_000
            assert config.num_envs == 8
            assert config.eval_episodes == 100

    def test_config_generate_no_overwrite(self) -> None:
        """Test that generate doesn't overwrite without --force."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "exists.yaml"
            output_path.write_text("existing content")

            result = runner.invoke(app, ["config", "generate", str(output_path)])
            assert result.exit_code == 1
            assert "already exists" in result.stdout.lower()

    def test_config_generate_force_overwrite(self) -> None:
        """Test that generate overwrites with --force."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "exists.yaml"
            output_path.write_text("existing content")

            result = runner.invoke(
                app, ["config", "generate", str(output_path), "--force"]
            )
            assert result.exit_code == 0
            assert output_path.exists()

    def test_config_show(self) -> None:
        """Test showing a config file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = Path(tmpdir) / "config.yaml"
            OrchestratorConfig().to_yaml(config_path)

            result = runner.invoke(app, ["config", "show", str(config_path)])
            assert result.exit_code == 0
            assert "num_envs" in result.stdout

    def test_config_show_json_format(self) -> None:
        """Test showing a config in JSON format."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = Path(tmpdir) / "config.yaml"
            OrchestratorConfig().to_yaml(config_path)

            result = runner.invoke(
                app, ["config", "show", str(config_path), "--format", "json"]
            )
            assert result.exit_code == 0
            # JSON format should have curly braces
            assert "{" in result.stdout

    def test_config_diff_identical(self) -> None:
        """Test diffing identical configs."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config_a = Path(tmpdir) / "a.yaml"
            config_b = Path(tmpdir) / "b.yaml"
            OrchestratorConfig().to_yaml(config_a)
            OrchestratorConfig().to_yaml(config_b)

            result = runner.invoke(
                app, ["config", "diff", str(config_a), str(config_b)]
            )
            assert result.exit_code == 0
            assert "identical" in result.stdout.lower()

    def test_config_diff_different(self) -> None:
        """Test diffing different configs."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config_a = Path(tmpdir) / "a.yaml"
            config_b = Path(tmpdir) / "b.yaml"
            OrchestratorConfig(num_envs=4).to_yaml(config_a)
            OrchestratorConfig(num_envs=8).to_yaml(config_b)

            result = runner.invoke(
                app, ["config", "diff", str(config_a), str(config_b)]
            )
            assert result.exit_code == 0
            assert "num_envs" in result.stdout


class TestTrainResumeOptions:
    """`train resume --checkpoint` continues with the configuration it is given."""

    @staticmethod
    def _checkpoint(tmp_path: Path) -> Path:
        from stable_baselines3 import PPO
        from stable_baselines3.common.vec_env import DummyVecEnv

        from tests.unit.fake_game_env import FakeGameEnv

        checkpoint = tmp_path / "checkpoint_64.zip"
        PPO("MlpPolicy", DummyVecEnv([FakeGameEnv]), device="cpu").save(checkpoint)
        return checkpoint

    def test_checkpoint_resumes_with_config_and_overrides(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr("bot.cli.commands.train.DEFAULT_RUNS_DIR", str(tmp_path))
        seen: list[OrchestratorConfig] = []

        async def fake_resume(config: OrchestratorConfig, *args: object) -> None:
            seen.append(config)

        monkeypatch.setattr("bot.cli.commands.train._resume_training", fake_resume)
        config_file = tmp_path / "training.yaml"
        OrchestratorConfig(
            num_envs=2, checkpoint_dir="ck", registry_path="reg"
        ).to_yaml(config_file)

        result = runner.invoke(
            app,
            [
                "train",
                "resume",
                "--checkpoint",
                str(self._checkpoint(tmp_path)),
                "--config",
                str(config_file),
                "--opponent",
                "rule_based",
                "--timesteps",
                "12000000",
                "--server",
                "http://localhost:9",
            ],
        )

        assert result.exit_code == 0, result.output
        [config] = seen
        assert config.num_envs == 2
        assert config.registry_path == "reg"
        assert config.opponent == "rule_based"
        assert config.total_timesteps == 12_000_000
        assert config.game_server_url == "http://localhost:9"

    def test_run_id_resume_records_overrides(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The run record follows the overrides, for status and a later resume."""
        from bot.cli.run_tracker import RunTracker

        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr("bot.cli.commands.train.DEFAULT_RUNS_DIR", str(tmp_path))
        tracker = RunTracker(str(tmp_path))
        run = tracker.create_run(
            config_snapshot=OrchestratorConfig().to_dict(), total_timesteps=1000
        )
        run.start()
        run.update_progress(timesteps=64, checkpoint=str(self._checkpoint(tmp_path)))
        run.stop()
        tracker.save_run(run)
        seen: list[OrchestratorConfig] = []

        async def fake_resume(
            config: OrchestratorConfig, checkpoint: Path, run: object, tracker: object
        ) -> None:
            seen.append(config)
            tracker.save_run(run)  # ty: ignore[missing-attribute]

        monkeypatch.setattr("bot.cli.commands.train._resume_training", fake_resume)

        result = runner.invoke(
            app,
            [
                "train",
                "resume",
                "--run-id",
                run.run_id,
                "--opponent",
                "rule_based",
                "--timesteps",
                "5000",
            ],
        )

        assert result.exit_code == 0, result.output
        assert seen[0].opponent == "rule_based"
        saved = RunTracker(str(tmp_path)).get_run(run.run_id)
        assert saved is not None
        assert saved.config_snapshot["opponent"] == "rule_based"
        assert saved.config_snapshot["total_timesteps"] == 5000
        assert saved.total_timesteps == 5000

    def test_unknown_opponent_rejected(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr("bot.cli.commands.train.DEFAULT_RUNS_DIR", str(tmp_path))
        result = runner.invoke(
            app,
            [
                "train",
                "resume",
                "--checkpoint",
                str(self._checkpoint(tmp_path)),
                "--opponent",
                "ppo_gen_000",
            ],
        )
        assert result.exit_code == 1
        output = " ".join(strip_ansi(result.output).split())
        assert "choose one of stationary, rule_based" in output

    def test_config_needs_checkpoint(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr("bot.cli.commands.train.DEFAULT_RUNS_DIR", str(tmp_path))
        config_file = tmp_path / "training.yaml"
        OrchestratorConfig().to_yaml(config_file)
        result = runner.invoke(
            app,
            ["train", "resume", "--run-id", "abc", "--config", str(config_file)],
        )
        assert result.exit_code == 1
        assert "--config applies only with --checkpoint" in strip_ansi(result.output)


class TestTrainStartReport:
    """`train start` reports the registered model's measured win rate."""

    def test_prints_final_evaluation_win_rate(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from datetime import datetime, timezone

        from bot.training.registry import (
            ModelMetadata,
            NetworkArchitecture,
            OpponentEvaluation,
            PlayCounts,
            TrainingMetrics,
        )

        metadata = ModelMetadata(
            model_id="ppo_gen_000",
            generation=0,
            created_at=datetime.now(timezone.utc),
            training_duration_seconds=1.0,
            training_metrics=TrainingMetrics(
                total_episodes=10,
                total_timesteps=64,
                average_reward=0.5,
                average_episode_length=20.0,
                win_rate=0.6,
                average_kills=0.6,
                average_deaths=0.3,
                kills_deaths_ratio=2.0,
            ),
            architecture=NetworkArchitecture(observation_size=4, action_size=2),
            checkpoint_path="models/ppo_gen_000/model.zip",
            evaluations=[
                OpponentEvaluation(
                    opponent="rule_based",
                    episodes=100,
                    wins=60,
                    losses=30,
                    draws=10,
                    win_rate=0.6,
                    win_rate_low=0.502,
                    win_rate_high=0.6906,
                    play=PlayCounts(
                        wins_by_arrow=45,
                        wins_by_stomp=15,
                        losses_by_arrow=28,
                        losses_by_stomp=2,
                        trades=3,
                        avg_catches=0.1,
                        avg_shots=2.5,
                        avg_dashes=1.25,
                    ),
                )
            ],
        )

        class FakeOrchestrator:
            logged_error = None
            finished = True

            def __init__(self, config: OrchestratorConfig) -> None:
                self.config = config

            async def __aenter__(self) -> "FakeOrchestrator":
                return self

            async def __aexit__(self, *args: object) -> None:
                return None

            def register_callback(self, callback: object) -> None:
                pass

            def stop(self) -> None:
                pass

            async def train(self) -> ModelMetadata:
                return metadata

        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr("bot.cli.commands.train.DEFAULT_RUNS_DIR", str(tmp_path))
        monkeypatch.setattr(
            "bot.cli.commands.train.TrainingOrchestrator", FakeOrchestrator
        )

        result = runner.invoke(
            app, ["train", "start", "--timesteps", "64", "--opponent", "rule_based"]
        )

        assert result.exit_code == 0, result.output
        output = " ".join(strip_ansi(result.output).split())
        assert (
            "Win rate vs rule_based: 0.600 (95% CI 0.502 to 0.691; 60 wins, "
            "30 losses, 10 draws)" in output
        )
        assert (
            "wins 45 by arrow and 15 by stomp, losses 28 by arrow and 2 by stomp, "
            "3 trades; per episode 2.50 shots, 0.10 catches, 1.25 dashes" in output
        )


class TestTrainResumeRun:
    """What `train resume` trains, records and reports."""

    @pytest.fixture(autouse=True)
    def _runs_dir(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr("bot.cli.commands.train.DEFAULT_RUNS_DIR", str(tmp_path))

    @staticmethod
    def _checkpoint(tmp_path: Path, steps: int) -> Path:
        from stable_baselines3 import PPO
        from stable_baselines3.common.vec_env import DummyVecEnv

        from tests.unit.fake_game_env import FakeGameEnv

        model = PPO(
            "MlpPolicy",
            DummyVecEnv([FakeGameEnv]),
            n_steps=64,
            batch_size=64,
            n_epochs=1,
            learning_rate=1e-4,
            device="cpu",
        )
        model.num_timesteps = steps
        path = tmp_path / f"checkpoint_{steps}.zip"
        model.save(path)
        return path

    @staticmethod
    def _runs(tmp_path: Path) -> list[TrainingRun]:
        return RunTracker(str(tmp_path)).list_runs()

    def _failed_run(self, tmp_path: Path, steps: int) -> TrainingRun:
        tracker = RunTracker(str(tmp_path))
        run = tracker.create_run(
            config_snapshot=OrchestratorConfig().to_dict(), total_timesteps=1_000_000
        )
        run.start()
        run.update_progress(
            timesteps=steps, checkpoint=str(self._checkpoint(tmp_path, steps))
        )
        run.fail("evaluation failed")
        tracker.save_run(run)
        return run

    @staticmethod
    def _stub_resume(monkeypatch: pytest.MonkeyPatch) -> list[OrchestratorConfig]:
        resumed: list[OrchestratorConfig] = []

        async def fake_resume(config: OrchestratorConfig, *args: object) -> None:
            resumed.append(config)

        monkeypatch.setattr("bot.cli.commands.train._resume_training", fake_resume)
        return resumed

    def test_checkpoint_past_the_total_is_refused(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Its unchanged weights are not registered as a newly trained model."""
        resumed = self._stub_resume(monkeypatch)
        checkpoint = self._checkpoint(tmp_path, 2_000_000)

        result = runner.invoke(
            app,
            [
                "train",
                "resume",
                "--checkpoint",
                str(checkpoint),
                "--opponent",
                "rule_based",
            ],
        )

        assert result.exit_code == 1
        output = " ".join(strip_ansi(result.output).split())
        assert "2,000,000 steps" in output
        assert "the total is 1,000,000" in output
        assert "--timesteps" in output
        assert resumed == []
        assert self._runs(tmp_path) == []

    @pytest.mark.parametrize(
        "options", [["--opponent", "rule_based"], ["--timesteps", "1000000"]]
    )
    def test_run_at_the_total_is_refused_with_overrides(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, options: list[str]
    ) -> None:
        resumed = self._stub_resume(monkeypatch)
        run = self._failed_run(tmp_path, 1_000_000)

        result = runner.invoke(
            app, ["train", "resume", "--run-id", run.run_id, *options]
        )

        assert result.exit_code == 1
        assert "Nothing to train" in strip_ansi(result.output)
        assert resumed == []
        # The refused overrides are not left for a later plain resume.
        [saved] = self._runs(tmp_path)
        assert saved.config_snapshot["opponent"] == "stationary"

    def test_finished_run_resumes_to_register(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A run whose final evaluation failed is resumed without training."""
        resumed = self._stub_resume(monkeypatch)
        run = self._failed_run(tmp_path, 1_000_000)
        result = runner.invoke(app, ["train", "resume", "--run-id", run.run_id])
        assert result.exit_code == 0, result.output
        assert len(resumed) == 1

    def test_new_run_starts_from_the_given_checkpoint(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Interrupted before its first checkpoint, the run can still resume."""
        checkpoint = self._checkpoint(tmp_path, 64)

        async def interrupted(*args: object) -> None:
            raise KeyboardInterrupt

        monkeypatch.setattr("bot.cli.commands.train._resume_training", interrupted)
        runner.invoke(app, ["train", "resume", "--checkpoint", str(checkpoint)])
        [run] = self._runs(tmp_path)
        assert run.last_checkpoint == str(checkpoint)

    def test_resume_keeps_hyperparameters_and_records_progress(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The checkpoint's hyperparameters train and are registered; the run
        records its new checkpoint; the evaluation is printed."""
        from functools import partial

        from stable_baselines3.common.vec_env import DummyVecEnv, VecEnv

        from bot.training.orchestrator import EnvSpec, TrainingOrchestrator
        from tests.unit.fake_game_env import FakeGameEnv

        def env_factory(config: OrchestratorConfig, spec: EnvSpec) -> VecEnv:
            return DummyVecEnv([FakeGameEnv for _ in range(spec.num_envs)])

        monkeypatch.setattr(
            "bot.cli.commands.train.TrainingOrchestrator",
            partial(TrainingOrchestrator, env_factory=env_factory),
        )
        config_file = tmp_path / "training.yaml"
        OrchestratorConfig(
            num_envs=2,
            total_timesteps=64 + 256,
            checkpoint_interval=128,
            checkpoint_dir=str(tmp_path / "ck"),
            registry_path=str(tmp_path / "reg"),
            eval_episodes=2,
            ppo_config=PPOConfig(training=TrainingConfig(device="cpu")),
        ).to_yaml(config_file)

        result = runner.invoke(
            app,
            [
                "train",
                "resume",
                "--checkpoint",
                str(self._checkpoint(tmp_path, 64)),
                "--config",
                str(config_file),
            ],
        )

        assert result.exit_code == 0, result.output
        output = " ".join(strip_ansi(result.output).split())
        assert "Keeping the checkpoint's PPO hyperparameters" in output
        assert "core.learning_rate: 0.0001 (configured: 0.0003)" in output
        assert "clip_range" not in output  # equal values are not listed
        assert "Win rate vs stationary: 1.000" in output

        [metadata] = ModelRegistry(tmp_path / "reg").list_models()
        assert metadata.hyperparameters["core"]["learning_rate"] == 1e-4
        assert metadata.hyperparameters["core"]["n_steps"] == 64
        assert metadata.hyperparameters["network"] == {
            "hidden_sizes": [64, 64],
            "activation": "tanh",
            "ortho_init": True,
        }

        [run] = self._runs(tmp_path)
        assert run.state == "completed"
        assert run.last_checkpoint == str(tmp_path / "ck" / "checkpoint_320.zip")

    def test_stopped_self_play_run_resumes(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Stopped before its first snapshot, the run says so and resumes by ID."""
        from stable_baselines3.common.vec_env import DummyVecEnv, VecEnv

        from bot.training.orchestrator import EnvSpec
        from bot.training.self_play import SelfPlayTrainer
        from tests.unit.fake_game_env import FakeGameEnv

        def env_factory(config: OrchestratorConfig, spec: EnvSpec) -> VecEnv:
            return DummyVecEnv([FakeGameEnv for _ in range(spec.num_envs)])

        stops = [True, False]

        def make_trainer(config: OrchestratorConfig) -> SelfPlayTrainer:
            trainer = SelfPlayTrainer(config, env_factory)
            if stops.pop(0):
                trainer.register_callback(
                    lambda e: e["type"] == "progress" and trainer.stop()
                )
            return trainer

        monkeypatch.setattr("bot.cli.commands.train.SelfPlayTrainer", make_trainer)
        config_file = tmp_path / "training.yaml"
        OrchestratorConfig(
            num_envs=2,
            total_timesteps=256,
            snapshot_interval=200,
            log_interval=64,
            eval_episodes=2,
            ppo_config=PPOConfig(
                core=PPOCoreConfig(n_steps=64, batch_size=64, n_epochs=1),
                training=TrainingConfig(device="cpu"),
            ),
        ).to_yaml(config_file)
        registry = tmp_path / "reg"

        started = runner.invoke(
            app,
            [
                "train",
                "start",
                "--config",
                str(config_file),
                "--opponent",
                "self_play",
                "--registry",
                str(registry),
                "--checkpoint-dir",
                str(tmp_path / "ck"),
            ],
        )

        assert started.exit_code == 0, started.output
        output = " ".join(strip_ansi(started.output).split())
        [run] = self._runs(tmp_path)
        assert run.state == "stopped"
        assert f"train resume --run-id {run.run_id}" in output
        assert "No snapshot was taken in this session" in output
        assert run.last_checkpoint == str(tmp_path / "ck" / "checkpoint_64.zip")
        # It has registered nothing, so no generation is shown as its own.
        assert run.generation is None
        status = runner.invoke(app, ["train", "status", "--run-id", run.run_id])
        assert "Generation: -" in strip_ansi(status.output)
        listed = runner.invoke(app, ["train", "list"])
        assert listed.exit_code == 0

        resumed = runner.invoke(app, ["train", "resume", "--run-id", run.run_id])

        assert resumed.exit_code == 0, resumed.output
        [run] = self._runs(tmp_path)
        assert run.state == "completed"
        [metadata] = ModelRegistry(registry).list_models()
        output = " ".join(strip_ansi(resumed.output).split())
        assert f"Model: {metadata.model_id}" in output
        assert "Win rate vs rule_based: 1.000" in output

    async def test_background_run_records_its_generation(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A run that is not self-play gets its generation from the model it
        registers at the end, since its progress events carry none."""
        from stable_baselines3.common.vec_env import DummyVecEnv, VecEnv

        from bot.cli.commands.train import _run_training_background
        from bot.training.orchestrator import EnvSpec
        from tests.unit.fake_game_env import FakeGameEnv
        from tests.unit.registry_models import add_sb3_model

        def env_factory(config: OrchestratorConfig, spec: EnvSpec) -> VecEnv:
            return DummyVecEnv([FakeGameEnv for _ in range(spec.num_envs)])

        monkeypatch.setattr(
            "bot.cli.commands.train.TrainingOrchestrator",
            partial(TrainingOrchestrator, env_factory=env_factory),
        )
        config = OrchestratorConfig(
            num_envs=2,
            total_timesteps=128,
            log_interval=64,
            eval_episodes=2,
            checkpoint_dir=str(tmp_path / "ck"),
            registry_path=str(tmp_path / "reg"),
            ppo_config=PPOConfig(
                core=PPOCoreConfig(n_steps=64, batch_size=64, n_epochs=1),
                training=TrainingConfig(device="cpu"),
            ),
        )
        # Two models are there already, so the run's is generation 2.
        registry = ModelRegistry(tmp_path / "reg")
        add_sb3_model(registry)
        add_sb3_model(registry)
        tracker = RunTracker(str(tmp_path))
        run = tracker.create_run(config_snapshot=config.to_dict(), total_timesteps=128)
        run.start()

        await _run_training_background(config, run, tracker)

        [saved] = self._runs(tmp_path)
        assert saved.state == "completed"
        assert saved.generation == 2
        assert [m.generation for m in registry.list_models()] == [0, 1, 2]

    async def test_background_self_play_run(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """It trains with the self-play trainer, and its record names the last
        generation registered, not the next one."""
        from stable_baselines3.common.vec_env import DummyVecEnv, VecEnv

        from bot.cli.commands.train import _run_training_background
        from bot.training.orchestrator import EnvSpec
        from bot.training.self_play import SelfPlayTrainer
        from tests.unit.fake_game_env import FakeGameEnv

        def env_factory(config: OrchestratorConfig, spec: EnvSpec) -> VecEnv:
            return DummyVecEnv([FakeGameEnv for _ in range(spec.num_envs)])

        monkeypatch.setattr(
            "bot.cli.commands.train.SelfPlayTrainer",
            lambda config: SelfPlayTrainer(config, env_factory),
        )
        # Rollouts of 128 steps: snapshots at 256, 512 and 640, then progress
        # events up to 768.
        config = OrchestratorConfig(
            num_envs=2,
            total_timesteps=768,
            opponent="self_play",
            snapshot_interval=200,
            log_interval=64,
            eval_episodes=2,
            checkpoint_dir=str(tmp_path / "ck"),
            registry_path=str(tmp_path / "reg"),
            ppo_config=PPOConfig(
                core=PPOCoreConfig(n_steps=64, batch_size=64, n_epochs=1),
                training=TrainingConfig(device="cpu"),
            ),
        )
        tracker = RunTracker(str(tmp_path))
        run = tracker.create_run(config_snapshot=config.to_dict(), total_timesteps=768)
        run.start()

        await _run_training_background(config, run, tracker)

        models = ModelRegistry(tmp_path / "reg").list_models()
        assert [m.training_metrics.total_timesteps for m in models] == [256, 512, 640]
        [saved] = self._runs(tmp_path)
        assert saved.state == "completed"
        assert saved.timesteps == 768
        assert saved.generation == 2

    def test_run_directories_with_a_checkpoint(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The options set where a resumed run keeps its models and checkpoints,
        and are recorded."""
        resumed = self._stub_resume(monkeypatch)
        registry = str(tmp_path / "self_play_registry")
        checkpoints = str(tmp_path / "self_play_checkpoints")
        result = runner.invoke(
            app,
            [
                "train",
                "resume",
                "--checkpoint",
                str(self._checkpoint(tmp_path, 64)),
                "--opponent",
                "self_play",
                "--registry",
                registry,
                "--checkpoint-dir",
                checkpoints,
            ],
        )
        assert result.exit_code == 0, result.output
        assert [(c.registry_path, c.checkpoint_dir) for c in resumed] == [
            (registry, checkpoints)
        ]
        [run] = self._runs(tmp_path)
        assert (run.registry_path, run.checkpoint_dir) == (registry, checkpoints)
        assert run.config_snapshot["registry_path"] == registry
        assert run.config_snapshot["checkpoint_dir"] == checkpoints
        assert "self_play_registry" in "".join(strip_ansi(result.output).split())
        for option in (["--registry", registry], ["--checkpoint-dir", checkpoints]):
            result = runner.invoke(
                app, ["train", "resume", "--run-id", run.run_id, *option]
            )
            assert result.exit_code == 1
            output = " ".join(strip_ansi(result.output).split())
            assert "--checkpoint-dir apply only with --checkpoint" in output

    def test_init_model_id_reaches_the_run(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        started: list[OrchestratorConfig] = []

        async def fake_run(config: OrchestratorConfig, *args: object) -> None:
            started.append(config)

        monkeypatch.setattr("bot.cli.commands.train._run_training", fake_run)
        options = ["--opponent", "self_play", "--init-model-id", "ppo_gen_000"]
        assert runner.invoke(app, ["train", "start", *options]).exit_code == 0
        assert started[0].opponent == "self_play"
        assert started[0].init_model_id == "ppo_gen_000"
        # Without self-play the option is refused rather than ignored.
        assert runner.invoke(app, ["train", "start", *options[2:]]).exit_code == 1

    def test_opponent_option_replaces_the_configured_one(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Settings the new opponent does not use are dropped."""
        resumed = self._stub_resume(monkeypatch)
        checkpoint = self._checkpoint(tmp_path, 64)
        for configured in (
            OrchestratorConfig(opponent_model_id="ppo_gen_000"),
            OrchestratorConfig(opponent="self_play", init_model_id="ppo_gen_000"),
        ):
            config_file = tmp_path / "training.yaml"
            configured.to_yaml(config_file)
            result = runner.invoke(
                app,
                [
                    "train",
                    "resume",
                    "--checkpoint",
                    str(checkpoint),
                    "--config",
                    str(config_file),
                    "--opponent",
                    "rule_based",
                ],
            )
            assert result.exit_code == 0, result.output
        assert [
            (c.opponent, c.opponent_model_id, c.init_model_id) for c in resumed
        ] == [("rule_based", None, None)] * 2

    @pytest.mark.parametrize("text", ["num_env: 4\n", "", "num_envs: [1\n"])
    def test_bad_config_file_is_reported(self, tmp_path: Path, text: str) -> None:
        """An unknown key, an empty file and invalid YAML, as `train start`."""
        config_file = tmp_path / "bad.yaml"
        config_file.write_text(text)
        result = runner.invoke(
            app,
            [
                "train",
                "resume",
                "--checkpoint",
                str(self._checkpoint(tmp_path, 64)),
                "--config",
                str(config_file),
            ],
        )
        assert result.exit_code == 1
        assert isinstance(result.exception, SystemExit)
        assert "Failed to load config" in strip_ansi(result.output)

    def test_resume_directories(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """AC1.5 of #307: --run-id stays in the run's directories; --checkpoint starts
        a run with a directory of its own."""

        def env_factory(config: OrchestratorConfig, spec: EnvSpec) -> VecEnv:
            return DummyVecEnv([FakeGameEnv for _ in range(spec.num_envs)])

        monkeypatch.setattr(
            "bot.cli.commands.train.TrainingOrchestrator",
            partial(TrainingOrchestrator, env_factory=env_factory),
        )
        config_file = tmp_path / "training.yaml"
        OrchestratorConfig(
            num_envs=2,
            total_timesteps=64,
            checkpoint_interval=64,
            eval_episodes=2,
            registry_path="reg",
            ppo_config=PPOConfig(
                core=PPOCoreConfig(n_steps=32, batch_size=64, n_epochs=1)
            ),
        ).to_yaml(config_file)

        started = runner.invoke(app, ["train", "start", "--config", str(config_file)])
        assert started.exit_code == 0, started.output
        tracker = RunTracker(str(tmp_path))
        [run] = tracker.list_runs()
        own_dir = tmp_path / run.run_id / "checkpoints"
        assert run.checkpoint_dir == str(own_dir)
        # The record names the generation of the model the run registered.
        assert run.generation == 0
        assert (own_dir / "checkpoint_64.zip").is_file()
        assert (own_dir / "metrics").is_dir()
        run.stop()
        tracker.save_run(run)

        resumed = runner.invoke(
            app, ["train", "resume", "--run-id", run.run_id, "--timesteps", "128"]
        )

        assert resumed.exit_code == 0, resumed.output
        [run] = tracker.list_runs()
        assert (run.checkpoint_dir, run.registry_path) == (str(own_dir), "reg")
        assert run.last_checkpoint == str(own_dir / "checkpoint_128.zip")
        assert run.generation == 1

        from_file = runner.invoke(
            app,
            [
                "train",
                "resume",
                "--checkpoint",
                run.last_checkpoint,
                "--config",
                str(config_file),
                "--timesteps",
                "192",
            ],
        )

        assert from_file.exit_code == 0, from_file.output
        [new] = [r for r in tracker.list_runs() if r.run_id != run.run_id]
        new_dir = tmp_path / new.run_id / "checkpoints"
        assert new.checkpoint_dir == str(new_dir)
        assert new.last_checkpoint == str(new_dir / "checkpoint_192.zip")
        assert new.generation == 2
        assert not (own_dir / "checkpoint_192.zip").exists()

    def test_resume_keeps_recorded_device(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """AC3.3 of #307: a run recorded with `auto` is not moved to the new default."""
        resumed: list[OrchestratorConfig] = []

        async def fake_resume(config: OrchestratorConfig, *args: object) -> None:
            resumed.append(config)

        monkeypatch.setattr("bot.cli.commands.train._resume_training", fake_resume)
        checkpoint = tmp_path / "checkpoint_64.zip"
        PPO("MlpPolicy", DummyVecEnv([FakeGameEnv]), device="cpu").save(checkpoint)
        tracker = RunTracker(str(tmp_path))
        run = tracker.create_run(
            config_snapshot=OrchestratorConfig(
                ppo_config=PPOConfig(training=TrainingConfig(device="auto"))
            ).to_dict(),
            total_timesteps=1000,
        )
        run.start()
        run.update_progress(timesteps=64, checkpoint=str(checkpoint))
        run.stop()
        tracker.save_run(run)

        result = runner.invoke(app, ["train", "resume", "--run-id", run.run_id])

        assert result.exit_code == 0, result.output
        [config] = resumed
        assert config.ppo_config.training.device == "auto"
        saved = tracker.get_run(run.run_id)
        assert saved is not None
        assert saved.config_snapshot["ppo_config"]["training"]["device"] == "auto"


class TestTrainThreads:
    """A CPU training run uses one PyTorch thread."""

    @pytest.fixture(autouse=True)
    def _more_threads(self) -> None:
        # The CLI tests' conftest restores the count after each test.
        torch.set_num_threads(3)

    def test_one_thread_on_cpu(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """AC3.2 of #307: a run started from the CLI trains with one thread."""
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr("bot.cli.commands.train.DEFAULT_RUNS_DIR", str(tmp_path))
        threads: list[int] = []

        def env_factory(config: OrchestratorConfig, spec: EnvSpec) -> VecEnv:
            threads.append(torch.get_num_threads())
            return DummyVecEnv([FakeGameEnv for _ in range(spec.num_envs)])

        monkeypatch.setattr(
            "bot.cli.commands.train.TrainingOrchestrator",
            partial(TrainingOrchestrator, env_factory=env_factory),
        )
        config_file = tmp_path / "training.yaml"
        OrchestratorConfig(
            num_envs=2,
            total_timesteps=64,
            eval_episodes=2,
            ppo_config=PPOConfig(
                core=PPOCoreConfig(n_steps=32, batch_size=64, n_epochs=1)
            ),
        ).to_yaml(config_file)

        result = runner.invoke(app, ["train", "start", "--config", str(config_file)])

        assert result.exit_code == 0, result.output
        # The training env and the final evaluation's.
        assert threads == [1, 1]

    @pytest.mark.parametrize(
        ("device", "has_cuda", "expected"),
        [("cuda", True, 3), ("auto", True, 3), ("auto", False, 1), ("cpu", True, 1)],
    )
    def test_threads_follow_the_models_device(
        self,
        monkeypatch: pytest.MonkeyPatch,
        device: Literal["cpu", "cuda", "auto"],
        has_cuda: bool,
        expected: int,
    ) -> None:
        """AC3.2 of #307: a run whose model is on the GPU keeps PyTorch's thread count."""
        monkeypatch.setattr(torch.cuda, "is_available", lambda: has_cuda)
        config = OrchestratorConfig(
            ppo_config=PPOConfig(training=TrainingConfig(device=device))
        )

        _make_orchestrator(config)

        assert torch.get_num_threads() == expected


class TestTrainStartPaths:
    """Where `train start` keeps a run's checkpoints and models."""

    def test_option_then_config_then_default(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """AC1.4 of #307: the command line wins over the config, which wins over the
        default."""
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr("bot.cli.commands.train.DEFAULT_RUNS_DIR", "runs")
        started: list[tuple[OrchestratorConfig, TrainingRun]] = []

        async def fake_run(
            config: OrchestratorConfig, run: TrainingRun, tracker: RunTracker
        ) -> None:
            started.append((config, run))

        monkeypatch.setattr("bot.cli.commands.train._run_training", fake_run)
        config_file = tmp_path / "training.yaml"
        OrchestratorConfig(checkpoint_dir="ck", registry_path="reg").to_yaml(
            config_file
        )
        with_config = ["train", "start", "--config", str(config_file)]
        options = ["--checkpoint-dir", "opt-ck", "--registry", "opt-reg"]

        # An empty option (an unset shell variable) is no option.
        empty = ["train", "start", "--checkpoint-dir", "", "--registry", ""]

        for argv in (
            [*with_config, *options],
            with_config,
            ["train", "start"],
            empty,
        ):
            result = runner.invoke(app, argv)
            assert result.exit_code == 0, result.output

        default_dir = str(Path("runs") / started[2][1].run_id / "checkpoints")
        expected = [
            ("opt-ck", "opt-reg"),
            ("ck", "reg"),
            (default_dir, "./model_registry"),
            (
                str(Path("runs") / started[3][1].run_id / "checkpoints"),
                "./model_registry",
            ),
        ]
        # What the run trains with, and what its record says.
        assert [(c.checkpoint_dir, c.registry_path) for c, _ in started] == expected
        assert [(r.checkpoint_dir, r.registry_path) for _, r in started] == expected
        assert [
            (r.config_snapshot["checkpoint_dir"], r.config_snapshot["registry_path"])
            for _, r in started
        ] == expected
