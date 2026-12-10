"""Tests for `bot model` commands on a registry holding both model formats."""

import tempfile
from collections.abc import Iterator
from pathlib import Path

import pytest
from stable_baselines3 import PPO
from typer.testing import CliRunner

from bot.agent.network import ActorCriticNetwork
from bot.cli.main import app
from bot.training.registry import ModelRegistry, TrainingMetrics
from tests.unit.multi_choice_env import MultiChoiceTargetEnv

runner = CliRunner()


@pytest.fixture
def mixed_registry() -> Iterator[Path]:
    """A native model at generation 0 (best K/D) and an SB3 one at 1 (latest)."""
    metrics = TrainingMetrics(
        total_episodes=10,
        total_timesteps=2048,
        average_reward=1.0,
        average_episode_length=32.0,
        win_rate=0.5,
        average_kills=1.0,
        average_deaths=1.0,
        kills_deaths_ratio=1.0,
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "registry"
        registry = ModelRegistry(path)
        registry.register_model(
            model=ActorCriticNetwork(observation_size=8, action_size=4, hidden_size=16),
            generation=0,
            opponent_model_id=None,
            training_metrics=metrics.model_copy(update={"kills_deaths_ratio": 2.0}),
            hyperparameters={},
            training_duration_seconds=1.0,
        )
        registry.register_sb3_model(
            model=PPO("MlpPolicy", MultiChoiceTargetEnv(), device="cpu"),
            generation=1,
            opponent_model_id="ppo_gen_000",
            training_metrics=metrics,
            hyperparameters={},
            training_duration_seconds=1.0,
        )
        yield path


def _row(stdout: str, model_id: str) -> str:
    lines = [line for line in stdout.splitlines() if model_id in line]
    assert len(lines) == 1, stdout
    return lines[0]


class TestModelCli:
    """`bot model` on a registry with native and SB3 entries."""

    def test_list_shows_format(self, mixed_registry: Path) -> None:
        """`model list` prints both entries, each with its format."""
        result = runner.invoke(
            app, ["model", "list", "--registry", str(mixed_registry)]
        )

        assert result.exit_code == 0, result.stdout
        assert "Format" in result.stdout
        assert "native" in _row(result.stdout, "ppo_gen_000")
        assert "sb3" in _row(result.stdout, "ppo_gen_001")

    def test_list_best_selects_by_kd_ratio(self, mixed_registry: Path) -> None:
        """`--best` shows the entry with the highest K/D ratio (here native)."""
        result = runner.invoke(
            app, ["model", "list", "--best", "--registry", str(mixed_registry)]
        )

        assert result.exit_code == 0, result.stdout
        assert "Model ID: ppo_gen_000" in result.stdout
        assert "ppo_gen_001" not in result.stdout
        assert "Format: native" in result.stdout

    def test_list_latest_shows_sb3_entry(self, mixed_registry: Path) -> None:
        """`--latest` shows the newest entry, an SB3 one, without loading it."""
        result = runner.invoke(
            app, ["model", "list", "--latest", "--registry", str(mixed_registry)]
        )

        assert result.exit_code == 0, result.stdout
        assert "Model ID: ppo_gen_001" in result.stdout
        assert "Format: sb3" in result.stdout
        assert "Action Dims: [3, 2, 4]" in result.stdout

    @pytest.mark.parametrize("flag", ["--best", "--latest"])
    def test_list_single_entry_empty_registry(self, flag: str) -> None:
        """`--best` and `--latest` report an empty registry instead of failing."""
        with tempfile.TemporaryDirectory() as tmpdir:
            result = runner.invoke(app, ["model", "list", flag, "--registry", tmpdir])

        assert result.exit_code == 0, result.stdout
        assert "No models in registry" in result.stdout

    def test_show_native_entry(self, mixed_registry: Path) -> None:
        """`model show` on a native entry prints its format and hidden sizes."""
        result = runner.invoke(
            app, ["model", "show", "ppo_gen_000", "--registry", str(mixed_registry)]
        )

        assert result.exit_code == 0, result.stdout
        assert "Format: native" in result.stdout
        assert "Hidden Size: 16" in result.stdout
