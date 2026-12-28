"""Tests for `bot model` commands on a registry holding both model formats."""

import json
import re
import shutil
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from typer.testing import CliRunner, Result

from bot.cli.commands import model as model_cli
from bot.cli.main import app
from bot.cli.utils.output import console
from bot.config import NetworkConfig
from bot.gym import Opponent, OpponentStage, SteppedVecEnv, make_opponent
from bot.gym.model_opponent import ModelOpponent
from bot.training.champion_pipeline import load_pipeline_config
from bot.training.registry import (
    ModelRegistry,
    OpponentEvaluation,
    PlayCounts,
    RecipeVersion,
    StorageBackend,
    TrainingMetrics,
    model_registry,
)
from tests.unit.fake_game_env import FakeGameEnv
from tests.unit.fake_training_server import FakeTrainingServer
from tests.unit.fixed_spaces_env import OLD_SPACES, FixedSpacesEnv
from tests.unit.multi_choice_env import MultiChoiceTargetEnv
from tests.unit.native_registry_entry import add_native_entry
from tests.unit.registry_models import add_sb3_model

runner = CliRunner()

_SHIPPED_MODELS = Path(__file__).resolve().parents[3] / "models"
_MECHANICS_CONFIG = Path(__file__).resolve().parents[3] / "config" / "mechanics.yaml"


@pytest.fixture
def wide_console(monkeypatch: pytest.MonkeyPatch) -> None:
    """Render the CLI's tables 200 columns wide, whatever COLUMNS was when the
    console was made, so that no cell is cut short."""
    monkeypatch.setattr(console, "_width", 200)
    monkeypatch.setattr(console, "_height", 50)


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
        add_native_entry(
            registry, 0, metrics.model_copy(update={"kills_deaths_ratio": 2.0})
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


def _cells(line: str) -> list[str]:
    """A table line's cells. The header's rules are heavy where the terminal can
    show them and light where rich substitutes safe box characters, as on
    Windows."""
    return [c.strip() for c in re.split("[│┃]", line)]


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

    @pytest.mark.usefixtures("wide_console")
    def test_shows_recipe_and_network(self, tmp_path: Path) -> None:
        """AC1.3 of #504: the shipped models load and list the recipe version of
        config/mechanics.yaml, which trained them, and `model show ppo_gen_002` prints
        its network; a model with a recipe shows its fingerprint too, and one without
        lists as `unversioned`."""
        recipe = load_pipeline_config(_MECHANICS_CONFIG).recipe("hard")
        shipped = ModelRegistry(_SHIPPED_MODELS)
        model_ids = [m.model_id for m in shipped.list_models()]
        assert "ppo_gen_002" in model_ids
        for model_id in model_ids:
            _, metadata = shipped.get_sb3_model(model_id, device="cpu")
            assert metadata.recipe == recipe

        def show(registry: Path, model_id: str) -> str:
            result = runner.invoke(
                app, ["model", "show", model_id, "--registry", str(registry)]
            )
            assert result.exit_code == 0, result.stdout
            return result.stdout

        def listed(registry: Path) -> dict[str, str]:
            """Each model's Recipe cell of `model list`."""
            result = runner.invoke(app, ["model", "list", "--registry", str(registry)])
            assert result.exit_code == 0, result.stdout
            header = next(x for x in result.stdout.splitlines() if "Model ID" in x)
            column = _cells(header).index("Recipe")
            return {
                m.model_id: _cells(_row(result.stdout, m.model_id))[column]
                for m in ModelRegistry(registry).list_models()
            }

        assert listed(_SHIPPED_MODELS) == dict.fromkeys(model_ids, str(recipe.version))
        shown = show(_SHIPPED_MODELS, "ppo_gen_002")
        assert f"Recipe Version: {recipe.version} (fingerprint" in shown
        assert "Network: slots" in shown
        assert "Hidden Sizes: 256, 256" in shown
        assert "Actor Hidden" not in shown

        registry = ModelRegistry(tmp_path / "unversioned")
        model_id = add_sb3_model(registry)
        assert listed(registry.registry_path) == {model_id: "unversioned"}
        shown = show(registry.registry_path, model_id)
        assert "Recipe Version: unversioned" in shown

        registry = ModelRegistry(tmp_path / "registry")
        fingerprint = "0123456789abcdef" * 4
        model_id = add_sb3_model(
            registry, recipe=RecipeVersion(version=3, fingerprint=fingerprint)
        )
        assert listed(registry.registry_path) == {model_id: "3"}
        shown = show(registry.registry_path, model_id)
        assert f"Recipe Version: 3 (fingerprint {fingerprint})" in shown
        assert "Network: unknown" in shown
        assert "Hidden Sizes: unknown" in shown

        network = NetworkConfig(kind="slots", hidden_sizes=[32], activation="relu")
        model_id = add_sb3_model(
            registry,
            network=network,
            hyperparameters={"network": network.model_dump()},
        )
        shown = show(registry.registry_path, model_id)
        assert "Network: slots" in shown
        assert "Hidden Sizes: 32" in shown


@pytest.mark.usefixtures("wide_console")
class TestModelListCommand:
    """`bot model list` and `show` name a champion's difficulty and number (#426)."""

    def test_champion_columns(self, tmp_path: Path) -> None:
        """AC2.2: the champion's row shows its difficulty and number, the other
        model's row a blank; a registry without champions has no such column."""
        registry = ModelRegistry(tmp_path / "registry")
        champion = add_sb3_model(registry, difficulty="medium", champion=2)
        other = add_sb3_model(registry)
        path = str(registry.registry_path)

        result = runner.invoke(app, ["model", "list", "--registry", path])
        assert result.exit_code == 0, result.stdout
        header = next(line for line in result.stdout.splitlines() if "Model ID" in line)
        assert "Champion" in header, result.stdout
        column = _cells(header).index("Champion")
        assert _cells(_row(result.stdout, champion))[column] == "medium 2"
        assert _cells(_row(result.stdout, other))[column] == ""

        plain = ModelRegistry(tmp_path / "plain")
        add_sb3_model(plain)
        result = runner.invoke(
            app,
            ["model", "list", "--registry", str(plain.registry_path)],
        )
        assert result.exit_code == 0, result.stdout
        assert "Champion" not in result.stdout

    @pytest.mark.parametrize("tags", [{}, {"difficulty": "medium", "champion": 2}])
    def test_list_fits_80_columns(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tags: dict[str, Any]
    ) -> None:
        """In 80 columns the row still shows its generation, recipe, K/D ratio and
        date in full, and something of every other cell, with the champion column or
        without."""
        monkeypatch.setattr(console, "_width", 80)
        registry = ModelRegistry(tmp_path / "registry")
        model_id = add_sb3_model(registry, **tags)
        path = str(registry.registry_path)
        result = runner.invoke(app, ["model", "list", "--registry", path])
        assert result.exit_code == 0, result.stdout
        row = _row(result.stdout, model_id)
        # The table's right border is there, so nothing was cut off.
        assert len(row) <= 80 and row.rstrip()[-1] in "│┃", result.stdout
        cells = _cells(row)[1:-1]
        assert all(cells), result.stdout
        champion = ["medium 2"] if tags else []
        created = f"{registry.get_metadata(model_id).created_at:%Y-%m-%d}"
        for cell in ("0", "sb3", "unversioned", "0.00", created, *champion):
            assert cell in cells, result.stdout

    def test_show_names_a_champion_only(self, tmp_path: Path) -> None:
        registry = ModelRegistry(tmp_path / "registry")
        champion = add_sb3_model(registry, difficulty="hard", champion=0)
        other = add_sb3_model(registry)
        path = str(registry.registry_path)

        result = runner.invoke(app, ["model", "show", champion, "--registry", path])
        assert result.exit_code == 0, result.stdout
        assert "Difficulty: hard" in result.stdout
        assert "Champion: 0" in result.stdout

        result = runner.invoke(app, ["model", "show", other, "--registry", path])
        assert result.exit_code == 0, result.stdout
        assert "Difficulty" not in result.stdout
        assert "Champion" not in result.stdout


def _without_new_fields(entry: dict[str, Any]) -> dict[str, Any]:
    """A registry entry as it was written before #280, and so before #412."""
    old = {
        name: value
        for name, value in entry.items()
        if name not in ("git_commit", "decision_ticks", "recipe")
    }
    old["evaluations"] = [
        {name: value for name, value in evaluation.items() if name != "play"}
        for evaluation in entry["evaluations"]
    ]
    return old


class TestOldEntry:
    """An SB3 entry written before kill causes, commits and decision intervals were
    recorded."""

    @pytest.fixture
    def old_registry(self, tmp_path: Path) -> Path:
        path = tmp_path / "registry"
        registry = ModelRegistry(path)
        metrics = TrainingMetrics(
            total_episodes=10,
            total_timesteps=2048,
            average_reward=1.0,
            average_episode_length=32.0,
            win_rate=0.75,
            average_kills=0.75,
            average_deaths=0.25,
            kills_deaths_ratio=3.0,
        )
        model_id = registry.register_sb3_model(
            model=PPO("MlpPolicy", FixedSpacesEnv(), device="cpu"),
            generation=0,
            opponent_model_id=None,
            training_metrics=metrics,
            hyperparameters={},
            training_duration_seconds=1.0,
            evaluations=[
                OpponentEvaluation(
                    opponent="rule_based",
                    episodes=4,
                    wins=3,
                    losses=1,
                    draws=0,
                    win_rate=0.75,
                    win_rate_low=0.3,
                    win_rate_high=0.95,
                )
            ],
            # Not the default, so that the default is seen to come from its absence
            decision_ticks=12,
        )
        file = path / "models" / model_id / "metadata.json"
        text = json.dumps(_without_new_fields(json.loads(file.read_text())))
        assert "git_commit" not in text
        assert "play" not in text
        assert "decision_ticks" not in text
        file.write_text(text)
        return path

    def test_loads_and_shows(self, old_registry: Path) -> None:
        """AC2.4 of #280: the entry loads, with neither counts nor a commit."""
        registry = ModelRegistry(old_registry)
        [listed] = registry.list_models()
        _, loaded = registry.get_sb3_model("ppo_gen_000", device="cpu")
        for metadata in (listed, loaded):
            assert metadata.git_commit is None
            assert [e.play for e in metadata.evaluations] == [None]

        result = runner.invoke(
            app, ["model", "show", "ppo_gen_000", "--registry", str(old_registry)]
        )
        assert result.exit_code == 0, result.stdout
        assert "3/1/0 W/L/D" in result.stdout
        assert "Code Commit: unknown" in result.stdout

    def test_loads_without_decision_ticks(self, old_registry: Path) -> None:
        """AC1.1 of #412: the entry loads with 4 ticks, 80 ms, from list_models()
        and from get_sb3_model(), and `model show` prints that."""
        registry = ModelRegistry(old_registry)
        [listed] = registry.list_models()
        _, loaded = registry.get_sb3_model("ppo_gen_000", device="cpu")
        for metadata in (listed, loaded):
            assert metadata.decision_ticks == 4
            assert metadata.decision_interval_ms == 80

        result = runner.invoke(
            app, ["model", "show", "ppo_gen_000", "--registry", str(old_registry)]
        )
        assert result.exit_code == 0, result.stdout
        assert "Decision Interval: 80 ms" in result.stdout

    def test_shows_in_the_dashboard(self, old_registry: Path, tmp_path: Path) -> None:
        """AC2.4 of #280: `bot dashboard` reads the entry."""
        result = runner.invoke(app, ["dashboard", "summary", "-r", str(old_registry)])
        assert result.exit_code == 0, result.stdout
        assert "3.00" in result.stdout  # K/D

        output = tmp_path / "reports"
        result = runner.invoke(
            app, ["dashboard", "generate", "-r", str(old_registry), "-o", str(output)]
        )
        assert result.exit_code == 0, result.stdout
        pages = [page.read_text(encoding="utf-8") for page in output.glob("*.html")]
        assert any("ppo_gen_000" in page for page in pages)


class TestNewEntry:
    """An entry that holds a commit and the play counts."""

    def test_show_prints_commit_and_play_counts(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(model_registry, "checkout_commit", lambda: "c0ffee" * 6)
        registry = ModelRegistry(tmp_path / "registry")
        play = PlayCounts(
            wins_by_arrow=2,
            wins_by_stomp=1,
            losses_by_arrow=0,
            losses_by_stomp=1,
            trades=1,
            avg_catches=0.25,
            avg_shots=1.5,
            avg_dashes=2.75,
        )
        evaluation = OpponentEvaluation(
            opponent="rule_based",
            episodes=4,
            wins=3,
            losses=1,
            draws=0,
            win_rate=0.75,
            win_rate_low=0.3,
            win_rate_high=0.95,
            play=play,
        )
        model_id = add_sb3_model(registry, evaluations=[evaluation])

        result = runner.invoke(
            app, ["model", "show", model_id, "--registry", str(registry.registry_path)]
        )

        assert result.exit_code == 0, result.stdout
        # The panel wraps long lines and frames each one.
        text = " ".join(result.stdout.replace("│", " ").split())
        assert f"Code Commit: {'c0ffee' * 6}" in text
        assert play.describe() in text
        assert "vs rule_based: win rate" in text

    def test_show_names_how_many_opponents_a_free_for_all_had(
        self, tmp_path: Path
    ) -> None:
        registry = ModelRegistry(tmp_path / "registry")
        evaluation = OpponentEvaluation(
            opponent="rule_based",
            num_opponents=2,
            episodes=1,
            wins=1,
            losses=0,
            draws=0,
            win_rate=1.0,
            win_rate_low=0.2,
            win_rate_high=1.0,
        )
        model_id = add_sb3_model(registry, evaluations=[evaluation])

        result = runner.invoke(
            app, ["model", "show", model_id, "--registry", str(registry.registry_path)]
        )

        assert result.exit_code == 0, result.stdout
        assert "vs rule_based x2: win rate" in result.stdout

    def test_show_names_each_opponent_of_a_mixed_free_for_all(
        self, tmp_path: Path
    ) -> None:
        registry = ModelRegistry(tmp_path / "registry")
        evaluation = OpponentEvaluation(
            opponent="rule_based,stationary",
            num_opponents=2,
            episodes=1,
            wins=1,
            losses=0,
            draws=0,
            win_rate=1.0,
            win_rate_low=0.2,
            win_rate_high=1.0,
        )
        model_id = add_sb3_model(registry, evaluations=[evaluation])

        result = runner.invoke(
            app, ["model", "show", model_id, "--registry", str(registry.registry_path)]
        )

        assert result.exit_code == 0, result.stdout
        assert "vs rule_based + stationary: win rate" in result.stdout


class TestModelEvaluate:
    """`bot model evaluate` plays episodes on the stepped environment."""

    def test_evaluate_prints_kills_deaths_and_episodes(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        metrics = TrainingMetrics(
            total_episodes=1,
            total_timesteps=64,
            average_reward=0.0,
            average_episode_length=1.0,
            win_rate=0.0,
            average_kills=0.0,
            average_deaths=0.0,
            kills_deaths_ratio=0.0,
        )
        registry = ModelRegistry(tmp_path / "registry")
        registry.register_sb3_model(
            model=PPO("MlpPolicy", DummyVecEnv([FakeGameEnv]), device="cpu"),
            generation=0,
            opponent_model_id=None,
            training_metrics=metrics,
            hyperparameters={},
            training_duration_seconds=1.0,
        )
        server = FakeTrainingServer()
        real_env = model_cli.SteppedVecEnv

        def env_on_fake_server(*args: object, **kwargs: object) -> object:
            return real_env(*args, transport=server.transport, **kwargs)  # ty: ignore[invalid-argument-type]

        monkeypatch.setattr(model_cli, "SteppedVecEnv", env_on_fake_server)

        result = runner.invoke(
            app,
            [
                "model",
                "evaluate",
                "ppo_gen_000",
                "--registry",
                str(tmp_path / "registry"),
                "--episodes",
                "3",
                "--max-steps",
                "5",
                "--seed",
                "1",
            ],
        )

        assert result.exit_code == 0, result.stdout
        assert "Opponent: stationary" in result.stdout
        table = result.stdout.split("Evaluation Results")[1]
        assert _row(table, "Episodes").split()[-2] == "3"
        assert _row(table, "│ Kills").split()[-2] == "0"
        assert _row(table, "│ Deaths").split()[-2] == "0"
        assert _row(table, "│ Draws").split()[-2] == "3"
        assert _row(table, "│ Wins  ").split()[-2] == "0"
        assert _row(table, "│ Win Rate 95% CI").split()[-4:-1] == [
            "0.000",
            "to",
            "0.561",
        ]
        # Three 5-step episodes, one per room: one reset, five steps, one reset, one close.
        assert len(server.step_requests()) == 1 + 5 + 1 + 1

    def test_evaluate_checkpoint_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A checkpoint path is evaluated directly, with its step count shown."""
        model = PPO("MlpPolicy", DummyVecEnv([FakeGameEnv]), device="cpu")
        model.num_timesteps = 2_000_000
        checkpoint = tmp_path / "checkpoint_2000000.zip"
        model.save(checkpoint)
        server = FakeTrainingServer()
        real_env = model_cli.SteppedVecEnv

        def env_on_fake_server(*args: object, **kwargs: object) -> object:
            return real_env(*args, transport=server.transport, **kwargs)  # ty: ignore[invalid-argument-type]

        monkeypatch.setattr(model_cli, "SteppedVecEnv", env_on_fake_server)

        result = runner.invoke(
            app,
            [
                "model",
                "evaluate",
                str(checkpoint),
                "--registry",
                str(tmp_path / "registry"),
                "--episodes",
                "2",
                "--max-steps",
                "3",
            ],
        )

        assert result.exit_code == 0, result.stdout
        assert "Steps trained: 2,000,000" in result.stdout
        table = result.stdout.split("Evaluation Results")[1]
        assert _row(table, "Episodes").split()[-2] == "2"

    @pytest.mark.parametrize("stage", ["rule_based", "rule_based_varied"])
    def test_evaluate_plays_the_chosen_opponent(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: OpponentStage
    ) -> None:
        checkpoint = tmp_path / "checkpoint_0.zip"
        PPO("MlpPolicy", DummyVecEnv([FakeGameEnv]), device="cpu").save(checkpoint)
        server = FakeTrainingServer()
        real_env = model_cli.SteppedVecEnv
        envs: list[SteppedVecEnv] = []
        seeds: list[int | None] = []

        def recording_make_opponent(stage: OpponentStage, seed: int | None) -> Opponent:
            seeds.append(seed)
            return make_opponent(stage, seed)

        def env_on_fake_server(*args: object, **kwargs: object) -> object:
            env = real_env(*args, transport=server.transport, **kwargs)  # ty: ignore[invalid-argument-type]
            envs.append(env)
            return env

        monkeypatch.setattr(model_cli, "SteppedVecEnv", env_on_fake_server)
        monkeypatch.setattr(model_cli, "make_opponent", recording_make_opponent)
        result = runner.invoke(
            app,
            [
                "model",
                "evaluate",
                str(checkpoint),
                "--opponent",
                stage,
                "--seed",
                "3",
                "--episodes",
                "1",
                "--max-steps",
                "2",
            ],
        )

        assert result.exit_code == 0, result.stdout
        assert f"Opponent: {stage}\n" in result.stdout
        [env] = envs
        assert type(env.opponent) is type(make_opponent(stage))
        assert [env.run_seed] == seeds == [3]

    def test_evaluate_free_for_all(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Each opponent has a player and a seed, and one kill does not win."""
        checkpoint = tmp_path / "checkpoint_0.zip"
        PPO("MlpPolicy", DummyVecEnv([FakeGameEnv]), device="cpu").save(checkpoint)
        server = FakeTrainingServer()
        real_env = model_cli.SteppedVecEnv
        envs: list[SteppedVecEnv] = []
        seeds: list[int | None] = []

        def recording_make_opponent(stage: OpponentStage, seed: int | None) -> Opponent:
            seeds.append(seed)
            return make_opponent(stage, seed)

        class KillingEnv(real_env):
            """The agent kills one opponent in each step."""

            def step_wait(self) -> Any:
                agent = self.agent_id(0)
                room = server.rooms[0]
                victim = next(p for p in room.kills if p not in {agent, *room.dead})
                server.kill(0, agent, victim)
                return super().step_wait()

        def env_on_fake_server(*args: Any, **kwargs: Any) -> object:
            envs.append(KillingEnv(*args, transport=server.transport, **kwargs))
            return envs[-1]

        monkeypatch.setattr(model_cli, "SteppedVecEnv", env_on_fake_server)
        monkeypatch.setattr(model_cli, "make_opponent", recording_make_opponent)
        result = runner.invoke(
            app,
            [
                "model",
                "evaluate",
                str(checkpoint),
                "--opponent",
                "rule_based",
                "--num-opponents",
                "2",
                "--seed",
                "3",
                "--episodes",
                "1",
            ],
        )

        assert result.exit_code == 0, result.stdout
        assert "Opponent: rule_based x2\n" in result.stdout
        [env] = envs
        assert len(env.opponents) == 2
        assert seeds == [3, 4]
        table = result.stdout.split("Evaluation Results")[1]
        assert _row(table, "│ Wins  ").split()[-2] == "1"
        assert _row(table, "│ Kills").split()[-2] == "2"
        assert _row(table, "Wins without a Kill").split()[-2] == "0"
        assert _row(table, "Avg Episode Length").split()[-2] == "2.0"

    def test_evaluate_free_for_all_with_mixed_opponents(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A comma-separated --opponent names one opponent per seat."""
        checkpoint = tmp_path / "checkpoint_0.zip"
        PPO("MlpPolicy", DummyVecEnv([FakeGameEnv]), device="cpu").save(checkpoint)
        server = FakeTrainingServer()
        real_env = model_cli.SteppedVecEnv
        envs: list[SteppedVecEnv] = []
        made: list[tuple[OpponentStage, int | None]] = []

        def recording_make_opponent(stage: OpponentStage, seed: int | None) -> Opponent:
            made.append((stage, seed))
            return make_opponent(stage, seed)

        def env_on_fake_server(*args: Any, **kwargs: Any) -> object:
            envs.append(real_env(*args, transport=server.transport, **kwargs))
            return envs[-1]

        monkeypatch.setattr(model_cli, "SteppedVecEnv", env_on_fake_server)
        monkeypatch.setattr(model_cli, "make_opponent", recording_make_opponent)
        result = runner.invoke(
            app,
            [
                "model",
                "evaluate",
                str(checkpoint),
                "--opponent",
                "rule_based, rule_based_varied",
                "--seed",
                "3",
                "--episodes",
                "1",
                "--max-steps",
                "2",
            ],
        )

        assert result.exit_code == 0, result.stdout
        assert "Opponent: rule_based + rule_based_varied\n" in result.stdout
        [env] = envs
        assert len(env.opponents) == 2
        assert made == [("rule_based", 3), ("rule_based_varied", 4)]

    @pytest.mark.parametrize(
        ("opponent", "extra", "message"),
        [
            ("rule_based,rule_based", ["--num-opponents", "3"], "but --num-opponents"),
            ("rule_based,,rule_based", [], "empty name"),
            ("a,b,c,d", [], "at most 3 fit"),
        ],
    )
    def test_evaluate_rejects_a_bad_opponent_list(
        self, opponent: str, extra: list[str], message: str
    ) -> None:
        result = runner.invoke(
            app, ["model", "evaluate", "ppo_gen_000", "--opponent", opponent, *extra]
        )
        assert result.exit_code == 1
        assert message in " ".join(result.stdout.split())

    def test_evaluate_rejects_more_opponents_than_the_observation_holds(self) -> None:
        result = runner.invoke(
            app, ["model", "evaluate", "ppo_gen_000", "--num-opponents", "4"]
        )
        assert result.exit_code == 2

    @pytest.mark.parametrize("source", ["registry", "checkpoint"])
    def test_evaluate_seed_fixes_the_sampled_actions(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str
    ) -> None:
        registry = ModelRegistry(tmp_path / "registry")
        model_id = add_sb3_model(registry, seed=7)
        path = registry.registry_path / registry.get_metadata(model_id).checkpoint_path
        real_env = model_cli.SteppedVecEnv

        def agent_actions(seed: int) -> list[Any]:
            server = FakeTrainingServer()

            def env_on_fake_server(*args: Any, **kwargs: Any) -> object:
                return real_env(*args, transport=server.transport, **kwargs)

            monkeypatch.setattr(model_cli, "SteppedVecEnv", env_on_fake_server)
            result = runner.invoke(
                app,
                [
                    "model",
                    "evaluate",
                    model_id if source == "registry" else str(path),
                    "--registry",
                    str(registry.registry_path),
                    "--episodes",
                    "2",
                    "--max-steps",
                    "10",
                    "--seed",
                    str(seed),
                ],
            )
            assert result.exit_code == 0, result.stdout
            return [
                room.get("actions")
                for body in server.step_requests()
                for room in body["rooms"]
            ]

        assert agent_actions(3) == agent_actions(3) != agent_actions(4)

    @pytest.mark.parametrize("name", ["checkpoints/nope.zip", "nope.zip", "runs/nope"])
    def test_evaluate_missing_checkpoint_fails(self, tmp_path: Path, name: str) -> None:
        """A mistyped path is not reported as a missing model."""
        result = runner.invoke(
            app, ["model", "evaluate", name, "--registry", str(tmp_path / "registry")]
        )
        assert result.exit_code == 1
        assert f"Checkpoint not found: {name}" in " ".join(result.stdout.split())

    def test_evaluate_non_sb3_file_fails(self, tmp_path: Path) -> None:
        legacy = tmp_path / "checkpoint_50000.pt"
        legacy.write_bytes(b"not an archive")
        result = runner.invoke(app, ["model", "evaluate", str(legacy)])
        assert result.exit_code == 1
        assert "predates the SB3 format" in " ".join(result.stdout.split())

    @pytest.mark.parametrize(("observation_size", "action_dims"), OLD_SPACES)
    def test_evaluate_space_mismatch_fails(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        observation_size: int,
        action_dims: list[int],
    ) -> None:
        """AC5.1: an old checkpoint is refused before an environment is built."""
        checkpoint = tmp_path / "checkpoint_100.zip"
        env = FixedSpacesEnv(observation_size, action_dims)
        PPO("MlpPolicy", env, device="cpu").save(checkpoint)
        built: list[object] = []
        monkeypatch.setattr(model_cli, "SteppedVecEnv", built.append)

        result = runner.invoke(app, ["model", "evaluate", str(checkpoint)])

        assert result.exit_code == 1
        output = " ".join(result.stdout.split())
        assert f"observation size {observation_size} (expected" in output
        assert f"action dims {action_dims} (expected" in output
        assert built == []

    def test_evaluate_unknown_opponent_fails(self, mixed_registry: Path) -> None:
        result = runner.invoke(
            app,
            [
                "model",
                "evaluate",
                "ppo_gen_001",
                "--registry",
                str(mixed_registry),
                "--opponent",
                "ppo_gen_042",
            ],
        )
        assert result.exit_code == 1
        output = " ".join(result.stdout.split())
        assert "choose one of stationary, rule_based" in output
        assert "ID of a model in the registry" in output

    def test_evaluate_against_unloadable_model_fails(
        self, mixed_registry: Path
    ) -> None:
        result = runner.invoke(
            app,
            [
                "model",
                "evaluate",
                "ppo_gen_001",
                "--registry",
                str(mixed_registry),
                "--opponent",
                "ppo_gen_000",
            ],
        )
        assert result.exit_code == 1
        output = " ".join(result.stdout.split())
        assert "Failed to load opponent 'ppo_gen_000'" in output
        assert "predates the SB3 format" in output

    def test_evaluate_against_a_registry_model(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The model named by --opponent plays, and draws are left out of the
        decisive win rate."""
        registry = ModelRegistry(tmp_path / "registry")
        for seed in range(2):
            add_sb3_model(registry, seed=seed)
        server = FakeTrainingServer()
        real_env = model_cli.SteppedVecEnv
        envs: list[SteppedVecEnv] = []

        class KillingEnv(real_env):
            def step_wait(self) -> Any:
                # Room 0 wins its only episode; the others reach the limit.
                if len(server.step_requests()) == 2:
                    server.kill_opponent(0)
                return super().step_wait()

        def env_on_fake_server(*args: Any, **kwargs: Any) -> object:
            envs.append(KillingEnv(*args, transport=server.transport, **kwargs))
            return envs[0]

        monkeypatch.setattr(model_cli, "SteppedVecEnv", env_on_fake_server)
        result = runner.invoke(
            app,
            [
                "model",
                "evaluate",
                "ppo_gen_001",
                "--opponent",
                "ppo_gen_000",
                "--registry",
                str(registry.registry_path),
                "--episodes",
                "3",
                "--max-steps",
                "5",
            ],
        )

        assert result.exit_code == 0, result.stdout
        assert "Opponent: ppo_gen_000\n" in result.stdout
        table = result.stdout.split("Evaluation Results")[1]
        assert _row(table, "│ Win Rate  ").split()[-2] == "0.333"
        assert _row(table, "│ Decisive Win Rate  ").split()[-2] == "1.000"
        interval = _row(table, "│ Decisive Win Rate 95% CI").split()
        assert interval[-4:-1] == ["0.207", "to", "1.000"]
        opponent = envs[0].opponent
        assert isinstance(opponent, ModelOpponent)
        assert opponent.model_id(0) == "ppo_gen_000"

    def test_evaluate_prints_how_episodes_were_decided(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """AC2.4 of #280: wins and losses by cause, trades, and what the agent did."""
        registry = ModelRegistry(tmp_path / "registry")
        add_sb3_model(registry)
        server = FakeTrainingServer()
        real_env = model_cli.SteppedVecEnv

        class DecidingEnv(real_env):
            """Rooms 0 to 2 win, the first with an arrow; room 3 loses in a trade."""

            def step_wait(self) -> Any:
                for room in range(3):
                    server.kill_opponent(room, stomp=room > 0)
                server.kill_agent(3, stomp=True)
                server.kill_opponent(3)
                server.count_agent_action(0, "arrowsShot")
                for _ in range(2):
                    server.count_agent_action(1, "dashes")
                    server.count_agent_action(2, "dashes")
                return super().step_wait()

        def env_on_fake_server(*args: Any, **kwargs: Any) -> object:
            return DecidingEnv(*args, transport=server.transport, **kwargs)

        monkeypatch.setattr(model_cli, "SteppedVecEnv", env_on_fake_server)
        result = runner.invoke(
            app,
            [
                "model",
                "evaluate",
                "ppo_gen_000",
                "--registry",
                str(registry.registry_path),
                "--episodes",
                "4",
            ],
        )

        assert result.exit_code == 0, result.stdout
        table = result.stdout.split("Evaluation Results")[1]
        expected = {
            "Wins by Arrow": "1",
            "Wins by Stomp": "2",
            "Losses by Arrow": "0",
            "Losses by Stomp": "1",
            "Trades": "1",
            "Avg Shots": "0.25",
            "Avg Catches": "0.00",
            "Avg Dashes": "1.00",
        }
        for name, value in expected.items():
            assert _row(table, f"│ {name}").split()[-2] == value, name

    def test_evaluate_takes_room_settings_and_counts_other(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """#423: --config's room settings create the rooms, and a loss nobody was
        credited with counts as other, beside each cause's share."""
        registry = ModelRegistry(tmp_path / "registry")
        add_sb3_model(registry)
        config = tmp_path / "training.yaml"
        config.write_text(
            "game_config:\n"
            "  room_name: T\n"
            "  map_types: [foundry, default]\n"
            "  item_drops: true\n"
            "  sudden_death: true\n",
            encoding="utf-8",
        )
        server = FakeTrainingServer()
        real_env = model_cli.SteppedVecEnv

        class HazardEnv(real_env):
            """Room 0 dies in the lava, room 1 to an arrow, rooms 2 and 3 win."""

            def step_wait(self) -> Any:
                server.kill_agent_by_hazard(0)
                server.kill_agent(1)
                server.kill_opponent(2)
                server.kill_opponent(3)
                return super().step_wait()

        def env_on_fake_server(*args: Any, **kwargs: Any) -> object:
            return HazardEnv(*args, transport=server.transport, **kwargs)

        monkeypatch.setattr(model_cli, "SteppedVecEnv", env_on_fake_server)
        result = runner.invoke(
            app,
            [
                "model",
                "evaluate",
                "ppo_gen_000",
                "--registry",
                str(registry.registry_path),
                "--episodes",
                "4",
                "--config",
                str(config),
            ],
        )

        assert result.exit_code == 0, result.stdout
        output = " ".join(result.stdout.split())
        assert "Room settings: maps foundry, default; item drops (every kind); " in (
            output
        )
        creates = [body for path, body in server.requests if path == "/api/createGame"]
        assert [body["mapType"] for body in creates] == ["foundry", "default"] * 2
        assert all(body["itemDrops"] and body["suddenDeath"] for body in creates)
        table = result.stdout.split("Evaluation Results")[1]
        assert _row(table, "│ Losses by Other").split()[-2] == "1"
        assert _row(table, "│ Losses by Arrow").split()[-2] == "1"
        shares = " ".join(_row(table, "│ Cause Shares").split())
        assert "arrow 75.0%, stomp 0.0%, other 25.0%" in shares

    def test_evaluate_with_a_bad_config_fails(self, tmp_path: Path) -> None:
        config = tmp_path / "training.yaml"
        config.write_text(
            "game_config:\n  room_name: T\n  lava_delay_sec: 5\n", encoding="utf-8"
        )
        result = runner.invoke(
            app, ["model", "evaluate", "ppo_gen_000", "--config", str(config)]
        )
        assert result.exit_code == 1
        output = " ".join(result.stdout.split())
        assert "lava_delay_sec needs sudden_death" in output

    def test_evaluate_native_model_fails(self, mixed_registry: Path) -> None:
        result = runner.invoke(
            app,
            ["model", "evaluate", "ppo_gen_000", "--registry", str(mixed_registry)],
        )
        assert result.exit_code == 1
        output = " ".join(result.stdout.split())
        assert "predates the SB3 format" in output


class TestEvaluateCommand:
    """`bot model evaluate` plays each model at its decision interval."""

    @staticmethod
    def _record_envs(
        monkeypatch: pytest.MonkeyPatch, server: FakeTrainingServer | None = None
    ) -> list[SteppedVecEnv]:
        server = server or FakeTrainingServer()
        real_env = model_cli.SteppedVecEnv
        envs: list[SteppedVecEnv] = []

        def env_on_fake_server(*args: Any, **kwargs: Any) -> object:
            envs.append(real_env(*args, transport=server.transport, **kwargs))
            return envs[-1]

        monkeypatch.setattr(model_cli, "SteppedVecEnv", env_on_fake_server)
        return envs

    @staticmethod
    def _evaluate(target: str, registry: Path, *options: str) -> Result:
        return runner.invoke(
            app,
            [
                "model",
                "evaluate",
                target,
                "--registry",
                str(registry),
                "--episodes",
                "2",
                "--max-steps",
                "3",
                *options,
            ],
        )

    def test_decision_steps_from_model(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """AC2.5: a 12-tick model plays 3 decision steps at --ticks-per-step 4 and
        is refused at 8; a checkpoint plays at --decision-steps, default 1."""
        registry = ModelRegistry(tmp_path / "registry")
        model_id = add_sb3_model(registry, decision_ticks=12)
        envs = self._record_envs(monkeypatch)

        result = self._evaluate(
            model_id, registry.registry_path, "--ticks-per-step", "4"
        )
        assert result.exit_code == 0, result.stdout
        assert "Decision interval: 240 ms (3 x 4 ticks)" in result.stdout
        assert [(e.ticks_per_step, e.decision_steps) for e in envs] == [(4, 3)]

        result = self._evaluate(
            model_id, registry.registry_path, "--ticks-per-step", "8"
        )
        assert result.exit_code == 1
        output = " ".join(result.stdout.split())
        assert f"Model '{model_id}' decides every 12 ticks" in output
        assert "not a multiple of the rooms' 8 ticks per step" in output
        assert len(envs) == 1

        checkpoint = tmp_path / "checkpoint_0.zip"
        PPO("MlpPolicy", DummyVecEnv([FakeGameEnv]), device="cpu").save(checkpoint)
        result = self._evaluate(str(checkpoint), registry.registry_path)
        assert result.exit_code == 0, result.stdout
        assert "Decision interval: 80 ms (1 x 4 ticks)" in result.stdout
        result = self._evaluate(
            str(checkpoint), registry.registry_path, "--decision-steps", "3"
        )
        assert result.exit_code == 0, result.stdout
        assert "Decision interval: 240 ms (3 x 4 ticks)" in result.stdout
        assert [e.decision_steps for e in envs[1:]] == [1, 3]

    def test_decision_steps_refused_for_a_registry_model(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        registry = ModelRegistry(tmp_path / "registry")
        model_id = add_sb3_model(registry)
        envs = self._record_envs(monkeypatch)
        result = self._evaluate(
            model_id, registry.registry_path, "--decision-steps", "2"
        )
        assert result.exit_code == 1
        assert "--decision-steps is for a checkpoint path" in " ".join(
            result.stdout.split()
        )
        assert envs == []

    def test_checkpoint_decision_past_one_second_refused(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        checkpoint = tmp_path / "checkpoint_0.zip"
        PPO("MlpPolicy", DummyVecEnv([FakeGameEnv]), device="cpu").save(checkpoint)
        envs = self._record_envs(monkeypatch)
        result = self._evaluate(
            str(checkpoint), tmp_path / "registry", "--decision-steps", "13"
        )
        assert result.exit_code == 1
        assert "every 52 ticks" in " ".join(result.stdout.split())
        assert envs == []

    def test_opponent_model_interval_must_fit_the_step(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An --opponent model whose interval the step does not divide is refused,
        naming the model and both values; one that fits plays at its own."""
        registry = ModelRegistry(tmp_path / "registry")
        learner = add_sb3_model(registry)
        six = add_sb3_model(registry, decision_ticks=6)
        twelve = add_sb3_model(registry, decision_ticks=12)
        server = FakeTrainingServer()
        self._record_envs(monkeypatch, server)
        result = self._evaluate(learner, registry.registry_path, "--opponent", six)
        assert result.exit_code == 1
        output = " ".join(result.stdout.split())
        assert f"'{six}' decides every 6 ticks" in output
        assert "4 ticks per step" in output

        result = self._evaluate(learner, registry.registry_path, "--opponent", twelve)
        assert result.exit_code == 0, result.stdout
        # Two rooms of one 3-step episode each: the 12-tick model decides on the
        # first server step only, and sends nothing on the other two.
        for room in server.rooms:
            received = room.received_actions
            assert len(received) == 3
            assert all(room.opponent_id not in actions for actions in received[1:])
        assert any(
            room.opponent_id in room.received_actions[0] for room in server.rooms
        )


@pytest.mark.usefixtures("wide_console")
class TestModelGate:
    """`bot model gate` prints every cell and exits by its result (#426)."""

    GATE = (
        "episodes: {rule_based: 2, rule_based_main: 2, previous: 2, older: 2, "
        "crowd: 2, mixed_crowd: 2}\n"
        "scenarios: {maps: [default]}\n"
        "num_envs: 1\n"
        "max_episode_steps: 3\n"
    )

    @staticmethod
    def _fake_server(
        monkeypatch: pytest.MonkeyPatch,
        *,
        killing: bool,
        server: FakeTrainingServer | None = None,
    ) -> list[SteppedVecEnv]:
        """Every env on one fake server; with killing, the agent kills one live
        opponent in every step, so each 1v1 episode is a win."""
        server = server or FakeTrainingServer()
        real_env = model_cli.SteppedVecEnv
        envs: list[SteppedVecEnv] = []

        class KillingEnv(real_env):
            def step_wait(self) -> Any:
                agent = self.agent_id(0)
                index = server.room_index(self._rooms[0].room_id)
                room = server.rooms[index]
                victim = next(p for p in room.kills if p not in {agent, *room.dead})
                server.kill(index, agent, victim)
                return super().step_wait()

        def env_on_fake_server(*args: Any, **kwargs: Any) -> object:
            kind = KillingEnv if killing else real_env
            envs.append(kind(*args, transport=server.transport, **kwargs))
            return envs[-1]

        monkeypatch.setattr(model_cli, "SteppedVecEnv", env_on_fake_server)
        return envs

    @staticmethod
    def _gate(registry: ModelRegistry, model_id: str, *options: str) -> Result:
        return runner.invoke(
            app,
            [
                "model",
                "gate",
                model_id,
                "--registry",
                str(registry.registry_path),
                "--server",
                "http://fake",
                *options,
            ],
        )

    def test_passing_gate_prints_every_cell_and_exits_0(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        registry = ModelRegistry(tmp_path / "registry")
        previous = add_sb3_model(registry)
        gated = add_sb3_model(registry)
        config = tmp_path / "gate.yaml"
        config.write_text(
            self.GATE + "thresholds: {rule_based: 0, previous: 0, crowd: 0, "
            "per_map: 0, per_switch: 0}\n"
        )
        envs = self._fake_server(monkeypatch, killing=True)
        report = tmp_path / "out" / "gate.json"

        result = self._gate(
            registry,
            gated,
            "--previous",
            previous,
            "--config",
            str(config),
            "--report",
            str(report),
        )

        assert result.exit_code == 0, result.stdout
        assert f"Gate passed: {gated}" in result.stdout
        names = ["rule-based", "previous", "crowd", "map default"]
        for name in names:
            assert f"│ {name} " in result.stdout, name
        assert "item_drops on" in result.stdout
        written = json.loads(report.read_text())
        assert written["result"] == "pass"
        assert written["model_id"] == gated
        assert written["previous"] == [previous]
        assert [c["name"] for c in written["cells"][:4]] == names
        assert len(written["cells"]) == 4 + 10
        assert written["not_run"] == []
        # No room is left open, and the gate registered nothing.
        assert all(env._created_rooms == [] for env in envs)
        assert [m.model_id for m in registry.list_models()] == [previous, gated]

    def test_failing_gate_lists_cells_not_run_and_exits_1(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Every episode is a draw at the step limit, so the first cell has no
        decisive episode and fails."""
        registry = ModelRegistry(tmp_path / "registry")
        gated = add_sb3_model(registry)
        config = tmp_path / "gate.yaml"
        config.write_text(self.GATE)
        self._fake_server(monkeypatch, killing=False)
        report = tmp_path / "gate.json"

        result = self._gate(
            registry, gated, "--config", str(config), "--report", str(report)
        )

        assert result.exit_code == 1, result.stdout
        assert "Previous champions: none (champion 0)" in result.stdout
        assert f"Gate failed: {gated}, at the rule-based cell" in result.stdout
        assert "not run" in _row(result.stdout, "│ crowd")
        written = json.loads(report.read_text())
        assert written["result"] == "fail"
        assert [c["result"] for c in written["cells"]] == ["fail"]
        assert written["cells"][0]["draws"] == 2
        assert [c["name"] for c in written["not_run"]][:2] == ["crowd", "map default"]

    def test_team_cells_name_the_teammate(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The 2v2 rows, played and not run, show the gated model's teammate as
        itself; a free-for-all against the same pair shows none."""
        registry = ModelRegistry(tmp_path / "registry")
        old, new, gated = (add_sb3_model(registry) for _ in range(3))
        config = tmp_path / "gate.yaml"
        # No lower bound reaches 1, so the first 2v2 cell fails.
        config.write_text(
            self.GATE + "thresholds: {rule_based: 0}\n"
            "combinations: {generations: 2, targets: [[0, 0], [0, 0]], "
            "team_targets: [1, 1], episodes: 2}\n"
        )
        self._fake_server(monkeypatch, killing=True)

        result = self._gate(
            registry, gated, "--previous", f"{new},{old}", "--config", str(config)
        )

        assert result.exit_code == 1, result.stdout
        played = _row(result.stdout, "│ 2v2: g-1 g-1 ")
        assert f"{new} x2 with itself" in played
        assert "fail" in played
        not_run = _row(result.stdout, "│ 2v2: g-1 g-2 ")
        assert f"{new} + {old} with itself" in not_run
        assert "not run" in not_run
        free_for_all = _row(result.stdout, "│ vs 2: g-1 g-1 ")
        assert f"{new} x2" in free_for_all
        assert "with itself" not in free_for_all

    def test_errors_exit_2(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        registry = ModelRegistry(tmp_path / "registry")
        gated = add_sb3_model(registry)
        six = add_sb3_model(registry, decision_ticks=6)
        config = tmp_path / "gate.yaml"
        config.write_text(self.GATE)
        envs = self._fake_server(monkeypatch, killing=False)

        bad = tmp_path / "bad.yaml"
        bad.write_text("thresholds: {previous: 2}\n")
        result = self._gate(registry, gated, "--config", str(bad))
        assert result.exit_code == 2
        assert "thresholds.previous" in result.stdout

        result = self._gate(registry, "ppo_gen_099", "--config", str(config))
        assert result.exit_code == 2
        assert "ppo_gen_099" in result.stdout

        result = self._gate(registry, gated, "--previous", six, "--config", str(config))
        assert result.exit_code == 2
        output = " ".join(result.stdout.split())
        assert f"'{six}' decides every 6 ticks" in output
        assert "4 ticks per step" in output

        result = self._gate(
            registry, gated, "--previous", "a,b,c,d", "--config", str(config)
        )
        assert result.exit_code == 2
        assert "at most 3" in result.stdout
        # No error came after a room was created.
        assert all(env._created_rooms == [] for env in envs)
        assert all(not env._rooms for env in envs)


@pytest.mark.usefixtures("wide_console")
class TestModelGateErrors:
    """`bot model gate` exits 2 when the server or the report fails (#426)."""

    def test_unreadable_server_exits_2(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        registry = ModelRegistry(tmp_path / "registry")
        gated = add_sb3_model(registry)
        config = tmp_path / "gate.yaml"
        config.write_text(TestModelGate.GATE)
        server = FakeTrainingServer()
        server.maps_status = 500
        envs = TestModelGate._fake_server(monkeypatch, killing=False, server=server)

        result = TestModelGate._gate(registry, gated, "--config", str(config))

        assert result.exit_code == 2, result.stdout
        assert "Cannot set up the gate" in result.stdout
        assert "/api/maps failed with HTTP 500" in " ".join(result.stdout.split())
        assert all(not env._rooms for env in envs)

    def test_unwritable_report_exits_2(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        registry = ModelRegistry(tmp_path / "registry")
        gated = add_sb3_model(registry)
        config = tmp_path / "gate.yaml"
        config.write_text(TestModelGate.GATE)
        TestModelGate._fake_server(monkeypatch, killing=False)
        blocker = tmp_path / "a-file"
        blocker.write_text("")

        result = TestModelGate._gate(
            registry,
            gated,
            "--config",
            str(config),
            "--report",
            str(blocker / "gate.json"),
        )

        assert result.exit_code == 2, result.stdout
        assert "Cannot write the report" in result.stdout


class TestModelCopy:
    """`bot model copy` between two registries."""

    @staticmethod
    def _copy(model_id: str, source: Path, target: Path) -> Result:
        return runner.invoke(
            app,
            [
                "model",
                "copy",
                model_id,
                "--registry",
                str(source),
                "--to",
                str(target),
            ],
        )

    def test_copy_keeps_the_metadata_and_the_other_models(self, tmp_path: Path) -> None:
        """AC2.5: the copy's metadata is the original's, and it loads."""
        source = ModelRegistry(tmp_path / "source")
        target = ModelRegistry(tmp_path / "target")
        kept = add_sb3_model(target)
        kept_metadata = target.get_metadata(kept)
        add_sb3_model(source)
        model_id = add_sb3_model(source, seed=1, total_timesteps=2048)

        result = self._copy(model_id, source.registry_path, target.registry_path)

        assert result.exit_code == 0, result.output
        original, metadata = source.get_sb3_model(model_id, device="cpu")
        copy, copied_metadata = target.get_sb3_model(model_id, device="cpu")
        assert copied_metadata == metadata
        assert target.list_models() == [kept_metadata, metadata]
        target.get_sb3_model(kept, device="cpu")
        for name, weights in original.policy.state_dict().items():
            assert torch.equal(copy.policy.state_dict()[name], weights)

    def test_copy_replaces_no_model(self, tmp_path: Path) -> None:
        source = ModelRegistry(tmp_path / "source")
        target = ModelRegistry(tmp_path / "target")
        model_id = add_sb3_model(source)
        assert add_sb3_model(target, seed=1) == model_id
        before = target.get_metadata(model_id)

        result = self._copy(model_id, source.registry_path, target.registry_path)

        assert result.exit_code == 1
        assert "already exists" in result.output
        assert target.get_metadata(model_id) == before

    def test_copy_of_an_unknown_model(self, tmp_path: Path) -> None:
        result = self._copy("ppo_gen_007", tmp_path / "source", tmp_path / "target")
        assert result.exit_code == 1
        assert "not found" in result.output

    def test_copy_of_a_model_without_its_file(self, tmp_path: Path) -> None:
        source = ModelRegistry(tmp_path / "source")
        target = ModelRegistry(tmp_path / "target")
        model_id = add_sb3_model(source)
        (source.registry_path / "models" / model_id / "model.zip").unlink()

        result = self._copy(model_id, source.registry_path, target.registry_path)

        assert result.exit_code == 1
        assert "is missing" in result.output
        assert target.list_models() == []
        assert list(target.registry_path.glob("models/*")) == []

    @pytest.mark.parametrize(
        "update",
        [
            {"checkpoint_path": "models/../../outside/model.zip"},
            {"model_id": "../../outside"},
        ],
    )
    def test_copy_stays_in_the_target(
        self, tmp_path: Path, update: dict[str, str]
    ) -> None:
        source = ModelRegistry(tmp_path / "source")
        target = ModelRegistry(tmp_path / "target")
        model_id = add_sb3_model(source)
        metadata = source.get_metadata(model_id).model_copy(update=update)
        metadata_path = source.registry_path / "models" / model_id / "metadata.json"
        metadata_path.write_text(metadata.model_dump_json(), encoding="utf-8")
        # The file is there, so only the check of the path refuses it
        (tmp_path / "outside").mkdir()
        (tmp_path / "outside" / "model.zip").touch()

        result = self._copy(model_id, source.registry_path, target.registry_path)

        assert result.exit_code == 1
        assert "The metadata of model" in result.output
        assert list(target.registry_path.glob("models/*")) == []

    @pytest.mark.parametrize(
        ("owner", "function"),
        [(shutil, "copyfile"), (StorageBackend, "save_metadata")],
    )
    def test_failed_copy_leaves_nothing(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        owner: object,
        function: str,
    ) -> None:
        source = ModelRegistry(tmp_path / "source")
        target = ModelRegistry(tmp_path / "target")
        model_id = add_sb3_model(source)

        def fail(*_: object) -> None:
            raise OSError("disk full")

        monkeypatch.setattr(owner, function, fail)
        result = self._copy(model_id, source.registry_path, target.registry_path)

        assert result.exit_code == 1
        assert "disk full" in result.output
        assert target.list_models() == []
        assert list(target.registry_path.glob("models/*")) == []
