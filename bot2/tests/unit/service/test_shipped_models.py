"""The models that the Bot Service's image contains."""

import sys
from pathlib import Path

import pytest
import yaml

from bot.service.bot_manager import BotManager
from bot.service.difficulties import (
    BUILT_IN_DIFFICULTY_MAP,
    DIFFICULTY_MAP_FILE,
    NeuralNetworkEntry,
    load_difficulty_map,
)
from bot.training.policy_rollout import wilson_interval
from bot.training.registry import ModelRegistry
from tests.unit.fixed_spaces_env import GAME_OBSERVATION_SIZE, FixedSpacesEnv
from tests.unit.registry_models import add_sb3_model

SHIPPED_MODELS = Path(__file__).parents[3] / "models"


def _unusable_models(path: Path) -> set[str]:
    """The models of a registry that the Bot Service leaves out."""
    registry = ModelRegistry(path)
    manager = BotManager(registry=registry, http_url="", ws_url="")
    # A model that is in only one of the index and the directories is incomplete.
    # The index's own IDs too: listing leaves out one with no metadata file.
    index = yaml.safe_load((path / "index.yaml").read_text(encoding="utf-8"))
    models = set(index["models"])
    models |= {model.model_id for model in registry.list_models()}
    models |= {directory.name for directory in path.glob("models/*")}
    return models - {model.model_id for model in manager.list_models()}


class TestShippedModels:
    """Every model in bot2/models/ loads and fits the live game.

    Only the observation's size and the controls' dimensions are compared, not what
    the features mean.
    """

    def test_every_shipped_model_is_usable(self) -> None:
        assert (SHIPPED_MODELS / "index.yaml").is_file()
        assert _unusable_models(SHIPPED_MODELS) == set()

    def test_shipped_models_load_without_the_training_code(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The Bot Service's image has no training dependencies, such as
        tensorboard, so a model whose checkpoint pickled the lineup trainer's
        learning-rate schedule must still load there."""
        for module in ("bot.training.lineups.trainer", "bot.training.lineups.spec"):
            monkeypatch.setitem(sys.modules, module, None)
        registry = ModelRegistry(SHIPPED_MODELS)
        manager = BotManager(registry=registry, http_url="", ws_url="")
        assert len(manager.list_models()) == 3

    def test_each_difficulty_plays_its_shipped_model(self) -> None:
        """AC2: the shipped difficulty map has easy, medium and hard each play a
        shipped model that the Bot Service loads, tagged with that difficulty."""
        registry = ModelRegistry(SHIPPED_MODELS)
        manager = BotManager(registry=registry, http_url="", ws_url="")
        loaded = {model.model_id: model for model in manager.list_models()}
        difficulty_map = load_difficulty_map(
            SHIPPED_MODELS / DIFFICULTY_MAP_FILE, loaded
        )

        played = {}
        for difficulty, entry in difficulty_map.entries().items():
            assert isinstance(entry, NeuralNetworkEntry), difficulty
            assert loaded[entry.model_id].difficulty == difficulty
            played[difficulty] = entry.model_id
        assert sorted(played.values()) == sorted(loaded)

    def test_each_beats_the_rule_based_bot_and_the_easier_ones(self) -> None:
        """#513: by the 95% Wilson interval of the decisive win rates its gate recorded,
        each difficulty's model beats the rule-based bot, and every easier model, both
        in one life and, against the rule-based bot and the next easier one, first to 5
        kills."""
        registry = ModelRegistry(SHIPPED_MODELS)
        manager = BotManager(registry=registry, http_url="", ws_url="")
        loaded = {model.model_id: model for model in manager.list_models()}
        entries = load_difficulty_map(
            SHIPPED_MODELS / DIFFICULTY_MAP_FILE, loaded
        ).entries()

        def lower_bound(model_id: str, opponent: str, kill_target: int | None) -> float:
            """The bound in the model's recorded 1v1 matches against an opponent."""
            [played] = [
                e
                for e in loaded[model_id].evaluations
                if (e.opponent, e.num_opponents, e.kill_target)
                == (opponent, 1, kill_target)
            ]
            assert played.episodes >= 400, (model_id, opponent)
            return wilson_interval(played.wins, played.wins + played.losses)[0]

        easier: list[str] = []
        for difficulty in ("easy", "medium", "hard"):
            entry = entries[difficulty]
            assert isinstance(entry, NeuralNetworkEntry), difficulty
            model_id = entry.model_id
            assert lower_bound(model_id, "rule_based", None) > 0.8, difficulty
            assert lower_bound(model_id, "rule_based", 5) > 0.5, difficulty
            for other in easier:
                assert lower_bound(model_id, other, None) > 0.5, (difficulty, other)
            if easier:
                assert lower_bound(model_id, easier[-1], 5) > 0.5, difficulty
            easier.append(model_id)

    def test_model_of_the_old_observation_is_unusable(self, tmp_path: Path) -> None:
        """AC2.1 of #422: a model built for an observation of 282 values is left
        out."""
        registry = ModelRegistry(tmp_path)
        usable = add_sb3_model(registry)
        old = add_sb3_model(registry, env=FixedSpacesEnv(observation_size=282))
        assert _unusable_models(tmp_path) == {old}
        manager = BotManager(registry=registry, http_url="", ws_url="")
        assert [model.model_id for model in manager.list_models()] == [usable]

    def test_unusable_model_is_found(self, tmp_path: Path) -> None:
        registry = ModelRegistry(tmp_path)
        add_sb3_model(registry)
        other_size = FixedSpacesEnv(observation_size=GAME_OBSERVATION_SIZE + 1)
        unusable = add_sb3_model(registry, env=other_size)
        (tmp_path / "models" / "not_in_the_index").mkdir()
        index_path = tmp_path / "index.yaml"
        index_path.write_text(
            index_path.read_text(encoding="utf-8") + "- no_directory\n",
            encoding="utf-8",
        )
        assert _unusable_models(tmp_path) == {
            unusable,
            "not_in_the_index",
            "no_directory",
        }


class TestShippedDifficultyMap:
    """AC1.5 of #489: the difficulty map next to the models, and the built-in one."""

    def test_shipped_map_is_valid_for_the_shipped_models(self) -> None:
        path = SHIPPED_MODELS / "difficulties.yaml"
        # Without the file the manager would use the built-in map
        assert path.is_file()
        BotManager(
            registry=ModelRegistry(SHIPPED_MODELS),
            http_url="",
            ws_url="",
            difficulty_map_path=path,
        )

    def test_built_in_map_is_rule_based(self) -> None:
        entries = BUILT_IN_DIFFICULTY_MAP.entries()
        assert {name: entry.bot_type for name, entry in entries.items()} == {
            "easy": "rule_based",
            "medium": "rule_based",
            "hard": "rule_based",
        }
