"""The models that the Bot Service's image contains."""

from pathlib import Path

import yaml

from bot.service.bot_manager import BotManager
from bot.service.difficulties import BUILT_IN_DIFFICULTY_MAP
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

    def test_no_model_is_shipped(self) -> None:
        """AC2.1 of #422: no model ships, so the Bot Service lists none and offers
        rule-based bots only."""
        registry = ModelRegistry(SHIPPED_MODELS)
        manager = BotManager(registry=registry, http_url="", ws_url="")
        assert manager.list_models() == []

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
