"""The models that the Bot Service's image contains."""

from pathlib import Path

from bot.service.bot_manager import BotManager
from bot.training.registry import ModelRegistry
from tests.unit.fixed_spaces_env import GAME_OBSERVATION_SIZE, FixedSpacesEnv
from tests.unit.registry_models import add_sb3_model

SHIPPED_MODELS = Path(__file__).parents[3] / "models"


def _unusable_models(path: Path) -> set[str]:
    """The models of a registry that the Bot Service leaves out."""
    registry = ModelRegistry(path)
    manager = BotManager(registry=registry, http_url="", ws_url="")
    # A model that is in only one of the index and the directories is incomplete
    models = {model.model_id for model in registry.list_models()}
    models |= {directory.name for directory in path.glob("models/*")}
    return models - {model.model_id for model in manager.list_models()}


class TestShippedModels:
    """AC2.4: every model in bot2/models/ loads and fits the live game.

    Only the observation's size and the controls' dimensions are compared, not what
    the features mean.
    """

    def test_every_shipped_model_is_usable(self) -> None:
        assert (SHIPPED_MODELS / "index.json").is_file()
        assert _unusable_models(SHIPPED_MODELS) == set()

    def test_unusable_model_is_found(self, tmp_path: Path) -> None:
        registry = ModelRegistry(tmp_path)
        add_sb3_model(registry)
        other_size = FixedSpacesEnv(observation_size=GAME_OBSERVATION_SIZE + 1)
        unusable = add_sb3_model(registry, env=other_size)
        (tmp_path / "models" / "not_in_the_index").mkdir()
        assert _unusable_models(tmp_path) == {unusable, "not_in_the_index"}
