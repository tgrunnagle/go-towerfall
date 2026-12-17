"""The committed models and the config that trains on from it."""

from pathlib import Path

import pytest
import torch

from bot.training.orchestrator_config import OrchestratorConfig
from bot.training.registry.model_registry import ModelRegistry

BOT2_DIR = Path(__file__).parents[3]


PRETRAINED = ModelRegistry(BOT2_DIR / "pretrained")


class TestPretrainedModels:
    """The committed models load with the current spaces and the config.

    Only the observation's size and the controls' dimensions are compared, not
    what the features mean.
    """

    @pytest.mark.parametrize("model_id", [m.model_id for m in PRETRAINED.list_models()])
    def test_model_loads_with_the_current_spaces(self, model_id: str) -> None:
        PRETRAINED.get_sb3_model(model_id, device="cpu")

    def test_config_network_matches_the_model(self) -> None:
        config = OrchestratorConfig.from_yaml(
            BOT2_DIR / "config" / "from_pretrained.yaml"
        )
        assert config.init_model_id is not None
        network = config.ppo_config.network

        model, _ = PRETRAINED.get_sb3_model(config.init_model_id, device="cpu")

        sizes = list(network.hidden_sizes)
        assert model.policy.net_arch == {"pi": sizes, "vf": sizes}
        assert network.activation == "tanh"
        assert model.policy.activation_fn is torch.nn.Tanh
