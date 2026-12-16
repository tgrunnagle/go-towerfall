"""The committed model and the config that trains on from it."""

from pathlib import Path

import torch

from bot.training.orchestrator_config import OrchestratorConfig
from bot.training.registry.model_registry import ModelRegistry

BOT2_DIR = Path(__file__).parents[3]


class TestPretrainedModel:
    """A change to the observation, the controls or the config must not leave
    the committed model unusable unnoticed. If the spaces change on purpose,
    replace the model with a retrained one or remove it with its config."""

    def test_config_network_matches_the_model(self) -> None:
        config = OrchestratorConfig.from_yaml(
            BOT2_DIR / "config" / "from_pretrained.yaml"
        )
        assert config.init_model_id is not None
        network = config.ppo_config.network

        # Loading checks the model's spaces against the current code's.
        model, _ = ModelRegistry(BOT2_DIR / "pretrained").get_sb3_model(
            config.init_model_id, device="cpu"
        )

        sizes = list(network.hidden_sizes)
        assert model.policy.net_arch == {"pi": sizes, "vf": sizes}
        assert network.activation == "tanh"
        assert model.policy.activation_fn is torch.nn.Tanh
