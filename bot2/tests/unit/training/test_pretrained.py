"""The committed models and the config that trains on from it."""

import hashlib
from pathlib import Path

import pytest
import torch
import yaml
from gymnasium.spaces import MultiDiscrete

from bot.controls import CONTROL_DIMS
from bot.observation.egocentric import EgocentricObservationConfig
from bot.training.orchestrator_config import OrchestratorConfig
from bot.training.registry.model_registry import ModelRegistry

BOT2_DIR = Path(__file__).parents[3]


PRETRAINED = ModelRegistry(BOT2_DIR / "pretrained")

INDEXED_IDS = yaml.safe_load(
    (BOT2_DIR / "pretrained" / "index.yaml").read_text(encoding="utf-8")
)["models"]
"""The index's own IDs: listing would leave out one with no metadata file."""

MILESTONE_ID = "ppo_gen_013"
"""The model of issue #389's lineup run, which beat ppo_gen_003."""
EARLIER_IDS = ("ppo_gen_000", "ppo_gen_001", "ppo_gen_002", "ppo_gen_003")
"""The models the registry held before the milestone model joined it."""


class TestPretrainedModels:
    """The committed models load with the current spaces and the config.

    Only the observation's size and the controls' dimensions are compared, not
    what the features mean.
    """

    @pytest.mark.parametrize("model_id", INDEXED_IDS)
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


class TestMilestoneModel:
    """The milestone model loads, and its metadata names the committed spec."""

    def test_loads_with_the_current_spaces(self) -> None:
        architecture = PRETRAINED.get_metadata(MILESTONE_ID).architecture
        assert architecture.observation_size == EgocentricObservationConfig().total_size
        assert architecture.action_dims == list(CONTROL_DIMS)

        model, _ = PRETRAINED.get_sb3_model(MILESTONE_ID, device="cpu")

        assert model.observation_space.shape == (architecture.observation_size,)
        assert isinstance(model.action_space, MultiDiscrete)
        assert list(model.action_space.nvec) == list(CONTROL_DIMS)

    def test_spec_sha256_matches_the_committed_spec(self) -> None:
        spec = PRETRAINED.get_metadata(MILESTONE_ID).hyperparameters["lineup_spec"]
        spec_file = BOT2_DIR / "config" / "lineups" / f"{MILESTONE_ID}.yaml"

        assert hashlib.sha256(spec_file.read_bytes()).hexdigest() == spec["sha256"]

    def test_registry_keeps_every_earlier_model(self) -> None:
        model_ids = {m.model_id for m in PRETRAINED.list_models()}

        assert {*EARLIER_IDS, MILESTONE_ID} <= model_ids
