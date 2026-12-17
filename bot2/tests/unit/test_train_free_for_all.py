"""Unit tests for scripts/train_free_for_all.py, which made ppo_gen_002.

Tests cover:
- The numpy copy of a policy: its logits, and the distribution it samples
- Who plays each seat
- The phases' rooms, against what ppo_gen_002's metadata records
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from stable_baselines3 import PPO

from bot.controls import CONTROL_DIMS
from bot.gym.opponents import VariedRuleBasedOpponent
from bot.observation.egocentric import EgocentricObservationBuilder

_BOT2 = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "train_free_for_all", _BOT2 / "scripts" / "train_free_for_all.py"
)
assert _spec is not None and _spec.loader is not None
script = importlib.util.module_from_spec(_spec)
# Its dataclass looks its own module up.
sys.modules[_spec.name] = script
_spec.loader.exec_module(script)


@pytest.fixture(scope="module")
def model() -> PPO:
    path = _BOT2 / "pretrained" / "models" / "ppo_gen_001" / "model.zip"
    return PPO.load(path, device="cpu")


@pytest.fixture
def observations() -> np.ndarray:
    shape = EgocentricObservationBuilder().observation_space().shape
    assert shape is not None
    rng = np.random.default_rng(0)
    return rng.uniform(-1, 1, (8, *shape)).astype(np.float32)


class TestNumpyPolicy:
    def test_matches_the_model(
        self, tmp_path: Path, model: PPO, observations: np.ndarray
    ) -> None:
        path = tmp_path / "policy.npz"
        script.export_policy(model, path)
        policy = script.NumpyPolicy(path, CONTROL_DIMS, seed=0)

        with torch.no_grad():
            distribution = model.policy.get_distribution(torch.as_tensor(observations))
        expected = [
            part.probs.numpy()  # ty: ignore[missing-attribute]
            for part in distribution.distribution  # ty: ignore[not-iterable]
        ]
        logits = np.split(
            policy.logits(observations), np.cumsum(CONTROL_DIMS)[:-1], axis=1
        )
        for part, probabilities in zip(logits, expected, strict=True):
            ours = np.exp(part) / np.exp(part).sum(axis=1, keepdims=True)
            np.testing.assert_allclose(ours, probabilities, atol=1e-4)

        # The same observation many times: the samples follow the distribution.
        samples, _ = policy.predict(np.repeat(observations[:1], 20_000, axis=0))
        for component, probabilities in enumerate(expected):
            counts = np.bincount(
                samples[:, component], minlength=CONTROL_DIMS[component]
            )
            np.testing.assert_allclose(counts / 20_000, probabilities[0], atol=0.02)

        greedy, _ = policy.predict(observations, deterministic=True)
        np.testing.assert_array_equal(
            greedy, model.predict(observations, deterministic=True)[0]
        )


class TestSeats:
    def test_seat_draws_each_of_its_players(self, tmp_path: Path) -> None:
        opponent = script.make_seat(script.MIXED, 0, 1, tmp_path)
        drawn = {opponent._choose_model(0, episode) for episode in range(50)}
        assert drawn == {script.GEN_0, script.GEN_1, None}
        assert isinstance(opponent._rule_based, VariedRuleBasedOpponent)

    def test_seat_with_both_rule_based_bots_is_refused(self, tmp_path: Path) -> None:
        seat = (script.RULE_BASED, script.RULE_BASED_VARIED)
        with pytest.raises(ValueError, match="only one"):
            script.make_seat(seat, 0, 1, tmp_path)


class TestPhases:
    @pytest.mark.parametrize("phase", script.PHASES.values())
    def test_phase_has_the_rooms_of_ppo_gen_002(self, phase: object) -> None:
        """224 rooms: 14 workers of 16."""
        lineups = phase.lineups  # ty: ignore[missing-attribute]
        assert len(lineups) == 14
        assert {len(lineup) for lineup in lineups} == {1, 2}
