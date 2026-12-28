"""Unit tests for imitation: a new network that starts by copying the rule-based bot.

Tests cover:
- `RuleBasedControls`: the bot's choices as a policy's controls
- The schedule of the labels' weight
- `ImitationPPO`: learning the labels, each matched to its own step, then plain PPO
- The trainer: labels from the workers, until imitation ends
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import pytest
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from bot.bots.rule_based_controls import RuleBasedControls, nearest_aim_bucket
from bot.controls import CONTROL_DIMS, NUM_AIM_BUCKETS, Controls, Move, Shoot
from bot.training.imitation import ImitationPPO
from bot.training.imitation_labels import AIMED, LABEL_KEY, NO_AIM, NO_LABEL
from bot.training.lineups.spec import ImitationSettings, LineupSpecError, load_spec
from tests.unit.test_egocentric_observation import make_player, make_state
from tests.unit.training.lineup_helpers import make_trainer
from tests.unit.training.lineup_specs import ROLLOUT, write_fresh_spec

NOW_SEC = 10.0


class TestRuleBasedControls:
    """The rule-based bot's choices in a policy's place."""

    def _choose(
        self, previous: Controls | None = None, enemy_x: float = 700.0, **own: Any
    ) -> tuple[Controls, bool] | None:
        state = make_state(
            [make_player("me", 100, 400, **own), make_player("enemy", enemy_x, 400)]
        )
        bot = RuleBasedControls("me")
        return bot.choose(state, NOW_SEC, previous or Controls())

    def test_walks_and_draws(self) -> None:
        """It walks to a far enemy and starts a shot, whose aim does not matter yet:
        the label keeps the previous one."""
        chosen = self._choose(Controls(aim=5), enemy_x=450.0)
        assert chosen is not None
        controls, aimed = chosen
        assert controls.move == Move.RIGHT
        assert controls.shoot == Shoot.HOLD
        assert (controls.aim, aimed) == (5, False)

    def test_releases_at_the_enemy(self) -> None:
        """A charged shot is let go along the bucket closest to the bot's own aim."""
        chosen = self._choose(
            Controls(shoot=Shoot.HOLD, aim=9),
            enemy_x=250.0,
            shooting=True,
            shooting_start_time=NOW_SEC * 1000 - 480,
        )
        assert chosen is not None
        controls, aimed = chosen
        assert controls.shoot == Shoot.RELEASE
        assert aimed
        # Level with the enemy to its right, or a little above it for the drop
        assert controls.aim in (0, NUM_AIM_BUCKETS - 1)

    def test_keeps_drawing(self) -> None:
        """A shot not charged long enough is held on."""
        chosen = self._choose(
            Controls(shoot=Shoot.HOLD),
            shooting=True,
            shooting_start_time=NOW_SEC * 1000 - 80,
        )
        assert chosen is not None
        assert chosen[0].shoot == Shoot.HOLD
        assert not chosen[1]

    def test_dead_has_no_label(self) -> None:
        assert self._choose(dead=True) is None

    def test_nearest_aim_bucket(self) -> None:
        step = 2 * math.pi / NUM_AIM_BUCKETS
        assert nearest_aim_bucket(0.4 * step) == 0
        assert nearest_aim_bucket(-0.4 * step) == 0
        assert nearest_aim_bucket(-0.6 * step) == NUM_AIM_BUCKETS - 1
        assert nearest_aim_bucket(math.pi / 2) == NUM_AIM_BUCKETS // 4


def test_weight_schedule() -> None:
    """Full until `steps`, then falling to nothing at `end`."""
    settings = ImitationSettings(steps=100, fade_steps=200, weight=0.5)
    assert settings.end == 300
    weights = [settings.weight_at(step) for step in (0, 100, 200, 300, 900)]
    assert weights == pytest.approx([0.5, 0.5, 0.25, 0.0, 0.0])


def _want(observation: np.ndarray) -> list[int]:
    """The controls to learn for an observation of `_LabelledEnv`: all of them turn
    on its first value's sign, so labels shifted by a step or a room teach nothing."""
    return [int(observation[0] > 0)] * len(CONTROL_DIMS)


class _LabelledEnv(gym.Env[np.ndarray, np.ndarray]):
    """Random observations; each step is labelled with `_want` of the observation it
    answered."""

    observation_space = gym.spaces.Box(-1.0, 1.0, (3,), np.float32)
    action_space = gym.spaces.MultiDiscrete(list(CONTROL_DIMS))

    def __init__(self, seed: int, aimed: int = AIMED) -> None:
        self._rng = np.random.default_rng(seed)
        self._aimed = aimed

    def _observe(self) -> np.ndarray:
        self._last = self._rng.uniform(-1.0, 1.0, 3).astype(np.float32)
        return self._last

    def reset(self, **_: Any) -> tuple[np.ndarray, dict[str, Any]]:
        return self._observe(), {}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, Any]:
        info = {LABEL_KEY: np.array([*_want(self._last), self._aimed])}
        return self._observe(), 0.0, False, False, info


def _learner(aimed: int = AIMED) -> ImitationPPO:
    def make(seed: int) -> Any:
        return lambda: _LabelledEnv(seed, aimed)

    env = DummyVecEnv([make(seed) for seed in range(4)])
    learner = ImitationPPO(
        "MlpPolicy",
        env,
        n_steps=32,
        batch_size=32,
        seed=0,
        learning_rate=3e-3,
        device="cpu",
    )
    learner.imitation = ImitationSettings(steps=100_000, fade_steps=1)
    return learner


def _learn(learner: ImitationPPO, rollouts: int) -> None:
    learner.learn(
        rollouts * 128,
        callback=lambda values, _: learner.record_labels(values["infos"]) or True,
    )


def _accuracy(learner: ImitationPPO) -> np.ndarray:
    """The share of observations each control answers as labelled."""
    observations = np.random.default_rng(9).uniform(-1, 1, (500, 3)).astype(np.float32)
    actions, _ = learner.predict(observations, deterministic=True)
    wanted = np.array([_want(o) for o in observations])
    return np.asarray((actions == wanted).mean(axis=0))


class TestImitationPPO:
    """The learner's update."""

    def test_learns_each_steps_label(self) -> None:
        learner = _learner()
        _learn(learner, 20)
        assert (_accuracy(learner) > 0.9).all()

    @pytest.mark.parametrize("kind", [NO_LABEL, NO_AIM])
    def test_unlabelled_controls_are_not_learned(self, kind: int) -> None:
        """No label teaches nothing, and a label without an aim all but the aim."""
        learner = _learner(kind)
        _learn(learner, 20)
        accuracy = _accuracy(learner)
        assert accuracy[-1] < 0.9
        assert (accuracy[:-1] > 0.9).all() == (kind == NO_AIM)

    def test_plain_ppo_without_imitation(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Without settings, or past their end, an update is PPO's own."""
        updates: list[int] = []
        monkeypatch.setattr(
            PPO, "train", lambda learner: updates.append(learner.num_timesteps)
        )
        learner = _learner()
        learner.imitation = ImitationSettings(steps=128, fade_steps=128)
        _learn(learner, 4)
        # Rollouts from steps 0 and 128 imitate; those from 256 and 384 do not.
        assert updates == [384, 512]

    def test_missing_labels_are_an_error(self) -> None:
        with pytest.raises(ValueError, match="0 steps of labels for 32"):
            _learner().learn(128)

    def test_saved_as_an_ordinary_model(self, tmp_path: Path) -> None:
        learner = _learner()
        _learn(learner, 1)
        learner.save(tmp_path / "model.zip")
        loaded = PPO.load(tmp_path / "model.zip", device="cpu")
        assert "imitation" not in vars(loaded)
        assert "_labels" not in vars(loaded)


class TestTrainerImitation:
    """A lineup run with `imitation`, on worker processes."""

    def test_labels_until_imitation_ends(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The workers label every step from the first, the learner updates with them
        until the fade ends, and then they stop."""
        weights: list[float] = []
        labelled: list[bool] = []
        update = ImitationPPO._train_with_labels
        record = ImitationPPO.record_labels

        def recording_update(learner: ImitationPPO, labels: Any, *args: Any) -> None:
            assert (labels[..., -1] != NO_LABEL).any()
            weights.append(args[0])
            update(learner, labels, *args)

        def recording_labels(learner: ImitationPPO, infos: Any) -> None:
            labelled.append(all(LABEL_KEY in info for info in infos))
            record(learner, infos)

        monkeypatch.setattr(ImitationPPO, "_train_with_labels", recording_update)
        monkeypatch.setattr(ImitationPPO, "record_labels", recording_labels)
        spec = write_fresh_spec(
            tmp_path / "spec.yaml",
            imitation={"steps": ROLLOUT, "fade_steps": 2 * ROLLOUT},
        )
        make_trainer(tmp_path, spec=spec, stop_after=5 * ROLLOUT).run()
        assert weights == pytest.approx([1.0, 1.0, 0.5])
        steps = len(labelled) // 5
        assert labelled == [True] * (3 * steps) + [False] * (2 * steps)

    def test_refused_for_a_starting_model(self, tmp_path: Path) -> None:
        spec = write_fresh_spec(
            tmp_path / "spec.yaml",
            imitation={"steps": 1, "fade_steps": 1},
            init_model_id="ppo_gen_000",
        )
        with pytest.raises(LineupSpecError, match="imitation"):
            load_spec(spec)
