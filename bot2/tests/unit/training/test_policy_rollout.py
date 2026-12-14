"""Unit tests for playing whole episodes with a policy."""

from typing import Any

import numpy as np
import pytest
from stable_baselines3.common.vec_env import DummyVecEnv

from bot.training.policy_rollout import (
    PolicyEvaluation,
    run_policy_episodes,
    wilson_interval,
)
from tests.unit.fake_game_env import EPISODE_LENGTH, FakeGameEnv
from tests.unit.scripted_episode_env import ScriptedEpisode, ScriptedEpisodeEnv


class RecordingPolicy:
    """Always moves right, and records each call's deterministic flag."""

    def __init__(self) -> None:
        self.deterministic: list[bool] = []

    def predict(
        self,
        observation: Any,
        state: Any = None,
        episode_start: Any = None,
        deterministic: bool = False,
    ) -> tuple[np.ndarray, Any]:
        self.deterministic.append(deterministic)
        actions = np.zeros((len(observation), 5), dtype=np.int64)
        actions[:, 0] = 2
        return actions, None


class NoEpisodeInfoEnv(FakeGameEnv):
    """Ends episodes without reporting their results."""

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        observation, reward, terminated, truncated, info = super().step(action)
        info.pop("episode", None)
        return observation, reward, terminated, truncated, info


class TestRunPolicyEpisodes:
    """run_policy_episodes plays exactly the episodes asked for."""

    def test_extra_episodes_ending_together_are_dropped(self) -> None:
        """Four envs end their episodes on the same step; only three count."""
        env = DummyVecEnv([FakeGameEnv for _ in range(4)])
        policy = RecordingPolicy()

        result = run_policy_episodes(policy, env, episodes=3)

        assert result.episodes == 3
        assert result.lengths == [EPISODE_LENGTH] * 3
        assert result.rewards == [float(EPISODE_LENGTH)] * 3
        assert result.kills == [2, 2, 2]
        assert result.deaths == [1, 1, 1]
        assert len(policy.deterministic) == EPISODE_LENGTH

    @pytest.mark.parametrize("deterministic", [True, False])
    def test_deterministic_flag_is_forwarded(self, deterministic: bool) -> None:
        policy = RecordingPolicy()
        run_policy_episodes(
            policy, DummyVecEnv([FakeGameEnv]), episodes=1, deterministic=deterministic
        )
        assert set(policy.deterministic) == {deterministic}

    def test_samples_by_default(self) -> None:
        policy = RecordingPolicy()
        run_policy_episodes(policy, DummyVecEnv([FakeGameEnv]), episodes=1)
        assert set(policy.deterministic) == {False}

    def test_missing_episode_info_counts_as_zero(self) -> None:
        result = run_policy_episodes(
            RecordingPolicy(), DummyVecEnv([NoEpisodeInfoEnv]), episodes=2
        )
        assert result.episodes == 2
        assert result.rewards == [0.0, 0.0]
        assert result.lengths == [0, 0]
        assert result.kills == [0, 0]


class TestPolicyEvaluation:
    """PolicyEvaluation.summary aggregates per-episode results."""

    def test_empty_summary_is_zero(self) -> None:
        summary = PolicyEvaluation().summary()
        assert summary["episodes"] == 0
        assert summary["avg_reward"] == 0.0
        assert summary["kd_ratio"] == 0.0

    def test_kd_ratio_with_no_deaths_divides_by_one(self) -> None:
        summary = PolicyEvaluation(
            rewards=[1.0, 3.0], lengths=[10, 20], kills=[2, 4], deaths=[0, 0]
        ).summary()
        assert summary["avg_kills"] == 3.0
        assert summary["kd_ratio"] == 6.0
        assert summary["total_kills"] == 6
        assert summary["avg_reward"] == 2.0
        assert summary["std_reward"] == 1.0
        assert summary["avg_length"] == 15.0

    def test_kd_ratio_with_deaths(self) -> None:
        summary = PolicyEvaluation(
            rewards=[0.0], lengths=[5], kills=[3], deaths=[2]
        ).summary()
        assert summary["kd_ratio"] == 1.5
        assert summary["total_deaths"] == 2


class TestEvaluation:
    """Evaluation reports a measured win rate with its Wilson interval."""

    def test_win_rate_and_wilson_interval(self) -> None:
        """AC4.1: 60 wins, 30 losses, 10 draws: 0.60, interval (0.50, 0.69)."""
        script = (
            [ScriptedEpisode(3, "win")] * 60
            + [ScriptedEpisode(2, "loss")] * 30
            + [ScriptedEpisode(4, "draw")] * 10
        )
        env = DummyVecEnv([lambda: ScriptedEpisodeEnv(script)])
        result = run_policy_episodes(RecordingPolicy(), env, episodes=100)
        summary = result.summary()

        assert (result.wins, result.losses, result.draws) == (60, 30, 10)
        assert summary["episodes"] == 100
        assert round(summary["win_rate"], 2) == 0.60
        assert round(summary["win_rate_low"], 2) == 0.50
        assert round(summary["win_rate_high"], 2) == 0.69
        # The decisive rate leaves the draws out: 60 of 90.
        assert summary["decisive_win_rate"] == pytest.approx(2 / 3)
        assert round(summary["decisive_win_rate_low"], 3) == 0.564
        assert round(summary["decisive_win_rate_high"], 3) == 0.755
        # K/D divides the totals, not per-episode averages capped at one death.
        assert summary["kd_ratio"] == pytest.approx(60 / 30)

    def test_decisive_win_rate_without_decisions(self) -> None:
        env = DummyVecEnv([lambda: ScriptedEpisodeEnv([ScriptedEpisode(2, "draw")])])
        result = run_policy_episodes(RecordingPolicy(), env, episodes=2)
        assert result.decisive_win_rate == 0.0
        assert result.decisive_win_rate_interval() == (0.0, 1.0)

    def test_episodes_are_shared_evenly_between_envs(self) -> None:
        """Short episodes ending first do not crowd out long ones.

        Env 0 only loses (2 steps), env 1 only draws (20 steps); counting
        whichever ended first would report nine losses and one draw.
        """
        env = DummyVecEnv(
            [
                lambda: ScriptedEpisodeEnv([ScriptedEpisode(2, "loss")]),
                lambda: ScriptedEpisodeEnv([ScriptedEpisode(20, "draw")]),
            ]
        )
        result = run_policy_episodes(RecordingPolicy(), env, episodes=10)
        assert (result.losses, result.draws) == (5, 5)

    @pytest.mark.parametrize(
        ("wins", "episodes", "low", "high"),
        [(10, 10, 0.7225, 1.0), (0, 10, 0.0, 0.2775), (172, 200, 0.8051, 0.9013)],
    )
    def test_wilson_interval(
        self, wins: int, episodes: int, low: float, high: float
    ) -> None:
        assert wilson_interval(wins, episodes) == pytest.approx((low, high), abs=1e-4)

    def test_wilson_interval_without_episodes_is_uninformative(self) -> None:
        assert wilson_interval(0, 0) == (0.0, 1.0)

    def test_wilson_interval_rejects_impossible_counts(self) -> None:
        with pytest.raises(ValueError):
            wilson_interval(3, 2)
