"""Tests that fail unless Stable-Baselines3's PPO learns.

The two learning tests are slow-marked: `task bot2:test:unit` skips them and
`task bot2:test:unit:slow` runs them. Run the slow task in every change that
touches the learner or its configuration.
"""

from collections.abc import Callable

import gymnasium as gym
import numpy as np
import pytest
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from tests.unit.multi_choice_env import ACTION_DIMS, MultiChoiceTargetEnv

SEED = 0

CARTPOLE_STEP_BUDGET = 100_000
CARTPOLE_WINDOW_EPISODES = 20
CARTPOLE_TARGET_RETURN = 195.0

MULTI_CHOICE_STEP_BUDGET = 50_000
MULTI_CHOICE_WINDOW_STEPS = 1_000
MULTI_CHOICE_TARGET_REWARD = 2.7


class _StopWhen(BaseCallback):
    """Stop training as soon as `reached()` is true, checked after every step.

    The step budget passed to `learn` stays the upper bound, so a test that
    stops early has still met its bar "within" that budget.
    """

    def __init__(self, reached: Callable[[], bool]) -> None:
        super().__init__()
        self._reached = reached

    def _on_step(self) -> bool:
        return not self._reached()


def _last_episodes_mean(monitor: Monitor, n: int) -> float | None:
    returns = monitor.get_episode_rewards()
    if len(returns) < n:
        return None
    return float(np.mean(returns[-n:]))


def _last_steps_mean(env: MultiChoiceTargetEnv, n: int) -> float | None:
    if len(env.step_rewards) < n:
        return None
    return float(np.mean(env.step_rewards[-n:]))


class TestSb3Learns:
    """SB3's PPO is installed and provably learns."""

    def test_import_smoke(self) -> None:
        """stable_baselines3 imports alongside the existing torch install."""
        import stable_baselines3
        import torch

        assert stable_baselines3.__version__
        assert torch.__version__
        assert stable_baselines3.PPO is PPO

    @pytest.mark.slow
    def test_solves_cartpole(self) -> None:
        """Mean return of the last 20 episodes reaches 195 within 100k steps."""
        monitor = Monitor(gym.make("CartPole-v1"))
        model = PPO("MlpPolicy", monitor, seed=SEED, device="cpu", verbose=0)

        def reached() -> bool:
            mean = _last_episodes_mean(monitor, CARTPOLE_WINDOW_EPISODES)
            return mean is not None and mean >= CARTPOLE_TARGET_RETURN

        model.learn(total_timesteps=CARTPOLE_STEP_BUDGET, callback=_StopWhen(reached))

        mean = _last_episodes_mean(monitor, CARTPOLE_WINDOW_EPISODES)
        assert model.num_timesteps <= CARTPOLE_STEP_BUDGET
        assert mean is not None
        assert mean >= CARTPOLE_TARGET_RETURN, (
            f"mean return of last {CARTPOLE_WINDOW_EPISODES} episodes was {mean:.1f} "
            f"after {model.num_timesteps} steps"
        )

    @pytest.mark.slow
    def test_learns_multi_discrete_target(self) -> None:
        """Mean reward per step over the last 1,000 steps reaches 2.7 of 3."""
        env = MultiChoiceTargetEnv()
        # The next target does not depend on the action, so each step's reward
        # is the whole return; gamma=0 says so. With the default gamma=0.99 the
        # bar is met only near the end of the budget (seed 0: about 48k steps),
        # with gamma=0 at about 13k.
        model = PPO("MlpPolicy", env, gamma=0.0, seed=SEED, device="cpu", verbose=0)
        assert isinstance(model.action_space, spaces.MultiDiscrete)
        assert list(model.action_space.nvec) == ACTION_DIMS

        def reached() -> bool:
            mean = _last_steps_mean(env, MULTI_CHOICE_WINDOW_STEPS)
            return mean is not None and mean >= MULTI_CHOICE_TARGET_REWARD

        model.learn(
            total_timesteps=MULTI_CHOICE_STEP_BUDGET, callback=_StopWhen(reached)
        )

        mean = _last_steps_mean(env, MULTI_CHOICE_WINDOW_STEPS)
        assert model.num_timesteps <= MULTI_CHOICE_STEP_BUDGET
        assert mean is not None
        assert mean >= MULTI_CHOICE_TARGET_REWARD, (
            f"mean reward over last {MULTI_CHOICE_WINDOW_STEPS} steps was {mean:.3f} "
            f"after {model.num_timesteps} steps"
        )
