"""A small in-process environment with a MultiDiscrete action space.

Each step the observation encodes a target choice for every action component
as one-hot blocks, and the reward is the number of components whose chosen
value matches the target. It pins the action shape the game environment will
use (independent choices per step) without needing a game server.
"""

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

ACTION_DIMS: list[int] = [3, 2, 4]
"""Number of choices per action component."""

EPISODE_LENGTH = 32
"""Steps per episode before truncation."""


class MultiChoiceTargetEnv(gym.Env[np.ndarray, np.ndarray]):
    """Reward is the count of action components matching a target in the obs.

    The observation is the concatenation of one one-hot block per action
    component, marking that component's target value. A new target is drawn
    every step, so the best policy reads the target from the observation and
    earns `len(action_dims)` per step.
    """

    metadata: dict[str, Any] = {"render_modes": []}

    def __init__(
        self,
        action_dims: list[int] | None = None,
        episode_length: int = EPISODE_LENGTH,
    ) -> None:
        super().__init__()
        self.action_dims = list(action_dims) if action_dims else list(ACTION_DIMS)
        self.episode_length = episode_length
        self.action_space = spaces.MultiDiscrete(self.action_dims)
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(sum(self.action_dims),), dtype=np.float32
        )
        self._target = np.zeros(len(self.action_dims), dtype=np.int64)
        self._steps = 0
        self.step_rewards: list[float] = []
        """Reward of every step taken since construction, in order."""

    def _draw_target(self) -> None:
        self._target = np.array(
            [self.np_random.integers(n) for n in self.action_dims], dtype=np.int64
        )

    def _observation(self) -> np.ndarray:
        obs = np.zeros(sum(self.action_dims), dtype=np.float32)
        offset = 0
        for n, value in zip(self.action_dims, self._target, strict=True):
            obs[offset + int(value)] = 1.0
            offset += n
        return obs

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        self._steps = 0
        self._draw_target()
        return self._observation(), {}

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        reward = float(np.sum(np.asarray(action) == self._target))
        self.step_rewards.append(reward)
        self._steps += 1
        truncated = self._steps >= self.episode_length
        self._draw_target()
        return self._observation(), reward, False, truncated, {}
