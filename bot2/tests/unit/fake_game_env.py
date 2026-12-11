"""A fake game env with the stepped environment's spaces, for offline tests.

Observations are random values in the egocentric observation space and the
action space is `MultiDiscrete(CONTROL_DIMS)`. Each episode lasts a fixed
number of steps and ends with `info["episode"]` holding its return, length,
kills, deaths and outcome, as the stepped environment reports them.
"""

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from bot.controls import CONTROL_DIMS
from bot.observation.egocentric import EgocentricObservationBuilder

EPISODE_LENGTH = 32


class FakeGameEnv(gym.Env[np.ndarray, np.ndarray]):
    """Random observations in the egocentric space, fixed-length episodes."""

    metadata: dict[str, Any] = {"render_modes": []}

    def __init__(self, episode_length: int = EPISODE_LENGTH) -> None:
        super().__init__()
        self.observation_space = EgocentricObservationBuilder().observation_space()
        self.action_space = spaces.MultiDiscrete(list(CONTROL_DIMS))
        self.episode_length = episode_length
        self._steps = 0
        self._return = 0.0

    def _observation(self) -> np.ndarray:
        return self.np_random.uniform(-1, 1, self.observation_space.shape).astype(
            np.float32
        )

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        self._steps = 0
        self._return = 0.0
        return self._observation(), {}

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        self._steps += 1
        # Reward moving right, so the policy has something to learn.
        reward = 1.0 if int(action[0]) == 2 else 0.0
        self._return += reward
        truncated = self._steps >= self.episode_length
        info: dict[str, Any] = {}
        if truncated:
            info["episode"] = {
                "r": self._return,
                "l": self._steps,
                "kills": 2,
                "deaths": 1,
                "outcome": "win",
            }
        return self._observation(), reward, False, truncated, info
