"""Play whole episodes with a policy on a vector environment.

Used by the orchestrator's periodic evaluation and by `bot model evaluate`.
Episode results come from the `infos[i]["episode"]` entry the stepped
environment writes when an episode ends (return, length, kills, deaths).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
from stable_baselines3.common.vec_env import VecEnv


class Policy(Protocol):
    """Anything with SB3's `predict` signature, such as a `PPO` model."""

    def predict(
        self,
        observation: Any,
        state: Any = None,
        episode_start: Any = None,
        deterministic: bool = False,
    ) -> tuple[np.ndarray, Any]: ...


@dataclass
class PolicyEvaluation:
    """Per-episode results of a policy rollout.

    Attributes:
        rewards: Return of each episode
        lengths: Steps in each episode
        kills: Agent kills in each episode
        deaths: Agent deaths in each episode
    """

    rewards: list[float] = field(default_factory=list)
    lengths: list[int] = field(default_factory=list)
    kills: list[int] = field(default_factory=list)
    deaths: list[int] = field(default_factory=list)

    @property
    def episodes(self) -> int:
        """Number of episodes played."""
        return len(self.rewards)

    def summary(self) -> dict[str, float]:
        """Aggregate metrics over the episodes (zeros when there are none)."""
        if not self.rewards:
            return {
                "episodes": 0,
                "avg_reward": 0.0,
                "std_reward": 0.0,
                "avg_length": 0.0,
                "total_kills": 0,
                "total_deaths": 0,
                "avg_kills": 0.0,
                "avg_deaths": 0.0,
                "kd_ratio": 0.0,
            }
        avg_kills = float(np.mean(self.kills))
        avg_deaths = float(np.mean(self.deaths))
        return {
            "episodes": self.episodes,
            "avg_reward": float(np.mean(self.rewards)),
            "std_reward": float(np.std(self.rewards)),
            "avg_length": float(np.mean(self.lengths)),
            "total_kills": int(np.sum(self.kills)),
            "total_deaths": int(np.sum(self.deaths)),
            "avg_kills": avg_kills,
            "avg_deaths": avg_deaths,
            "kd_ratio": avg_kills / max(avg_deaths, 1.0),
        }


def run_policy_episodes(
    policy: Policy,
    env: VecEnv,
    episodes: int,
    deterministic: bool = False,
) -> PolicyEvaluation:
    """Play `episodes` whole episodes with a policy, from a fresh reset.

    Args:
        policy: The policy choosing actions
        env: The vector environment; its own episode limit ends each episode
        episodes: Episodes to complete
        deterministic: Take the policy's most likely action instead of
            sampling one

    Returns:
        The results of the first `episodes` episodes to end
    """
    result = PolicyEvaluation()
    observations = env.reset()
    while result.episodes < episodes:
        actions, _ = policy.predict(observations, deterministic=deterministic)
        observations, _, dones, infos = env.step(actions)
        for done, info in zip(dones, infos, strict=True):
            if not done or result.episodes >= episodes:
                continue
            episode = info.get("episode", {})
            result.rewards.append(float(episode.get("r", 0.0)))
            result.lengths.append(int(episode.get("l", 0)))
            result.kills.append(int(episode.get("kills", 0)))
            result.deaths.append(int(episode.get("deaths", 0)))
    return result
