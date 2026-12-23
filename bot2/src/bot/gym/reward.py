"""Reward function implementation for TowerFall RL training.

This module provides configurable reward functions for training RL agents.
The reward function incentivizes aggressive play (kills) while penalizing
deaths and encouraging efficient gameplay through time penalties.

Design rationale:
- Kill reward (+1.0): Positive reinforcement for eliminating opponents
- Death penalty (-1.0): Symmetric penalty to optimize kill/death ratio
- Timestep penalty (-0.001): Small negative to discourage passive play

Usage:
    from bot.gym.reward import RewardConfig, StandardRewardFunction

    # Default configuration
    reward_fn = StandardRewardFunction()

    # Custom configuration
    config = RewardConfig(kill_reward=2.0, timestep_penalty=-0.002)
    reward_fn = StandardRewardFunction(config)

    # In training loop
    reward_fn.reset(initial_stats)
    reward = reward_fn.calculate(current_stats)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from bot.models import PlayerStatsDTO


@dataclass
class RewardConfig:
    """Configuration for reward function parameters.

    Attributes:
        kill_reward: Reward for each kill. Default: +1.0
        death_penalty: Penalty for each death (negative value). Default: -1.0
        timestep_penalty: Small penalty per step to encourage efficiency. Default: -0.001
        stomp_kill_reward: Reward for a kill by landing on the opponent, in place
            of kill_reward. Default: None, the same as kill_reward
        win_reward: Reward for winning the episode, on top of its kills. The
            environment adds it. Default: 0.0
        teammate_kill_reward: Reward for each kill of the agent's teammate, by
            arrow or stomp, in a room with teams. It is not the agent's kill.
            The environment adds it. Default: 0.0
        arrow_pickup_reward: Reward for each arrow the agent picks up, at most
            arrow_pickup_reward_limit times per window. Default: 0.0
        item_pickup_reward: Reward for each item the agent takes, a hot potato
            excepted. Default: 0.0
        arrow_pickup_reward_limit: Most arrow pickups that earn the reward in any
            arrow_pickup_reward_window_sec, so that shooting at its own feet and
            picking the arrow up does not pay. At least 1. Default: 1
        arrow_pickup_reward_window_sec: Length of that sliding window, in seconds
            of sim time. Above 0. Default: 3.0
    """

    kill_reward: float = 1.0
    death_penalty: float = -1.0
    timestep_penalty: float = -0.001
    stomp_kill_reward: float | None = None
    win_reward: float = 0.0
    teammate_kill_reward: float = 0.0
    arrow_pickup_reward: float = 0.0
    item_pickup_reward: float = 0.0
    arrow_pickup_reward_limit: int = 1
    arrow_pickup_reward_window_sec: float = 3.0

    def __post_init__(self) -> None:
        check_arrow_pickup_window(
            self.arrow_pickup_reward_limit, self.arrow_pickup_reward_window_sec
        )


def check_arrow_pickup_window(limit: int, window_sec: float) -> None:
    """Raise if an arrow pickup window could never pay, or never closes.

    Raises:
        ValueError: Naming the setting that is out of range
    """
    if limit < 1:
        raise ValueError("arrow_pickup_reward_limit must be at least 1")
    if not window_sec > 0:
        raise ValueError("arrow_pickup_reward_window_sec must be greater than 0")


class RewardFunction(Protocol):
    """Protocol for reward function implementations.

    This protocol allows for different reward function strategies to be
    used interchangeably in the stepped environment.
    """

    def reset(self, initial_stats: PlayerStatsDTO | None) -> None:
        """Reset tracking for new episode.

        Args:
            initial_stats: Initial player statistics, or None if unavailable.
        """
        ...

    def calculate(
        self, current_stats: PlayerStatsDTO | None, sim_time_ms: int | None = None
    ) -> float:
        """Calculate reward based on current statistics.

        Args:
            current_stats: Current player statistics, or None if unavailable.
            sim_time_ms: The room's sim time at the end of the step. Needed only
                when the step's arrow pickups are rewarded; it may be None otherwise.

        Returns:
            Reward value for this step.
        """
        ...


class StandardRewardFunction:
    """Standard reward function for TowerFall training.

    Calculates rewards based on:
    - Kill deltas: +kill_reward for each new kill, or +stomp_kill_reward for a
      stomp when it is set
    - Death deltas: +death_penalty (negative) for each new death
    - Item pickup deltas: +item_pickup_reward for each new one
    - Arrow pickup deltas: +arrow_pickup_reward for each new one, at most
      arrow_pickup_reward_limit times in any arrow_pickup_reward_window_sec
    - Timestep penalty: Small negative reward each step

    The function tracks previous counts to calculate deltas, ensuring rewards
    reflect changes rather than absolute values.

    Example:
        >>> config = RewardConfig(kill_reward=1.0, death_penalty=-1.0)
        >>> reward_fn = StandardRewardFunction(config)
        >>> reward_fn.reset(PlayerStatsDTO(player_id="p1", player_name="Bot", kills=0, deaths=0))
        >>> # After getting a kill
        >>> reward = reward_fn.calculate(PlayerStatsDTO(player_id="p1", player_name="Bot", kills=1, deaths=0))
        >>> # reward ≈ 0.999 (1.0 for kill - 0.001 timestep penalty)
    """

    def __init__(self, config: RewardConfig | None = None):
        """Initialize the reward function.

        Args:
            config: Optional reward configuration. Uses defaults if not provided.
        """
        self.config = config or RewardConfig()
        self._prev_kills: int = 0
        self._prev_deaths: int = 0
        self._prev_stomp_kills: int = 0
        self._prev_arrow_pickups: int = 0
        self._prev_item_pickups: int = 0
        # The sim times of the arrow pickups rewarded within the last window
        self._rewarded_arrow_pickups_ms: list[int] = []

    def reset(self, initial_stats: PlayerStatsDTO | None) -> None:
        """Reset tracking for new episode.

        Args:
            initial_stats: Initial player statistics, or None if unavailable.
                          If None, previous counts are reset to 0.
        """
        self._rewarded_arrow_pickups_ms = []
        if initial_stats is not None:
            self._prev_kills = initial_stats.kills
            self._prev_deaths = initial_stats.deaths
            self._prev_stomp_kills = initial_stats.stomp_kills
            self._prev_arrow_pickups = initial_stats.arrow_pickups
            self._prev_item_pickups = initial_stats.item_pickups
        else:
            self._prev_kills = 0
            self._prev_deaths = 0
            self._prev_stomp_kills = 0
            self._prev_arrow_pickups = 0
            self._prev_item_pickups = 0

    def calculate(
        self, current_stats: PlayerStatsDTO | None, sim_time_ms: int | None = None
    ) -> float:
        """Calculate reward based on current statistics.

        The reward is computed as:
            reward = (arrow_kill_delta * kill_reward) +
                     (stomp_kill_delta * stomp_kill_reward) +
                     (death_delta * death_penalty) +
                     (item_pickup_delta * item_pickup_reward) +
                     (rewarded_arrow_pickups * arrow_pickup_reward) +
                     timestep_penalty

        Args:
            current_stats: Current player statistics, or None if unavailable.
            sim_time_ms: The room's sim time at the end of the step, which dates
                its arrow pickups. Needed only when they are rewarded.

        Returns:
            Reward value for this step. If stats are unavailable,
            returns only the timestep penalty.

        Raises:
            ValueError: If an arrow pickup is to be rewarded without a sim time
        """
        reward = 0.0

        if current_stats is not None:
            current_kills = current_stats.kills
            current_deaths = current_stats.deaths

            # Reward for kills (delta-based)
            kill_diff = current_kills - self._prev_kills
            # A step's kills can be fewer than its stomps: the environment drops
            # the kills after the episode ended.
            stomp_diff = current_stats.stomp_kills - self._prev_stomp_kills
            stomp_diff = max(0, min(stomp_diff, kill_diff))
            stomp_reward = self.config.stomp_kill_reward
            if stomp_reward is None:
                stomp_reward = self.config.kill_reward
            reward += (kill_diff - stomp_diff) * self.config.kill_reward
            reward += stomp_diff * stomp_reward

            # Penalty for deaths (delta-based)
            death_diff = current_deaths - self._prev_deaths
            reward += death_diff * self.config.death_penalty

            # Rewards for pickups (delta-based)
            item_diff = current_stats.item_pickups - self._prev_item_pickups
            reward += item_diff * self.config.item_pickup_reward
            arrow_diff = current_stats.arrow_pickups - self._prev_arrow_pickups
            if arrow_diff > 0 and self.config.arrow_pickup_reward:
                rewarded = self._rewarded_arrow_pickups(arrow_diff, sim_time_ms)
                reward += rewarded * self.config.arrow_pickup_reward

            # Update tracking for next step
            self._prev_kills = current_kills
            self._prev_deaths = current_deaths
            self._prev_stomp_kills = current_stats.stomp_kills
            self._prev_arrow_pickups = current_stats.arrow_pickups
            self._prev_item_pickups = current_stats.item_pickups

        # Always apply timestep penalty
        reward += self.config.timestep_penalty

        return reward

    def _rewarded_arrow_pickups(self, pickups: int, sim_time_ms: int | None) -> int:
        """How many of a step's new arrow pickups earn the reward, noting them in
        the window.

        A rewarded pickup leaves the window exactly its length later.
        """
        if sim_time_ms is None:
            raise ValueError("arrow_pickup_reward needs the sim time of each step")
        window_sec = self.config.arrow_pickup_reward_window_sec
        in_window = [
            rewarded_ms
            for rewarded_ms in self._rewarded_arrow_pickups_ms
            if (sim_time_ms - rewarded_ms) / 1000 < window_sec
        ]
        rewarded = min(pickups, self.config.arrow_pickup_reward_limit - len(in_window))
        self._rewarded_arrow_pickups_ms = in_window + [sim_time_ms] * rewarded
        return rewarded

    def get_config(self) -> RewardConfig:
        """Get the current reward configuration.

        Returns:
            The RewardConfig instance used by this function.
        """
        return self.config

    def get_episode_stats(self) -> dict[str, Any]:
        """Get current episode tracking statistics.

        Useful for debugging and logging reward calculations.

        Returns:
            Dictionary with current tracked kills and deaths.
        """
        return {
            "prev_kills": self._prev_kills,
            "prev_deaths": self._prev_deaths,
        }
