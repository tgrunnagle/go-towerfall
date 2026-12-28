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

import math
from dataclasses import dataclass
from typing import Any, Protocol

from bot.models import PlayerStatsDTO

DEFAULT_ARROWS_HELD_CAP = 2
DEFAULT_SELF_LANDING_RADIUS_PX = 60.0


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
        item_pickup_reward: Reward for each item the agent takes, a hot potato
            excepted. Default: 0.0
        arrows_held_reward: Reward for each of the first arrows_held_cap arrows the
            agent holds: paid when it gains one, by a pickup or a catch, and taken
            back when it loses one. Default: 0.0
        arrows_held_cap: How many arrows held count. At least 1. Default: 2
        self_landing_penalty: Penalty (negative value) for each ordinary arrow of
            the agent that lands near it, and nearer to it than to any living
            opponent. Default: 0.0
        self_landing_radius_px: How near that is, in px. Above 0. Default: 60.0
    """

    kill_reward: float = 1.0
    death_penalty: float = -1.0
    timestep_penalty: float = -0.001
    stomp_kill_reward: float | None = None
    win_reward: float = 0.0
    teammate_kill_reward: float = 0.0
    item_pickup_reward: float = 0.0
    arrows_held_reward: float = 0.0
    arrows_held_cap: int = DEFAULT_ARROWS_HELD_CAP
    self_landing_penalty: float = 0.0
    self_landing_radius_px: float = DEFAULT_SELF_LANDING_RADIUS_PX

    def __post_init__(self) -> None:
        check_arrow_rewards(
            self.arrows_held_reward,
            self.arrows_held_cap,
            self.self_landing_penalty,
            self.self_landing_radius_px,
        )


def check_arrow_rewards(
    arrows_held_reward: float,
    arrows_held_cap: int,
    self_landing_penalty: float,
    self_landing_radius_px: float,
) -> None:
    """Raise if the arrows-held reward or the self-landing penalty could be farmed, or
    could count nothing.

    Raises:
        ValueError: Naming the setting that is out of range
    """
    if not (arrows_held_reward >= 0 and math.isfinite(arrows_held_reward)):
        raise ValueError("arrows_held_reward must be at least 0 and finite")
    if not (self_landing_penalty <= 0 and math.isfinite(self_landing_penalty)):
        raise ValueError("self_landing_penalty must be at most 0 and finite")
    if arrows_held_cap < 1:
        raise ValueError("arrows_held_cap must be at least 1")
    if not (self_landing_radius_px > 0 and math.isfinite(self_landing_radius_px)):
        raise ValueError("self_landing_radius_px must be greater than 0 and finite")


class RewardFunction(Protocol):
    """Protocol for reward function implementations.

    This protocol allows for different reward function strategies to be
    used interchangeably in the stepped environment.
    """

    def reset(
        self, initial_stats: PlayerStatsDTO | None, arrows_held: int | None = None
    ) -> None:
        """Reset tracking for new episode.

        Args:
            initial_stats: Initial player statistics, or None if unavailable.
            arrows_held: The arrows the player starts with, or None if unknown.
        """
        ...

    def calculate(
        self,
        current_stats: PlayerStatsDTO | None,
        arrows_held: int | None = None,
        self_landings: int = 0,
    ) -> float:
        """Calculate reward based on current statistics.

        Args:
            current_stats: Current player statistics, or None if unavailable.
            arrows_held: The arrows the player holds at the end of the step, or None
                if it is dead or that is unknown.
            self_landings: The player's arrows that landed near it in the step.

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
    - Arrows held: +arrows_held_reward for each arrow gained up to arrows_held_cap,
      and the same taken back for each one lost. Shooting an arrow and picking it up
      cancel out, and the new arrows of a respawn earn nothing, so an episode that
      starts with at least the cap never earns more than 0 from it
    - Self-landings: +self_landing_penalty (negative) for each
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
        self._prev_item_pickups: int = 0
        # What the arrows-held reward counts from, or None until the player is known
        # to hold some number of arrows in its current life
        self._prev_arrows_held: int | None = None

    def reset(
        self, initial_stats: PlayerStatsDTO | None, arrows_held: int | None = None
    ) -> None:
        """Reset tracking for new episode.

        Args:
            initial_stats: Initial player statistics, or None if unavailable.
                          If None, previous counts are reset to 0.
            arrows_held: The arrows the player starts with, or None if unknown.
        """
        self._prev_arrows_held = arrows_held
        if initial_stats is not None:
            self._prev_kills = initial_stats.kills
            self._prev_deaths = initial_stats.deaths
            self._prev_stomp_kills = initial_stats.stomp_kills
            self._prev_item_pickups = initial_stats.item_pickups
        else:
            self._prev_kills = 0
            self._prev_deaths = 0
            self._prev_stomp_kills = 0
            self._prev_item_pickups = 0

    def calculate(
        self,
        current_stats: PlayerStatsDTO | None,
        arrows_held: int | None = None,
        self_landings: int = 0,
    ) -> float:
        """Calculate reward based on current statistics.

        The reward is computed as:
            reward = (arrow_kill_delta * kill_reward) +
                     (stomp_kill_delta * stomp_kill_reward) +
                     (death_delta * death_penalty) +
                     (item_pickup_delta * item_pickup_reward) +
                     (arrows_held_delta * arrows_held_reward) +
                     (self_landings * self_landing_penalty) +
                     timestep_penalty

        Args:
            current_stats: Current player statistics, or None if unavailable.
            arrows_held: The arrows the player holds at the end of the step, or None
                if it is dead or that is unknown.
            self_landings: The player's arrows that landed near it in the step.

        Returns:
            Reward value for this step. If stats are unavailable, no kill,
            death or pickup is counted.
        """
        reward = 0.0
        died = False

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
            died = death_diff > 0

            # Reward for item pickups (delta-based)
            item_diff = current_stats.item_pickups - self._prev_item_pickups
            reward += item_diff * self.config.item_pickup_reward

            # Update tracking for next step
            self._prev_kills = current_kills
            self._prev_deaths = current_deaths
            self._prev_stomp_kills = current_stats.stomp_kills
            self._prev_item_pickups = current_stats.item_pickups

        reward += self._arrows_held_delta(arrows_held, died) * (
            self.config.arrows_held_reward
        )
        reward += self_landings * self.config.self_landing_penalty

        # Always apply timestep penalty
        reward += self.config.timestep_penalty

        return reward

    def _arrows_held_delta(self, arrows_held: int | None, died: bool) -> int:
        """The change in the arrows held, up to the cap, since the last step.

        After a death it is 0, and the count starts again from what the player holds
        once it lives, whether or not the respawn is in the same step.
        """
        previous = None if died else self._prev_arrows_held
        self._prev_arrows_held = arrows_held
        if previous is None or arrows_held is None:
            return 0
        cap = self.config.arrows_held_cap
        return min(arrows_held, cap) - min(previous, cap)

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
