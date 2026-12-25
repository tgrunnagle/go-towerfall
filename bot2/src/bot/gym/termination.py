"""Episode termination logic for TowerFall RL training.

This module provides configurable episode termination conditions for training
reinforcement learning agents. Episodes can terminate based on:
- Time limits (max timesteps)
- Death thresholds
- Kill targets
- Score differences
- Game-level signals

The termination logic follows Gymnasium's terminated/truncated convention:
- terminated: Episode ended naturally (death threshold, game over, target achieved)
- truncated: Episode cut short artificially (max timesteps reached)

Usage:
    from bot.gym.termination import TerminationConfig

    # Default configuration (max 10,000 timesteps, 5 deaths to terminate)
    config = TerminationConfig()

    # Custom: shorter episodes, end on first kill
    config = TerminationConfig(
        max_timesteps=1000,
        max_deaths=None,  # Disable death termination
        target_kills=1,   # End when agent gets a kill
    )

    env = SteppedVecEnv(num_envs=8, http_url=url, termination_config=config)

    # One life: the episode ends at the first death on either side
    config = TerminationConfig.one_life(max_timesteps=750)

    # A kill target: players respawn, and the first to 5 kills wins
    config = TerminationConfig.kill_target(kills=5)

A termination condition met on the step that also reaches max_timesteps
wins over the truncation: the episode is terminated, not truncated.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Literal

DEFAULT_KILL_TARGET: int = 5
"""Kills that win a kill-target match, unless a config says otherwise."""

KILL_TARGET_MAX_EPISODE_STEPS: int = 1_500
"""Default step limit of a kill-target match: 120 s at the default ticks per step,
twice the 60 s a first to 5 lasts on average."""

Outcome = Literal["win", "loss", "draw"]
"""How an episode ended for the agent."""

KillCause = Literal["arrow", "stomp", "other"]
"""What killed a player: an arrow (or a blast credited to a player), another player
landing on it, or `other`: a death no opponent is credited with, such as spikes,
lava or the player's own bomb."""


def episode_outcome(kills: int, deaths: int) -> Outcome:
    """The outcome of an ended episode, from the agent's kills and deaths in it.

    In a one-life episode this is: a loss when the agent died (a step in
    which both players die included), a win when it killed the opponent,
    with an arrow or a stomp, and a draw otherwise (the step limit, or an
    opponent death the agent did not cause). With several lives, the agent
    won when it killed more often than it died.
    """
    if kills > deaths:
        return "win"
    if deaths > 0:
        return "loss"
    return "draw"


@dataclass
class TerminationConfig:
    """Configuration for episode termination conditions.

    All conditions are optional. When multiple conditions are enabled,
    the episode terminates when ANY condition is met (OR logic).

    Attributes:
        max_timesteps: Maximum timesteps per episode before truncation.
            At 50 ticks/sec, 10,000 ticks = 200 seconds.
            Set to None to disable (not recommended for training).
        max_deaths: End episode after N agent deaths. Useful for limiting
            negative experiences. Set to None to disable.
        max_opponent_deaths: End episode after opponent dies N times.
            Useful for target practice scenarios. Set to None to disable.
        target_kills: End episode when the agent, or with any_player any player,
            achieves N kills.
            Useful for goal-conditioned training. Set to None to disable.
        target_score_diff: End episode when |kills - deaths| reaches threshold.
            Useful for competitive scenarios. Set to None to disable.
        use_game_over_signal: Honor game's own termination signal (round/match over).
            This catches server-side game endings.
        last_standing: Judge the episode as a round of a match: the agent wins
            when every opponent is dead and it is not, whoever killed them.
            Needs max_deaths 1 and max_opponent_deaths set to the number of
            opponents, in rooms where the dead stay dead.
        whole_team: With last_standing in 2v2 rooms, judge the team rather than the
            agent: the episode plays on after the agent's death while its teammate
            lives, is won when the other team is out, lost when the agent's team
            is, and drawn when both go out in one step.
        any_player: Judge the episode as a kill-target match: it ends when any
            player, not only the agent, has target_kills kills. The agent wins if
            it got there and no opponent did, and loses if an opponent did. At
            max_timesteps it wins if it leads every opponent, loses if it trails
            the best one, and draws otherwise. Needs target_kills and neither
            max_deaths, max_opponent_deaths nor target_score_diff, in rooms where
            the dead respawn.
    """

    # Time-based termination
    max_timesteps: int | None = 10_000  # ~200 seconds at 50 ticks/sec

    # Death-based termination
    max_deaths: int | None = 5  # End episode after N agent deaths
    max_opponent_deaths: int | None = None  # End if opponent dies N times

    # Kill-based termination
    target_kills: int | None = None  # End when the agent (any_player: anyone) has N

    # Score-based termination
    target_score_diff: int | None = None  # End when |kills - deaths| reaches threshold

    # Game-level signals
    use_game_over_signal: bool = True  # Honor game's own termination signal

    # How the outcome is judged
    last_standing: bool = False  # Win by outliving every opponent, not by kills
    whole_team: bool = False  # Lose when the teammate is dead too, not at own death
    any_player: bool = False  # target_kills counts for every player, not the agent only

    @classmethod
    def one_life(cls, max_timesteps: int | None) -> TerminationConfig:
        """The one-life preset: terminate on the first agent or opponent death.

        Args:
            max_timesteps: Steps before the episode is truncated (a draw)
        """
        return cls(
            max_timesteps=max_timesteps,
            max_deaths=1,
            max_opponent_deaths=1,
        )

    @classmethod
    def last_one_standing(
        cls, opponents: int, max_timesteps: int | None
    ) -> TerminationConfig:
        """The free-for-all preset: play until the agent or every opponent is dead.

        Args:
            opponents: Number of opponents in the room
            max_timesteps: Steps before the episode is truncated (a draw)
        """
        return cls(
            max_timesteps=max_timesteps,
            max_deaths=1,
            max_opponent_deaths=opponents,
            last_standing=True,
        )

    @classmethod
    def last_team_standing(
        cls, opponents: int, max_timesteps: int | None
    ) -> TerminationConfig:
        """The team preset: play until every player of one team is dead.

        Args:
            opponents: Number of players of the other team
            max_timesteps: Steps before the episode is truncated (a draw)
        """
        return replace(cls.last_one_standing(opponents, max_timesteps), whole_team=True)

    @classmethod
    def kill_target(
        cls,
        kills: int = DEFAULT_KILL_TARGET,
        max_timesteps: int | None = KILL_TARGET_MAX_EPISODE_STEPS,
    ) -> TerminationConfig:
        """The kill-target preset: players respawn, and the first to a number of
        kills wins.

        Args:
            kills: Kills that win the match, for the agent or any opponent
            max_timesteps: Steps before the episode is truncated, which the player
                with the most kills wins
        """
        return cls(
            max_timesteps=max_timesteps,
            max_deaths=None,
            target_kills=kills,
            any_player=True,
        )

    def __post_init__(self) -> None:
        """Validate configuration values."""
        if self.max_timesteps is not None and self.max_timesteps <= 0:
            raise ValueError("max_timesteps must be positive or None")
        if self.max_deaths is not None and self.max_deaths <= 0:
            raise ValueError("max_deaths must be positive or None")
        if self.max_opponent_deaths is not None and self.max_opponent_deaths <= 0:
            raise ValueError("max_opponent_deaths must be positive or None")
        if self.target_kills is not None and self.target_kills <= 0:
            raise ValueError("target_kills must be positive or None")
        if self.target_score_diff is not None and self.target_score_diff <= 0:
            raise ValueError("target_score_diff must be positive or None")
        if self.last_standing and (
            self.max_deaths != 1 or self.max_opponent_deaths is None
        ):
            raise ValueError(
                "last_standing needs max_deaths 1 and max_opponent_deaths set"
            )
        if self.whole_team and not self.last_standing:
            raise ValueError("whole_team needs last_standing")
        if self.any_player and (
            self.target_kills is None
            or self.last_standing
            or self.max_deaths is not None
            or self.max_opponent_deaths is not None
            or self.target_score_diff is not None
        ):
            raise ValueError(
                "any_player needs target_kills, and no last_standing, max_deaths, "
                "max_opponent_deaths or target_score_diff"
            )


class TerminationTracker:
    """Tracks episode statistics for termination decisions.

    This class maintains running counts of deaths, kills, and timesteps
    for the current episode, and provides methods to check termination
    conditions and report termination reasons.

    Usage:
        tracker = TerminationTracker(config)
        tracker.reset()

        # In step loop:
        tracker.update(current_stats, previous_stats, opponent_ids)
        terminated, truncated = tracker.check_termination(game_state)
        reason = tracker.get_termination_reason(terminated, truncated)
    """

    def __init__(self, config: TerminationConfig | None = None):
        """Initialize the termination tracker.

        Args:
            config: Termination configuration. Uses defaults if not provided.
        """
        self.config = config or TerminationConfig()
        self._episode_timesteps: int = 0
        self._episode_deaths: int = 0
        self._episode_kills: int = 0
        self._episode_opponent_deaths: int = 0
        self._teammate_dead: bool = False
        self._best_opponent_kills: int = 0
        self._last_kill_cause: KillCause | None = None
        self._last_death_cause: KillCause | None = None
        self._episode_trade: bool = False

    def reset(self) -> None:
        """Reset all counters for a new episode."""
        self._episode_timesteps = 0
        self._episode_deaths = 0
        self._episode_kills = 0
        self._episode_opponent_deaths = 0
        self._teammate_dead = False
        self._best_opponent_kills = 0
        self._last_kill_cause = None
        self._last_death_cause = None
        self._episode_trade = False

    def update_teammate(self, dead: bool) -> None:
        """Record whether the agent's teammate has died in the episode."""
        self._teammate_dead = dead

    def update_opponent_kills(self, kills: Sequence[int]) -> None:
        """Record the kills each opponent has in the episode, for any_player."""
        self._best_opponent_kills = max(kills, default=0)

    @property
    def _out(self) -> bool:
        """Whether the agent has died, with whole_team its teammate too."""
        return self._episode_deaths > 0 and (
            self._teammate_dead or not self.config.whole_team
        )

    def increment_timestep(self) -> None:
        """Increment the timestep counter."""
        self._episode_timesteps += 1

    def update_from_stats(
        self,
        current_kills: int,
        current_deaths: int,
        prev_kills: int,
        prev_deaths: int,
        current_opponent_deaths: int = 0,
        prev_opponent_deaths: int = 0,
        new_stomp_kills: int = 0,
        new_stomp_deaths: int = 0,
        new_opponent_kills: int | None = None,
    ) -> None:
        """Update episode statistics from kill/death counts.

        The kills of one step count as a stomp if any of them was one, since
        their order within the step is unknown. The same goes for deaths. A
        step's deaths with no new kill credited to any opponent count as
        `other`, when the opponents' kills are given.

        Args:
            current_kills: Agent's current total kills.
            current_deaths: Agent's current total deaths.
            prev_kills: Agent's kills at previous step.
            prev_deaths: Agent's deaths at previous step.
            current_opponent_deaths: Sum of opponent deaths (current).
            prev_opponent_deaths: Sum of opponent deaths (previous).
            new_stomp_kills: Agent's kills by stomp since the previous step.
            new_stomp_deaths: Agent's deaths by stomp since the previous step.
            new_opponent_kills: Kills credited to the opponents since the
                previous step, or None if unknown (the deaths then count as
                arrow deaths unless one was a stomp).
        """
        # Calculate deltas
        new_kills = current_kills - prev_kills
        new_deaths = current_deaths - prev_deaths
        new_opponent_deaths = current_opponent_deaths - prev_opponent_deaths

        # Update episode totals
        self._episode_kills += new_kills
        self._episode_deaths += new_deaths
        self._episode_opponent_deaths += new_opponent_deaths
        if new_kills > 0:
            self._last_kill_cause = "stomp" if new_stomp_kills > 0 else "arrow"
        if new_deaths > 0:
            if new_stomp_deaths > 0:
                self._last_death_cause = "stomp"
            elif new_opponent_kills == 0:
                self._last_death_cause = "other"
            else:
                self._last_death_cause = "arrow"
        if new_deaths > 0 and new_opponent_deaths > 0:
            self._episode_trade = True

    def check_termination(self, is_game_over: bool = False) -> tuple[bool, bool]:
        """Check if episode should terminate.

        A termination condition wins over the time limit: an episode whose
        last step both meets a condition and reaches max_timesteps is
        terminated, not truncated.

        Returns:
            Tuple of (terminated, truncated):
            - terminated: True if episode ended naturally
            - truncated: True if episode was cut short (max timesteps)
        """
        if self._termination_condition(is_game_over) is not None:
            return True, False
        max_timesteps = self.config.max_timesteps
        if max_timesteps is not None and self._episode_timesteps >= max_timesteps:
            return False, True
        return False, False

    def _termination_condition(self, is_game_over: bool) -> str | None:
        """The first termination condition met, in priority order, if any."""
        config = self.config
        if (
            config.max_deaths is not None
            and self._episode_deaths >= config.max_deaths
            and self._out
        ):
            return "max_deaths"
        if (
            config.max_opponent_deaths is not None
            and self._episode_opponent_deaths >= config.max_opponent_deaths
        ):
            return "opponent_deaths"
        if (
            config.any_player
            and config.target_kills is not None
            and self._best_opponent_kills >= config.target_kills
        ):
            return "opponent_target_kills"
        if (
            config.target_kills is not None
            and self._episode_kills >= config.target_kills
        ):
            return "target_kills"
        if config.target_score_diff is not None:
            score_diff = self._episode_kills - self._episode_deaths
            if abs(score_diff) >= config.target_score_diff:
                return "score_diff"
        if config.use_game_over_signal and is_game_over:
            return "game_over"
        return None

    def get_termination_reason(self, terminated: bool, truncated: bool) -> str | None:
        """Get human-readable termination reason.

        Args:
            terminated: Whether episode terminated naturally.
            truncated: Whether episode was truncated.

        Returns:
            String describing why episode ended, or None if still running.
            A terminated episode no other condition explains ended on the
            game's own signal ("game_over").
        """
        if terminated:
            return self._termination_condition(is_game_over=False) or "game_over"
        if truncated:
            return "max_timesteps"
        return None

    @property
    def episode_timesteps(self) -> int:
        """Get current episode timestep count."""
        return self._episode_timesteps

    @property
    def episode_deaths(self) -> int:
        """Get current episode death count."""
        return self._episode_deaths

    @property
    def episode_kills(self) -> int:
        """Get current episode kill count."""
        return self._episode_kills

    @property
    def episode_opponent_deaths(self) -> int:
        """Get current episode opponent death count."""
        return self._episode_opponent_deaths

    @property
    def outcome(self) -> Outcome:
        """The episode's outcome: see `episode_outcome`, or with `last_standing`
        a loss if the agent died, a win if every opponent did, else a draw. With
        `whole_team` the agent's team is judged so, and both teams going out in
        one step is a draw. With `any_player` a loss if an opponent has
        `target_kills` kills, else a win, loss or draw as the agent has more, fewer
        or as many kills as the opponent with the most."""
        if self.config.any_player:
            return self._kill_target_outcome()
        if not self.config.last_standing:
            return episode_outcome(self._episode_kills, self._episode_deaths)
        needed = self.config.max_opponent_deaths
        won = needed is not None and self._episode_opponent_deaths >= needed
        if self._out:
            return "draw" if won and self.config.whole_team else "loss"
        return "win" if won else "draw"

    def _kill_target_outcome(self) -> Outcome:
        """The outcome of a kill-target match: an opponent at the target decides it
        even when the agent got there in the same step, as a one-life trade does."""
        target, best = self.config.target_kills, self._best_opponent_kills
        if (target is not None and best >= target) or best > self._episode_kills:
            return "loss"
        return "win" if self._episode_kills > best else "draw"

    @property
    def episode_cause(self) -> KillCause | None:
        """What decided the episode: the agent's last kill in a win, its last
        death in a loss, and None in a draw or a win without a kill. A kill-target
        match lost without dying, to an opponent that killed others, has None too."""
        match self.outcome:
            case "win":
                return self._last_kill_cause
            case "loss":
                return self._last_death_cause
            case "draw":
                return None

    @property
    def episode_trade(self) -> bool:
        """Whether the agent and an opponent died in the same step."""
        return self._episode_trade

    def get_episode_stats(self) -> dict[str, int]:
        """Get all episode statistics as a dictionary.

        Returns:
            Dictionary with timesteps, deaths, kills, and opponent_deaths.
        """
        return {
            "episode_timesteps": self._episode_timesteps,
            "episode_deaths": self._episode_deaths,
            "episode_kills": self._episode_kills,
            "episode_opponent_deaths": self._episode_opponent_deaths,
        }
