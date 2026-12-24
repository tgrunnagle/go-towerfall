"""Play whole episodes with a policy on a vector environment.

Used by the orchestrator's periodic evaluation and by `bot model evaluate`.
Episode results come from the `infos[i]["episode"]` entry the stepped
environment writes when an episode ends (return, length, kills, deaths,
outcome and its cause, trade, catches, shots, dashes, arrow and item pickups, and scenario).
The win rate is reported with a 95% Wilson score interval.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
from stable_baselines3.common.vec_env import VecEnv

from bot.training.registry.model_metadata import PlayCounts

Z_95 = 1.959963984540054
"""Standard normal quantile of a two-sided 95% interval."""


def wilson_interval(
    successes: int, trials: int, z: float = Z_95
) -> tuple[float, float]:
    """The Wilson score interval for a binomial proportion.

    Args:
        successes: Trials that succeeded (episodes won)
        trials: Trials in all (episodes completed)
        z: Standard normal quantile of the interval (95% by default)

    Returns:
        (low, high), within [0, 1]; (0.0, 1.0) when there are no trials
    """
    if trials < 0 or not 0 <= successes <= trials:
        raise ValueError(f"need 0 <= successes <= trials, got {successes}/{trials}")
    if trials == 0:
        return 0.0, 1.0
    p = successes / trials
    z2 = z * z
    denominator = 1 + z2 / trials
    centre = (p + z2 / (2 * trials)) / denominator
    half = z * math.sqrt(p * (1 - p) / trials + z2 / (4 * trials * trials))
    half /= denominator
    # The bounds are exact at the ends; rounding would leave them a hair off.
    low = 0.0 if successes == 0 else max(0.0, centre - half)
    high = 1.0 if successes == trials else min(1.0, centre + half)
    return low, high


def newcombe_interval(
    successes: int, trials: int, base_successes: int, base_trials: int
) -> tuple[float, float]:
    """Newcombe's 95% interval for the difference of two independent proportions.

    The difference is `successes / trials` minus `base_successes / base_trials`,
    and the interval combines the two Wilson intervals. A proportion without
    trials counts as 0 with the interval (0, 1), so the result is then wide.

    Returns:
        (low, high), within [-1, 1]
    """
    rate = successes / trials if trials else 0.0
    base_rate = base_successes / base_trials if base_trials else 0.0
    low, high = wilson_interval(successes, trials)
    base_low, base_high = wilson_interval(base_successes, base_trials)
    difference = rate - base_rate
    return (
        max(-1.0, difference - math.hypot(rate - low, base_high - base_rate)),
        min(1.0, difference + math.hypot(high - rate, base_rate - base_low)),
    )


class Policy(Protocol):
    """Anything with SB3's `predict` signature, such as a `PPO` model."""

    def predict(
        self,
        observation: Any,
        state: Any = None,
        episode_start: Any = None,
        deterministic: bool = False,
    ) -> tuple[np.ndarray, Any]: ...


DecisionHook = Callable[[Any, np.ndarray], None]
"""Called before each decision with every env's observation, and whether each env
is still playing an episode that counts."""


@dataclass
class PolicyEvaluation:
    """Per-episode results of a policy rollout.

    Attributes:
        rewards: Return of each episode
        lengths: Steps in each episode
        kills: Agent kills in each episode
        deaths: Agent deaths in each episode
        outcomes: Outcome of each episode ("win", "loss" or "draw"; None
            when the env did not report one)
        causes: What decided each episode ("arrow", "stomp" or "other"; None
            for a draw, and for a free-for-all won without a kill)
        trades: Whether the agent and an opponent died in the same step of each
            episode
        catches: Arrows the agent caught in each episode
        shots: Arrows the agent shot in each episode
        dashes: Dashes the agent started in each episode
        arrow_pickups: Arrows the agent picked up in each episode
        item_pickups: Items the agent took in each episode, hot potatoes excepted
        scenarios: The map and switches each episode was played with, as
            `Scenario.as_info` writes them (None when the env did not report one)
    """

    rewards: list[float] = field(default_factory=list)
    lengths: list[int] = field(default_factory=list)
    kills: list[int] = field(default_factory=list)
    deaths: list[int] = field(default_factory=list)
    outcomes: list[str | None] = field(default_factory=list)
    causes: list[str | None] = field(default_factory=list)
    trades: list[bool] = field(default_factory=list)
    catches: list[int] = field(default_factory=list)
    shots: list[int] = field(default_factory=list)
    dashes: list[int] = field(default_factory=list)
    arrow_pickups: list[int] = field(default_factory=list)
    item_pickups: list[int] = field(default_factory=list)
    scenarios: list[dict[str, Any] | None] = field(default_factory=list)

    @property
    def episodes(self) -> int:
        """Number of episodes played."""
        return len(self.rewards)

    @property
    def wins(self) -> int:
        return self.outcomes.count("win")

    @property
    def losses(self) -> int:
        return self.outcomes.count("loss")

    @property
    def draws(self) -> int:
        return self.outcomes.count("draw")

    @property
    def win_rate(self) -> float:
        """Wins over completed episodes, draws counted as not won (0 if none)."""
        return self.wins / self.episodes if self.episodes else 0.0

    def win_rate_interval(self) -> tuple[float, float]:
        """95% Wilson interval of the win rate."""
        return wilson_interval(self.wins, self.episodes)

    @property
    def decisive_win_rate(self) -> float:
        """Wins over wins plus losses, draws left out (0 if there are none)."""
        decisive = self.wins + self.losses
        return self.wins / decisive if decisive else 0.0

    def decisive_win_rate_interval(self) -> tuple[float, float]:
        """95% Wilson interval of the decisive win rate."""
        return wilson_interval(self.wins, self.wins + self.losses)

    def play_counts(self) -> PlayCounts:
        """How the episodes were decided, and what the agent did in them."""
        decided = list(zip(self.outcomes, self.causes, strict=True))
        episodes = max(self.episodes, 1)
        return PlayCounts(
            wins_by_arrow=decided.count(("win", "arrow")),
            wins_by_stomp=decided.count(("win", "stomp")),
            wins_without_kill=decided.count(("win", None)),
            losses_by_arrow=decided.count(("loss", "arrow")),
            losses_by_stomp=decided.count(("loss", "stomp")),
            losses_by_other=decided.count(("loss", "other")),
            trades=sum(self.trades),
            avg_catches=sum(self.catches) / episodes,
            avg_shots=sum(self.shots) / episodes,
            avg_dashes=sum(self.dashes) / episodes,
            avg_arrow_pickups=sum(self.arrow_pickups) / episodes,
            avg_item_pickups=sum(self.item_pickups) / episodes,
        )

    def summary(self) -> dict[str, float]:
        """Aggregate metrics over the episodes (zeros when there are none)."""
        low, high = self.win_rate_interval()
        decisive_low, decisive_high = self.decisive_win_rate_interval()
        outcome_counts = {
            "wins": self.wins,
            "losses": self.losses,
            "draws": self.draws,
            "win_rate": self.win_rate,
            "win_rate_low": low,
            "win_rate_high": high,
            "decisive_win_rate": self.decisive_win_rate,
            "decisive_win_rate_low": decisive_low,
            "decisive_win_rate_high": decisive_high,
        }
        if not self.rewards:
            return {
                **outcome_counts,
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
            **outcome_counts,
            "episodes": self.episodes,
            "avg_reward": float(np.mean(self.rewards)),
            "std_reward": float(np.std(self.rewards)),
            "avg_length": float(np.mean(self.lengths)),
            "total_kills": int(np.sum(self.kills)),
            "total_deaths": int(np.sum(self.deaths)),
            "avg_kills": avg_kills,
            "avg_deaths": avg_deaths,
            # From totals: a one-life episode holds at most one death, so
            # average deaths floored at 1 would always be 1.
            "kd_ratio": sum(self.kills) / max(sum(self.deaths), 1),
        }


def run_policy_episodes(
    policy: Policy,
    env: VecEnv,
    episodes: int,
    deterministic: bool = False,
    on_decision: DecisionHook | None = None,
) -> PolicyEvaluation:
    """Play `episodes` whole episodes with a policy, from a fresh reset.

    The episodes are shared out evenly between the envs, and each env's
    count is its first episodes to end. Counting whichever episodes end
    first across all envs would favour short episodes (deaths and kills
    over draws) and bias the win rate.

    Args:
        policy: The policy choosing actions
        env: The vector environment; its own episode limit ends each episode
        episodes: Episodes to complete
        deterministic: Take the policy's most likely action instead of
            sampling one
        on_decision: Called before each decision. An env that has played its
            share plays on until the others have, and is marked as not counting

    Returns:
        The results of the counted episodes, in the order they ended
    """
    num_envs = env.num_envs
    quotas = [
        episodes // num_envs + (1 if i < episodes % num_envs else 0)
        for i in range(num_envs)
    ]
    counted = [0] * num_envs
    result = PolicyEvaluation()
    observations = env.reset()
    while result.episodes < episodes:
        if on_decision is not None:
            on_decision(observations, np.less(counted, quotas))
        actions, _ = policy.predict(observations, deterministic=deterministic)
        observations, _, dones, infos = env.step(actions)
        for i, (done, info) in enumerate(zip(dones, infos, strict=True)):
            if not done or counted[i] >= quotas[i]:
                continue
            counted[i] += 1
            episode = info.get("episode", {})
            result.rewards.append(float(episode.get("r", 0.0)))
            result.lengths.append(int(episode.get("l", 0)))
            result.kills.append(int(episode.get("kills", 0)))
            result.deaths.append(int(episode.get("deaths", 0)))
            outcome = episode.get("outcome")
            result.outcomes.append(None if outcome is None else str(outcome))
            result.causes.append(episode.get("cause"))
            result.trades.append(bool(episode.get("trade", False)))
            result.catches.append(int(episode.get("catches", 0)))
            result.shots.append(int(episode.get("shots", 0)))
            result.dashes.append(int(episode.get("dashes", 0)))
            result.arrow_pickups.append(int(episode.get("arrow_pickups", 0)))
            result.item_pickups.append(int(episode.get("item_pickups", 0)))
            result.scenarios.append(episode.get("scenario"))
    return result
