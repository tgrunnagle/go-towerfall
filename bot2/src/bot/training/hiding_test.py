"""The hiding test: which parts of its observation a model uses.

A model plays 1v1 matches, of one life or to a kill target, against an unmodified
copy of itself while one **input group** of its own observation is set to 0
(`bot.observation.input_groups`).
The copy sees everything. A group the model relies on costs it matches, so its
decisive win rate falls below that of the `nothing` group, which hides nothing. That
row, not 50%, is the baseline: a trade is the agent's loss, so a model does not win
exactly half of its matches against itself.

Every group plays the same number of matches, dealt evenly over the maps with every
switch `either`. Each plays its own rooms, seeded from the run's seed and the group's
place among the groups, so a group's row does not depend on which others are played.

The test is a diagnostic: it records nothing in a registry, and no gate reads it.
"""

from __future__ import annotations

import statistics
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from stable_baselines3.common.utils import set_random_seed

from bot.gym.opponents import Opponent
from bot.gym.stepped_env import DEFAULT_MAX_EPISODE_STEPS, SteppedVecEnv
from bot.gym.termination import KILL_TARGET_MAX_EPISODE_STEPS, TerminationConfig
from bot.models import DEFAULT_TICKS_PER_STEP, TICK_MS
from bot.models.constants import ARROW_ITEM_KINDS
from bot.models.scenarios import (
    Scenario,
    ScenarioSettings,
    ScenarioSpec,
    build_scenarios,
)
from bot.observation.input_groups import INPUT_GROUPS, NOTHING, feature_mask
from bot.training.champion_gate import (
    EnvFactory,
    RoomOptions,
    play_over_maps,
    play_rooms,
)
from bot.training.opponent_pool import (
    DecisionIntervalError,
    FrozenPolicies,
    fits_step,
    fixed_model_opponent,
)
from bot.training.policy_rollout import Policy, PolicyEvaluation, newcombe_interval
from bot.training.registry import ModelRegistry
from bot.training.registry.model_metadata import first_to_label

DEFAULT_EPISODES = 1_792
"""Matches per group: 224 on each of the eight maps."""

DEFAULT_NUM_ENVS = 48


class BlindedPolicy:
    """A policy that sees 0 in place of one input group.

    It also counts, from the full observation, how often items came up.

    Attributes:
        decisions: Decisions counted
        item_in_room: Counted decisions with an item lying in the room
        item_held: Counted decisions with an arrow item in the player's slot
    """

    def __init__(self, policy: Policy, group: str) -> None:
        """Blind a policy.

        Args:
            policy: The policy, which is not changed
            group: A name of `INPUT_GROUPS`
        """
        self._policy = policy
        self._hidden = feature_mask(INPUT_GROUPS[group])
        self._item_present = feature_mask(frozenset({"item.present"}))
        self._item_slot = feature_mask(
            frozenset(f"own.item_{kind}" for kind in ARROW_ITEM_KINDS)
        )
        self.decisions = 0
        self.item_in_room = 0
        self.item_held = 0

    def predict(
        self,
        observation: Any,
        state: Any = None,
        episode_start: Any = None,
        deterministic: bool = False,
    ) -> tuple[np.ndarray, Any]:
        """The policy's actions for a copy of the observation without the group."""
        seen = np.array(observation)
        seen[..., self._hidden] = 0.0
        return self._policy.predict(seen, state, episode_start, deterministic)

    def count(self, observations: np.ndarray, counting: np.ndarray) -> None:
        """Count the decisions of the envs marked as counting, from their full
        observations."""
        counted = observations[counting]
        self.decisions += len(counted)
        self.item_in_room += int(counted[:, self._item_present].any(axis=1).sum())
        self.item_held += int(counted[:, self._item_slot].any(axis=1).sum())


@dataclass(frozen=True)
class HidingTestConfig:
    """How a hiding test plays.

    Attributes:
        episodes: Matches per group
        num_envs: The most rooms played at once
        seed: Seed of the scenarios, the rooms and the sampled actions
        item_drop_interval_sec: Seconds between an item taken and the next one
            (None: the server's 10)
        ticks_per_step: 20 ms ticks per server step
        max_episode_steps: Server steps before a match is cut off: a draw, or with a
            kill target the match of the player with the most kills
        kill_target: Kills that win a match, in which players respawn and which has
            no sudden death; None for one life
    """

    episodes: int = DEFAULT_EPISODES
    num_envs: int = DEFAULT_NUM_ENVS
    seed: int = 0
    item_drop_interval_sec: int | None = None
    ticks_per_step: int = DEFAULT_TICKS_PER_STEP
    max_episode_steps: int = DEFAULT_MAX_EPISODE_STEPS
    kill_target: int | None = None

    @classmethod
    def first_to(cls, kills: int, **settings: Any) -> HidingTestConfig:
        """A test of kill-target matches, at their own step limit unless the
        settings give one."""
        return cls(
            **{"max_episode_steps": KILL_TARGET_MAX_EPISODE_STEPS, **settings},
            kill_target=kills,
        )

    @property
    def match_format(self) -> str:
        """The format of its matches, for display and the report."""
        return (
            "one life" if self.kill_target is None else first_to_label(self.kill_target)
        )

    @property
    def termination_config(self) -> TerminationConfig:
        """How its matches end."""
        if self.kill_target is None:
            return TerminationConfig.one_life(self.max_episode_steps)
        return TerminationConfig.kill_target(self.kill_target, self.max_episode_steps)

    def to_dict(self) -> dict[str, Any]:
        """The settings as the report holds them, without the seed. The format is
        named only for a kill target, so a one-life report stays as it was."""
        return {
            "episodes": self.episodes,
            "num_envs": self.num_envs,
            "item_drop_interval_sec": self.item_drop_interval_sec,
            "ticks_per_step": self.ticks_per_step,
            "max_episode_steps": self.max_episode_steps,
            **(
                {}
                if self.kill_target is None
                else {
                    "match_format": self.match_format,
                    "kill_target": self.kill_target,
                }
            ),
        }


@dataclass(frozen=True)
class GroupResult:
    """One group's matches, from the side of the model that could not see it.

    Attributes:
        group: The group hidden
        wins, losses, draws: The matches by outcome
        interval: 95% Wilson interval of the decisive win rate
        median_match_sec: Median length of a match, in seconds of sim time
        step_limit_share: Share of the matches that reached the step limit
        item_pickups_per_min: Items the model took per minute of sim time, hot
            potatoes excepted
        item_in_room_share: Share of its decisions with an item in the room
        item_held_share: Share of its decisions with an arrow item in its slot
    """

    group: str
    wins: int
    losses: int
    draws: int
    interval: tuple[float, float]
    median_match_sec: float
    step_limit_share: float
    item_pickups_per_min: float
    item_in_room_share: float
    item_held_share: float

    @classmethod
    def from_matches(
        cls,
        group: str,
        evaluation: PolicyEvaluation,
        policy: BlindedPolicy,
        config: HidingTestConfig,
    ) -> GroupResult:
        """A group's result from its matches and what its policy counted."""
        step_sec = config.ticks_per_step * TICK_MS / 1000
        minutes = sum(evaluation.lengths) * step_sec / 60
        at_limit = sum(n >= config.max_episode_steps for n in evaluation.lengths)
        decisions = max(policy.decisions, 1)
        return cls(
            group=group,
            wins=evaluation.wins,
            losses=evaluation.losses,
            draws=evaluation.draws,
            interval=evaluation.decisive_win_rate_interval(),
            median_match_sec=statistics.median(evaluation.lengths) * step_sec,
            step_limit_share=at_limit / evaluation.episodes,
            item_pickups_per_min=sum(evaluation.item_pickups) / minutes,
            item_in_room_share=policy.item_in_room / decisions,
            item_held_share=policy.item_held / decisions,
        )

    @property
    def matches(self) -> int:
        return self.wins + self.losses + self.draws

    @property
    def decisive(self) -> int:
        """The decided matches: wins and losses."""
        return self.wins + self.losses

    @property
    def rate(self) -> float:
        """The decisive win rate (0 with no decided match)."""
        return self.wins / self.decisive if self.decisive else 0.0


@dataclass(frozen=True)
class GroupRow:
    """A group's result beside the `nothing` group's.

    Attributes:
        result: The group's result
        difference: Its decisive win rate minus that of `nothing` (None for
            `nothing` itself)
        difference_interval: Newcombe's 95% interval of the difference
    """

    result: GroupResult
    difference: float | None
    difference_interval: tuple[float, float] | None

    @classmethod
    def compare(cls, result: GroupResult, baseline: GroupResult) -> GroupRow:
        """The row of a group, given the result of `nothing`."""
        if result.group == NOTHING:
            return cls(result, None, None)
        return cls(
            result,
            result.rate - baseline.rate,
            newcombe_interval(
                result.wins, result.decisive, baseline.wins, baseline.decisive
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        r = self.result
        return {
            "group": r.group,
            "matches": r.matches,
            "wins": r.wins,
            "losses": r.losses,
            "draws": r.draws,
            "decisive_win_rate": r.rate,
            "interval": list(r.interval),
            "difference": self.difference,
            "difference_interval": (
                None
                if self.difference_interval is None
                else list(self.difference_interval)
            ),
            "median_match_sec": r.median_match_sec,
            "step_limit_share": r.step_limit_share,
            "item_pickups_per_min": r.item_pickups_per_min,
            "item_in_room_share": r.item_in_room_share,
            "item_held_share": r.item_held_share,
        }


@dataclass(frozen=True)
class HidingTestModel:
    """The tested model.

    Attributes:
        model_id: Its registry ID
        policy: Its policy, which is blinded for each group
        decision_steps: Its server steps per decision
        copy: Makes the opponent: a copy of the model that sees everything
    """

    model_id: str
    policy: Policy
    decision_steps: int
    copy: Callable[[], Opponent]


def load_hiding_test_model(
    registry: ModelRegistry, model_id: str, config: HidingTestConfig
) -> HidingTestModel:
    """Load the model and its copy, before any room is created.

    Raises:
        ModelNotFoundError: If the model is not in the registry
        DecisionIntervalError: If its decision_ticks is not a multiple of the
            config's ticks_per_step
        Whatever `ModelRegistry.get_sb3_model` raises for a model that cannot load
    """
    model, metadata = registry.get_sb3_model(model_id, device="cpu")
    if not fits_step(metadata.decision_ticks, config.ticks_per_step):
        raise DecisionIntervalError(
            model_id, metadata.decision_ticks, config.ticks_per_step
        )
    policies = FrozenPolicies(registry, "cpu")
    policies(model_id)
    return HidingTestModel(
        model_id,
        model,
        metadata.decision_ticks // config.ticks_per_step,
        lambda: fixed_model_opponent(policies, model_id, config.ticks_per_step),
    )


def select_groups(names: Sequence[str]) -> list[str]:
    """The groups to play, in `INPUT_GROUPS`' order: the named ones, or every one
    if none is named, and always `nothing`.

    Raises:
        ValueError: If a name is not a group
    """
    for name in names:
        if name not in INPUT_GROUPS:
            raise ValueError(
                f"Unknown input group '{name}': choose from {', '.join(INPUT_GROUPS)}"
            )
    return [g for g in INPUT_GROUPS if not names or g in names or g == NOTHING]


class HidingTest:
    """Plays a model against its copy, once per input group."""

    def __init__(
        self,
        config: HidingTestConfig,
        layouts: Mapping[str, Sequence[str]],
        model: HidingTestModel,
        server_url: str,
        env_factory: EnvFactory = SteppedVecEnv,
    ) -> None:
        """Create the test.

        Args:
            config: The matches, rooms and seed
            layouts: Each map's layout as `GET /api/maps` sends it, by map type
            model: The tested model
            server_url: The game server's HTTP URL
            env_factory: Makes the eval envs

        Raises:
            ValueError: If there are no maps, or a map has no layout
        """
        self.config = config
        spec = ScenarioSpec()
        if config.kill_target is not None:
            spec = spec.without_sudden_death()
        self.scenarios = build_scenarios(spec, layouts)
        self.model = model
        self._options = RoomOptions(
            server_url=server_url,
            ticks_per_step=config.ticks_per_step,
            max_episode_steps=config.max_episode_steps,
            termination_config=config.termination_config,
            room_name_prefix="Hiding",
            player_name="HidingBot",
            env_factory=env_factory,
            scenario_settings=ScenarioSettings(
                spec=spec, item_drop_interval_sec=config.item_drop_interval_sec
            ),
        )

    def run(
        self,
        groups: Sequence[str],
        on_row: Callable[[GroupRow], None] | None = None,
    ) -> list[GroupRow]:
        """Play each group's matches, in order.

        Args:
            groups: The groups, `nothing` first, as `select_groups` gives them
            on_row: Called with each group's row as its matches end

        Raises:
            Whatever the env raises
        """
        rows: list[GroupRow] = []
        for group in groups:
            result = self.play_group(group)
            baseline = rows[0].result if rows else result
            row = GroupRow.compare(result, baseline)
            rows.append(row)
            if on_row is not None:
                on_row(row)
        return rows

    def play_group(self, group: str) -> GroupResult:
        """Play one group's matches, split evenly over the maps."""
        policy = BlindedPolicy(self.model.policy, group)

        def play(rooms: list[list[Scenario]], seed: int) -> PolicyEvaluation:
            # Both policies sample from torch's global generator.
            set_random_seed(seed)
            return play_rooms(
                policy,
                self.model.decision_steps,
                [self.model.copy()],
                rooms,
                seed,
                self._options,
                on_decision=policy.count,
            )

        evaluation = play_over_maps(
            play,
            self.scenarios,
            self.config.episodes,
            self.config.num_envs,
            self.config.seed,
            list(INPUT_GROUPS).index(group),
        )
        return GroupResult.from_matches(group, evaluation, policy, self.config)

    def report(self, rows: Sequence[GroupRow]) -> dict[str, Any]:
        """The run as JSON: the model, seed, settings and every group's row."""
        return {
            "model_id": self.model.model_id,
            "seed": self.config.seed,
            "settings": {**self.config.to_dict(), "maps": list(self.scenarios)},
            "groups": [row.to_dict() for row in rows],
        }
