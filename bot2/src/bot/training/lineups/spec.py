"""The lineup spec: a YAML file naming everything a lineup trainer run trains with.

A spec names the run's starting model (a registry ID in the run's registry), or
the network of a new one, its lineups (one worker process each, a list of seats,
or a team lineup of one teammate seat and two opponent seats; see `seats`), which of
them play to a kill target and that target, the rooms per worker, the room settings
(maps, items, hazards and lava; see `RoomSettings`) or the scenarios its rooms draw
(see `bot.models.scenarios`), the learner's decision steps, the planned and stop
steps, the seed, the learning-rate and entropy schedules, PPO settings, the 1v1,
free-for-all and team rewards, the snapshot and checkpoint intervals, the evaluation
episodes, extra evaluations (with a teammate, in 2v2 rooms), the champion gate its
snapshots must pass, the recipe its snapshots record, and notes.

`load_spec` reads and validates what the file alone settles. `check_spec` checks
the rest against the run's registry: the models it names, their spaces, and the
stop step against the starting model's steps.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Discriminator,
    Field,
    Tag,
    ValidationError,
    model_validator,
)

from bot.config.ppo_config import NetworkConfig
from bot.gym.reward import DEFAULT_ARROWS_HELD_CAP, DEFAULT_SELF_LANDING_RADIUS_PX
from bot.gym.termination import DEFAULT_KILL_TARGET, KILL_TARGET_MAX_EPISODE_STEPS
from bot.models import DEFAULT_TICKS_PER_STEP, MAX_TICKS_PER_STEP, RoomSettings
from bot.models.room_settings import ROOM_SETTING_FIELDS
from bot.models.scenarios import (
    DEFAULT_SCENARIO_EPISODES,
    ScenarioSettings,
    ScenarioSpec,
)
from bot.teams import TEAM_SIZE
from bot.training.champion_gate import GateConfig, check_previous
from bot.training.lineups.seats import (
    LATEST,
    POOL,
    RULE_BASED,
    RULE_BASED_VARIED,
    SEAT_KEYWORDS,
    PoolSampling,
    seat_rule_based,
)
from bot.training.registry.model_metadata import RecipeVersion, first_to_label

if TYPE_CHECKING:
    from bot.training.registry import ModelMetadata, ModelRegistry

EVALUATION_KEYWORDS: tuple[str, ...] = (RULE_BASED, RULE_BASED_VARIED, LATEST)
"""What an extra evaluation may name besides a registry model: a rule-based stage,
or the model that was the run's latest when the snapshot was taken."""


SCENARIO_REPLACES: tuple[str, ...] = (
    "map_type",
    "map_types",
    "item_drops",
    "sudden_death",
    "disabled_features",
)
"""The fixed room settings that `scenarios` replaces, refused together with it."""


class LineupSpecError(ValueError):
    """A lineup spec that cannot be run; the message names the field."""


class LearningRateSchedule(BaseModel):
    """A learning rate that falls linearly from `start` to 0 at the planned steps.

    It never falls below `floor` times `start`. The fall is measured from the
    starting model's steps, so a resumed run continues on it.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    start: float = Field(
        gt=0, description="Learning rate at the starting model's steps"
    )
    floor: float = Field(
        0.1, ge=0, le=1, description="Lowest learning rate, as a fraction of start"
    )

    def value(self, steps: float, start_steps: int, planned_steps: int) -> float:
        """The learning rate at a step count."""
        return self.start * max(
            _fraction_remaining(steps, start_steps, planned_steps), self.floor
        )


class EntropySchedule(BaseModel):
    """An entropy coefficient that moves linearly from `start` to `end`.

    It reaches `end` at the planned steps, measured from the starting model's steps.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    start: float = Field(ge=0, description="Coefficient at the starting model's steps")
    end: float = Field(ge=0, description="Coefficient at the planned steps")

    def value(self, steps: float, start_steps: int, planned_steps: int) -> float:
        """The entropy coefficient at a step count."""
        return self.end + (self.start - self.end) * _fraction_remaining(
            steps, start_steps, planned_steps
        )


def _fraction_remaining(steps: float, start_steps: int, planned_steps: int) -> float:
    """The share of the planned training still ahead at a step count, at most 1."""
    return min(1.0, (planned_steps - steps) / (planned_steps - start_steps))


class PPOSettings(BaseModel):
    """PPO settings the learner trains with; each one left out keeps the starting
    model's, or for a new network takes `PPOConfig`'s default."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    n_steps: int | None = Field(None, ge=1, description="Steps per env per rollout")
    batch_size: int | None = Field(None, ge=1, description="Minibatch size")
    n_epochs: int | None = Field(None, ge=1, description="Epochs per update")
    gamma: float | None = Field(None, ge=0, le=1, description="Discount factor")
    gae_lambda: float | None = Field(None, ge=0, le=1, description="GAE lambda")
    clip_range: float | None = Field(None, gt=0, le=1, description="PPO clip range")
    vf_coef: float | None = Field(None, ge=0, description="Value loss coefficient")
    max_grad_norm: float | None = Field(None, ge=0, description="Gradient norm limit")

    def overrides(self) -> dict[str, Any]:
        """The settings the spec gives, by SB3 attribute name."""
        return self.model_dump(exclude_none=True)


class Rewards(BaseModel):
    """The reward function's settings (`RewardConfig`), for one kind of room."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kill_reward: float = 1.0
    death_penalty: float = -1.0
    timestep_penalty: float = -0.001
    stomp_kill_reward: float | None = None
    win_reward: float = 0.0
    teammate_kill_reward: float = 0.0
    item_pickup_reward: float = 0.0
    arrows_held_reward: float = Field(0.0, ge=0, allow_inf_nan=False)
    arrows_held_cap: int = Field(DEFAULT_ARROWS_HELD_CAP, ge=1)
    self_landing_penalty: float = Field(0.0, le=0, allow_inf_nan=False)
    self_landing_radius_px: float = Field(
        DEFAULT_SELF_LANDING_RADIUS_PX, gt=0, allow_inf_nan=False
    )


class TeamRewards(Rewards):
    """The reward of team lineups: as `Rewards`, but a teammate's kill earns the
    learner a quarter of the default kill reward unless the spec says otherwise,
    also when it sets other fields."""

    teammate_kill_reward: float = 0.25


class KillTargetRewards(Rewards):
    """The reward of kill-target lineups: as `Rewards`, but winning the match earns
    the learner as much as a kill unless the spec says otherwise, also when it sets
    other fields."""

    win_reward: float = 1.0


class KillTargetSettings(BaseModel):
    """How the lineups marked `kill_target` play: kill-target matches, in which
    players respawn and the first to a number of kills wins.

    Attributes:
        kills: Kills that win a match
        max_episode_steps: Server steps before a match is cut off, and the player
            with the most kills wins
        reward: The reward of these lineups' rooms, 1v1 or free-for-all
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kills: int = Field(DEFAULT_KILL_TARGET, ge=1)
    max_episode_steps: int = Field(KILL_TARGET_MAX_EPISODE_STEPS, ge=1)
    reward: KillTargetRewards = Field(default_factory=KillTargetRewards)


class ExtraEvaluation(BaseModel):
    """One more evaluation of every snapshot.

    Attributes:
        opponent: A registry model's ID, `rule_based`, `rule_based_varied` or
            `latest` (the run's latest model when the snapshot is taken)
        num_opponents: Opponents in each room; with more than one, a free-for-all,
            or with a teammate, the other team
        teammate: Who plays the learner's teammate, as `opponent` names it; its
            rooms are then 2v2, with teams, and need num_opponents 2
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    opponent: str = Field(min_length=1)
    num_opponents: int = Field(1, ge=1, le=3)
    teammate: str | None = Field(None, min_length=1)


class OpponentSamplingSpec(BaseModel):
    """Share of a `pool` seat's draws each kind of opponent plays."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    latest: float = Field(0.5, ge=0)
    earlier: float = Field(0.3, ge=0)
    rule_based: float = Field(0.2, ge=0)

    @model_validator(mode="after")
    def _sum_to_one(self) -> OpponentSamplingSpec:
        if not math.isclose(
            self.latest + self.earlier + self.rule_based, 1.0, abs_tol=1e-6
        ):
            raise ValueError("opponent_sampling shares must sum to 1")
        return self

    def to_sampling(self) -> PoolSampling:
        return PoolSampling(self.latest, self.earlier, self.rule_based)


class LineupGate(BaseModel):
    """The champion gate every snapshot of a run must pass.

    With it, the gate replaces the snapshot evaluations, and a passing snapshot
    stops the run.

    Attributes:
        config: The gate's thresholds, episodes, scenarios and rooms
        previous: The previous champions' registry IDs, newest first, at most 3;
            none for champion 0
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    config: GateConfig = Field(default_factory=GateConfig)
    previous: list[str] = Field(default_factory=list)


Seat = list[str]


class TeamLineup(BaseModel):
    """A lineup whose rooms have teams, two against two: the learner and the player
    of its teammate seat against the players of its two opponent seats.

    Attributes:
        teammates: The teammate seat, the only one
        opponents: The two opponent seats
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    teammates: list[Seat] = Field(default_factory=list)
    opponents: list[Seat]

    @model_validator(mode="before")
    @classmethod
    def _no_kill_target(cls, value: Any) -> Any:
        if isinstance(value, dict) and "kill_target" in value:
            if not {"teammates", "opponents"} & value.keys():
                raise ValueError(
                    "seats: missing; a kill-target lineup is "
                    "{seats: [seat, ...], kill_target: true}"
                )
            raise ValueError(
                "kill_target: a 2v2 lineup cannot play to a kill target; its rooms "
                "play until one team is out"
            )
        return value


class SeatLineup(BaseModel):
    """A lineup of opponent seats written as a mapping, which can say that its rooms
    play to the spec's kill target.

    Attributes:
        seats: The opponent seats, as a lineup written as a list has them
        kill_target: Whether its rooms play to the kill target of the spec's
            `kill_target` block, rather than one life or last one standing
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    seats: list[Seat]
    kill_target: bool = False


def _lineup_kind(value: Any) -> str:
    """Which form a lineup takes: a mapping with `seats`, any other mapping for a
    team lineup, else a list of seats."""
    if isinstance(value, SeatLineup) or (isinstance(value, dict) and "seats" in value):
        return "seats_mapping"
    return "team" if isinstance(value, dict | TeamLineup) else "list"


Lineup = Annotated[
    Annotated[list[Seat], Tag("list")]
    | Annotated[SeatLineup, Tag("seats_mapping")]
    | Annotated[TeamLineup, Tag("team")],
    Discriminator(_lineup_kind),
]
"""A lineup: a list of seats (one is 1v1, more a free-for-all), the same as a mapping
that can set a kill target, or a team lineup."""


def opponent_seats(lineup: Lineup) -> list[Seat]:
    """A lineup's opponent seats, in order."""
    if isinstance(lineup, TeamLineup):
        return lineup.opponents
    return lineup.seats if isinstance(lineup, SeatLineup) else lineup


def plays_kill_target(lineup: Lineup) -> bool:
    """Whether a lineup's rooms play to the spec's kill target."""
    return isinstance(lineup, SeatLineup) and lineup.kill_target


def teammate_seats(lineup: Lineup) -> list[Seat]:
    """A lineup's teammate seats: the one of a team lineup, else none."""
    return lineup.teammates if isinstance(lineup, TeamLineup) else []


def lineup_seats(lineup: Lineup) -> list[tuple[str, Seat]]:
    """Every seat of a lineup with where it is in the lineup (`[j]`, `.seats[j]`, or
    `.opponents[j]` and `.teammates[j]`), the opponent seats first."""
    if isinstance(lineup, SeatLineup):
        return [(f".seats[{j}]", seat) for j, seat in enumerate(lineup.seats)]
    if not isinstance(lineup, TeamLineup):
        return [(f"[{j}]", seat) for j, seat in enumerate(lineup)]
    return [(f".opponents[{j}]", seat) for j, seat in enumerate(lineup.opponents)] + [
        (f".teammates[{j}]", seat) for j, seat in enumerate(lineup.teammates)
    ]


def lineup_label(lineup: Lineup) -> str:
    """A lineup for display: its seats joined by `+`, each seat's entries by `/`;
    a team lineup labelled `2v2`, its teammate seat after `with`. It does not say
    whether the lineup plays to a kill target: see `LineupSpec.lineup_labels`."""
    seats = " + ".join("/".join(seat) for seat in opponent_seats(lineup))
    if not isinstance(lineup, TeamLineup):
        return seats
    mates = " + ".join("/".join(seat) for seat in lineup.teammates)
    return f"2v2: {seats} with {mates}"


class ImitationSettings(BaseModel):
    """How long and how strongly a new learner imitates the rule-based bot.

    Steps are counted from the learner's start, step 0.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    steps: int = Field(gt=0, description="Steps that learn from the labels alone")
    fade_steps: int = Field(
        gt=0, description="Steps after those over which the labels' weight falls to 0"
    )
    weight: float = Field(
        1.0, gt=0, description="The labels' weight in the loss as PPO's loss starts"
    )

    @property
    def end(self) -> int:
        """The step from which the labels are not used."""
        return self.steps + self.fade_steps

    def weight_at(self, step: int) -> float:
        """The labels' weight in the loss at a step."""
        faded = max(step - self.steps, 0) / self.fade_steps
        return self.weight * max(1.0 - faded, 0.0)


class LineupSpec(RoomSettings):
    """A lineup trainer run, as its spec file describes it.

    It carries the run's room settings flat, as `RoomSettings` names and checks
    them: every worker's rooms and every evaluation are created with them. Or it
    lists `scenarios`, which every worker's rooms and every evaluation draw from a
    deck (`ScenarioDeck`), a room taking a new card every `scenario_episodes` of
    its episodes. `scenarios` is refused together with the fixed settings it
    replaces (`SCENARIO_REPLACES`); `item_kinds`, `item_drop_interval_sec` and
    `lava_delay_sec` apply to every scenario with items or sudden death.

    The rooms of a lineup marked `kill_target` play kill-target matches, as the
    `kill_target` block says. They have no sudden death, whose lava would kill every
    respawning player: `either` is off for them, and `on` is refused.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    init_model_id: str | None = Field(
        None,
        min_length=1,
        description="Registry ID of the model the learner starts from; None for a "
        "new network",
    )
    network: NetworkConfig | None = Field(
        None,
        description="The new network's kind, hidden sizes and activation, without "
        "init_model_id",
    )
    imitation: ImitationSettings | None = Field(
        None,
        description="Start a new network by imitating the rule-based bot; needs a "
        "run with no init_model_id",
    )
    lineups: list[Lineup] = Field(
        min_length=1, description="The seats of each lineup's rooms"
    )
    workers_per_lineup: int = Field(
        1, ge=1, description="Worker processes each lineup's rooms are split over"
    )
    rooms_per_worker: int = Field(16, ge=1, description="Rooms each worker steps")
    decision_steps: int = Field(
        1,
        ge=1,
        description="Server steps each decision of the learner spans; every step "
        "count of the spec counts decisions",
    )
    planned_steps: int = Field(gt=0, description="Where the schedules end")
    stop_step: int = Field(
        gt=0, description="Where the run stops, counting the starting model's steps"
    )
    seed: int = Field(
        ge=0, description="The first worker's seed; each further one adds 1"
    )
    learning_rate: LearningRateSchedule
    entropy: EntropySchedule
    ppo: PPOSettings = Field(default_factory=PPOSettings)
    one_v_one_reward: Rewards = Field(default_factory=Rewards)
    free_for_all_reward: Rewards = Field(default_factory=Rewards)
    team_reward: TeamRewards = Field(
        default_factory=TeamRewards, description="The team lineups' reward"
    )
    kill_target: KillTargetSettings | None = Field(
        None,
        description="The kill target, step limit and reward of the lineups marked "
        "kill_target",
    )
    max_episode_steps: int = Field(750, ge=1, description="Steps before a draw")
    snapshot_interval: int = Field(1_000_000, ge=1)
    checkpoint_interval: int = Field(2_000_000, ge=1)
    eval_episodes: int = Field(200, ge=1)
    extra_evaluations: list[ExtraEvaluation] = Field(default_factory=list)
    opponent_sampling: OpponentSamplingSpec = Field(
        default_factory=OpponentSamplingSpec
    )
    notes: str | None = None
    scenarios: ScenarioSpec | None = Field(
        None, description="The scenarios the rooms draw; refused with fixed settings"
    )
    scenario_episodes: int = Field(
        DEFAULT_SCENARIO_EPISODES,
        ge=1,
        description="Episodes a room plays in a scenario before it takes a new card",
    )
    gate: LineupGate | None = Field(
        None, description="The champion gate each snapshot must pass, if any"
    )
    recipe: RecipeVersion | None = Field(
        None,
        description="The recipe version and fingerprint its snapshots record, which "
        "the champion pipeline sets; None for a run without one",
    )

    @model_validator(mode="after")
    def _check_settings(self) -> LineupSpec:
        """`RoomSettings`' rules, or with scenarios, those of `ScenarioSettings`.

        Overrides the check `RoomSettings` makes: with scenarios, the item and
        lava settings need a switch that is not off rather than item_drops or
        sudden_death, which scenarios replaces.
        """
        if self.scenarios is None:
            if "scenario_episodes" in self.model_fields_set:
                raise ValueError("scenario_episodes needs scenarios")
            self.check_rules()
            return self
        both = [name for name in SCENARIO_REPLACES if name in self.model_fields_set]
        if both:
            raise ValueError(
                f"scenarios and {', '.join(both)}: set one of them (scenarios "
                "lists the maps and the switches)"
            )
        self.scenario_settings  # noqa: B018  checks the item and lava settings
        return self

    @model_validator(mode="after")
    def _check_lineups_and_steps(self) -> LineupSpec:
        for i, lineup in enumerate(self.lineups):
            if isinstance(lineup, TeamLineup):
                shape = (len(lineup.teammates), len(lineup.opponents))
                if shape != (TEAM_SIZE - 1, TEAM_SIZE):
                    raise ValueError(
                        f"lineups[{i}]: a team lineup is 2v2: it needs "
                        f"{TEAM_SIZE - 1} teammate seat and {TEAM_SIZE} opponent "
                        f"seats, got {shape[0]} and {shape[1]}"
                    )
            elif not opponent_seats(lineup):
                raise ValueError(f"lineups[{i}]: a lineup needs at least one seat")
            for where, seat in lineup_seats(lineup):
                if not seat:
                    raise ValueError(
                        f"lineups[{i}]{where}: a seat needs at least one opponent"
                    )
                try:
                    seat_rule_based(seat)
                except ValueError as e:
                    raise ValueError(f"lineups[{i}]{where}: {e}") from e
            if plays_kill_target(lineup):
                self._check_kill_target_lineup(f"lineups[{i}]")
        for k, extra in enumerate(self.extra_evaluations):
            if extra.teammate is not None and extra.num_opponents != TEAM_SIZE:
                raise ValueError(
                    f"extra_evaluations[{k}]: teammate makes its rooms 2v2, which "
                    f"need num_opponents {TEAM_SIZE}, got {extra.num_opponents}"
                )
        if DEFAULT_TICKS_PER_STEP * self.decision_steps > MAX_TICKS_PER_STEP:
            raise ValueError(
                f"decision_steps: {self.decision_steps} server steps of "
                f"{DEFAULT_TICKS_PER_STEP} ticks is a decision every "
                f"{self.decision_ticks} ticks, above the {MAX_TICKS_PER_STEP} "
                "(1 s) a model can record"
            )
        if self.imitation is not None and self.init_model_id is not None:
            raise ValueError(
                "imitation is how a new network starts: leave it out of a run with "
                "init_model_id"
            )
        if self.stop_step > self.planned_steps:
            raise ValueError(
                f"stop_step: {self.stop_step:,} exceeds planned_steps "
                f"{self.planned_steps:,}"
            )
        return self

    def _check_kill_target_lineup(self, lineup: str) -> None:
        """Refuse a kill-target lineup without the block, or with sudden death on."""
        if self.kill_target is None:
            raise ValueError(
                f"{lineup}.kill_target: needs the spec's kill_target block, such as "
                f"kill_target: {{kills: {DEFAULT_KILL_TARGET}}}"
            )
        if self.scenarios is None:
            field, on = "sudden_death", self.sudden_death
        else:
            field = "scenarios.sudden_death"
            on = self.scenarios.sudden_death == "on"
        if on:
            raise ValueError(
                f"{field}: on, but {lineup} plays to a kill target, whose rooms have "
                "no lava: it stays until the reset and would kill every respawning "
                "player"
            )

    @model_validator(mode="after")
    def _check_start(self) -> LineupSpec:
        """A starting model or a new network, and no `latest` before a snapshot."""
        if self.init_model_id is not None:
            if self.network is not None:
                raise ValueError(
                    "network: refused together with init_model_id, whose network "
                    "the learner keeps"
                )
            return self
        if self.network is None:
            raise ValueError(
                "network: required without init_model_id, to build a new learner"
            )
        for i, lineup in enumerate(self.lineups):
            for where, seat in lineup_seats(lineup):
                if LATEST in seat:
                    raise ValueError(
                        f"lineups[{i}]{where}: {LATEST} needs init_model_id, as a "
                        "new learner has no model to play before its first snapshot"
                    )
        for k, extra in enumerate(self.extra_evaluations):
            for name, entry in (
                ("opponent", extra.opponent),
                ("teammate", extra.teammate),
            ):
                if entry == LATEST:
                    raise ValueError(
                        f"extra_evaluations[{k}].{name}: {LATEST} needs "
                        "init_model_id, as a new learner has no model before its "
                        "first snapshot"
                    )
        return self

    @model_validator(mode="after")
    def _check_gate(self) -> LineupSpec:
        if self.gate is None:
            return self
        ticks_per_step = self.gate.config.ticks_per_step
        if self.decision_ticks % ticks_per_step:
            raise ValueError(
                f"gate.config.ticks_per_step: {ticks_per_step} does not divide the "
                f"learner's {self.decision_ticks} ticks per decision"
            )
        try:
            check_previous(None, self.gate.previous)
        except ValueError as e:
            raise ValueError(f"gate.previous: {e}") from None
        return self

    @property
    def room_settings(self) -> RoomSettings:
        """The run's room settings, apart from the rest of the spec; the default
        ones with scenarios, whose rooms take theirs from `scenario_settings`."""
        if self.scenarios is not None:
            return RoomSettings()
        return RoomSettings.model_validate(
            {name: getattr(self, name) for name in ROOM_SETTING_FIELDS}
        )

    @property
    def scenario_settings(self) -> ScenarioSettings | None:
        """What the rooms draw their scenarios from, or None without scenarios."""
        if self.scenarios is None:
            return None
        return ScenarioSettings(
            spec=self.scenarios,
            item_kinds=self.item_kinds,
            item_drop_interval_sec=self.item_drop_interval_sec,
            lava_delay_sec=self.lava_delay_sec,
        )

    @property
    def kill_target_scenario_settings(self) -> ScenarioSettings | None:
        """What a kill-target lineup's rooms draw their scenarios from: the spec's,
        without sudden death and its lava delay, or None without scenarios."""
        if self.scenarios is None:
            return None
        return ScenarioSettings(
            spec=self.scenarios.without_sudden_death(),
            item_kinds=self.item_kinds,
            item_drop_interval_sec=self.item_drop_interval_sec,
        )

    @property
    def decision_ticks(self) -> int:
        """The learner's decision interval in 20 ms ticks, as its snapshots record it.

        The run's rooms always step at the default ticks per step.
        """
        return DEFAULT_TICKS_PER_STEP * self.decision_steps

    def named_models(self) -> list[tuple[str, str]]:
        """Every registry model the spec names, with the field naming it, the
        starting model first if it has one."""
        named = (
            []
            if self.init_model_id is None
            else [("init_model_id", self.init_model_id)]
        )
        for i, lineup in enumerate(self.lineups):
            for where, seat in lineup_seats(lineup):
                named.extend(
                    (f"lineups[{i}]{where}", name)
                    for name in seat
                    if name not in SEAT_KEYWORDS
                )
        for k, extra in enumerate(self.extra_evaluations):
            named.extend(
                (f"extra_evaluations[{k}].{name}", entry)
                for name, entry in (
                    ("opponent", extra.opponent),
                    ("teammate", extra.teammate),
                )
                if entry is not None and entry not in EVALUATION_KEYWORDS
            )
        if self.gate is not None:
            named.extend(
                (f"gate.previous[{k}]", model_id)
                for k, model_id in enumerate(self.gate.previous)
            )
        return named

    def lineup_labels(self) -> list[str]:
        """Each lineup for display (`lineup_label`), a kill-target one after its
        format, such as `first to 5: pool`."""
        return [
            f"{first_to_label(self.kill_target.kills)}: {lineup_label(lineup)}"
            if self.kill_target is not None and plays_kill_target(lineup)
            else lineup_label(lineup)
            for lineup in self.lineups
        ]

    def seats(self) -> list[Seat]:
        """Every seat of every lineup, teammate seats included."""
        return [seat for lineup in self.lineups for _, seat in lineup_seats(lineup)]

    def uses_pool(self) -> bool:
        """Whether a seat, an opponent's or a teammate's, draws from the pool."""
        return any(POOL in seat for seat in self.seats())

    def uses_latest(self) -> bool:
        """Whether a seat, an opponent's or a teammate's, plays the run's latest
        snapshot."""
        return any(LATEST in seat for seat in self.seats())


@dataclass(frozen=True)
class SpecFile:
    """A loaded spec and what identifies its file.

    Attributes:
        path: The file
        name: The file's name without its extension
        sha256: SHA-256 of the file's bytes, in hex
        spec: The validated spec
    """

    path: Path
    name: str
    sha256: str
    spec: LineupSpec


def load_spec(path: str | Path, name: str | None = None) -> SpecFile:
    """Read and validate a spec file, with `yaml.safe_load`.

    Args:
        path: The file
        name: The name its run's snapshots record (the file's name without its
            extension if None)

    Raises:
        LineupSpecError: If the file is not valid YAML or not a valid spec; the
            message names the file and the field
        OSError: If the file cannot be read
    """
    path = Path(path)
    data = path.read_bytes()
    try:
        values = yaml.safe_load(data)
    except yaml.YAMLError as e:
        raise LineupSpecError(f"{path}: not valid YAML: {e}") from e
    try:
        spec = LineupSpec.model_validate(values or {})
    except ValidationError as e:
        raise LineupSpecError(f"{path}: {e}") from e
    return SpecFile(path, name or path.stem, hashlib.sha256(data).hexdigest(), spec)


def check_spec(
    spec: LineupSpec,
    registry: ModelRegistry,
    *,
    init_model_id: str | None = None,
    stop_after: int | None = None,
) -> ModelMetadata | None:
    """Check a spec against the run's registry, and return the starting model's
    metadata, or None for a new network.

    Every model the spec names must be in the registry, an SB3 model with the
    learner's observation size and action dims, whose decision interval
    is a whole number of the rooms' steps (the default ticks per step), since it may
    play a seat or an evaluation, and of the gate's steps for a previous champion.
    Its network's kind, sizes and activation may differ from the learner's. The
    learner's spaces are the starting model's, or for a new network the current
    observation's and controls'. The stop step must be above the starting model's
    steps (0 for a new network) and at most the planned steps.

    Args:
        spec: The spec
        registry: The run's registry
        init_model_id: The starting model, if not the spec's
        stop_after: Steps to train from the starting model's steps, in place of
            the spec's stop step

    Raises:
        LineupSpecError: Naming the field of the first problem found
    """
    from bot.training.opponent_pool import DecisionIntervalError, fits_step
    from bot.training.registry import ModelFormat, ModelNotFoundError

    if init_model_id is not None and spec.network is not None:
        raise LineupSpecError(
            "network: refused together with --init-model-id, whose network the "
            "learner keeps"
        )
    init_model_id = init_model_id or spec.init_model_id
    others = [(f, m) for f, m in spec.named_models() if f != "init_model_id"]
    named = (
        others if init_model_id is None else [("init_model_id", init_model_id)] + others
    )

    metadata: dict[str, ModelMetadata] = {}
    for field, model_id in named:
        if model_id not in metadata:
            try:
                metadata[model_id] = registry.get_metadata(model_id)
            except ModelNotFoundError:
                raise LineupSpecError(
                    f"{field}: model {model_id!r} is not in the registry "
                    f"{registry.registry_path}"
                ) from None
            if metadata[model_id].format != ModelFormat.SB3:
                raise LineupSpecError(
                    f"{field}: model {model_id!r} is not an SB3 model"
                )
        decision_ticks = metadata[model_id].decision_ticks
        steps = [DEFAULT_TICKS_PER_STEP]
        if field.startswith("gate.") and spec.gate is not None:
            steps.append(spec.gate.config.ticks_per_step)
        for ticks_per_step in steps:
            if not fits_step(decision_ticks, ticks_per_step):
                error = DecisionIntervalError(model_id, decision_ticks, ticks_per_step)
                raise LineupSpecError(f"{field}: {error}")

    learner = _learner(spec, init_model_id, metadata)
    for field, model_id in others:
        architecture = metadata[model_id].architecture
        if architecture.observation_size != learner.observation_size:
            raise LineupSpecError(
                f"{field}: model {model_id!r} has observation size "
                f"{architecture.observation_size}, the learner "
                f"{learner.observation_size}"
            )
        if architecture.action_dims != learner.action_dims:
            raise LineupSpecError(
                f"{field}: model {model_id!r} has action dims "
                f"{architecture.action_dims}, the learner {learner.action_dims}"
            )

    steps = learner.start_steps
    stop_step = spec.stop_step if stop_after is None else steps + stop_after
    if not steps < stop_step <= spec.planned_steps:
        raise LineupSpecError(
            f"stop_step: {stop_step:,} must be above the {steps:,} steps of "
            f"{learner.name} and at most planned_steps {spec.planned_steps:,}"
        )
    return learner.start


@dataclass(frozen=True)
class _Learner:
    """What `check_spec` holds every model to: the learner's spaces and start."""

    start: ModelMetadata | None
    observation_size: int
    action_dims: list[int] | None
    start_steps: int
    name: str


def _learner(
    spec: LineupSpec,
    init_model_id: str | None,
    metadata: dict[str, ModelMetadata],
) -> _Learner:
    """The learner of a run: its starting model's, or a new network's of the
    current observation and controls."""
    if init_model_id is not None:
        start = metadata[init_model_id]
        return _Learner(
            start=start,
            observation_size=start.architecture.observation_size,
            action_dims=start.architecture.action_dims,
            start_steps=start.training_metrics.total_timesteps,
            name=init_model_id,
        )
    from bot.controls import CONTROL_DIMS
    from bot.observation.egocentric import EgocentricObservationConfig

    # LineupSpec's own check already requires it; this narrows the type.
    if spec.network is None:
        raise LineupSpecError("network: required without init_model_id")
    return _Learner(
        start=None,
        observation_size=EgocentricObservationConfig().total_size,
        action_dims=list(CONTROL_DIMS),
        start_steps=0,
        name="a new network",
    )
