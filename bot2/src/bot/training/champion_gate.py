"""The champion gate: the cells a model must all pass to become the next champion.

A **cell** is one measured rate, its episodes, its threshold and its result. A gate
for a model with previous champions P (newest first, up to 3; none for champion 0)
has these cells, run in this order, and stops at the first cell that fails:

- **rule-based**: 1v1 against `rule_based`, decisive win rate
- **previous**: 1v1 against P[0], decisive win rate
- **older**: 1v1 against each of P[1] and P[2] that exist, decisive win rate
- **crowd**: a free-for-all against two of P[0] (two `rule_based` for champion 0),
  win rate
- **mixed crowd**: a free-for-all against P[0] and P[1], when P[1] exists, win rate
- **per map**: the main cell's episodes on each map, decisive win rate
- **per switch**: the main cell's episodes with each switch on, and with it off,
  decisive win rate

With `combinations` in its config, a gate for a model with previous champions is
instead the rule-based cell and one **combination cell** for every mix (with
repeats) of 1 to n opponents drawn from the newest m previous champions: 1v1 for
one opponent, decisive win rate, else a free-for-all, win rate. A combination's
threshold is the target of its number of opponents and of how many generations back
its newest opponent is. With `team_targets` there is also a **team cell** for every
pair of them, a 2v2 of the model and a copy of itself against the pair: the decisive
win rate of the team, whichever of its players lives. Such a gate has no per-map or
per-switch cell. Champion 0,
with nothing to combine, keeps the cells above.

With `kill_target` in its config, a gate for a model with previous champions, of
either kind, ends with one more cell: a **kill-target cell**, 1v1 against P[0] in
which players respawn and the first to a number of kills wins, decisive win rate. Its
scenarios are the gate's with sudden death off.

The **main cell** is the previous cell, or the rule-based cell for champion 0. A
hazard switch counts only the main cell's episodes on maps that have that hazard.

Each cell compares the 95% Wilson lower bound of its rate with its threshold. A cell
with no decisive episode fails. A per-switch side with no episodes, because the
switch is fixed or no map has the hazard, is skipped and does not fail.

Each cell's episodes are split evenly between the scenario deck's maps, any
remainder going to the first maps in the deck's order. Each map is played in turn,
in an eval env of that map's scenarios: its cards are dealt up front from a deck of
that map alone and split round-robin across the env's rooms, and each room plays
its cards, one episode each, so each map's share is spread evenly over its
scenarios.

`ChampionGate` runs the cells over a `CellPlayer`, which plays one map's rooms
against some opponents; `EnvCellPlayer` plays them on the stepped environment. The
gate records nothing in the registry.

`play_over_maps` (the dealing) and `play_rooms` (one eval env of rooms) are shared
with the balance evaluation (`bot.training.balance`) and the hiding test
(`bot.training.hiding_test`).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations_with_replacement
from pathlib import Path
from typing import Annotated, Any, Literal, Protocol

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from stable_baselines3.common.vec_env import VecEnv

from bot.gym.model_opponent import ModelOpponent
from bot.gym.opponents import Opponent, make_opponent
from bot.gym.stepped_env import SteppedVecEnv, derive_seed
from bot.gym.termination import (
    DEFAULT_KILL_TARGET,
    KILL_TARGET_MAX_EPISODE_STEPS,
    TerminationConfig,
)
from bot.models import DEFAULT_TICKS_PER_STEP, MAX_TICKS_PER_STEP
from bot.models.scenarios import (
    HAZARD_CELLS,
    SWITCHES,
    Scenario,
    ScenarioDeck,
    ScenarioSettings,
    ScenarioSpec,
    build_scenarios,
)
from bot.teams import TEAM_SIZE
from bot.training.lineups.seats import RULE_BASED
from bot.training.opponent_pool import (
    DecisionIntervalError,
    FrozenPolicies,
    fits_step,
    fixed_model_opponent,
)
from bot.training.policy_rollout import (
    DecisionHook,
    Policy,
    PolicyEvaluation,
    run_policy_episodes,
    wilson_interval,
)
from bot.training.registry import ModelRegistry
from bot.training.registry.model_metadata import evaluation_label

MAX_PREVIOUS = 3
"""The most previous champions a gate plays."""

MAX_COMBINED = 3
"""The most opponents a combination cell plays: a room of four players."""

ITSELF = "itself"
"""The teammate a 2v2 cell's evaluation records: a copy of the gated model."""

RateKind = Literal["decisive", "win"]
"""What a cell measures: the decisive win rate (wins over wins plus losses, 0.5 is
even in 1v1) or the win rate (wins over episodes, 1/3 is even in a free-for-all of
three)."""

CellOutcome = Literal["pass", "fail", "skipped"]


class GateConfigError(ValueError):
    """A gate config that cannot be used; the message names the file and the field."""


class GateThresholds(BaseModel):
    """The least 95% Wilson lower bound each kind of cell must reach."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    rule_based: float = Field(0.80, ge=0, le=1)
    previous: float = Field(0.55, ge=0, le=1)
    older: float = Field(0.55, ge=0, le=1)
    crowd: float = Field(0.40, ge=0, le=1)
    mixed_crowd: float = Field(0.40, ge=0, le=1)
    per_map: float = Field(0.50, ge=0, le=1)
    per_switch: float = Field(0.50, ge=0, le=1)


class GateEpisodes(BaseModel):
    """The episodes each opponent cell plays.

    Attributes:
        rule_based: The rule-based cell's, when a previous champion exists
        rule_based_main: The rule-based cell's for champion 0, when it is the main
            cell
        previous: The previous cell's
        older: Each older cell's
        crowd: The crowd cell's
        mixed_crowd: The mixed crowd cell's
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    rule_based: int = Field(224, ge=1)
    rule_based_main: int = Field(3_584, ge=1)
    previous: int = Field(3_584, ge=1)
    older: int = Field(224, ge=1)
    crowd: int = Field(224, ge=1)
    mixed_crowd: int = Field(224, ge=1)


Target = Annotated[float, Field(ge=0, le=1)]


class GateCombinations(BaseModel):
    """The combination cells: 1 to n opponents from the last m generations.

    Attributes:
        generations: m, how many of the newest previous champions are combined
        targets: The least 95% Wilson lower bound of each combination's rate. Row k
            is for k opponents (n rows), and its column g for combinations whose
            newest opponent is g generations back (m columns)
        team_targets: The same for 2v2 rooms, the gated model and a copy of itself
            against every pair from those generations: a target for each generation
            back of the pair's newest; None plays no 2v2 cell
        episodes: The episodes each combination plays, 1v1, free-for-all or 2v2
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    generations: int = Field(ge=1, le=MAX_PREVIOUS)
    targets: list[list[Target]] = Field(min_length=1, max_length=MAX_COMBINED)
    team_targets: list[Target] | None = None
    episodes: int = Field(448, ge=1)

    @model_validator(mode="after")
    def _one_target_per_generation(self) -> GateCombinations:
        for i, row in enumerate(self.targets):
            if len(row) != self.generations:
                raise ValueError(
                    f"targets[{i}]: {i + 1} opponent(s) need one target for each of "
                    f"the {self.generations} generations, got {len(row)}"
                )
        if self.team_targets is not None and len(self.team_targets) != self.generations:
            raise ValueError(
                f"team_targets: 2v2 needs one target for each of the "
                f"{self.generations} generations, got {len(self.team_targets)}"
            )
        return self

    @property
    def max_opponents(self) -> int:
        """n, the most opponents of a combination."""
        return len(self.targets)

    def cells(self, previous: Sequence[str]) -> list[GateCell]:
        """A cell for every combination of the previous champions (newest first),
        by number of opponents, those with the newest opponents first, then the
        2v2 cells."""
        combined = previous[: self.generations]
        cells = [
            GateCell(
                f"vs {count}: " + " ".join(f"g-{i + 1}" for i in backs),
                tuple(combined[i] for i in backs),
                "decisive" if count == 1 else "win",
                row[backs[0]],
                self.episodes,
            )
            for count, row in enumerate(self.targets, start=1)
            for backs in combinations_with_replacement(range(len(combined)), count)
        ]
        if self.team_targets is not None:
            cells.extend(
                GateCell(
                    "2v2: " + " ".join(f"g-{i + 1}" for i in backs),
                    tuple(combined[i] for i in backs),
                    "decisive",
                    self.team_targets[backs[0]],
                    self.episodes,
                    team=True,
                )
                for backs in combinations_with_replacement(
                    range(len(combined)), TEAM_SIZE
                )
            )
        return cells


class GateKillTarget(BaseModel):
    """The kill-target cells: 1v1 matches in which players respawn and the first to a
    number of kills wins, against the rule-based bot and the newest previous champion.

    Attributes:
        kills: Kills that win a match
        threshold: The least 95% Wilson lower bound of the decisive win rate against
            the newest previous champion
        rule_based: The same against the rule-based bot, which every model plays,
            champion 0 too; None for no such cell
        episodes: Matches each cell plays
        max_episode_steps: Server steps before a match is cut off, and the player
            with the most kills wins
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kills: int = Field(DEFAULT_KILL_TARGET, ge=1)
    threshold: Target = 0.55
    rule_based: Target | None = None
    episodes: int = Field(448, ge=1)
    max_episode_steps: int = Field(KILL_TARGET_MAX_EPISODE_STEPS, ge=1)


class GateConfig(BaseModel):
    """A champion gate's thresholds, episodes and rooms, as its YAML file gives them.

    Attributes:
        thresholds: The threshold of each kind of cell
        episodes: The episodes of each opponent cell
        combinations: Play every combination of the last generations in place of the
            cells against previous champions and the per-map and per-switch cells;
            None for those cells
        kill_target: Play kill-target 1v1 cells last: against the rule-based bot, if
            the block has its threshold, then against the newest previous champion,
            if there is one; None for no such cells
        scenarios: The maps and switches the cells play (`ScenarioSpec`)
        num_envs: Rooms each map's eval env plays at once (at most its episodes)
        max_episode_steps: Server steps before an episode is a draw
        ticks_per_step: 20 ms ticks per server step of the rooms; every model
            plays at its own decision interval, which this must divide
        seed: Seed of the decks, the rooms and the gated model's sampled actions
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    thresholds: GateThresholds = Field(default_factory=GateThresholds)
    episodes: GateEpisodes = Field(default_factory=GateEpisodes)
    combinations: GateCombinations | None = None
    kill_target: GateKillTarget | None = None
    scenarios: ScenarioSpec = Field(default_factory=ScenarioSpec)
    num_envs: int = Field(16, ge=1)
    max_episode_steps: int = Field(750, ge=1)
    ticks_per_step: int = Field(DEFAULT_TICKS_PER_STEP, ge=1, le=MAX_TICKS_PER_STEP)
    seed: int = Field(0, ge=0)


def load_gate_config(path: str | Path) -> GateConfig:
    """Read and validate a gate config file, with `yaml.safe_load`.

    Raises:
        GateConfigError: If the file is not valid YAML or not a valid gate
            config; the message names the file and the field
        OSError: If the file cannot be read
    """
    path = Path(path)
    try:
        values = yaml.safe_load(path.read_bytes())
    except yaml.YAMLError as e:
        raise GateConfigError(f"{path}: not valid YAML: {e}") from e
    try:
        return GateConfig.model_validate(values or {})
    except ValidationError as e:
        raise GateConfigError(f"{path}: {e}") from e


@dataclass(frozen=True)
class GateCell:
    """One cell of a gate, before it is run.

    Attributes:
        name: The cell, as the report names it
        opponents: Who plays each opponent seat: one is 1v1, more a free-for-all
        rate_kind: The rate it measures
        threshold: The least lower bound that passes
        episodes: Episodes it plays; None for a per-map or per-switch cell, which
            takes the main cell's
        map_type: The map of a per-map cell
        switch: The switch of a per-switch cell
        side: Whether a per-switch cell counts the switch on or off
        team: Whether it is 2v2, the gated model with a copy of itself against the
            opponents
        kill_target: The kills and step limit of a kill-target cell, else None
    """

    name: str
    opponents: tuple[str, ...]
    rate_kind: RateKind
    threshold: float
    episodes: int | None = None
    map_type: str | None = None
    switch: str | None = None
    side: bool | None = None
    team: bool = False
    kill_target: GateKillTarget | None = None

    @property
    def label(self) -> str:
        """Who it plays, for display."""
        return evaluation_label(self.opponents, self.teammate, self.kills)

    @property
    def kills(self) -> int | None:
        """The kills that win a match of a kill-target cell, else None."""
        return None if self.kill_target is None else self.kill_target.kills

    @property
    def teammate(self) -> str | None:
        """The teammate its evaluation records, in 2v2."""
        return ITSELF if self.team else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "opponents": list(self.opponents),
            **({"team": True} if self.team else {}),
            **(
                {}
                if self.kill_target is None
                else {
                    "kill_target": self.kill_target.kills,
                    "max_episode_steps": self.kill_target.max_episode_steps,
                }
            ),
            "rate": self.rate_kind,
            "threshold": self.threshold,
            "episodes": self.episodes,
        }


@dataclass(frozen=True)
class CellResult:
    """One cell's measured rate and its result.

    Attributes:
        cell: The cell
        episodes: Episodes it counted
        wins: Of those, won
        losses: Lost
        draws: Drawn
        rate: The rate it measures
        lower_bound: The 95% Wilson lower bound of the rate
        outcome: pass, fail, or skipped (a per-switch side with no episodes)
    """

    cell: GateCell
    episodes: int
    wins: int
    losses: int
    draws: int
    rate: float
    lower_bound: float
    outcome: CellOutcome

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.cell.to_dict(),
            "episodes": self.episodes,
            "wins": self.wins,
            "losses": self.losses,
            "draws": self.draws,
            "value": self.rate,
            "lower_bound": self.lower_bound,
            "result": self.outcome,
        }


@dataclass(frozen=True)
class GateResult:
    """A gate's run: the cells it ran, in order, and the cells it did not run.

    Attributes:
        model_id: The gated model
        previous: The previous champions, newest first
        cells: The results of the cells run, the last a failure if any failed
        not_run: The cells after the first failure
    """

    model_id: str
    previous: tuple[str, ...]
    cells: list[CellResult]
    not_run: list[GateCell]

    @property
    def passed(self) -> bool:
        """Whether every cell passed or was skipped."""
        return not self.not_run and all(c.outcome != "fail" for c in self.cells)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "previous": list(self.previous),
            "result": "pass" if self.passed else "fail",
            "cells": [c.to_dict() for c in self.cells],
            "not_run": [c.to_dict() for c in self.not_run],
        }


class CellPlayer(Protocol):
    """Plays one map's rooms of a cell against its opponents.

    Each room plays its scenarios, one episode each; the result holds those
    episodes, with each one's scenario. With team, the rooms are 2v2: the gated
    model and a copy of itself against the two opponents. With kill_target they are
    kill-target matches, whose scenarios have no sudden death.
    """

    def __call__(
        self,
        opponents: tuple[str, ...],
        rooms: list[list[Scenario]],
        seed: int,
        team: bool = False,
        kill_target: GateKillTarget | None = None,
    ) -> PolicyEvaluation: ...


def check_previous(model_id: str | None, previous: Sequence[str]) -> None:
    """Refuse a list of previous champions a gate cannot play.

    Args:
        model_id: The gated model, which previous must not name; None when it is
            not known yet, as a lineup spec's gate is checked before its
            snapshots exist
        previous: The previous champions, newest first

    Raises:
        ValueError: If it names more than MAX_PREVIOUS, an empty name, one twice,
            or the gated model
    """
    if len(previous) > MAX_PREVIOUS:
        raise ValueError(
            f"A gate plays at most {MAX_PREVIOUS} previous champions, got "
            f"{len(previous)}"
        )
    if any(not name for name in previous):
        raise ValueError("A previous champion has an empty name")
    if len(set(previous)) != len(previous):
        raise ValueError(f"A previous champion is named twice: {', '.join(previous)}")
    if model_id is not None and model_id in previous:
        raise ValueError(f"{model_id} cannot be its own previous champion")


def split_episodes(episodes: int, maps: Sequence[str]) -> dict[str, int]:
    """A cell's episodes split evenly between the maps, any remainder going to the
    first maps."""
    share, remainder = divmod(episodes, len(maps))
    return {m: share + (1 if i < remainder else 0) for i, m in enumerate(maps)}


def deal_rooms(
    map_type: str,
    scenarios: Sequence[Scenario],
    episodes: int,
    num_envs: int,
    seed: int,
) -> list[list[Scenario]]:
    """One map's cards for a cell, dealt up front and split round-robin across
    the rooms (at most num_envs, and no more than the episodes).

    Each room's cards are then sorted by scenario, in the order of `scenarios`,
    so a room is created again only when its scenario changes. Sorting only
    reorders each room's cards; the cards dealt to it are the same.
    """
    deck = ScenarioDeck({map_type: scenarios}, seed)
    cards = [deck.deal() for _ in range(episodes)]
    rooms = min(num_envs, episodes)
    order = {scenario: i for i, scenario in enumerate(scenarios)}
    return [sorted(cards[i::rooms], key=order.__getitem__) for i in range(rooms)]


RoomsPlayer = Callable[[list[list[Scenario]], int], PolicyEvaluation]
"""Plays one map's rooms, each its scenarios one episode each, from a seed."""


def play_over_maps(
    play: RoomsPlayer,
    scenarios: Mapping[str, Sequence[Scenario]],
    episodes: int,
    num_envs: int,
    seed: int,
    index: int,
) -> PolicyEvaluation:
    """Play episodes split evenly between the maps, each map in turn.

    Each map's share (`split_episodes`) is dealt into rooms (`deal_rooms`) from a
    seed derived from the seed, the index and the map's place, and played with
    that seed. The same arguments deal the same rooms and seeds.

    Args:
        play: Plays one map's rooms
        scenarios: Each map's scenarios, in the deck's map order
        episodes: Episodes in all
        num_envs: The most rooms a map is played in at once
        seed: The run's seed
        index: Which set of episodes of the run this is, such as a gate's cell

    Returns:
        Every map's episodes, in map order
    """
    evaluation = PolicyEvaluation()
    shares = split_episodes(episodes, list(scenarios))
    for map_index, (map_type, share) in enumerate(shares.items()):
        if share == 0:
            continue
        map_seed = derive_seed(seed, index, map_index)
        rooms = deal_rooms(map_type, scenarios[map_type], share, num_envs, map_seed)
        _extend(evaluation, play(rooms, map_seed))
    return evaluation


def _extend(evaluation: PolicyEvaluation, more: PolicyEvaluation) -> None:
    for f in dataclasses.fields(PolicyEvaluation):
        getattr(evaluation, f.name).extend(getattr(more, f.name))


def _select(evaluation: PolicyEvaluation, keep: list[bool]) -> PolicyEvaluation:
    """The episodes of an evaluation that keep marks."""
    return PolicyEvaluation(
        **{
            f.name: [
                v for v, k in zip(getattr(evaluation, f.name), keep, strict=True) if k
            ]
            for f in dataclasses.fields(PolicyEvaluation)
        }
    )


def judge(cell: GateCell, evaluation: PolicyEvaluation) -> CellResult:
    """A cell's result from its episodes."""
    decisive = evaluation.wins + evaluation.losses
    if cell.rate_kind == "decisive":
        rate = evaluation.decisive_win_rate
        lower_bound = wilson_interval(evaluation.wins, decisive)[0]
    else:
        rate = evaluation.win_rate
        lower_bound = wilson_interval(evaluation.wins, evaluation.episodes)[0]
    outcome: CellOutcome
    if cell.switch is not None and evaluation.episodes == 0:
        outcome = "skipped"
    elif decisive == 0:
        outcome = "fail"
    else:
        outcome = "pass" if lower_bound >= cell.threshold else "fail"
    return CellResult(
        cell=cell,
        episodes=evaluation.episodes,
        wins=evaluation.wins,
        losses=evaluation.losses,
        draws=evaluation.draws,
        rate=rate,
        lower_bound=lower_bound,
        outcome=outcome,
    )


class ChampionGate:
    """Runs a gate's cells, in order, over a `CellPlayer`."""

    def __init__(
        self,
        config: GateConfig,
        layouts: Mapping[str, Sequence[str]],
        play: CellPlayer,
    ) -> None:
        """Create the gate.

        Args:
            config: The thresholds, episodes, scenarios and rooms
            layouts: Each map's layout as `GET /api/maps` sends it, by map type
            play: Plays one map's rooms of a cell

        Raises:
            ValueError: If the config's scenarios name a map not in layouts, or a
                map has no layout
        """
        self.config = config
        self.scenarios = build_scenarios(config.scenarios, layouts)
        self._kill_target_scenarios = build_scenarios(
            config.scenarios.without_sudden_death(), layouts
        )
        self.hazard_maps: dict[str, set[str]] = {
            feature: {
                m for m in self.scenarios if any(cell in row for row in layouts[m])
            }
            for feature, cell in HAZARD_CELLS.items()
        }
        self._play = play

    @property
    def maps(self) -> list[str]:
        """The deck's maps, in its order."""
        return list(self.scenarios)

    def plan(self, previous: Sequence[str]) -> list[GateCell]:
        """Every cell of a gate with these previous champions, in order."""
        cells = self._last_standing_cells(previous)
        target = self.config.kill_target
        if target is None:
            return cells
        matches: list[tuple[str, str, float]] = []
        if target.rule_based is not None:
            matches.append(("rule-based kill target", RULE_BASED, target.rule_based))
        if previous:
            matches.append(("kill target", previous[0], target.threshold))
        cells.extend(
            GateCell(
                name,
                (opponent,),
                "decisive",
                threshold,
                target.episodes,
                kill_target=target,
            )
            for name, opponent, threshold in matches
        )
        return cells

    def _last_standing_cells(self, previous: Sequence[str]) -> list[GateCell]:
        """The cells of one life, last one standing and 2v2, in order."""
        thresholds, episodes = self.config.thresholds, self.config.episodes
        rule_based = GateCell(
            "rule-based",
            (RULE_BASED,),
            "decisive",
            thresholds.rule_based,
            episodes.rule_based if previous else episodes.rule_based_main,
        )
        cells = [rule_based]
        if previous and self.config.combinations is not None:
            return cells + self.config.combinations.cells(previous)
        if previous:
            main = GateCell(
                "previous",
                (previous[0],),
                "decisive",
                thresholds.previous,
                episodes.previous,
            )
            cells.append(main)
            cells.extend(
                GateCell("older", (p,), "decisive", thresholds.older, episodes.older)
                for p in previous[1:]
            )
            crowd = (previous[0], previous[0])
        else:
            main = rule_based
            crowd = (RULE_BASED, RULE_BASED)
        cells.append(GateCell("crowd", crowd, "win", thresholds.crowd, episodes.crowd))
        if len(previous) > 1:
            cells.append(
                GateCell(
                    "mixed crowd",
                    (previous[0], previous[1]),
                    "win",
                    thresholds.mixed_crowd,
                    episodes.mixed_crowd,
                )
            )
        cells.extend(
            GateCell(
                f"map {m}",
                main.opponents,
                "decisive",
                thresholds.per_map,
                map_type=m,
            )
            for m in self.maps
        )
        cells.extend(
            GateCell(
                f"{switch} {'on' if side else 'off'}",
                main.opponents,
                "decisive",
                thresholds.per_switch,
                switch=switch,
                side=side,
            )
            for switch in SWITCHES
            for side in (True, False)
        )
        return cells

    def run(
        self,
        model_id: str,
        previous: Sequence[str],
        on_cell: Callable[[CellResult], None] | None = None,
    ) -> GateResult:
        """Run the gate's cells in order, stopping at the first that fails.

        Args:
            model_id: The gated model
            previous: The previous champions, newest first
            on_cell: Called with each cell's result as it is judged

        Raises:
            ValueError: If previous cannot be played (see `check_previous`)
            Whatever the cell player raises
        """
        check_previous(model_id, previous)
        cells = self.plan(previous)
        main_index = 1 if previous else 0
        main = PolicyEvaluation()
        results: list[CellResult] = []
        for index, cell in enumerate(cells):
            if cell.episodes is not None:
                evaluation = self._play_cell(index, cell, cell.episodes)
                if index == main_index:
                    main = evaluation
            else:
                evaluation = self._main_share(main, cell)
            result = judge(cell, evaluation)
            results.append(result)
            if on_cell is not None:
                on_cell(result)
            if result.outcome == "fail":
                return GateResult(
                    model_id, tuple(previous), results, cells[index + 1 :]
                )
        return GateResult(model_id, tuple(previous), results, [])

    def _play_cell(self, index: int, cell: GateCell, episodes: int) -> PolicyEvaluation:
        """Play an opponent cell's episodes, each map in turn."""
        return play_over_maps(
            lambda rooms, seed: self._play(
                cell.opponents,
                rooms,
                seed,
                team=cell.team,
                kill_target=cell.kill_target,
            ),
            self.scenarios if cell.kill_target is None else self._kill_target_scenarios,
            episodes,
            self.config.num_envs,
            self.config.seed,
            index,
        )

    def _main_share(self, main: PolicyEvaluation, cell: GateCell) -> PolicyEvaluation:
        """The main cell's episodes a per-map or per-switch cell counts."""
        keep: list[bool] = []
        for scenario in main.scenarios:
            if scenario is None:
                keep.append(False)
            elif cell.map_type is not None:
                keep.append(scenario["map"] == cell.map_type)
            elif cell.switch is None:
                keep.append(False)
            else:
                counts = (
                    cell.switch not in HAZARD_CELLS
                    or scenario["map"] in self.hazard_maps[cell.switch]
                )
                keep.append(counts and bool(scenario[cell.switch]) == cell.side)
        return _select(main, keep)


EnvFactory = Callable[..., VecEnv]
"""Makes an eval env, with `SteppedVecEnv`'s keyword arguments."""


@dataclass(frozen=True)
class RoomOptions:
    """How `play_rooms` makes its eval env.

    Attributes:
        server_url: The game server's HTTP URL
        ticks_per_step: 20 ms ticks per server step of the rooms
        max_episode_steps: Server steps before an episode is a draw
        termination_config: How an episode ends and is judged
        room_name_prefix: Prefix of the room names
        player_name: Name prefix of the agent players
        env_factory: Makes the eval env
        scenario_settings: The item and lava settings of the rooms' scenarios
            (None: the server's)
    """

    server_url: str
    ticks_per_step: int
    max_episode_steps: int
    termination_config: TerminationConfig
    room_name_prefix: str
    player_name: str
    env_factory: EnvFactory = SteppedVecEnv
    scenario_settings: ScenarioSettings | None = None


def play_rooms(
    policy: Policy,
    decision_steps: int,
    opponents: Sequence[Opponent],
    rooms: list[list[Scenario]],
    seed: int,
    options: RoomOptions,
    teammate: Opponent | None = None,
    on_decision: DecisionHook | None = None,
) -> PolicyEvaluation:
    """Play rooms of scenarios, one episode per scenario, in one eval env, closed
    after.

    Args:
        policy: The agent
        decision_steps: Server steps per decision of the agent
        opponents: Who plays each opponent seat
        rooms: Each room's scenarios
        seed: Seed of the env
        options: The env's server, steps, episode end and names
        teammate: Who plays the agent's teammate, in 2v2 rooms with two opponents
        on_decision: Called before each decision (see `run_policy_episodes`)
    """
    env = options.env_factory(
        num_envs=len(rooms),
        http_url=options.server_url,
        seed=seed,
        ticks_per_step=options.ticks_per_step,
        decision_steps=decision_steps,
        max_episode_steps=options.max_episode_steps,
        termination_config=options.termination_config,
        opponent=opponents[0],
        extra_opponents=list(opponents[1:]),
        room_scenarios=rooms,
        room_name_prefix=options.room_name_prefix,
        player_name=options.player_name,
        **({} if teammate is None else {"teammate": teammate}),
        **(
            {}
            if options.scenario_settings is None
            else {"scenarios": options.scenario_settings}
        ),
    )
    try:
        return run_policy_episodes(
            policy, env, sum(len(r) for r in rooms), on_decision=on_decision
        )
    finally:
        env.close()


class EnvCellPlayer:
    """Plays a cell's rooms on the stepped environment (or an env like it)."""

    def __init__(
        self,
        policy: Policy,
        decision_steps: int,
        opponent: Callable[[str, int], Opponent],
        config: GateConfig,
        server_url: str,
        env_factory: EnvFactory = SteppedVecEnv,
    ) -> None:
        """Create the player.

        Args:
            policy: The gated model
            decision_steps: Server steps per decision of the gated model
            opponent: The opponent a name and a seed make
            config: The gate's rooms
            server_url: The game server's HTTP URL
            env_factory: Makes the eval env
        """
        self.policy = policy
        self.decision_steps = decision_steps
        self._opponent = opponent
        self._config = config
        self._server_url = server_url
        self._env_factory = env_factory

    def __call__(
        self,
        opponents: tuple[str, ...],
        rooms: list[list[Scenario]],
        seed: int,
        team: bool = False,
        kill_target: GateKillTarget | None = None,
    ) -> PolicyEvaluation:
        players = [self._opponent(name, seed + i) for i, name in enumerate(opponents)]
        max_steps = (kill_target or self._config).max_episode_steps
        if kill_target is not None:
            termination = TerminationConfig.kill_target(kill_target.kills, max_steps)
        elif team:
            termination = TerminationConfig.last_team_standing(len(players), max_steps)
        elif len(players) == 1:
            termination = TerminationConfig.one_life(max_steps)
        else:
            termination = TerminationConfig.last_one_standing(len(players), max_steps)
        return play_rooms(
            self.policy,
            self.decision_steps,
            players,
            rooms,
            seed,
            RoomOptions(
                server_url=self._server_url,
                ticks_per_step=self._config.ticks_per_step,
                max_episode_steps=max_steps,
                termination_config=termination,
                room_name_prefix="Gate",
                player_name="GateBot",
                env_factory=self._env_factory,
            ),
            teammate=self._itself() if team else None,
        )

    def _itself(self) -> Opponent:
        """A copy of the gated model, to play its own teammate at its interval."""
        ticks = self.decision_steps * self._config.ticks_per_step
        return ModelOpponent(
            lambda _model_id: self.policy,
            lambda _env_index, _episode: ITSELF,
            decision_ticks=lambda _model_id: ticks,
        )


def load_gate_player(
    registry: ModelRegistry,
    model_id: str,
    previous: Sequence[str],
    config: GateConfig,
    server_url: str,
    env_factory: EnvFactory = SteppedVecEnv,
) -> EnvCellPlayer:
    """Load the gated model and the previous champions, and check that each can
    play at its own decision interval, before any room is created.

    Raises:
        ModelNotFoundError: If a model is not in the registry
        DecisionIntervalError: If a model's decision_ticks is not a multiple of
            the config's ticks_per_step
        Whatever `ModelRegistry.get_sb3_model` raises for a model that cannot load
    """
    ticks_per_step = config.ticks_per_step
    model, metadata = registry.get_sb3_model(model_id, device="cpu", seed=config.seed)
    if not fits_step(metadata.decision_ticks, ticks_per_step):
        raise DecisionIntervalError(model_id, metadata.decision_ticks, ticks_per_step)
    policies = FrozenPolicies(registry, "cpu")
    for champion in previous:
        fixed_model_opponent(policies, champion, ticks_per_step)

    def opponent(name: str, seed: int) -> Opponent:
        if name == RULE_BASED:
            return make_opponent(RULE_BASED, seed)
        return fixed_model_opponent(policies, name, ticks_per_step)

    return EnvCellPlayer(
        model,
        metadata.decision_ticks // ticks_per_step,
        opponent,
        config,
        server_url,
        env_factory,
    )


def server_layouts(
    server_url: str, env_factory: Callable[..., SteppedVecEnv] = SteppedVecEnv
) -> dict[str, list[str]]:
    """Each map's layout, by map type, from the game server's `GET /api/maps`.

    Raises:
        SteppedEnvError: If the maps cannot be read, or the server sends no layouts
    """
    env = env_factory(num_envs=1, http_url=server_url)
    try:
        return env.map_layouts()
    finally:
        env.close()
