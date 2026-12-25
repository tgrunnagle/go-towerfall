"""Scenarios and the scenario deck: the maps and room settings a run's rooms draw.

A **scenario** is a map plus room settings: item drops on or off, sudden death on
or off, and jump pads, spikes and crumbling platforms each on or off. Each of those
five on/off settings is a **switch**. A run's `ScenarioSpec` lists the maps it
allows and, for each switch, `on`, `off` or `either`. A hazard switch varies only
on a map whose layout has that hazard (`J`, `S`, `C` in `GET /api/maps`), so no
two scenarios are the same game: on a map without spikes every scenario has
spikes on, as the server creates the room.

The **scenario deck** deals the scenarios a run allows in a shuffled order that
gives each map an equal share: it deals maps in rounds of one card per map, in a
new shuffled order each round, and each map has its own pile of its scenarios,
dealt without replacement and reshuffled when empty. With every switch `either`
on the eight shipped maps, the six maps without hazards have 4 scenarios each,
Cloud Castle 8 and the Foundry 32, so every 256 cards hold each of the Foundry's
once, each of Cloud Castle's 4 times and each other map's 8 times.

Nothing here talks to the server: the env passes the maps' layouts in.
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from bot.models.constants import (
    FEATURE_CRUMBLING_PLATFORMS,
    FEATURE_JUMP_PADS,
    FEATURE_SPIKES,
)
from bot.models.room_settings import (
    MAX_ITEM_DROP_INTERVAL_SEC,
    MAX_LAVA_DELAY_SEC,
    RoomSettings,
    check_names,
)

MAP_TYPES: tuple[str, ...] = (
    "cloud_castle",
    "default",
    "foundry",
    "hourglass",
    "keep",
    "sky_islands",
    "switchback",
    "tower_1",
)
"""Every shipped map, as `mapType` names it: the files of the backend's
`game_maps/meta/`. A test compares the two, so a map added there fails until it is
added here."""

HAZARD_CELLS: dict[str, str] = {
    FEATURE_JUMP_PADS: "J",
    FEATURE_SPIKES: "S",
    FEATURE_CRUMBLING_PLATFORMS: "C",
}
"""Each hazard switch and the layout cell of that hazard."""

SWITCHES: tuple[str, ...] = (
    "item_drops",
    "sudden_death",
    FEATURE_JUMP_PADS,
    FEATURE_SPIKES,
    FEATURE_CRUMBLING_PLATFORMS,
)
"""The five switches, in the order a scenario lists them."""

DEFAULT_SCENARIO_EPISODES: int = 20
"""Episodes a room plays in one scenario before it takes the next card."""

SwitchValue = Literal["on", "off", "either"]

_DECK_STREAM: int = 3
"""Keeps the deck's draws apart from the room seeds and the seat draws."""


class ScenarioSpec(BaseModel):
    """The scenarios a run allows: its maps, and for each switch `on`, `off` or
    `either`.

    YAML reads a bare `on` or `off` as a boolean, so true and false are taken as
    `on` and `off`.

    Attributes:
        maps: The maps (None: every map of `GET /api/maps`)
        item_drops: Whether items drop
        sudden_death: Whether lava rises in every episode
        jump_pads: Whether jump pads are on, on a map that has them
        spikes: Whether spikes are on, on a map that has them
        crumbling_platforms: Whether crumbling platforms are on, on a map that
            has them
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    maps: list[str] | None = Field(None, min_length=1)
    item_drops: SwitchValue = "either"
    sudden_death: SwitchValue = "either"
    jump_pads: SwitchValue = "either"
    spikes: SwitchValue = "either"
    crumbling_platforms: SwitchValue = "either"

    @field_validator(*SWITCHES, mode="before")
    @classmethod
    def _yaml_booleans(cls, value: Any) -> Any:
        """Read YAML's bare on and off (booleans) as `on` and `off`."""
        if value is True:
            return "on"
        if value is False:
            return "off"
        return value

    @model_validator(mode="after")
    def _check_maps(self) -> ScenarioSpec:
        if self.maps is not None:
            check_names("maps", self.maps, MAP_TYPES, "a map")
        return self

    def without_sudden_death(self) -> ScenarioSpec:
        """The same scenarios with sudden death off, for rooms whose players
        respawn."""
        return self.model_copy(update={"sudden_death": "off"})


@dataclass(frozen=True)
class Scenario:
    """A map plus the five switches a room is created with.

    A hazard switch is on for a map without that hazard, as the room has it on.
    """

    map_type: str
    item_drops: bool
    sudden_death: bool
    jump_pads: bool = True
    spikes: bool = True
    crumbling_platforms: bool = True

    @classmethod
    def from_room_settings(cls, settings: RoomSettings, map_type: str) -> Scenario:
        """The scenario of a room created with fixed room settings on a map."""
        return cls(
            map_type,
            settings.item_drops,
            settings.sudden_death,
            *(f not in settings.disabled_features for f in HAZARD_CELLS),
        )

    @property
    def disabled_features(self) -> list[str]:
        """The hazards this scenario turns off, as `disabledFeatures` lists them."""
        return [feature for feature in HAZARD_CELLS if not getattr(self, feature)]

    def as_info(self) -> dict[str, Any]:
        """The scenario as an episode's info holds it: the map and the switches."""
        return {"map": self.map_type, **{s: getattr(self, s) for s in SWITCHES}}

    @classmethod
    def from_info(cls, info: Mapping[str, Any]) -> Scenario:
        """The scenario an episode's info holds, as `as_info` writes it."""
        return cls(info["map"], *(bool(info[s]) for s in SWITCHES))


class ScenarioSettings(BaseModel):
    """What a run's rooms draw their scenarios from: a `ScenarioSpec`, and the
    item and lava settings of every scenario that has items or sudden death.

    Attributes:
        spec: The scenarios the run allows
        item_kinds: The kinds that drop (None: every kind); needs item_drops on
            or either
        item_drop_interval_sec: Seconds between an item taken and the next one
            (None: the server's 10); needs item_drops on or either
        lava_delay_sec: Seconds after each reset at which the lava begins to rise
            (None: the server's 40); needs sudden_death on or either
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    spec: ScenarioSpec = Field(default_factory=ScenarioSpec)
    item_kinds: list[str] | None = Field(None, min_length=1)
    item_drop_interval_sec: int | None = Field(
        None, ge=1, le=MAX_ITEM_DROP_INTERVAL_SEC
    )
    lava_delay_sec: int | None = Field(None, ge=0, le=MAX_LAVA_DELAY_SEC)

    @model_validator(mode="after")
    def _check_settings(self) -> ScenarioSettings:
        """Check what needs a switch that is not off, through `RoomSettings`'
        rules for the names."""
        items = self.spec.item_drops != "off"
        if self.item_kinds is not None and not items:
            raise ValueError("item_kinds needs scenarios.item_drops on or either")
        if self.item_drop_interval_sec is not None and not items:
            raise ValueError(
                "item_drop_interval_sec needs scenarios.item_drops on or either"
            )
        if self.lava_delay_sec is not None and self.spec.sudden_death == "off":
            raise ValueError("lava_delay_sec needs scenarios.sudden_death on or either")
        # The names of the item kinds, checked as RoomSettings checks them
        RoomSettings(
            item_drops=True,
            item_kinds=self.item_kinds,
            item_drop_interval_sec=self.item_drop_interval_sec,
            sudden_death=True,
            lava_delay_sec=self.lava_delay_sec,
        )
        return self

    def room_settings(self, scenario: Scenario) -> RoomSettings:
        """The room settings of one scenario: its map and switches, with the item
        and lava settings where it has items or sudden death."""
        return RoomSettings(
            map_type=scenario.map_type,
            item_drops=scenario.item_drops,
            item_kinds=self.item_kinds if scenario.item_drops else None,
            item_drop_interval_sec=(
                self.item_drop_interval_sec if scenario.item_drops else None
            ),
            sudden_death=scenario.sudden_death,
            lava_delay_sec=self.lava_delay_sec if scenario.sudden_death else None,
            disabled_features=scenario.disabled_features,
        )


def _values(switch: SwitchValue) -> tuple[bool, ...]:
    return {"on": (True,), "off": (False,), "either": (True, False)}[switch]


def build_scenarios(
    spec: ScenarioSpec, layouts: Mapping[str, Sequence[str]]
) -> dict[str, list[Scenario]]:
    """Every scenario the spec allows, by map, in sorted map order.

    Args:
        spec: The scenarios the run allows
        layouts: Each map's layout as `GET /api/maps` sends it, a row of cells
            per string, by map type

    Raises:
        ValueError: If the spec names a map that is not in layouts, or there are
            no maps
    """
    maps = sorted(spec.maps if spec.maps is not None else layouts)
    if not maps:
        raise ValueError("No maps to draw scenarios from")
    unknown = [m for m in maps if m not in layouts]
    if unknown:
        raise ValueError(
            f"scenarios.maps: {', '.join(unknown)} not among the server's maps "
            f"({', '.join(sorted(layouts))})"
        )
    blank = [m for m in maps if not layouts[m]]
    if blank:
        raise ValueError(
            f"No layout for {', '.join(blank)}, which scenarios need to know "
            "the maps' hazards: the game server may predate layouts; rebuild it "
            "from this checkout"
        )
    scenarios: dict[str, list[Scenario]] = {}
    for map_type in maps:
        cells = {cell for row in layouts[map_type] for cell in row}
        options = [
            _values(spec.item_drops),
            _values(spec.sudden_death),
            *(
                _values(getattr(spec, feature)) if cell in cells else (True,)
                for feature, cell in HAZARD_CELLS.items()
            ),
        ]
        scenarios[map_type] = [
            Scenario(map_type, *switches) for switches in itertools.product(*options)
        ]
    return scenarios


class ScenarioDeck:
    """Deals scenarios in rounds of one card per map, each map from its own pile.

    Each round deals every map once, in a shuffled order. A map's pile holds each
    of its scenarios once, in a shuffled order; it is dealt without replacement
    and reshuffled when empty. The order depends only on the seed.
    """

    def __init__(self, scenarios: Mapping[str, Sequence[Scenario]], seed: int) -> None:
        """Create the deck.

        Args:
            scenarios: The scenarios of each map, as `build_scenarios` gives them
            seed: The deck's seed (the env's run seed)

        Raises:
            ValueError: If there are no maps or a map has no scenarios
        """
        if not scenarios or not all(scenarios.values()):
            raise ValueError("A scenario deck needs at least one scenario per map")
        self._scenarios = {m: list(s) for m, s in scenarios.items()}
        self._maps = list(self._scenarios)
        self._rng = np.random.default_rng([seed, _DECK_STREAM])
        self._round: list[str] = []
        self._piles: dict[str, list[Scenario]] = {m: [] for m in self._maps}

    def reseeded(self, seed: int) -> ScenarioDeck:
        """A deck of the same scenarios, dealt from its start in another seed's
        order."""
        return ScenarioDeck(self._scenarios, seed)

    @property
    def size(self) -> int:
        """The number of distinct scenarios."""
        return sum(len(s) for s in self._scenarios.values())

    def deal(self) -> Scenario:
        """The next card."""
        if not self._round:
            order = self._rng.permutation(len(self._maps))
            self._round = [self._maps[i] for i in reversed(order)]
        map_type = self._round.pop()
        pile = self._piles[map_type]
        if not pile:
            scenarios = self._scenarios[map_type]
            order = self._rng.permutation(len(scenarios))
            pile.extend(scenarios[i] for i in reversed(order))
        return pile.pop()
