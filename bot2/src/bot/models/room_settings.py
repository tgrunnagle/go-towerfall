"""The room settings of a training run: what its stepped rooms are created with.

A run's rooms share one `RoomSettings`: the maps, item drops, item kinds, item
interval, sudden death, lava delay and disabled features. Room i of an env plays
`maps[i % len(maps)]` for the whole run, so 16 rooms on two maps have 8 on each.

`map_type` names one map and means `map_types: [map_type]`; setting both is
refused. With neither, the rooms play the `default` map. A setting left at its
default adds nothing to the create request, so a run that sets none sends the
requests it sent before these settings existed.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from bot.models.constants import (
    FEATURE_CRUMBLING_PLATFORMS,
    FEATURE_JUMP_PADS,
    FEATURE_SPIKES,
    ITEM_KINDS,
)

DEFAULT_MAP_TYPE: str = "default"
"""The map of a run that names none."""

STEPPED_ROOM_FEATURES: tuple[str, ...] = (
    FEATURE_JUMP_PADS,
    FEATURE_SPIKES,
    FEATURE_CRUMBLING_PLATFORMS,
)
"""The optional features a stepped room can turn off (the others need rounds)."""

MAX_ITEM_DROP_INTERVAL_SEC: int = 60
MAX_LAVA_DELAY_SEC: int = 60

ROOM_SETTING_FIELDS: tuple[str, ...] = (
    "map_type",
    "map_types",
    "item_drops",
    "item_kinds",
    "item_drop_interval_sec",
    "sudden_death",
    "lava_delay_sec",
    "disabled_features",
)
"""The fields of `RoomSettings`, which configs that embed them carry flat."""


class RoomSettings(BaseModel):
    """What a run's stepped rooms are created with.

    Attributes:
        map_type: The map of every room; means `map_types: [map_type]`
        map_types: The maps, spread round-robin over each env's rooms
        item_drops: Whether items drop
        item_kinds: The kinds that drop (None: every kind); needs item_drops
        item_drop_interval_sec: Seconds between an item taken and the next one
            (None: the server's 10); needs item_drops
        sudden_death: Whether lava rises in every episode
        lava_delay_sec: Seconds after each reset at which the lava begins to rise
            (None: the server's 40); needs sudden_death
        disabled_features: Hazards turned off: jump_pads, spikes,
            crumbling_platforms
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    map_type: str | None = Field(None, min_length=1)
    map_types: list[str] | None = Field(None, min_length=1)
    item_drops: bool = False
    item_kinds: list[str] | None = Field(None, min_length=1)
    item_drop_interval_sec: int | None = Field(
        None, ge=1, le=MAX_ITEM_DROP_INTERVAL_SEC
    )
    sudden_death: bool = False
    lava_delay_sec: int | None = Field(None, ge=0, le=MAX_LAVA_DELAY_SEC)
    disabled_features: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_settings(self) -> RoomSettings:
        self.check_rules()
        return self

    def check_rules(self) -> None:
        """Check the rules between the settings, naming the field of the first
        problem found.

        Raises:
            ValueError: Naming the field
        """
        if self.map_type is not None and self.map_types is not None:
            raise ValueError(
                "map_type and map_types: set one of them (map_type means "
                "map_types: [map_type])"
            )
        if self.item_kinds is not None:
            if not self.item_drops:
                raise ValueError("item_kinds needs item_drops: true")
            check_names("item_kinds", self.item_kinds, ITEM_KINDS, "an item kind")
        if self.item_drop_interval_sec is not None and not self.item_drops:
            raise ValueError("item_drop_interval_sec needs item_drops: true")
        if self.lava_delay_sec is not None and not self.sudden_death:
            raise ValueError("lava_delay_sec needs sudden_death: true")
        check_names(
            "disabled_features",
            self.disabled_features,
            STEPPED_ROOM_FEATURES,
            "a feature of a stepped room",
        )

    @property
    def maps(self) -> tuple[str, ...]:
        """The maps, in order: map_types, or map_type alone, or the default map."""
        if self.map_types is not None:
            return tuple(self.map_types)
        return (self.map_type or DEFAULT_MAP_TYPE,)

    def map_for(self, env_index: int) -> str:
        """The map of an env's room: maps round-robin over the env indices."""
        maps = self.maps
        return maps[env_index % len(maps)]

    def create_fields(self) -> dict[str, Any]:
        """The fields these settings add to `POST /api/createGame`, besides mapType.

        A setting at its default adds nothing.
        """
        fields: dict[str, Any] = {}
        if self.item_drops:
            fields["itemDrops"] = True
        if self.item_kinds is not None:
            fields["itemKinds"] = list(self.item_kinds)
        if self.item_drop_interval_sec is not None:
            fields["itemDropIntervalSec"] = self.item_drop_interval_sec
        if self.sudden_death:
            fields["suddenDeath"] = True
        if self.lava_delay_sec is not None:
            fields["lavaDelaySec"] = self.lava_delay_sec
        if self.disabled_features:
            fields["disabledFeatures"] = list(self.disabled_features)
        return fields

    def describe(self) -> str:
        """The settings in one line, for logs and the CLI."""
        parts = [f"maps {', '.join(self.maps)}"]
        if self.item_drops:
            kinds = ", ".join(self.item_kinds) if self.item_kinds else "every kind"
            interval = (
                f" every {self.item_drop_interval_sec} s"
                if self.item_drop_interval_sec is not None
                else ""
            )
            parts.append(f"item drops ({kinds}){interval}")
        if self.sudden_death:
            delay = (
                f" after {self.lava_delay_sec} s"
                if self.lava_delay_sec is not None
                else ""
            )
            parts.append(f"sudden death{delay}")
        if self.disabled_features:
            parts.append(f"off: {', '.join(self.disabled_features)}")
        return "; ".join(parts)


def check_names(
    field: str, names: list[str], known: tuple[str, ...], what: str
) -> None:
    """Refuse a name not in `known`, or one listed twice, naming the field."""
    for name in names:
        if name not in known:
            raise ValueError(
                f"{field}: {name!r} is not {what}; known: {', '.join(known)}"
            )
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        raise ValueError(f"{field}: {', '.join(repeated)} listed more than once")
