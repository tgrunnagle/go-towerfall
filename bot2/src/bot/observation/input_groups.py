"""Input groups: named sets of observation features that the hiding test hides
together (`bot.training.hiding_test`).

A group is a set of the names `EgocentricObservationConfig.feature_names` gives.
Every feature is in a group or in `ALWAYS_VISIBLE`: a test fails for a new one
until it is placed.
"""

import numpy as np
from numpy.typing import NDArray

from bot.models.constants import ARROW_ITEM_KINDS
from bot.observation.egocentric import (
    ARROW_FEATURES,
    DEFAULT_EGOCENTRIC_CONFIG,
    EFFECT_DURATION_SEC,
    ITEM_FEATURES,
    PLAYER_FEATURES,
    EgocentricObservationConfig,
)

NOTHING = "nothing"
"""The group that hides nothing: the baseline the others are compared with."""

_ITEMS = frozenset(f"item.{name}" for name in ITEM_FEATURES)
_POWERS = frozenset(
    {
        *(f"own.item_{kind}" for kind in ARROW_ITEM_KINDS),
        "own.shield",
        *(f"own.{effect}" for effect in EFFECT_DURATION_SEC),
        "player.has_item",
        "player.shield",
        # A player's cloak is not among its features: cloaked is its own flag.
        *(f"player.{e}" for e in EFFECT_DURATION_SEC if e in PLAYER_FEATURES),
        *(f"arrow.kind_{kind}" for kind in ARROW_ITEM_KINDS),
        "arrow.armed",
        "arrow.reach",
    }
)
_HAZARDS = frozenset({"hazard"})
_ROOM_EFFECTS = frozenset({"own.low_gravity", "own.lava_active", "own.lava_rel_y"})

INPUT_GROUPS: dict[str, frozenset[str]] = {
    NOTHING: frozenset(),
    "items": _ITEMS,
    "powers": _POWERS,
    "hazards": _HAZARDS,
    "room_effects": _ROOM_EFFECTS,
    "mechanics": _ITEMS | _POWERS | _HAZARDS | _ROOM_EFFECTS | {"player.cloaked"},
    "arrows": frozenset(f"arrow.{name}" for name in ARROW_FEATURES),
    "terrain": frozenset({"occupancy"}),
}
"""The features each group hides, by the group's name, the baseline first."""

ALWAYS_VISIBLE: frozenset[str] = frozenset(
    {
        "own.x",
        "own.y",
        "own.vx",
        "own.vy",
        "own.aim_sin",
        "own.aim_cos",
        "own.dead",
        "own.shooting",
        "own.charge",
        "own.overcharge",
        "own.cooldown",
        "own.catching",
        "own.catch_cooldown",
        "own.jump_count",
        "own.dashing",
        "own.dash_cooldown",
        "own.arrow_count",
        "own.prev_move",
        "own.prev_jump",
        "own.prev_dive",
        "own.prev_dash",
        "own.prev_shoot",
        "own.prev_aim_sin",
        "own.prev_aim_cos",
        "player.present",
        "player.rel_x",
        "player.rel_y",
        "player.vx",
        "player.vy",
        "player.aim_sin",
        "player.aim_cos",
        "player.dead",
        "player.shooting",
        "player.catching",
        "player.dashing",
        "player.committed",
        "player.charge",
        "player.arrow_count",
        "player.cooldown",
        "player.catch_cooldown",
        "player.dash_cooldown",
        "player.jump_count",
        "player.distance",
        "player.teammate",
    }
)
"""The features no group hides."""


def feature_mask(
    names: frozenset[str],
    config: EgocentricObservationConfig = DEFAULT_EGOCENTRIC_CONFIG,
) -> NDArray[np.bool_]:
    """Which values of the observation vector have one of the names, in every slot
    and cell that has it."""
    return np.array([name in names for name in config.feature_names], dtype=np.bool_)
