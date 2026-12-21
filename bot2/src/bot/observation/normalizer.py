"""The scales that normalize game state values in the observation."""

from dataclasses import dataclass


@dataclass(frozen=True)
class NormalizationConstants:
    """Constants used for normalizing game state values.

    These values are derived from the game constants in
    backend/pkg/server/constants/constants.go.
    """

    # Player max velocity in px/s (30 m/s * 20 px/m = 600 px/s)
    MAX_PLAYER_VELOCITY: float = 600.0

    # Arrow max velocity in px/s (arrows can travel faster than players)
    MAX_ARROW_VELOCITY: float = 1000.0

    # Player constants
    MAX_ARROWS: int = 4
    MAX_JUMPS: int = 2
    DASH_COOLDOWN_SEC: float = 0.5  # from the start of a dash
    CATCH_COOLDOWN_SEC: float = 0.75  # from the right click, after a missed catch

    # Arrow constants
    MAX_ARROW_POWER_TIME: float = 0.8  # seconds to reach max power
    ARROW_OVERCHARGE_BREAK_SEC: float = 1.0  # seconds past max power to a break
    ARROW_BREAK_COOLDOWN_SEC: float = 1.0  # shot cooldown a break starts


# Default constants instance for convenience
NORMALIZATION_CONSTANTS = NormalizationConstants()
