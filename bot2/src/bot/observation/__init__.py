"""Observation space module for RL training.

This module provides tools for converting game state into normalized observation
vectors suitable for neural network training.
"""

from bot.observation.egocentric import (
    ARROW_FEATURES,
    ITEM_FEATURES,
    OWN_FEATURES,
    PLAYER_FEATURES,
    EgocentricObservationBuilder,
    EgocentricObservationConfig,
)
from bot.observation.map_encoder import (
    MapEncoder,
    MapEncodingConfig,
)
from bot.observation.normalizer import (
    NormalizationConstants,
    normalize_angle,
    normalize_boolean,
    normalize_position,
    normalize_velocity,
)

__all__ = [
    "ARROW_FEATURES",
    "ITEM_FEATURES",
    "OWN_FEATURES",
    "PLAYER_FEATURES",
    "EgocentricObservationBuilder",
    "EgocentricObservationConfig",
    "MapEncoder",
    "MapEncodingConfig",
    "NormalizationConstants",
    "normalize_angle",
    "normalize_boolean",
    "normalize_position",
    "normalize_velocity",
]
