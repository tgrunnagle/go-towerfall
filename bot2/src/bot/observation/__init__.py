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
]
