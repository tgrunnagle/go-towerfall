"""The difficulty map: which bot plays each difficulty a game master can pick."""

import logging
from collections.abc import Collection
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from bot.bots.rule_based_bot import LIVE_RULE_BASED_CONFIG, RuleBasedBotConfig
from bot.training.registry import Difficulty

DIFFICULTY_MAP_FILE = "difficulties.yaml"
"""The name of the map's file, in the directory of the model registry."""

# The backend refuses these ends in a requested name, and counts them in its length
# (botDifficultyMarks in http_handlers.go)
DIFFICULTY_MARKS: dict[Difficulty, str] = {
    "easy": " (E)",
    "medium": " (M)",
    "hard": " (H)",
}

logger = logging.getLogger(__name__)


class DifficultyMapError(ValueError):
    """The file of a difficulty map cannot be used."""


class _StrictModel(BaseModel):
    """Part of a difficulty map: no unknown key, and no value converted to its type."""

    model_config = ConfigDict(
        extra="forbid", strict=True, frozen=True, allow_inf_nan=False
    )


class RuleBasedSettings(_StrictModel):
    """The fields of RuleBasedBotConfig, by default those of the live config."""

    min_charge_sec: float = Field(LIVE_RULE_BASED_CONFIG.min_charge_sec, gt=0)
    aim_error_deg: float = Field(LIVE_RULE_BASED_CONFIG.aim_error_deg, ge=0)
    standoff_px: float = Field(LIVE_RULE_BASED_CONFIG.standoff_px, gt=0)
    dodges: bool = LIVE_RULE_BASED_CONFIG.dodges

    def to_config(self) -> RuleBasedBotConfig:
        return RuleBasedBotConfig(**self.model_dump())


class RuleBasedEntry(_StrictModel):
    """A difficulty that the rule-based bot plays."""

    bot_type: Literal["rule_based"]
    rule_based: RuleBasedSettings = RuleBasedSettings()


class NeuralNetworkEntry(_StrictModel):
    """A difficulty that a model of the registry plays."""

    bot_type: Literal["neural_network"]
    model_id: str


DifficultyEntry = Annotated[
    RuleBasedEntry | NeuralNetworkEntry, Field(discriminator="bot_type")
]


class DifficultyMap(_StrictModel):
    """The bot that plays each difficulty."""

    easy: DifficultyEntry
    medium: DifficultyEntry
    hard: DifficultyEntry

    def entries(self) -> dict[Difficulty, RuleBasedEntry | NeuralNetworkEntry]:
        return {"easy": self.easy, "medium": self.medium, "hard": self.hard}


# For a service without a map file. It names no model, as there may be none
BUILT_IN_DIFFICULTY_MAP = DifficultyMap(
    easy=RuleBasedEntry(
        bot_type="rule_based",
        rule_based=RuleBasedSettings(
            min_charge_sec=0.9, aim_error_deg=12.0, dodges=False
        ),
    ),
    medium=RuleBasedEntry(bot_type="rule_based"),
    hard=RuleBasedEntry(
        bot_type="rule_based",
        rule_based=RuleBasedSettings(min_charge_sec=0.35, aim_error_deg=2.0),
    ),
)


def load_difficulty_map(path: Path | None, model_ids: Collection[str]) -> DifficultyMap:
    """Read the difficulty map, or return the built-in one if there is no file.

    Args:
        path: The map's file; None for the built-in map
        model_ids: The models that loaded, the only ones an entry may name

    Raises:
        DifficultyMapError: If there is a file, but not of a valid map. The message
            names the file, and the difficulty if the error is in one
    """
    if path is None:
        logger.info("Difficulty map: built-in, as there is no model registry")
        return BUILT_IN_DIFFICULTY_MAP
    try:
        with open(path, encoding="utf-8") as f:
            difficulty_map = DifficultyMap.model_validate(yaml.safe_load(f))
    except FileNotFoundError:
        logger.info("Difficulty map: built-in, as there is no %s", path)
        return BUILT_IN_DIFFICULTY_MAP
    except ValidationError as e:
        problems = "; ".join(
            f"{_key(error['loc'])}: {error['msg']}" for error in e.errors()
        )
        raise DifficultyMapError(f"{path}: {problems}") from e
    except (OSError, yaml.YAMLError, ValueError) as e:
        raise DifficultyMapError(f"{path}: cannot be read: {e}") from e

    for difficulty, entry in difficulty_map.entries().items():
        if isinstance(entry, NeuralNetworkEntry) and entry.model_id not in model_ids:
            raise DifficultyMapError(
                f"{path}: {difficulty}.model_id: Model '{entry.model_id}' is not loaded"
            )
    logger.info("Difficulty map: %s", path)
    return difficulty_map


def _key(loc: tuple[int | str, ...]) -> str:
    """Return the key in the file that a validation error is about."""
    # After the difficulty, pydantic puts the bot_type it validated the entry as
    return ".".join(str(part) for part in (*loc[:1], *loc[2:])) or "the map"
