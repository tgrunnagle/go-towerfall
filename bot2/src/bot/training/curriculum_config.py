"""The curriculum file: an ordered list of steps, and the checks on it.

A curriculum trains its steps one after another, each as one ordinary run that
starts from the model the one before it registered last. The whole file is
checked before anything is trained, since a mistake in the last step would
otherwise show only after the hours that the others take.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import cast

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from bot.gym.opponents import (
    SELF_PLAY,
    TRAINING_OPPONENTS,
    TrainingOpponent,
)
from bot.training.orchestrator_config import OrchestratorConfig
from bot.training.policy_rollout import wilson_interval
from bot.training.registry import ModelRegistry, StorageBackend


class CurriculumConfigError(ValueError):
    """The curriculum file, or the base configuration it names, has a mistake."""


class CurriculumStep(BaseModel):
    """One step of a curriculum.

    Attributes:
        opponent: The opponent trained against: a stage or "self_play"
        timesteps: Total environment steps of the step's run
        min_win_rate: The step's gate: the next step starts only if the lower
            bound of the 95% Wilson interval in the first evaluation of this
            one's model is at least this. None for no gate
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    opponent: str
    timesteps: int = Field(ge=1, strict=True)
    min_win_rate: float | None = Field(default=None, gt=0, le=1, strict=True)

    @field_validator("opponent")
    @classmethod
    def _known_opponent(cls, opponent: str) -> str:
        if opponent not in TRAINING_OPPONENTS:
            raise ValueError(
                f"unknown opponent {opponent!r}: choose one of "
                f"{', '.join(TRAINING_OPPONENTS)}"
            )
        return opponent


class CurriculumFile(BaseModel):
    """What a curriculum file holds.

    Attributes:
        config: Path of the base training configuration, relative to the file
        steps: The steps, in the order they are trained
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    config: str = Field(min_length=1)
    steps: list[CurriculumStep] = Field(min_length=1)

    @classmethod
    def from_yaml(cls, path: Path) -> CurriculumFile:
        """Read a curriculum file.

        Raises:
            CurriculumConfigError: If it cannot be read or has a mistake; the
                message names the step and the key of each one
        """
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, yaml.YAMLError) as e:
            raise CurriculumConfigError(f"Cannot read {path}: {e}") from e
        if not isinstance(data, dict):
            raise CurriculumConfigError(f"{path} must set `config` and `steps`")
        try:
            return cls.model_validate(data)
        except ValidationError as e:
            raise CurriculumConfigError(_describe(e)) from e


def step_name(index: int, step: CurriculumStep) -> str:
    """How messages name the step at an index, counting from 1."""
    return f"step {index + 1} ({step.opponent})"


def _describe(error: ValidationError) -> str:
    """Each mistake in a curriculum file, with its step and key."""
    mistakes = []
    for detail in error.errors():
        where = list(detail["loc"])
        if where[:1] == ["steps"] and len(where) > 1:
            where[:2] = [f"step {int(where[1]) + 1}"]
        message = detail["msg"].removeprefix("Value error, ")
        if detail["type"] == "extra_forbidden":
            message = "unknown key"
        mistakes.append(": ".join([*map(str, where), message]))
    return "; ".join(mistakes)


def load_base_config(curriculum: CurriculumFile, path: Path) -> OrchestratorConfig:
    """The base configuration a curriculum file names.

    Args:
        curriculum: The file's contents
        path: Where the file is, which its `config` is relative to

    Raises:
        CurriculumConfigError: If the configuration cannot be loaded
    """
    config_path = path.parent / curriculum.config
    try:
        return OrchestratorConfig.from_yaml(config_path)
    except Exception as e:
        raise CurriculumConfigError(
            f"config: cannot load the base configuration {config_path}: {e}"
        ) from e


def step_config(
    base: OrchestratorConfig, step: CurriculumStep, init_model_id: str | None
) -> OrchestratorConfig:
    """The configuration of one step's run, which keeps its files to itself."""
    return replace(
        base,
        opponent=cast(TrainingOpponent, step.opponent),
        total_timesteps=step.timesteps,
        init_model_id=init_model_id,
        checkpoint_dir=None,
    )


def check_steps(steps: list[CurriculumStep], base: OrchestratorConfig) -> None:
    """Check what the steps ask for against the base configuration.

    Raises:
        CurriculumConfigError: If the base configuration sets an opponent model,
            a step's evaluation could not show its gate, or a self-play step
            that another step or a gate depends on could end without a model
    """
    if base.opponent_model_id is not None:
        raise CurriculumConfigError(
            "config: the base configuration sets opponent_model_id "
            f"({base.opponent_model_id}), which would replace the opponent of "
            "every step; remove it"
        )
    highest_bound, _ = wilson_interval(base.eval_episodes, base.eval_episodes)
    for index, step in enumerate(steps):
        name = step_name(index, step)
        if step.min_win_rate is not None and step.min_win_rate > highest_bound:
            raise CurriculumConfigError(
                f"{name}: min_win_rate: {step.min_win_rate} cannot be shown with "
                f"eval_episodes: {base.eval_episodes}; if every episode is won, the "
                f"lower bound of the win rate is {highest_bound:.3f}"
            )
        needs_model = step.min_win_rate is not None or index + 1 < len(steps)
        if (
            needs_model
            and step.opponent == SELF_PLAY
            and step.timesteps < base.snapshot_interval
        ):
            raise CurriculumConfigError(
                f"{name}: timesteps: {step.timesteps:,} is too short to take a "
                f"snapshot (snapshot_interval: {base.snapshot_interval:,}), so there "
                "would be no model for "
                f"{'its gate' if step.min_win_rate is not None else 'the next step'}"
            )


def check_init_model(base: OrchestratorConfig, registry_path: str | None) -> None:
    """Check that the first step's starting model, if any, can be found.

    Args:
        base: The base configuration, which may set `init_model_id`
        registry_path: The registry named for the curriculum; None for a new one

    Raises:
        CurriculumConfigError: If that registry does not hold the model
    """
    if base.init_model_id is None:
        return
    # Opening a registry creates it, so look whether there is one first.
    if (
        registry_path
        and (Path(registry_path) / StorageBackend.INDEX_FILENAME).is_file()
    ):
        models = ModelRegistry(registry_path).list_models()
        if base.init_model_id in [model.model_id for model in models]:
            return
    where = registry_path or "the curriculum's own registry, which starts empty"
    raise CurriculumConfigError(
        f"config: init_model_id: model '{base.init_model_id}' is not in {where}; "
        "name the registry that holds it with --registry"
    )
