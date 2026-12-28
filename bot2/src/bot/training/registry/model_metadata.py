"""Model metadata Pydantic models for the model registry.

This module defines the data models for tracking model versions, training metrics,
and metadata in the model registry system.
"""

from collections.abc import Sequence
from datetime import datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from bot.models import DEFAULT_TICKS_PER_STEP, MAX_TICKS_PER_STEP, TICK_MS

Difficulty = Literal["easy", "medium", "hard"]
"""A name for a decision interval, which a champion is promoted under, and for the level
of a live bot (bot.service.difficulties)."""


class ModelFormat(StrEnum):
    """How a registry entry's weights are stored.

    Attributes:
        NATIVE: A checkpoint of the in-repo PPO network, which predates the
            SB3 format; such entries still list but no longer load
        SB3: The archive written by Stable-Baselines3's `PPO.save`
    """

    NATIVE = "native"
    SB3 = "sb3"


class TrainingMetrics(BaseModel):
    """Metrics captured during training.

    These metrics track the performance of a trained model and are used
    to compare models across generations.

    Attributes:
        total_episodes: Number of episodes completed during training
        total_timesteps: Total environment steps collected
        average_reward: Mean episode reward during training
        average_episode_length: Mean episode length in timesteps
        win_rate: Percentage of episodes won (0.0 to 1.0)
        average_kills: Mean kills per episode
        average_deaths: Mean deaths per episode
        kills_deaths_ratio: Ratio of kills to deaths (the "better" metric)
    """

    model_config = ConfigDict(frozen=True)

    total_episodes: int = Field(ge=0, description="Number of episodes completed")
    total_timesteps: int = Field(ge=0, description="Total environment steps collected")
    average_reward: float = Field(description="Mean episode reward")
    average_episode_length: float = Field(ge=0, description="Mean episode length")
    win_rate: float = Field(
        ge=0.0, le=1.0, description="Percentage of episodes won (0.0 to 1.0)"
    )
    average_kills: float = Field(ge=0, description="Mean kills per episode")
    average_deaths: float = Field(ge=0, description="Mean deaths per episode")
    kills_deaths_ratio: float = Field(
        ge=0, description="Ratio of kills to deaths (K/D ratio)"
    )


class PlayCounts(BaseModel):
    """How an evaluation's episodes were decided, and what the agent did in them.

    wins_by_arrow, wins_by_stomp and wins_without_kill sum to the evaluation's
    wins, and losses_by_arrow, losses_by_stomp and losses_by_other to its losses. In
    kill-target matches a win or loss counts by the kill or death that came last, and a
    free-for-all lost to an opponent's kills without a death of the agent has no cause,
    so there the losses by cause can sum to fewer than the losses.

    Attributes:
        wins_by_arrow: Episodes won with an arrow
        wins_by_stomp: Episodes won by landing on the opponent
        wins_without_kill: Episodes won by outliving opponents that others
            killed, which only a free-for-all has; 0 in metadata written before
            it existed
        losses_by_arrow: Episodes lost to an arrow
        losses_by_stomp: Episodes lost to the opponent landing on the agent
        losses_by_other: Episodes lost to a death no opponent is credited with,
            such as spikes, lava or the agent's own bomb; 0 in metadata written
            before it existed
        trades: Episodes in which the agent and an opponent died in the same
            step. With one life they are losses too; a kill-target match goes on
            after one, and can still be won
        avg_catches: Arrows the agent caught per episode
        avg_shots: Arrows the agent shot per episode
        avg_dashes: Dashes the agent started per episode
        avg_arrow_pickups: Arrows the agent picked up per episode; 0 in metadata
            written before it existed
        avg_item_pickups: Items other than hot potatoes the agent took per episode;
            0 in metadata written before it existed
    """

    model_config = ConfigDict(frozen=True)

    wins_by_arrow: int = Field(ge=0, description="Episodes won with an arrow")
    wins_by_stomp: int = Field(ge=0, description="Episodes won with a stomp")
    wins_without_kill: int = Field(
        default=0, ge=0, description="Free-for-alls won without a kill"
    )
    losses_by_arrow: int = Field(ge=0, description="Episodes lost to an arrow")
    losses_by_stomp: int = Field(ge=0, description="Episodes lost to a stomp")
    losses_by_other: int = Field(
        default=0, ge=0, description="Episodes lost to a death nobody was credited with"
    )
    trades: int = Field(
        ge=0, description="Episodes the agent and an opponent died in at once"
    )
    avg_catches: float = Field(ge=0, description="Arrows caught per episode")
    avg_shots: float = Field(ge=0, description="Arrows shot per episode")
    avg_dashes: float = Field(ge=0, description="Dashes started per episode")
    avg_arrow_pickups: float = Field(
        default=0.0, ge=0, description="Arrows picked up per episode"
    )
    avg_item_pickups: float = Field(
        default=0.0, ge=0, description="Items taken per episode"
    )

    def describe(self) -> str:
        """The counts in one line."""
        without_kill = (
            f" and {self.wins_without_kill} without a kill"
            if self.wins_without_kill
            else ""
        )
        losses = (
            f"losses {self.losses_by_arrow} by arrow, {self.losses_by_stomp} by "
            f"stomp and {self.losses_by_other} by other"
            if self.losses_by_other
            else f"losses {self.losses_by_arrow} by arrow and "
            f"{self.losses_by_stomp} by stomp"
        )
        pickups = (
            f", {self.avg_arrow_pickups:.2f} arrow pickups, "
            f"{self.avg_item_pickups:.2f} item pickups"
            if self.avg_arrow_pickups or self.avg_item_pickups
            else ""
        )
        return (
            f"wins {self.wins_by_arrow} by arrow and {self.wins_by_stomp} by stomp"
            f"{without_kill}, {losses}, {self.trades} trades; per episode {self.avg_shots:.2f} shots, "
            f"{self.avg_catches:.2f} catches, {self.avg_dashes:.2f} dashes{pickups}"
        )


class OpponentEvaluation(BaseModel):
    """A model's measured win rate against one opponent, or several copies of it.

    Counts come from evaluation episodes of one life, last one standing or a kill
    target, with actions sampled from the policy; the interval is the 95% Wilson
    score interval of the win rate (wins over completed episodes, draws counted as
    not won).

    Attributes:
        opponent: The opponent evaluated against (a stage name, such as
            "stationary" or "rule_based", or a registry model's ID), or a
            comma-separated list of one per seat, as `model evaluate --opponent`
            takes it, when the seats had different opponents
        num_opponents: Players of that opponent in each room (as many as the
            list names, for a list). With more than one the episodes were
            free-for-alls, which the last one standing wins, or with a teammate
            the other team of a 2v2 room
        teammate: Who played the model's teammate in a 2v2 room with teams, as
            the evaluation named it (`latest` for the run's latest model, `itself`
            for a copy of the evaluated model, whose team then wins or loses as a
            whole), or None without one
        kill_target: Kills that won a match, when the episodes were kill-target
            matches, or None for one life or last one standing
        episodes: Episodes completed
        wins: Episodes the agent killed the opponent in, with an arrow or a
            stomp; in a free-for-all, episodes it outlived every opponent in,
            and in a 2v2 room, episodes it outlived the other team in. With
            teammate `itself`, episodes in which the other team died and the
            agent or its teammate lived
        losses: Episodes the agent died in, or with teammate `itself`, episodes in
            which both it and its teammate died and an opponent lived. A
            kill-target match is won and lost by its kills
        draws: Episodes that reached the step limit, or, against one opponent,
            ended in a death of it that the agent did not cause, or, with
            teammate `itself`, in which both teams went out in one step
        win_rate: wins / episodes
        win_rate_low: Lower bound of the 95% Wilson interval
        win_rate_high: Upper bound of the 95% Wilson interval
        play: How the episodes were decided; None in metadata written before
            it existed
    """

    model_config = ConfigDict(frozen=True)

    opponent: str = Field(description="Opponent evaluated against")
    num_opponents: int = Field(default=1, ge=1, description="Opponents in each room")
    teammate: str | None = Field(
        default=None, description="Who played the teammate in a 2v2 room, if any"
    )
    kill_target: int | None = Field(
        default=None, ge=1, description="Kills that won a match, if they did"
    )
    episodes: int = Field(ge=0, description="Episodes completed")
    wins: int = Field(ge=0, description="Episodes won")
    losses: int = Field(ge=0, description="Episodes lost")
    draws: int = Field(ge=0, description="Episodes drawn")
    win_rate: float = Field(ge=0.0, le=1.0, description="Wins over episodes")
    win_rate_low: float = Field(ge=0.0, le=1.0, description="95% Wilson lower bound")
    win_rate_high: float = Field(ge=0.0, le=1.0, description="95% Wilson upper bound")
    play: PlayCounts | None = Field(
        default=None, description="How the episodes were decided"
    )

    @property
    def opponent_label(self) -> str:
        """The opponent for display, with how many there were if several, the
        teammate after "with" if there was one, and the kill target if any."""
        if "," in self.opponent:
            seats = self.opponent.split(",")
        else:
            seats = [self.opponent] * self.num_opponents
        return evaluation_label(seats, self.teammate, self.kill_target)


def evaluation_label(
    seats: Sequence[str], teammate: str | None = None, kill_target: int | None = None
) -> str:
    """An evaluation for display: who played the opponent seats (`seats_label`), the
    teammate after "with", such as "rule_based x2 with latest", and the kill target,
    such as "rule_based, first to 5"."""
    label = seats_label(seats)
    if teammate is not None:
        label += f" with {teammate}"
    return label if kill_target is None else f"{label}, {first_to_label(kill_target)}"


def first_to_label(kills: int) -> str:
    """The format of kill-target matches, for display, such as "first to 5"."""
    return f"first to {kills}"


def seats_label(seats: Sequence[str]) -> str:
    """Who played the opponent seats, for display.

    One opponent shows as its name, several copies of one as "name xN", and
    different ones as "a + b".
    """
    if len(set(seats)) > 1:
        return " + ".join(seats)
    if len(seats) == 1:
        return seats[0]
    return f"{seats[0]} x{len(seats)}"


class NetworkArchitecture(BaseModel):
    """Neural network architecture parameters.

    These parameters define the structure of the saved model and are used
    to validate compatibility when loading models.

    Attributes:
        observation_size: Dimension of the observation vector
        action_size: Total number of action logits: the number of discrete
            actions for a native model, the sum of `action_dims` for an SB3 model
        action_dims: Choices per action component (SB3 models only)
        hidden_size: Size of shared feature extractor layers (native models). An SB3
            model keeps the defaults of this and the next two, which do not describe
            it; its layers are in the metadata's hyperparameters (`network`)
        actor_hidden: Size of actor head hidden layer (native models)
        critic_hidden: Size of critic head hidden layer (native models)
    """

    model_config = ConfigDict(frozen=True)

    observation_size: int = Field(gt=0, description="Observation vector dimension")
    action_size: int = Field(gt=0, description="Total number of action logits")
    action_dims: list[int] | None = Field(
        default=None, description="Choices per action component (SB3 models only)"
    )
    hidden_size: int = Field(gt=0, default=256, description="Shared hidden layer size")
    actor_hidden: int = Field(gt=0, default=128, description="Actor hidden layer size")
    critic_hidden: int = Field(
        gt=0, default=128, description="Critic hidden layer size"
    )


class RecipeVersion(BaseModel):
    """Which recipe trained a model: the settings of the champion pipeline's config
    that decide how its models are trained (see `bot.training.recipe`).

    Attributes:
        version: The number the config gives its recipe
        fingerprint: SHA-256 of the recipe's settings, in hex
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    version: int = Field(ge=1, description="The config's recipe_version")
    fingerprint: str = Field(
        pattern=r"^[0-9a-f]{64}$", description="SHA-256 of the recipe's settings"
    )


class ModelMetadata(BaseModel):
    """Metadata for a registered model.

    This model contains all the information needed to track, retrieve,
    and compare trained models in the registry.

    Attributes:
        model_id: Unique identifier for this model (e.g., "ppo_gen_003")
        generation: The registry's number for the model, in order of registration
        created_at: Timestamp when the model was registered
        training_duration_seconds: Total training time in seconds
        opponent_model_id: ID of the opponent model trained against; for a
            self-play snapshot, the pool's latest model when it was taken. None
            when there was no model opponent
        training_metrics: Performance metrics from training
        hyperparameters: PPO hyperparameters used during training, and the reward's
            settings
        architecture: Neural network architecture parameters
        checkpoint_path: Relative path to the serialized model file
        format: How the weights at checkpoint_path are stored; entries
            written before this field existed parse as native
        notes: Optional human-readable notes about this model
        evaluations: Measured win rates against opponents, first the one
            training_metrics comes from; empty in metadata written before it existed
        git_commit: Commit of the checkout that trained the model; None when it
            could not be read, and in metadata written before it existed
        decision_ticks: The model's decision interval in 20 ms ticks, the
            ticks_per_step it was trained at; a live bot of it decides at most
            every 20 x decision_ticks ms. 4 (80 ms) in metadata written before
            it existed, as every model of that time was trained at 4
        difficulty: The difficulty a champion was promoted under (easy, medium
            or hard); None for a model that is not a champion, and in metadata
            written before it existed
        champion: The champion's number among the champions of its difficulty,
            from 0; None for a model that is not a champion, and in metadata
            written before it existed
        recipe: The recipe that trained the model, for a champion pipeline's
            snapshots and champions; None for a model trained without one, and in
            metadata written before it existed
    """

    model_config = ConfigDict(frozen=True)

    model_id: str = Field(description="Unique model identifier (e.g., ppo_gen_003)")
    generation: int = Field(ge=0, description="Number in order of registration, from 0")
    created_at: datetime = Field(description="Timestamp when model was registered")
    training_duration_seconds: float = Field(
        ge=0, description="Total training time in seconds"
    )
    opponent_model_id: str | None = Field(
        default=None, description="ID of opponent model trained against"
    )
    training_metrics: TrainingMetrics = Field(description="Performance metrics")
    hyperparameters: dict = Field(
        default_factory=dict, description="PPO hyperparameters used"
    )
    architecture: NetworkArchitecture = Field(description="Neural network architecture")
    checkpoint_path: str = Field(description="Relative path to serialized model file")
    format: ModelFormat = Field(
        default=ModelFormat.NATIVE, description="How the model weights are stored"
    )
    notes: str | None = Field(default=None, description="Optional notes about model")
    evaluations: list[OpponentEvaluation] = Field(
        default_factory=list, description="Measured win rates against opponents"
    )
    git_commit: str | None = Field(
        default=None, description="Commit of the checkout that trained the model"
    )
    decision_ticks: int = Field(
        default=DEFAULT_TICKS_PER_STEP,
        ge=1,
        # The ceiling of a training step, so every run's step can be recorded
        le=MAX_TICKS_PER_STEP,
        description="Decision interval in 20 ms ticks, as trained",
    )
    difficulty: Difficulty | None = Field(
        default=None, description="Difficulty of a champion (easy, medium or hard)"
    )
    champion: int | None = Field(
        default=None, ge=0, description="Champion number within its difficulty"
    )
    recipe: RecipeVersion | None = Field(
        default=None, description="The recipe that trained the model, if versioned"
    )

    @property
    def decision_interval_ms(self) -> int:
        """The least wall time between two decisions of a live bot of the model."""
        return TICK_MS * self.decision_ticks
