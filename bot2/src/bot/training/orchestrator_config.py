"""Configuration for the training orchestrator.

This module defines the OrchestratorConfig dataclass that holds all configuration
options for the TrainingOrchestrator, including environment settings, training
hyperparameters, checkpointing, logging, and metrics.
"""

import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import ValidationError

from bot.client.http_client import DEFAULT_HTTP_URL
from bot.config import PPOConfig
from bot.gym.opponents import (
    SELF_PLAY,
    TRAINING_OPPONENTS,
    TrainingOpponent,
    unknown_opponent_message,
)
from bot.gym.reward import (
    DEFAULT_ARROWS_HELD_CAP,
    DEFAULT_SELF_LANDING_RADIUS_PX,
    RewardConfig,
    check_arrow_rewards,
)
from bot.models import (
    DEFAULT_TICKS_PER_STEP,
    MAX_TICKS_PER_STEP,
    TICK_MS,
    RoomSettings,
)
from bot.models.room_settings import ROOM_SETTING_FIELDS

REMOVED_REWARD_KEYS = (
    "arrow_pickup_reward",
    "arrow_pickup_reward_limit",
    "arrow_pickup_reward_window_sec",
)
"""The settings of the removed arrow pickup reward, which older records hold."""

UNUSED_GAME_CONFIG_KEYS: tuple[str, ...] = ("tick_multiplier", "max_kills")
"""game_config keys that stepped training does not use.

TrainingGameConfig has no such fields, and a training config that sets one is
rejected with a message that says why, rather than with an unknown argument.
"""


@dataclass
class TrainingGameConfig:
    """Configuration of the training rooms.

    map_type, map_types, item_drops, item_kinds, item_drop_interval_sec,
    sudden_death, lava_delay_sec and disabled_features are the run's room
    settings (`RoomSettings`, which documents them and checks them here).

    Raises:
        ValueError: If the room settings break a rule of `RoomSettings`, naming
            the field
    """

    room_name: str
    map_type: str | None = None
    max_game_duration_sec: int = 60
    disable_respawn_timer: bool = True
    map_types: list[str] | None = None
    item_drops: bool = False
    item_kinds: list[str] | None = None
    item_drop_interval_sec: int | None = None
    sudden_death: bool = False
    lava_delay_sec: int | None = None
    disabled_features: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        # Refuse settings that break a rule when the config is made, not when a
        # room is first created
        self.room_settings  # noqa: B018

    @property
    def room_settings(self) -> RoomSettings:
        """The run's room settings, built from the fields as they are now (the
        dataclass is mutable, and `asdict` serialises every field, so no copy is
        kept).

        Raises:
            ValueError: If they break a rule of `RoomSettings`, naming the field
        """
        values = {name: getattr(self, name) for name in ROOM_SETTING_FIELDS}
        try:
            return RoomSettings.model_validate(values)
        except ValidationError as e:
            raise ValueError(f"game_config: {_validation_message(e)}") from None


def _validation_message(error: ValidationError) -> str:
    """A pydantic error's problems in one line, each naming its field."""
    problems = []
    for detail in error.errors():
        message = str(detail["msg"]).removeprefix("Value error, ")
        where = ".".join(str(part) for part in detail["loc"])
        problems.append(f"{where}: {message}" if where else message)
    return "; ".join(problems)


DEFAULT_REGISTRY_PATH = "./model_registry"

DEFAULT_CHECKPOINT_DIR = "./checkpoints"
"""Where checkpoints go when no `checkpoint_dir` is set.

The CLI sets one for each run, `<run directory>/checkpoints`, so this is used
only by an orchestrator built without the CLI.
"""


def _is_unset(value: Any) -> bool:
    """Whether a room setting is at its default, which `to_dict` leaves out.

    0 is a setting (a lava delay of 0 s), so it is compared by identity.
    """
    return value is None or value is False or value == []


@dataclass(frozen=True)
class OpponentSampling:
    """Share of a self-play run's episodes each kind of opponent plays.

    Attributes:
        latest: The pool's latest model
        earlier: A uniformly random earlier model
        rule_based: The rule-based bot, with settings drawn per episode
    """

    latest: float = 0.5
    earlier: float = 0.3
    rule_based: float = 0.2

    def __post_init__(self) -> None:
        shares = (self.latest, self.earlier, self.rule_based)
        if min(shares) < 0 or not math.isclose(sum(shares), 1.0, abs_tol=1e-6):
            raise ValueError(
                "opponent_sampling shares must be non-negative and sum to 1, got "
                f"latest {self.latest}, earlier {self.earlier}, "
                f"rule_based {self.rule_based}"
            )


@dataclass
class MetricsLoggerConfig:
    """Configuration for training metrics logging.

    Controls what metrics are logged during training and where they are persisted.

    Attributes:
        enabled: Whether metrics logging is enabled
        log_dir: Directory for metrics logs (relative to checkpoint_dir if not absolute)
        enable_tensorboard: Enable TensorBoard logging for visualization
        enable_file: Enable file-based logging (JSON/CSV)
        file_format: Format for file logging ("json" or "csv")
        window_size: Rolling window size for aggregate statistics

    Example:
        config = MetricsLoggerConfig(
            log_dir="logs/run_001",
            enable_tensorboard=True,
            file_format="json",
        )
    """

    enabled: bool = True
    log_dir: str = "./metrics"
    enable_tensorboard: bool = True
    enable_file: bool = True
    file_format: Literal["json", "csv"] = "json"
    window_size: int = 100

    def __post_init__(self) -> None:
        """Validate configuration after initialization."""
        if self.window_size < 1:
            raise ValueError("window_size must be at least 1")
        if self.file_format not in ("json", "csv"):
            raise ValueError("file_format must be 'json' or 'csv'")


@dataclass
class OrchestratorConfig:
    """Configuration for the training orchestrator.

    This dataclass consolidates all settings needed to configure the training
    orchestrator, including environment configuration, PPO hyperparameters,
    checkpointing settings, and logging options.

    Attributes:
        num_envs: Number of stepped rooms trained on together
        ticks_per_step: 20 ms ticks each server step advances (default 4,
            80 ms of sim time)
        decision_steps: Server steps each decision of the learner spans
            (default 1). The learner decides every ticks_per_step x
            decision_steps ticks, which its models record as decision_ticks
            and which is at most 50 (1 s); opponents still decide every server
            step. Every step count of the run (total_timesteps, n_steps, the
            checkpoint, evaluation, log and snapshot intervals) counts
            decisions, while episode limits count server steps
        game_server_url: URL of the game server HTTP API; the server must run
            with TRAINING_STEP_API_ENABLED=true
        game_config: Configuration for training game instances. The stepped
            environment uses the room settings (map_type or map_types,
            item_drops, item_kinds, item_drop_interval_sec, sudden_death,
            lava_delay_sec and disabled_features; see `RoomSettings`),
            disable_respawn_timer and max_game_duration_sec (the episode's
            sim-time limit), in training and in every evaluation; from_dict
            rejects tick_multiplier and max_kills
        ppo_config: Stable-Baselines3 PPO hyperparameters
        metrics_config: Configuration for training metrics logging
        total_timesteps: Total training timesteps before completion
        checkpoint_interval: Timesteps between saving checkpoints
        checkpoint_dir: Directory to save training checkpoints. None means
            the run directory's `checkpoints` from the CLI, and
            `DEFAULT_CHECKPOINT_DIR` without it (see `resolved_checkpoint_dir`)
        registry_path: Path to the model registry storage
        opponent: The stage trained against: "stationary" (an opponent that
            stands still), "rule_based" (`RuleBasedBot`) or
            "rule_based_varied" (`RuleBasedBot` with settings drawn per
            episode), or "self_play", which draws each episode's opponent from
            the registry's models and the varied rule-based bot. Evaluation
            plays the same stage, except that the varied one and self-play
            are evaluated against "rule_based"
        opponent_model_id: Registry model to train and be evaluated against
            in place of the stage (None for the stage)
        stomp_kill_reward: Reward for killing the opponent by landing on it, in
            training and evaluation (None for the 1.0 an arrow kill earns).
            Lower it to train a bot that shoots more
        item_pickup_reward: Reward for each item the agent takes, a hot potato
            excepted, in training and evaluation
        arrows_held_reward: Reward for each of the first arrows_held_cap arrows the
            agent holds, in training and evaluation: paid when it gains one and
            taken back when it loses one
        arrows_held_cap: How many arrows held count
        self_landing_penalty: Penalty (negative) for each ordinary arrow of the agent
            that lands near it, in training and evaluation
        self_landing_radius_px: How near that is, in px
        init_model_id: Registry model whose weights a new run's learner starts
            from, with any opponent (None for a new network). A resumed run
            keeps its checkpoint's weights
        snapshot_interval: Env steps between a self-play run's snapshots;
            each is taken at the first update boundary at or after a multiple
        opponent_sampling: Share of a self-play run's episodes each kind of
            opponent plays
        log_interval: Timesteps between logging progress
        eval_interval: Timesteps between evaluation runs
        eval_episodes: Number of one-life episodes per evaluation
        max_eval_episode_steps: Maximum steps per evaluation episode
        seed: Random seed for reproducibility (None = random)

    Example:
        config = OrchestratorConfig(
            num_envs=4,
            total_timesteps=500_000,
            ppo_config=PPOConfig(core=PPOCoreConfig(learning_rate=3e-4)),
        )
    """

    # Environment settings
    num_envs: int = 4
    ticks_per_step: int = DEFAULT_TICKS_PER_STEP
    decision_steps: int = 1
    game_server_url: str = DEFAULT_HTTP_URL
    game_config: TrainingGameConfig = field(
        default_factory=lambda: TrainingGameConfig(room_name="Training")
    )

    # Training settings
    ppo_config: PPOConfig = field(default_factory=lambda: PPOConfig())
    metrics_config: MetricsLoggerConfig = field(
        default_factory=lambda: MetricsLoggerConfig()
    )
    total_timesteps: int = 1_000_000

    # Checkpointing
    checkpoint_interval: int = 10_000
    checkpoint_dir: str | None = None

    # Model registry
    registry_path: str = DEFAULT_REGISTRY_PATH

    # Opponent settings
    opponent: TrainingOpponent = "stationary"
    opponent_model_id: str | None = None

    # Reward
    stomp_kill_reward: float | None = None
    item_pickup_reward: float = 0.0
    arrows_held_reward: float = 0.0
    arrows_held_cap: int = DEFAULT_ARROWS_HELD_CAP
    self_landing_penalty: float = 0.0
    self_landing_radius_px: float = DEFAULT_SELF_LANDING_RADIUS_PX

    # The learner's starting weights
    init_model_id: str | None = None

    # Self-play
    snapshot_interval: int = 500_000
    opponent_sampling: OpponentSampling = field(default_factory=OpponentSampling)

    # Logging
    log_interval: int = 2048

    # Evaluation
    eval_interval: int = 50_000
    eval_episodes: int = 100
    max_eval_episode_steps: int = 10_000

    # Seeds
    seed: int | None = None

    def __post_init__(self) -> None:
        """Validate configuration after initialization."""
        # An empty value (an unset shell variable, a null in a file) means unset.
        if not self.checkpoint_dir:
            self.checkpoint_dir = None
        if not self.registry_path:
            self.registry_path = DEFAULT_REGISTRY_PATH
        if self.opponent not in TRAINING_OPPONENTS:
            raise ValueError(unknown_opponent_message(self.opponent))
        if self.opponent == SELF_PLAY and self.opponent_model_id is not None:
            raise ValueError(
                "opponent_model_id names one fixed opponent, which self_play does "
                "not use; remove one of them (init_model_id sets the model the "
                "learner starts from)"
            )
        check_arrow_rewards(
            self.arrows_held_reward,
            self.arrows_held_cap,
            self.self_landing_penalty,
            self.self_landing_radius_px,
        )
        if self.snapshot_interval < 1:
            raise ValueError("snapshot_interval must be at least 1")
        if self.num_envs < 1:
            raise ValueError("num_envs must be at least 1")
        if not 1 <= self.ticks_per_step <= MAX_TICKS_PER_STEP:
            raise ValueError(
                f"ticks_per_step must be between 1 and {MAX_TICKS_PER_STEP}"
            )
        if self.decision_steps < 1:
            raise ValueError("decision_steps must be at least 1")
        if self.decision_ticks > MAX_TICKS_PER_STEP:
            raise ValueError(
                f"decision_steps {self.decision_steps} at ticks_per_step "
                f"{self.ticks_per_step} is a decision every {self.decision_ticks} "
                f"ticks; ticks_per_step x decision_steps must be at most "
                f"{MAX_TICKS_PER_STEP} (1 s)"
            )
        if self.seed is not None and self.seed < 0:
            raise ValueError("seed must be non-negative")
        if self.total_timesteps < 1:
            raise ValueError("total_timesteps must be at least 1")
        if self.checkpoint_interval < 1:
            raise ValueError("checkpoint_interval must be at least 1")
        if self.log_interval < 1:
            raise ValueError("log_interval must be at least 1")
        if self.eval_interval < 1:
            raise ValueError("eval_interval must be at least 1")
        if self.eval_episodes < 1:
            raise ValueError("eval_episodes must be at least 1")
        if self.max_eval_episode_steps < 1:
            raise ValueError("max_eval_episode_steps must be at least 1")

    @property
    def resolved_checkpoint_dir(self) -> Path:
        """The directory checkpoints, and relative metrics, are written to."""
        return Path(self.checkpoint_dir or DEFAULT_CHECKPOINT_DIR)

    @property
    def reward_config(self) -> RewardConfig:
        """What the rooms' episodes are scored with, in training and evaluation."""
        return RewardConfig(
            stomp_kill_reward=self.stomp_kill_reward,
            item_pickup_reward=self.item_pickup_reward,
            arrows_held_reward=self.arrows_held_reward,
            arrows_held_cap=self.arrows_held_cap,
            self_landing_penalty=self.self_landing_penalty,
            self_landing_radius_px=self.self_landing_radius_px,
        )

    @property
    def decision_ticks(self) -> int:
        """The learner's decision interval in 20 ms ticks, as its models record it."""
        return self.ticks_per_step * self.decision_steps

    @property
    def steps_per_rollout(self) -> int:
        """Total environment steps collected per rollout.

        Returns:
            n_steps * num_envs
        """
        return self.ppo_config.core.n_steps * self.num_envs

    @property
    def max_episode_steps(self) -> int:
        """Server steps in an episode's sim-time limit (game_config.max_game_duration_sec).

        Returns:
            max_game_duration_sec of sim time divided by the time one server
            step advances, at least 1
        """
        step_ms = TICK_MS * self.ticks_per_step
        return max(1, self.game_config.max_game_duration_sec * 1000 // step_ms)

    def to_dict(self) -> dict[str, Any]:
        """Convert configuration to a nested dictionary.

        Converts all dataclass fields to dictionaries, including nested
        PPOConfig, TrainingGameConfig, and MetricsLoggerConfig objects.

        Returns:
            Dictionary representation of the configuration.
        """
        return {
            "num_envs": self.num_envs,
            "ticks_per_step": self.ticks_per_step,
            "decision_steps": self.decision_steps,
            "game_server_url": self.game_server_url,
            "game_config": {
                key: value
                for key, value in asdict(self.game_config).items()
                if not (key in ROOM_SETTING_FIELDS and _is_unset(value))
            },
            "ppo_config": self.ppo_config.model_dump(),
            "metrics_config": asdict(self.metrics_config),
            "total_timesteps": self.total_timesteps,
            "checkpoint_interval": self.checkpoint_interval,
            "checkpoint_dir": self.checkpoint_dir,
            "registry_path": self.registry_path,
            "opponent": self.opponent,
            "opponent_model_id": self.opponent_model_id,
            "stomp_kill_reward": self.stomp_kill_reward,
            "item_pickup_reward": self.item_pickup_reward,
            "arrows_held_reward": self.arrows_held_reward,
            "arrows_held_cap": self.arrows_held_cap,
            "self_landing_penalty": self.self_landing_penalty,
            "self_landing_radius_px": self.self_landing_radius_px,
            "init_model_id": self.init_model_id,
            "snapshot_interval": self.snapshot_interval,
            "opponent_sampling": asdict(self.opponent_sampling),
            "log_interval": self.log_interval,
            "eval_interval": self.eval_interval,
            "eval_episodes": self.eval_episodes,
            "max_eval_episode_steps": self.max_eval_episode_steps,
            "seed": self.seed,
        }

    def to_yaml(self, path: str | Path) -> None:
        """Save configuration to a YAML file.

        An unset `checkpoint_dir` is left out of the file.

        Args:
            path: Path to the output YAML file.

        Example:
            config = OrchestratorConfig(num_envs=8)
            config.to_yaml("training_config.yaml")
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = self.to_dict()
        if data["checkpoint_dir"] is None:
            del data["checkpoint_dir"]
        with open(path, "w") as f:
            yaml.dump(data, f, default_flow_style=False, sort_keys=False)

    @classmethod
    def from_record(cls, data: dict[str, Any]) -> "OrchestratorConfig":
        """The configuration a run or curriculum recorded, for resuming it.

        Records from before the arrow pickup reward was removed hold its settings. They
        are dropped if the reward was off, which trains the same.

        Args:
            data: What `to_dict` returned when the run was recorded

        Raises:
            ValueError: If it was trained with the removed reward, or a value is out of
                range
            TypeError: If it has a setting that does not exist
        """
        if data.get("arrow_pickup_reward"):
            raise ValueError(
                f"it trained with arrow_pickup_reward {data['arrow_pickup_reward']}, "
                "a reward that has been removed"
            )
        return cls.from_dict(
            {k: v for k, v in data.items() if k not in REMOVED_REWARD_KEYS}
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "OrchestratorConfig":
        """Create configuration from a dictionary.

        Handles nested PPOConfig, TrainingGameConfig, and MetricsLoggerConfig objects.

        Args:
            data: Dictionary containing configuration values.

        Returns:
            OrchestratorConfig instance.

        Example:
            config = OrchestratorConfig.from_dict({
                "num_envs": 8,
                "total_timesteps": 500_000,
            })
        """
        # Extract nested configs and convert them
        ppo_config_data = data.get("ppo_config", None)
        game_config_data = data.get("game_config", None)
        unused = sorted(set(game_config_data or {}) & set(UNUSED_GAME_CONFIG_KEYS))
        if unused:
            raise ValueError(
                f"game_config sets {', '.join(unused)}, which stepped training "
                "does not use (rooms are stepped, not sped up, and episodes end "
                "by the termination rules); remove them"
            )
        metrics_config_data = data.get("metrics_config", None)
        sampling_data = data.get("opponent_sampling", None)

        # Build nested config objects
        ppo_config = (
            PPOConfig.model_validate(ppo_config_data)
            if ppo_config_data
            else PPOConfig()
        )
        game_config = (
            TrainingGameConfig(**game_config_data)
            if game_config_data
            else TrainingGameConfig(room_name="Training")
        )
        metrics_config = (
            MetricsLoggerConfig(**metrics_config_data)
            if metrics_config_data
            else MetricsLoggerConfig()
        )

        opponent_sampling = (
            OpponentSampling(**sampling_data) if sampling_data else OpponentSampling()
        )

        # Filter out nested config keys to avoid duplicate arguments
        remaining_data = {
            k: v
            for k, v in data.items()
            if k
            not in ("ppo_config", "game_config", "metrics_config", "opponent_sampling")
        }

        return cls(
            ppo_config=ppo_config,
            game_config=game_config,
            metrics_config=metrics_config,
            opponent_sampling=opponent_sampling,
            **remaining_data,
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> "OrchestratorConfig":
        """Load configuration from a YAML file.

        Args:
            path: Path to the YAML configuration file.

        Returns:
            OrchestratorConfig instance.

        Raises:
            FileNotFoundError: If the file does not exist.
            yaml.YAMLError: If the file is not valid YAML.

        Example:
            config = OrchestratorConfig.from_yaml("training_config.yaml")
        """
        path = Path(path)
        with open(path) as f:
            data = yaml.safe_load(f)
        return cls.from_dict(data)
