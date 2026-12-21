"""Training orchestrator for coordinating the RL training pipeline.

This module provides the TrainingOrchestrator class, which trains a
Stable-Baselines3 PPO model on the stepped vector environment and wires in
the rest of the pipeline as SB3 callbacks: metrics logging, periodic
checkpoints and periodic evaluation. Once training has reached its total steps,
the model is registered in the model registry as an SB3 model.
"""

from __future__ import annotations

import logging
import time
import zipfile
from collections import deque
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.save_util import load_from_zip_file
from stable_baselines3.common.utils import get_device
from stable_baselines3.common.vec_env import VecEnv

from bot.atomic_file import move_into_place
from bot.config.ppo_config import model_hyperparameters
from bot.gym.opponents import (
    OPPONENT_STAGES,
    Opponent,
    evaluation_stage,
    make_opponent,
)
from bot.gym.stepped_env import SteppedVecEnv
from bot.gym.termination import TerminationConfig
from bot.training.metrics import EpisodeMetrics, MetricsLogger, TrainingStepMetrics
from bot.training.opponent_pool import FrozenPolicies, fixed_model_opponent
from bot.training.orchestrator_config import OrchestratorConfig
from bot.training.policy_rollout import run_policy_episodes
from bot.training.registry import (
    ModelRegistry,
    OpponentEvaluation,
    TrainingMetrics,
    check_checkpoint_spaces,
    checkout_commit,
)

if TYPE_CHECKING:
    from bot.training.registry import ModelMetadata

logger = logging.getLogger(__name__)

EnvRole = Literal["train", "eval"]

ROLLING_OUTCOME_WINDOW = 100
"""Completed training episodes the rolling win and draw rates cover."""


@dataclass(frozen=True)
class EnvSpec:
    """What the orchestrator asks an environment factory for.

    Attributes:
        role: "train" for the training env, "eval" for the evaluation env
        num_envs: Number of envs in the vector environment
        seed: Run seed of the environment (None for a random one)
        max_episode_steps: Steps before an episode is truncated
        opponent: Name of the environment's opponent: a stage, "self_play" or
            a registry model's ID
        model_opponent: The opponent itself when it plays registry models;
            None for a stage, which `make_opponent` builds
    """

    role: EnvRole
    num_envs: int
    seed: int | None
    max_episode_steps: int
    opponent: str
    model_opponent: Opponent | None = None


EnvFactory = Callable[[OrchestratorConfig, EnvSpec], VecEnv]
"""Builds a vector environment for the orchestrator (a fake one in tests)."""


def stepped_env_factory(config: OrchestratorConfig, spec: EnvSpec) -> VecEnv:
    """The default environment factory: stepped rooms on the game server.

    Episodes are one-life: each ends at the first death on either side, or
    as a draw at the step limit. Each environment has an opponent of its own,
    seeded with the environment's seed.
    """
    prefix = "Training" if spec.role == "train" else "Evaluation"
    return SteppedVecEnv(
        num_envs=spec.num_envs,
        http_url=config.game_server_url,
        seed=spec.seed,
        ticks_per_step=config.ticks_per_step,
        decision_steps=config.decision_steps,
        room_settings=config.game_config.room_settings,
        max_episode_steps=spec.max_episode_steps,
        disable_respawn_timer=config.game_config.disable_respawn_timer,
        reward_config=config.reward_config,
        termination_config=TerminationConfig.one_life(spec.max_episode_steps),
        opponent=spec.model_opponent or make_opponent(spec.opponent, spec.seed),
        room_name_prefix=prefix,
        player_name=f"{prefix}Bot",
    )


class LegacyCheckpointError(ValueError):
    """The checkpoint was written by the in-repo PPO, before the SB3 format."""


SB3_ARCHIVE_ENTRIES = frozenset({"data", "policy.pth"})
"""Entries every `PPO.save` archive holds."""


def is_sb3_checkpoint(path: str | Path) -> bool:
    """Whether a file is an SB3 `PPO.save` archive."""
    if not zipfile.is_zipfile(path):
        return False
    with zipfile.ZipFile(path) as archive:
        return SB3_ARCHIVE_ENTRIES.issubset(archive.namelist())


def checkpoint_timesteps(path: str | Path) -> int:
    """Environment steps an SB3 checkpoint's model has been trained on."""
    data, _, _ = load_from_zip_file(path, device="cpu")
    if data is None:
        raise ValueError(f"Checkpoint {path} holds no model data")
    return int(data["num_timesteps"])


def _call_contained(callback: Callable[..., None], *args: Any) -> None:
    """Call a callback; its failure is logged and does not stop training."""
    try:
        callback(*args)
    except Exception as e:
        logger.warning("Callback error: %s", e)


class _TrainingCallback(BaseCallback):
    """Feeds SB3's training loop into the orchestrator.

    Update metrics are read from the SB3 logger once per update: PPO records
    them during `train()` and the next rollout starts right after, before
    SB3 dumps (and clears) its log, so `_on_rollout_start` sees the last
    update's values; `_on_training_end` catches the final update.
    """

    def __init__(self, orchestrator: TrainingOrchestrator) -> None:
        super().__init__()
        self._orchestrator = orchestrator
        self._logged_n_updates = 0

    def _on_training_start(self) -> None:
        # SB3 exposes the update count only as the protected `_n_updates`.
        self._logged_n_updates = self.model._n_updates

    def _on_rollout_start(self) -> None:
        self._log_update()
        self._orchestrator.on_update_boundary()

    def _on_step(self) -> bool:
        self._orchestrator.on_env_step(self.locals.get("infos", []))
        return self._orchestrator.is_running

    def _on_training_end(self) -> None:
        self._log_update()
        # A run told to stop may end within a rollout, not at an update
        # boundary; whatever was due then is left to a resumed run.
        if self._orchestrator.is_running:
            self._orchestrator.on_update_boundary()

    def _log_update(self) -> None:
        if self.model._n_updates == self._logged_n_updates:
            return
        self._logged_n_updates = self.model._n_updates
        self._orchestrator.on_update(dict(self.model.logger.name_to_value))


class TrainingOrchestrator:
    """Main orchestrator for the RL training pipeline.

    The TrainingOrchestrator builds an SB3 `PPO` with `MlpPolicy` on the
    stepped vector environment and trains it with `learn`. Around that it
    coordinates:
    - A separate evaluation environment for each evaluation, so evaluation
      leaves training rooms untouched
    - The metrics logger (TensorBoard, file logging), fed from SB3 callbacks
    - Periodic checkpoints (SB3 archives) and evaluation
    - Registration of the final model in the model registry as an SB3 model,
      unless the run is stopped before its total steps

    `train` is a coroutine for its callers, but `learn` runs synchronously
    and blocks the event loop until training ends. Nothing else runs on that
    loop in the CLI.

    Example:
        config = OrchestratorConfig(num_envs=8, total_timesteps=500_000)

        async with TrainingOrchestrator(config) as orchestrator:
            final_metadata = await orchestrator.train()
            print(f"Training complete! Model: {final_metadata.model_id}")

    Attributes:
        config: Orchestrator configuration
        env: Vector environment for training
        model: SB3 PPO model
        metrics_logger: Metrics logger for TensorBoard and file logging
        registry: Model registry instance
        num_updates: Number of PPO updates performed in this process
        completed_episodes: Training episodes completed in this process
        policies: Frozen policies of the registry's models, for opponents
        is_running: Whether training is in progress
        logged_error: The error train() stopped on and logged, if any
    """

    def __init__(
        self,
        config: OrchestratorConfig,
        env_factory: EnvFactory = stepped_env_factory,
    ) -> None:
        """Initialize the training orchestrator.

        Args:
            config: Orchestrator configuration containing all settings
            env_factory: Builds the training and evaluation environments
        """
        self.config = config
        self._env_factory = env_factory

        # Components (initialized in setup)
        self.env: VecEnv | None = None
        self.model: PPO | None = None
        self.metrics_logger: MetricsLogger | None = None
        self.registry: ModelRegistry | None = None
        self.policies: FrozenPolicies | None = None

        # Training state
        self.num_updates = 0
        self.is_running = False
        self.logged_error: Exception | None = None
        # Durations use the monotonic clock, so a wall-clock step (e.g. a VM
        # time sync) cannot make them negative.
        self._training_start_monotonic: float = 0.0
        self._start_timesteps = 0
        self._last_checkpoint_step = 0
        self._last_log_step = 0
        self._last_eval_step = 0
        self._last_update_metrics: dict[str, float] = {}
        # Set once the learner holds the weights it starts from.
        self._learner_ready = False
        self._episode_rewards: list[float] = []
        self._episode_lengths: list[int] = []
        self._episode_kills: list[int] = []
        self._episode_deaths: list[int] = []
        self._recent_outcomes: deque[str] = deque(maxlen=ROLLING_OUTCOME_WINDOW)
        self.completed_episodes = 0

        # Callbacks for training events
        self._callbacks: list[Callable[[dict[str, Any]], None]] = []
        self._step_callbacks: list[Callable[[], None]] = []

    @property
    def total_timesteps(self) -> int:
        """Environment steps the model has been trained on, across resumes."""
        return self.model.num_timesteps if self.model is not None else 0

    @property
    def finished(self) -> bool:
        """Whether a run that ended without an error left nothing to resume for.

        True once it has its total steps; a run stopped before then is not.
        """
        return self.total_timesteps >= self.config.total_timesteps

    async def setup(self) -> None:
        """Initialize all training components.

        Opens the model registry, then builds the training environment with
        its opponent, the SB3 model and the metrics logger. Environments
        create their rooms on their first reset, inside `train`.
        """
        # Read now: the code loaded at the start trains the models, whatever is
        # checked out when they are registered.
        commit = checkout_commit()
        logger.info(
            "Setting up training orchestrator at commit %s...", commit or "unknown"
        )

        Path(self.config.registry_path).mkdir(parents=True, exist_ok=True)
        self.registry = ModelRegistry(registry_path=self.config.registry_path)
        self.policies = FrozenPolicies(
            self.registry, get_device(self.config.ppo_config.training.device)
        )

        self.env = self._env_factory(
            self.config,
            EnvSpec(
                role="train",
                num_envs=self.config.num_envs,
                seed=self.config.seed,
                max_episode_steps=self.config.max_episode_steps,
                opponent=self.config.opponent_model_id or self.config.opponent,
                model_opponent=self._build_training_opponent(),
            ),
        )
        self.model = PPO(
            "MlpPolicy",
            self.env,
            seed=self.config.seed,
            verbose=0,
            **self.config.ppo_config.to_sb3_kwargs(),
        )

        if self.config.metrics_config.enabled:
            metrics_log_dir = Path(self.config.metrics_config.log_dir)
            if not metrics_log_dir.is_absolute():
                # Make relative paths relative to checkpoint_dir
                metrics_log_dir = self.config.resolved_checkpoint_dir / metrics_log_dir
            self.metrics_logger = MetricsLogger(
                log_dir=metrics_log_dir,
                enable_tensorboard=self.config.metrics_config.enable_tensorboard,
                enable_file=self.config.metrics_config.enable_file,
                file_format=self.config.metrics_config.file_format,
                window_size=self.config.metrics_config.window_size,
            )
            logger.info("Metrics logger initialized: %s", metrics_log_dir)

        self.config.resolved_checkpoint_dir.mkdir(parents=True, exist_ok=True)

        logger.info(
            "Setup complete. Observation space: %s, action space: %s",
            self.env.observation_space,
            self.env.action_space,
        )
        logger.info("Training on device: %s", self.model.device)

    def _build_training_opponent(self) -> Opponent | None:
        """Build the training env's opponent if it plays registry models."""
        if self.config.opponent_model_id is None:
            return None
        return self._build_model_opponent(self.config.opponent_model_id)

    def _build_model_opponent(self, opponent: str) -> Opponent | None:
        """Build the opponent a registry model's ID names (None for a stage).

        Raises:
            DecisionIntervalError: If the model's decision interval is not a
                multiple of the run's ticks per step
        """
        if opponent in OPPONENT_STAGES:
            return None
        if self.policies is None:
            raise RuntimeError("Must call setup() first")
        return fixed_model_opponent(self.policies, opponent, self.config.ticks_per_step)

    def load_checkpoint(self, checkpoint_path: str) -> list[str]:
        """Load a training checkpoint to resume training.

        The checkpoint's model, hyperparameters and step count replace the
        ones built in `setup`; `train` then continues to the configured
        total timesteps, and does not load `init_model_id`. Only the device and
        the seed come from the configuration, so a configured seed holds for
        rooms and opponent alike.

        Args:
            checkpoint_path: Path to an SB3 checkpoint archive

        Returns:
            The `ppo_config` fields the checkpoint's values replaced, each as
            "section.field: checkpoint value (configured value)"

        Raises:
            RuntimeError: If setup() was not called first
            LegacyCheckpointError: If the file is not an SB3 archive, such as
                a checkpoint written by the in-repo PPO
            ModelSpaceMismatchError: If the checkpoint's model was built for
                another observation or action space
        """
        if self.env is None or self.model is None:
            raise RuntimeError("Must call setup() before load_checkpoint()")
        if not is_sb3_checkpoint(checkpoint_path):
            raise LegacyCheckpointError(
                f"Checkpoint {checkpoint_path} predates the SB3 format and cannot "
                f"be resumed; start a new run with `bot train start`"
            )

        check_checkpoint_spaces(checkpoint_path)
        self.model = PPO.load(
            checkpoint_path,
            env=self.env,
            device=self.model.device,
            # Loading seeds the rooms; the opponent was seeded in setup.
            seed=self.config.seed,
        )
        self._learner_ready = True
        self._last_checkpoint_step = self.total_timesteps
        self._last_log_step = self.total_timesteps
        self._last_eval_step = self.total_timesteps
        logger.info(
            "Loaded checkpoint from %s at timestep %d",
            checkpoint_path,
            self.total_timesteps,
        )
        configured = self.config.ppo_config.model_dump()
        return [
            f"{section}.{name}: {value} (configured: {configured[section][name]})"
            for section, fields in self._hyperparameters().items()
            for name, value in fields.items()
            if value != configured[section][name]
        ]

    def _hyperparameters(self) -> dict[str, Any]:
        """The hyperparameters the model trains with, in `ppo_config`'s shape."""
        if self.model is None:
            raise RuntimeError("Must call setup() first")
        return model_hyperparameters(self.model, self.config.ppo_config.training.device)

    def _init_learner(self, model_id: str) -> None:
        """Copy a registry model's weights into the learner."""
        if self.model is None or self.policies is None:
            raise RuntimeError("Must call setup() first")
        source = self.policies(model_id)
        # The weights say nothing of the activation, so loading them into a
        # network with another one would succeed and change what it computes.
        theirs = getattr(source, "activation_fn", None)
        ours = getattr(self.model.policy, "activation_fn", None)
        if theirs is not ours:
            raise ValueError(
                f"Cannot start from model '{model_id}': its activation "
                f"{getattr(theirs, '__name__', theirs)} differs from "
                f"ppo_config.network's {getattr(ours, '__name__', ours)}"
            )
        try:
            self.model.policy.load_state_dict(source.state_dict())
        except RuntimeError as e:
            raise ValueError(
                f"Cannot start from model '{model_id}': its network differs from "
                f"ppo_config.network ({e})"
            ) from e
        logger.info("Learner starts from the weights of %s", model_id)

    async def train(self) -> ModelMetadata | None:
        """Train until the configured total timesteps, then register the model.

        A new run starts from `init_model_id`'s weights, if it is set. A
        resumed one already has its learner, so it does not need that model.

        Runs SB3's `learn` synchronously; it blocks the event loop until
        training ends. If it is stopped (`stop`) before its total steps, a
        checkpoint is saved and no model is registered. A KeyboardInterrupt
        ends it at once, with neither. If training or the final evaluation and
        registration stop on an error (an environment error included), a
        checkpoint is saved, the error is logged once (and kept in
        `logged_error`) and re-raised, and no model is registered.

        Returns:
            Metadata of the final trained model registered in the registry;
            None if training was stopped before its total steps (in self-play,
            see `SelfPlayTrainer`)

        Raises:
            RuntimeError: If setup() was not called before train()
            ModelNotFoundError: If `init_model_id` is not in the registry
            ValueError: If that model's network differs from the configured one
        """
        if self.env is None or self.model is None or self.registry is None:
            raise RuntimeError("Must call setup() before train()")
        if self.config.init_model_id is not None and not self._learner_ready:
            self._init_learner(self.config.init_model_id)
        self._learner_ready = True

        self.is_running = True
        self._training_start_monotonic = time.monotonic()
        self._start_timesteps = self.total_timesteps
        remaining = self.config.total_timesteps - self.total_timesteps
        logger.info(
            "Starting training for %d timesteps (%d done)...",
            self.config.total_timesteps,
            self.total_timesteps,
        )

        try:
            if remaining > 0:
                self.model.learn(
                    total_timesteps=remaining,
                    callback=_TrainingCallback(self),
                    reset_num_timesteps=False,
                )
            else:
                self.on_update_boundary()
        except Exception as e:
            self._stop_on_error(e)
            raise
        finally:
            self.is_running = False

        try:
            return await self._finish_training()
        except Exception as e:
            self._stop_on_error(e)
            raise

    def _stop_on_error(self, error: Exception) -> None:
        """Log an error that stops training, once, and save a checkpoint."""
        logger.error("Training stopped on an error: %s", error)
        self.logged_error = error
        self._save_checkpoint()

    # ------------------------------------------------------------------
    # Callback hooks
    # ------------------------------------------------------------------

    def on_env_step(self, infos: list[dict[str, Any]]) -> None:
        """Handle one vector step: episodes, logging, checkpoints, evaluation."""
        for info in infos:
            episode = info.get("episode")
            if episode is not None:
                self._record_episode(episode)

        step = self.total_timesteps
        if step - self._last_log_step >= self.config.log_interval:
            self._log_progress()
            self._last_log_step = step
        if step - self._last_checkpoint_step >= self.config.checkpoint_interval:
            self._save_checkpoint()
            self._last_checkpoint_step = step
        if step - self._last_eval_step >= self.config.eval_interval:
            eval_metrics = self._run_evaluation()
            self._invoke_callbacks({"type": "evaluation", "metrics": eval_metrics})
            self._last_eval_step = step
        for callback in self._step_callbacks:
            _call_contained(callback)

    def on_update_boundary(self) -> None:
        """Handle a point between updates, where the weights are settled.

        Called before each rollout and when training reaches its total steps.
        """

    def _record_episode(self, episode: dict[str, Any]) -> None:
        """Log one completed training episode, once, from its `infos` entry."""
        reward = float(episode.get("r", 0.0))
        length = int(episode.get("l", 0))
        kills = int(episode.get("kills", 0))
        deaths = int(episode.get("deaths", 0))
        outcome = episode.get("outcome")
        decided = (outcome, episode.get("cause"))
        self.completed_episodes += 1
        self._episode_rewards.append(reward)
        self._episode_lengths.append(length)
        self._episode_kills.append(kills)
        self._episode_deaths.append(deaths)
        if outcome is not None:
            self._recent_outcomes.append(str(outcome))
        if self.metrics_logger is not None:
            self.metrics_logger.log_episode(
                EpisodeMetrics(
                    episode_id=self.metrics_logger.episode_count,
                    total_reward=reward,
                    length=length,
                    kills=kills,
                    deaths=deaths,
                    win=outcome == "win",
                    win_by_arrow=decided == ("win", "arrow"),
                    win_by_stomp=decided == ("win", "stomp"),
                    loss_by_arrow=decided == ("loss", "arrow"),
                    loss_by_stomp=decided == ("loss", "stomp"),
                    loss_by_other=decided == ("loss", "other"),
                    trade=bool(episode.get("trade", False)),
                    catches=int(episode.get("catches", 0)),
                    shots=int(episode.get("shots", 0)),
                    dashes=int(episode.get("dashes", 0)),
                    arrow_pickups=int(episode.get("arrow_pickups", 0)),
                    item_pickups=int(episode.get("item_pickups", 0)),
                )
            )

    def _rolling_rate(self, outcome: str) -> float | None:
        """Share of the last ROLLING_OUTCOME_WINDOW episodes with an outcome.

        None until an episode with an outcome has completed: no episodes is
        not a rate of zero.
        """
        if not self._recent_outcomes:
            return None
        return self._recent_outcomes.count(outcome) / len(self._recent_outcomes)

    def on_update(self, values: dict[str, Any]) -> None:
        """Log the metrics SB3 recorded for one PPO update."""
        self.num_updates += 1
        metrics = {
            "policy_loss": float(values.get("train/policy_gradient_loss", 0.0)),
            "value_loss": float(values.get("train/value_loss", 0.0)),
            # SB3 records the entropy loss, the negated mean entropy.
            "entropy": -float(values.get("train/entropy_loss", 0.0)),
            "approx_kl": float(values.get("train/approx_kl", 0.0)),
            "clip_fraction": float(values.get("train/clip_fraction", 0.0)),
            "learning_rate": float(
                values.get(
                    "train/learning_rate",
                    self.config.ppo_config.core.learning_rate,
                )
            ),
        }
        self._last_update_metrics = metrics
        if self.metrics_logger is not None:
            self.metrics_logger.log_training_step(
                TrainingStepMetrics(
                    step=self.num_updates,
                    policy_loss=metrics["policy_loss"],
                    value_loss=metrics["value_loss"],
                    entropy=metrics["entropy"],
                    kl_divergence=max(metrics["approx_kl"], 0.0),
                    clip_fraction=min(max(metrics["clip_fraction"], 0.0), 1.0),
                    learning_rate=metrics["learning_rate"],
                    total_timesteps=self.total_timesteps,
                )
            )

    def _log_progress(self) -> None:
        """Log training progress since the last log and notify callbacks."""
        rewards, lengths = self._episode_rewards, self._episode_lengths
        kills, deaths = self._episode_kills, self._episode_deaths
        elapsed = time.monotonic() - self._training_start_monotonic
        # Count only this process's steps: a resumed run starts above zero.
        steps = self.total_timesteps - self._start_timesteps
        fps = steps / elapsed if elapsed > 0 else 0.0
        win_rate = self._rolling_rate("win")
        draw_rate = self._rolling_rate("draw")
        metrics: dict[str, Any] = {
            "timesteps": self.total_timesteps,
            "updates": self.num_updates,
            "fps": fps,
            "avg_episode_reward": float(np.mean(rewards)) if rewards else 0.0,
            "avg_episode_length": float(np.mean(lengths)) if lengths else 0.0,
            "avg_kills": float(np.mean(kills)) if kills else 0.0,
            "avg_deaths": float(np.mean(deaths)) if deaths else 0.0,
            "num_episodes": len(rewards),
            "total_episodes": self.completed_episodes,
            "win_rate": win_rate,
            "draw_rate": draw_rate,
            **self._last_update_metrics,
        }
        if self.metrics_logger is not None:
            self.metrics_logger.log_scalar("perf/fps", fps, self.num_updates)
            # The rolling rates are logged once there are episodes to rate, at
            # the env step, as evaluations are.
            if win_rate is not None and draw_rate is not None:
                self.metrics_logger.log_scalar(
                    "rollout/win_rate", win_rate, self.total_timesteps
                )
                self.metrics_logger.log_scalar(
                    "rollout/draw_rate", draw_rate, self.total_timesteps
                )

        logger.info(
            "Timesteps: %s | Updates: %d | FPS: %.1f | Episodes: %d | "
            "Win rate (last %d): %s | Avg reward: %.3f | Policy loss: %.4f | "
            "Value loss: %.4f | Entropy: %.4f | Approx KL: %.5f",
            f"{self.total_timesteps:,}",
            self.num_updates,
            fps,
            len(rewards),
            len(self._recent_outcomes),
            "n/a" if win_rate is None else f"{win_rate:.2f}",
            metrics["avg_episode_reward"],
            self._last_update_metrics.get("policy_loss", 0.0),
            self._last_update_metrics.get("value_loss", 0.0),
            self._last_update_metrics.get("entropy", 0.0),
            self._last_update_metrics.get("approx_kl", 0.0),
        )
        self._episode_rewards = []
        self._episode_lengths = []
        self._episode_kills = []
        self._episode_deaths = []
        self._invoke_callbacks({"type": "progress", "metrics": metrics})

    def _save_checkpoint(self) -> Path | None:
        """Save the model as an SB3 archive named after its step count."""
        if self.model is None:
            return None
        checkpoint_path = (
            self.config.resolved_checkpoint_dir
            / f"checkpoint_{self.total_timesteps}.zip"
        )
        # Renamed into place, so that a process killed here leaves a checkpoint
        # already saved at this step whole.
        partial_path = checkpoint_path.with_name(f".{checkpoint_path.name}.tmp")
        try:
            self.model.save(partial_path)
            move_into_place(partial_path, checkpoint_path)
        finally:
            partial_path.unlink(missing_ok=True)
        logger.info("Saved checkpoint: %s", checkpoint_path)
        self._invoke_callbacks({"type": "checkpoint", "path": str(checkpoint_path)})
        return checkpoint_path

    def _evaluation_opponent(self) -> str:
        """What the run is evaluated against: its fixed model, or a stage."""
        return self.config.opponent_model_id or evaluation_stage(self.config.opponent)

    def _run_evaluation(
        self, opponent: str | None = None, tag: str = "eval"
    ) -> dict[str, Any]:
        """Play evaluation episodes against one opponent.

        Plays `eval_episodes` one-life episodes on an evaluation environment
        of its own, sampling actions from the policy as training does, and
        reports wins, losses, draws, the win rate and its 95% Wilson
        interval. Episodes end as training episodes do, capped at
        max_eval_episode_steps. Each evaluation builds its own environment
        (new rooms, the same seeds) and closes it: the server removes a room
        left idle for 10 minutes, so a room kept between evaluations could
        be gone by the next one. The training environment is not touched.

        Args:
            opponent: A stage or a registry model's ID (the run's evaluation
                opponent if None)
            tag: Tag of the evaluation's metrics record

        Returns:
            Dictionary of evaluation metrics
        """
        if self.model is None:
            raise RuntimeError("Must call setup() first")
        eval_seed = None if self.config.seed is None else self.config.seed + 1
        opponent = opponent or self._evaluation_opponent()
        model_opponent = self._build_model_opponent(opponent)
        eval_env = self._env_factory(
            self.config,
            EnvSpec(
                role="eval",
                num_envs=min(self.config.num_envs, self.config.eval_episodes),
                seed=eval_seed,
                max_episode_steps=min(
                    self.config.max_episode_steps,
                    self.config.max_eval_episode_steps,
                ),
                opponent=opponent,
                model_opponent=model_opponent,
            ),
        )
        logger.info(
            "Running evaluation (%d episodes against %s)...",
            self.config.eval_episodes,
            opponent,
        )
        try:
            result = run_policy_episodes(
                self.model, eval_env, self.config.eval_episodes
            )
        finally:
            eval_env.close()
        summary = result.summary()
        metrics: dict[str, Any] = {
            "eval_opponent": opponent,
            "eval_episodes": summary["episodes"],
            "eval_wins": summary["wins"],
            "eval_losses": summary["losses"],
            "eval_draws": summary["draws"],
            "eval_win_rate": summary["win_rate"],
            "eval_win_rate_low": summary["win_rate_low"],
            "eval_win_rate_high": summary["win_rate_high"],
            "eval_avg_reward": summary["avg_reward"],
            "eval_reward_std": summary["std_reward"],
            "eval_avg_length": summary["avg_length"],
            "eval_avg_kills": summary["avg_kills"],
            "eval_avg_deaths": summary["avg_deaths"],
            "eval_kd_ratio": summary["kd_ratio"],
            "eval_play": result.play_counts(),
        }
        self._log_evaluation(metrics, tag)
        return metrics

    def _log_evaluation(self, metrics: dict[str, Any], tag: str) -> None:
        """Log an evaluation's results and write its one metrics record."""
        logger.info(
            "Evaluation vs %s at %s steps: %d episodes, %d wins, %d losses, "
            "%d draws, win rate %.3f (95%% CI %.3f to %.3f), avg reward %.3f, "
            "avg length %.1f; %s",
            metrics["eval_opponent"],
            f"{self.total_timesteps:,}",
            metrics["eval_episodes"],
            metrics["eval_wins"],
            metrics["eval_losses"],
            metrics["eval_draws"],
            metrics["eval_win_rate"],
            metrics["eval_win_rate_low"],
            metrics["eval_win_rate_high"],
            metrics["eval_avg_reward"],
            metrics["eval_avg_length"],
            metrics["eval_play"].describe(),
        )
        if self.metrics_logger is not None:
            # One record per evaluation, at the training step it measured.
            self.metrics_logger.log_scalars(
                tag,
                {
                    "episodes": float(metrics["eval_episodes"]),
                    "wins": float(metrics["eval_wins"]),
                    "losses": float(metrics["eval_losses"]),
                    "draws": float(metrics["eval_draws"]),
                    "win_rate": metrics["eval_win_rate"],
                    "win_rate_low": metrics["eval_win_rate_low"],
                    "win_rate_high": metrics["eval_win_rate_high"],
                    "avg_reward": metrics["eval_avg_reward"],
                    "avg_length": metrics["eval_avg_length"],
                    **{
                        name: float(value)
                        for name, value in metrics["eval_play"].model_dump().items()
                    },
                },
                self.total_timesteps,
            )

    async def _finish_training(self) -> ModelMetadata | None:
        """Evaluate and register the final model, or checkpoint an unfinished one."""
        if not self.finished:
            self._save_checkpoint()
            return None
        logger.info("Registering final model...")
        return self._register_model(
            [self._run_evaluation()], self.config.opponent_model_id
        )

    def _register_model(
        self, evaluations: list[dict[str, Any]], opponent_model_id: str | None
    ) -> ModelMetadata:
        """Register the model as it is now, as the registry's next generation.

        Args:
            evaluations: Its evaluations' metrics, at least one. The
                metadata's training metrics are the first one's, except the
                episode count, which is the training episodes completed
            opponent_model_id: The model it trained against, if any

        Returns:
            Metadata of the registered model
        """
        if self.model is None or self.registry is None:
            raise RuntimeError("Components not initialized")

        eval_metrics = evaluations[0]
        training_duration = time.monotonic() - self._training_start_monotonic

        training_metrics = TrainingMetrics(
            total_episodes=self.completed_episodes,
            total_timesteps=self.total_timesteps,
            average_reward=eval_metrics["eval_avg_reward"],
            average_episode_length=eval_metrics["eval_avg_length"],
            win_rate=eval_metrics["eval_win_rate"],
            average_kills=eval_metrics["eval_avg_kills"],
            average_deaths=eval_metrics["eval_avg_deaths"],
            kills_deaths_ratio=eval_metrics["eval_kd_ratio"],
        )
        model_id = self.registry.register_sb3_model(
            model=self.model,
            opponent_model_id=opponent_model_id,
            training_metrics=training_metrics,
            hyperparameters={
                **self._hyperparameters(),
                "reward": asdict(self.config.reward_config),
            },
            training_duration_seconds=training_duration,
            evaluations=[
                OpponentEvaluation(
                    opponent=metrics["eval_opponent"],
                    episodes=metrics["eval_episodes"],
                    wins=metrics["eval_wins"],
                    losses=metrics["eval_losses"],
                    draws=metrics["eval_draws"],
                    win_rate=metrics["eval_win_rate"],
                    win_rate_low=metrics["eval_win_rate_low"],
                    win_rate_high=metrics["eval_win_rate_high"],
                    play=metrics["eval_play"],
                )
                for metrics in evaluations
            ],
            decision_ticks=self.config.decision_ticks,
        )
        logger.info("Model registered as: %s", model_id)
        return self.registry.get_metadata(model_id)

    def register_callback(self, callback: Callable[[dict[str, Any]], None]) -> None:
        """Register a callback for training events.

        Callbacks receive dictionaries with:
        - "type": Event type ("progress", "evaluation", "checkpoint", and
          "snapshot" in self-play)
        - "metrics": Relevant metrics for the event ("path" for checkpoints)

        Args:
            callback: Function to call on training events
        """
        self._callbacks.append(callback)

    def register_step_callback(self, callback: Callable[[], None]) -> None:
        """Register a callback for every vector step, called once it is handled."""
        self._step_callbacks.append(callback)

    def _invoke_callbacks(self, event: dict[str, Any]) -> None:
        for callback in self._callbacks:
            _call_contained(callback, event)

    def stop(self) -> None:
        """Signal the training loop to stop after the current step.

        A run that has steps left then saves a checkpoint and registers no
        model.
        """
        logger.info("Stopping training...")
        self.is_running = False

    async def cleanup(self) -> None:
        """Close the training environment and the metrics logger."""
        logger.info("Cleaning up training resources...")
        if self.env is not None:
            self.env.close()
            self.env = None
        if self.metrics_logger is not None:
            self.metrics_logger.close()
            self.metrics_logger = None
        logger.info("Cleanup complete")

    async def __aenter__(self) -> TrainingOrchestrator:
        await self.setup()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: object,
    ) -> None:
        await self.cleanup()
