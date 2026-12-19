"""Self-play: one learner trained against a pool of its own snapshots.

`SelfPlayTrainer` is the training orchestrator for `opponent: self_play`. One
SB3 `PPO` learns for the whole run. At the first update boundary at or after
each multiple of `snapshot_interval` env steps the learner is evaluated and a
frozen copy of it, a snapshot, is registered as the registry's next
generation. Each training episode's opponent is drawn from the registry's
models and the rule-based bot (`OpponentPool`), and each model plays at its own
decision interval.
"""

from __future__ import annotations

import logging
from dataclasses import replace

from bot.gym.model_opponent import ModelOpponent
from bot.gym.opponents import Opponent, VariedRuleBasedOpponent
from bot.training.opponent_pool import OpponentPool
from bot.training.orchestrator import (
    EnvFactory,
    TrainingOrchestrator,
    stepped_env_factory,
)
from bot.training.orchestrator_config import OrchestratorConfig
from bot.training.registry import ModelMetadata

logger = logging.getLogger(__name__)


class SelfPlayTrainer(TrainingOrchestrator):
    """Trains one learner against its past snapshots and the rule-based bot.

    The run's results are its snapshots: nothing more is registered when it
    ends. A checkpoint is saved then, so the steps since the last snapshot
    are kept and the run can be resumed. `train` returns the last snapshot
    taken in this process, or None if it took none.

    Attributes:
        pool: The opponents training episodes are drawn from
    """

    def __init__(
        self,
        config: OrchestratorConfig,
        env_factory: EnvFactory = stepped_env_factory,
    ) -> None:
        super().__init__(config, env_factory)
        self.pool: OpponentPool | None = None
        self._last_snapshot: ModelMetadata | None = None
        # Multiples of snapshot_interval whose snapshot has been taken.
        self._multiples_done = 0

    @property
    def finished(self) -> bool:
        """Whether the run reached its total steps with no snapshot left to take."""
        return (
            self.total_timesteps >= self.config.total_timesteps
            and not self._snapshot_due
        )

    @property
    def _multiples_reached(self) -> int:
        return self.total_timesteps // self.config.snapshot_interval

    @property
    def _snapshot_due(self) -> bool:
        return self._multiples_reached > self._multiples_done

    def _build_training_opponent(self) -> Opponent:
        """Check the registry's model files, then open the pool to draw from.

        Raises:
            ModelFileMissingError: If a registry entry's model file is missing
        """
        if self.registry is None or self.policies is None:
            raise RuntimeError("Must call setup() first")
        self.registry.check_model_files()
        self.pool = OpponentPool(
            self.registry,
            self.config.opponent_sampling,
            self.config.seed,
            ticks_per_step=self.config.ticks_per_step,
        )
        logger.info("Opponent pool: %s", ", ".join(self.pool.model_ids) or "empty")
        return ModelOpponent(
            self.policies,
            self.pool.draw,
            VariedRuleBasedOpponent(self.config.seed),
            decision_ticks=self.policies.decision_ticks,
        )

    def load_checkpoint(self, checkpoint_path: str) -> list[str]:
        """Resume the learner, its optimiser and its step count.

        The pool was read from the registry in `setup`. The registry also
        tells whether the latest snapshot due by the checkpoint's step was
        taken; if not (its evaluation failed, or the run stopped within a
        rollout), it is taken at the first update boundary. Only models
        registered after the starting model can be this run's snapshots: the
        step counts of those before it are from other runs.

        If the starting model is no longer in the registry, `init_model_id` is
        cleared from `config`: a new snapshot can get that model's ID, and
        would be taken for it when the run resumes again.
        """
        replaced = super().load_checkpoint(checkpoint_path)
        if self.registry is None:
            raise RuntimeError("Must call setup() before load_checkpoint()")
        models = self.registry.list_models()
        start = next(
            (m for m in models if m.model_id == self.config.init_model_id), None
        )
        if start is None:
            self.config = replace(self.config, init_model_id=None)
        step = self.total_timesteps
        reached = self._multiples_reached
        taken = any(
            reached * self.config.snapshot_interval
            <= m.training_metrics.total_timesteps
            <= step
            for m in models
            if start is None or m.generation > start.generation
        )
        self._multiples_done = reached if taken or reached == 0 else reached - 1
        return replaced

    def on_update_boundary(self) -> None:
        """Take a snapshot if a multiple of the interval has been reached."""
        if self._snapshot_due:
            self._take_snapshot()
            self._multiples_done = self._multiples_reached

    def _take_snapshot(self) -> None:
        """Evaluate the learner and register a copy of it.

        It plays the rule-based bot, whose result fills the training metrics
        so that they compare across generations, and the pool's latest model
        if there is one.
        """
        if self.registry is None or self.pool is None:
            raise RuntimeError("Must call setup() first")
        previous = self.pool.latest
        logger.info("Taking a snapshot at %s steps", f"{self.total_timesteps:,}")
        results = [self._run_evaluation("rule_based", tag="snapshot/vs_rule_based")]
        if previous is not None:
            results.append(self._run_evaluation(previous, tag="snapshot/vs_previous"))
        metadata = self._register_model(results, opponent_model_id=previous)
        self._last_snapshot = metadata
        self.pool.refresh()
        self._invoke_callbacks(
            {
                "type": "snapshot",
                "metrics": {
                    "timesteps": self.total_timesteps,
                    "generation": metadata.generation,
                    "model_id": metadata.model_id,
                },
            }
        )

    async def _finish_training(self) -> ModelMetadata | None:
        self._save_checkpoint()
        if self._last_snapshot is None:
            logger.warning("The run ended without taking a snapshot")
        return self._last_snapshot
