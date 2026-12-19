"""The lineup trainer: one learner trained on many lineups' rooms at once.

`LineupTrainer` runs a lineup spec. Each lineup's rooms are stepped in a worker
process of its own (`LineupVecEnv`), and one SB3 `PPO` learns from all of them.
The parent owns the learner and the opponent pool. As in self-play
(`SelfPlayTrainer`), at the first update boundary at or after each multiple of the
spec's snapshot interval the learner is evaluated and registered as the registry's
next generation, a snapshot: against `rule_based`, against the run's latest model
and against each of the spec's extra evaluations. The snapshot joins the pool and
becomes `latest`, and its weights reach every worker before the next rollout, so
which weights play depends on the step count, not on the wall clock. Every model
plays at its own decision interval, and the learner decides every `decision_steps`
server steps of the default ticks per step.

The run's registry is any registry of matching models that holds its starting
model; `bot2/models/`, the shipped models, is refused. A run stops at the stop step, once a
file named STOP is in its output directory, on Ctrl+C and on an error, and saves a
checkpoint each time; `resume` continues from one.
"""

from __future__ import annotations

import logging
import os
import sys
import time
from collections import Counter, deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecEnv

from bot.atomic_file import move_into_place
from bot.config.ppo_config import model_hyperparameters
from bot.gym.opponents import Opponent, RuleBasedOpponent, VariedRuleBasedOpponent
from bot.gym.stepped_env import SteppedVecEnv
from bot.gym.termination import TerminationConfig
from bot.models import DEFAULT_TICKS_PER_STEP, RoomSettings
from bot.models.scenarios import (
    DEFAULT_SCENARIO_EPISODES,
    SWITCHES,
    Scenario,
    ScenarioSettings,
)
from bot.training.lineups.numpy_policy import PolicyWeights, export_weights
from bot.training.lineups.seats import (
    LATEST,
    RULE_BASED,
    RULE_BASED_VARIED,
    SEAT_KEYWORDS,
    PoolState,
)
from bot.training.lineups.spec import LearningRateSchedule, SpecFile, check_spec
from bot.training.lineups.vec_env import LineupVecEnv
from bot.training.lineups.worker import (
    SnapshotUpdate,
    WorkerConfig,
    WorkerEnvSpec,
    stepped_env,
)
from bot.training.opponent_pool import (
    FrozenPolicies,
    OpponentPool,
    fixed_model_opponent,
)
from bot.training.orchestrator import is_sb3_checkpoint
from bot.training.policy_rollout import run_policy_episodes
from bot.training.registry import (
    ModelMetadata,
    ModelRegistry,
    OpponentEvaluation,
    TrainingMetrics,
    check_checkpoint_spaces,
)

logger = logging.getLogger(__name__)

COMMITTED_REGISTRY_DIR = Path(__file__).resolve().parents[4] / "models"
"""The committed registry, `bot2/models/` (the shipped models), which runs must not
write to."""

LOG_INTERVAL_ROLLOUTS = 50
"""Rollouts between the log lines of each lineup's win rate."""

RECENT_EPISODES = 3000
"""Episodes of each lineup its logged win rate covers."""

STOP_FILE = "STOP"
"""A file of this name in the output directory stops the run at the next step."""


class CommittedRegistryError(ValueError):
    """The run was given `bot2/models/`, which it would write to."""


@dataclass(frozen=True)
class EvalEnvSpec:
    """What the trainer asks its evaluation environment factory for.

    Attributes:
        opponent: What the evaluation plays: a stage or a registry model's ID
        num_opponents: Opponent players in each room
        num_envs: Rooms
        seed: Seed of the rooms
        max_episode_steps: Server steps before an episode is a draw
        decision_steps: Server steps each decision of the learner spans
        opponents: One opponent per opponent player
        room_settings: What the rooms are created with: the run's
        scenarios: The scenarios the rooms draw, in place of room_settings: the
            run's
        scenario_episodes: Episodes a room plays in a scenario, with scenarios
    """

    opponent: str
    num_opponents: int
    num_envs: int
    seed: int
    max_episode_steps: int
    decision_steps: int
    opponents: Sequence[Opponent]
    room_settings: RoomSettings = field(default_factory=RoomSettings)
    scenarios: ScenarioSettings | None = None
    scenario_episodes: int = DEFAULT_SCENARIO_EPISODES


EvalEnvFactory = Callable[[EvalEnvSpec], VecEnv]
"""Builds an evaluation's environment (a fake one in tests)."""


def stepped_eval_env_factory(url: str) -> EvalEnvFactory:
    """The default evaluation environment: stepped rooms on the game server."""

    def make(spec: EvalEnvSpec) -> VecEnv:
        return SteppedVecEnv(
            spec.num_envs,
            url,
            seed=spec.seed,
            max_episode_steps=spec.max_episode_steps,
            decision_steps=spec.decision_steps,
            opponent=spec.opponents[0],
            extra_opponents=spec.opponents[1:],
            termination_config=(
                TerminationConfig.one_life(spec.max_episode_steps)
                if spec.num_opponents == 1
                else TerminationConfig.last_one_standing(
                    spec.num_opponents, spec.max_episode_steps
                )
            ),
            room_settings=spec.room_settings,
            scenarios=spec.scenarios,
            scenario_episodes=spec.scenario_episodes,
            room_name_prefix="Evaluation",
            player_name="EvalBot",
        )

    return make


def is_committed_registry(path: str | Path) -> bool:
    """Whether a path names `bot2/models/`, however it is written."""

    def normal(p: Path) -> str:
        return os.path.normcase(str(p.expanduser().resolve()))

    return normal(Path(path)) == normal(COMMITTED_REGISTRY_DIR)


@dataclass
class LineupRunResult:
    """What a run did.

    Attributes:
        snapshots: The snapshots it registered, in order
        checkpoint: The checkpoint it saved last
        interrupted: Whether it ended on Ctrl+C
        episodes: Training episodes finished in each lineup's rooms
        scenarios: Training episodes finished in each scenario, from the
            episodes' infos
    """

    snapshots: list[ModelMetadata] = field(default_factory=list)
    checkpoint: Path | None = None
    interrupted: bool = False
    episodes: list[int] = field(default_factory=list)
    scenarios: Counter[Scenario] = field(default_factory=Counter)


@dataclass(frozen=True)
class LearningRate:
    """The spec's learning-rate schedule as SB3 calls it, from the progress remaining.

    SB3 counts progress from step 0 to the planned steps, since the trainer has
    `learn` end there. It saves the schedule in the learner's checkpoints, so this
    is a plain object that pickles.
    """

    schedule: LearningRateSchedule
    start_steps: int
    planned_steps: int

    def __call__(self, progress_remaining: float) -> float:
        steps = (1.0 - progress_remaining) * self.planned_steps
        return self.schedule.value(steps, self.start_steps, self.planned_steps)


@dataclass
class _Run:
    """What `LineupTrainer.run` sets up before it trains."""

    registry: ModelRegistry
    policies: FrozenPolicies
    pool: OpponentPool
    start: ModelMetadata
    env: LineupVecEnv
    learner: PPO


class _Callback(BaseCallback):
    """Feeds SB3's training loop into the trainer's hooks."""

    def __init__(
        self,
        on_update_boundary: Callable[[], None],
        on_step: Callable[[np.ndarray, list[dict[str, Any]]], bool],
    ) -> None:
        super().__init__()
        self._on_update_boundary = on_update_boundary
        self._on_step_hook = on_step

    def _on_rollout_start(self) -> None:
        self._on_update_boundary()

    def _on_step(self) -> bool:
        return self._on_step_hook(self.locals["dones"], self.locals["infos"])


class LineupTrainer:
    """Runs a lineup spec: workers, the learner, snapshots, checkpoints and resume.

    Attributes:
        spec_file: The spec and what identifies its file
        latest: The run's newest snapshot, or the starting model before the first
        start_steps: The starting model's steps, where the schedules start
        stop_step: The step the run stops at
    """

    def __init__(
        self,
        spec_file: SpecFile,
        *,
        registry_path: str | Path,
        out_dir: str | Path,
        server_url: str,
        init_model_id: str | None = None,
        stop_after: int | None = None,
        resume: str | Path | None = None,
        device: str = "auto",
        worker_env_factory: Callable[[WorkerEnvSpec], Any] = stepped_env,
        eval_env_factory: EvalEnvFactory | None = None,
        context: Any | None = None,
    ) -> None:
        """Set up a run; nothing starts until `run`.

        Args:
            spec_file: The loaded spec
            registry_path: The run's registry, any registry of matching models
                that holds the starting model
            out_dir: Where checkpoints go, and where a STOP file stops the run
            server_url: The game server's base URL
            init_model_id: The starting model, in place of the spec's
            stop_after: Steps to train from the starting model's steps, in place
                of the spec's stop step
            resume: A checkpoint of this run to continue from
            device: Torch device of the learner
            worker_env_factory: Builds each worker's environment; a module-level
                function, since it is sent to the worker
            eval_env_factory: Builds each evaluation's environment (stepped rooms
                on `server_url` if None)
            context: The multiprocessing context of the workers (spawn if None)

        Raises:
            CommittedRegistryError: If the registry is `bot2/models/`
        """
        if is_committed_registry(registry_path):
            raise CommittedRegistryError(
                f"The registry {registry_path} is bot2/models/, the shipped models, "
                "which a run would write its snapshots to. Train into a registry of "
                "your own, for example --registry ./lineup_registry"
            )
        self.spec_file = spec_file
        self.spec = spec_file.spec
        self._registry_path = Path(registry_path)
        self._out_dir = Path(out_dir)
        self._server_url = server_url
        self._init_model_id = init_model_id or self.spec.init_model_id
        self._stop_after = stop_after
        self._resume = None if resume is None else Path(resume)
        self._device = device
        self._worker_env_factory = worker_env_factory
        self._eval_env_factory = eval_env_factory or stepped_eval_env_factory(
            server_url
        )
        self._context = context

        self.latest = self._init_model_id
        self.start_steps = 0
        self.stop_step = 0
        self._run: _Run | None = None
        self._multiples_done = 0
        self._last_checkpoint_step = 0
        self._rollouts = 0
        self._started = 0.0
        self._first_step = 0
        self._completed_episodes = 0
        self._recent: list[deque[tuple[str | None, int]]] = []
        self._result = LineupRunResult()

    @property
    def registry(self) -> ModelRegistry | None:
        """The run's registry, once `run` has opened it."""
        return None if self._run is None else self._run.registry

    @property
    def env(self) -> LineupVecEnv | None:
        """The workers' vector environment, once `run` has started it."""
        return None if self._run is None else self._run.env

    @property
    def learner(self) -> PPO | None:
        """The model being trained, once `run` has loaded it."""
        return None if self._run is None else self._run.learner

    @property
    def steps(self) -> int:
        """Environment steps the learner has been trained on, the starting model's too."""
        return 0 if self._run is None else self._run.learner.num_timesteps

    @property
    def _state(self) -> _Run:
        if self._run is None:
            raise RuntimeError("Must call run() first")
        return self._run

    def run(self) -> LineupRunResult:
        """Train until the stop step, a STOP file, Ctrl+C or an error.

        A checkpoint is saved whenever the run ends. An error is raised after it,
        and the workers are closed in every case.

        Raises:
            LineupSpecError: If the spec does not fit the registry
            WorkerError: If a worker failed, with its traceback
            ValueError: If the checkpoint to resume is not an SB3 archive or is
                already at the stop step
        """
        self._prepare()
        return self._train()

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def _prepare(self) -> None:
        """Check the spec, start the workers and load the learner."""
        registry = ModelRegistry(self._registry_path)
        registry.check_model_files()
        policies = FrozenPolicies(registry, "cpu")
        start = check_spec(
            self.spec,
            registry,
            policies,
            init_model_id=self._init_model_id,
            stop_after=self._stop_after,
        )
        self.start_steps = start.training_metrics.total_timesteps
        self.stop_step = (
            self.spec.stop_step
            if self._stop_after is None
            else self.start_steps + self._stop_after
        )
        snapshots: list[ModelMetadata] = []
        if self._resume is not None:
            if not is_sb3_checkpoint(self._resume):
                raise ValueError(f"{self._resume} is not an SB3 checkpoint")
            check_checkpoint_spaces(self._resume)
            snapshots = self._snapshots_of_this_run(registry, start)
        pool = OpponentPool(registry, seed=self.spec.seed)
        self.latest = snapshots[-1].model_id if snapshots else start.model_id
        self._out_dir.mkdir(parents=True, exist_ok=True)

        env = LineupVecEnv(self._worker_configs(policies, pool), self._context)
        try:
            learner = self._load_learner(registry, start, env)
        except BaseException:
            env.close()
            raise
        self._run = _Run(registry, policies, pool, start, env, learner)
        self._recent = [deque(maxlen=RECENT_EPISODES) for _ in self.spec.lineups]
        self._result.episodes = [0] * len(self.spec.lineups)
        self._init_progress()

    def _snapshots_of_this_run(
        self, registry: ModelRegistry, start: ModelMetadata
    ) -> list[ModelMetadata]:
        """The snapshots this run registered before it was resumed, in order.

        They are the models registered after the starting model by a run of this
        spec. Other models the registry holds, or another spec's run registered,
        can be later generations too.
        """
        return [
            m
            for m in registry.list_models()
            if m.generation > start.generation
            and m.hyperparameters.get("lineup_spec", {}).get("name")
            == self.spec_file.name
        ]

    def _needed_models(self, pool: OpponentPool) -> list[str]:
        """Every model a seat may draw: those named, the latest, and the pool's."""
        needed = {
            name
            for lineup in self.spec.lineups
            for seat in lineup
            for name in seat
            if name not in SEAT_KEYWORDS
        }
        if self.spec.uses_latest():
            needed.add(self.latest)
        if self.spec.uses_pool():
            needed.update(pool.model_ids)
        return sorted(needed)

    def _worker_configs(
        self, policies: FrozenPolicies, pool: OpponentPool
    ) -> list[WorkerConfig]:
        needed = self._needed_models(pool)
        weights: dict[str, PolicyWeights] = {
            model_id: export_weights(policies(model_id)) for model_id in needed
        }
        decision_ticks = {
            model_id: policies.decision_ticks(model_id) for model_id in needed
        }
        spec = self.spec
        return [
            WorkerConfig(
                index=index,
                url=self._server_url,
                num_envs=spec.rooms_per_worker,
                seed=spec.seed,
                lineup=tuple(tuple(seat) for seat in lineup),
                max_episode_steps=spec.max_episode_steps,
                decision_steps=spec.decision_steps,
                reward=(
                    spec.free_for_all_reward
                    if len(lineup) > 1
                    else spec.one_v_one_reward
                ).model_dump(),
                sampling=spec.opponent_sampling.to_sampling(),
                policies=weights,
                decision_ticks=decision_ticks,
                pool=PoolState(list(pool.model_ids), self.latest),
                room_settings=spec.room_settings,
                scenarios=spec.scenario_settings,
                scenario_episodes=spec.scenario_episodes,
                env_factory=self._worker_env_factory,
            )
            for index, lineup in enumerate(spec.lineups)
        ]

    def _entropy(self, steps: int) -> float:
        return self.spec.entropy.value(steps, self.start_steps, self.spec.planned_steps)

    def _load_learner(
        self, registry: ModelRegistry, start: ModelMetadata, env: LineupVecEnv
    ) -> PPO:
        """The learner: the checkpoint to resume, or the starting model."""
        path = self._resume or registry.registry_path / start.checkpoint_path
        learning_rate = LearningRate(
            self.spec.learning_rate, self.start_steps, self.spec.planned_steps
        )
        learner = PPO.load(
            path,
            env=env,
            device=self._device,
            seed=self.spec.seed,
            custom_objects={
                "learning_rate": learning_rate,
                "lr_schedule": learning_rate,
                "ent_coef": self.spec.entropy.start,
                "n_envs": env.num_envs,
                **self.spec.ppo.overrides(),
            },
        )
        if learner.num_timesteps >= self.stop_step:
            raise ValueError(
                f"{path} is at {learner.num_timesteps:,} steps, at or past the stop "
                f"step {self.stop_step:,}"
            )
        logger.info(
            "Learner loaded from %s at %s steps", path, f"{learner.num_timesteps:,}"
        )
        return learner

    def _init_progress(self) -> None:
        """Count the snapshots already due, and start the clocks."""
        state = self._state
        interval = self.spec.snapshot_interval
        steps = self.steps
        reached = steps // interval
        done = self.start_steps // interval
        if reached > done:
            # A resumed run: the latest multiple's snapshot may not have been taken,
            # if its evaluation failed or the run stopped within a rollout.
            taken = any(
                reached * interval <= m.training_metrics.total_timesteps <= steps
                for m in self._snapshots_of_this_run(state.registry, state.start)
            )
            done = reached if taken else reached - 1
        self._multiples_done = done
        self._last_checkpoint_step = steps
        self._started = time.monotonic()
        self._first_step = steps

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------

    def _train(self) -> LineupRunResult:
        """Run `learn` to the stop step, checkpoint, and close the workers."""
        state = self._state
        try:
            logger.info(
                "Training from %s steps to %s, %d lineups of %d rooms",
                f"{self.steps:,}",
                f"{self.stop_step:,}",
                len(self.spec.lineups),
                self.spec.rooms_per_worker,
            )
            try:
                state.learner.learn(
                    # SB3 adds the steps already done, so the schedules end at the
                    # planned steps whatever step a resumed run starts from.
                    self.spec.planned_steps - self.steps,
                    callback=_Callback(self.on_update_boundary, self.on_step),
                    reset_num_timesteps=False,
                    log_interval=sys.maxsize,
                )
            except KeyboardInterrupt:
                logger.warning("Interrupted")
                self._result.interrupted = True
            finally:
                # Also after an error: the weights are still good.
                self._result.checkpoint = self._save_checkpoint()
                self._log_scenarios()
        finally:
            state.env.close()
        return self._result

    def on_update_boundary(self) -> None:
        """Before each rollout: entropy, snapshot, checkpoint and logging."""
        steps = self.steps
        self._state.learner.ent_coef = self._entropy(steps)
        if steps // self.spec.snapshot_interval > self._multiples_done:
            self._take_snapshot()
            self._multiples_done = steps // self.spec.snapshot_interval
        if steps - self._last_checkpoint_step >= self.spec.checkpoint_interval:
            self._save_checkpoint()
            self._last_checkpoint_step = steps
        if self._rollouts % LOG_INTERVAL_ROLLOUTS == 0:
            self._log_progress()
        self._rollouts += 1

    def on_step(self, dones: np.ndarray, infos: list[dict[str, Any]]) -> bool:
        """After each step: record finished episodes; whether to go on."""
        rooms = self.spec.rooms_per_worker
        for i in np.flatnonzero(dones):
            episode = infos[i].get("episode")
            if episode is None:
                continue
            self._completed_episodes += 1
            lineup = int(i) // rooms
            self._result.episodes[lineup] += 1
            self._recent[lineup].append(
                (episode.get("outcome"), int(episode.get("l", 0)))
            )
            scenario = episode.get("scenario")
            if scenario:
                self._result.scenarios[
                    Scenario(scenario["map"], *(scenario[s] for s in SWITCHES))
                ] += 1
        return self.steps < self.stop_step and not (self._out_dir / STOP_FILE).exists()

    def _log_progress(self) -> None:
        seconds = max(time.monotonic() - self._started, 1e-6)
        rate = (self.steps - self._first_step) / seconds
        logger.info("%s steps, %.0f/s", f"{self.steps:,}", rate)
        for lineup, episodes in zip(self.spec.lineups, self._recent, strict=True):
            if episodes:
                wins = sum(outcome == "win" for outcome, _ in episodes)
                length = sum(steps for _, steps in episodes) / len(episodes)
                logger.info(
                    "  %6.1f%% won, %4.0f steps: %s",
                    100 * wins / len(episodes),
                    length,
                    " + ".join("/".join(seat) for seat in lineup),
                )
        self._log_scenarios()

    def _log_scenarios(self) -> None:
        """With scenarios, how many the run's episodes played, and on which maps."""
        played = self._result.scenarios
        if self.spec.scenarios is None or not played:
            return
        by_map: Counter[str] = Counter()
        for scenario, episodes in played.items():
            by_map[scenario.map_type] += episodes
        logger.info(
            "  %d scenarios on %d maps played; episodes by map: %s",
            len(played),
            len(by_map),
            ", ".join(f"{m} {n}" for m, n in sorted(by_map.items())),
        )

    def _save_checkpoint(self) -> Path | None:
        """Save the learner as `checkpoint_<steps>.zip`, renamed into place once whole."""
        if self._run is None:
            return None
        path = self._out_dir / f"checkpoint_{self.steps}.zip"
        partial = path.with_name(f".{path.name}.tmp")
        try:
            self._run.learner.save(partial)
            move_into_place(partial, path)
        finally:
            partial.unlink(missing_ok=True)
        logger.info("Saved checkpoint %s", path)
        return path

    # ------------------------------------------------------------------
    # Snapshots
    # ------------------------------------------------------------------

    def _take_snapshot(self) -> None:
        """Evaluate the learner, register it, and send it to every worker.

        A failed evaluation registers nothing; its error stops the run.
        """
        state = self._state
        previous = self.latest
        logger.info("Taking a snapshot at %s steps", f"{self.steps:,}")
        evaluations = [
            self._evaluate(RULE_BASED, 1),
            self._evaluate(previous, 1),
            *(
                self._evaluate(
                    previous if extra.opponent == LATEST else extra.opponent,
                    extra.num_opponents,
                )
                for extra in self.spec.extra_evaluations
            ),
        ]
        metadata = self._register(evaluations, previous)
        self._result.snapshots.append(metadata)
        state.pool.refresh()
        self.latest = metadata.model_id
        state.env.send_snapshot(
            SnapshotUpdate(
                model_id=metadata.model_id,
                weights=export_weights(state.learner.policy),
                decision_ticks=metadata.decision_ticks,
                pool=list(state.pool.model_ids),
                latest=self.latest,
            )
        )
        logger.info("Registered snapshot %s", metadata.model_id)

    def _eval_opponent(self, opponent: str, seat: int) -> Opponent:
        if opponent == RULE_BASED:
            return RuleBasedOpponent()
        if opponent == RULE_BASED_VARIED:
            return VariedRuleBasedOpponent(self.spec.seed + 1 + seat)
        return fixed_model_opponent(
            self._state.policies, opponent, DEFAULT_TICKS_PER_STEP
        )

    def _evaluate(
        self, opponent: str, num_opponents: int
    ) -> tuple[OpponentEvaluation, dict[str, float]]:
        """Play the spec's evaluation episodes against an opponent."""
        episodes = self.spec.eval_episodes
        env = self._eval_env_factory(
            EvalEnvSpec(
                opponent=opponent,
                num_opponents=num_opponents,
                num_envs=min(self.spec.rooms_per_worker, episodes),
                seed=self.spec.seed + 1,
                max_episode_steps=self.spec.max_episode_steps,
                decision_steps=self.spec.decision_steps,
                opponents=[
                    self._eval_opponent(opponent, seat) for seat in range(num_opponents)
                ],
                room_settings=self.spec.room_settings,
                scenarios=self.spec.scenario_settings,
                scenario_episodes=self.spec.scenario_episodes,
            )
        )
        try:
            result = run_policy_episodes(self._state.learner, env, episodes)
        finally:
            env.close()
        summary = result.summary()
        low, high = result.win_rate_interval()
        logger.info(
            "Evaluation vs %s%s: %d episodes, win rate %.3f (95%% CI %.3f to %.3f)",
            opponent,
            f" x{num_opponents}" if num_opponents > 1 else "",
            result.episodes,
            result.win_rate,
            low,
            high,
        )
        evaluation = OpponentEvaluation(
            opponent=opponent,
            num_opponents=num_opponents,
            episodes=result.episodes,
            wins=result.wins,
            losses=result.losses,
            draws=result.draws,
            win_rate=result.win_rate,
            win_rate_low=low,
            win_rate_high=high,
            play=result.play_counts(),
        )
        return evaluation, summary

    def _register(
        self,
        evaluations: list[tuple[OpponentEvaluation, dict[str, float]]],
        previous: str,
    ) -> ModelMetadata:
        """Register the learner as the registry's next generation.

        Its `total_episodes` and `training_duration_seconds` count this process's
        training only: a resumed run starts both at 0, as `SelfPlayTrainer` does,
        so a snapshot taken just after a resume can record few episodes and
        seconds for a model trained for millions of steps.
        """
        state = self._state
        summary = evaluations[0][1]
        spec = self.spec
        hyperparameters = {
            **model_hyperparameters(state.learner, self._device),
            "lineup_spec": {
                "name": self.spec_file.name,
                "sha256": self.spec_file.sha256,
            },
            "learning_rate_schedule": spec.learning_rate.model_dump(),
            "entropy_schedule": spec.entropy.model_dump(),
            "planned_steps": spec.planned_steps,
            "num_envs": state.env.num_envs,
            "one_v_one_reward": spec.one_v_one_reward.model_dump(),
            "free_for_all_reward": spec.free_for_all_reward.model_dump(),
        }
        model_id = state.registry.register_sb3_model(
            model=state.learner,
            opponent_model_id=previous,
            training_metrics=TrainingMetrics(
                total_episodes=self._completed_episodes,
                total_timesteps=self.steps,
                average_reward=summary["avg_reward"],
                average_episode_length=summary["avg_length"],
                win_rate=summary["win_rate"],
                average_kills=summary["avg_kills"],
                average_deaths=summary["avg_deaths"],
                kills_deaths_ratio=summary["kd_ratio"],
            ),
            hyperparameters=hyperparameters,
            training_duration_seconds=time.monotonic() - self._started,
            notes=spec.notes,
            evaluations=[evaluation for evaluation, _ in evaluations],
            decision_ticks=spec.decision_ticks,
        )
        return state.registry.get_metadata(model_id)
