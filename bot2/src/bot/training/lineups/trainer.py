"""The lineup trainer: one learner trained on many lineups' rooms at once.

`LineupTrainer` runs a lineup spec. Each lineup's rooms are stepped in a worker
process of its own (`LineupVecEnv`), and one SB3 `PPO` learns from all of them: the
spec's starting model, or a new network of the spec's `network`.
The parent owns the learner and the opponent pool. As in self-play
(`SelfPlayTrainer`), at the first update boundary at or after each multiple of the
spec's snapshot interval the learner is evaluated and registered as the registry's
next generation, a snapshot: against `rule_based`, against the run's latest model
and against each of the spec's extra evaluations, those with a teammate in 2v2
rooms with teams. The snapshot joins the pool and
becomes `latest`, and its weights reach every worker before the next rollout, so
which weights play depends on the step count, not on the wall clock. Every model
plays at its own decision interval, and the learner decides every `decision_steps`
server steps of the default ticks per step.

With a `gate` in the spec, the champion gate replaces a snapshot's evaluations: the
snapshot is registered once its gate has finished, its report goes to
`<out>/gates/<model_id>.json`, and a snapshot that passes stops the run. A gate cut
short by a stop registers nothing, so a resumed run takes that snapshot again.

The run's registry is any registry of matching models that holds its starting
model; `bot2/models/`, the shipped models, is refused. A run stops at the stop step, once a
file named STOP is in its output directory, on Ctrl+C and on an error, and saves a
checkpoint each time; `resume` continues from one.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import os
import sys
import time
from collections import Counter, deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecEnv

from bot.atomic_file import move_into_place, replace_text
from bot.config.ppo_config import PPOConfig, model_hyperparameters
from bot.gym.opponents import (
    Opponent,
    RuleBasedOpponent,
    VariedRuleBasedOpponent,
    make_opponent,
)
from bot.gym.stepped_env import SteppedVecEnv
from bot.gym.termination import TerminationConfig
from bot.models import DEFAULT_TICKS_PER_STEP, RoomSettings
from bot.models.scenarios import (
    DEFAULT_SCENARIO_EPISODES,
    Scenario,
    ScenarioSettings,
)
from bot.training.champion_gate import (
    CellPlayer,
    CellResult,
    ChampionGate,
    EnvCellPlayer,
    GateCell,
    GateConfig,
    GateKillTarget,
    GateResult,
    server_layouts,
)
from bot.training.imitation import ImitationPPO
from bot.training.lineups.numpy_policy import PolicyWeights, export_weights
from bot.training.lineups.seats import (
    LATEST,
    RULE_BASED,
    RULE_BASED_VARIED,
    SEAT_KEYWORDS,
    PoolState,
)
from bot.training.lineups.spec import (
    LearningRateSchedule,
    Lineup,
    LineupSpecError,
    Rewards,
    SpecFile,
    TeamLineup,
    check_spec,
    opponent_seats,
    plays_kill_target,
    teammate_seats,
)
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
from bot.training.policy_rollout import Policy, PolicyEvaluation, run_policy_episodes
from bot.training.registry import (
    ModelMetadata,
    ModelRegistry,
    OpponentEvaluation,
    TrainingMetrics,
    check_checkpoint_spaces,
)
from bot.training.registry.model_metadata import evaluation_label

logger = logging.getLogger(__name__)

COMMITTED_REGISTRY_DIR = Path(__file__).resolve().parents[4] / "models"
"""The committed registry, `bot2/models/` (the shipped models), which runs must not
write to."""

MAX_SERVER_ROOMS = 256
"""The most stepped rooms a game server holds at once (its MaxSteppedRooms)."""

LOG_INTERVAL_ROLLOUTS = 50
"""Rollouts between the log lines of each lineup's win rate."""

RECENT_EPISODES = 3000
"""Episodes of each lineup its logged win rate covers."""

STOP_FILE = "STOP"
"""A file of this name in the output directory stops the run at the next step."""

GATES_DIR = "gates"
"""Where a gated run writes each snapshot's gate report, in its output directory."""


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
        teammate: Who plays the learner's teammate, as the evaluation names it,
            in 2v2 rooms with teams; None without one
        teammate_player: The teammate's opponent object, with teammate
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
    teammate: str | None = None
    teammate_player: Opponent | None = None


EvalEnvFactory = Callable[[EvalEnvSpec], VecEnv]
"""Builds an evaluation's environment (a fake one in tests)."""


def stepped_eval_env_factory(url: str) -> EvalEnvFactory:
    """The default evaluation environment: stepped rooms on the game server, 2v2
    rooms with teams when the evaluation has a teammate, whose episodes the last
    one standing of the other team ends."""

    def make(spec: EvalEnvSpec) -> VecEnv:
        return SteppedVecEnv(
            spec.num_envs,
            url,
            seed=spec.seed,
            max_episode_steps=spec.max_episode_steps,
            decision_steps=spec.decision_steps,
            opponent=spec.opponents[0],
            extra_opponents=spec.opponents[1:],
            teammate=spec.teammate_player,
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


GatePlayerFactory = Callable[[Policy, int, GateConfig, FrozenPolicies], CellPlayer]
"""Builds the cell player of a snapshot's gate, from the learner, its decision steps
in the gate's rooms, the gate config and the run's frozen policies (a scripted one
in tests)."""


def env_gate_player_factory(url: str) -> GatePlayerFactory:
    """The default gate player: the gate's rooms on the game server, each previous
    champion at its own decision interval."""

    def make(
        policy: Policy,
        decision_steps: int,
        config: GateConfig,
        policies: FrozenPolicies,
    ) -> CellPlayer:
        def opponent(name: str, seed: int) -> Opponent:
            if name == RULE_BASED:
                return make_opponent(RULE_BASED, seed)
            return fixed_model_opponent(policies, name, config.ticks_per_step)

        return EnvCellPlayer(policy, decision_steps, opponent, config, url)

    return make


def is_committed_registry(path: str | Path) -> bool:
    """Whether a path names `bot2/models/`, however it is written."""

    def normal(p: Path) -> str:
        return os.path.normcase(str(p.expanduser().resolve()))

    return normal(Path(path)) == normal(COMMITTED_REGISTRY_DIR)


PlayedKey = tuple[tuple[str, ...], bool, GateKillTarget | None]
"""An opponent cell of a gate: its opponents, whether it is 2v2, and its kill target."""


class _Finished(NamedTuple):
    """What the progress lines count of a finished training episode."""

    won: bool
    kills: int
    deaths: int
    steps: int


@dataclass
class LineupRunResult:
    """What a run did.

    Attributes:
        snapshots: The snapshots it registered, in order
        checkpoint: The checkpoint it saved last
        interrupted: Whether it ended on Ctrl+C
        stopped: Whether a STOP file ended it
        passed: The snapshot that passed the spec's gate and stopped the run
        lineups: The spec's lineups for display (`LineupSpec.lineup_labels`)
        episodes: Training episodes finished in each lineup's rooms
        scenarios: Training episodes finished in each scenario, from the
            episodes' infos
    """

    snapshots: list[ModelMetadata] = field(default_factory=list)
    checkpoint: Path | None = None
    interrupted: bool = False
    stopped: bool = False
    passed: ModelMetadata | None = None
    lineups: list[str] = field(default_factory=list)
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
    start: ModelMetadata | None
    env: LineupVecEnv
    learner: ImitationPPO


class _EndRun(Exception):  # noqa: N818  a signal, not an error
    """Ends `learn` from a callback: a gate cut short or a passing snapshot."""


def _extend(evaluation: PolicyEvaluation, more: PolicyEvaluation) -> None:
    for f in dataclasses.fields(PolicyEvaluation):
        getattr(evaluation, f.name).extend(getattr(more, f.name))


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
            (None for a new network)
        start_steps: The starting model's steps, where the schedules start (0 for
            a new network)
        stop_step: The step the run stops at
    """

    def __init__(
        self,
        spec_file: SpecFile,
        *,
        registry_path: str | Path,
        out_dir: str | Path,
        server_url: str | Sequence[str],
        init_model_id: str | None = None,
        stop_after: int | None = None,
        resume: str | Path | None = None,
        device: str = "auto",
        worker_env_factory: Callable[[WorkerEnvSpec], Any] = stepped_env,
        eval_env_factory: EvalEnvFactory | None = None,
        context: Any | None = None,
        stop_file: str | Path | None = None,
        gate_player_factory: GatePlayerFactory | None = None,
        gate_layouts: Callable[[], dict[str, list[str]]] | None = None,
    ) -> None:
        """Set up a run; nothing starts until `run`.

        Args:
            spec_file: The loaded spec
            registry_path: The run's registry, any registry of matching models
                that holds the starting model
            out_dir: Where checkpoints go, and where a STOP file stops the run
            server_url: The game server's base URL, or several servers' that share
                the workers in turn; the last, which has the fewest, also runs the
                evaluations and gates
            init_model_id: The starting model, in place of the spec's
            stop_after: Steps to train from the starting model's steps, in place
                of the spec's stop step
            resume: A checkpoint of this run to continue from
            device: Torch device of the learner
            worker_env_factory: Builds each worker's environment; a module-level
                function, since it is sent to the worker
            eval_env_factory: Builds each evaluation's environment (stepped rooms
                on the last server if None)
            context: The multiprocessing context of the workers (spawn if None)
            stop_file: A file whose presence stops the run (STOP in out_dir if
                None)
            gate_player_factory: Builds each snapshot gate's cell player (the
                gate's rooms on the last server if None)
            gate_layouts: Each map's layout, for the gate (read from
                the last server if None)

        Raises:
            CommittedRegistryError: If the registry is `bot2/models/`
            ValueError: If server_url names no server
        """
        server_urls = [server_url] if isinstance(server_url, str) else [*server_url]
        if not server_urls:
            raise ValueError("server_url: needs at least one game server")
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
        self._server_urls = server_urls
        self._init_model_id = init_model_id or self.spec.init_model_id
        self._stop_after = stop_after
        self._resume = None if resume is None else Path(resume)
        self._device = device
        self._worker_env_factory = worker_env_factory
        self._eval_env_factory = eval_env_factory or stepped_eval_env_factory(
            server_urls[-1]
        )
        self._context = context
        self._stop_file = (
            self._out_dir / STOP_FILE if stop_file is None else Path(stop_file)
        )
        self._gate_player_factory = gate_player_factory or env_gate_player_factory(
            server_urls[-1]
        )
        self._gate_layouts = gate_layouts or (lambda: server_layouts(server_urls[-1]))
        self._layouts: dict[str, list[str]] = {}

        self.latest: str | None = self._init_model_id
        self.start_steps = 0
        self.stop_step = 0
        self._run: _Run | None = None
        self._multiples_done = 0
        self._last_checkpoint_step = 0
        self._rollouts = 0
        self._started = 0.0
        self._first_step = 0
        self._completed_episodes = 0
        self._recent: list[deque[_Finished]] = []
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
    def learner(self) -> ImitationPPO | None:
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
            LineupSpecError: If the spec does not fit the registry or its servers
            SteppedEnvError: If the spec has a gate and the server's maps cannot
                be read
            WorkerError: If a worker failed, with its traceback
            ValueError: If the checkpoint to resume is not an SB3 archive or is
                already at the stop step
        """
        self._prepare()
        return self._train()

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def _check_server_rooms(self) -> None:
        """Refuse a run whose rooms do not fit its servers, which would otherwise fail
        only at its first snapshot, when the evaluation's rooms join the workers'.

        Raises:
            LineupSpecError: If a server would hold more than MAX_SERVER_ROOMS
        """
        spec = self.spec
        workers = len(spec.lineups) * spec.workers_per_lineup
        servers = len(self._server_urls)
        evaluated = (
            min(spec.rooms_per_worker, spec.eval_episodes)
            if spec.gate is None
            else spec.gate.config.num_envs
        )
        # The workers are dealt in turn, so the last server never has the most.
        first = -(-workers // servers) * spec.rooms_per_worker
        last = workers // servers * spec.rooms_per_worker + evaluated
        if max(first, last) > MAX_SERVER_ROOMS:
            raise LineupSpecError(
                f"rooms_per_worker: {workers} workers of {spec.rooms_per_worker} rooms "
                f"on {servers} game server(s) put up to {max(first, last)} rooms on "
                f"one, with the {evaluated} of a snapshot's evaluation on the last; a "
                f"server holds at most {MAX_SERVER_ROOMS}. Give more servers or "
                "fewer rooms"
            )

    def _prepare(self) -> None:
        """Check the spec, start the workers and load the learner."""
        self._check_server_rooms()
        registry = ModelRegistry(self._registry_path)
        registry.check_model_files()
        policies = FrozenPolicies(registry, "cpu")
        start = check_spec(
            self.spec,
            registry,
            init_model_id=self._init_model_id,
            stop_after=self._stop_after,
        )
        self.start_steps = (
            0 if start is None else start.training_metrics.total_timesteps
        )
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
        if snapshots:
            self.latest = snapshots[-1].model_id
        else:
            self.latest = None if start is None else start.model_id
        if self.spec.gate is not None:
            # Before any worker starts, so a server that cannot be read costs
            # nothing.
            self._layouts = self._gate_layouts()
        self._out_dir.mkdir(parents=True, exist_ok=True)

        env = LineupVecEnv(self._worker_configs(policies, pool), self._context)
        try:
            learner = self._load_learner(registry, start, env)
        except BaseException:
            env.close()
            raise
        learner.imitation = self.spec.imitation
        self._run = _Run(registry, policies, pool, start, env, learner)
        self._recent = [deque(maxlen=RECENT_EPISODES) for _ in self.spec.lineups]
        self._result.lineups = self.spec.lineup_labels()
        self._result.episodes = [0] * len(self.spec.lineups)
        self._init_progress()

    def _snapshots_of_this_run(
        self, registry: ModelRegistry, start: ModelMetadata | None
    ) -> list[ModelMetadata]:
        """The snapshots this run registered before it was resumed, in order.

        They are the models registered after the starting model by a run of this
        spec; for a new network, every model a run of this spec registered.
        Other models the registry holds, or another spec's run registered, can be
        later generations too.
        """
        return [
            m
            for m in registry.list_models()
            if (start is None or m.generation > start.generation)
            and m.hyperparameters.get("lineup_spec", {}).get("name")
            == self.spec_file.name
        ]

    def _needed_models(self, pool: OpponentPool) -> list[str]:
        """Every model a seat may draw: those named, the latest, and the pool's."""
        needed = {
            name
            for seat in self.spec.seats()
            for name in seat
            if name not in SEAT_KEYWORDS
        }
        if self.spec.uses_latest() and self.latest is not None:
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
        # Each lineup's kill-target settings, or None for one life or last standing
        targets = [
            spec.kill_target if plays_kill_target(lineup) else None
            for lineup in spec.lineups
        ]
        workers = spec.workers_per_lineup
        return [
            WorkerConfig(
                index=index,
                url=self._server_urls[index % len(self._server_urls)],
                num_envs=spec.rooms_per_worker,
                seed=spec.seed,
                lineup=tuple(tuple(seat) for seat in opponent_seats(lineup)),
                teammates=tuple(tuple(seat) for seat in teammate_seats(lineup)),
                kill_target=None if target is None else target.kills,
                max_episode_steps=(target or spec).max_episode_steps,
                decision_steps=spec.decision_steps,
                reward=self._lineup_reward(lineup).model_dump(),
                sampling=spec.opponent_sampling.to_sampling(),
                policies=weights,
                decision_ticks=decision_ticks,
                # A new network has no latest model before its first snapshot;
                # no seat reads it then, as `latest` needs init_model_id.
                pool=PoolState(list(pool.model_ids), self.latest or ""),
                room_settings=spec.room_settings,
                scenarios=(
                    spec.scenario_settings
                    if target is None
                    else spec.kill_target_scenario_settings
                ),
                scenario_episodes=spec.scenario_episodes,
                env_factory=self._worker_env_factory,
                imitate=spec.imitation is not None,
            )
            for index, (lineup, target) in enumerate(
                each
                for each in zip(spec.lineups, targets, strict=True)
                for _ in range(workers)
            )
        ]

    def _lineup_reward(self, lineup: Lineup) -> Rewards:
        """The reward of a lineup's rooms: the kill-target, team, free-for-all or 1v1
        reward."""
        if self.spec.kill_target is not None and plays_kill_target(lineup):
            return self.spec.kill_target.reward
        if isinstance(lineup, TeamLineup):
            return self.spec.team_reward
        if len(opponent_seats(lineup)) > 1:
            return self.spec.free_for_all_reward
        return self.spec.one_v_one_reward

    def _entropy(self, steps: int) -> float:
        return self.spec.entropy.value(steps, self.start_steps, self.spec.planned_steps)

    def _load_learner(
        self, registry: ModelRegistry, start: ModelMetadata | None, env: LineupVecEnv
    ) -> ImitationPPO:
        """The learner: the checkpoint to resume, the starting model, or a new
        network."""
        learning_rate = LearningRate(
            self.spec.learning_rate, self.start_steps, self.spec.planned_steps
        )
        if self._resume is not None:
            path = self._resume
        elif start is not None:
            path = registry.registry_path / start.checkpoint_path
        else:
            return self._new_learner(env, learning_rate)
        learner = ImitationPPO.load(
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

    def _new_learner(
        self, env: LineupVecEnv, learning_rate: LearningRate
    ) -> ImitationPPO:
        """A new network of the spec's `network`, at step 0, with `PPOConfig`'s
        defaults for the PPO settings the spec leaves out."""
        network = self.spec.network
        config = PPOConfig() if network is None else PPOConfig(network=network)
        kwargs: dict[str, Any] = {
            **config.to_sb3_kwargs(),
            **self.spec.ppo.overrides(),
            "learning_rate": learning_rate,
            "ent_coef": self.spec.entropy.start,
            "device": self._device,
        }
        learner = ImitationPPO("MlpPolicy", env, seed=self.spec.seed, **kwargs)
        logger.info(
            "New learner: %s, hidden sizes %s, %s",
            config.network.kind,
            list(config.network.hidden_sizes),
            config.network.activation,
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
                "Training from %s steps to %s, %d lineups of %d x %d rooms",
                f"{self.steps:,}",
                f"{self.stop_step:,}",
                len(self.spec.lineups),
                self.spec.workers_per_lineup,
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
            except _EndRun:
                pass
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
        learner = self._state.learner
        learner.ent_coef = self._entropy(steps)
        if learner.imitation is not None and steps >= learner.imitation.end:
            logger.info("Imitation ends at %s steps", f"{steps:,}")
            self._state.env.stop_imitating()
            learner.imitation = None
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
        self._state.learner.record_labels(infos)
        rooms = self.spec.rooms_per_worker * self.spec.workers_per_lineup
        for i in np.flatnonzero(dones):
            episode = infos[i].get("episode")
            if episode is None:
                continue
            self._completed_episodes += 1
            lineup = int(i) // rooms
            self._result.episodes[lineup] += 1
            self._recent[lineup].append(
                _Finished(
                    won=episode.get("outcome") == "win",
                    kills=int(episode.get("kills", 0)),
                    deaths=int(episode.get("deaths", 0)),
                    steps=int(episode.get("l", 0)),
                )
            )
            scenario = episode.get("scenario")
            if scenario:
                self._result.scenarios[Scenario.from_info(scenario)] += 1
        if self._stop_file.exists():
            logger.info("Stopping: %s is there", self._stop_file)
            self._result.stopped = True
            return False
        return self.steps < self.stop_step

    def _log_progress(self) -> None:
        seconds = max(time.monotonic() - self._started, 1e-6)
        rate = (self.steps - self._first_step) / seconds
        logger.info("%s steps, %.0f/s", f"{self.steps:,}", rate)
        for label, episodes in zip(self._result.lineups, self._recent, strict=True):
            if episodes:
                count = len(episodes)
                logger.info(
                    "  %6.1f%% won, %.2f kills, %.2f deaths, %4.0f steps: %s",
                    100 * sum(e.won for e in episodes) / count,
                    sum(e.kills for e in episodes) / count,
                    sum(e.deaths for e in episodes) / count,
                    sum(e.steps for e in episodes) / count,
                    label,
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
        """Evaluate or gate the learner, register it, and send it to every worker.

        A failed evaluation registers nothing; its error stops the run. With a
        gate, a gate cut short by a stop registers nothing and stops the run, and
        a snapshot that passes stops it once registered.
        """
        previous = self.latest
        logger.info("Taking a snapshot at %s steps", f"{self.steps:,}")
        if self.spec.gate is not None:
            self._take_gated_snapshot(previous)
            return
        evaluations = [self._evaluate(RULE_BASED, 1)]
        if previous is not None:
            evaluations.append(self._evaluate(previous, 1))
        evaluations.extend(
            self._evaluate(
                self._resolve_latest(extra.opponent),
                extra.num_opponents,
                teammate=extra.teammate,
            )
            for extra in self.spec.extra_evaluations
        )
        metadata = self._register(evaluations, previous)
        self._result.snapshots.append(metadata)
        self._publish(metadata)

    def _publish(self, metadata: ModelMetadata) -> None:
        """Make a registered snapshot the run's latest and send it to every worker."""
        state = self._state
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

    def _take_gated_snapshot(self, previous: str | None) -> None:
        """Gate the learner as the registry's next generation, then register it.

        Raises:
            _EndRun: If a stop cut the gate short, or the snapshot passed
        """
        state = self._state
        generation = state.registry.get_next_generation()
        model_id = ModelRegistry.MODEL_ID_FORMAT.format(generation=generation)
        result, played = self._run_gate(model_id)
        report = self._out_dir / GATES_DIR / f"{model_id}.json"
        report.parent.mkdir(parents=True, exist_ok=True)
        replace_text(report, json.dumps(result.to_dict(), indent=2) + "\n")
        evaluations = [
            (
                _cell_evaluation(cell, played[_played_key(cell.cell)]),
                played[_played_key(cell.cell)],
            )
            for cell in result.cells
            if cell.cell.episodes is not None
        ]
        metadata = self._register(
            [(evaluation, games.summary()) for evaluation, games in evaluations],
            previous,
            generation=generation,
        )
        self._result.snapshots.append(metadata)
        if result.passed:
            logger.info("Snapshot %s passed the gate; stopping", metadata.model_id)
            self._result.passed = metadata
            raise _EndRun
        failed = result.cells[-1]
        logger.info(
            "Snapshot %s failed the gate at the %s cell",
            metadata.model_id,
            failed.cell.name,
        )
        self._publish(metadata)

    def _run_gate(
        self, model_id: str
    ) -> tuple[GateResult, dict[PlayedKey, PolicyEvaluation]]:
        """Run the spec's gate on the learner, and the episodes each opponent
        cell played, by its opponents and format (`_played_key`).

        Raises:
            _EndRun: If the stop file appears before a map of a cell, or after a
                cell, which registers nothing
        """
        gate_spec = self.spec.gate
        if gate_spec is None:
            raise RuntimeError("The spec has no gate")
        state = self._state
        config = gate_spec.config
        player = self._gate_player_factory(
            state.learner,
            self.spec.decision_ticks // config.ticks_per_step,
            config,
            state.policies,
        )
        played: dict[PlayedKey, PolicyEvaluation] = {}

        def play(
            opponents: tuple[str, ...],
            rooms: list[list[Any]],
            seed: int,
            team: bool = False,
            kill_target: GateKillTarget | None = None,
        ) -> PolicyEvaluation:
            self._check_gate_stop(model_id)
            evaluation = player(
                opponents, rooms, seed, team=team, kill_target=kill_target
            )
            key = (opponents, team, kill_target)
            _extend(played.setdefault(key, PolicyEvaluation()), evaluation)
            return evaluation

        def on_cell(result: CellResult) -> None:
            logger.info(
                "Gate of %s, %s: %s (lower bound %.3f, threshold %.2f, %d episodes)",
                model_id,
                result.cell.name,
                result.outcome,
                result.lower_bound,
                result.cell.threshold,
                result.episodes,
            )
            self._check_gate_stop(model_id)

        gate = ChampionGate(config, self._layouts, play)
        result = gate.run(model_id, gate_spec.previous, on_cell=on_cell)
        return result, played

    def _check_gate_stop(self, model_id: str) -> None:
        """Cut a gate short if the stop file is there.

        Raises:
            _EndRun: If it is; `_train` saves a checkpoint, and nothing is
                registered
        """
        if not self._stop_file.exists():
            return
        logger.info(
            "Stopping: %s is there; the gate of %s is cut short and nothing is "
            "registered",
            self._stop_file,
            model_id,
        )
        self._result.stopped = True
        raise _EndRun

    def _eval_opponent(self, opponent: str, seat: int) -> Opponent:
        if opponent == RULE_BASED:
            return RuleBasedOpponent()
        if opponent == RULE_BASED_VARIED:
            return VariedRuleBasedOpponent(self.spec.seed + 1 + seat)
        return fixed_model_opponent(
            self._state.policies, opponent, DEFAULT_TICKS_PER_STEP
        )

    def _resolve_latest(self, name: str) -> str:
        """The model an evaluation's `latest` plays: the run's latest model (the
        snapshot's previous one, as the snapshot is not yet published), or the
        name itself for anything else."""
        return self.latest if name == LATEST and self.latest else name

    def _evaluate(
        self,
        opponent: str,
        num_opponents: int,
        *,
        teammate: str | None = None,
    ) -> tuple[OpponentEvaluation, dict[str, float]]:
        """Play the spec's evaluation episodes against an opponent.

        With a teammate, as the spec names it, the rooms are 2v2 with teams. Its
        `latest` plays the run's latest model, and the evaluation is recorded
        under the teammate's name, such as `rule_based x2 with latest`.
        """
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
                teammate=teammate,
                teammate_player=(
                    None
                    if teammate is None
                    else self._eval_opponent(
                        self._resolve_latest(teammate), num_opponents
                    )
                ),
            )
        )
        try:
            result = run_policy_episodes(self._state.learner, env, episodes)
        finally:
            env.close()
        summary = result.summary()
        low, high = result.win_rate_interval()
        logger.info(
            "Evaluation vs %s: %d episodes, win rate %.3f (95%% CI %.3f to %.3f)",
            evaluation_label([opponent] * num_opponents, teammate),
            result.episodes,
            result.win_rate,
            low,
            high,
        )
        evaluation = OpponentEvaluation(
            opponent=opponent,
            num_opponents=num_opponents,
            teammate=teammate,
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
        previous: str | None,
        generation: int | None = None,
    ) -> ModelMetadata:
        """Register the learner as the registry's next generation, or as the
        generation given.

        `TrainingMetrics` comes from the first evaluation, the rule-based one.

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
            "team_reward": spec.team_reward.model_dump(),
        }
        if spec.kill_target is not None:
            hyperparameters["kill_target"] = spec.kill_target.model_dump()
        model_id = state.registry.register_sb3_model(
            model=state.learner,
            generation=generation,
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
            recipe=spec.recipe,
        )
        return state.registry.get_metadata(model_id)


def _played_key(cell: GateCell) -> PlayedKey:
    """What tells an opponent cell's episodes from those of the others."""
    return cell.opponents, cell.team, cell.kill_target


def _cell_evaluation(
    result: CellResult, played: PolicyEvaluation
) -> OpponentEvaluation:
    """A gate's opponent cell as a snapshot evaluation."""
    opponents = result.cell.opponents
    low, high = played.win_rate_interval()
    return OpponentEvaluation(
        opponent=opponents[0] if len(set(opponents)) == 1 else ",".join(opponents),
        num_opponents=len(opponents),
        teammate=result.cell.teammate,
        kill_target=result.cell.kills,
        episodes=played.episodes,
        wins=played.wins,
        losses=played.losses,
        draws=played.draws,
        win_rate=played.win_rate,
        win_rate_low=low,
        win_rate_high=high,
        play=played.play_counts(),
    )
