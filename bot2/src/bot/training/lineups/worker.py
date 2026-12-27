"""A lineup worker: the process that steps one lineup's rooms on the parent's commands.

Each worker holds one lineup's rooms, a `SteppedVecEnv` with one opponent player
per seat (and in a team lineup, one teammate player of its teammate seat, the
rooms 2v2 with teams), and plays its frozen models in numpy (`NumpyPolicy`). It
never reads the registry or a weights file: the parent sends the weights and decision interval of
every model its seats may draw when it starts, and the new snapshot's weights and
decision interval and the pool with it at each snapshot, before the next rollout.
Each model plays at its own interval (`ModelOpponent`).

This module imports neither torch nor Stable-Baselines3, and `run_worker` replaces
both with stubs before it imports the environment, which needs only SB3's `VecEnv`
base class. Each would otherwise take more than a gigabyte in every worker.

Commands, each a `(name, data)` pair on the pipe:

- `("reset", None)`: reset the rooms; the reply is the observations
- `("step", actions)`: step the rooms; the reply is SB3's `step_wait` tuple
- `("snapshot", SnapshotUpdate)`: add a snapshot's weights and the pool; no reply
- `("close", None)`: close the rooms and exit

An error is sent back as a `RuntimeError` holding its traceback's text, since a
traceback does not survive pickling.
"""

from __future__ import annotations

import sys
import traceback
import zlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from multiprocessing.connection import Connection
from typing import Any

from bot.models.room_settings import RoomSettings
from bot.models.scenarios import DEFAULT_SCENARIO_EPISODES, ScenarioSettings
from bot.training.lineups.numpy_policy import NumpyPolicy, PolicyWeights
from bot.training.lineups.seats import (
    RULE_BASED,
    PoolSampling,
    PoolState,
    SeatChooser,
    seat_rule_based,
)


@dataclass(frozen=True)
class WorkerEnvSpec:
    """What a worker asks its environment factory for.

    Attributes:
        index: The worker's index, in the spec's order of lineups
        url: The game server's base URL
        num_envs: Rooms to step
        seed: Seed of the rooms
        max_episode_steps: Server steps before an episode is a draw
        decision_steps: Server steps each decision of the learner spans
        opponents: One opponent per seat, in order
        teammate: Who plays the learner's teammate in a team lineup, else None
        termination_config: When an episode ends (`TerminationConfig`)
        reward_config: The reward function's settings (`RewardConfig`)
        room_settings: What the rooms are created with
        scenarios: The scenarios the rooms draw, in place of room_settings
        scenario_episodes: Episodes a room plays in a scenario, with scenarios
    """

    index: int
    url: str
    num_envs: int
    seed: int
    max_episode_steps: int
    decision_steps: int
    opponents: Sequence[Any]
    termination_config: Any
    reward_config: Any
    room_settings: RoomSettings = field(default_factory=RoomSettings)
    scenarios: ScenarioSettings | None = None
    scenario_episodes: int = DEFAULT_SCENARIO_EPISODES
    teammate: Any | None = None


def stepped_env(spec: WorkerEnvSpec) -> Any:
    """The default environment factory: stepped rooms on the game server."""
    from bot.gym import SteppedVecEnv

    return SteppedVecEnv(
        spec.num_envs,
        spec.url,
        seed=spec.seed,
        max_episode_steps=spec.max_episode_steps,
        decision_steps=spec.decision_steps,
        opponent=spec.opponents[0],
        extra_opponents=spec.opponents[1:],
        teammate=spec.teammate,
        termination_config=spec.termination_config,
        reward_config=spec.reward_config,
        room_settings=spec.room_settings,
        scenarios=spec.scenarios,
        scenario_episodes=spec.scenario_episodes,
        room_name_prefix="Lineup",
        player_name="LineupBot",
    )


@dataclass(frozen=True)
class WorkerConfig:
    """Everything a worker needs, sent once when it starts.

    Attributes:
        index: The worker's index, in the spec's order of lineups
        url: The game server's base URL
        num_envs: Rooms to step
        seed: The spec's seed; the rooms' seed adds the index to it
        lineup: The opponent seats, each a tuple of names
        max_episode_steps: Server steps before an episode is a draw
        decision_steps: Server steps each decision of the learner spans
        reward: `RewardConfig`'s fields for this lineup's rooms
        sampling: Share of a `pool` seat's draws each kind of opponent plays
        policies: The weights of every model a seat may draw, by model ID
        decision_ticks: The decision interval of every model a seat may draw, in
            20 ms ticks, by model ID
        pool: The pool and the run's latest model
        room_settings: What the rooms are created with
        scenarios: The scenarios the rooms draw, in place of room_settings
        scenario_episodes: Episodes a room plays in a scenario, with scenarios
        env_factory: Builds the worker's environment; a module-level function, so
            that it pickles
        teammates: The teammate seat of a team lineup, a tuple of names, else
            none; it draws as the seat after the opponent seats
        kill_target: Kills that win a match of a kill-target lineup; None for one
            life or last one standing
        imitate: Label each step with what the rule-based bot would have done in the
            learner's place, until told to stop
    """

    index: int
    url: str
    num_envs: int
    seed: int
    lineup: tuple[tuple[str, ...], ...]
    max_episode_steps: int
    decision_steps: int
    reward: dict[str, Any]
    sampling: PoolSampling
    policies: dict[str, PolicyWeights]
    decision_ticks: dict[str, int]
    pool: PoolState
    room_settings: RoomSettings = field(default_factory=RoomSettings)
    scenarios: ScenarioSettings | None = None
    scenario_episodes: int = DEFAULT_SCENARIO_EPISODES
    env_factory: Callable[[WorkerEnvSpec], Any] = field(default=stepped_env)
    teammates: tuple[tuple[str, ...], ...] = ()
    kill_target: int | None = None
    imitate: bool = False

    @property
    def seats(self) -> tuple[tuple[str, ...], ...]:
        """Every seat, the opponent seats first and then the teammate seat, each
        drawn as the seat of its index."""
        return self.lineup + self.teammates


@dataclass(frozen=True)
class SnapshotUpdate:
    """A new snapshot, sent to every worker before the next rollout.

    Attributes:
        model_id: The snapshot's registry ID
        weights: Its actor's weights
        decision_ticks: Its decision interval in 20 ms ticks
        pool: The pool's models after it joined, by generation
        latest: The run's latest model, now the snapshot
    """

    model_id: str
    weights: PolicyWeights
    decision_ticks: int
    pool: list[str]
    latest: str


def stub_torch() -> None:
    """Replace torch and Stable-Baselines3 with stubs in this process.

    `bot.gym` imports both, but a worker only needs SB3's `VecEnv` base class. Does
    nothing if torch is already loaded.
    """
    if "torch" in sys.modules:
        return
    from importlib.abc import Loader, MetaPathFinder
    from importlib.machinery import ModuleSpec
    from unittest.mock import MagicMock

    class VecEnv:
        def __init__(
            self, num_envs: int, observation_space: Any, action_space: Any
        ) -> None:
            self.num_envs = num_envs
            self.observation_space = observation_space
            self.action_space = action_space

        def _reset_seeds(self) -> None: ...

        def _reset_options(self) -> None: ...

    class StubFinder(MetaPathFinder, Loader):
        def find_spec(
            self, fullname: str, path: Any = None, target: Any = None
        ) -> ModuleSpec | None:
            if fullname.split(".")[0] in ("torch", "stable_baselines3"):
                return ModuleSpec(fullname, self, is_package=True)
            return None

        def create_module(self, spec: ModuleSpec) -> Any:
            module = MagicMock(name=spec.name)
            module.__path__ = []
            module.__spec__ = spec
            module.__name__ = spec.name
            module.VecEnv = VecEnv
            return module

        def exec_module(self, module: Any) -> None: ...

    sys.meta_path.insert(0, StubFinder())


def _make_seat(
    config: WorkerConfig,
    seat: int,
    policies: dict[str, PolicyWeights],
    decision_ticks: dict[str, int],
) -> Any:
    """The opponent that plays one seat, drawing who it is for each episode.

    Each model it draws plays at its own decision interval.
    """
    from bot.controls import CONTROL_DIMS
    from bot.gym.model_opponent import ModelOpponent
    from bot.gym.opponents import RuleBasedOpponent, VariedRuleBasedOpponent

    names = config.seats[seat]
    loaded: dict[str, NumpyPolicy] = {}

    def load_policy(model_id: str) -> NumpyPolicy:
        policy = loaded.get(model_id)
        if policy is None:
            seed = [config.seed, config.index, seat, zlib.crc32(model_id.encode())]
            policy = loaded[model_id] = NumpyPolicy(
                policies[model_id], CONTROL_DIMS, seed
            )
        return policy

    rule_based = (
        RuleBasedOpponent()
        if seat_rule_based(names) == RULE_BASED
        else VariedRuleBasedOpponent((config.seed + config.index) * 10 + seat)
    )
    chooser = SeatChooser(
        names,
        seed=config.seed,
        worker=config.index,
        seat=seat,
        pool=config.pool,
        sampling=config.sampling,
    )
    return ModelOpponent(
        load_policy, chooser, rule_based, decision_ticks=decision_ticks.__getitem__
    )


def run_worker(connection: Connection, config: WorkerConfig) -> None:
    """Step one lineup's rooms on the parent's commands until told to close."""
    stub_torch()
    from bot.gym.reward import RewardConfig
    from bot.gym.termination import TerminationConfig

    seats = len(config.lineup)
    policies = dict(config.policies)
    decision_ticks = dict(config.decision_ticks)
    env = None
    try:
        players = [
            _make_seat(config, seat, policies, decision_ticks)
            for seat in range(len(config.seats))
        ]
        opponents = players[:seats]
        if config.kill_target is not None:
            termination_config = TerminationConfig.kill_target(
                config.kill_target, config.max_episode_steps
            )
        elif seats > 1:
            termination_config = TerminationConfig.last_one_standing(
                seats, config.max_episode_steps
            )
        else:
            termination_config = TerminationConfig.one_life(config.max_episode_steps)
        env = config.env_factory(
            WorkerEnvSpec(
                index=config.index,
                url=config.url,
                num_envs=config.num_envs,
                seed=config.seed + config.index,
                max_episode_steps=config.max_episode_steps,
                decision_steps=config.decision_steps,
                opponents=opponents,
                teammate=players[seats] if config.teammates else None,
                termination_config=termination_config,
                reward_config=RewardConfig(**config.reward),
                room_settings=config.room_settings,
                scenarios=config.scenarios,
                scenario_episodes=config.scenario_episodes,
            )
        )
        labels = None
        if config.imitate:
            from bot.training.imitation_labels import LABEL_KEY, ImitationLabels

            labels = ImitationLabels(config.num_envs)
        while True:
            command, data = connection.recv()
            if command == "reset":
                connection.send(env.reset())
            elif command == "step":
                chosen = None if labels is None else labels.label(env)
                env.step_async(data)
                result = env.step_wait()
                if labels is not None and chosen is not None:
                    labels.episodes_ended(result[2])
                    for info, label in zip(result[3], chosen, strict=True):
                        info[LABEL_KEY] = label
                connection.send(result)
            elif command == "stop_imitating":
                labels = None
            elif command == "snapshot":
                policies[data.model_id] = data.weights
                decision_ticks[data.model_id] = data.decision_ticks
                config.pool.model_ids[:] = data.pool
                config.pool.latest = data.latest
            else:
                break
    except (EOFError, KeyboardInterrupt):
        pass
    except Exception:
        connection.send(RuntimeError(traceback.format_exc()))
    finally:
        if env is not None:
            env.close()
