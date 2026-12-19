"""Train PPO in 1v1 and free-for-all rooms at once: how ppo_gen_002 and 003 were made.

`bot train start` trains against one opponent in one process. This script steps
each kind of room in a worker process of its own, against frozen models, the
rule-based bots and the learner's own latest weights, and trains one policy on
all of them.

Usage, from bot2/, against a server with TRAINING_STEP_API_ENABLED=true, with a
registry that holds models named ppo_gen_000, ppo_gen_001 and ppo_gen_002 of the
current observation and controls (bot2/pretrained/, which held the models these
runs started from, was removed when the observation changed in #422):

    uv run python scripts/train_free_for_all.py --url http://localhost:<port> \\
        --registry <registry> --phase 1 --out checkpoints/phase1
    uv run python scripts/train_free_for_all.py --url http://localhost:<port> \\
        --registry <registry> --phase 2 --out checkpoints/phase2 \\
        --init checkpoints/phase1/<last checkpoint>
    uv run python scripts/train_free_for_all.py --url http://localhost:<port> \\
        --registry <registry> --phase 3 --out checkpoints/phase3

Phase 1 trains on from ppo_gen_001, mostly against one and two copies of it. That
was enough to beat it, but the model forgot how to play the rule-based bots, so
phase 2 trains on against a broader mix of both earlier models, the rule-based bots
and itself. Those two made ppo_gen_002. Phase 3 trains on from ppo_gen_002, mostly
against it (alone, two of it, and with ppo_gen_001), which made ppo_gen_003.
`PHASES` has the rooms, steps and seeds of each.

The rooms take all of a server's 256 stepped rooms (16 workers of 16), so
evaluate on another server while one trains.

It writes SB3 checkpoints to --out, also when it ends early: on Ctrl+C, on an
error, and once a file named STOP is there, and registers nothing. Evaluate one with `bot model evaluate <path>`.

A run does not repeat exactly: self-play opponents change weights by wall-clock
time. ppo_gen_002 was also trained before the agent's seat in a free-for-all
was drawn over the join order, so even its seeds give other episodes now. The run
behind ppo_gen_003 lost its server at 61.8M steps and went on from that checkpoint
with --init, which started the schedules and the seeds over from there.
"""

from __future__ import annotations

import argparse
import multiprocessing
import os
import sys
import time
import traceback
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any

# The processes are the parallelism; set before numpy loads its BLAS.
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import numpy as np  # noqa: E402  after the thread limits

SELF = "self"
"""The learner's own weights, as last exported."""
RULE_BASED = "rule_based"
RULE_BASED_VARIED = "rule_based_varied"
GEN_0 = "ppo_gen_000"
GEN_1 = "ppo_gen_001"
GEN_2 = "ppo_gen_002"
FROZEN = (GEN_0, GEN_1, GEN_2)
"""The registry models a lineup may name."""

ROOMS_PER_WORKER = 16
MAX_EPISODE_STEPS = 750
CLOSE_TIMEOUT_SEC = 15.0
"""Seconds the workers have to close their rooms and exit."""
SELF_EXPORT_INTERVAL = 1_000_000
CHECKPOINT_INTERVAL = 2_000_000
LOG_INTERVAL_ROLLOUTS = 50

N_STEPS = 128
BATCH_SIZE = 4096
LEARNING_RATE = 3e-4
LEARNING_RATE_FLOOR = 0.1
"""The learning rate falls linearly to this fraction of its start."""
ENTROPY_START = 0.01
ENTROPY_END = 0.003
FREE_FOR_ALL_KILL_REWARD = 0.3
FREE_FOR_ALL_WIN_REWARD = 1.0

Seat = tuple[str, ...]
"""What may play one opponent; each episode draws one."""
Lineup = tuple[Seat, ...]
"""A worker's opponents, one seat each. With more than one, a free-for-all."""


@dataclass(frozen=True)
class Phase:
    """One training run.

    Attributes:
        lineups: One worker process each
        planned_steps: Where the learning rate and entropy schedules end
        stop_at: Where the run stops, counting the starting model's steps. The
            runs behind ppo_gen_002 and ppo_gen_003 were stopped here by hand
        seed: The first worker's seed; each further one adds 1
        init: The registry model it trains on from when --init is not given, or
            None if it needs --init
    """

    lineups: tuple[Lineup, ...]
    planned_steps: int
    stop_at: int
    seed: int
    init: str | None = None


ONE_GEN_1: Lineup = ((GEN_1,),)
TWO_GEN_1: Lineup = ((GEN_1,), (GEN_1,))
MIXED: Seat = (GEN_1, GEN_0, RULE_BASED_VARIED)
ONE_GEN_2: Lineup = ((GEN_2,),)
TWO_GEN_2: Lineup = ((GEN_2,), (GEN_2,))
GEN_1_AND_2: Lineup = ((GEN_1,), (GEN_2,))

PHASES = {
    # Mostly gen 1, alone and as two opponents. The result beat it in 1v1 and in
    # free-for-alls, but its win rate against rule_based fell from 99.7% to 56%.
    1: Phase(
        lineups=(
            *[ONE_GEN_1] * 5,
            ((GEN_0, RULE_BASED_VARIED),),
            *[TWO_GEN_1] * 6,
            (MIXED, MIXED),
            ((SELF,),),
        ),
        planned_steps=70_000_000,
        stop_at=36_763_264,
        seed=2000,
        init=GEN_1,
    ),
    # Every opponent it should beat, which brought rule_based back to 99%.
    2: Phase(
        lineups=(
            *[ONE_GEN_1] * 2,
            ((GEN_0,),),
            *[((RULE_BASED_VARIED,),)] * 3,
            *[((RULE_BASED,),)] * 2,
            ((SELF,),),
            *[TWO_GEN_1] * 3,
            (MIXED, MIXED),
            ((RULE_BASED_VARIED,), (RULE_BASED_VARIED,)),
        ),
        planned_steps=75_000_000,
        stop_at=59_540_032,
        seed=5000,
    ),
    # Gen 3: on from ppo_gen_002, mostly against it, alone, as two opponents and
    # with ppo_gen_001, keeping some of every earlier opponent and itself.
    3: Phase(
        lineups=(
            *[ONE_GEN_2] * 4,
            *[TWO_GEN_2] * 4,
            *[GEN_1_AND_2] * 3,
            TWO_GEN_1,
            ONE_GEN_1,
            ((SELF,),),
            ((SELF,), (GEN_2,)),
            ((GEN_0, RULE_BASED_VARIED),),
        ),
        planned_steps=130_000_000,
        stop_at=80_085_568,
        seed=7000,
        init=GEN_2,
    ),
}


def describe(lineup: Lineup) -> str:
    return " + ".join("/".join(seat) for seat in lineup)


# ----------------------------------------------------------------------
# Frozen policies, in numpy so that a worker needs no torch
# ----------------------------------------------------------------------


class NumpyPolicy:
    """An SB3 MLP policy's actor (tanh, two hidden layers), sampling its actions."""

    def __init__(self, path: Path, action_dims: Sequence[int], seed: int) -> None:
        # Closed at once: Windows does not replace a file that is open.
        with np.load(path) as data:
            self._layers = [(data[f"w{i}"], data[f"b{i}"]) for i in range(3)]
        self._action_dims = tuple(action_dims)
        self._rng = np.random.default_rng(seed)

    def logits(self, observations: np.ndarray) -> np.ndarray:
        x = observations
        for weight, bias in self._layers[:-1]:
            x = np.tanh(x @ weight.T + bias)
        weight, bias = self._layers[-1]
        return x @ weight.T + bias

    def predict(
        self,
        observation: np.ndarray,
        state: Any = None,
        episode_start: Any = None,
        deterministic: bool = False,
    ) -> tuple[np.ndarray, Any]:
        """The actions for a batch of observations, as an SB3 policy returns them."""
        scores = self.logits(observation)
        if not deterministic:
            # The largest of the logits plus Gumbel noise is a categorical sample.
            scores = scores + self._rng.gumbel(size=scores.shape)
        splits = np.cumsum(self._action_dims)[:-1]
        parts = np.split(scores, splits, axis=1)
        return np.stack([part.argmax(axis=1) for part in parts], axis=1), None


def export_policy(model: Any, path: Path) -> None:
    """Write an SB3 model's actor for `NumpyPolicy`, replacing the file whole."""
    policy = model.policy
    actor = policy.mlp_extractor.policy_net
    arrays: dict[str, np.ndarray] = {}
    for i, layer in enumerate((actor[0], actor[2], policy.action_net)):
        arrays[f"w{i}"] = layer.weight.detach().cpu().numpy()
        arrays[f"b{i}"] = layer.bias.detach().cpu().numpy()
    partial = path.with_suffix(".partial.npz")
    np.savez(partial, **arrays)  # ty: ignore[invalid-argument-type]
    for attempt in range(50):
        try:
            os.replace(partial, path)
            return
        except PermissionError:
            # A worker is reading the old file (Windows).
            if attempt == 49:
                raise
            time.sleep(0.1)


# ----------------------------------------------------------------------
# Worker processes
# ----------------------------------------------------------------------


def stub_torch() -> None:
    """Replace torch and Stable-Baselines3 with stubs in this process.

    `bot.gym` imports both, which reserves about 1.6 GB in each worker, but a
    worker only needs SB3's `VecEnv` base class.
    """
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


def make_seat(seat: Seat, index: int, seed: int, pool: Path) -> Any:
    """The opponent that plays one seat, drawing who it is for each episode."""
    from bot.controls import CONTROL_DIMS
    from bot.gym.model_opponent import ModelOpponent
    from bot.gym.opponents import RuleBasedOpponent, VariedRuleBasedOpponent

    rule_based = {RULE_BASED, RULE_BASED_VARIED}
    if rule_based <= set(seat):
        raise ValueError("a seat can hold only one of the rule-based bots")
    rng = np.random.default_rng([seed, index])
    policies: dict[str, tuple[float, NumpyPolicy]] = {}

    def load_policy(name: str) -> NumpyPolicy:
        path = pool / f"{name}.npz"
        # Only the learner's own weights change during a run.
        written = path.stat().st_mtime if name == SELF else 0.0
        if name not in policies or policies[name][0] != written:
            policy_seed = seed * 100 + index * 10 + len(policies)
            policies[name] = (written, NumpyPolicy(path, CONTROL_DIMS, policy_seed))
        return policies[name][1]

    def choose_model(env_index: int, episode: int) -> str | None:
        name = seat[rng.integers(len(seat))]
        return None if name in rule_based else name

    return ModelOpponent(
        load_policy,
        choose_model,
        RuleBasedOpponent()
        if RULE_BASED in seat
        else VariedRuleBasedOpponent(seed * 10 + index),
    )


def worker(
    connection: Connection,
    url: str,
    num_envs: int,
    seed: int,
    lineup: Lineup,
    pool: Path,
) -> None:
    """Step one lineup's rooms on the parent's commands until told to close."""
    stub_torch()
    from bot.gym import SteppedVecEnv
    from bot.gym.reward import RewardConfig
    from bot.gym.termination import TerminationConfig

    free_for_all = len(lineup) > 1
    env = None
    try:
        opponents = [make_seat(s, i, seed, pool) for i, s in enumerate(lineup)]
        env = SteppedVecEnv(
            num_envs,
            url,
            seed=seed,
            opponent=opponents[0],
            extra_opponents=opponents[1:],
            termination_config=(
                TerminationConfig.last_one_standing(len(lineup), MAX_EPISODE_STEPS)
                if free_for_all
                else TerminationConfig.one_life(MAX_EPISODE_STEPS)
            ),
            reward_config=(
                RewardConfig(
                    kill_reward=FREE_FOR_ALL_KILL_REWARD,
                    win_reward=FREE_FOR_ALL_WIN_REWARD,
                )
                if free_for_all
                else RewardConfig()
            ),
        )
        while True:
            command, data = connection.recv()
            if command == "reset":
                connection.send(env.reset())
            elif command == "step":
                env.step_async(data)
                connection.send(env.step_wait())
            else:
                break
    except (EOFError, KeyboardInterrupt):
        pass
    except Exception:
        # The traceback does not survive pickling, so send its text.
        connection.send(RuntimeError(traceback.format_exc()))
    finally:
        if env is not None:
            env.close()


# ----------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------


def make_worker_env(
    url: str, lineups: Sequence[Lineup], rooms: int, seed: int, pool: Path
) -> Any:
    """An SB3 `VecEnv` over one worker per lineup, `rooms` envs each, in order."""
    from gymnasium import spaces
    from stable_baselines3.common.vec_env import VecEnv

    from bot.controls import CONTROL_DIMS
    from bot.observation.egocentric import EgocentricObservationBuilder

    class WorkerVecEnv(VecEnv):
        def __init__(self) -> None:
            context = multiprocessing.get_context("spawn")
            self._connections: list[Any] = []
            self._processes: list[Any] = []
            for i, lineup in enumerate(lineups):
                ours, theirs = context.Pipe()
                process = context.Process(
                    target=worker,
                    args=(theirs, url, rooms, seed + i, lineup, pool),
                    daemon=True,
                )
                process.start()
                theirs.close()
                self._connections.append(ours)
                self._processes.append(process)
            super().__init__(
                rooms * len(lineups),
                EgocentricObservationBuilder().observation_space(),
                spaces.MultiDiscrete(list(CONTROL_DIMS)),
            )

        def _receive(self) -> list[Any]:
            results = []
            for connection in self._connections:
                result = connection.recv()
                if isinstance(result, Exception):
                    raise result
                results.append(result)
            return results

        def reset(self) -> Any:
            for connection in self._connections:
                connection.send(("reset", None))
            return np.concatenate(self._receive())

        def step_async(self, actions: np.ndarray) -> None:
            parts = np.split(actions, len(self._connections))
            for connection, part in zip(self._connections, parts, strict=True):
                connection.send(("step", part))

        def step_wait(self) -> Any:
            observations, rewards, dones, infos = zip(*self._receive(), strict=True)
            return (
                np.concatenate(observations),
                np.concatenate(rewards),
                np.concatenate(dones),
                [info for part in infos for info in part],
            )

        def close(self) -> None:
            for connection in self._connections:
                try:
                    connection.send(("close", None))
                except OSError:
                    pass
            # After an error or an interrupt, results may be left unread. A worker
            # blocked on sending one would never read the command to close, so
            # read until each has exited, which closes its end.
            deadline = time.monotonic() + CLOSE_TIMEOUT_SEC
            for connection in self._connections:
                try:
                    while connection.poll(max(deadline - time.monotonic(), 0.0)):
                        connection.recv()
                except (EOFError, OSError):
                    pass
                connection.close()
            for process in self._processes:
                process.join(max(deadline - time.monotonic(), 0.0))

        def seed(self, seed: int | None = None) -> Sequence[int | None]:
            return [None] * self.num_envs

        def get_attr(self, attr_name: str, indices: Any = None) -> list[Any]:
            return [None for _ in self._get_indices(indices)]

        def set_attr(self, attr_name: str, value: Any, indices: Any = None) -> None:
            raise NotImplementedError

        def env_method(
            self, method_name: str, *args: Any, indices: Any = None, **kwargs: Any
        ) -> list[Any]:
            raise NotImplementedError

        def env_is_wrapped(self, wrapper_class: Any, indices: Any = None) -> list[bool]:
            return [False for _ in self._get_indices(indices)]

    return WorkerVecEnv()


SCHEDULE_ATTRIBUTES = ("learning_rate", "lr_schedule")
"""Left out of checkpoints: this script's schedules are closures, which would
pickle the paths of its source files. A checkpoint loads with SB3's constant
default, and `train` sets the schedule again when it trains on from one."""


def save_checkpoint(model: Any, path: Path) -> None:
    """Save an SB3 checkpoint without the learning-rate schedule."""
    model.save(path, exclude=list(SCHEDULE_ATTRIBUTES))


def make_callback(
    lineups: Sequence[Lineup],
    rooms: int,
    out: Path,
    pool: Path,
    stop_at: int,
    entropy: Callable[[int], float],
) -> Any:
    """Log win rates, anneal the entropy bonus, export weights and checkpoint."""
    from stable_baselines3.common.callbacks import BaseCallback

    class TrainingCallback(BaseCallback):
        def _on_training_start(self) -> None:
            self._rollouts = 0
            self._started = time.monotonic()
            self._first_step = self.num_timesteps
            self._exported = self._saved = self.num_timesteps
            self._recent: dict[str, deque[tuple[str, int]]] = {
                describe(lineup): deque(maxlen=3000) for lineup in lineups
            }

        def _on_step(self) -> bool:
            for i in np.flatnonzero(self.locals["dones"]):
                episode = self.locals["infos"][i]["episode"]
                self._recent[describe(lineups[i // rooms])].append(
                    (episode["outcome"], episode["l"])
                )
            return self.num_timesteps < stop_at and not (out / "STOP").exists()

        def _on_rollout_start(self) -> None:
            self.model.ent_coef = entropy(self.num_timesteps)  # ty: ignore[missing-attribute]
            if self.num_timesteps - self._exported >= SELF_EXPORT_INTERVAL:
                self._exported = self.num_timesteps
                export_policy(self.model, pool / f"{SELF}.npz")
            if self.num_timesteps - self._saved >= CHECKPOINT_INTERVAL:
                self._saved = self.num_timesteps
                save_checkpoint(
                    self.model, out / f"checkpoint_{self.num_timesteps}.zip"
                )
            if self._rollouts % LOG_INTERVAL_ROLLOUTS == 0:
                self._log()
            self._rollouts += 1

        def _log(self) -> None:
            seconds = max(time.monotonic() - self._started, 1e-6)
            rate = (self.num_timesteps - self._first_step) / seconds
            print(f"{self.num_timesteps:,} steps, {rate:.0f}/s", flush=True)
            for name, episodes in self._recent.items():
                if episodes:
                    wins = sum(outcome == "win" for outcome, _ in episodes)
                    steps = sum(length for _, length in episodes)
                    print(
                        f"  {wins / len(episodes):6.1%} won, "
                        f"{steps / len(episodes):4.0f} steps: {name}",
                        flush=True,
                    )

    return TrainingCallback()


def load_learner(
    init: Path,
    env: Any,
    device: str,
    learning_rate: Callable[[float], float],
    seed: int,
) -> Any:
    """Load the model to train on from, with this run's schedule and settings.

    `custom_objects` replaces only what the file holds, and this script's own
    checkpoints hold no schedule, so the schedule is also passed as an
    attribute, which SB3 sets after loading and builds `lr_schedule` from.
    `custom_objects` keeps an older file's pickled schedule from being loaded.
    """
    from stable_baselines3 import PPO

    return PPO.load(
        init,
        env=env,
        device=device,
        custom_objects={
            "learning_rate": learning_rate,
            "lr_schedule": learning_rate,
            "ent_coef": ENTROPY_START,
            "seed": seed,
            "n_steps": N_STEPS,
            "batch_size": BATCH_SIZE,
            "n_envs": env.num_envs,
        },
        learning_rate=learning_rate,
    )


def train(
    url: str,
    registry: Path,
    phase: Phase,
    out: Path,
    init: Path,
    rooms: int,
    stop_at: int,
    device: str,
) -> Path:
    """Run a phase and return its last checkpoint.

    Raises:
        ValueError: If stop_at is not between the starting model's steps and the
            phase's planned ones
    """
    import torch
    from stable_baselines3 import PPO

    pool = out / "pool"
    pool.mkdir(parents=True, exist_ok=True)
    for name in FROZEN:
        path = registry / "models" / name / "model.zip"
        export_policy(PPO.load(path, device="cpu"), pool / f"{name}.npz")
    learner = PPO.load(init, device="cpu")
    start = learner.num_timesteps
    if not start < stop_at <= phase.planned_steps:
        raise ValueError(
            f"the run must stop after the {start:,} steps of {init} and by "
            f"{phase.planned_steps:,}, got {stop_at:,}"
        )
    export_policy(learner, pool / f"{SELF}.npz")
    torch.set_num_threads(2)

    def left(steps: float) -> float:
        """The share of the planned training still ahead."""
        return min(1.0, (phase.planned_steps - steps) / (phase.planned_steps - start))

    def learning_rate(progress_remaining: float) -> float:
        # SB3 counts progress from step 0, not from where this run starts.
        steps = (1.0 - progress_remaining) * phase.planned_steps
        return LEARNING_RATE * max(left(steps), LEARNING_RATE_FLOOR)

    def entropy(steps: int) -> float:
        return ENTROPY_END + (ENTROPY_START - ENTROPY_END) * left(steps)

    env = make_worker_env(url, phase.lineups, rooms, phase.seed, pool)
    try:
        model = load_learner(init, env, device, learning_rate, phase.seed)
        try:
            model.learn(
                # SB3 adds these to the steps already done.
                phase.planned_steps - start,
                callback=make_callback(
                    phase.lineups, rooms, out, pool, stop_at, entropy
                ),
                reset_num_timesteps=False,
                log_interval=sys.maxsize,
            )
        except KeyboardInterrupt:
            print("Interrupted", flush=True)
        finally:
            # Also when a worker failed: the weights are still good.
            last = out / f"checkpoint_{model.num_timesteps}.zip"
            save_checkpoint(model, last)
        return last
    finally:
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--url", required=True, help="Game server's base URL")
    parser.add_argument(
        "--registry",
        type=Path,
        required=True,
        help="Model registry holding the frozen models the lineups name and the "
        "phase's starting model",
    )
    parser.add_argument("--phase", type=int, choices=PHASES, required=True)
    parser.add_argument("--out", type=Path, required=True, help="Checkpoint directory")
    parser.add_argument(
        "--init",
        type=Path,
        help="SB3 model to train on from (by default the phase's registry model; "
        "phase 2 has none)",
    )
    parser.add_argument(
        "--rooms",
        type=int,
        default=ROOMS_PER_WORKER,
        help="Rooms in each worker process",
    )
    parser.add_argument(
        "--stop-at", type=int, help="Total steps to stop at (default: the phase's)"
    )
    parser.add_argument("--device", default="auto", help="Torch device of the learner")
    args = parser.parse_args()

    phase = PHASES[args.phase]
    if args.init is None and phase.init is None:
        parser.error(f"phase {args.phase} needs --init")
    if args.rooms < 1:
        parser.error(f"--rooms must be at least 1, got {args.rooms}")
    last = train(
        url=args.url,
        registry=args.registry,
        phase=phase,
        out=args.out,
        init=args.init or args.registry / "models" / str(phase.init) / "model.zip",
        rooms=args.rooms,
        stop_at=phase.stop_at if args.stop_at is None else args.stop_at,
        device=args.device,
    )
    print(f"Saved {last}", flush=True)


if __name__ == "__main__":
    main()
