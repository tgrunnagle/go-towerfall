"""Fakes for the lineup trainer's tests, which worker processes load.

Nothing here imports torch at the top: a worker unpickles `fake_worker_env` before
it replaces torch with a stub, and a test checks that the stub is what it gets.

`fake_worker_env` builds a worker's environment on `FakeTrainingServer`, so the
opponents the worker builds really play. It can record each episode's draw, the
reward config its rooms score with, how its episodes end and whether the real torch
is loaded to files in a directory, and fail or stall on a chosen step.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from tests.unit.fake_training_server import FakeTrainingServer

FAILURE_MESSAGE = "injected worker failure"
STALL_SECONDS = 600.0


def layers_digest(layers: Any) -> str:
    """A hash of a policy's (weight, bias) layers."""
    hasher = hashlib.sha256()
    for weight, bias in layers:
        hasher.update(np.ascontiguousarray(weight).tobytes())
        hasher.update(np.ascontiguousarray(bias).tobytes())
    return hasher.hexdigest()


def real_torch_loaded() -> bool:
    """Whether this process has imported the real torch, not the workers' stub."""
    from unittest.mock import MagicMock

    module = sys.modules.get("torch")
    return module is not None and not isinstance(module, MagicMock)


class _RecordingEnv:
    """Delegates to a stepped environment, recording draws and failing on demand.

    The draws are recorded by seat: the opponent seats', then a team lineup's
    teammate seat.
    """

    def __init__(
        self,
        env: Any,
        index: int,
        opponents: list[Any],
        record_dir: Path | None,
        fail_at_step: int | None,
        stall_at_step: int | None = None,
        reward_config: Any = None,
        termination_config: Any = None,
    ) -> None:
        self._env = env
        self._termination_config = termination_config
        self._reward_config = reward_config
        self._index = index
        self._record_dir = record_dir
        self._fail_at_step = fail_at_step
        self._stall_at_step = stall_at_step
        self._steps = 0
        self.num_envs = env.num_envs
        for seat, opponent in enumerate(opponents):
            self._record_draws(seat, opponent)

    def __getattr__(self, name: str) -> Any:
        """The environment's own attributes, such as those the labels read."""
        return getattr(self._env, name)

    def _write(self, name: str, entry: dict[str, Any]) -> None:
        if self._record_dir is None:
            return
        path = self._record_dir / f"{name}-{self._index}.jsonl"
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")

    def _record_draws(self, seat: int, opponent: Any) -> None:
        reset = opponent.reset

        def recording_reset(env_indices: Any) -> None:
            reset(env_indices)
            for i in env_indices:
                model_id = opponent.model_id(i)
                digest = (
                    None
                    if model_id in (None, "stationary")
                    else layers_digest(opponent._load_policy(model_id)._layers)
                )
                self._write(
                    "draws",
                    {
                        "vec_step": self._steps,
                        "seat": seat,
                        "env": int(i),
                        "episode": opponent._episodes[i].number,
                        "model": model_id,
                        "digest": digest,
                    },
                )

        opponent.reset = recording_reset

    def reset(self) -> Any:
        return self._env.reset()

    def step_async(self, actions: Any) -> None:
        self._env.step_async(actions)

    def step_wait(self) -> Any:
        self._steps += 1
        if self._steps == 1:
            self._write("torch", {"real_torch": real_torch_loaded()})
            self._write("settings", self._env.room_settings.model_dump())
            self._write("episode_end", dataclasses.asdict(self._termination_config))
            if self._reward_config is not None:
                self._write("reward", dataclasses.asdict(self._reward_config))
            scenarios = self._env.scenarios
            self._write(
                "scenarios",
                {
                    "scenarios": None if scenarios is None else scenarios.model_dump(),
                    "scenario_episodes": self._env.scenario_episodes,
                },
            )
        if self._fail_at_step is not None and self._steps >= self._fail_at_step:
            self._write("failed", {"time": time.time()})
            raise RuntimeError(FAILURE_MESSAGE)
        if self._stall_at_step is not None and self._steps >= self._stall_at_step:
            # A step that never returns, as a hung server request would.
            time.sleep(STALL_SECONDS)
        return self._env.step_wait()

    def close(self) -> None:
        self._env.close()


def fake_worker_env(
    spec: Any,
    *,
    record_dir: str | None = None,
    fail_worker: int | None = None,
    fail_at_step: int = 1,
    stall_worker: int | None = None,
    stall_at_step: int = 1,
) -> Any:
    """A worker's environment on a fake server, for `WorkerConfig.env_factory`.

    Bind the keyword arguments with `functools.partial`, which pickles.

    Args:
        spec: The worker's `WorkerEnvSpec`
        record_dir: Where to record draws and torch, one file per worker (None:
            nowhere)
        fail_worker: The worker whose environment fails (None: none)
        fail_at_step: The step it fails on
        stall_worker: The worker whose environment stalls on a step (None: none)
        stall_at_step: The step it stalls on
    """
    from bot.gym import SteppedVecEnv

    env = SteppedVecEnv(
        spec.num_envs,
        "http://fake",
        transport=FakeTrainingServer().transport,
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
    )
    recording = _RecordingEnv(
        env,
        spec.index,
        [*spec.opponents, *([] if spec.teammate is None else [spec.teammate])],
        None if record_dir is None else Path(record_dir),
        fail_at_step if spec.index == fail_worker else None,
        stall_at_step if spec.index == stall_worker else None,
        spec.reward_config,
        spec.termination_config,
    )
    recording._write(
        "worker",
        {"url": spec.url, "seed": spec.seed, "opponents": len(spec.opponents)},
    )
    return recording


def read_records(record_dir: Path, name: str) -> dict[int, list[dict[str, Any]]]:
    """Each worker's records of one kind, by worker index."""
    records: dict[int, list[dict[str, Any]]] = {}
    for path in sorted(record_dir.glob(f"{name}-*.jsonl")):
        index = int(path.stem.rsplit("-", 1)[1])
        records[index] = [
            json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
        ]
    return records
