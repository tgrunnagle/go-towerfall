"""The parent's vector environment over lineup workers, one process per lineup.

`LineupVecEnv` is an SB3 `VecEnv` whose envs are the rooms of every worker, in the
spec's order of lineups: worker 0's rooms first. Each step sends each worker its
share of the actions and waits for all of them. A worker's error is raised in the
parent as `WorkerError`, with the worker's traceback.
"""

from __future__ import annotations

import logging
import multiprocessing
import os
import time
from collections.abc import Sequence
from typing import Any

import numpy as np
from gymnasium import spaces
from stable_baselines3.common.vec_env import VecEnv

from bot.controls import CONTROL_DIMS
from bot.observation.egocentric import EgocentricObservationBuilder
from bot.training.lineups.worker import SnapshotUpdate, WorkerConfig, run_worker

logger = logging.getLogger(__name__)

CLOSE_TIMEOUT_SEC = 15.0
"""Seconds the workers have to close their rooms and exit before they are killed."""

REPLY_TIMEOUT_SEC = 600.0
"""Seconds a step or reset waits for every worker's reply before it fails. A worker
that stalls (a game-server request that hangs, say) would otherwise hold the run."""

THREAD_LIMITS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
"""The processes are the parallelism: each worker's numpy uses one thread."""


class WorkerError(RuntimeError):
    """A worker failed; the message holds its traceback."""


class LineupVecEnv(VecEnv):
    """One worker process per lineup, `num_envs` rooms each, stepped together.

    Attributes:
        processes: The worker processes, in the order of their lineups
        rooms: Rooms per worker
    """

    def __init__(
        self,
        configs: Sequence[WorkerConfig],
        context: Any | None = None,
        reply_timeout: float = REPLY_TIMEOUT_SEC,
    ) -> None:
        """Start the workers. Their rooms are made on the first reset.

        Args:
            configs: One per worker, each with the same number of rooms
            context: The multiprocessing context (spawn if None)
            reply_timeout: Seconds a step or reset waits for every worker's reply
        """
        if not configs or len({c.num_envs for c in configs}) != 1:
            raise ValueError("every worker needs the same number of rooms")
        context = context or multiprocessing.get_context("spawn")
        self.rooms = configs[0].num_envs
        self._reply_timeout = reply_timeout
        self._connections: list[Any] = []
        self.processes: list[Any] = []
        self._closed = False
        # Read by each worker's numpy as it loads.
        limits = {name: os.environ.get(name) for name in THREAD_LIMITS}
        os.environ.update({name: "1" for name, value in limits.items() if not value})
        try:
            for config in configs:
                ours, theirs = context.Pipe()
                process = context.Process(
                    target=run_worker,
                    args=(theirs, config),
                    daemon=True,
                    name=f"lineup-worker-{config.index}",
                )
                process.start()
                theirs.close()
                self._connections.append(ours)
                self.processes.append(process)
        except BaseException:
            self.close()
            raise
        finally:
            for name, value in limits.items():
                if not value:
                    os.environ.pop(name, None)
        super().__init__(
            self.rooms * len(configs),
            EgocentricObservationBuilder().observation_space(),
            spaces.MultiDiscrete(list(CONTROL_DIMS)),
        )

    def _receive(self) -> list[Any]:
        results = []
        deadline = time.monotonic() + self._reply_timeout
        for i, connection in enumerate(self._connections):
            if not connection.poll(max(deadline - time.monotonic(), 0.0)):
                raise WorkerError(
                    f"Worker {i} sent no reply in {self._reply_timeout:.0f} seconds"
                )
            try:
                result = connection.recv()
            except EOFError:
                raise WorkerError(f"Worker {i} exited without a reply") from None
            if isinstance(result, Exception):
                raise WorkerError(f"Worker {i} failed:\n{result}")
            results.append(result)
        return results

    def reset(self) -> Any:
        for connection in self._connections:
            connection.send(("reset", None))
        return np.concatenate(self._receive())

    def step_async(self, actions: np.ndarray) -> None:
        parts = np.split(np.asarray(actions), len(self._connections))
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

    def send_snapshot(self, update: SnapshotUpdate) -> None:
        """Send every worker a new snapshot, before the next rollout starts."""
        for connection in self._connections:
            connection.send(("snapshot", update))

    def stop_imitating(self) -> None:
        """Tell every worker to stop labelling steps for imitation."""
        for connection in self._connections:
            connection.send(("stop_imitating", None))

    def close(self) -> None:
        """Close every worker within CLOSE_TIMEOUT_SEC, killing any still running."""
        if self._closed:
            return
        self._closed = True
        for connection in self._connections:
            try:
                connection.send(("close", None))
            except OSError:
                pass
        # After an error or an interrupt, results may be left unread. A worker
        # blocked on sending one would never read the command to close, so read
        # until each has exited, which closes its end.
        deadline = time.monotonic() + CLOSE_TIMEOUT_SEC
        for connection in self._connections:
            try:
                while connection.poll(max(deadline - time.monotonic(), 0.0)):
                    connection.recv()
            except (EOFError, OSError):
                pass
            connection.close()
        for process in self.processes:
            process.join(max(deadline - time.monotonic(), 0.0))
        for i, process in enumerate(self.processes):
            if process.is_alive():
                logger.warning("Worker %d did not exit in time; killing it", i)
                process.kill()
                process.join(1.0)

    def seed(self, seed: int | None = None) -> Sequence[int | None]:
        return [None] * self.num_envs

    def get_attr(self, attr_name: str, indices: Any = None) -> list[Any]:
        return [None for _ in self._get_indices(indices)]

    def set_attr(self, attr_name: str, value: Any, indices: Any = None) -> None:
        raise NotImplementedError

    def env_method(
        self, method_name: str, *method_args: Any, indices: Any = None, **kwargs: Any
    ) -> list[Any]:
        raise NotImplementedError

    def env_is_wrapped(self, wrapper_class: Any, indices: Any = None) -> list[bool]:
        return [False for _ in self._get_indices(indices)]
