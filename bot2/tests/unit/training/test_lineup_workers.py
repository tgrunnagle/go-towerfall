"""Unit tests for lineup workers (issue #388, scenario 2).

Workers are real processes; their rooms are on `FakeTrainingServer`, so the
opponents they build really play.

Tests cover:
- Which snapshot an episode's `latest` and `pool` draws play, by step count, and
  that two runs with one seed draw and train alike
- That a worker steps its rooms without the real torch
- That a worker that stops replying fails the step and is killed on close
- That a failed worker stops the run with its traceback and closes the rest
"""

import functools
import threading
import time
from multiprocessing import Pipe
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from bot.controls import CONTROL_DIMS
from bot.observation.egocentric import EgocentricObservationBuilder
from bot.training.lineups.numpy_policy import PolicyWeights, export_weights
from bot.training.lineups.seats import PoolSampling, PoolState
from bot.training.lineups.vec_env import CLOSE_TIMEOUT_SEC, LineupVecEnv, WorkerError
from bot.training.lineups.worker import (
    SnapshotUpdate,
    WorkerConfig,
    WorkerEnvSpec,
    run_worker,
)
from bot.training.registry import ModelRegistry
from tests.unit.fake_training_server import FakeTrainingServer
from tests.unit.learner_weights import same
from tests.unit.registry_models import add_sb3_model
from tests.unit.training.lineup_fakes import (
    FAILURE_MESSAGE,
    fake_worker_env,
    layers_digest,
    read_records,
)
from tests.unit.training.lineup_helpers import make_trainer, record_updates
from tests.unit.training.lineup_specs import ROOMS, WORKERS

TOTAL_ENVS = ROOMS * WORKERS


def registered_digest(registry: ModelRegistry, model_id: str) -> str:
    policy = registry.get_sb3_model(model_id, device="cpu")[0].policy
    return layers_digest(export_weights(policy).layers)


def one_worker(
    tmp_path: Path, reply_timeout: float | None = None, **fake_options: Any
) -> tuple[LineupVecEnv, str]:
    """One worker of two rooms, a registry model against a varied or pool seat."""
    registry = ModelRegistry(tmp_path / "registry")
    model_id = add_sb3_model(registry)
    policy = registry.get_sb3_model(model_id, device="cpu")[0].policy
    config = WorkerConfig(
        index=0,
        url="http://fake",
        num_envs=2,
        seed=0,
        lineup=((model_id,), ("rule_based_varied", "pool")),
        max_episode_steps=5,
        decision_steps=1,
        reward={"kill_reward": 0.3, "win_reward": 1.0},
        sampling=PoolSampling(),
        policies={model_id: export_weights(policy)},
        decision_ticks={model_id: 4},
        pool=PoolState([model_id], model_id),
        env_factory=functools.partial(fake_worker_env, **fake_options),
    )
    if reply_timeout is None:
        return LineupVecEnv([config]), model_id
    return LineupVecEnv([config], reply_timeout=reply_timeout), model_id


_SERVERS: list[FakeTrainingServer] = []
"""The fake servers `env_in_this_process` built, for a worker run in a thread."""


def env_in_this_process(spec: WorkerEnvSpec) -> Any:
    """A worker's environment on a fake server the test can read afterwards."""
    from bot.gym import SteppedVecEnv

    server = FakeTrainingServer()
    _SERVERS.append(server)
    return SteppedVecEnv(
        spec.num_envs,
        "http://fake",
        transport=server.transport,
        seed=spec.seed,
        max_episode_steps=spec.max_episode_steps,
        decision_steps=spec.decision_steps,
        opponent=spec.opponents[0],
        extra_opponents=spec.opponents[1:],
        termination_config=spec.termination_config,
        reward_config=spec.reward_config,
    )


def holding_right() -> PolicyWeights:
    """An actor that holds right whatever it sees: no hidden layer, and a bias
    no sampling noise overturns."""
    size = EgocentricObservationBuilder().size
    bias = np.zeros(sum(CONTROL_DIMS), dtype=np.float32)
    bias[2] = 1000.0  # move: right
    for start in np.cumsum(CONTROL_DIMS)[:-1]:
        bias[start] = 1000.0  # every other control's first action
    return PolicyWeights(
        "tanh", ((np.zeros((sum(CONTROL_DIMS), size), dtype=np.float32), bias),)
    )


class TestWorker:
    """A worker's opponents, run in a thread of this process so its rooms can be
    read."""

    def test_snapshot_plays_at_its_decision_ticks(self) -> None:
        """AC2.4: a snapshot sent by `SnapshotUpdate` plays at its own
        decision_ticks, while the model before it played at its own."""
        _SERVERS.clear()
        weights = holding_right()
        config = WorkerConfig(
            index=0,
            url="http://fake",
            num_envs=1,
            seed=0,
            lineup=(("latest",),),
            max_episode_steps=8,
            decision_steps=1,
            reward={},
            sampling=PoolSampling(),
            policies={"start": weights},
            decision_ticks={"start": 4},
            pool=PoolState([], "start"),
            env_factory=env_in_this_process,
        )
        parent, child = Pipe()
        worker = threading.Thread(target=run_worker, args=(child, config))
        worker.start()
        idle = np.zeros((1, len(CONTROL_DIMS)), dtype=np.int64)
        try:
            parent.send(("reset", None))
            parent.recv()
            for step in range(16):
                if step == 3:
                    parent.send(
                        (
                            "snapshot",
                            SnapshotUpdate(
                                model_id="snapshot",
                                weights=weights,
                                decision_ticks=12,
                                pool=["snapshot"],
                                latest="snapshot",
                            ),
                        )
                    )
                parent.send(("step", idle))
                reply = parent.recv()
                assert not isinstance(reply, Exception), reply
        finally:
            parent.send(("close", None))
            worker.join(timeout=30)
        [server] = _SERVERS
        room = server.rooms[0]
        sent = [
            k + 1
            for k, actions in enumerate(room.received_actions)
            if room.opponent_id in actions
        ]
        # The first episode's model decides every 4 ticks, each server step; the
        # snapshot, which `latest` plays from the second episode, every 12.
        assert sent == [1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 15]


class TestLineupWorkers:
    def test_latest_changes_by_step_count(self, tmp_path: Path) -> None:
        """AC2.2: `latest` and `pool` play what was registered before the episode."""
        runs = []
        for name in ("first", "second"):
            directory = tmp_path / name
            records = directory / "records"
            records.mkdir(parents=True)
            with pytest.MonkeyPatch.context() as monkeypatch:
                updates = record_updates(monkeypatch)
                result = make_trainer(directory, record_dir=records).run()
            runs.append((result, read_records(records, "draws"), updates))

        result, draws, updates = runs[0]
        registry = ModelRegistry(tmp_path / "first" / "registry")
        taken = {
            m.model_id: m.training_metrics.total_timesteps for m in result.snapshots
        }
        assert sorted(taken.values()) == [1200, 2000, 3200]
        digests = {
            model_id: registered_digest(registry, model_id)
            for model_id in ["ppo_gen_000", *taken]
        }

        def registered_before(steps: int) -> list[str]:
            return [model_id for model_id, at in taken.items() if at < steps]

        latest_draws = [d for d in draws[0] if d["seat"] == 0]
        pool_draws = [d for d in draws[1] if d["seat"] == 1]
        for draw in latest_draws:
            # The worker's step count, in the learner's steps when the episode began.
            before = registered_before(draw["vec_step"] * TOTAL_ENVS)
            assert draw["model"] == (before[-1] if before else "ppo_gen_000"), draw
        for draw in pool_draws:
            before = ["ppo_gen_000", *registered_before(draw["vec_step"] * TOTAL_ENVS)]
            assert draw["model"] is None or draw["model"] in before, draw
        # Every snapshot was played, and the pool drew snapshots too.
        assert {d["model"] for d in latest_draws} == {"ppo_gen_000", *taken}
        assert {d["model"] for d in pool_draws} & set(taken)
        # The weights a worker played are the registered ones.
        for draw in [*draws[0], *draws[1]]:
            if draw["model"] is not None:
                assert draw["digest"] == digests[draw["model"]], draw

        # A second run with the same seed draws the same and trains alike.
        second_result, second_draws, second_updates = runs[1]
        assert second_draws == draws
        assert [
            m.training_metrics.total_timesteps for m in second_result.snapshots
        ] == [m.training_metrics.total_timesteps for m in result.snapshots]
        assert [u.timesteps for u in second_updates] == [u.timesteps for u in updates]
        assert len(updates) == 8
        for ours, theirs in zip(updates, second_updates, strict=True):
            assert same(ours.weights, theirs.weights)

    def test_worker_runs_without_torch(self, tmp_path: Path) -> None:
        """AC2.3: a worker process steps its rooms on the stub, not the real torch."""
        records = tmp_path / "records"
        records.mkdir()
        env, model_id = one_worker(tmp_path, record_dir=str(records))
        try:
            observations = env.reset()
            assert observations.shape[0] == 2
            for _ in range(12):
                env.step_async(np.zeros((2, len(CONTROL_DIMS)), dtype=np.int64))
                _, rewards, dones, infos = env.step_wait()
                assert len(rewards) == len(dones) == len(infos) == 2
        finally:
            env.close()
        assert not env.processes[0].is_alive()
        assert read_records(records, "torch") == {0: [{"real_torch": False}]}
        draws = read_records(records, "draws")[0]
        assert {d["model"] for d in draws if d["seat"] == 0} == {model_id}
        # The test process itself has the real torch.
        assert hasattr(torch, "__version__") and isinstance(torch.__version__, str)

    def test_stalled_worker_times_out(self, tmp_path: Path) -> None:
        """A worker that stops replying fails the step, and close kills it."""
        env, _ = one_worker(
            tmp_path, reply_timeout=2.0, stall_worker=0, stall_at_step=2
        )
        try:
            env.reset()
            actions = np.zeros((2, len(CONTROL_DIMS)), dtype=np.int64)
            env.step_async(actions)
            env.step_wait()
            env.step_async(actions)
            started = time.monotonic()
            with pytest.raises(
                WorkerError, match="Worker 0 sent no reply in 2 seconds"
            ):
                env.step_wait()
            assert time.monotonic() - started < 10
        finally:
            started = time.monotonic()
            env.close()
        assert time.monotonic() - started < CLOSE_TIMEOUT_SEC + 5
        assert not env.processes[0].is_alive()

    def test_failed_worker_closes_the_rest(self, tmp_path: Path) -> None:
        """AC2.4: the error carries the worker's traceback; a checkpoint is saved and
        every worker exits."""
        records = tmp_path / "records"
        records.mkdir()
        trainer = make_trainer(
            tmp_path, record_dir=records, fail_worker=1, fail_at_step=150
        )
        with pytest.raises(WorkerError) as error:
            trainer.run()
        ended = time.time()
        message = str(error.value)
        assert "Worker 1 failed" in message
        assert "Traceback (most recent call last)" in message
        assert FAILURE_MESSAGE in message
        assert "lineup_fakes.py" in message

        # The failing step was the 150th of every room: 600 of the learner's steps.
        assert list((tmp_path / "out").glob("checkpoint_*.zip"))
        assert trainer.env is not None
        assert not any(process.is_alive() for process in trainer.env.processes)
        failed_at = read_records(records, "failed")[1][0]["time"]
        assert ended - failed_at < CLOSE_TIMEOUT_SEC
