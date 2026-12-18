"""Unit tests for lineup workers (issue #388, scenario 2).

Workers are real processes; their rooms are on `FakeTrainingServer`, so the
opponents they build really play.

Tests cover:
- That a worker steps its rooms without the real torch
"""

from pathlib import Path

import numpy as np
import torch

from bot.controls import CONTROL_DIMS
from bot.training.lineups.numpy_policy import export_weights
from bot.training.lineups.seats import PoolSampling, PoolState
from bot.training.lineups.vec_env import LineupVecEnv
from bot.training.lineups.worker import WorkerConfig
from bot.training.registry import ModelRegistry
from tests.unit.registry_models import add_sb3_model
from tests.unit.training.lineup_fakes import (
    fake_worker_env,
    read_records,
)


class TestLineupWorkers:
    def test_worker_runs_without_torch(self, tmp_path: Path) -> None:
        """AC2.3: a worker process steps its rooms on the stub, not the real torch."""
        import functools

        registry = ModelRegistry(tmp_path / "registry")
        model_id = add_sb3_model(registry)
        policy = registry.get_sb3_model(model_id, device="cpu")[0].policy
        records = tmp_path / "records"
        records.mkdir()
        env = LineupVecEnv(
            [
                WorkerConfig(
                    index=0,
                    url="http://fake",
                    num_envs=2,
                    seed=0,
                    lineup=((model_id,), ("rule_based_varied", "pool")),
                    max_episode_steps=5,
                    reward={"kill_reward": 0.3, "win_reward": 1.0},
                    sampling=PoolSampling(),
                    policies={model_id: export_weights(policy)},
                    pool=PoolState([model_id], model_id),
                    env_factory=functools.partial(
                        fake_worker_env, record_dir=str(records)
                    ),
                )
            ]
        )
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
