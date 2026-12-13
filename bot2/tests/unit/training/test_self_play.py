"""Unit tests for self-play runs, on an in-memory stepped server.

Training episodes run on `SteppedVecEnv` against `FakeTrainingServer`, so the
opponents the trainer builds really play. Evaluations play scripted episodes,
one win, one loss and one draw.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecEnv

from bot.config import NetworkConfig, PPOConfig, PPOCoreConfig, TrainingConfig
from bot.dashboard import DataAggregator
from bot.gym import SteppedVecEnv, TerminationConfig
from bot.gym.model_opponent import ModelOpponent
from bot.gym.stepped_env import SteppedEnvError
from bot.training.orchestrator import EnvSpec, TrainingOrchestrator
from bot.training.orchestrator_config import MetricsLoggerConfig, OrchestratorConfig
from bot.training.registry import (
    ModelFileMissingError,
    ModelMetadata,
    ModelNotFoundError,
    ModelRegistry,
)
from bot.training.self_play import SelfPlayTrainer
from tests.unit.fake_training_server import FakeTrainingServer
from tests.unit.registry_models import add_sb3_model
from tests.unit.scripted_episode_env import ScriptedEpisode, ScriptedEpisodeEnv

NUM_ENVS = 4
ROLLOUT = 400
INTERVAL = 1000
EVAL_SCRIPT = [
    ScriptedEpisode(3, "win"),
    ScriptedEpisode(2, "loss"),
    ScriptedEpisode(4, "draw"),
]

StateDict = dict[str, torch.Tensor]


class FakeRooms:
    """An env factory that keeps what it built and who played.

    Attributes:
        specs: What each environment was asked for
        drawn: The opponent of each training episode (None: the rule-based bot)
        fail_evals: Evaluation environments left to fail on their first reset
    """

    def __init__(self) -> None:
        self.specs: list[EnvSpec] = []
        self.drawn: list[str | None] = []
        self.fail_evals = 0

    def __call__(self, config: OrchestratorConfig, spec: EnvSpec) -> VecEnv:
        self.specs.append(spec)
        if spec.role == "eval":
            if self.fail_evals:
                self.fail_evals -= 1
                raise SteppedEnvError("evaluation room lost")
            return DummyVecEnv([lambda: ScriptedEpisodeEnv(EVAL_SCRIPT)])
        assert isinstance(spec.model_opponent, ModelOpponent)
        opponent: ModelOpponent = spec.model_opponent
        reset, model_id = opponent.reset, opponent.model_id

        def recording_reset(env_indices: Any) -> None:
            reset(env_indices)
            self.drawn.extend(model_id(i) for i in env_indices)

        opponent.reset = recording_reset  # type: ignore[method-assign]
        return SteppedVecEnv(
            num_envs=spec.num_envs,
            http_url="http://fake",
            transport=FakeTrainingServer().transport,
            seed=spec.seed,
            termination_config=TerminationConfig.one_life(5),
            opponent=opponent,
        )


def make_config(tmp_path: Path, **overrides: Any) -> OrchestratorConfig:
    values: dict[str, Any] = {
        "num_envs": NUM_ENVS,
        "total_timesteps": 3600,
        "checkpoint_dir": str(tmp_path / "checkpoints"),
        "registry_path": str(tmp_path / "registry"),
        "ppo_config": PPOConfig(
            core=PPOCoreConfig(n_steps=ROLLOUT // NUM_ENVS, batch_size=100, n_epochs=1),
            network=NetworkConfig(hidden_sizes=[16]),
            training=TrainingConfig(device="cpu"),
        ),
        "metrics_config": MetricsLoggerConfig(enabled=False),
        "opponent": "self_play",
        "snapshot_interval": INTERVAL,
        "checkpoint_interval": 10**9,
        "log_interval": 10**9,
        "eval_interval": 10**9,
        "eval_episodes": 3,
        "seed": 0,
    }
    values.update(overrides)
    return OrchestratorConfig(**values)


def weights(policy: torch.nn.Module) -> StateDict:
    return {name: value.clone() for name, value in policy.state_dict().items()}


def same(a: StateDict, b: StateDict) -> bool:
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def registered_weights(registry: ModelRegistry, model_id: str) -> StateDict:
    return weights(registry.get_sb3_model(model_id, device="cpu")[0].policy)


@pytest.fixture
def update_starts(monkeypatch: pytest.MonkeyPatch) -> list[StateDict]:
    """The learner's weights as each PPO update begins."""
    starts: list[StateDict] = []
    update = PPO.train

    def recording_update(model: PPO) -> None:
        starts.append(weights(model.policy))
        update(model)

    monkeypatch.setattr(PPO, "train", recording_update)
    return starts


def on_snapshot(trainer: TrainingOrchestrator, action: Any) -> None:
    trainer.register_callback(lambda e: e["type"] == "snapshot" and action(e))


async def run(config: OrchestratorConfig) -> ModelMetadata | None:
    async with SelfPlayTrainer(config, FakeRooms()) as trainer:
        return await trainer.train()


class TestSelfPlayTrainer:
    """Snapshots, the continuing learner, resuming and evaluations."""

    async def test_snapshots_on_interval(self, tmp_path: Path) -> None:
        """AC2.1: snapshots at 1,200, 2,000 and 3,200 of 3,600 steps."""
        config = make_config(tmp_path)
        last = await run(config)
        models = ModelRegistry(config.registry_path).list_models()
        assert [(m.generation, m.training_metrics.total_timesteps) for m in models] == [
            (0, 1200),
            (1, 2000),
            (2, 3200),
        ]
        assert last == models[-1]
        # The steps after the last snapshot are in the final checkpoint.
        assert (Path(config.checkpoint_dir) / "checkpoint_3600.zip").exists()

    async def test_snapshot_due_at_the_last_step(self, tmp_path: Path) -> None:
        config = make_config(tmp_path, total_timesteps=2000)
        last = await run(config)
        assert last is not None
        assert last.training_metrics.total_timesteps == 2000

    async def test_one_snapshot_for_several_multiples(self, tmp_path: Path) -> None:
        """A rollout longer than the interval ends in a single snapshot."""
        config = make_config(tmp_path, snapshot_interval=150, total_timesteps=800)
        await run(config)
        models = ModelRegistry(config.registry_path).list_models()
        assert [m.training_metrics.total_timesteps for m in models] == [400, 800]

    async def test_run_without_a_due_snapshot(self, tmp_path: Path) -> None:
        config = make_config(tmp_path, total_timesteps=400)
        assert await run(config) is None
        assert ModelRegistry(config.registry_path).list_models() == []
        assert (Path(config.checkpoint_dir) / "checkpoint_400.zip").exists()

    async def test_opponents_come_from_the_growing_pool(self, tmp_path: Path) -> None:
        config = make_config(tmp_path)
        rooms = FakeRooms()
        before_first: list[str | None] = []
        async with SelfPlayTrainer(config, rooms) as trainer:
            on_snapshot(
                trainer, lambda e: before_first or before_first.extend(rooms.drawn)
            )
            await trainer.train()
        assert set(before_first) == {None}
        assert set(rooms.drawn) == {None, "ppo_gen_000", "ppo_gen_001", "ppo_gen_002"}

    async def test_init_from_registry_model(
        self, tmp_path: Path, update_starts: list[StateDict]
    ) -> None:
        """AC3.4: the first update starts from the given model's weights."""
        registry = ModelRegistry(tmp_path / "registry")
        model_id = add_sb3_model(registry, seed=7)
        config = make_config(tmp_path, init_model_id=model_id, total_timesteps=1200)
        rooms = FakeRooms()
        async with SelfPlayTrainer(config, rooms) as trainer:
            assert trainer.total_timesteps == 0
            metadata = await trainer.train()
        assert same(update_starts[0], registered_weights(registry, model_id))
        # The model is in the pool like any other, and the next one follows it.
        assert model_id in rooms.drawn
        assert metadata is not None
        assert metadata.generation == 1
        assert metadata.opponent_model_id == model_id

    async def test_init_from_unusable_model_raises(self, tmp_path: Path) -> None:
        registry = ModelRegistry(tmp_path / "registry")
        model_id = add_sb3_model(registry, hidden_sizes=(8, 8))
        with pytest.raises(ValueError, match=f"Cannot start from model '{model_id}'"):
            await run(make_config(tmp_path, init_model_id=model_id))
        with pytest.raises(ModelNotFoundError, match="ppo_gen_042"):
            await run(make_config(tmp_path, init_model_id="ppo_gen_042"))

    async def test_init_from_model_with_another_activation_raises(
        self, tmp_path: Path
    ) -> None:
        """Its weights would load, and compute something else."""
        model_id = add_sb3_model(ModelRegistry(tmp_path / "registry"))
        config = make_config(tmp_path, init_model_id=model_id)
        config.ppo_config = PPOConfig(
            core=config.ppo_config.core,
            network=NetworkConfig(hidden_sizes=[16], activation="relu"),
            training=config.ppo_config.training,
        )
        with pytest.raises(
            ValueError, match=f"'{model_id}': its activation Tanh differs from .* ReLU"
        ):
            await run(config)

    async def test_learner_continues_from_snapshot(
        self, tmp_path: Path, update_starts: list[StateDict]
    ) -> None:
        """AC3.1: the snapshot is a copy, and the next update starts from it."""
        config = make_config(tmp_path)
        at_snapshot: list[StateDict] = []
        updates_before: list[int] = []
        async with SelfPlayTrainer(config, FakeRooms()) as trainer:

            def record(event: dict[str, Any]) -> None:
                assert trainer.model is not None
                at_snapshot.append(weights(trainer.model.policy))
                updates_before.append(len(update_starts))

            on_snapshot(trainer, record)
            await trainer.train()
        registry = ModelRegistry(config.registry_path)
        assert updates_before == [3, 5, 8]
        for generation, update in enumerate(updates_before):
            snapshot = registered_weights(registry, f"ppo_gen_{generation:03d}")
            assert same(at_snapshot[generation], snapshot)
            assert same(update_starts[update], snapshot)
            assert not same(update_starts[update - 1], snapshot)

    async def test_resume_rebuilds_pool_from_registry(self, tmp_path: Path) -> None:
        """AC3.2: the resumed run adds generation 3 and draws all three others."""
        config = make_config(tmp_path, total_timesteps=10_000)
        async with SelfPlayTrainer(config, FakeRooms()) as first:
            on_snapshot(
                first,
                lambda e: e["metrics"]["generation"] == 2 and first.stop(),
            )
            await first.train()
            stopped_at = first.total_timesteps
        assert 3200 <= stopped_at < 3600
        checkpoint = Path(config.checkpoint_dir) / f"checkpoint_{stopped_at}.zip"
        registry = ModelRegistry(config.registry_path)
        snapshots = [m.model_id for m in registry.list_models()]
        assert len(snapshots) == 3

        rooms = FakeRooms()
        drawn_before: list[str | None] = []
        async with SelfPlayTrainer(config, rooms) as second:
            second.load_checkpoint(str(checkpoint))
            assert second.total_timesteps == stopped_at

            def stop(event: dict[str, Any]) -> None:
                drawn_before.extend(rooms.drawn)
                second.stop()

            on_snapshot(second, stop)
            metadata = await second.train()
        assert metadata is not None
        assert metadata.generation == 3
        # The first update boundary at or after 4,000 steps.
        assert 4000 <= metadata.training_metrics.total_timesteps < 4400
        assert set(drawn_before) == {None, *snapshots}

    @pytest.mark.parametrize("total", [1200, 1600])
    async def test_resume_takes_a_missed_snapshot(
        self, tmp_path: Path, total: int
    ) -> None:
        """A snapshot whose evaluation failed is taken when the run resumes,
        even with no training left."""
        config = make_config(tmp_path, total_timesteps=total)
        rooms = FakeRooms()
        rooms.fail_evals = 1
        async with SelfPlayTrainer(config, rooms) as first:
            with pytest.raises(SteppedEnvError):
                await first.train()
        registry = ModelRegistry(config.registry_path)
        assert registry.list_models() == []

        async with SelfPlayTrainer(config, FakeRooms()) as second:
            second.load_checkpoint(str(tmp_path / "checkpoints/checkpoint_1200.zip"))
            await second.train()
        assert [m.training_metrics.total_timesteps for m in registry.list_models()] == [
            1200
        ]

    async def test_resume_missing_snapshot_raises(self, tmp_path: Path) -> None:
        """AC3.3: starting and resuming both name the model without a file."""
        config = make_config(tmp_path)
        await run(config)
        registry = ModelRegistry(config.registry_path)
        metadata = registry.get_metadata("ppo_gen_001")
        (registry.registry_path / metadata.checkpoint_path).unlink()
        rooms = FakeRooms()
        for init_model_id in (None, "ppo_gen_000"):
            config.init_model_id = init_model_id
            # A resume sets up the same way before it loads its checkpoint.
            with pytest.raises(ModelFileMissingError, match="ppo_gen_001"):
                await SelfPlayTrainer(config, rooms).setup()
        assert rooms.specs == []

    async def test_snapshot_evaluations_recorded(self, tmp_path: Path) -> None:
        """AC4.1: one result against rule_based and one against the last model."""
        config = make_config(tmp_path, total_timesteps=2000)
        rooms = FakeRooms()
        async with SelfPlayTrainer(config, rooms) as trainer:
            await trainer.train()
        metadata = ModelRegistry(config.registry_path).get_metadata("ppo_gen_001")
        assert [e.opponent for e in metadata.evaluations] == [
            "rule_based",
            "ppo_gen_000",
        ]
        for evaluation in metadata.evaluations:
            assert (evaluation.wins, evaluation.losses, evaluation.draws) == (1, 1, 1)
            assert evaluation.episodes == config.eval_episodes
            assert evaluation.win_rate == pytest.approx(1 / 3)
            assert evaluation.win_rate_low < 1 / 3 < evaluation.win_rate_high
        assert metadata.opponent_model_id == "ppo_gen_000"
        assert metadata.training_metrics.kills_deaths_ratio == 1.0
        # The earlier model itself plays the second evaluation.
        evals = [s for s in rooms.specs if s.role == "eval"]
        assert [s.opponent for s in evals] == ["rule_based"] * 2 + ["ppo_gen_000"]
        assert evals[1].model_opponent is None
        previous = evals[2].model_opponent
        assert isinstance(previous, ModelOpponent)
        previous.reset([0])
        assert previous.model_id(0) == "ppo_gen_000"

    async def test_first_snapshot_has_no_previous(self, tmp_path: Path) -> None:
        """AC4.2: into an empty registry, only the rule-based bot is played."""
        config = make_config(tmp_path, total_timesteps=1200)
        metadata = await run(config)
        assert metadata is not None
        assert [e.opponent for e in metadata.evaluations] == ["rule_based"]
        assert metadata.opponent_model_id is None

    async def test_dashboard_reads_the_registry(self, tmp_path: Path) -> None:
        """AC4.3's data: kill totals come from the recorded evaluations."""
        config = make_config(tmp_path)
        await run(config)
        metrics = DataAggregator(config.registry_path).get_all_generation_metrics()
        assert [m.opponent_type for m in metrics] == [
            "baseline",
            "ppo_gen_000",
            "ppo_gen_001",
        ]
        assert [(m.total_kills, m.total_deaths) for m in metrics] == [(1, 1)] * 3


class TestFixedModelOpponent:
    """`opponent_model_id` trains and evaluates against one registry model."""

    async def test_trains_and_evaluates_against_the_model(self, tmp_path: Path) -> None:
        model_id = add_sb3_model(ModelRegistry(tmp_path / "registry"))
        config = make_config(
            tmp_path,
            opponent="stationary",
            opponent_model_id=model_id,
            total_timesteps=400,
        )
        rooms = FakeRooms()
        async with TrainingOrchestrator(config, rooms) as orchestrator:
            metadata = await orchestrator.train()
        assert set(rooms.drawn) == {model_id}
        assert [s.opponent for s in rooms.specs] == [model_id, model_id]
        assert metadata is not None
        assert metadata.opponent_model_id == model_id
        assert [e.opponent for e in metadata.evaluations] == [model_id]

    async def test_unknown_model_raises(self, tmp_path: Path) -> None:
        config = make_config(
            tmp_path, opponent="stationary", opponent_model_id="ppo_gen_009"
        )
        rooms = FakeRooms()
        with pytest.raises(ModelNotFoundError, match="ppo_gen_009"):
            await TrainingOrchestrator(config, rooms).setup()
        assert rooms.specs == []
