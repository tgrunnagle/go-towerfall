"""Unit tests for self-play runs, on an in-memory stepped server.

Training episodes run on `SteppedVecEnv` against `FakeTrainingServer`, so the
opponents the trainer builds really play. Evaluations play scripted episodes,
whose outcomes depend on the opponent evaluated against.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecEnv

from bot.config import NetworkConfig, PPOConfig, PPOCoreConfig, TrainingConfig
from bot.dashboard import DataAggregator
from bot.gym import Opponent, SteppedVecEnv, TerminationConfig, make_opponent
from bot.gym.model_opponent import ModelOpponent
from bot.gym.stepped_env import SteppedEnvError
from bot.models import GameState, PlayerState
from bot.training.orchestrator import (
    EnvSpec,
    TrainingOrchestrator,
    stepped_env_factory,
)
from bot.training.orchestrator_config import MetricsLoggerConfig, OrchestratorConfig
from bot.training.registry import (
    ModelFileMissingError,
    ModelMetadata,
    ModelNotFoundError,
    ModelRegistry,
)
from bot.training.self_play import SelfPlayTrainer
from tests.unit.capturing_metrics_logger import CapturingMetricsLogger
from tests.unit.fake_training_server import FakeTrainingServer, player_state
from tests.unit.learner_weights import (
    StateDict,
    UpdateStart,
    record_update_starts,
    registered_weights,
    same,
    weights,
)
from tests.unit.registry_models import add_sb3_model
from tests.unit.scripted_episode_env import ScriptedEpisode, ScriptedEpisodeEnv

NUM_ENVS = 4
ROLLOUT = 400
INTERVAL = 1000
VS_RULE_BASED = [
    ScriptedEpisode(3, "win"),
    ScriptedEpisode(2, "loss"),
    ScriptedEpisode(4, "win"),
]
VS_MODEL = [
    ScriptedEpisode(3, "loss"),
    ScriptedEpisode(2, "loss"),
    ScriptedEpisode(4, "draw"),
]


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
            script = VS_RULE_BASED if spec.opponent == "rule_based" else VS_MODEL
            return DummyVecEnv([lambda: ScriptedEpisodeEnv(script)])
        assert isinstance(spec.model_opponent, ModelOpponent)
        opponent: ModelOpponent = spec.model_opponent
        reset, model_id = opponent.reset, opponent.model_id

        def recording_reset(env_indices: Any) -> None:
            reset(env_indices)
            self.drawn.extend(model_id(i) for i in env_indices)

        opponent.reset = recording_reset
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


@pytest.fixture
def update_starts(monkeypatch: pytest.MonkeyPatch) -> list[UpdateStart]:
    return record_update_starts(monkeypatch)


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
        assert (config.resolved_checkpoint_dir / "checkpoint_3600.zip").exists()

    async def test_snapshot_due_at_the_last_step(self, tmp_path: Path) -> None:
        config = make_config(tmp_path, total_timesteps=2000)
        last = await run(config)
        assert last is not None
        assert last.training_metrics.total_timesteps == 2000

    async def test_snapshots_record_the_runs_decision_ticks(
        self, tmp_path: Path
    ) -> None:
        """#412: each snapshot decides every ticks_per_step ticks, as trained."""
        config = make_config(tmp_path, total_timesteps=2000, ticks_per_step=6)
        await run(config)
        models = ModelRegistry(config.registry_path).list_models()
        assert [m.decision_ticks for m in models] == [6, 6]

    async def test_snapshot_records_decision_ticks(self, tmp_path: Path) -> None:
        """AC2.1: a run of 4 ticks per step and 3 decision steps takes snapshots
        that decide every 12 ticks, and evaluates them at 3 decision steps."""
        decision_steps: list[tuple[str, int]] = []

        class RecordingRooms(FakeRooms):
            def __call__(self, config: OrchestratorConfig, spec: EnvSpec) -> VecEnv:
                # What the default factory would build for this spec.
                env = stepped_env_factory(config, spec)
                assert isinstance(env, SteppedVecEnv)
                decision_steps.append((spec.role, env.decision_steps))
                env.close()
                return super().__call__(config, spec)

        config = make_config(
            tmp_path, total_timesteps=2000, ticks_per_step=4, decision_steps=3
        )
        async with SelfPlayTrainer(config, RecordingRooms()) as trainer:
            await trainer.train()
        models = ModelRegistry(config.registry_path).list_models()
        assert [m.decision_ticks for m in models] == [12, 12]
        assert [m.decision_interval_ms for m in models] == [240, 240]
        roles = [role for role, _ in decision_steps]
        assert roles.count("eval") == 3  # vs rule_based twice, vs the first once
        assert {steps for _, steps in decision_steps} == {3}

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
        assert (config.resolved_checkpoint_dir / "checkpoint_400.zip").exists()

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

    async def test_rule_based_share_plays_the_varied_bot(self, tmp_path: Path) -> None:
        """From an empty registry, the opponent sends what the varied stage does."""
        rooms = FakeRooms()
        async with SelfPlayTrainer(make_config(tmp_path, seed=5), rooms):
            pass
        [spec] = rooms.specs
        assert spec.model_opponent is not None
        state = GameState(
            players={
                "me": PlayerState.model_validate(
                    player_state("me", x=600.0, shooting=True, shooting_start_time=0.0)
                ),
                "you": PlayerState.model_validate(player_state("you", x=450.0)),
            }
        )

        def events(opponent: Opponent) -> list[Any]:
            """Three episodes of 40 steps; the bot's draws show in its releases."""
            sent = []
            for _ in range(3):
                opponent.reset([0])
                sent += [opponent([state], ["me"], [80 * t]) for t in range(40)]
            return sent

        varied = events(make_opponent("rule_based_varied", 5))
        assert events(spec.model_opponent) == varied
        assert events(make_opponent("rule_based")) != varied

    async def test_init_from_registry_model(
        self, tmp_path: Path, update_starts: list[UpdateStart]
    ) -> None:
        """AC3.4: the first update starts from the given model's weights."""
        registry = ModelRegistry(tmp_path / "registry")
        model_id = add_sb3_model(registry, seed=7)
        config = make_config(tmp_path, init_model_id=model_id, total_timesteps=1200)
        rooms = FakeRooms()
        async with SelfPlayTrainer(config, rooms) as trainer:
            assert trainer.total_timesteps == 0
            metadata = await trainer.train()
        assert same(update_starts[0].weights, registered_weights(registry, model_id))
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
        self, tmp_path: Path, update_starts: list[UpdateStart]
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
            assert same(update_starts[update].weights, snapshot)
            assert not same(update_starts[update - 1].weights, snapshot)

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
        checkpoint = config.resolved_checkpoint_dir / f"checkpoint_{stopped_at}.zip"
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

    async def test_resume_from_init_model_takes_a_missed_snapshot(
        self, tmp_path: Path
    ) -> None:
        """The starting model's step count, from another run, is not mistaken
        for the snapshot's."""
        registry = ModelRegistry(tmp_path / "registry")
        model_id = add_sb3_model(registry, total_timesteps=1100)
        config = make_config(tmp_path, init_model_id=model_id, total_timesteps=1600)
        rooms = FakeRooms()
        rooms.fail_evals = 1
        async with SelfPlayTrainer(config, rooms) as first:
            with pytest.raises(SteppedEnvError):
                await first.train()

        async with SelfPlayTrainer(config, FakeRooms()) as second:
            second.load_checkpoint(str(tmp_path / "checkpoints/checkpoint_1200.zip"))
            await second.train()
        assert [
            (m.model_id, m.training_metrics.total_timesteps)
            for m in registry.list_models()
        ] == [(model_id, 1100), ("ppo_gen_001", 1200)]

    async def test_resume_ignores_models_before_its_start(self, tmp_path: Path) -> None:
        """AC1.7 of #309: an earlier step's model with the missed snapshot's step
        count is not taken for it."""
        registry = ModelRegistry(tmp_path / "registry")
        add_sb3_model(registry, total_timesteps=1200)
        model_id = add_sb3_model(registry, total_timesteps=1200)
        config = make_config(tmp_path, init_model_id=model_id, total_timesteps=1600)
        rooms = FakeRooms()
        rooms.fail_evals = 1
        async with SelfPlayTrainer(config, rooms) as first:
            with pytest.raises(SteppedEnvError):
                await first.train()
        assert len(registry.list_models()) == 2

        for _ in range(2):
            # The second resume finds the snapshot that the first one took.
            async with SelfPlayTrainer(config, FakeRooms()) as resumed:
                resumed.load_checkpoint(
                    str(tmp_path / "checkpoints/checkpoint_1200.zip")
                )
                await resumed.train()
            assert [
                (m.model_id, m.training_metrics.total_timesteps)
                for m in registry.list_models()
            ] == [("ppo_gen_000", 1200), (model_id, 1200), ("ppo_gen_002", 1200)]

    async def test_resume_without_the_init_model(
        self, tmp_path: Path, update_starts: list[UpdateStart]
    ) -> None:
        """A resumed run keeps its own learner and does not need the model it
        started from, which may have been deleted from the pool."""
        registry = ModelRegistry(tmp_path / "registry")
        model_id = add_sb3_model(registry, seed=7)
        config = make_config(tmp_path, init_model_id=model_id, total_timesteps=800)
        await run(config)
        registry.delete_model(model_id)
        config.total_timesteps = 1200
        update_starts.clear()

        async with SelfPlayTrainer(config, FakeRooms()) as second:
            second.load_checkpoint(str(tmp_path / "checkpoints/checkpoint_800.zip"))
            assert second.model is not None
            restored = weights(second.model.policy)
            await second.train()
        assert same(update_starts[0].weights, restored)
        assert [
            (m.model_id, m.training_metrics.total_timesteps)
            for m in registry.list_models()
        ] == [(model_id, 1200)]

        # The snapshot has the deleted model's ID, but is not taken for it.
        resumed = replace(second.config, total_timesteps=1600)
        async with SelfPlayTrainer(resumed, FakeRooms()) as third:
            third.load_checkpoint(str(tmp_path / "checkpoints/checkpoint_1200.zip"))
            await third.train()
        assert len(registry.list_models()) == 1

    async def test_training_again_continues_the_learner(
        self, tmp_path: Path, update_starts: list[UpdateStart]
    ) -> None:
        """Only the first call starts from the given model's weights."""
        model_id = add_sb3_model(ModelRegistry(tmp_path / "registry"), seed=7)
        config = make_config(tmp_path, init_model_id=model_id, total_timesteps=400)
        async with SelfPlayTrainer(config, FakeRooms()) as trainer:
            await trainer.train()
            assert trainer.model is not None
            learned = weights(trainer.model.policy)
            config.total_timesteps = 800
            await trainer.train()
        assert same(update_starts[1].weights, learned)
        assert not same(update_starts[0].weights, learned)

    async def test_resume_from_before_the_latest_snapshot(self, tmp_path: Path) -> None:
        """A snapshot past the checkpoint's step is not the one it owes."""
        config = make_config(tmp_path, log_interval=1100)
        async with SelfPlayTrainer(config, FakeRooms()) as first:
            first.register_callback(lambda e: e["type"] == "progress" and first.stop())
            await first.train()
            stopped_at = first.total_timesteps
        registry = ModelRegistry(config.registry_path)
        add_sb3_model(registry, total_timesteps=1200)

        config = make_config(tmp_path, total_timesteps=1600)
        async with SelfPlayTrainer(config, FakeRooms()) as second:
            second.load_checkpoint(
                str(tmp_path / f"checkpoints/checkpoint_{stopped_at}.zip")
            )
            await second.train()
        assert [m.training_metrics.total_timesteps for m in registry.list_models()] == [
            1200,
            stopped_at,
        ]

    async def test_stop_within_a_rollout_leaves_the_snapshot_due(
        self, tmp_path: Path
    ) -> None:
        """Past a multiple but not at an update boundary, nothing is registered
        until the run resumes."""
        config = make_config(tmp_path, log_interval=1100)
        async with SelfPlayTrainer(config, FakeRooms()) as first:
            first.register_callback(lambda e: e["type"] == "progress" and first.stop())
            assert await first.train() is None
            stopped_at = first.total_timesteps
            assert not first.finished
        assert 1000 < stopped_at < 1200
        registry = ModelRegistry(config.registry_path)
        assert registry.list_models() == []

        config.log_interval = 10**9
        config.total_timesteps = 1600
        async with SelfPlayTrainer(config, FakeRooms()) as second:
            second.load_checkpoint(
                str(tmp_path / f"checkpoints/checkpoint_{stopped_at}.zip")
            )
            await second.train()
            assert second.finished
        [metadata] = registry.list_models()
        assert metadata.training_metrics.total_timesteps == stopped_at

    async def test_stop_during_the_last_update_leaves_the_run_unfinished(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The total is reached, but its snapshot waits for a resume."""
        config = make_config(tmp_path, total_timesteps=2000)
        registry = ModelRegistry(config.registry_path)
        update = PPO.train
        with monkeypatch.context() as patch:
            async with SelfPlayTrainer(config, FakeRooms()) as first:

                def stopping_update(model: PPO) -> None:
                    if model.num_timesteps == 2000:
                        first.stop()
                    update(model)

                patch.setattr(PPO, "train", stopping_update)
                await first.train()
                assert first.total_timesteps == 2000
                assert not first.finished
        assert len(registry.list_models()) == 1

        async with SelfPlayTrainer(config, FakeRooms()) as second:
            second.load_checkpoint(str(tmp_path / "checkpoints/checkpoint_2000.zip"))
            await second.train()
            assert second.finished
        assert [m.training_metrics.total_timesteps for m in registry.list_models()] == [
            1200,
            2000,
        ]

    async def test_snapshot_evaluations_logged_once(self, tmp_path: Path) -> None:
        """Each evaluation has its own tag, apart from the periodic `eval`."""
        capture = CapturingMetricsLogger()
        config = make_config(tmp_path, total_timesteps=2000)
        async with SelfPlayTrainer(config, FakeRooms()) as trainer:
            trainer.metrics_logger = capture  # ty: ignore[invalid-assignment]
            await trainer.train()
        assert [s for s in capture.scalars if s[0].endswith("/wins")] == [
            ("snapshot/vs_rule_based/wins", 2.0, 1200),
            ("snapshot/vs_rule_based/wins", 2.0, 2000),
            ("snapshot/vs_previous/wins", 0.0, 2000),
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
        assert [(e.wins, e.losses, e.draws) for e in metadata.evaluations] == [
            (2, 1, 0),
            (0, 2, 1),
        ]
        for evaluation, win_rate in zip(metadata.evaluations, (2 / 3, 0), strict=True):
            assert evaluation.episodes == config.eval_episodes
            assert evaluation.win_rate == pytest.approx(win_rate)
            assert evaluation.win_rate_low <= win_rate < evaluation.win_rate_high
        assert metadata.opponent_model_id == "ppo_gen_000"
        # The training metrics are the rule-based evaluation's.
        assert metadata.training_metrics.win_rate == pytest.approx(2 / 3)
        assert metadata.training_metrics.kills_deaths_ratio == 2.0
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
        assert [(m.total_kills, m.total_deaths) for m in metrics] == [(2, 1)] * 3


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
