"""Unit tests for the SB3 training orchestrator, on a fake in-process env.

The fake env has the stepped environment's spaces (the egocentric
observation and `MultiDiscrete(CONTROL_DIMS)`) and reports each episode's
return, length, kills and deaths in `infos[i]["episode"]` as the stepped
environment does, so the orchestrator runs unchanged without a server.
"""

from __future__ import annotations

import logging
import os
import zipfile
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecEnv, VecEnvWrapper
from stable_baselines3.common.vec_env.base_vec_env import VecEnvStepReturn
from typer.testing import CliRunner

from bot.cli.main import app
from bot.config import NetworkConfig, PPOConfig, PPOCoreConfig, TrainingConfig
from bot.controls import CONTROL_DIMS
from bot.gym import (
    OpponentStage,
    RuleBasedOpponent,
    StationaryOpponent,
    SteppedVecEnv,
    TerminationConfig,
    VariedRuleBasedOpponent,
)
from bot.gym.reward import RewardConfig
from bot.gym.stepped_env import SteppedEnvError
from bot.training.metrics import (
    MetricsLogger,
    MetricsWriter,
)
from bot.training.orchestrator import (
    EnvRole,
    EnvSpec,
    LegacyCheckpointError,
    TrainingOrchestrator,
    is_sb3_checkpoint,
    stepped_env_factory,
)
from bot.training.orchestrator_config import (
    MetricsLoggerConfig,
    OrchestratorConfig,
    TrainingGameConfig,
)
from bot.training.policy_rollout import wilson_interval
from bot.training.registry import (
    ModelFormat,
    ModelMetadata,
    ModelNotFoundError,
    ModelRegistry,
    ModelSpaceMismatchError,
    PlayCounts,
    checkout_commit,
    code_version,
)
from tests.unit.capturing_metrics_logger import CapturingMetricsLogger
from tests.unit.fake_game_env import EPISODE_LENGTH, FakeGameEnv
from tests.unit.fixed_spaces_env import OLD_SPACES, FixedSpacesEnv
from tests.unit.learner_weights import (
    record_update_starts,
    registered_weights,
    same,
    weights,
)
from tests.unit.registry_models import add_sb3_model
from tests.unit.scripted_episode_env import ScriptedEpisode, ScriptedEpisodeEnv

NUM_ENVS = 4
N_STEPS = 256
ROLLOUT = NUM_ENVS * N_STEPS
"""Env steps per PPO update in these tests."""

ERROR_TEXT = "Room room-3 failed to step with error code 'not_found': room not found"


class FailingVecEnv(VecEnvWrapper):
    """Raises an environment error once it has taken `fail_after` steps."""

    def __init__(self, venv: VecEnv, fail_after: int) -> None:
        super().__init__(venv)
        self.fail_after = fail_after
        self.steps = 0

    def reset(self) -> Any:
        return self.venv.reset()

    def step_wait(self) -> VecEnvStepReturn:
        self.steps += 1
        if self.steps > self.fail_after:
            raise SteppedEnvError(ERROR_TEXT)
        return self.venv.step_wait()


class ClosingVecEnv(VecEnvWrapper):
    """Records whether it was closed; can fail on reset."""

    def __init__(self, venv: VecEnv, fail_on_reset: bool = False) -> None:
        super().__init__(venv)
        self.closed = False
        self.fail_on_reset = fail_on_reset

    def reset(self) -> Any:
        if self.fail_on_reset:
            raise SteppedEnvError(
                "Room room-9 failed to step with error code 'not_found'"
            )
        return self.venv.reset()

    def step_wait(self) -> VecEnvStepReturn:
        return self.venv.step_wait()

    def close(self) -> None:
        self.closed = True
        self.venv.close()


def fake_env_factory(fail_after: int | None = None):
    def factory(config: OrchestratorConfig, spec: EnvSpec) -> VecEnv:
        env: VecEnv = DummyVecEnv([FakeGameEnv for _ in range(spec.num_envs)])
        if spec.role == "train" and fail_after is not None:
            env = FailingVecEnv(env, fail_after)
        return env

    return factory


def scripted_env_factory(script: list[ScriptedEpisode]):
    def factory(config: OrchestratorConfig, spec: EnvSpec) -> VecEnv:
        return DummyVecEnv(
            [lambda: ScriptedEpisodeEnv(script) for _ in range(spec.num_envs)]
        )

    return factory


class CountingWriter(MetricsWriter):
    """A metrics writer that counts what is written, by tag."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def write_scalar(self, tag: str, value: float, step: int) -> None:
        self.calls.append(tag)

    def write_scalars(
        self, main_tag: str, tag_scalar_dict: dict[str, float], step: int
    ) -> None:
        self.calls.append(main_tag)

    def flush(self) -> None:
        pass

    def close(self) -> None:
        pass


def make_config(tmp_path: Path, **overrides: Any) -> OrchestratorConfig:
    values: dict[str, Any] = {
        "num_envs": NUM_ENVS,
        "total_timesteps": ROLLOUT,
        "checkpoint_dir": str(tmp_path / "checkpoints"),
        "registry_path": str(tmp_path / "registry"),
        "ppo_config": PPOConfig(
            core=PPOCoreConfig(n_steps=N_STEPS, batch_size=256, n_epochs=2),
            network=NetworkConfig(hidden_sizes=[16]),
            training=TrainingConfig(device="cpu"),
        ),
        "metrics_config": MetricsLoggerConfig(enabled=False),
        "checkpoint_interval": 10**9,
        "log_interval": 10**9,
        "eval_interval": 10**9,
        "eval_episodes": 2,
        "max_eval_episode_steps": EPISODE_LENGTH,
        "seed": 0,
    }
    values.update(overrides)
    return OrchestratorConfig(**values)


class TestSteppedEnvFactory:
    """The default factory builds one-life rooms against the spec's stage."""

    @pytest.mark.parametrize(
        ("stage", "opponent_type"),
        [
            ("stationary", StationaryOpponent),
            ("rule_based", RuleBasedOpponent),
            ("rule_based_varied", VariedRuleBasedOpponent),
        ],
    )
    def test_one_life_against_spec_stage(
        self, tmp_path: Path, stage: OpponentStage, opponent_type: type
    ) -> None:
        spec = EnvSpec(
            role="train", num_envs=2, seed=3, max_episode_steps=750, opponent=stage
        )
        env = stepped_env_factory(make_config(tmp_path), spec)
        assert isinstance(env, SteppedVecEnv)
        assert type(env.opponent) is opponent_type
        if isinstance(env.opponent, VariedRuleBasedOpponent):
            assert env.opponent.seed == env.run_seed == 3
        assert env._termination_config == TerminationConfig.one_life(750)
        env.close()

    @pytest.mark.parametrize("stomp_kill_reward", [None, 0.2])
    def test_stomp_kill_reward_reaches_the_rooms(
        self, tmp_path: Path, stomp_kill_reward: float | None
    ) -> None:
        config = make_config(tmp_path, stomp_kill_reward=stomp_kill_reward)
        config = OrchestratorConfig.from_dict(config.to_dict())
        spec = EnvSpec(
            role="train",
            num_envs=2,
            seed=3,
            max_episode_steps=750,
            opponent="stationary",
        )
        env = stepped_env_factory(config, spec)
        assert isinstance(env, SteppedVecEnv)
        assert [fn.config.stomp_kill_reward for fn in env._reward_fns] == [
            stomp_kill_reward
        ] * 2
        env.close()

    async def test_item_and_arrow_rewards_reach_the_rooms_and_the_model(
        self, tmp_path: Path
    ) -> None:
        """AC2.4 of #461: through the config file, to the rooms' reward functions
        and the registered hyperparameters."""
        settings = {
            "item_pickup_reward": 0.1,
            "arrows_held_reward": 0.05,
            "arrows_held_cap": 3,
            "self_landing_penalty": -0.02,
            "self_landing_radius_px": 40.0,
        }
        config = make_config(tmp_path, **settings)
        config = OrchestratorConfig.from_dict(config.to_dict())
        spec = EnvSpec(
            role="train",
            num_envs=2,
            seed=3,
            max_episode_steps=750,
            opponent="stationary",
        )
        env = stepped_env_factory(config, spec)
        assert isinstance(env, SteppedVecEnv)
        assert [fn.config for fn in env._reward_fns] == [RewardConfig(**settings)] * 2
        env.close()

        async with TrainingOrchestrator(config, fake_env_factory()) as orchestrator:
            metadata = await orchestrator.train()
        assert metadata is not None
        assert settings.items() <= metadata.hyperparameters["reward"].items()

    @pytest.mark.parametrize("role", ["train", "eval"])
    def test_room_settings_reach_the_rooms(self, tmp_path: Path, role: EnvRole) -> None:
        """#423: training and evaluation rooms get game_config's room settings."""
        config = make_config(tmp_path)
        config.game_config = TrainingGameConfig(
            room_name="T",
            map_types=["foundry", "default"],
            item_drops=True,
            sudden_death=True,
            lava_delay_sec=10,
        )
        spec = EnvSpec(
            role=role, num_envs=2, seed=3, max_episode_steps=750, opponent="stationary"
        )
        env = stepped_env_factory(config, spec)
        assert isinstance(env, SteppedVecEnv)
        assert env.room_settings == config.game_config.room_settings
        assert env.room_settings.maps == ("foundry", "default")
        env.close()


class TestOrchestrator:
    """Training, checkpoints, resume and errors."""

    async def test_default_device_is_cpu(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """AC3.1 of #307: with no device configured, the learner and its frozen opponent
        are on the CPU although the machine reports CUDA."""
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        config = make_config(
            tmp_path,
            ppo_config=PPOConfig(network=NetworkConfig(hidden_sizes=[16])),
        )
        model_id = add_sb3_model(ModelRegistry(config.registry_path))
        config = replace(config, opponent_model_id=model_id)

        async with TrainingOrchestrator(config, fake_env_factory()) as orchestrator:
            assert orchestrator.model is not None
            assert orchestrator.policies is not None
            assert orchestrator.model.device.type == "cpu"
            assert orchestrator.policies(model_id).device.type == "cpu"

    async def test_train_registers_sb3_model(self, tmp_path: Path) -> None:
        config = make_config(tmp_path, total_timesteps=2 * ROLLOUT)
        async with TrainingOrchestrator(config, fake_env_factory()) as orchestrator:
            assert isinstance(orchestrator.model, PPO)
            metadata = await orchestrator.train()
            assert metadata is not None
            assert orchestrator.total_timesteps == 2 * ROLLOUT

        assert metadata.format == ModelFormat.SB3
        assert metadata.architecture.action_dims == list(CONTROL_DIMS)
        assert metadata.training_metrics.total_timesteps == 2 * ROLLOUT
        # Every training episode completed, not the evaluation's.
        assert metadata.training_metrics.total_episodes == 2 * ROLLOUT // EPISODE_LENGTH
        assert metadata.training_metrics.average_kills == 2.0
        assert metadata.hyperparameters == {
            **config.ppo_config.model_dump(),
            "reward": asdict(config.reward_config),
        }

    async def test_env_error_checkpoints_and_raises(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """AC2.5: an env error saves a checkpoint, raises, and is logged once."""
        config = make_config(tmp_path, total_timesteps=4 * ROLLOUT)
        orchestrator = TrainingOrchestrator(config, fake_env_factory(fail_after=300))
        await orchestrator.setup()
        with caplog.at_level(logging.DEBUG), pytest.raises(SteppedEnvError) as excinfo:
            await orchestrator.train()
        await orchestrator.cleanup()

        assert str(excinfo.value) == ERROR_TEXT
        assert orchestrator.logged_error is excinfo.value
        checkpoints = list(config.resolved_checkpoint_dir.glob("checkpoint_*.zip"))
        assert [p.name for p in checkpoints] == [f"checkpoint_{300 * NUM_ENVS}.zip"]
        assert is_sb3_checkpoint(checkpoints[0])
        assert sum(ERROR_TEXT in record.getMessage() for record in caplog.records) == 1
        assert ModelRegistry(config.registry_path).list_models() == []

    async def test_final_evaluation_error_checkpoints_and_raises(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A failure after learn() still leaves a checkpoint at the final step."""
        inner = fake_env_factory()

        def failing_eval_factory(config: OrchestratorConfig, spec: EnvSpec) -> VecEnv:
            env = inner(config, spec)
            if spec.role == "eval":
                return ClosingVecEnv(env, fail_on_reset=True)
            return env

        config = make_config(tmp_path, total_timesteps=ROLLOUT)
        orchestrator = TrainingOrchestrator(config, failing_eval_factory)
        await orchestrator.setup()
        with caplog.at_level(logging.DEBUG), pytest.raises(SteppedEnvError):
            await orchestrator.train()
        await orchestrator.cleanup()

        checkpoints = list(config.resolved_checkpoint_dir.glob("checkpoint_*.zip"))
        assert [p.name for p in checkpoints] == [f"checkpoint_{ROLLOUT}.zip"]
        assert isinstance(orchestrator.logged_error, SteppedEnvError)
        assert sum("room-9" in record.getMessage() for record in caplog.records) == 1
        assert ModelRegistry(config.registry_path).list_models() == []

    async def test_resume_preserves_step_count(self, tmp_path: Path) -> None:
        """AC3.3: checkpointed at 4,096 and resumed to 8,192, one model registered."""
        config = make_config(tmp_path, total_timesteps=8192, checkpoint_interval=4096)
        # The first run stops on an env error after its 4,096-step checkpoint.
        first = TrainingOrchestrator(
            config, fake_env_factory(fail_after=4096 // 4 + 10)
        )
        await first.setup()
        with pytest.raises(SteppedEnvError):
            await first.train()
        await first.cleanup()
        checkpoint = config.resolved_checkpoint_dir / "checkpoint_4096.zip"
        assert checkpoint.exists()

        async with TrainingOrchestrator(config, fake_env_factory()) as second:
            second.load_checkpoint(str(checkpoint))
            assert second.total_timesteps == 4096
            metadata = await second.train()
            assert metadata is not None
            assert second.model is not None
            assert second.model.num_timesteps == 8192

        models = ModelRegistry(config.registry_path).list_models()
        assert [m.model_id for m in models] == [metadata.model_id]
        assert metadata.training_metrics.total_timesteps == 8192

    async def test_init_model_with_any_opponent(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """AC1.3 of #309: a new run starts from the model's weights at step 0, and
        a resumed one keeps its checkpoint's."""
        update_starts = record_update_starts(monkeypatch)
        registry = ModelRegistry(tmp_path / "registry")
        model_id = add_sb3_model(registry, seed=7, total_timesteps=5000)
        init_weights = registered_weights(registry, model_id)
        config = make_config(
            tmp_path,
            opponent="rule_based",
            init_model_id=model_id,
            total_timesteps=2 * ROLLOUT,
            checkpoint_interval=ROLLOUT,
        )
        async with TrainingOrchestrator(config, fake_env_factory()) as first:
            assert first.total_timesteps == 0
            await first.train()
        assert [start.timesteps for start in update_starts] == [ROLLOUT, 2 * ROLLOUT]
        assert same(update_starts[0].weights, init_weights)

        # Saved after an update, so its weights are no longer the init model's.
        checkpoint = config.resolved_checkpoint_dir / f"checkpoint_{2 * ROLLOUT}.zip"
        config.total_timesteps = 3 * ROLLOUT
        async with TrainingOrchestrator(config, fake_env_factory()) as second:
            second.load_checkpoint(str(checkpoint))
            await second.train()
        resumed = update_starts[2]
        assert resumed.timesteps == 3 * ROLLOUT
        saved = weights(PPO.load(checkpoint, device="cpu").policy)
        assert same(resumed.weights, saved)
        assert not same(resumed.weights, init_weights)

        update_starts.clear()
        config.init_model_id = "ppo_gen_042"
        async with TrainingOrchestrator(config, fake_env_factory()) as missing:
            with pytest.raises(ModelNotFoundError, match="ppo_gen_042"):
                await missing.train()
        assert update_starts == []

    @pytest.mark.parametrize("seed", [5, None])
    async def test_resume_uses_configured_seed(
        self, tmp_path: Path, seed: int | None
    ) -> None:
        """The rooms are not reseeded from a checkpoint saved with another seed."""
        checkpoint = tmp_path / "other_seed.zip"
        PPO("MlpPolicy", DummyVecEnv([FakeGameEnv]), seed=0, device="cpu").save(
            checkpoint
        )
        config = make_config(tmp_path, seed=seed, opponent="rule_based_varied")
        # The stepped environment makes no request before its first reset.
        async with TrainingOrchestrator(config) as orchestrator:
            env = orchestrator.env
            assert isinstance(env, SteppedVecEnv)
            assert isinstance(env.opponent, VariedRuleBasedOpponent)
            seeds = (env.run_seed, env.opponent.seed)
            orchestrator.load_checkpoint(str(checkpoint))
            assert (env.run_seed, env.opponent.seed) == seeds
            assert orchestrator.model is not None
            assert orchestrator.model.seed == seed
            if seed is not None:
                assert seeds == (seed, seed)

    async def test_legacy_checkpoint_rejected(self, tmp_path: Path) -> None:
        """AC3.6: a checkpoint from the in-repo PPO predates the SB3 format."""
        legacy = tmp_path / "checkpoint_50000.pt"
        torch.save(
            {"network_state_dict": {}, "total_timesteps": 50_000, "num_updates": 3},
            legacy,
        )
        not_an_archive = tmp_path / "notes.txt"
        not_an_archive.write_text("hello")

        async with TrainingOrchestrator(
            make_config(tmp_path), fake_env_factory()
        ) as orchestrator:
            for path in (legacy, not_an_archive):
                with pytest.raises(
                    LegacyCheckpointError, match="predates the SB3 format"
                ):
                    orchestrator.load_checkpoint(str(path))

    @pytest.mark.parametrize(("observation_size", "action_dims"), OLD_SPACES)
    async def test_checkpoint_space_mismatch_rejected(
        self, tmp_path: Path, observation_size: int, action_dims: list[int]
    ) -> None:
        """AC5.1: a checkpoint with the old spaces is not resumed."""
        checkpoint = tmp_path / "checkpoint_100.zip"
        env = FixedSpacesEnv(observation_size, action_dims)
        PPO("MlpPolicy", env, device="cpu").save(checkpoint)

        async with TrainingOrchestrator(
            make_config(tmp_path), fake_env_factory()
        ) as orchestrator:
            with pytest.raises(ModelSpaceMismatchError) as excinfo:
                orchestrator.load_checkpoint(str(checkpoint))
        assert str(checkpoint) in str(excinfo.value)
        assert f"observation size {observation_size}" in str(excinfo.value)
        assert f"action dims {action_dims}" in str(excinfo.value)

    async def test_periodic_checkpoints_are_sb3_archives(self, tmp_path: Path) -> None:
        config = make_config(
            tmp_path, total_timesteps=2 * ROLLOUT, checkpoint_interval=ROLLOUT
        )
        events: list[dict[str, Any]] = []
        async with TrainingOrchestrator(config, fake_env_factory()) as orchestrator:
            orchestrator.register_callback(events.append)
            await orchestrator.train()

        paths = [e["path"] for e in events if e["type"] == "checkpoint"]
        assert [Path(p).name for p in paths] == [
            f"checkpoint_{ROLLOUT}.zip",
            f"checkpoint_{2 * ROLLOUT}.zip",
        ]
        assert all(is_sb3_checkpoint(p) for p in paths)
        loaded = PPO.load(paths[0], device="cpu")
        assert loaded.num_timesteps == ROLLOUT

    async def test_periodic_evaluation_and_progress(self, tmp_path: Path) -> None:
        config = make_config(
            tmp_path,
            total_timesteps=2 * ROLLOUT,
            eval_interval=ROLLOUT,
            log_interval=ROLLOUT,
        )
        events: list[dict[str, Any]] = []
        async with TrainingOrchestrator(config, fake_env_factory()) as orchestrator:
            orchestrator.register_callback(events.append)
            await orchestrator.train()

        evaluations = [e["metrics"] for e in events if e["type"] == "evaluation"]
        assert len(evaluations) == 2
        assert evaluations[0]["eval_episodes"] == 2
        assert evaluations[0]["eval_avg_kills"] == 2.0
        assert evaluations[0]["eval_kd_ratio"] == 2.0
        progress = [e["metrics"] for e in events if e["type"] == "progress"]
        assert [p["timesteps"] for p in progress] == [ROLLOUT, 2 * ROLLOUT]
        assert progress[0]["num_episodes"] == ROLLOUT // EPISODE_LENGTH
        assert progress[0]["avg_kills"] == 2.0

    async def test_stop_checkpoints_without_registering(self, tmp_path: Path) -> None:
        """AC1.3 of #308: a run stopped early registers its model only once it is
        resumed to its total."""
        config = make_config(
            tmp_path, total_timesteps=3 * ROLLOUT, log_interval=ROLLOUT
        )
        registry = ModelRegistry(config.registry_path)
        async with TrainingOrchestrator(config, fake_env_factory()) as first:
            first.register_callback(
                lambda event: first.stop() if event["type"] == "progress" else None
            )
            assert await first.train() is None
            assert not first.finished
            assert first.total_timesteps == ROLLOUT
        assert registry.list_models() == []
        [checkpoint] = config.resolved_checkpoint_dir.iterdir()
        assert checkpoint.name == f"checkpoint_{ROLLOUT}.zip"

        async with TrainingOrchestrator(config, fake_env_factory()) as second:
            second.load_checkpoint(str(checkpoint))
            metadata = await second.train()
            assert second.finished
        assert metadata is not None
        assert metadata.training_metrics.total_timesteps == 3 * ROLLOUT
        assert [m.model_id for m in registry.list_models()] == [metadata.model_id]

    async def test_failed_save_keeps_the_checkpoint_of_the_same_step(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A run ended while it saves can still resume from that step."""
        config = make_config(
            tmp_path, total_timesteps=2 * ROLLOUT, checkpoint_interval=ROLLOUT
        )
        save = PPO.save
        saves: list[Path] = []

        def interrupted_save(model: PPO, path: Path, *args: Any) -> None:
            saves.append(path)
            if len(saves) == 1:
                save(model, path)
                return
            path.write_bytes(b"half a model")
            raise KeyboardInterrupt

        monkeypatch.setattr(PPO, "save", interrupted_save)
        async with TrainingOrchestrator(config, fake_env_factory()) as orchestrator:
            orchestrator.register_callback(
                lambda event: (
                    orchestrator.stop() if event["type"] == "checkpoint" else None
                )
            )
            with pytest.raises(KeyboardInterrupt):
                await orchestrator.train()

        assert len(saves) == 2
        [checkpoint] = config.resolved_checkpoint_dir.iterdir()
        assert checkpoint.name == f"checkpoint_{ROLLOUT}.zip"
        assert is_sb3_checkpoint(checkpoint)

    async def test_busy_checkpoint_file_does_not_end_training(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Windows refuses a rename while, say, a virus scanner reads the file."""
        config = make_config(
            tmp_path, total_timesteps=2 * ROLLOUT, checkpoint_interval=ROLLOUT
        )
        replace_file = os.replace
        refused: list[Path] = []

        def busy_once(source: Path, target: Path) -> None:
            if target.suffix == ".zip" and not refused:
                refused.append(target)
                raise PermissionError("in use")
            replace_file(source, target)

        monkeypatch.setattr("bot.atomic_file.os.replace", busy_once)
        async with TrainingOrchestrator(config, fake_env_factory()) as orchestrator:
            metadata = await orchestrator.train()

        checkpoints = config.resolved_checkpoint_dir
        assert refused == [checkpoints / f"checkpoint_{ROLLOUT}.zip"]
        assert is_sb3_checkpoint(refused[0])
        assert metadata is not None
        assert metadata.training_metrics.total_timesteps == 2 * ROLLOUT

    @pytest.mark.parametrize(("eval_cap", "expected"), [(10_000, 750), (20, 20)])
    async def test_env_specs(
        self, tmp_path: Path, eval_cap: int, expected: int
    ) -> None:
        """Evaluation episodes end like training ones, capped by the eval limit."""
        specs: list[EnvSpec] = []
        inner = fake_env_factory()

        def recording_factory(config: OrchestratorConfig, spec: EnvSpec) -> VecEnv:
            specs.append(spec)
            return inner(config, spec)

        config = make_config(tmp_path, max_eval_episode_steps=eval_cap, seed=5)
        async with TrainingOrchestrator(config, recording_factory) as orchestrator:
            orchestrator._run_evaluation()

        assert specs == [
            EnvSpec(
                role="train",
                num_envs=NUM_ENVS,
                seed=5,
                max_episode_steps=750,
                opponent="stationary",
            ),
            # One eval room per episode, up to the training env count.
            EnvSpec(
                role="eval",
                num_envs=2,
                seed=6,
                max_episode_steps=expected,
                opponent="stationary",
            ),
        ]

    async def _train_recording_stages(
        self, tmp_path: Path, stage: OpponentStage
    ) -> tuple[dict[str, str], ModelMetadata]:
        """Train on a stage: the stage of each env role, and the metadata."""
        stages: dict[str, str] = {}
        inner = fake_env_factory()

        def recording_factory(config: OrchestratorConfig, spec: EnvSpec) -> VecEnv:
            stages[spec.role] = spec.opponent
            return inner(config, spec)

        config = make_config(tmp_path, opponent=stage)
        async with TrainingOrchestrator(config, recording_factory) as orchestrator:
            metadata = await orchestrator.train()
            assert metadata is not None
            assert orchestrator._run_evaluation()["eval_opponent"] == stages["eval"]
        return stages, metadata

    async def test_varied_stage_evaluates_against_reference(
        self, tmp_path: Path
    ) -> None:
        """AC2.1 of #169: varied training is measured against the fixed bot."""
        stages, metadata = await self._train_recording_stages(
            tmp_path, "rule_based_varied"
        )
        assert stages == {"train": "rule_based_varied", "eval": "rule_based"}
        assert [e.opponent for e in metadata.evaluations] == ["rule_based"]

    @pytest.mark.parametrize("stage", ["stationary", "rule_based"])
    async def test_other_stages_evaluate_against_themselves(
        self, tmp_path: Path, stage: OpponentStage
    ) -> None:
        """AC2.2 of #169."""
        stages, metadata = await self._train_recording_stages(tmp_path, stage)
        assert stages == {"train": stage, "eval": stage}
        assert [e.opponent for e in metadata.evaluations] == [stage]

    async def test_registered_metadata_matches_final_eval(self, tmp_path: Path) -> None:
        """AC4.2: win rate, episode counts and stage are the final evaluation's."""
        eval_script = [
            ScriptedEpisode(3, "win"),
            ScriptedEpisode(2, "loss"),
            ScriptedEpisode(4, "draw"),
            ScriptedEpisode(
                5, "win", "stomp", catches=1, shots=2, dashes=4, item_pickups=2
            ),
        ]
        train = fake_env_factory()
        evaluated: list[dict[str, Any]] = []

        def factory(config: OrchestratorConfig, spec: EnvSpec) -> VecEnv:
            if spec.role == "train":
                return train(config, spec)
            return scripted_env_factory(eval_script)(config, spec)

        config = make_config(
            tmp_path, num_envs=1, eval_episodes=4, opponent="rule_based"
        )
        async with TrainingOrchestrator(config, factory) as orchestrator:
            run_evaluation = orchestrator._run_evaluation

            def recording_evaluation() -> dict[str, Any]:
                metrics = run_evaluation()
                evaluated.append(metrics)
                return metrics

            orchestrator._run_evaluation = recording_evaluation  # ty: ignore[invalid-assignment]
            metadata = await orchestrator.train()
            assert metadata is not None

        final = evaluated[-1]
        assert (final["eval_wins"], final["eval_losses"], final["eval_draws"]) == (
            2,
            1,
            1,
        )
        assert metadata.training_metrics.win_rate == final["eval_win_rate"] == 0.5
        [evaluation] = metadata.evaluations
        assert evaluation.opponent == "rule_based"
        assert evaluation.episodes == 4
        assert (evaluation.wins, evaluation.losses, evaluation.draws) == (2, 1, 1)
        assert evaluation.win_rate == 0.5
        assert (evaluation.win_rate_low, evaluation.win_rate_high) == pytest.approx(
            wilson_interval(2, 4)
        )
        assert evaluation.play == PlayCounts(
            wins_by_arrow=1,
            wins_by_stomp=1,
            losses_by_arrow=1,
            losses_by_stomp=0,
            trades=0,
            avg_catches=0.25,
            avg_shots=0.5,
            avg_dashes=1.0,
            avg_item_pickups=0.5,
        )
        # The registry round-trips the evaluation.
        stored = ModelRegistry(config.registry_path).get_metadata(metadata.model_id)
        assert stored.evaluations == metadata.evaluations

    async def test_evaluation_writes_play_counts_to_metrics(
        self, tmp_path: Path
    ) -> None:
        """The evaluation's metrics record holds how its episodes were decided."""
        eval_script = [
            ScriptedEpisode(2, "win", catches=7, shots=21, dashes=35, arrow_pickups=14),
            *[ScriptedEpisode(2, "win")] * 3,
            *[ScriptedEpisode(2, "win", "stomp")] * 3,
            *[ScriptedEpisode(2, "loss")] * 2,
            ScriptedEpisode(2, "loss", "stomp", trade=True),
            *[ScriptedEpisode(2, "loss", "stomp")] * 4,
        ]
        config = make_config(tmp_path, num_envs=1, eval_episodes=14)
        capture = CapturingMetricsLogger()
        async with TrainingOrchestrator(
            config, scripted_env_factory(eval_script)
        ) as orchestrator:
            orchestrator.metrics_logger = capture  # ty: ignore[invalid-assignment]
            orchestrator._run_evaluation()

        logged = {tag: value for tag, value, _ in capture.scalars}
        expected = {
            "eval/wins_by_arrow": 4.0,
            "eval/wins_by_stomp": 3.0,
            "eval/losses_by_arrow": 2.0,
            "eval/losses_by_stomp": 5.0,
            "eval/trades": 1.0,
            "eval/avg_catches": 0.5,
            "eval/avg_shots": 1.5,
            "eval/avg_dashes": 2.5,
            "eval/avg_arrow_pickups": 1.0,
            "eval/avg_item_pickups": 0.0,
        }
        assert {tag: logged.get(tag) for tag in expected} == expected

    async def test_model_carries_the_commit_training_started_at(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A checkout that moves on during the run does not relabel its model."""
        checked_out = "started"
        monkeypatch.setattr(code_version, "read_commit", lambda directory: checked_out)
        checkout_commit.cache_clear()
        try:
            async with TrainingOrchestrator(
                make_config(tmp_path), fake_env_factory()
            ) as orchestrator:
                checked_out = "moved on"
                metadata = await orchestrator.train()
        finally:
            checkout_commit.cache_clear()
        assert metadata is not None
        assert metadata.git_commit == "started"

    async def test_eval_leaves_training_envs_untouched(self, tmp_path: Path) -> None:
        """AC4.3: an evaluation neither steps nor resets the training rooms."""

        class RecordingVecEnv(VecEnvWrapper):
            def __init__(self, venv: VecEnv) -> None:
                super().__init__(venv)
                self.calls = 0
                self.last_obs: Any = None

            def reset(self) -> Any:
                self.calls += 1
                self.last_obs = self.venv.reset()
                return self.last_obs

            def step_wait(self) -> VecEnvStepReturn:
                self.calls += 1
                obs, rewards, dones, infos = self.venv.step_wait()
                self.last_obs = obs
                return obs, rewards, dones, infos

        inner = fake_env_factory()
        training_envs: list[RecordingVecEnv] = []

        def factory(config: OrchestratorConfig, spec: EnvSpec) -> VecEnv:
            env = inner(config, spec)
            if spec.role == "train":
                recording = RecordingVecEnv(env)
                training_envs.append(recording)
                return recording
            return env

        async with TrainingOrchestrator(make_config(tmp_path), factory) as orchestrator:
            await orchestrator.train()
            assert orchestrator.model is not None
            [train_env] = training_envs
            calls = train_env.calls
            obs_before = train_env.last_obs.copy()
            last_obs_before = orchestrator.model._last_obs.copy()  # ty: ignore[missing-union-attribute]

            metrics = orchestrator._run_evaluation()

            assert metrics["eval_episodes"] == 2
            assert train_env.calls == calls
            np.testing.assert_array_equal(train_env.last_obs, obs_before)
            np.testing.assert_array_equal(orchestrator.model._last_obs, last_obs_before)

    async def test_keyboard_interrupt_ends_without_registering(
        self, tmp_path: Path
    ) -> None:
        """It ends training at once, with no model and no new checkpoint."""

        class InterruptingVecEnv(VecEnvWrapper):
            def reset(self) -> Any:
                return self.venv.reset()

            def step_wait(self) -> VecEnvStepReturn:
                raise KeyboardInterrupt

        def factory(config: OrchestratorConfig, spec: EnvSpec) -> VecEnv:
            env = fake_env_factory()(config, spec)
            return InterruptingVecEnv(env) if spec.role == "train" else env

        config = make_config(tmp_path, total_timesteps=2 * ROLLOUT)
        async with TrainingOrchestrator(config, factory) as orchestrator:
            with pytest.raises(KeyboardInterrupt):
                await orchestrator.train()
            assert not orchestrator.is_running
        assert ModelRegistry(config.registry_path).list_models() == []
        assert list(config.resolved_checkpoint_dir.iterdir()) == []

    async def test_resume_at_total_skips_learning(self, tmp_path: Path) -> None:
        """A checkpoint already at total_timesteps is registered without learning."""
        config = make_config(tmp_path, checkpoint_interval=ROLLOUT)
        async with TrainingOrchestrator(config, fake_env_factory()) as first:
            await first.train()
        checkpoint = config.resolved_checkpoint_dir / f"checkpoint_{ROLLOUT}.zip"

        async with TrainingOrchestrator(config, fake_env_factory()) as second:
            second.load_checkpoint(str(checkpoint))
            metadata = await second.train()
            assert metadata is not None
            assert second.total_timesteps == ROLLOUT
            assert second.num_updates == 0
        assert metadata.training_metrics.total_timesteps == ROLLOUT
        assert len(ModelRegistry(config.registry_path).list_models()) == 2

    async def test_metrics_logger_writes_under_checkpoint_dir(
        self, tmp_path: Path
    ) -> None:
        config = make_config(
            tmp_path,
            metrics_config=MetricsLoggerConfig(
                enabled=True, log_dir="run-metrics", enable_tensorboard=False
            ),
        )
        async with TrainingOrchestrator(config, fake_env_factory()) as orchestrator:
            assert orchestrator.metrics_logger is not None
            await orchestrator.train()
        metrics_dir = config.resolved_checkpoint_dir / "run-metrics"
        metrics_file = metrics_dir / "files" / "metrics.jsonl"
        assert metrics_file.is_file()
        text = metrics_file.read_text()
        assert "train/kl_divergence" in text, text[:500]

    def test_zip_without_sb3_entries_is_not_a_checkpoint(self, tmp_path: Path) -> None:
        archive = tmp_path / "other.zip"
        with zipfile.ZipFile(archive, "w") as zf:
            zf.writestr("notes.txt", "hello")
        assert not is_sb3_checkpoint(archive)
        assert not is_sb3_checkpoint(tmp_path / "missing.zip")

    async def test_train_without_setup_raises(self, tmp_path: Path) -> None:
        orchestrator = TrainingOrchestrator(make_config(tmp_path), fake_env_factory())
        with pytest.raises(RuntimeError, match="setup"):
            await orchestrator.train()

    async def test_load_checkpoint_without_setup_raises(self, tmp_path: Path) -> None:
        orchestrator = TrainingOrchestrator(make_config(tmp_path), fake_env_factory())
        with pytest.raises(RuntimeError, match="setup"):
            orchestrator.load_checkpoint(str(tmp_path / "missing.zip"))

    async def test_cleanup_closes_training_env(self, tmp_path: Path) -> None:
        config = make_config(tmp_path)
        orchestrator = TrainingOrchestrator(config, fake_env_factory())
        await orchestrator.setup()
        assert orchestrator.env is not None
        await orchestrator.cleanup()
        assert orchestrator.env is None

    async def test_each_evaluation_uses_a_fresh_env(self, tmp_path: Path) -> None:
        """No evaluation room is kept idle between evaluations.

        The server removes a room idle for 10 minutes, so each evaluation
        builds its own env and closes it, even when the evaluation fails.
        """
        built: list[ClosingVecEnv] = []
        inner = fake_env_factory()

        def tracking_factory(config: OrchestratorConfig, spec: EnvSpec) -> VecEnv:
            env = inner(config, spec)
            if spec.role == "train":
                return env
            wrapped = ClosingVecEnv(env, fail_on_reset=len(built) == 2)
            built.append(wrapped)
            return wrapped

        async with TrainingOrchestrator(
            make_config(tmp_path), tracking_factory
        ) as orchestrator:
            first = orchestrator._run_evaluation()
            second = orchestrator._run_evaluation()
            with pytest.raises(SteppedEnvError):
                orchestrator._run_evaluation()

        assert first["eval_episodes"] == second["eval_episodes"] == 2
        assert len(built) == 3
        assert all(env.closed for env in built)

    def test_callback_exception_is_contained(self, tmp_path: Path) -> None:
        orchestrator = TrainingOrchestrator(make_config(tmp_path), fake_env_factory())
        seen: list[dict[str, Any]] = []

        def failing(event: dict[str, Any]) -> None:
            raise ValueError("callback failed")

        orchestrator.register_callback(failing)
        orchestrator.register_callback(seen.append)
        orchestrator._invoke_callbacks({"type": "progress"})
        assert seen == [{"type": "progress"}]


class TestTrainingOrchestrator:
    """What the orchestrator records of its run in the model it registers."""

    async def test_registers_decision_ticks(self, tmp_path: Path) -> None:
        """AC1.3 of #412: a run of 8 ticks per step registers a model that decides
        every 8 ticks, and `bot model show` prints its interval in ms."""
        config = OrchestratorConfig.from_dict(
            {**make_config(tmp_path).to_dict(), "ticks_per_step": 8}
        )
        assert config.ticks_per_step == 8
        async with TrainingOrchestrator(config, fake_env_factory()) as orchestrator:
            metadata = await orchestrator.train()

        assert metadata is not None
        assert metadata.decision_ticks == 8
        stored = ModelRegistry(config.registry_path).get_metadata(metadata.model_id)
        assert stored.decision_ticks == 8
        result = CliRunner().invoke(
            app,
            ["model", "show", metadata.model_id, "--registry", config.registry_path],
        )
        assert result.exit_code == 0, result.stdout
        assert "Decision Interval: 160 ms" in result.stdout


def _freeze_orchestrator_clocks(
    monkeypatch: pytest.MonkeyPatch, wall: float, monotonic: float
) -> None:
    """Fix the orchestrator's clocks, with the wall clock behind the start.

    Only the orchestrator module's `time` is replaced, so archive writes
    elsewhere keep real timestamps.
    """
    monkeypatch.setattr(
        "bot.training.orchestrator.time",
        SimpleNamespace(time=lambda: wall, monotonic=lambda: monotonic),
    )


class TestMonotonicDurations:
    """Durations come from the monotonic clock, not the wall clock."""

    async def test_training_duration_ignores_wall_clock_steps(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A wall clock stepping back does not make the duration negative."""
        async with TrainingOrchestrator(
            make_config(tmp_path), fake_env_factory()
        ) as orchestrator:
            orchestrator._training_start_monotonic = 100.0

            evaluation = orchestrator._run_evaluation()
            _freeze_orchestrator_clocks(monkeypatch, wall=1_000_000.0, monotonic=160.0)
            metadata = orchestrator._register_model([evaluation], None)

        assert metadata.training_duration_seconds == pytest.approx(60.0)

    async def test_fps_ignores_wall_clock_steps(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async with TrainingOrchestrator(
            make_config(tmp_path), fake_env_factory()
        ) as orchestrator:
            events: list[dict[str, Any]] = []
            orchestrator.register_callback(events.append)
            orchestrator._training_start_monotonic = 100.0
            orchestrator._start_timesteps = -1000  # as if 1,000 steps ran here
            _freeze_orchestrator_clocks(monkeypatch, wall=1_000_000.0, monotonic=110.0)
            orchestrator._log_progress()

        assert events[0]["metrics"]["fps"] == pytest.approx(1000 / 10.0)


class TestOrchestratorLogging:
    """Update metrics come from SB3, once per update."""

    async def test_logs_update_metrics_once(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """AC3.2: the logged approximate KL is SB3's value for each update."""
        recorded: list[dict[str, float]] = []
        original_train = PPO.train

        def recording_train(self: PPO) -> None:
            original_train(self)
            values = self.logger.name_to_value
            recorded.append(
                {
                    "approx_kl": float(values["train/approx_kl"]),
                    "policy_loss": float(values["train/policy_gradient_loss"]),
                    "value_loss": float(values["train/value_loss"]),
                    "entropy": -float(values["train/entropy_loss"]),
                }
            )

        monkeypatch.setattr(PPO, "train", recording_train)

        for updates in (1, 3):
            config = make_config(
                tmp_path / str(updates), total_timesteps=updates * ROLLOUT
            )
            capture = CapturingMetricsLogger()
            recorded.clear()
            async with TrainingOrchestrator(config, fake_env_factory()) as orchestrator:
                orchestrator.metrics_logger = capture  # ty: ignore[invalid-assignment]
                await orchestrator.train()

            assert len(recorded) == updates
            assert len(capture.training_steps) == updates
            for logged, sb3 in zip(capture.training_steps, recorded, strict=True):
                assert logged.kl_divergence == sb3["approx_kl"]
                assert logged.kl_divergence != 0.0
                assert logged.policy_loss == sb3["policy_loss"]
                assert logged.value_loss == sb3["value_loss"]
                assert logged.entropy == pytest.approx(sb3["entropy"])
            assert [s.step for s in capture.training_steps] == list(
                range(1, updates + 1)
            )
            assert [s.total_timesteps for s in capture.training_steps] == [
                ROLLOUT * (i + 1) for i in range(updates)
            ]

    async def test_logs_each_episode(self, tmp_path: Path) -> None:
        config = make_config(tmp_path)
        capture = CapturingMetricsLogger()
        async with TrainingOrchestrator(config, fake_env_factory()) as orchestrator:
            orchestrator.metrics_logger = capture  # ty: ignore[invalid-assignment]
            await orchestrator.train()
        assert len(capture.episodes) == ROLLOUT // EPISODE_LENGTH
        assert all(e.kills == 2 and e.deaths == 1 for e in capture.episodes)
        assert all(e.length == EPISODE_LENGTH for e in capture.episodes)


def scripted_config(tmp_path: Path, num_envs: int, n_steps: int, **overrides: Any):
    return make_config(
        tmp_path,
        num_envs=num_envs,
        ppo_config=PPOConfig(
            core=PPOCoreConfig(n_steps=n_steps, batch_size=n_steps, n_epochs=1),
            network=NetworkConfig(hidden_sizes=[16]),
            training=TrainingConfig(device="cpu"),
        ),
        **overrides,
    )


class TestOrchestratorMetrics:
    """Episode metrics come from completed episodes; nothing is invented."""

    async def test_logs_each_completed_episode_once(self, tmp_path: Path) -> None:
        """AC3.1: three completed episodes, three EpisodeMetrics, one win."""
        script = [
            ScriptedEpisode(100, "win", "stomp", dashes=2),  # 1 - 0.1 = 0.9
            ScriptedEpisode(50, "loss", trade=True, catches=1),  # -1 - 0.05 = -1.05
            ScriptedEpisode(
                500, "draw", shots=3, arrow_pickups=2, item_pickups=1
            ),  # -0.5
        ]
        config = scripted_config(tmp_path, num_envs=1, n_steps=650, total_timesteps=650)
        capture = CapturingMetricsLogger()
        events: list[dict[str, Any]] = []
        async with TrainingOrchestrator(
            config, scripted_env_factory(script)
        ) as orchestrator:
            orchestrator.metrics_logger = capture  # ty: ignore[invalid-assignment]
            orchestrator.register_callback(events.append)
            orchestrator.config.log_interval = 650
            metadata = await orchestrator.train()
            assert metadata is not None

        assert [e.total_reward for e in capture.episodes] == pytest.approx(
            [0.9, -1.05, -0.5]
        )
        assert [e.length for e in capture.episodes] == [100, 50, 500]
        assert [e.win for e in capture.episodes] == [True, False, False]
        assert [e.episode_id for e in capture.episodes] == [0, 1, 2]
        assert [e.win_by_stomp for e in capture.episodes] == [True, False, False]
        assert [e.loss_by_arrow for e in capture.episodes] == [False, True, False]
        assert not any(e.win_by_arrow or e.loss_by_stomp for e in capture.episodes)
        assert [e.trade for e in capture.episodes] == [False, True, False]
        assert [e.catches for e in capture.episodes] == [0, 1, 0]
        assert [e.shots for e in capture.episodes] == [0, 0, 3]
        assert [e.dashes for e in capture.episodes] == [2, 0, 0]
        assert [e.arrow_pickups for e in capture.episodes] == [0, 0, 2]
        assert [e.item_pickups for e in capture.episodes] == [0, 0, 1]
        progress = [e["metrics"] for e in events if e["type"] == "progress"]
        assert progress[-1]["win_rate"] == pytest.approx(1 / 3)
        assert progress[-1]["draw_rate"] == pytest.approx(1 / 3)
        assert progress[-1]["total_episodes"] == 3
        # The rolling rates are logged at the env step, like evaluations.
        assert [
            (tag, step) for tag, _, step in capture.scalars if "rollout" in tag
        ] == [
            ("rollout/win_rate", 650),
            ("rollout/draw_rate", 650),
        ]
        assert metadata.training_metrics.total_episodes == 3
        # The final evaluation is recorded once, at the step it measured.
        eval_steps = {
            step for tag, _, step in capture.scalars if tag.startswith("eval/")
        }
        assert eval_steps == {650}

    async def test_logs_a_loss_nobody_was_credited_with(self, tmp_path: Path) -> None:
        """#423: a loss with cause other is logged as loss_by_other only."""
        script = [
            ScriptedEpisode(50, "loss", "other"),
            ScriptedEpisode(50, "loss", "arrow"),
        ]
        config = scripted_config(tmp_path, num_envs=1, n_steps=100, total_timesteps=100)
        capture = CapturingMetricsLogger()
        async with TrainingOrchestrator(
            config, scripted_env_factory(script)
        ) as orchestrator:
            orchestrator.metrics_logger = capture  # ty: ignore[invalid-assignment]
            await orchestrator.train()

        assert [e.loss_by_other for e in capture.episodes] == [True, False]
        assert [e.loss_by_arrow for e in capture.episodes] == [False, True]
        assert not any(e.loss_by_stomp for e in capture.episodes)

    async def test_no_episodes_no_fabricated_zeros(self, tmp_path: Path) -> None:
        """AC3.2: no completed episode, no EpisodeMetrics, win rate absent."""
        config = scripted_config(
            tmp_path, num_envs=1, n_steps=256, total_timesteps=256, log_interval=256
        )
        capture = CapturingMetricsLogger()
        events: list[dict[str, Any]] = []
        factory = scripted_env_factory([ScriptedEpisode(10_000, "draw")])
        async with TrainingOrchestrator(config, factory) as orchestrator:
            orchestrator.metrics_logger = capture  # ty: ignore[invalid-assignment]
            orchestrator.register_callback(events.append)
            metadata = await orchestrator.train()
            assert metadata is not None

        assert capture.episodes == []
        progress = [e["metrics"] for e in events if e["type"] == "progress"]
        assert len(progress) == 1
        assert progress[0]["win_rate"] is None
        assert progress[0]["draw_rate"] is None
        assert progress[0]["num_episodes"] == 0
        assert not any(tag.startswith("rollout/") for tag, _, _ in capture.scalars)
        assert metadata.training_metrics.total_episodes == 0

    async def test_emission_frequency(self, tmp_path: Path) -> None:
        """AC3.3: one write per episode, aggregates per log interval, none per step."""
        num_envs, n_steps, updates = 2, 128, 2
        rollout = num_envs * n_steps
        config = scripted_config(
            tmp_path,
            num_envs=num_envs,
            n_steps=n_steps,
            total_timesteps=updates * rollout,
            log_interval=rollout,
        )
        writer = CountingWriter()
        factory = scripted_env_factory([ScriptedEpisode(32, "win")])
        async with TrainingOrchestrator(config, factory) as orchestrator:
            orchestrator.metrics_logger = MetricsLogger(
                log_dir=tmp_path / "metrics", writers=[writer]
            )
            await orchestrator.train()

        episodes = updates * rollout // 32
        assert writer.calls.count("episode") == episodes
        assert writer.calls.count("train") == updates
        intervals = updates
        for tag in ("perf/fps", "rollout/win_rate", "rollout/draw_rate"):
            assert writer.calls.count(tag) == intervals, tag
        # One "eval" record for the final evaluation.
        assert writer.calls.count("eval") == 1
        # Per update: the "train" group, learning rate and total timesteps.
        assert len(writer.calls) == episodes + 3 * updates + 3 * intervals + 1
