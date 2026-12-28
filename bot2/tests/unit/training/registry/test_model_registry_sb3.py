"""Unit tests for storing and loading SB3 models in the model registry."""

import multiprocessing
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Iterator
from multiprocessing.synchronize import Barrier
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import filelock
import numpy as np
import pytest
from gymnasium import spaces
from stable_baselines3 import PPO

from bot.training.registry import (
    LegacyModelError,
    ModelAlreadyExistsError,
    ModelFormat,
    ModelNotFoundError,
    ModelRegistry,
    RegistryIndex,
    StorageBackend,
    TrainingMetrics,
    checkout_commit,
    storage_backend,
)
from bot.training.registry.code_version import read_commit
from tests.unit.fixed_spaces_env import (
    GAME_ACTION_DIMS,
    GAME_OBSERVATION_SIZE,
    FixedSpacesEnv,
)
from tests.unit.multi_choice_env import MultiChoiceTargetEnv
from tests.unit.native_registry_entry import add_native_entry
from tests.unit.recognisable_schedule import RATE as SCHEDULE_RATE
from tests.unit.recognisable_schedule import RecognisableSchedule

LEGACY_REGISTRY = Path(__file__).parent / "fixtures" / "legacy_registry"
"""Registry metadata written by the registry before the `format` field existed."""


@pytest.fixture
def metrics() -> TrainingMetrics:
    return TrainingMetrics(
        total_episodes=10,
        total_timesteps=2048,
        average_reward=1.0,
        average_episode_length=32.0,
        win_rate=0.5,
        average_kills=1.0,
        average_deaths=1.0,
        kills_deaths_ratio=1.0,
    )


@pytest.fixture
def registry() -> Iterator[ModelRegistry]:
    with tempfile.TemporaryDirectory() as tmpdir:
        yield ModelRegistry(Path(tmpdir) / "registry")


def _register_sb3(
    registry: ModelRegistry,
    model: PPO,
    generation: int | None,
    metrics: TrainingMetrics,
) -> str:
    return registry.register_sb3_model(
        model=model,
        generation=generation,
        opponent_model_id=None,
        training_metrics=metrics,
        hyperparameters={"n_steps": model.n_steps},
        training_duration_seconds=1.0,
    )


CONCURRENT_REGISTRATIONS = 8


def _register_in_process(
    registry_path: Path,
    metrics: TrainingMetrics,
    barrier: Barrier,
    creation_delay: float,
) -> None:
    """Open the registry and register, at the same moment as the other processes.

    Writing an empty index takes `creation_delay` here, so that a process which
    creates one without the lock does so over entries already registered.
    """
    write_index = StorageBackend._write_index

    def slow_creation(backend: StorageBackend, index: RegistryIndex) -> None:
        if not index.models:
            time.sleep(creation_delay)
        write_index(backend, index)

    # Patched for good: this is the spawned process's own class.
    StorageBackend._write_index = slow_creation  # ty: ignore[invalid-assignment]
    model = PPO("MlpPolicy", MultiChoiceTargetEnv(), device="cpu")
    barrier.wait(timeout=120)
    _register_sb3(ModelRegistry(registry_path), model, None, metrics)


@pytest.fixture
def fresh_commit() -> Iterator[None]:
    """Let the test read the commit anew, and the tests after it too."""
    checkout_commit.cache_clear()
    yield
    checkout_commit.cache_clear()


class TestCodeCommit:
    """A model says which commit its trainer ran from."""

    COMMIT = "0123456789abcdef0123456789abcdef01234567"

    @pytest.mark.usefixtures("fresh_commit")
    def test_registered_model_carries_the_commit(
        self,
        registry: ModelRegistry,
        metrics: TrainingMetrics,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """AC3.1 of #280: what git says is checked out where the code is."""
        calls: list[tuple[list[str], Path]] = []

        def fake_run(
            argv: list[str], *, cwd: Path, **kwargs: object
        ) -> subprocess.CompletedProcess[str]:
            calls.append((argv[1:], cwd))
            return subprocess.CompletedProcess(argv, 0, stdout=f"{self.COMMIT}\n")

        monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")
        monkeypatch.setattr(subprocess, "run", fake_run)
        model = PPO("MlpPolicy", FixedSpacesEnv(), device="cpu")
        ids = [_register_sb3(registry, model, n, metrics) for n in range(2)]

        assert [registry.get_metadata(i).git_commit for i in ids] == [self.COMMIT] * 2
        assert [m.git_commit for m in registry.list_models()] == [self.COMMIT] * 2
        # Read once, from the code's own directory rather than the caller's.
        [(arguments, directory)] = calls
        assert arguments == ["rev-parse", "--verify", "HEAD"]
        assert directory.name == "registry"
        assert (directory / "code_version.py").is_file()

    @pytest.mark.usefixtures("fresh_commit")
    def test_registers_without_git(
        self,
        registry: ModelRegistry,
        metrics: TrainingMetrics,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """AC3.1 of #280: no git, no commit, and the model is registered."""
        monkeypatch.setattr(shutil, "which", lambda name: None)
        model = PPO("MlpPolicy", FixedSpacesEnv(), device="cpu")
        model_id = _register_sb3(registry, model, 0, metrics)
        assert registry.get_metadata(model_id).git_commit is None

    @pytest.mark.parametrize(
        "error",
        [
            OSError("cannot run"),
            subprocess.CalledProcessError(128, "git"),
            subprocess.TimeoutExpired("git", 10),
        ],
    )
    def test_git_failure_gives_none(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: Exception
    ) -> None:
        def failing_run(*args: object, **kwargs: object) -> None:
            raise error

        monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")
        monkeypatch.setattr(subprocess, "run", failing_run)
        assert read_commit(tmp_path) is None


class TestModelRegistrySb3:
    """The registry stores and loads SB3 models beside native ones."""

    def test_round_trip(
        self, registry: ModelRegistry, metrics: TrainingMetrics
    ) -> None:
        """A registered SB3 PPO loads back with the same predictions and spaces."""
        model = PPO("MlpPolicy", FixedSpacesEnv(), seed=0, device="cpu")
        obs = np.linspace(-1.0, 1.0, GAME_OBSERVATION_SIZE, dtype=np.float32)
        expected, _ = model.predict(obs, deterministic=True)

        model_id = _register_sb3(registry, model, 0, metrics)
        loaded, metadata = registry.get_sb3_model(model_id, device="cpu")
        actual, _ = loaded.predict(obs, deterministic=True)

        np.testing.assert_array_equal(actual, expected)
        assert metadata.model_id == model_id
        assert metadata.format == ModelFormat.SB3
        assert metadata.architecture.action_dims == GAME_ACTION_DIMS
        assert metadata.architecture.action_size == sum(GAME_ACTION_DIMS)
        assert metadata.architecture.observation_size == GAME_OBSERVATION_SIZE
        assert metadata.checkpoint_path == f"models/{model_id}/model.zip"
        assert (registry.registry_path / metadata.checkpoint_path).is_file()
        assert registry.get_metadata(model_id) == metadata

    def test_reading_writes_nothing(
        self,
        registry: ModelRegistry,
        metrics: TrainingMetrics,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The Bot Service's image has its registry on a read-only filesystem."""
        model = PPO("MlpPolicy", FixedSpacesEnv(), device="cpu")
        model_id = _register_sb3(registry, model, 0, metrics)
        empty = ModelRegistry(registry.registry_path / "empty")
        (empty.registry_path / "models").rmdir()

        def refuse(*_: object, **__: object) -> None:
            raise OSError("Read-only file system")

        monkeypatch.setattr(filelock.FileLock, "acquire", refuse)
        monkeypatch.setattr(storage_backend, "replace_text", refuse)

        reopened = ModelRegistry(registry.registry_path)
        assert [m.model_id for m in reopened.list_models()] == [model_id]
        reopened.get_sb3_model(model_id, device="cpu")
        assert ModelRegistry(empty.registry_path).list_models() == []
        assert not (empty.registry_path / "models").exists()

    def test_legacy_metadata_is_native(self) -> None:
        """A registry written before the format field lists its entries as native."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "registry"
            shutil.copytree(LEGACY_REGISTRY, path)
            # Listing reads each model's metadata file, not the old index's copy
            metadata_text = "".join(
                file.read_text(encoding="utf-8")
                for file in sorted(path.glob("models/*/metadata.json"))
            )
            assert metadata_text
            assert '"format"' not in metadata_text
            assert '"action_dims"' not in metadata_text

            registry = ModelRegistry(path)
            listed = registry.list_models()
            assert [m.model_id for m in listed] == ["ppo_gen_000", "ppo_gen_001"]
            assert all(m.format == ModelFormat.NATIVE for m in listed)
            assert all(m.architecture.action_dims is None for m in listed)
            # Metadata written before the evaluations list loads with none.
            assert '"evaluations"' not in metadata_text
            assert all(m.evaluations == [] for m in listed)
            assert registry.get_metadata("ppo_gen_000").evaluations == []

    def test_sb3_loader_refuses_native(
        self, registry: ModelRegistry, metrics: TrainingMetrics
    ) -> None:
        """Loading a native entry says it predates the SB3 format."""
        native_id = add_native_entry(registry, 0, metrics)

        with pytest.raises(LegacyModelError) as native_as_sb3:
            registry.get_sb3_model(native_id)
        assert native_id in str(native_as_sb3.value)
        assert "predates the SB3 format" in str(native_as_sb3.value)

    def test_generations_shared_across_formats(
        self, registry: ModelRegistry, metrics: TrainingMetrics
    ) -> None:
        """Native and SB3 models share generation numbering and ID collisions."""
        native_id = add_native_entry(registry, registry.get_next_generation(), metrics)
        sb3_model = PPO("MlpPolicy", MultiChoiceTargetEnv(), device="cpu")
        sb3_id = _register_sb3(
            registry, sb3_model, registry.get_next_generation(), metrics
        )

        listed = registry.list_models()
        assert [(m.model_id, m.generation, m.format) for m in listed] == [
            (native_id, 0, ModelFormat.NATIVE),
            (sb3_id, 1, ModelFormat.SB3),
        ]
        assert registry.get_next_generation() == 2

        with pytest.raises(ModelAlreadyExistsError):
            _register_sb3(registry, sb3_model, 0, metrics)
        with pytest.raises(ModelAlreadyExistsError):
            _register_sb3(registry, sb3_model, 1, metrics)

    def test_loaded_model_continues_training(
        self, registry: ModelRegistry, metrics: TrainingMetrics
    ) -> None:
        """A loaded SB3 model given an env keeps training from its step count."""
        model = PPO("MlpPolicy", FixedSpacesEnv(), seed=0, device="cpu")
        model.learn(total_timesteps=2048)
        assert model.num_timesteps == 2048

        model_id = _register_sb3(registry, model, 0, metrics)
        loaded, _ = registry.get_sb3_model(model_id, env=FixedSpacesEnv(), device="cpu")
        loaded.learn(total_timesteps=2048, reset_num_timesteps=False)

        assert loaded.num_timesteps == 4096

    def test_model_loaded_to_play_needs_no_schedule_code(
        self,
        registry: ModelRegistry,
        metrics: TrainingMetrics,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A model loaded without an env loads when the module of its pickled
        learning-rate schedule cannot be imported, and its schedules are replaced
        by a rate of 0; given an env, it keeps its own schedule to train on."""
        model = PPO(
            "MlpPolicy",
            FixedSpacesEnv(),
            learning_rate=RecognisableSchedule(),
            seed=0,
            device="cpu",
        )
        model_id = _register_sb3(registry, model, 0, metrics)

        trainable, _ = registry.get_sb3_model(
            model_id, env=FixedSpacesEnv(), device="cpu"
        )
        assert isinstance(trainable.learning_rate, RecognisableSchedule)
        assert trainable.lr_schedule(1.0) == SCHEDULE_RATE

        monkeypatch.setitem(sys.modules, RecognisableSchedule.__module__, None)
        playing, _ = registry.get_sb3_model(model_id, device="cpu")
        assert playing.learning_rate == 0.0
        assert playing.lr_schedule(1.0) == 0.0

    def test_discrete_action_space_is_one_dim(
        self, registry: ModelRegistry, metrics: TrainingMetrics
    ) -> None:
        """A Discrete action space is recorded as a single action component."""
        model = PPO("MlpPolicy", "CartPole-v1", device="cpu")

        model_id = _register_sb3(registry, model, 0, metrics)
        architecture = registry.get_metadata(model_id).architecture

        assert architecture.action_dims == [2]
        assert architecture.action_size == 2
        assert architecture.observation_size == 4

    def test_unsupported_action_space_raises(
        self, registry: ModelRegistry, metrics: TrainingMetrics
    ) -> None:
        """A PPO whose action space has no discrete dims is refused, not stored."""
        model = PPO("MlpPolicy", "Pendulum-v1", device="cpu")

        with pytest.raises(ValueError, match="action space"):
            _register_sb3(registry, model, 0, metrics)
        assert registry.list_models() == []
        assert registry.get_next_generation() == 0

    @pytest.mark.parametrize(
        ("observation_space", "action_space", "message"),
        [
            pytest.param(
                spaces.Dict({"x": spaces.Box(0.0, 1.0, shape=(4,))}),
                spaces.MultiDiscrete([3, 2]),
                "observation space",
                id="dict-observation",
            ),
            pytest.param(
                spaces.Box(0.0, 1.0, shape=(4,)),
                spaces.MultiDiscrete(np.array([[3, 2], [2, 2]])),
                "multi-dimensional MultiDiscrete",
                id="2d-multi-discrete",
            ),
        ],
    )
    def test_unsupported_spaces_raise(
        self,
        registry: ModelRegistry,
        metrics: TrainingMetrics,
        observation_space: spaces.Space,
        action_space: spaces.Space,
        message: str,
    ) -> None:
        """Spaces the metadata cannot describe are refused before any write."""
        saved: list[Path] = []
        model = SimpleNamespace(
            observation_space=observation_space,
            action_space=action_space,
            n_steps=2048,
            save=saved.append,
        )

        with pytest.raises(ValueError, match=message):
            _register_sb3(registry, cast(PPO, model), 0, metrics)
        assert saved == []
        assert registry.list_models() == []
        assert not registry._backend.get_model_dir("ppo_gen_000").exists()

    def test_failed_write_leaves_generation_free(
        self,
        registry: ModelRegistry,
        metrics: TrainingMetrics,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A registration that fails after the archive is written cleans up."""
        model = PPO("MlpPolicy", MultiChoiceTargetEnv(), device="cpu")
        archive = registry._backend.get_sb3_checkpoint_path("ppo_gen_000")

        def fail_after_archive(_metadata: object) -> None:
            assert archive.is_file()
            raise OSError("disk full")

        with monkeypatch.context() as patch:
            patch.setattr(registry._backend, "save_metadata", fail_after_archive)
            with pytest.raises(OSError, match="disk full"):
                _register_sb3(registry, model, 0, metrics)

        assert not archive.parent.exists()
        assert registry.list_models() == []

        model_id = _register_sb3(registry, model, 0, metrics)
        assert registry.get_metadata(model_id).format == ModelFormat.SB3

    def test_get_sb3_model_unknown_id(self, registry: ModelRegistry) -> None:
        """An unknown ID raises ModelNotFoundError, not a format error."""
        with pytest.raises(ModelNotFoundError, match="ppo_gen_042"):
            registry.get_sb3_model("ppo_gen_042")

    def test_concurrent_registrations_get_distinct_generations(
        self, registry: ModelRegistry, metrics: TrainingMetrics
    ) -> None:
        """AC2.1 of #307: eight registrations at once, each through a registry of its own."""
        barrier = threading.Barrier(CONCURRENT_REGISTRATIONS)
        registered: list[str] = []
        errors: list[Exception] = []

        def register() -> None:
            own = ModelRegistry(registry.registry_path)
            model = PPO("MlpPolicy", MultiChoiceTargetEnv(), device="cpu")
            next_generation = own._backend.get_next_generation

            def slow_choice() -> int:
                # The race is between choosing a number and using it: give every
                # thread time to choose before any has registered.
                number = next_generation()
                time.sleep(0.2)
                return number

            vars(own._backend)["get_next_generation"] = slow_choice
            try:
                barrier.wait(timeout=60)
                registered.append(_register_sb3(own, model, None, metrics))
            except Exception as e:
                errors.append(e)

        threads = [
            threading.Thread(target=register) for _ in range(CONCURRENT_REGISTRATIONS)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=120)

        assert errors == []
        listed = registry.list_models()
        assert [m.generation for m in listed] == list(range(CONCURRENT_REGISTRATIONS))
        assert sorted(registered) == [m.model_id for m in listed]

    def test_failed_index_write_keeps_the_previous_index(
        self,
        registry: ModelRegistry,
        metrics: TrainingMetrics,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The index is replaced whole, so a write that fails partway does not
        corrupt it."""
        model = PPO("MlpPolicy", MultiChoiceTargetEnv(), device="cpu")
        first = _register_sb3(registry, model, None, metrics)

        real_write_text = Path.write_text
        failed = []

        def half_write_of_the_index(path: Path, text: str, **kwargs: Any) -> int:
            if not path.name.startswith(".index.yaml."):
                return real_write_text(path, text, **kwargs)
            failed.append(path)
            path.write_bytes(text[: len(text) // 2].encode())
            raise OSError("disk full")

        with monkeypatch.context() as patch:
            patch.setattr(Path, "write_text", half_write_of_the_index)
            with pytest.raises(OSError, match="disk full"):
                _register_sb3(registry, model, None, metrics)

        assert failed, "the index was never written"

        assert [m.model_id for m in registry.list_models()] == [first]
        second = _register_sb3(registry, model, None, metrics)
        assert [m.model_id for m in registry.list_models()] == [first, second]

    def test_failed_write_frees_the_generation(
        self,
        registry: ModelRegistry,
        metrics: TrainingMetrics,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """AC2.3 of #307: an archive write that fails leaves nothing behind."""
        model = PPO("MlpPolicy", MultiChoiceTargetEnv(), device="cpu")

        def fail_midway(path: Path) -> None:
            path.write_bytes(b"half an archive")
            raise OSError("disk full")

        with monkeypatch.context() as patch:
            patch.setattr(model, "save", fail_midway)
            with pytest.raises(OSError, match="disk full"):
                _register_sb3(registry, model, None, metrics)

        assert registry.list_models() == []
        assert not registry._backend.get_model_dir("ppo_gen_000").exists()
        model_id = _register_sb3(registry, model, None, metrics)
        assert registry.get_metadata(model_id).generation == 0

    def test_leftover_directory_is_skipped(
        self, registry: ModelRegistry, metrics: TrainingMetrics
    ) -> None:
        """AC2.4 of #307: a trainer killed between writing the archive and the index."""
        model = PPO("MlpPolicy", MultiChoiceTargetEnv(), device="cpu")
        _register_sb3(registry, model, None, metrics)
        leftover = registry._backend.get_sb3_checkpoint_path("ppo_gen_001")
        leftover.parent.mkdir()
        model.save(leftover)

        model_id = _register_sb3(registry, model, None, metrics)

        assert model_id == "ppo_gen_002"
        assert [m.model_id for m in registry.list_models()] == [
            "ppo_gen_000",
            "ppo_gen_002",
        ]
        assert registry.get_next_generation() == 3

    def test_concurrent_creation_keeps_entries(
        self, tmp_path: Path, metrics: TrainingMetrics
    ) -> None:
        """AC2.5 of #307: eight processes open one new registry and register at once."""
        registry_path = tmp_path / "registry"
        context = multiprocessing.get_context("spawn")
        barrier = context.Barrier(CONCURRENT_REGISTRATIONS)
        processes = [
            context.Process(
                target=_register_in_process,
                args=(registry_path, metrics, barrier, 0.2 * number),
            )
            for number in range(CONCURRENT_REGISTRATIONS)
        ]
        for process in processes:
            process.start()
        try:
            for process in processes:
                process.join(timeout=180)
            assert [p.exitcode for p in processes] == [0] * CONCURRENT_REGISTRATIONS
        finally:
            for process in processes:
                if process.is_alive():
                    process.terminate()

        listed = ModelRegistry(registry_path).list_models()
        assert [m.generation for m in listed] == list(range(CONCURRENT_REGISTRATIONS))


class TestRegisterCopy:
    """A champion's promotion: a copy registered as the next generation (#427)."""

    def test_copy_is_the_next_generation(self, tmp_path: Path) -> None:
        from tests.unit.registry_models import add_sb3_model

        source = ModelRegistry(tmp_path / "scratch")
        add_sb3_model(source)
        snapshot = add_sb3_model(source, total_timesteps=500, decision_ticks=12)
        target = ModelRegistry(tmp_path / "champions")
        add_sb3_model(target)

        copy_id = target.register_copy(
            source, snapshot, notes="promoted", difficulty="medium", champion=0
        )
        assert copy_id == "ppo_gen_001"
        original = source.get_metadata(snapshot)
        copy = target.get_metadata(copy_id)
        assert (copy.generation, copy.difficulty, copy.champion, copy.notes) == (
            1,
            "medium",
            0,
            "promoted",
        )
        assert copy.checkpoint_path == "models/ppo_gen_001/model.zip"
        assert copy.decision_ticks == 12
        assert copy.training_metrics == original.training_metrics
        assert copy.created_at >= original.created_at
        assert (target.registry_path / copy.checkpoint_path).read_bytes() == (
            source.registry_path / original.checkpoint_path
        ).read_bytes()
        target.get_sb3_model(copy_id, device="cpu")
        # The source keeps its model as it was.
        assert source.get_metadata(snapshot) == original

    def test_bad_copy_frees_the_generation(self, tmp_path: Path) -> None:
        from tests.unit.registry_models import add_sb3_model

        source = ModelRegistry(tmp_path / "scratch")
        snapshot = add_sb3_model(source)
        target = ModelRegistry(tmp_path / "champions")
        with pytest.raises(ValueError, match="difficulty"):
            target.register_copy(
                source,
                snapshot,
                notes=None,
                difficulty=cast(Any, "brutal"),
                champion=0,
            )
        with pytest.raises(ModelNotFoundError):
            target.register_copy(source, "ppo_gen_009", notes=None)
        assert target.list_models() == []
        assert target.get_next_generation() == 0
