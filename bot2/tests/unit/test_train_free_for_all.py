"""Unit tests for scripts/train_free_for_all.py, which made ppo_gen_002 and ppo_gen_003.

Tests cover:
- The numpy copy of a policy: its logits, and the distribution it samples
- Who plays each seat
- A worker on the stubs that replace torch, and closing workers after one failed
- Checkpoints, which leave the learning-rate schedule out
- The phases' rooms and rewards, against what the metadata of the models they made
  recorded
- The arguments that are refused

The models the phases started from and made were removed in #422, when the
observation changed; the tests use untrained models of the current spaces.
"""

import importlib.util
import json
import multiprocessing
import os
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import numpy as np
import pytest
import torch
import torch.nn as nn
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from bot.controls import CONTROL_DIMS
from bot.gym.opponents import VariedRuleBasedOpponent
from bot.observation.egocentric import EgocentricObservationBuilder
from tests.unit.fixed_spaces_env import FixedSpacesEnv

_BOT2 = Path(__file__).resolve().parents[2]
_SCRIPT = _BOT2 / "scripts" / "train_free_for_all.py"
_spec = importlib.util.spec_from_file_location("train_free_for_all", _SCRIPT)
assert _spec is not None and _spec.loader is not None
script = importlib.util.module_from_spec(_spec)
# Its dataclass looks its own module up.
sys.modules[_spec.name] = script
# It limits the threads of the process's BLAS, which is not for the other tests.
with mock.patch.dict(os.environ):
    _spec.loader.exec_module(script)


PHASE_1_START = 28_767_360
"""The steps of ppo_gen_001, where phase 1 started."""
PHASE_3_START = 59_540_032
"""The steps of ppo_gen_002, where phase 3 started."""


def untrained_model(seed: int = 0, num_timesteps: int = 0) -> PPO:
    """A model of the current spaces and of the shape of ppo_gen_001."""
    model = PPO(
        "MlpPolicy",
        FixedSpacesEnv(),
        seed=seed,
        device="cpu",
        n_steps=8,
        batch_size=8,
        policy_kwargs={"net_arch": [256, 128], "activation_fn": nn.Tanh},
    )
    model.num_timesteps = num_timesteps
    return model


@pytest.fixture(scope="module")
def model() -> PPO:
    return untrained_model()


@pytest.fixture(scope="module")
def registry(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A registry directory holding the frozen models, each at its steps."""
    path = tmp_path_factory.mktemp("registry")
    steps = {
        script.GEN_0: 1_000,
        script.GEN_1: PHASE_1_START,
        script.GEN_2: PHASE_3_START,
    }
    for seed, name in enumerate(script.FROZEN):
        directory = path / "models" / name
        directory.mkdir(parents=True)
        untrained_model(seed, steps[name]).save(directory / "model.zip")
    return path


@pytest.fixture
def observations() -> np.ndarray:
    shape = EgocentricObservationBuilder().observation_space().shape
    assert shape is not None
    rng = np.random.default_rng(0)
    return rng.uniform(-1, 1, (8, *shape)).astype(np.float32)


class TestNumpyPolicy:
    def test_matches_the_model(
        self, tmp_path: Path, model: PPO, observations: np.ndarray
    ) -> None:
        path = tmp_path / "policy.npz"
        script.export_policy(model, path)
        policy = script.NumpyPolicy(path, CONTROL_DIMS, seed=0)

        with torch.no_grad():
            distribution = model.policy.get_distribution(torch.as_tensor(observations))
        expected = [
            part.probs.numpy()  # ty: ignore[missing-attribute]
            for part in distribution.distribution  # ty: ignore[not-iterable]
        ]
        logits = np.split(
            policy.logits(observations), np.cumsum(CONTROL_DIMS)[:-1], axis=1
        )
        for part, probabilities in zip(logits, expected, strict=True):
            ours = np.exp(part) / np.exp(part).sum(axis=1, keepdims=True)
            np.testing.assert_allclose(ours, probabilities, atol=1e-4)

        # The same observation many times: the samples follow the distribution.
        samples, _ = policy.predict(np.repeat(observations[:1], 20_000, axis=0))
        for component, probabilities in enumerate(expected):
            counts = np.bincount(
                samples[:, component], minlength=CONTROL_DIMS[component]
            )
            np.testing.assert_allclose(counts / 20_000, probabilities[0], atol=0.02)

        greedy, _ = policy.predict(observations, deterministic=True)
        np.testing.assert_array_equal(
            greedy, model.predict(observations, deterministic=True)[0]
        )


class TestSeats:
    def test_seat_draws_each_of_its_players(self, tmp_path: Path) -> None:
        opponent = script.make_seat(script.MIXED, 0, 1, tmp_path)
        drawn = {opponent._choose_model(0, episode) for episode in range(50)}
        assert drawn == {script.GEN_0, script.GEN_1, None}
        assert isinstance(opponent._rule_based, VariedRuleBasedOpponent)

    def test_seat_with_both_rule_based_bots_is_refused(self, tmp_path: Path) -> None:
        seat = (script.RULE_BASED, script.RULE_BASED_VARIED)
        with pytest.raises(ValueError, match="only one"):
            script.make_seat(seat, 0, 1, tmp_path)


class TestCheckpoints:
    def test_checkpoint_leaves_the_schedule_out(
        self, tmp_path: Path, registry: Path
    ) -> None:
        """A closure would pickle local source paths; the live model keeps it."""
        path = registry / "models" / script.GEN_1 / "model.zip"
        model = PPO.load(path, device="cpu")

        def schedule(progress_remaining: float) -> float:
            return 1e-4 * progress_remaining

        model.learning_rate = model.lr_schedule = schedule
        checkpoint = tmp_path / "checkpoint.zip"
        script.save_checkpoint(model, checkpoint)

        with zipfile.ZipFile(checkpoint) as archive:
            data = json.loads(archive.read("data"))
        assert not set(script.SCHEDULE_ATTRIBUTES) & set(data)
        assert model.learning_rate is schedule
        loaded = PPO.load(checkpoint, device="cpu")
        assert loaded.lr_schedule(1.0) == pytest.approx(3e-4)
        assert loaded.num_timesteps == model.num_timesteps

    @pytest.mark.parametrize("source", ["checkpoint", "registry"])
    def test_training_on_uses_the_run_schedule(
        self, tmp_path: Path, registry: Path, source: str
    ) -> None:
        """Also from a checkpoint of this script's, which holds no schedule."""
        path = registry / "models" / script.GEN_1 / "model.zip"
        if source == "checkpoint":
            checkpoint = tmp_path / "checkpoint.zip"
            script.save_checkpoint(PPO.load(path, device="cpu"), checkpoint)
            path = checkpoint

        def schedule(progress_remaining: float) -> float:
            return 1e-3 * progress_remaining

        env = DummyVecEnv([FixedSpacesEnv, FixedSpacesEnv])
        model = script.load_learner(path, env, "cpu", schedule, seed=0)

        assert model.lr_schedule(0.5) == pytest.approx(5e-4)
        assert model.n_envs == 2
        assert model.n_steps == script.N_STEPS


HYPERPARAMETERS: dict[str, dict[str, Any]] = {
    "ppo_gen_002": {
        "num_envs": 224,
        "n_steps": 128,
        "batch_size": 4096,
        "free_for_all_reward": {"kill_reward": 0.3, "win_reward": 1.0},
    },
    "ppo_gen_003": {
        "num_envs": 256,
        "n_steps": 128,
        "batch_size": 4096,
        "free_for_all_reward": {"kill_reward": 0.3, "win_reward": 1.0},
    },
}
"""What the metadata of the models the phases made recorded, before #422 removed
them."""

MADE_BY_PHASE = {1: "ppo_gen_002", 2: "ppo_gen_002", 3: "ppo_gen_003"}
"""The model each phase made."""


class TestPhases:
    def test_every_phase_made_a_model(self) -> None:
        assert set(script.PHASES) == set(MADE_BY_PHASE)

    def test_lineups_name_only_players_the_workers_can_load(self) -> None:
        """`train` exports only the FROZEN models, so another would fail late."""
        known = {
            *script.FROZEN,
            script.SELF,
            script.RULE_BASED,
            script.RULE_BASED_VARIED,
        }
        named = {
            name
            for phase in script.PHASES.values()
            for lineup in phase.lineups
            for seat in lineup
            for name in seat
        }
        assert named <= known

    @pytest.mark.parametrize("number", script.PHASES)
    def test_phase_has_the_rooms_of_its_model(self, number: int) -> None:
        lineups = script.PHASES[number].lineups
        rooms = len(lineups) * script.ROOMS_PER_WORKER
        assert rooms == HYPERPARAMETERS[MADE_BY_PHASE[number]]["num_envs"]
        assert {len(lineup) for lineup in lineups} == {1, 2}

    @pytest.mark.parametrize("model_id", sorted(set(MADE_BY_PHASE.values())))
    def test_settings_are_those_of_the_models(self, model_id: str) -> None:
        hyperparameters = HYPERPARAMETERS[model_id]
        assert script.N_STEPS == hyperparameters["n_steps"]
        assert script.BATCH_SIZE == hyperparameters["batch_size"]
        rewards = hyperparameters["free_for_all_reward"]
        assert script.FREE_FOR_ALL_KILL_REWARD == rewards["kill_reward"]
        assert script.FREE_FOR_ALL_WIN_REWARD == rewards["win_reward"]


# Runs a worker on a fake server in a fresh process, since the stubs stay for good.
_WORKER_PROGRAM = """
import functools, importlib.util, sys
from pathlib import Path

spec = importlib.util.spec_from_file_location("train_free_for_all", sys.argv[1])
script = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = script
spec.loader.exec_module(script)
script.stub_torch()

import numpy as np
import torch
from unittest.mock import MagicMock
import bot.gym
from tests.unit.fake_training_server import FakeTrainingServer

assert isinstance(torch, MagicMock)
server = FakeTrainingServer()
bot.gym.SteppedVecEnv = functools.partial(
    bot.gym.SteppedVecEnv, transport=server.transport
)


class Connection:
    commands = [("reset", None), *[("step", np.zeros((2, 6), int))] * 3, ("close", None)]
    sent = []

    def recv(self):
        return self.commands.pop(0)

    def send(self, result):
        if isinstance(result, Exception):
            raise result
        self.sent.append(result)


lineup = ((script.GEN_1,), (script.RULE_BASED_VARIED,))
script.worker(Connection(), "http://fake", 2, 0, lineup, Path(sys.argv[2]))
first, *steps = Connection.sent
assert first.shape[0] == 2 and len(steps) == 3
for observations, rewards, dones, infos in steps:
    assert observations.shape == first.shape
    assert len(rewards) == len(dones) == len(infos) == 2
assert [len(room.kills) for room in server.rooms] == [3, 3]
assert all(room.closed for room in server.rooms)
print("worker ok")
"""


class _ThreadContext:
    """A multiprocessing context whose processes are threads, with real pipes."""

    def __init__(self) -> None:
        self.threads: list[threading.Thread] = []

    def Pipe(self) -> tuple[Any, Any]:
        ours, theirs = multiprocessing.Pipe()
        # The parent closes its copy of the worker's end; a thread shares it.
        shared = SimpleNamespace(
            send=theirs.send,
            recv=theirs.recv,
            close=lambda: None,
            exit=theirs.close,
        )
        return ours, shared

    def Process(self, **kwargs: Any) -> threading.Thread:
        self.threads.append(threading.Thread(**kwargs))
        return self.threads[-1]


class TestWorkers:
    def test_worker_steps_its_rooms_without_torch(
        self, tmp_path: Path, model: PPO
    ) -> None:
        script.export_policy(model, tmp_path / f"{script.GEN_1}.npz")
        result = subprocess.run(  # noqa: S603  argv is fixed, no shell
            [sys.executable, "-c", _WORKER_PROGRAM, str(_SCRIPT), str(tmp_path)],
            cwd=_BOT2,
            env={**os.environ, "PYTHONPATH": os.pathsep.join(["src", "."])},
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert result.returncode == 0, result.stderr
        assert "worker ok" in result.stdout

    def test_close_after_a_failed_worker_lets_the_others_finish(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A worker whose result no one read is blocked until close reads it."""
        closed: list[int] = []

        def fake_worker(
            connection: Any, url: str, num_envs: int, seed: int, *rest: Any
        ) -> None:
            connection.recv()
            if seed == 0:
                connection.send(RuntimeError("worker 0 failed"))
            else:
                # Larger than any pipe's buffer.
                connection.send(np.zeros(4_000_000))
                assert connection.recv()[0] == "close"
                closed.append(seed)
            connection.exit()

        context = _ThreadContext()
        monkeypatch.setattr(script, "worker", fake_worker)
        monkeypatch.setattr(
            script, "multiprocessing", SimpleNamespace(get_context=lambda _: context)
        )
        env = script.make_worker_env("", [script.ONE_GEN_1] * 3, 1, 0, tmp_path)
        with pytest.raises(RuntimeError, match="worker 0 failed"):
            env.reset()

        started = time.monotonic()
        env.close()
        assert time.monotonic() - started < script.CLOSE_TIMEOUT_SEC / 2
        assert sorted(closed) == [1, 2]
        assert not any(thread.is_alive() for thread in context.threads)


class TestArguments:
    @pytest.mark.parametrize(
        ("arguments", "message"),
        [
            (["--phase", "2"], "phase 2 needs --init"),
            (["--phase", "1", "--rooms", "0"], "--rooms must be at least 1"),
        ],
    )
    def test_bad_arguments_are_refused(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        arguments: list[str],
        message: str,
    ) -> None:
        argv = [
            "train",
            "--url",
            "http://fake",
            "--registry",
            str(tmp_path),
            "--out",
            str(tmp_path),
            *arguments,
        ]
        monkeypatch.setattr(sys, "argv", argv)
        with pytest.raises(SystemExit):
            script.main()
        assert message in capsys.readouterr().err

    def test_registry_is_required(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """bot2/pretrained/ is gone, so no registry is assumed."""
        argv = ["train", "--url", "http://fake", "--out", str(tmp_path)]
        monkeypatch.setattr(sys, "argv", [*argv, "--phase", "1"])
        with pytest.raises(SystemExit):
            script.main()
        assert "--registry" in capsys.readouterr().err

    @pytest.mark.parametrize("stop_at", [0, PHASE_1_START, 70_000_001])
    def test_stop_outside_the_phase_is_refused(
        self,
        tmp_path: Path,
        registry: Path,
        monkeypatch: pytest.MonkeyPatch,
        stop_at: int,
    ) -> None:
        """Phase 1 starts at ppo_gen_001's 28,767,360 steps and plans 70M."""
        argv = ["train", "--url", "http://fake", "--registry", str(registry)]
        monkeypatch.setattr(
            sys,
            "argv",
            [*argv, "--out", str(tmp_path), "--phase", "1", "--stop-at", str(stop_at)],
        )
        with pytest.raises(ValueError, match=f"got {stop_at:,}"):
            script.main()

    @pytest.mark.parametrize(
        ("number", "model_id"), [(1, "ppo_gen_001"), (3, "ppo_gen_002")]
    )
    def test_phase_starts_from_its_model_by_default(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        number: int,
        model_id: str,
    ) -> None:
        calls: list[dict[str, Any]] = []

        def recording_train(**kwargs: Any) -> Path:
            calls.append(kwargs)
            return tmp_path / "last.zip"

        registry = tmp_path / "registry"
        argv = ["train", "--url", "http://fake", "--registry", str(registry)]
        monkeypatch.setattr(
            sys, "argv", [*argv, "--out", str(tmp_path), "--phase", str(number)]
        )
        monkeypatch.setattr(script, "train", recording_train)
        script.main()
        [call] = calls
        assert call["registry"] == registry
        assert call["init"] == registry / "models" / model_id / "model.zip"
        assert call["stop_at"] == script.PHASES[number].stop_at
