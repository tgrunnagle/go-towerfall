"""A small lineup trainer run for tests, on the spec and registry of `lineup_specs`.

Workers step their rooms on `FakeTrainingServer`. Evaluations play scripted episodes
whose outcomes depend on the opponent.
"""

from __future__ import annotations

import functools
from pathlib import Path
from typing import Any

import pytest
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecEnv

from bot.training.lineups.spec import load_spec
from bot.training.lineups.trainer import EvalEnvSpec, LineupRunResult, LineupTrainer
from tests.unit.scripted_episode_env import ScriptedEpisode, ScriptedEpisodeEnv
from tests.unit.training.lineup_fakes import fake_worker_env
from tests.unit.training.lineup_specs import (
    make_registry,
    write_spec,
)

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


class ScriptedEvaluations:
    """An evaluation env factory that keeps what it was asked for.

    Attributes:
        specs: What each evaluation was asked for
        fail: Evaluations left to fail as their environment is built
    """

    def __init__(self, fail: int = 0) -> None:
        self.specs: list[EvalEnvSpec] = []
        self.fail = fail

    def __call__(self, spec: EvalEnvSpec) -> VecEnv:
        self.specs.append(spec)
        if self.fail:
            self.fail -= 1
            raise RuntimeError("evaluation room lost")
        script = VS_RULE_BASED if spec.opponent == "rule_based" else VS_MODEL
        return DummyVecEnv([lambda: ScriptedEpisodeEnv(script)])


def make_trainer(
    tmp_path: Path,
    *,
    spec: Path | None = None,
    evaluations: ScriptedEvaluations | None = None,
    record_dir: Path | None = None,
    fail_worker: int | None = None,
    fail_at_step: int = 1,
    server_url: str | list[str] = "http://fake",
    **options: Any,
) -> LineupTrainer:
    """A trainer on the test registry in tmp_path, with the fake game."""
    registry = tmp_path / "registry"
    if not registry.exists():
        make_registry(registry)
    return LineupTrainer(
        load_spec(spec or write_spec(tmp_path / "spec.yaml")),
        registry_path=registry,
        out_dir=tmp_path / "out",
        server_url=server_url,
        device="cpu",
        worker_env_factory=functools.partial(
            fake_worker_env,
            record_dir=None if record_dir is None else str(record_dir),
            fail_worker=fail_worker,
            fail_at_step=fail_at_step,
        ),
        eval_env_factory=evaluations or ScriptedEvaluations(),
        **options,
    )


class UpdateRecord:
    """The learner as each PPO update ends: steps, entropy, learning rate, weights."""

    def __init__(
        self, timesteps: int, ent_coef: float, lr: float, weights: Any
    ) -> None:
        self.timesteps = timesteps
        self.ent_coef = ent_coef
        self.lr = lr
        self.weights = weights


def record_updates(monkeypatch: pytest.MonkeyPatch) -> list[UpdateRecord]:
    """A list that gets an entry as each PPO update ends."""
    from tests.unit.learner_weights import weights

    records: list[UpdateRecord] = []
    update = PPO.train

    def recording_update(model: PPO) -> None:
        update(model)
        records.append(
            UpdateRecord(
                model.num_timesteps,
                float(model.ent_coef),
                float(model.policy.optimizer.param_groups[0]["lr"]),
                weights(model.policy),
            )
        )

    monkeypatch.setattr(PPO, "train", recording_update)
    return records


def run_trainer(tmp_path: Path, **options: Any) -> LineupRunResult:
    return make_trainer(tmp_path, **options).run()
