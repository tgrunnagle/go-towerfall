"""Fake challenger runs for the champion pipeline's tests, in this process or a child.

Each fake run registers scripted snapshots in its scratch registry, writes their
gate reports and checkpoints, and passes, spends its budget, stops or is killed as
its plan says. Runs in different processes meet at files: a run can write a file
when it is ready to end and wait for others before it does, and a child process
can hold each promotion's `register_copy` until the other difficulty's is ready
too, so pipelines of different difficulties overlap at a known point without
sleeps. Each child is a fresh interpreter that imports torch and SB3, a few
seconds each.
"""

import json
import multiprocessing
import sys
import time
from collections.abc import Collection
from dataclasses import dataclass, field
from multiprocessing.context import SpawnProcess
from pathlib import Path
from typing import Any

from stable_baselines3 import PPO

from bot.training.champion_pipeline import (
    ChallengerRun,
    ChampionPipeline,
    PipelineConfig,
)
from bot.training.lineups.trainer import GATES_DIR, LineupRunResult
from bot.training.registry import ModelMetadata, ModelRegistry, TrainingMetrics
from tests.unit.fixed_spaces_env import FixedSpacesEnv

SNAPSHOT_STEPS = 100
"""The steps between a fake run's snapshots."""

WAIT_SECONDS = 120.0
"""How long a fake run, or a test, waits for a file before it gives up."""

_MODEL: PPO | None = None


def _model() -> PPO:
    """One small PPO model, which every fake snapshot saves."""
    global _MODEL
    if _MODEL is None:
        _MODEL = PPO(
            "MlpPolicy",
            FixedSpacesEnv(),
            device="cpu",
            n_steps=8,
            batch_size=8,
            policy_kwargs={"net_arch": [16]},
        )
    return _MODEL


def wait_for_file(path: Path, timeout: float = WAIT_SECONDS) -> None:
    """Return once `path` exists.

    Raises:
        TimeoutError: If it does not within `timeout` seconds
    """
    deadline = time.monotonic() + timeout
    while not path.exists():
        if time.monotonic() > deadline:
            raise TimeoutError(f"{path} did not appear within {timeout:.0f} s")
        time.sleep(0.02)


@dataclass
class Plan:
    """What a fake run does: a snapshot for each entry of `snapshots`, passing
    where it is True, then `end` if none passed: "budget" (returns having spent
    it), "stop" (a STOP file), "interrupt" (Ctrl+C), "kill" (raises after a
    checkpoint) or "stop_file" (waits for its stop file, then stops).

    Before it returns, it writes `signal` if one is given, then waits until every
    file of `wait_for` exists.
    """

    snapshots: list[bool] = field(default_factory=lambda: [False, True])
    end: str = "budget"
    signal: Path | None = None
    wait_for: tuple[Path, ...] = ()


class Killed(BaseException):
    """A kill of the pipeline's process, at a chosen point."""


class FakeTrainers:
    """A trainer factory of fake runs, following a plan per (difficulty, champion).

    Attributes:
        runs: Every run it was asked for, in order
        registered_at_start: The model IDs in each run's scratch registry when it
            was asked for
    """

    def __init__(self, plans: dict[tuple[str, int], Plan] | None = None) -> None:
        self.plans = plans or {}
        self.runs: list[ChallengerRun] = []
        self.registered_at_start: list[list[str]] = []

    def __call__(self, run: ChallengerRun) -> "FakeTrainer":
        self.runs.append(run)
        self.registered_at_start.append(
            [m.model_id for m in ModelRegistry(run.registry_path).list_models()]
        )
        return FakeTrainer(run, self.plans.get((run.difficulty, run.champion), Plan()))


class FakeTrainer:
    def __init__(self, run: ChallengerRun, plan: Plan) -> None:
        self.run_ = run
        self.plan = plan

    def run(self) -> LineupRunResult:
        run, spec = self.run_, self.run_.spec_file.spec
        registry = ModelRegistry(run.registry_path)
        start = (
            0
            if spec.init_model_id is None
            else registry.get_metadata(
                spec.init_model_id
            ).training_metrics.total_timesteps
        )
        result = LineupRunResult()
        steps = start
        if run.resume is not None:
            steps = int(run.resume.stem.removeprefix("checkpoint_"))
        for passes in self.plan.snapshots:
            steps += SNAPSHOT_STEPS
            metadata = self._snapshot(registry, steps, passes)
            result.snapshots.append(metadata)
            if passes:
                result.passed = metadata
                result.checkpoint = self._checkpoint(steps)
                self._meet()
                return result
        steps += SNAPSHOT_STEPS
        result.checkpoint = self._checkpoint(steps)
        self._meet()
        if self.plan.end == "stop":
            result.stopped = True
        elif self.plan.end == "stop_file":
            wait_for_file(run.stop_file)
            result.stopped = True
        elif self.plan.end == "interrupt":
            result.interrupted = True
        elif self.plan.end == "kill":
            raise Killed
        return result

    def _meet(self) -> None:
        if self.plan.signal is not None:
            self.plan.signal.write_text("", encoding="utf-8")
        for path in self.plan.wait_for:
            wait_for_file(path)

    def _snapshot(
        self, registry: ModelRegistry, steps: int, passes: bool
    ) -> ModelMetadata:
        run, spec = self.run_, self.run_.spec_file.spec
        network = (
            registry.get_metadata(spec.init_model_id).hyperparameters.get("network")
            if spec.network is None and spec.init_model_id is not None
            else spec.network and spec.network.model_dump(mode="json")
        )
        model_id = registry.register_sb3_model(
            model=_model(),
            opponent_model_id=spec.init_model_id,
            training_metrics=TrainingMetrics(
                total_episodes=1,
                total_timesteps=steps,
                average_reward=0.0,
                average_episode_length=1.0,
                win_rate=1.0 if passes else 0.0,
                average_kills=0.0,
                average_deaths=0.0,
                kills_deaths_ratio=0.0,
            ),
            hyperparameters={
                "lineup_spec": {"name": run.spec_file.name},
                # As a real run records its learner's, though every fake saves _model
                "network": network,
            },
            training_duration_seconds=1.0,
            notes=spec.notes,
            decision_ticks=spec.decision_ticks,
            recipe=spec.recipe,
        )
        report = run.directory / GATES_DIR / f"{model_id}.json"
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(
            json.dumps(
                {
                    "model_id": model_id,
                    "previous": spec.gate.previous if spec.gate else [],
                    "result": "pass" if passes else "fail",
                }
            ),
            encoding="utf-8",
        )
        return registry.get_metadata(model_id)

    def _checkpoint(self, steps: int) -> Path:
        path = self.run_.directory / f"checkpoint_{steps}.zip"
        path.write_bytes(b"checkpoint")
        return path


def _meet_at_register_copy(meet: Path, difficulty: str, peer: str) -> None:
    """Hold each `register_copy` of this process until the peer difficulty's
    call for the same champion number has started too.

    Each call writes `<meet>/<difficulty>-promote-<k>`, then waits for
    `<meet>/<peer>-promote-<k>` before registering, so the two processes'
    calls run at the same time and contend for the registry's lock.
    """
    original = ModelRegistry.register_copy

    def register_copy(self: ModelRegistry, *args: Any, **kwargs: Any) -> str:
        champion = kwargs.get("champion")
        (meet / f"{difficulty}-promote-{champion}").write_text("", encoding="utf-8")
        wait_for_file(meet / f"{peer}-promote-{champion}")
        return original(self, *args, **kwargs)

    # A process of its own, so there is nothing to restore.
    ModelRegistry.register_copy = register_copy


def _run_in_child(
    config_values: dict[str, Any],
    out: str,
    difficulty: str,
    plans: dict[tuple[str, int], Plan],
    resume: bool,
    promote_with: tuple[str, str] | None,
) -> None:
    """Run a pipeline of fake runs, and exit with its exit code."""
    if promote_with is not None:
        meet, peer = promote_with
        _meet_at_register_copy(Path(meet), difficulty, peer)
    pipeline = ChampionPipeline(
        PipelineConfig.model_validate(config_values),
        out,
        FakeTrainers(plans),
        difficulty=difficulty,
        resume=resume,
    )
    sys.exit(int(pipeline.run()))


def start_pipeline_process(
    config_values: dict[str, Any],
    out: Path,
    difficulty: str,
    plans: dict[tuple[str, int], Plan] | None = None,
    resume: bool = False,
    promote_with: tuple[Path, str] | None = None,
) -> SpawnProcess:
    """A pipeline of fake runs in a process of its own, started; its exit code is
    the pipeline's.

    Args:
        promote_with: A directory and a peer difficulty: each promotion's
            `register_copy` waits there for the peer's (`_meet_at_register_copy`)
    """
    context = multiprocessing.get_context("spawn")
    meet = None if promote_with is None else (str(promote_with[0]), promote_with[1])
    process = context.Process(
        target=_run_in_child,
        args=(config_values, str(out), difficulty, plans or {}, resume, meet),
    )
    process.start()
    return process


def join_processes(
    *processes: SpawnProcess,
    expected: Collection[int] = (0,),
    timeout: float = WAIT_SECONDS,
) -> list[int | None]:
    """Wait for pipeline processes and return their exit codes.

    When one exits with a code outside `expected`, or the timeout passes, the
    others are killed rather than left waiting for a file the failed one will
    never write.
    """
    deadline = time.monotonic() + timeout
    while any(p.is_alive() for p in processes):
        failed = any(
            p.exitcode is not None and p.exitcode not in expected for p in processes
        )
        if failed or time.monotonic() > deadline:
            break
        time.sleep(0.05)
    for process in processes:
        if process.is_alive():
            process.kill()
        process.join()
    return [p.exitcode for p in processes]
