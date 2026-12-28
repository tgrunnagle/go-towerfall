"""Small runs on fake envs, trained in this process or in a real child process."""

import multiprocessing
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from functools import partial
from multiprocessing.context import SpawnProcess
from multiprocessing.synchronize import Event

from stable_baselines3.common.vec_env import DummyVecEnv, VecEnv, VecEnvWrapper
from stable_baselines3.common.vec_env.base_vec_env import VecEnvObs, VecEnvStepReturn

from bot.cli import run_session
from bot.cli.run_session import RunSession
from bot.cli.run_tracker import RunTracker, TrainingRun
from bot.config import PPOConfig, PPOCoreConfig
from bot.training.orchestrator import EnvFactory, EnvSpec, TrainingOrchestrator
from bot.training.orchestrator_config import MetricsLoggerConfig, OrchestratorConfig
from tests.unit.fake_game_env import FakeGameEnv

NUM_ENVS = 2
N_STEPS = 32
ROLLOUT = NUM_ENVS * N_STEPS
"""Env steps per PPO update in these runs."""

CHILD_TIMEOUT_SECONDS = 60.0

REMOVED_REWARD_OFF = {
    "arrow_pickup_reward": 0.0,
    "arrow_pickup_reward_limit": 1,
    "arrow_pickup_reward_window_sec": 3.0,
}
"""What every run recorded before #506 has in its configuration."""


def create_run(tracker: RunTracker, **overrides: object) -> TrainingRun:
    """Record a small pending run, with its registry beside the runs."""
    values: dict[str, object] = {
        "num_envs": NUM_ENVS,
        "total_timesteps": 4 * ROLLOUT,
        "registry_path": str(tracker.runs_dir / "registry"),
        "ppo_config": PPOConfig(
            core=PPOCoreConfig(n_steps=N_STEPS, batch_size=ROLLOUT, n_epochs=1)
        ),
        "metrics_config": MetricsLoggerConfig(enabled=False),
        "checkpoint_interval": 10**9,
        "log_interval": ROLLOUT,
        "eval_interval": 10**9,
        "eval_episodes": 2,
        "seed": 0,
        **overrides,
    }
    config = OrchestratorConfig(**values)  # ty: ignore[invalid-argument-type]
    return tracker.create_run(
        config_snapshot=config.to_dict(),
        registry_path=config.registry_path,
        total_timesteps=config.total_timesteps,
    )


class StepHookEnv(VecEnvWrapper):
    """Calls a function with the number of each vector step before taking it."""

    def __init__(self, venv: VecEnv, before_step: Callable[[int], None]) -> None:
        super().__init__(venv)
        self._before_step = before_step
        self._steps = 0

    def reset(self) -> VecEnvObs:
        return self.venv.reset()

    def step_wait(self) -> VecEnvStepReturn:
        self._steps += 1
        self._before_step(self._steps)
        return self.venv.step_wait()


def fake_env_factory(before_step: Callable[[int], None] | None = None) -> EnvFactory:
    """Fake envs; `before_step` is called in the training env only."""

    def factory(config: OrchestratorConfig, spec: EnvSpec) -> VecEnv:
        env: VecEnv = DummyVecEnv([FakeGameEnv for _ in range(spec.num_envs)])
        if spec.role == "train" and before_step is not None:
            env = StepHookEnv(env, before_step)
        return env

    return factory


def _train_in_child(
    runs_dir: str, run_id: str, hang_at: int, start_delay: float, hanging: Event
) -> None:
    """Train a run, going to sleep for good before vector step `hang_at`."""

    def before_step(step: int) -> None:
        if step == hang_at:
            hanging.set()
            time.sleep(CHILD_TIMEOUT_SECONDS)

    def slow_factory(config: OrchestratorConfig, spec: EnvSpec) -> VecEnv:
        time.sleep(start_delay)
        return fake_env_factory(before_step)(config, spec)

    # A process of its own, so there is nothing to restore.
    run_session.TrainingOrchestrator = partial(  # ty: ignore[invalid-assignment]
        TrainingOrchestrator, env_factory=slow_factory
    )
    time.sleep(start_delay)
    RunSession(RunTracker(runs_dir), run_id, background=True).run()


@contextmanager
def child_trainer(
    tracker: RunTracker, run_id: str, hang_at: int, start_delay: float = 0.0
) -> Generator[tuple[SpawnProcess, Event]]:
    """A real trainer process, and the event it sets when it goes to sleep.

    It is killed on exit, if it still lives.
    """
    context = multiprocessing.get_context("spawn")
    hanging = context.Event()
    process = context.Process(
        target=_train_in_child,
        args=(str(tracker.runs_dir), run_id, hang_at, start_delay, hanging),
    )
    process.start()
    try:
        yield process, hanging
    finally:
        process.kill()
        process.join()
