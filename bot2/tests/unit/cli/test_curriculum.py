"""Unit tests for `train curriculum`, on fake envs (issue #309)."""

import re
import signal
import socket
import subprocess
from collections.abc import Callable
from functools import partial
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml
from stable_baselines3.common.vec_env import DummyVecEnv, VecEnv
from typer.testing import CliRunner

from bot.cli.curriculum_session import CurriculumSession, wait_for_training
from bot.cli.curriculum_tracker import Curriculum, CurriculumTracker
from bot.cli.main import app
from bot.cli.run_tracker import RunTracker, TrainingRun
from bot.config import PPOConfig, PPOCoreConfig
from bot.training.orchestrator import EnvSpec, TrainingOrchestrator
from bot.training.orchestrator_config import MetricsLoggerConfig, OrchestratorConfig
from bot.training.registry import ModelMetadata, ModelRegistry
from bot.training.registry.storage_backend import StorageBackend
from bot.training.self_play import SelfPlayTrainer
from tests.unit.cli.session_runs import (
    N_STEPS,
    NUM_ENVS,
    REMOVED_REWARD_OFF,
    ROLLOUT,
    fake_env_factory,
)
from tests.unit.learner_weights import (
    UpdateStart,
    record_update_starts,
    registered_weights,
    same,
)
from tests.unit.scripted_episode_env import ScriptedEpisode, ScriptedEpisodeEnv

runner = CliRunner()


class ProcessKilled(BaseException):
    """Ends a session as a kill does: nothing more is recorded."""


class FakeTraining:
    """What the fake envs of a curriculum's runs do, and what they were asked for.

    Attributes:
        configs: The configuration of each training env built, in order
        wins: Episodes each evaluation wins, of `eval_episodes`; the rest are lost
        before_step: Called with the number of each training step of a run
        on_evaluation: Called when an evaluation env is built
    """

    def __init__(self) -> None:
        self.configs: list[OrchestratorConfig] = []
        self.wins = 10**9
        self.before_step: Callable[[int], None] = lambda step: None
        self.on_evaluation: Callable[[], None] = lambda: None

    def __call__(self, config: OrchestratorConfig, spec: EnvSpec) -> VecEnv:
        if spec.role == "train":
            self.configs.append(config)
            return fake_env_factory(lambda step: self.before_step(step))(config, spec)
        self.on_evaluation()
        wins = min(self.wins, config.eval_episodes)
        script = [ScriptedEpisode(1, "win")] * wins
        script += [ScriptedEpisode(1, "loss")] * (config.eval_episodes - wins)
        return DummyVecEnv([lambda: ScriptedEpisodeEnv(script)])


@pytest.fixture
def training(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeTraining:
    """Runs under `tmp_path` train on fake envs."""
    monkeypatch.chdir(tmp_path)
    fake = FakeTraining()
    for name, trainer in (
        ("TrainingOrchestrator", TrainingOrchestrator),
        ("SelfPlayTrainer", SelfPlayTrainer),
    ):
        monkeypatch.setattr(
            f"bot.cli.run_session.{name}", partial(trainer, env_factory=fake)
        )
    return fake


def write_curriculum(
    *steps: tuple[str, float | None], total: int = 2 * ROLLOUT, **base: object
) -> str:
    """Write a file of (opponent, gate) steps and its base config; its path."""
    values: dict[str, object] = {
        "num_envs": NUM_ENVS,
        "ppo_config": PPOConfig(
            core=PPOCoreConfig(n_steps=N_STEPS, batch_size=ROLLOUT, n_epochs=1)
        ),
        "metrics_config": MetricsLoggerConfig(enabled=False),
        "checkpoint_interval": 10**9,
        "log_interval": ROLLOUT,
        "eval_interval": 10**9,
        "eval_episodes": 2,
        "snapshot_interval": ROLLOUT,
        "seed": 0,
        **base,
    }
    OrchestratorConfig(**values).to_yaml("training.yaml")  # ty: ignore[invalid-argument-type]
    entries = []
    for opponent, gate in steps:
        entry: dict[str, object] = {"opponent": opponent, "timesteps": total}
        entries.append(entry if gate is None else {**entry, "min_win_rate": gate})
    Path("curriculum.yaml").write_text(
        yaml.safe_dump({"config": "training.yaml", "steps": entries})
    )
    return "curriculum.yaml"


def invoke(*arguments: str) -> tuple[int, str]:
    """Run a `train curriculum` command; its exit code, and output on one line."""
    result = runner.invoke(app, ["train", "curriculum", *arguments])
    assert result.exception is None or isinstance(result.exception, SystemExit), (
        result.output
    )
    text = re.sub(r"\x1b\[[0-9;]*m", "", result.output)
    return result.exit_code, " ".join(text.split())


def curricula() -> CurriculumTracker:
    return CurriculumTracker("./.training_curricula")


def tracker() -> RunTracker:
    return RunTracker("./.training_runs")


def only_curriculum() -> Curriculum:
    [directory] = [p for p in Path(".training_curricula").iterdir() if p.is_dir()]
    curriculum = curricula().get(directory.name)
    assert curriculum is not None
    return curriculum


def run_of(curriculum: Curriculum, index: int) -> TrainingRun:
    run = tracker().get_run(curriculum.steps[index].run_id or "")
    assert run is not None
    return run


def models(curriculum: Curriculum) -> list[ModelMetadata]:
    return ModelRegistry(curriculum.registry_path).list_models()


def add_lost_evaluation(curriculum: Curriculum, model_id: str) -> None:
    """Add an evaluation without a win after the one a model was registered with."""
    storage = StorageBackend(Path(curriculum.registry_path))
    [metadata] = [m for m in models(curriculum) if m.model_id == model_id]
    [first] = metadata.evaluations
    lost = first.model_copy(
        update={"wins": 0, "losses": 2, "win_rate": 0.0, "win_rate_low": 0.0}
    )
    storage.save_metadata(metadata.model_copy(update={"evaluations": [first, lost]}))


def stop_at(step: int) -> Callable[[int], None]:
    """Interrupts a run before the given training step."""

    def before_step(current: int) -> None:
        if current == step:
            signal.raise_signal(signal.SIGINT)

    return before_step


@pytest.fixture
def update_starts(monkeypatch: pytest.MonkeyPatch) -> list[UpdateStart]:
    return record_update_starts(monkeypatch)


def is_model(start: UpdateStart, registry_path: str, model_id: str) -> bool:
    """Whether an update began with a registry model's weights."""
    registry = ModelRegistry(registry_path)
    return same(start.weights, registered_weights(registry, model_id))


class TestCurriculum:
    """Steps trained in order, their gates, and continuing after a stop."""

    def test_step_starts_from_previous_model(
        self, training: FakeTraining, update_starts: list[UpdateStart]
    ) -> None:
        """AC1.2: each later step's first update starts from the last model that
        the step before it registered, with the step count at 0."""
        file = write_curriculum(
            ("stationary", None), ("self_play", None), ("rule_based", None)
        )
        exit_code, output = invoke("start", file, "--seed", "5")
        assert exit_code == 0, output

        curriculum = only_curriculum()
        assert curriculum.state == "completed"
        # The self-play step registers two snapshots, of which the last counts.
        assert [s.model_id for s in curriculum.steps] == [
            "ppo_gen_000",
            "ppo_gen_002",
            "ppo_gen_003",
        ]
        assert [start.timesteps for start in update_starts] == [
            ROLLOUT,
            2 * ROLLOUT,
        ] * 3
        registry = curriculum.registry_path
        assert is_model(update_starts[2], registry, "ppo_gen_000")
        assert is_model(update_starts[4], registry, "ppo_gen_002")
        assert not is_model(update_starts[4], registry, "ppo_gen_001")

        # Each step is an ordinary run, with its own directory.
        directory = curricula().curriculum_dir(curriculum.curriculum_id)
        assert Path(registry) == directory / "registry"
        assert registry in output
        for index, record in enumerate(curriculum.steps):
            run = run_of(curriculum, index)
            assert run.state == "completed"
            assert run.config_snapshot["opponent"] == record.step.opponent
            assert run.config_snapshot["seed"] == 5
            assert Path(run.checkpoint_dir).parent == tracker().run_dir(run.run_id)
            assert "Timesteps: " in tracker().log_path(run.run_id).read_text()

    @pytest.mark.parametrize(("wins", "passes"), [(87, False), (88, True)])
    def test_gate_uses_wilson_lower_bound(
        self, training: FakeTraining, wins: int, passes: bool
    ) -> None:
        """AC2.1: 0.8 takes 88 wins in 100, although 87 is above it."""
        training.wins = wins
        file = write_curriculum(
            ("stationary", 0.8), ("rule_based", None), eval_episodes=100
        )
        exit_code, _ = invoke("start", file)
        assert exit_code == (0 if passes else 1)
        curriculum = only_curriculum()
        assert curriculum.steps[0].passed is passes
        assert curriculum.steps[0].model_id == "ppo_gen_000"
        assert (curriculum.steps[1].run_id is not None) is passes
        assert len(training.configs) == (2 if passes else 1)

    def test_failed_gate_is_reported(self, training: FakeTraining) -> None:
        """AC2.2: with what is needed to go on from the model."""
        training.wins = 1
        file = write_curriculum(
            ("stationary", None), ("rule_based_varied", 0.3), eval_episodes=4
        )
        exit_code, output = invoke("start", file)
        assert exit_code == 1
        curriculum = only_curriculum()
        assert curriculum.state == "failed"
        for part in (
            "step 2 (rule_based_varied) did not pass its gate",
            "ppo_gen_001 has a win rate of 0.250 against rule_based",
            "95% CI 0.046 to 0.699",
            "min_win_rate 0.3",
            f"--registry {curriculum.registry_path}",
        ):
            assert part in output
        assert run_of(curriculum, 1).state == "completed"
        assert [m.model_id for m in models(curriculum)] == [
            "ppo_gen_000",
            "ppo_gen_001",
        ]

    def test_continue_after_failed_gate(
        self, training: FakeTraining, update_starts: list[UpdateStart]
    ) -> None:
        """AC2.3: a new curriculum goes on from the failed one's model."""
        training.wins = 0
        assert invoke("start", write_curriculum(("stationary", 0.3)))[0] == 1
        failed = only_curriculum()
        update_starts.clear()

        file = write_curriculum(("stationary", None), init_model_id="ppo_gen_000")
        exit_code, output = invoke("start", file)
        assert exit_code == 1
        assert "'ppo_gen_000' is not in" in output
        assert "--registry" in output
        assert only_curriculum() == failed
        assert len(tracker().list_runs()) == 1

        exit_code, output = invoke("start", file, "--registry", failed.registry_path)
        assert exit_code == 0, output
        assert is_model(update_starts[0], failed.registry_path, "ppo_gen_000")
        assert [m.model_id for m in models(failed)] == ["ppo_gen_000", "ppo_gen_001"]

    def test_failed_run_stops_the_curriculum(self, training: FakeTraining) -> None:
        """And the curriculum goes on from the run's checkpoint when resumed."""

        def lose_server(step: int) -> None:
            if step == N_STEPS + 1:
                raise ConnectionError("the server is gone")

        training.before_step = lose_server
        file = write_curriculum(("stationary", None), ("rule_based", None))
        exit_code, output = invoke("start", file)
        assert exit_code == 1
        curriculum = only_curriculum()
        run = run_of(curriculum, 0)
        assert f"step 1 (stationary): run {run.run_id} failed: the server" in output
        assert curriculum.steps[1].run_id is None

        training.before_step = lambda step: None
        exit_code, output = invoke("resume", curriculum.curriculum_id)
        assert exit_code == 0, output
        assert f"checkpoint_{ROLLOUT}.zip" in output
        resumed = only_curriculum()
        assert (resumed.state, resumed.error_message) == ("completed", None)
        assert run_of(resumed, 0).run_id == run.run_id

    @pytest.mark.parametrize("checkpointed", [True, False])
    def test_stopped_run_goes_on(
        self,
        training: FakeTraining,
        update_starts: list[UpdateStart],
        checkpointed: bool,
    ) -> None:
        """The unfinished run continues at its checkpoint's step, or starts again
        from the previous step's model if a kill left it without one."""
        file = write_curriculum(("stationary", None), ("rule_based", None))

        def interrupt_second_run(step: int) -> None:
            if len(training.configs) == 2 and step == N_STEPS + 1:
                if not checkpointed:
                    raise ProcessKilled
                signal.raise_signal(signal.SIGINT)

        training.before_step = interrupt_second_run
        if checkpointed:
            assert invoke("start", file)[0] == 0
        else:
            with pytest.raises(ProcessKilled):
                invoke("start", file)
        curriculum = only_curriculum()
        assert curriculum.state == ("stopped" if checkpointed else "running")
        run = run_of(curriculum, 1)
        assert (run.last_checkpoint is not None) is checkpointed
        update_starts.clear()

        exit_code, output = invoke("resume", curriculum.curriculum_id)
        assert exit_code == 0, output
        done = run_of(only_curriculum(), 1)
        assert (done.run_id, done.state) == (run.run_id, "completed")
        assert len(training.configs) == 3
        if checkpointed:
            # It stopped one vector step into its second rollout.
            assert update_starts[0].timesteps == 2 * ROLLOUT + NUM_ENVS
        else:
            assert update_starts[0].timesteps == ROLLOUT
            assert is_model(update_starts[0], curriculum.registry_path, "ppo_gen_000")

    @pytest.mark.parametrize("point", ["before the gate", "before the next run"])
    def test_resume_between_steps(
        self, training: FakeTraining, monkeypatch: pytest.MonkeyPatch, point: str
    ) -> None:
        """AC3.2: the completed run is neither trained nor evaluated again."""

        def killed(*args: object, **kwargs: object) -> None:
            raise ProcessKilled

        create_run = RunTracker.create_run
        created: list[str] = []

        def create_first(self: RunTracker, **kwargs: object) -> TrainingRun:
            if created:
                raise ProcessKilled
            run = create_run(self, **kwargs)  # ty: ignore[invalid-argument-type]
            created.append(run.run_id)
            return run

        file = write_curriculum(("stationary", 0.3), ("rule_based", None))
        with monkeypatch.context() as patch:
            if point == "before the gate":
                patch.setattr(CurriculumSession, "_check_gate", killed)
            else:
                patch.setattr(RunTracker, "create_run", create_first)
            with pytest.raises(ProcessKilled):
                invoke("start", file)
        curriculum = only_curriculum()
        first = run_of(curriculum, 0)
        assert first.state == "completed"
        assert curriculum.steps[0].passed is (
            None if point == "before the gate" else True
        )
        assert "State: INTERRUPTED" in invoke("status", curriculum.curriculum_id)[1]
        if point == "before the gate":
            # The gate takes the first evaluation, not one added later.
            add_lost_evaluation(curriculum, "ppo_gen_000")

        exit_code, output = invoke("resume", curriculum.curriculum_id)
        assert exit_code == 0, output
        resumed = only_curriculum()
        assert resumed.state == "completed"
        assert [s.passed for s in resumed.steps] == [True, True]
        assert run_of(resumed, 0) == first
        assert [(c.opponent, c.init_model_id) for c in training.configs] == [
            ("stationary", None),
            ("rule_based", "ppo_gen_000"),
        ]
        assert [m.model_id for m in models(resumed)] == ["ppo_gen_000", "ppo_gen_001"]

    @pytest.mark.parametrize("gate", [None, 0.3])
    def test_completed_run_without_its_model_fails(
        self,
        training: FakeTraining,
        monkeypatch: pytest.MonkeyPatch,
        gate: float | None,
    ) -> None:
        """Its model was deleted before the gate was checked."""

        def killed(*args: object) -> None:
            raise ProcessKilled

        file = write_curriculum(("stationary", gate), ("rule_based", None))
        with monkeypatch.context() as patch:
            patch.setattr(CurriculumSession, "_check_gate", killed)
            with pytest.raises(ProcessKilled):
                invoke("start", file)
        curriculum = only_curriculum()
        assert ModelRegistry(curriculum.registry_path).delete_model("ppo_gen_000")

        exit_code, output = invoke("resume", curriculum.curriculum_id)
        assert exit_code == 1
        assert "is not in the registry" in output
        resumed = only_curriculum()
        assert resumed.state == "failed"
        assert resumed.steps[0].passed is None
        assert resumed.steps[1].run_id is None

    def test_resume_refused(self, training: FakeTraining) -> None:
        """AC3.3: a live curriculum, one that failed its gate, and others that
        have nothing to go on with."""
        training.before_step = stop_at(1)
        file = write_curriculum(("stationary", 0.3))
        assert invoke("start", file)[0] == 0
        curriculum = only_curriculum()
        curriculum_id = curriculum.curriculum_id
        seen: list[str] = []

        def while_it_trains(step: int) -> None:
            if step > 1:
                return
            recorded = only_curriculum()
            for mode in ([], ["--background"]):
                exit_code, output = invoke("resume", curriculum_id, *mode)
                assert exit_code == 1
                assert "is being trained by another process" in output
            assert only_curriculum() == recorded
            seen.append(invoke("status", curriculum_id)[1])

        training.before_step = while_it_trains
        training.wins = 0
        assert invoke("resume", curriculum_id)[0] == 1
        [output] = seen
        assert "State: RUNNING" in output
        training.before_step = lambda step: None
        trained = len(training.configs)
        for mode in ([], ["--background"]):
            exit_code, output = invoke("resume", curriculum_id, *mode)
            assert exit_code == 1
            assert "cannot be resumed, because it failed a gate" in output
            assert "ppo_gen_000 has a win rate of 0.000" in output
        assert len(training.configs) == trained

        failed = only_curriculum()
        failed.state = "completed"
        curricula().save(failed)
        assert "has completed" in invoke("resume", curriculum_id)[1]
        assert "'nosuch' not found" in invoke("resume", "nosuch")[1]

    def test_run_that_another_process_trains_is_left_alone(
        self, training: FakeTraining, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Someone may have resumed the current run by its own ID."""
        training.before_step = stop_at(N_STEPS)
        invoke("start", write_curriculum(("stationary", None)))
        curriculum = only_curriculum()
        run = run_of(curriculum, 0)
        run.start(pid=1)
        tracker().save_run(run)
        curriculum_id = curriculum.curriculum_id
        spawned: list[str] = []
        monkeypatch.setattr(
            "bot.cli.commands.curriculum.spawn_curriculum",
            lambda *args: spawned.append("spawned"),
        )
        with tracker().hold(run.run_id):
            for mode in ([], ["--background"]):
                exit_code, output = invoke("resume", curriculum_id, *mode)
                assert exit_code == 1
                assert f"Run '{run.run_id}'" in output
                assert "is being trained by another process" in output
            assert spawned == []
            assert only_curriculum() == curriculum

            # The other process took the run just after that check.
            exit_code, _ = invoke("run-background", curriculum_id, "--attempt", "late")
            assert exit_code == 1
            ended = only_curriculum()
            assert ended.state == "failed"
            assert "another process may be training it" in (ended.error_message or "")
            # The process is seen alive once more after it has recorded that.
            process = Mock(**{"poll.side_effect": [None, 1]})
            assert wait_for_training(
                curricula(), tracker(), curriculum_id, process, "late"
            ) == (ended, None)
        assert run_of(curriculum, 0) == run

    @pytest.mark.parametrize("by", ["request", "interrupt"])
    def test_stop_during_final_evaluation(
        self, training: FakeTraining, by: str
    ) -> None:
        """AC3.4: the run completes, and the next one waits for a resume."""

        def stop() -> None:
            training.on_evaluation = lambda: None
            if by == "interrupt":
                signal.raise_signal(signal.SIGINT)
                return
            [run] = tracker().active_runs()
            result = runner.invoke(app, ["train", "stop", "--run-id", run.run_id])
            assert "Asked run" in result.output

        training.on_evaluation = stop
        file = write_curriculum(("stationary", 0.3), ("rule_based", None))
        exit_code, output = invoke("start", file)
        assert exit_code == 0
        curriculum = only_curriculum()
        assert curriculum.state == "stopped"
        assert f"train curriculum resume {curriculum.curriculum_id}" in output
        first = run_of(curriculum, 0)
        assert first.state == "completed"
        assert curriculum.steps[0].passed is True
        assert curriculum.steps[1].run_id is None

        exit_code, output = invoke("resume", curriculum.curriculum_id)
        assert exit_code == 0, output
        resumed = only_curriculum()
        assert resumed.state == "completed"
        assert run_of(resumed, 0) == first
        assert [c.init_model_id for c in training.configs] == [None, "ppo_gen_000"]

    def test_interrupt_just_after_training_stops_the_curriculum(
        self, training: FakeTraining, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """One that comes while the completed run is being recorded is not lost."""
        complete = TrainingRun.complete

        def interrupted_complete(self: TrainingRun) -> None:
            signal.raise_signal(signal.SIGINT)
            complete(self)

        monkeypatch.setattr(TrainingRun, "complete", interrupted_complete)
        invoke("start", write_curriculum(("stationary", None), ("rule_based", None)))
        curriculum = only_curriculum()
        assert curriculum.state == "stopped"
        assert run_of(curriculum, 0).state == "completed"
        assert curriculum.steps[1].run_id is None

    def test_interrupt_before_a_run_stops_it(
        self, training: FakeTraining, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """One that comes between the runs, as the next one is created."""
        create_run = RunTracker.create_run

        def interrupted_create(self: RunTracker, **kwargs: object) -> TrainingRun:
            signal.raise_signal(signal.SIGINT)
            return create_run(self, **kwargs)  # ty: ignore[invalid-argument-type]

        monkeypatch.setattr(RunTracker, "create_run", interrupted_create)
        handler = signal.getsignal(signal.SIGINT)
        exit_code, _ = invoke("start", write_curriculum(("stationary", None)))
        assert exit_code == 0
        curriculum = only_curriculum()
        run = run_of(curriculum, 0)
        assert (curriculum.state, run.state) == ("stopped", "stopped")
        assert run.timesteps == NUM_ENVS
        assert signal.getsignal(signal.SIGINT) is handler

    def test_resume_uses_recorded_config(self, training: FakeTraining) -> None:
        """AC3.5: both files are edited while the curriculum is stopped."""
        training.before_step = stop_at(N_STEPS)
        file = write_curriculum(
            ("stationary", None),
            ("rule_based", None),
            game_server_url="http://old:1",
        )
        assert invoke("start", file)[0] == 0
        training.before_step = lambda step: None
        write_curriculum(("self_play", 0.1), total=ROLLOUT, num_envs=1, seed=99)

        curriculum_id = only_curriculum().curriculum_id
        exit_code, output = invoke("resume", curriculum_id, "--server", "http://new:2")
        assert exit_code == 0, output
        assert [
            (c.opponent, c.total_timesteps, c.num_envs, c.seed, c.game_server_url)
            for c in training.configs
        ] == [
            (opponent, 2 * ROLLOUT, NUM_ENVS, 0, server)
            for opponent, server in (
                ("stationary", "http://old:1"),
                ("stationary", "http://new:2"),
                ("rule_based", "http://new:2"),
            )
        ]

    @pytest.mark.parametrize("reward", [0.0, 0.05])
    def test_resume_from_before_the_pickup_reward_was_removed(
        self, training: FakeTraining, reward: float
    ) -> None:
        """#506: a stopped curriculum whose record has the removed settings resumes if
        the reward was off; otherwise it fails with the reason."""
        training.before_step = stop_at(N_STEPS)
        assert invoke("start", write_curriculum(("stationary", None)))[0] == 0
        training.before_step = lambda step: None
        curriculum = only_curriculum()
        removed = {**REMOVED_REWARD_OFF, "arrow_pickup_reward": reward}
        curriculum.config |= removed
        curricula().save(curriculum)
        run = run_of(curriculum, 0)
        run.config_snapshot |= removed
        tracker().save_run(run)

        exit_code, output = invoke("resume", curriculum.curriculum_id)

        if reward:
            assert exit_code == 1
            assert "trained with arrow_pickup_reward 0.05" in output
            assert only_curriculum().state == "failed"
        else:
            assert exit_code == 0, output
            assert only_curriculum().state == "completed"

    def test_last_step_may_register_no_model(self, training: FakeTraining) -> None:
        """A self-play step too short for a snapshot, with nothing after it."""
        file = write_curriculum(
            ("stationary", None), ("self_play", None), snapshot_interval=10**6
        )
        exit_code, output = invoke("start", file)
        assert exit_code == 0, output
        curriculum = only_curriculum()
        assert curriculum.state == "completed"
        assert [(s.passed, s.model_id) for s in curriculum.steps] == [
            (True, "ppo_gen_000"),
            (True, None),
        ]

    def test_stop_names_one_resume_command(self, training: FakeTraining) -> None:
        """Resuming only the run would leave the curriculum where it is."""
        training.before_step = stop_at(N_STEPS)
        _, output = invoke("start", write_curriculum(("stationary", None)))
        assert "Training stopped; continue with `train curriculum resume" in output
        assert "train resume" not in output

    def test_background_resume(
        self, training: FakeTraining, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The new process gets the server, and a killed trainer's run no longer
        says "running" when it is spawned, so that is not taken for a start."""

        def kill_after_first_log(step: int) -> None:
            if step == N_STEPS + 1:
                raise ProcessKilled

        training.before_step = kill_after_first_log
        with pytest.raises(ProcessKilled):
            invoke("start", write_curriculum(("stationary", None)))
        training.before_step = lambda step: None
        curriculum = only_curriculum()
        assert run_of(curriculum, 0).state == "running"

        spawned: list[list[str]] = []
        states: list[str] = []

        def spawn(arguments: list[str], log_path: Path) -> subprocess.Popen[bytes]:
            spawned.append(arguments)
            states.append(run_of(curriculum, 0).state)
            raise OSError("not in this test")

        monkeypatch.setattr("bot.cli.curriculum_session.spawn_train_command", spawn)
        curriculum_id, server = curriculum.curriculum_id, "http://new:2"
        exit_code, _ = invoke(
            "resume", curriculum_id, "--background", "--server", server
        )
        assert exit_code == 1
        assert states == ["failed"]
        [[group, command, *arguments]] = spawned
        assert group == "curriculum"
        assert arguments[0] == curriculum_id
        assert arguments[-2:] == ["--server", server]

        # What the spawned process does with those arguments.
        exit_code, output = invoke(command, *arguments)
        assert exit_code == 0, output
        assert training.configs[-1].game_server_url == server
        assert only_curriculum().state == "completed"

    def test_background_failure_is_reported(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The command prints the error that a real process stopped on."""
        monkeypatch.chdir(tmp_path)
        with socket.socket() as unserved:
            # Bound and not listening, so nothing else can serve this port.
            unserved.bind(("127.0.0.1", 0))
            url = f"http://127.0.0.1:{unserved.getsockname()[1]}"
            file = write_curriculum(("stationary", None))
            exit_code, output = invoke("start", file, "--background", "--server", url)
        assert exit_code == 1
        assert "failed to start" in output
        curriculum = only_curriculum()
        assert curriculum.state == "failed"
        run = run_of(curriculum, 0)
        assert run.error_message
        assert " ".join(run.error_message.split()) in output
        # The run has a log of its own, as it does when it is started alone.
        assert "Setting up" in tracker().log_path(run.run_id).read_text()


class TestCurriculumStatus:
    """What `train curriculum status` shows."""

    def test_lists_steps(self, training: FakeTraining) -> None:
        """AC3.6: states and win rates, and `-` before there is an evaluation."""
        training.wins = 1
        file = write_curriculum(
            ("stationary", None), ("rule_based", 0.7), ("self_play", None),
            eval_episodes=10,
        )  # fmt: skip

        def stop_second_run(step: int) -> None:
            if len(training.configs) == 2 and step == N_STEPS:
                signal.raise_signal(signal.SIGINT)

        training.before_step = stop_second_run
        assert invoke("start", file)[0] == 0
        curriculum = only_curriculum()
        runs = [run_of(curriculum, i).run_id for i in range(2)]

        def rows() -> list[list[str]]:
            result = runner.invoke(
                app, ["train", "curriculum", "status", curriculum.curriculum_id]
            )
            assert result.exit_code == 0, result.output
            lines = [re.split(r"[│|]", line) for line in result.output.splitlines()]
            cells = [[cell.strip() for cell in line[1:-1]] for line in lines]
            return [row for row in cells if row and row[0].isdigit()]

        first = ["1", "stationary", runs[0], "COMPLETED", "128 / 128", "0.100", "-"]
        third = ["3", "self_play", "-", "NOT STARTED", "-", "-", "-"]
        assert rows() == [
            first,
            ["2", "rule_based", runs[1], "STOPPED", "64 / 128", "-", "0.7"],
            third,
        ]
        output = invoke("status", curriculum.curriculum_id)[1]
        assert "State: STOPPED" in output
        assert curriculum.registry_path in output

        assert invoke("resume", curriculum.curriculum_id)[0] == 1
        assert rows() == [
            first,
            ["2", "rule_based", runs[1], "GATE FAILED", "128 / 128", "0.100", "0.7"],
            third,
        ]
        output = invoke("status", curriculum.curriculum_id)[1]
        assert "State: FAILED" in output
        assert "did not pass its gate" in output

    def test_unknown_curriculum(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        assert invoke("status", "nosuch") == (1, "Error: Curriculum 'nosuch' not found")
