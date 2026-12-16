"""Train curriculum subcommands: several stages from one command."""

from __future__ import annotations

import uuid
from dataclasses import replace
from pathlib import Path
from typing import Annotated, NoReturn

import typer
from rich.markup import escape
from rich.table import Table

from bot.cli.commands.train import get_tracker, log_tail, shown_state
from bot.cli.curriculum_session import (
    CurriculumSession,
    registered_model,
    spawn_curriculum,
    wait_for_training,
)
from bot.cli.curriculum_tracker import (
    Curriculum,
    CurriculumRefusedError,
    CurriculumTracker,
    StepRecord,
)
from bot.cli.run_tracker import RunBusyError, RunTracker
from bot.cli.utils.output import (
    console,
    print_error,
    print_plain_error,
    print_success,
    print_warning,
)
from bot.training.curriculum_config import (
    CurriculumConfigError,
    CurriculumFile,
    check_init_model,
    check_steps,
    load_base_config,
)

app = typer.Typer(no_args_is_help=True)

DEFAULT_CURRICULA_DIR = "./.training_curricula"


def get_curricula() -> CurriculumTracker:
    """Get the curriculum tracker instance."""
    return CurriculumTracker(DEFAULT_CURRICULA_DIR)


@app.command("start")
def start(
    file: Annotated[
        Path,
        typer.Argument(
            help="YAML file with the base config and the steps",
            exists=True,
            dir_okay=False,
        ),
    ],
    server_url: Annotated[
        str | None,
        typer.Option("--server", "-s", help="Game server URL"),
    ] = None,
    registry_path: Annotated[
        str | None,
        typer.Option(
            "--registry",
            help="Path to model registry (default: a new one in the curriculum's "
            "directory); the base config's registry_path does not apply",
        ),
    ] = None,
    seed: Annotated[
        int | None,
        typer.Option("--seed", help="Random seed for reproducibility"),
    ] = None,
    background: Annotated[
        bool,
        typer.Option("--background", "-b", help="Run training in background"),
    ] = False,
) -> None:
    """Train a list of steps in order, each from the model of the one before.

    Every step is one run, which `train list` and `train status` show. Stopping
    the current run stops the curriculum.

    Examples:
        uv run python -m bot.cli train curriculum start config/curriculum.yaml
        uv run python -m bot.cli train curriculum start config/curriculum.yaml \\
            --server http://localhost:4000 --seed 1 --background
    """
    try:
        contents = CurriculumFile.from_yaml(file)
        base = load_base_config(contents, file)
        try:
            base = replace(
                base,
                game_server_url=server_url or base.game_server_url,
                seed=base.seed if seed is None else seed,
            )
        except ValueError as e:
            raise CurriculumConfigError(str(e)) from e
        check_steps(contents.steps, base)
        check_init_model(base, registry_path)
    except CurriculumConfigError as e:
        _refuse(f"Invalid curriculum: {e}")

    curricula = get_curricula()
    curriculum = curricula.create(
        contents.steps,
        base,
        config_path=file.parent / contents.config,
        registry_path=registry_path or None,
    )
    console.print(f"\n[bold]Curriculum:[/bold] {curriculum.curriculum_id}")
    for index, step in enumerate(contents.steps):
        gate = "" if step.min_win_rate is None else f", gate {step.min_win_rate}"
        console.print(f"  {index + 1}. {step.opponent}: {step.timesteps:,} steps{gate}")
    _print_registry(curriculum)
    console.print(f"[bold]Server:[/bold] {base.game_server_url}\n")
    _train(curricula, curriculum, background)


@app.command("resume")
def resume(
    curriculum_id: Annotated[str, typer.Argument(help="Curriculum ID to resume")],
    server_url: Annotated[
        str | None,
        typer.Option("--server", "-s", help="Game server URL"),
    ] = None,
    background: Annotated[
        bool,
        typer.Option("--background", "-b", help="Run training in background"),
    ] = False,
) -> None:
    """Continue a stopped, failed or interrupted curriculum.

    Completed steps are skipped, and the unfinished one's run goes on from its
    checkpoint. The steps and the configuration are the ones recorded at the
    start, whatever the files say now. One that failed its gate is refused.

    Examples:
        uv run python -m bot.cli train curriculum resume abc12345
    """
    curricula = get_curricula()
    curriculum = _get(curricula, curriculum_id)
    try:
        if curricula.is_alive(curriculum_id):
            _refuse(f"Curriculum '{curriculum_id}' is being trained by another process")
        curriculum.refuse_if_over()
        # Else a killed trainer's run still says "running", and `_train` would
        # take that for the new process's training.
        get_tracker().cleanup_stale_runs()
        _refuse_if_run_is_trained(curriculum)
    except (RunBusyError, CurriculumRefusedError) as e:
        _refuse(str(e))
    _train(curricula, curriculum, background, server_url or None)


@app.command("status")
def status(
    curriculum_id: Annotated[str, typer.Argument(help="Curriculum ID to check")],
) -> None:
    """Show a curriculum's steps with their runs, progress and win rates.

    The win rate is the one the gate uses: that of the first evaluation of the
    model the step's run registered last.

    Examples:
        uv run python -m bot.cli train curriculum status abc12345
    """
    curricula = get_curricula()
    runs = get_tracker()
    _get(curricula, curriculum_id)
    try:
        runs.cleanup_stale_runs()
        alive = curricula.is_alive(curriculum_id)
    except RunBusyError as e:
        _refuse(str(e))
    # Read after the check: a process that has just ended recorded how before.
    curriculum = _get(curricula, curriculum_id)
    interrupted = curriculum.state == "running" and not alive
    state = "interrupted" if interrupted else curriculum.state

    console.print(f"[bold]Curriculum:[/bold] {curriculum_id}")
    console.print(f"[bold]State:[/bold] {state.upper()}")
    _print_registry(curriculum)
    table = Table()
    for column in ("Step", "Opponent", "Run", "State"):
        table.add_column(column, no_wrap=True)
    for column in ("Progress", "Win rate", "Gate"):
        table.add_column(column, justify="right")
    for index, record in enumerate(curriculum.steps):
        gate = record.step.min_win_rate
        table.add_row(
            str(index + 1),
            record.step.opponent,
            *_step_cells(runs, curriculum, record),
            "-" if gate is None else str(gate),
        )
    console.print(table)
    if curriculum.error_message:
        print_plain_error(curriculum.error_message)


def _step_cells(
    runs: RunTracker, curriculum: Curriculum, record: StepRecord
) -> tuple[str, str, str, str]:
    """A step's run, state, progress and win rate, for the status table."""
    run = None if record.run_id is None else runs.get_run(record.run_id)
    if run is None:
        return "-", "NOT STARTED", "-", "-"
    state = "gate failed" if record.passed is False else shown_state(runs, run)
    model = registered_model(curriculum.registry_path, run)
    return (
        run.run_id,
        state.upper(),
        f"{run.timesteps:,} / {run.total_timesteps:,}",
        f"{model.evaluations[0].win_rate:.3f}" if model and model.evaluations else "-",
    )


@app.command("run-background", hidden=True)
def run_background(
    curriculum_id: Annotated[str, typer.Argument(help="Curriculum ID to train")],
    attempt: Annotated[
        str, typer.Option("--attempt", help="ID of the command that spawned this")
    ],
    server_url: Annotated[
        str | None,
        typer.Option("--server", help="Game server URL"),
    ] = None,
) -> None:
    """Internal command that trains a curriculum in the background."""
    _run_session(
        CurriculumSession(
            get_curricula(),
            get_tracker(),
            curriculum_id,
            background=True,
            server_url=server_url,
            attempt=attempt,
        )
    )


def _get(curricula: CurriculumTracker, curriculum_id: str) -> Curriculum:
    """A curriculum's record, or exit."""
    curriculum = curricula.get(curriculum_id)
    if curriculum is None:
        _refuse(f"Curriculum '{curriculum_id}' not found")
    return curriculum


def _refuse_if_run_is_trained(curriculum: Curriculum) -> None:
    """Refuse if a trainer has the current step's run, resumed by its own ID.

    Dead trainers' runs must have been recorded as failed before.

    Raises:
        CurriculumRefusedError: If one has it
    """
    current = curriculum.current
    if current is None or current.run_id is None:
        return
    run = get_tracker().get_run(current.run_id)
    if run is not None and (run.state == "running" or run.pid is not None):
        raise CurriculumRefusedError(
            f"Run '{run.run_id}' of curriculum '{curriculum.curriculum_id}' is being "
            "trained by another process; wait until it has ended, or stop it"
        )


def _print_registry(curriculum: Curriculum) -> None:
    console.print(
        f"[bold]Registry:[/bold] {escape(curriculum.registry_path)}", soft_wrap=True
    )


def _refuse(reason: str) -> NoReturn:
    """Print why a command is refused, and exit."""
    print_plain_error(reason)
    raise typer.Exit(1)


def _run_session(session: CurriculumSession) -> None:
    """Train in this process, exiting non-zero if it fails or is refused."""
    try:
        curriculum = session.run()
    except (RunBusyError, CurriculumRefusedError) as e:
        _refuse(str(e))
    if curriculum.state == "failed":
        raise typer.Exit(1)


def _train(
    curricula: CurriculumTracker,
    curriculum: Curriculum,
    background: bool,
    server_url: str | None = None,
) -> None:
    """Train a curriculum, here or in a background process.

    A background one is left to itself once a step's run has taken a step, so
    what keeps it from getting there is reported here.
    """
    curriculum_id = curriculum.curriculum_id
    runs = get_tracker()
    if not background:
        _run_session(
            CurriculumSession(curricula, runs, curriculum_id, server_url=server_url)
        )
        return

    log_path = curricula.log_path(curriculum_id)
    log_start = log_path.stat().st_size if log_path.exists() else 0
    attempt = uuid.uuid4().hex
    try:
        process = spawn_curriculum(curricula, curriculum_id, attempt, server_url)
    except OSError as e:
        _refuse(f"The background process could not be started: {e}")
    console.print("Waiting for the first step...")
    try:
        curriculum, run = wait_for_training(
            curricula, runs, curriculum_id, process, attempt
        )
    except KeyboardInterrupt:
        print_warning("No longer waiting; the curriculum goes on in the background")
        console.print(
            f"  uv run python -m bot.cli train curriculum status {curriculum_id}"
        )
        raise typer.Exit(130)
    except CurriculumRefusedError as e:
        _refuse(str(e))

    if run is not None:
        print_success("Curriculum started in background!")
    elif process.poll() is None:
        print_warning("The curriculum is still starting; its log shows how far it is")
    elif curriculum.attempt == attempt and curriculum.state in ("completed", "stopped"):
        print_success(f"The curriculum has already ended (state: {curriculum.state})")
    else:
        print_error(f"Curriculum {curriculum_id} failed to start. The end of its log:")
        typer.echo(log_tail(log_path, log_start))
        raise typer.Exit(1)
    console.print(f"  Curriculum ID: [cyan]{curriculum_id}[/cyan]")
    console.print(f"  Log: {escape(str(log_path))}", soft_wrap=True)
    console.print("\n[bold]Check status:[/bold]")
    console.print(f"  uv run python -m bot.cli train curriculum status {curriculum_id}")
    if run is not None:
        console.print("\n[bold]Stop the curriculum, through its current run:[/bold]")
        console.print(f"  uv run python -m bot.cli train stop --run-id {run.run_id}")
