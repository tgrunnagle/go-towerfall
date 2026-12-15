"""Train subcommands for managing training runs."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.markup import escape
from rich.table import Table

from bot.cli.run_session import RunSession, spawn_trainer, wait_for_first_step
from bot.cli.run_tracker import (
    NoTrainerError,
    RunBusyError,
    RunTracker,
    TrainingRun,
)
from bot.cli.utils.output import (
    console,
    create_training_status_panel,
    format_duration,
    format_timestamp,
    print_error,
    print_success,
    print_warning,
)
from bot.gym.opponents import SELF_PLAY, TRAINING_OPPONENTS
from bot.training.orchestrator import (
    checkpoint_timesteps,
    is_sb3_checkpoint,
)
from bot.training.orchestrator_config import OrchestratorConfig

app = typer.Typer(no_args_is_help=True)

DEFAULT_RUNS_DIR = "./.training_runs"

LOG_TAIL_LINES = 20
"""Lines of the log shown when a background run fails to start."""


def get_tracker() -> RunTracker:
    """Get the run tracker instance."""
    return RunTracker(DEFAULT_RUNS_DIR)


@app.command("start")
def start(
    config: Annotated[
        Path | None,
        typer.Option(
            "--config",
            "-c",
            help="Path to YAML configuration file",
            exists=True,
            dir_okay=False,
        ),
    ] = None,
    num_envs: Annotated[
        int | None,
        typer.Option("--num-envs", "-n", help="Number of parallel environments"),
    ] = None,
    total_timesteps: Annotated[
        int | None,
        typer.Option("--timesteps", "-t", help="Total training timesteps"),
    ] = None,
    server_url: Annotated[
        str | None,
        typer.Option("--server", "-s", help="Game server URL"),
    ] = None,
    opponent: Annotated[
        str | None,
        typer.Option(
            "--opponent",
            "-o",
            help=(
                f"Opponent: {' or '.join(TRAINING_OPPONENTS)}; replaces the "
                "config's opponent_model_id"
            ),
        ),
    ] = None,
    init_model_id: Annotated[
        str | None,
        typer.Option(
            "--init-model-id",
            help="Registry model whose weights the run starts from",
        ),
    ] = None,
    checkpoint_dir: Annotated[
        str | None,
        typer.Option(
            "--checkpoint-dir",
            help="Directory for checkpoints (default: the config's "
            "checkpoint_dir, else the run directory's checkpoints)",
        ),
    ] = None,
    registry_path: Annotated[
        str | None,
        typer.Option(
            "--registry",
            help="Path to model registry (default: the config's registry_path, "
            "else ./model_registry)",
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
    """Start a new training run.

    Load configuration from a YAML file and/or override with command-line options.
    CLI options take precedence over config file values.

    The run keeps its record, and by default its checkpoints and metrics, in
    .training_runs/<run-id>/.

    Examples:
        uv run python -m bot.cli train start --config config/training.yaml
        uv run python -m bot.cli train start --timesteps 500000 --num-envs 4
        uv run python -m bot.cli train start --config config/training.yaml --opponent rule_based
        uv run python -m bot.cli train start --opponent self_play \\
            --registry ./self_play_registry --init-model-id ppo_gen_000
    """
    # Load configuration
    orch_config = _load_config(config)

    # Apply CLI overrides by building a config dict and using from_dict
    config_dict = orch_config.to_dict()

    if num_envs is not None:
        config_dict["num_envs"] = num_envs
    if total_timesteps is not None:
        config_dict["total_timesteps"] = total_timesteps
    if server_url is not None:
        config_dict["game_server_url"] = server_url
    if opponent is not None:
        _set_opponent(config_dict, opponent)
    if init_model_id is not None:
        config_dict["init_model_id"] = init_model_id
    if seed is not None:
        config_dict["seed"] = seed

    if checkpoint_dir is not None:
        config_dict["checkpoint_dir"] = checkpoint_dir
    if registry_path is not None:
        config_dict["registry_path"] = registry_path

    try:
        orch_config = OrchestratorConfig.from_dict(config_dict)
    except ValueError as e:
        print_error(f"Invalid configuration: {e}")
        raise typer.Exit(1)

    # Create run tracking
    tracker = get_tracker()
    orch_config, run = _create_run(tracker, orch_config, config)

    console.print(f"\n[bold]Training Run:[/bold] {run.run_id}")
    console.print(f"[bold]Timesteps:[/bold] {orch_config.total_timesteps:,}")
    console.print(f"[bold]Environments:[/bold] {orch_config.num_envs}")
    console.print(
        f"[bold]Opponent:[/bold] "
        f"{orch_config.opponent_model_id or orch_config.opponent}"
    )
    console.print(f"[bold]Server:[/bold] {orch_config.game_server_url}")
    console.print()

    _train(tracker, run, background)


def _train(
    tracker: RunTracker,
    run: TrainingRun,
    background: bool,
    others_coming: bool = False,
) -> None:
    """Train a pending run, here or in a background process.

    A background run is left to itself once it has taken its first step, so
    what keeps it from starting is reported here. If `others_coming`, a trainer
    of an earlier attempt may be on its way to the run, so this one's early end
    does not fail the run.
    """
    if not background:
        _run_session(RunSession(tracker, run.run_id))
        return

    attempt = None if others_coming else run.attempt
    left_pending = (
        f"Run {run.run_id} is left pending, for a trainer that another command "
        "started. If none comes, resume it again."
    )
    log_path = tracker.log_path(run.run_id)
    log_start = log_path.stat().st_size if log_path.exists() else 0
    try:
        trainer = spawn_trainer(tracker, run.run_id)
    except OSError as e:
        error = f"The trainer could not be started: {e}"
        print_error(error)
        if not tracker.fail_dead_run(run.run_id, error, attempt):
            print_warning(left_pending)
        raise typer.Exit(1)
    console.print(f"Waiting for the first step of run [cyan]{run.run_id}[/cyan]...")
    try:
        run = wait_for_first_step(tracker, run.run_id, trainer, attempt)
    except KeyboardInterrupt:
        print_warning("No longer waiting; the run goes on in the background. Stop it:")
        console.print(f"  uv run python -m bot.cli train stop --run-id {run.run_id}")
        raise typer.Exit(130)

    if run.state == "failed":
        print_error(f"Run {run.run_id} failed to start. The end of {log_path}:")
        typer.echo(_log_tail(log_path, log_start))
        raise typer.Exit(1)
    if run.state == "pending" and trainer.poll() is not None:
        print_error(f"The trainer ended before its first step. The end of {log_path}:")
        typer.echo(_log_tail(log_path, log_start))
        print_warning(left_pending)
        raise typer.Exit(1)
    if run.state == "pending":
        print_warning("The run is still starting; its log shows how far it is")
    elif run.state == "running":
        print_success("Training started in background!")
    else:
        print_success(f"The run has already ended (state: {run.state})")
    console.print(f"  Run ID: [cyan]{run.run_id}[/cyan]")
    if run.pid is not None:
        console.print(f"  Process ID: [dim]{run.pid}[/dim]")
    console.print(f"  Log: {log_path}", soft_wrap=True)
    console.print()
    console.print("[bold]Check status:[/bold]")
    console.print(f"  uv run python -m bot.cli train status --run-id {run.run_id}")
    console.print()
    console.print("[bold]Stop training:[/bold]")
    console.print(f"  uv run python -m bot.cli train stop --run-id {run.run_id}")


def _run_session(session: RunSession) -> None:
    """Train in this process, exiting non-zero if the run fails or is refused."""
    try:
        run = session.run()
    except RunBusyError as e:
        print_error(str(e))
        raise typer.Exit(1)
    if run.state == "failed":
        raise typer.Exit(1)


def _log_tail(path: Path, start: int) -> str:
    """The last lines a run's log has gained since it was `start` bytes long."""
    with open(path, "rb") as log:
        log.seek(start)
        text = log.read().decode("utf-8", errors="replace")
    return "\n".join(text.splitlines()[-LOG_TAIL_LINES:])


def _predates_sb3(subject: str) -> str:
    """The message for a run or checkpoint written before the SB3 format."""
    return (
        f"{subject} predates the SB3 format and cannot be resumed. Start a new "
        "run with `bot train start`."
    )


def _shown_state(tracker: RunTracker, run: TrainingRun) -> str:
    """A run's state for display: the recorded one, or `stopping`.

    The record says running until the trainer, which alone writes it, has ended.
    """
    return "stopping" if tracker.is_stopping(run) else run.state


def _generation_text(run: TrainingRun) -> str:
    """A run's generation for display ("-" while it has none)."""
    return "-" if run.generation is None else str(run.generation)


def _set_opponent(config_dict: dict[str, Any], opponent: str) -> None:
    """Set the opponent, which replaces a fixed model opponent."""
    config_dict["opponent"] = opponent
    config_dict["opponent_model_id"] = None


def _with_overrides(
    config: OrchestratorConfig,
    opponent: str | None,
    total_timesteps: int | None,
    server_url: str | None,
    registry_path: str | None = None,
    checkpoint_dir: str | None = None,
) -> OrchestratorConfig:
    """The configuration a run is resumed with, command-line options applied.

    An opponent given on the command line replaces a fixed model opponent. A
    resumed run never loads its starting model, and only self-play looks at it,
    to tell its snapshots from earlier models, so it goes with self-play.

    Raises:
        ValueError: If the result is not a valid configuration
    """
    config_dict = config.to_dict()
    if opponent is not None:
        _set_opponent(config_dict, opponent)
        if opponent != SELF_PLAY:
            config_dict["init_model_id"] = None
    if total_timesteps is not None:
        config_dict["total_timesteps"] = total_timesteps
    if server_url is not None:
        config_dict["game_server_url"] = server_url
    if registry_path is not None:
        config_dict["registry_path"] = registry_path
    if checkpoint_dir is not None:
        config_dict["checkpoint_dir"] = checkpoint_dir
    return OrchestratorConfig.from_dict(config_dict)


def _create_run(
    tracker: RunTracker, config: OrchestratorConfig, config_file: Path | None
) -> tuple[OrchestratorConfig, TrainingRun]:
    """Record a new run of a configuration.

    Returns:
        The configuration the run trains with, which names the run directory's
        checkpoints if it set no `checkpoint_dir`, and the run's record
    """
    run = tracker.create_run(
        config_path=str(config_file) if config_file else None,
        config_snapshot=config.to_dict(),
        checkpoint_dir=config.checkpoint_dir,
        registry_path=config.registry_path,
        total_timesteps=config.total_timesteps,
    )
    return replace(config, checkpoint_dir=run.checkpoint_dir), run


def _refuse_nothing_to_train(checkpoint: Path, config: OrchestratorConfig) -> None:
    """Exit when a checkpoint is already at the configuration's total steps.

    Resuming it would register its unchanged weights as a newly trained model.
    A self-play checkpoint is refused too. If its last snapshot was missed,
    resuming with a larger --timesteps takes it.
    """
    try:
        steps = checkpoint_timesteps(checkpoint)
    except Exception as e:
        print_error(f"Failed to read checkpoint {checkpoint}: {e}")
        raise typer.Exit(1)
    if steps >= config.total_timesteps:
        print_error(
            f"Nothing to train: checkpoint {checkpoint} is at {steps:,} steps and "
            f"the total is {config.total_timesteps:,}. Pass --timesteps with a "
            "larger total (it counts the checkpoint's own steps)."
        )
        raise typer.Exit(1)


def _load_config(path: Path | None) -> OrchestratorConfig:
    """The configuration in a YAML file (the defaults for None), or exit."""
    if path is None:
        return OrchestratorConfig()
    try:
        config = OrchestratorConfig.from_yaml(path)
    except Exception as e:
        print_error(f"Failed to load config: {e}")
        raise typer.Exit(1)
    console.print(f"Loaded configuration from [cyan]{path}[/cyan]")
    return config


@app.command("resume")
def resume(
    run_id: Annotated[
        str | None,
        typer.Option("--run-id", "-r", help="Run ID to resume"),
    ] = None,
    checkpoint: Annotated[
        Path | None,
        typer.Option(
            "--checkpoint",
            "-c",
            help="Checkpoint file to resume from",
            exists=True,
            dir_okay=False,
        ),
    ] = None,
    config_file: Annotated[
        Path | None,
        typer.Option(
            "--config",
            help="YAML configuration for a run resumed from --checkpoint "
            "(default: the built-in defaults); ppo_config is ignored, except "
            "its device: the checkpoint keeps its own hyperparameters",
            exists=True,
            dir_okay=False,
        ),
    ] = None,
    opponent: Annotated[
        str | None,
        typer.Option(
            "--opponent",
            "-o",
            help=(f"Opponent to continue against: {' or '.join(TRAINING_OPPONENTS)}"),
        ),
    ] = None,
    total_timesteps: Annotated[
        int | None,
        typer.Option(
            "--timesteps",
            "-t",
            help="Total training timesteps, counting the checkpoint's own",
        ),
    ] = None,
    server_url: Annotated[
        str | None,
        typer.Option("--server", "-s", help="Game server URL"),
    ] = None,
    registry_path: Annotated[
        str | None,
        typer.Option(
            "--registry",
            help="Path to model registry, with --checkpoint (default: the "
            "config's registry_path, else ./model_registry); --run-id keeps the "
            "run's own",
        ),
    ] = None,
    checkpoint_dir: Annotated[
        str | None,
        typer.Option(
            "--checkpoint-dir",
            help="Directory for new checkpoints, with --checkpoint (default: the "
            "config's checkpoint_dir, else the new run directory's checkpoints); "
            "--run-id keeps the run's own",
        ),
    ] = None,
    background: Annotated[
        bool,
        typer.Option("--background", "-b", help="Run training in background"),
    ] = False,
) -> None:
    """Resume a paused or stopped training run.

    Either specify a run ID to resume from the last checkpoint,
    or specify a checkpoint file directly. The options after them change the
    configuration the training continues with; the checkpoint's step count
    is kept, so --timesteps counts the steps already trained. The checkpoint's
    PPO hyperparameters are kept too, but not its seed.

    A checkpoint already at the total has nothing left to train and is
    refused, except on a plain --run-id resume, which evaluates and registers
    a run whose final evaluation failed.

    Examples:
        uv run python -m bot.cli train resume --run-id abc123
        uv run python -m bot.cli train resume \\
            --checkpoint .training_runs/abc123/checkpoints/checkpoint_50000.zip
        uv run python -m bot.cli train resume --checkpoint model.zip \\
            --config config/training.yaml --opponent rule_based --timesteps 12000000
        uv run python -m bot.cli train resume --checkpoint model.zip \\
            --config config/training.yaml --opponent self_play \\
            --registry ./self_play_registry \\
            --checkpoint-dir ./self_play_checkpoints --timesteps 10000000
    """
    tracker = get_tracker()
    others_coming = False
    if run_id is not None and config_file is not None:
        print_error("--config applies only with --checkpoint")
        raise typer.Exit(1)
    if run_id is not None and not (registry_path is None and checkpoint_dir is None):
        print_error(
            "--registry and --checkpoint-dir apply only with --checkpoint; a run "
            "resumed by its ID keeps its own"
        )
        raise typer.Exit(1)

    if run_id is not None:
        # Resume by run ID
        tracker.cleanup_stale_runs()
        run = tracker.get_run(run_id)
        if run is None:
            print_error(f"Run '{run_id}' not found")
            raise typer.Exit(1)

        if not run.resumable:
            print_error(f"Run '{run_id}' is not resumable (state: {run.state})")
            raise typer.Exit(1)

        if run.last_checkpoint is None:
            print_error(f"No checkpoint found for run '{run_id}'")
            raise typer.Exit(1)

        checkpoint_path = Path(run.last_checkpoint)
        if checkpoint_path.exists() and not is_sb3_checkpoint(checkpoint_path):
            print_error(_predates_sb3(f"Run '{run_id}' (checkpoint {checkpoint_path})"))
            raise typer.Exit(1)
        try:
            config = OrchestratorConfig.from_dict(run.config_snapshot)
        except (TypeError, ValueError) as e:
            print_error(
                f"Run '{run_id}' cannot be resumed: its recorded configuration is "
                f"not valid here (runs recorded before the SB3 format cannot be "
                f"resumed): {e}"
            )
            raise typer.Exit(1)
        try:
            config = _with_overrides(config, opponent, total_timesteps, server_url)
        except ValueError as e:
            print_error(f"Invalid configuration: {e}")
            raise typer.Exit(1)
        if not checkpoint_path.exists():
            print_error(f"Checkpoint not found: {checkpoint_path}")
            raise typer.Exit(1)
        if opponent is not None or total_timesteps is not None:
            _refuse_nothing_to_train(checkpoint_path, config)
        # The run record keeps what it now trains with, so status reports and
        # a later resume of this run follow the overrides.
        resumed = replace(
            run,
            config_snapshot=config.to_dict(),
            total_timesteps=config.total_timesteps,
        )
        try:
            tracker.queue_resume(run, resumed)
        except RunBusyError as e:
            print_error(str(e))
            raise typer.Exit(1)
        others_coming = run.state == "pending"
        run = resumed

    elif checkpoint is not None:
        # Resume from checkpoint file
        checkpoint_path = checkpoint
        if not is_sb3_checkpoint(checkpoint_path):
            print_error(_predates_sb3(f"Checkpoint {checkpoint_path}"))
            raise typer.Exit(1)
        config = _load_config(config_file)
        try:
            config = _with_overrides(
                config,
                opponent,
                total_timesteps,
                server_url,
                registry_path,
                checkpoint_dir,
            )
        except ValueError as e:
            print_error(f"Invalid configuration: {e}")
            raise typer.Exit(1)
        _refuse_nothing_to_train(checkpoint_path, config)
        config, run = _create_run(tracker, config, config_file)
        # Until it writes a checkpoint of its own, the run resumes from this one.
        run.last_checkpoint = str(checkpoint_path)
        tracker.save_run(run)

    else:
        print_error("Must specify either --run-id or --checkpoint")
        raise typer.Exit(1)

    console.print(f"[bold]Resuming from:[/bold] {checkpoint_path}")
    if config.opponent == SELF_PLAY:
        console.print(f"[bold]Registry:[/bold] {config.registry_path}")

    _train(tracker, run, background, others_coming)


@app.command("status")
def status(
    run_id: Annotated[
        str | None,
        typer.Option("--run-id", "-r", help="Specific run ID to check"),
    ] = None,
    verbose: Annotated[
        bool,
        typer.Option("--verbose", "-v", help="Show detailed information"),
    ] = False,
) -> None:
    """Check status of training runs.

    Without arguments, shows the status of the most recent run.
    Use --run-id to check a specific run.

    Examples:
        uv run python -m bot.cli train status
        uv run python -m bot.cli train status --run-id abc123 --verbose
    """
    tracker = get_tracker()
    tracker.cleanup_stale_runs()

    if run_id is not None:
        run = tracker.get_run(run_id)
        if run is None:
            print_error(f"Run '{run_id}' not found")
            raise typer.Exit(1)
        runs = [run]
    else:
        runs = tracker.list_runs(limit=1)
        if not runs:
            console.print("No training runs found")
            return

    run = runs[0]

    # Calculate elapsed time
    elapsed = 0.0
    if run.start_time:
        start = datetime.fromisoformat(run.start_time)
        if run.end_time:
            end = datetime.fromisoformat(run.end_time)
        else:
            end = datetime.now(timezone.utc)
        elapsed = (end - start).total_seconds()

    status_data = {
        "run_id": run.run_id,
        "state": _shown_state(tracker, run),
        "timesteps": run.timesteps,
        "total_timesteps": run.total_timesteps,
        "generation": _generation_text(run),
        "start_time": datetime.fromisoformat(run.start_time)
        if run.start_time
        else None,
        "elapsed_seconds": elapsed,
        "fps": run.fps,
    }

    console.print(create_training_status_panel(status_data))
    if run.last_checkpoint:
        console.print(f"Last checkpoint: {run.last_checkpoint}", soft_wrap=True)
    if run.error_message:
        print_error(escape(run.error_message))

    if verbose:
        console.print()
        console.print("[bold]Configuration:[/bold]")
        if run.config_path:
            console.print(f"  Config file: {run.config_path}")
        console.print(f"  Checkpoint dir: {run.checkpoint_dir}")
        console.print(f"  Registry path: {run.registry_path}")
        console.print(f"  Log: {tracker.log_path(run.run_id)}")


@app.command("stop")
def stop(
    run_id: Annotated[
        str | None,
        typer.Option("--run-id", "-r", help="Run ID to stop"),
    ] = None,
    force: Annotated[
        bool,
        typer.Option("--force", "-f", help="Force stop without graceful shutdown"),
    ] = False,
) -> None:
    """Stop a running training run.

    Asks the run's trainer to stop. It stops after the step it is on (after the
    evaluation or update, if it is in one), saves a checkpoint and registers no
    model; `train resume --run-id` continues the run. Use --force to kill the
    trainer, which loses the steps since the last checkpoint.

    Examples:
        uv run python -m bot.cli train stop --run-id abc123
    """
    tracker = get_tracker()

    if run_id is not None:
        run = tracker.get_run(run_id)
    else:
        tracker.cleanup_stale_runs()
        run = tracker.get_active_run()

    if run is None:
        if run_id:
            print_error(f"Run '{run_id}' not found")
        else:
            print_error("No active training run found")
        raise typer.Exit(1)

    try:
        if force:
            run = tracker.kill_trainer(run.run_id)
            print_success(f"The trainer of run {run.run_id} ended ({run.state})")
            return
        tracker.request_stop(run.run_id)
    except NoTrainerError as e:
        print_warning(f"Nothing to stop: {e}")
        return
    except RunBusyError as e:
        print_error(str(e))
        raise typer.Exit(1)
    print_success(f"Asked run {run.run_id} to stop")
    console.print(
        "It saves a checkpoint first. `train status` shows it as stopping until "
        "it has ended."
    )


@app.command("running")
def running() -> None:
    """List the training runs that have a trainer.

    Shows detailed information about active training runs including
    process ID, progress, and elapsed time.

    Examples:
        uv run python -m bot.cli train running
    """
    tracker = get_tracker()
    tracker.cleanup_stale_runs()

    runs = tracker.active_runs()

    if not runs:
        console.print("No training runs are currently running")
        console.print()
        console.print("[dim]Start a new training run with:[/dim]")
        console.print("  uv run python -m bot.cli train start --background")
        return

    console.print(f"[bold green]{len(runs)} running training session(s)[/bold green]")
    console.print()

    for run in runs:
        # Calculate elapsed time and progress
        elapsed = 0.0
        if run.start_time:
            start = datetime.fromisoformat(run.start_time)
            elapsed = (datetime.now(timezone.utc) - start).total_seconds()

        progress_pct = (
            (run.timesteps / run.total_timesteps * 100)
            if run.total_timesteps > 0
            else 0
        )

        # Display run info
        console.print(f"[cyan bold]{run.run_id}[/cyan bold]")
        console.print(f"  State: {_shown_state(tracker, run).upper()}")
        console.print(
            f"  Progress: {run.timesteps:,} / {run.total_timesteps:,} ({progress_pct:.1f}%)"
        )
        console.print(f"  Generation: {_generation_text(run)}")
        console.print(f"  Elapsed: {format_duration(elapsed)}")
        speed = "-" if run.fps is None else f"{run.fps:.1f} steps/sec"
        console.print(f"  Speed: {speed}")
        if run.pid:
            console.print(f"  PID: {run.pid}")
        if run.last_checkpoint:
            console.print(f"  Last checkpoint: {run.last_checkpoint}")
        console.print()

    console.print("[dim]Stop a run with:[/dim]")
    console.print("  uv run python -m bot.cli train stop --run-id <run_id>")


@app.command("list")
def list_runs(
    limit: Annotated[
        int,
        typer.Option("--limit", "-l", help="Maximum number of runs to show"),
    ] = 10,
    state: Annotated[
        str | None,
        typer.Option(
            "--status",
            "-s",
            help="Filter by the state shown (pending, running, stopping, "
            "completed, failed, stopped)",
        ),
    ] = None,
) -> None:
    """List training runs.

    Shows recent training runs with their status and progress.

    Examples:
        uv run python -m bot.cli train list
        uv run python -m bot.cli train list --status completed --limit 5
    """
    tracker = get_tracker()
    tracker.cleanup_stale_runs()

    runs = [
        run
        for run in tracker.list_runs()
        if state is None or _shown_state(tracker, run) == state
    ][:limit]

    if not runs:
        console.print("No training runs found")
        return

    table = Table(title="Training Runs")
    table.add_column("Run ID", style="cyan", no_wrap=True)
    table.add_column("State", justify="center")
    table.add_column("Progress", justify="right")
    table.add_column("Gen", justify="right", style="magenta")
    table.add_column("Started", no_wrap=True)
    table.add_column("Duration", justify="right")

    state_styles = {
        "running": "[green]RUNNING[/green]",
        "stopping": "[yellow]STOPPING[/yellow]",
        "paused": "[yellow]PAUSED[/yellow]",
        "completed": "[blue]COMPLETED[/blue]",
        "failed": "[red]FAILED[/red]",
        "stopped": "[red]STOPPED[/red]",
        "pending": "[dim]PENDING[/dim]",
    }

    for run in runs:
        # Calculate progress percentage
        if run.total_timesteps > 0:
            progress = (
                f"{run.timesteps:,} ({run.timesteps / run.total_timesteps * 100:.1f}%)"
            )
        else:
            progress = f"{run.timesteps:,}"

        # Calculate duration
        duration = ""
        if run.start_time:
            start = datetime.fromisoformat(run.start_time)
            if run.end_time:
                end = datetime.fromisoformat(run.end_time)
            else:
                end = datetime.now(timezone.utc)
            duration = format_duration((end - start).total_seconds())
            started = format_timestamp(start)
        else:
            started = "-"

        shown_state = _shown_state(tracker, run)
        state_display = state_styles.get(shown_state, shown_state)

        table.add_row(
            run.run_id,
            state_display,
            progress,
            _generation_text(run),
            started,
            duration,
        )

    console.print(table)


@app.command("run-background", hidden=True)
def run_background(
    run_id: Annotated[
        str,
        typer.Option("--run-id", "-r", help="Run ID to execute"),
    ],
) -> None:
    """Internal command to run training in background.

    This command is invoked by the background spawning mechanism and
    should not be called directly by users.
    """
    _run_session(RunSession(get_tracker(), run_id, background=True))
