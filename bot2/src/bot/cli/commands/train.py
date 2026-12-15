"""Train subcommands for managing training runs."""

from __future__ import annotations

import asyncio
import os
import signal
import subprocess
import sys
from collections.abc import Callable
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Any

import torch
import typer
from rich.table import Table
from stable_baselines3.common.utils import get_device

from bot.cli.run_tracker import RunTracker, TrainingRun
from bot.cli.utils.output import (
    console,
    create_training_status_panel,
    format_duration,
    format_timestamp,
    print_error,
    print_success,
    print_warning,
)
from bot.cli.utils.progress import TrainingProgressDisplay
from bot.gym.opponents import SELF_PLAY, TRAINING_OPPONENTS
from bot.training.orchestrator import (
    TrainingOrchestrator,
    checkpoint_timesteps,
    is_sb3_checkpoint,
)
from bot.training.orchestrator_config import OrchestratorConfig
from bot.training.registry import ModelMetadata
from bot.training.self_play import SelfPlayTrainer

app = typer.Typer(no_args_is_help=True)

DEFAULT_RUNS_DIR = "./.training_runs"

# PyTorch threads of a training process whose model is on the CPU. The default
# network is too small to gain from more: one 8,192-step iteration on a 24-thread
# machine took 9.8 s with 1 thread and 13.8 s with PyTorch's 24, and three runs at
# once took 9.7 s and 17.0 s each (issue #307). Revisit if the network grows: at
# 256x256, four threads were about 8% faster than one.
CPU_TRAINING_THREADS = 1


def get_tracker() -> RunTracker:
    """Get the run tracker instance."""
    return RunTracker(DEFAULT_RUNS_DIR)


def _spawn_background_training(run_id: str) -> int:
    """Spawn training in a background process.

    Args:
        run_id: The run ID to resume training for

    Returns:
        Process ID of the spawned background process
    """
    # Build command to resume the run (which has config already saved)
    cmd = [
        sys.executable,
        "-m",
        "bot.cli",
        "train",
        "run-background",
        "--run-id",
        run_id,
    ]

    # Spawn detached process
    if sys.platform == "win32":
        # Windows: use CREATE_NEW_PROCESS_GROUP and DETACHED_PROCESS
        creationflags = (
            subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS
        )
        process = subprocess.Popen(  # noqa: S603  argv is sys.executable plus our CLI args, no shell
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=creationflags,
        )
    else:
        # Unix: use start_new_session to detach
        process = subprocess.Popen(  # noqa: S603  argv is sys.executable plus our CLI args, no shell
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )

    return process.pid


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
            help="Registry model a self_play run starts from",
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

    if background:
        # Spawn training in a background process
        pid = _spawn_background_training(run.run_id)
        run.start(pid=pid)
        tracker.save_run(run)

        print_success("Training started in background!")
        console.print(f"  Run ID: [cyan]{run.run_id}[/cyan]")
        console.print(f"  Process ID: [dim]{pid}[/dim]")
        console.print()
        console.print("[bold]Check status:[/bold]")
        console.print(f"  uv run python -m bot.cli train status --run-id {run.run_id}")
        console.print()
        console.print("[bold]Stop training:[/bold]")
        console.print(f"  uv run python -m bot.cli train stop --run-id {run.run_id}")
        return

    # Run training in foreground
    try:
        asyncio.run(_run_training(orch_config, run, tracker))
    except KeyboardInterrupt:
        console.print("\n[yellow]Training interrupted by user[/yellow]")
        run.stop()
        tracker.save_run(run)
        raise typer.Exit(0)


def _predates_sb3(subject: str) -> str:
    """The message for a run or checkpoint written before the SB3 format."""
    return (
        f"{subject} predates the SB3 format and cannot be resumed. Start a new "
        "run with `bot train start`."
    )


def _print_training_failure(
    error: Exception, orchestrator: TrainingOrchestrator
) -> None:
    """Report a failed run once: the orchestrator may have logged it already.

    The text is left out only when this very error is the one the
    orchestrator logged; a later error (a failed checkpoint save, a failure
    in cleanup) is printed in full.
    """
    if orchestrator.logged_error is error:
        print_error("Training failed; the error is logged above")
    else:
        print_error(f"Training failed: {error}")


def _progress_callback(
    display: TrainingProgressDisplay | None, run: TrainingRun, tracker: RunTracker
) -> Callable[[dict[str, Any]], None]:
    """The callback that records training events on the run and shows them.

    A background run has no display. A self-play run's record takes its
    generation from each snapshot; any other run's gets it from the model
    registered at the end (`_finish_run`).
    """

    def on_event(event: dict[str, Any]) -> None:
        event_type = event.get("type")
        metrics = event.get("metrics", {})

        if event_type == "progress":
            timesteps = metrics.get("timesteps", 0)
            if display is not None:
                display.update_progress(timesteps, metrics)
            run.update_progress(timesteps=timesteps)
            tracker.save_run(run)

        elif event_type == "snapshot":
            run.update_progress(
                timesteps=metrics["timesteps"], generation=metrics["generation"]
            )
            tracker.save_run(run)

        elif event_type == "evaluation" and display is not None:
            display.show_evaluation(metrics)

        elif event_type == "checkpoint":
            checkpoint_path = event.get("path")
            if checkpoint_path:
                run.update_progress(timesteps=run.timesteps, checkpoint=checkpoint_path)
                tracker.save_run(run)

    return on_event


def _make_orchestrator(config: OrchestratorConfig) -> TrainingOrchestrator:
    """The orchestrator a configuration calls for.

    Every CLI training run is made here, so this also limits PyTorch's threads
    when the run's model will be on the CPU.
    """
    if get_device(config.ppo_config.training.device).type == "cpu":
        torch.set_num_threads(CPU_TRAINING_THREADS)
    if config.opponent == SELF_PLAY:
        return SelfPlayTrainer(config)
    return TrainingOrchestrator(config)


def _generation_text(run: TrainingRun) -> str:
    """A run's generation for display ("-" while it has none)."""
    return "-" if run.generation is None else str(run.generation)


def _finish_run(
    run: TrainingRun,
    tracker: RunTracker,
    orchestrator: TrainingOrchestrator,
    metadata: ModelMetadata | None,
) -> None:
    """Record how a run ended, and the generation of the last model it registered.

    A self-play run stopped with steps or a snapshot left leaves a checkpoint
    rather than a final model, so it is recorded as stopped, which `train
    resume --run-id` accepts.
    """
    if metadata is not None:
        run.generation = metadata.generation
    if orchestrator.finished:
        run.complete()
    else:
        run.stop()
    tracker.save_run(run)


def _print_completion(metadata: ModelMetadata | None, run: TrainingRun) -> None:
    """Report a finished run's last registered model and its evaluations."""
    console.print()
    if run.state == "stopped":
        print_warning(
            f"Training stopped; continue with `train resume --run-id {run.run_id}`"
        )
    if metadata is None:
        print_warning(
            "No snapshot was taken in this session; the learner is in "
            f"{run.last_checkpoint}"
        )
        return
    if run.state == "stopped":
        console.print(f"Last snapshot: [cyan]{metadata.model_id}[/cyan]")
    else:
        print_success(f"Training completed! Model: [cyan]{metadata.model_id}[/cyan]")
    console.print(f"  Generation: {metadata.generation}")
    console.print(f"  K/D Ratio: {metadata.training_metrics.kills_deaths_ratio:.2f}")
    console.print(f"  Avg Reward: {metadata.training_metrics.average_reward:.2f}")
    for evaluation in metadata.evaluations:
        console.print(
            f"  Win rate vs {evaluation.opponent}: {evaluation.win_rate:.3f} "
            f"(95% CI {evaluation.win_rate_low:.3f} to "
            f"{evaluation.win_rate_high:.3f}; {evaluation.wins} wins, "
            f"{evaluation.losses} losses, {evaluation.draws} draws)"
        )
        if evaluation.play is not None:
            console.print(f"    {evaluation.play.describe()}")


async def _run_training(
    config: OrchestratorConfig,
    run: TrainingRun,
    tracker: RunTracker,
) -> None:
    """Run the training loop with progress display."""
    run.start()
    tracker.save_run(run)

    # Built before the try (its constructor does no I/O) so the signal handler
    # and the failure report below can reach it.
    orchestrator = _make_orchestrator(config)

    # Setup signal handler for graceful shutdown
    shutdown_requested = False

    def handle_signal(signum: int, frame: Any) -> None:
        nonlocal shutdown_requested
        if not shutdown_requested:
            shutdown_requested = True
            console.print(
                "\n[yellow]Shutdown requested, finishing current step...[/yellow]"
            )
            orchestrator.stop()

    # Register signal handlers
    original_sigint = signal.signal(signal.SIGINT, handle_signal)
    if sys.platform != "win32":
        original_sigterm = signal.signal(signal.SIGTERM, handle_signal)

    try:
        display = TrainingProgressDisplay(config.total_timesteps, console)

        async with orchestrator:
            orchestrator.register_callback(_progress_callback(display, run, tracker))

            with display:
                metadata = await orchestrator.train()

        _finish_run(run, tracker, orchestrator, metadata)

        _print_completion(metadata, run)

    except Exception as e:
        run.fail(str(e))
        tracker.save_run(run)
        _print_training_failure(e, orchestrator)
        raise typer.Exit(1)

    finally:
        # Restore signal handlers
        signal.signal(signal.SIGINT, original_sigint)
        if sys.platform != "win32":
            signal.signal(signal.SIGTERM, original_sigterm)


def _set_opponent(config_dict: dict[str, Any], opponent: str) -> None:
    """Set the opponent, dropping the settings the new one does not use."""
    config_dict["opponent"] = opponent
    config_dict["opponent_model_id"] = None
    if opponent != SELF_PLAY:
        config_dict["init_model_id"] = None


def _with_overrides(
    config: OrchestratorConfig,
    opponent: str | None,
    total_timesteps: int | None,
    server_url: str | None,
    registry_path: str | None = None,
    checkpoint_dir: str | None = None,
) -> OrchestratorConfig:
    """The configuration with the given command-line options applied.

    An opponent given on the command line replaces a fixed model opponent.

    Raises:
        ValueError: If the result is not a valid configuration
    """
    config_dict = config.to_dict()
    if opponent is not None:
        _set_opponent(config_dict, opponent)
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
        run = tracker.get_run(run_id)
        if run is None:
            print_error(f"Run '{run_id}' not found")
            raise typer.Exit(1)

        if run.state not in ("paused", "stopped", "failed"):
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
        run.config_snapshot = config.to_dict()
        run.total_timesteps = config.total_timesteps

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

    else:
        print_error("Must specify either --run-id or --checkpoint")
        raise typer.Exit(1)

    console.print(f"[bold]Resuming from:[/bold] {checkpoint_path}")
    if config.opponent == SELF_PLAY:
        console.print(f"[bold]Registry:[/bold] {config.registry_path}")

    try:
        asyncio.run(_resume_training(config, checkpoint_path, run, tracker))
    except KeyboardInterrupt:
        console.print("\n[yellow]Training interrupted by user[/yellow]")
        run.stop()
        tracker.save_run(run)
        raise typer.Exit(0)


async def _resume_training(
    config: OrchestratorConfig,
    checkpoint_path: Path,
    run: TrainingRun,
    tracker: RunTracker,
) -> None:
    """Resume training from a checkpoint."""
    run.resume()
    tracker.save_run(run)
    orchestrator = _make_orchestrator(config)

    try:
        display = TrainingProgressDisplay(config.total_timesteps, console)

        async with orchestrator:
            orchestrator.register_callback(_progress_callback(display, run, tracker))
            replaced = orchestrator.load_checkpoint(str(checkpoint_path))
            # Loading can drop a starting model that has been deleted.
            run.config_snapshot = orchestrator.config.to_dict()
            tracker.save_run(run)
            if run.config_path and replaced:
                print_warning(
                    "Keeping the checkpoint's PPO hyperparameters, which differ "
                    f"from the configuration's: {'; '.join(replaced)}"
                )

            console.print(
                f"[green]Resumed at timestep {orchestrator.total_timesteps:,}[/green]"
            )

            with display:
                display.update_progress(orchestrator.total_timesteps)
                metadata = await orchestrator.train()

        _finish_run(run, tracker, orchestrator, metadata)

        _print_completion(metadata, run)

    except Exception as e:
        run.fail(str(e))
        tracker.save_run(run)
        _print_training_failure(e, orchestrator)
        raise typer.Exit(1)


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

    fps = run.timesteps / elapsed if elapsed > 0 else 0

    status_data = {
        "run_id": run.run_id,
        "state": run.state,
        "timesteps": run.timesteps,
        "total_timesteps": run.total_timesteps,
        "generation": _generation_text(run),
        "start_time": datetime.fromisoformat(run.start_time)
        if run.start_time
        else None,
        "elapsed_seconds": elapsed,
        "fps": fps,
    }

    console.print(create_training_status_panel(status_data))

    if verbose:
        console.print()
        console.print("[bold]Configuration:[/bold]")
        if run.config_path:
            console.print(f"  Config file: {run.config_path}")
        console.print(f"  Checkpoint dir: {run.checkpoint_dir}")
        console.print(f"  Registry path: {run.registry_path}")
        if run.last_checkpoint:
            console.print(f"  Last checkpoint: {run.last_checkpoint}")
        if run.error_message:
            console.print(f"  [red]Error: {run.error_message}[/red]")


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

    Sends a stop signal to the training process. Use --force to kill immediately.

    Examples:
        uv run python -m bot.cli train stop --run-id abc123
    """
    tracker = get_tracker()

    if run_id is not None:
        run = tracker.get_run(run_id)
    else:
        run = tracker.get_active_run()

    if run is None:
        if run_id:
            print_error(f"Run '{run_id}' not found")
        else:
            print_error("No active training run found")
        raise typer.Exit(1)

    if run.state != "running":
        print_warning(f"Run '{run.run_id}' is not running (state: {run.state})")
        return

    if run.pid is not None:
        import os

        try:
            if force:
                if sys.platform == "win32":
                    os.kill(run.pid, signal.SIGTERM)
                else:
                    os.kill(run.pid, signal.SIGKILL)
                console.print(f"[red]Force killed run {run.run_id}[/red]")
            else:
                os.kill(run.pid, signal.SIGINT)
                console.print(f"[yellow]Stop signal sent to run {run.run_id}[/yellow]")
        except (OSError, ProcessLookupError):
            print_warning("Process not found - may have already stopped")

    run.stop()
    tracker.save_run(run)
    print_success(f"Run {run.run_id} marked as stopped")


@app.command("running")
def running() -> None:
    """List all currently running training sessions.

    Shows detailed information about active training runs including
    process ID, progress, and elapsed time.

    Examples:
        uv run python -m bot.cli train running
    """
    tracker = get_tracker()
    tracker.cleanup_stale_runs()

    runs = tracker.list_runs(state="running")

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

        fps = run.timesteps / elapsed if elapsed > 0 else 0
        progress_pct = (
            (run.timesteps / run.total_timesteps * 100)
            if run.total_timesteps > 0
            else 0
        )

        # Display run info
        console.print(f"[cyan bold]{run.run_id}[/cyan bold]")
        console.print(
            f"  Progress: {run.timesteps:,} / {run.total_timesteps:,} ({progress_pct:.1f}%)"
        )
        console.print(f"  Generation: {_generation_text(run)}")
        console.print(f"  Elapsed: {format_duration(elapsed)}")
        console.print(f"  Speed: {fps:.1f} steps/sec")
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
            help="Filter by state (running, completed, failed, stopped)",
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

    runs = tracker.list_runs(state=state, limit=limit)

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

        state_display = state_styles.get(run.state, run.state)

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
    tracker = get_tracker()
    run = tracker.get_run(run_id)

    if run is None:
        # Can't use print_error since we're headless
        raise typer.Exit(1)

    if run.state != "running":
        # Run was stopped or modified before background process started
        raise typer.Exit(1)

    # Load config from the run's snapshot
    config = OrchestratorConfig.from_dict(run.config_snapshot)

    # Update PID to current process (the spawned one)
    run.pid = os.getpid()
    tracker.save_run(run)

    # Run training (headless - no console output)
    try:
        asyncio.run(_run_training_background(config, run, tracker))
    except Exception as e:
        run.fail(str(e))
        tracker.save_run(run)
        raise typer.Exit(1)


async def _run_training_background(
    config: OrchestratorConfig,
    run: TrainingRun,
    tracker: RunTracker,
) -> None:
    """Run training in background mode (no console output)."""
    orchestrator = _make_orchestrator(config)
    shutdown_requested = False

    def handle_signal(signum: int, frame: Any) -> None:
        nonlocal shutdown_requested
        if not shutdown_requested:
            shutdown_requested = True
            orchestrator.stop()

    # Register signal handlers
    original_sigint = signal.signal(signal.SIGINT, handle_signal)
    if sys.platform != "win32":
        original_sigterm = signal.signal(signal.SIGTERM, handle_signal)

    try:
        async with orchestrator:
            orchestrator.register_callback(_progress_callback(None, run, tracker))
            metadata = await orchestrator.train()

        _finish_run(run, tracker, orchestrator, metadata)

    except Exception as e:
        run.fail(str(e))
        tracker.save_run(run)
        raise

    finally:
        signal.signal(signal.SIGINT, original_sigint)
        if sys.platform != "win32":
            signal.signal(signal.SIGTERM, original_sigterm)
