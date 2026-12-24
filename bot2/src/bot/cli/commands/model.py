"""Model subcommands for managing trained models."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer
from rich.table import Table
from stable_baselines3 import PPO

from bot.cli.utils.output import (
    console,
    create_model_detail_panel,
    create_model_table,
    print_error,
    print_plain_error,
    print_success,
)
from bot.client.http_client import DEFAULT_HTTP_URL
from bot.gym.opponents import OPPONENT_STAGES, Opponent, make_opponent
from bot.gym.stepped_env import SteppedVecEnv
from bot.gym.termination import TerminationConfig
from bot.models import DEFAULT_TICKS_PER_STEP, MAX_TICKS_PER_STEP, TICK_MS, RoomSettings
from bot.models.room_settings import MAX_ITEM_DROP_INTERVAL_SEC
from bot.observation.input_groups import INPUT_GROUPS
from bot.training.balance import (
    BalanceConfig,
    BalanceConfigError,
    BalanceError,
    BalanceEvaluation,
    BalanceModel,
    BalanceResult,
    PairingResult,
    load_balance_config,
    load_balance_player,
    played_difficulties,
    select_models,
)
from bot.training.champion_gate import (
    ITSELF,
    CellResult,
    ChampionGate,
    EnvCellPlayer,
    GateCell,
    GateConfig,
    GateConfigError,
    GateResult,
    check_previous,
    load_gate_config,
    load_gate_player,
    server_layouts,
)
from bot.training.hiding_test import (
    DEFAULT_EPISODES,
    DEFAULT_NUM_ENVS,
    GroupRow,
    HidingTest,
    HidingTestConfig,
    load_hiding_test_model,
    select_groups,
)
from bot.training.opponent_pool import (
    DecisionIntervalError,
    FrozenPolicies,
    fits_step,
    fixed_model_opponent,
)
from bot.training.orchestrator import is_sb3_checkpoint
from bot.training.orchestrator_config import OrchestratorConfig
from bot.training.policy_rollout import run_policy_episodes
from bot.training.registry import (
    ModelNotFoundError,
    ModelRegistry,
    check_checkpoint_spaces,
)
from bot.training.registry.model_metadata import (
    Difficulty,
    evaluation_label,
    seats_label,
)

app = typer.Typer(no_args_is_help=True)

DEFAULT_REGISTRY_PATH = "./model_registry"
MAX_OPPONENTS = 3
"""The most opponents a room may have: the observation holds three."""


def get_registry(registry_path: str) -> ModelRegistry:
    """Get or create the model registry."""
    path = Path(registry_path)
    if not path.exists():
        path.mkdir(parents=True, exist_ok=True)
    return ModelRegistry(registry_path)


@app.command("list")
def list_models(
    registry_path: Annotated[
        str,
        typer.Option("--registry", "-r", help="Path to model registry"),
    ] = DEFAULT_REGISTRY_PATH,
    generation: Annotated[
        int | None,
        typer.Option("--generation", "-g", help="Filter by generation"),
    ] = None,
    best: Annotated[
        bool,
        typer.Option("--best", "-b", help="Show only the best model"),
    ] = False,
    latest: Annotated[
        bool,
        typer.Option("--latest", "-l", help="Show only the latest model"),
    ] = False,
) -> None:
    """List registered models in the registry.

    Shows all trained models with their performance metrics.
    Use filters to narrow down the list.

    Examples:
        uv run python -m bot.cli model list
        uv run python -m bot.cli model list --generation 3
        uv run python -m bot.cli model list --best
    """
    try:
        registry = get_registry(registry_path)
    except Exception as e:
        print_error(f"Failed to open registry: {e}")
        raise typer.Exit(1)

    # --best and --latest select from metadata alone, so they show entries of
    # every format without loading weights.
    if best or latest:
        metadata = (
            registry.get_best_metadata() if best else registry.get_latest_metadata()
        )
        if metadata is None:
            console.print("No models in registry")
            return
        console.print(create_model_detail_panel(metadata))
        return

    models = registry.list_models()

    if not models:
        console.print("No models in registry")
        return

    if generation is not None:
        models = [m for m in models if m.generation == generation]
        if not models:
            console.print(f"No models found for generation {generation}")
            return

    console.print(create_model_table(models))


@app.command("show")
def show_model(
    model_id: Annotated[
        str,
        typer.Argument(help="Model ID to show details for"),
    ],
    registry_path: Annotated[
        str,
        typer.Option("--registry", "-r", help="Path to model registry"),
    ] = DEFAULT_REGISTRY_PATH,
) -> None:
    """Show detailed information about a specific model.

    Examples:
        uv run python -m bot.cli model show ppo_gen_003
    """
    try:
        registry = get_registry(registry_path)
        metadata = registry.get_metadata(model_id)
        console.print(create_model_detail_panel(metadata))
    except ModelNotFoundError:
        print_error(f"Model '{model_id}' not found in registry")
        raise typer.Exit(1)
    except Exception as e:
        print_error(f"Failed to load model: {e}")
        raise typer.Exit(1)


@app.command("compare")
def compare_models(
    model_a: Annotated[
        str,
        typer.Argument(help="First model ID"),
    ],
    model_b: Annotated[
        str,
        typer.Argument(help="Second model ID"),
    ],
    registry_path: Annotated[
        str,
        typer.Option("--registry", "-r", help="Path to model registry"),
    ] = DEFAULT_REGISTRY_PATH,
) -> None:
    """Compare two models based on their metrics.

    Examples:
        uv run python -m bot.cli model compare ppo_gen_002 ppo_gen_003
    """
    try:
        registry = get_registry(registry_path)
        meta_a = registry.get_metadata(model_a)
        meta_b = registry.get_metadata(model_b)
    except ModelNotFoundError as e:
        print_error(str(e))
        raise typer.Exit(1)

    # Create comparison table
    from rich.table import Table

    table = Table(title=f"Model Comparison: {model_a} vs {model_b}")
    table.add_column("Metric", style="bold")
    table.add_column(model_a, justify="right", style="cyan")
    table.add_column(model_b, justify="right", style="magenta")
    table.add_column("Winner", justify="center")

    metrics = [
        ("Generation", "generation", lambda x: str(x)),
        ("K/D Ratio", "kills_deaths_ratio", lambda x: f"{x:.3f}"),
        ("Win Rate", "win_rate", lambda x: f"{x:.1%}"),
        ("Avg Reward", "average_reward", lambda x: f"{x:.2f}"),
        ("Avg Kills", "average_kills", lambda x: f"{x:.2f}"),
        ("Avg Deaths", "average_deaths", lambda x: f"{x:.2f}"),
        ("Timesteps", "total_timesteps", lambda x: f"{x:,}"),
    ]

    for label, attr, fmt in metrics:
        if attr == "generation":
            val_a = getattr(meta_a, attr)
            val_b = getattr(meta_b, attr)
        else:
            val_a = getattr(meta_a.training_metrics, attr)
            val_b = getattr(meta_b.training_metrics, attr)

        # Determine winner (higher is better except for deaths)
        if attr == "average_deaths":
            winner = model_a if val_a < val_b else (model_b if val_b < val_a else "-")
        elif attr in ("generation", "total_timesteps"):
            winner = "-"
        else:
            winner = model_a if val_a > val_b else (model_b if val_b > val_a else "-")

        # Color the winner
        if winner == model_a:
            winner = f"[cyan]{winner}[/cyan]"
        elif winner == model_b:
            winner = f"[magenta]{winner}[/magenta]"

        table.add_row(label, fmt(val_a), fmt(val_b), winner)

    console.print(table)

    # Overall comparison
    is_a_better = registry.is_better_than(model_a, model_b)
    if is_a_better:
        console.print(f"\n[cyan]{model_a}[/cyan] is better overall (higher K/D ratio)")
    else:
        console.print(
            f"\n[magenta]{model_b}[/magenta] is better overall (higher K/D ratio)"
        )


def _evaluation_opponent(
    opponent: str, registry_path: str, seed: int | None, ticks_per_step: int
) -> Opponent:
    """The opponent a stage or a registry model's ID names, or exit.

    A model plays at its own decision interval, so one whose interval is not a
    multiple of ticks_per_step is refused.
    """
    if opponent in OPPONENT_STAGES:
        return make_opponent(opponent, seed)
    try:
        policies = FrozenPolicies(get_registry(registry_path), "cpu")
        return fixed_model_opponent(policies, opponent, ticks_per_step)
    except ModelNotFoundError:
        print_error(
            f"Unknown opponent '{opponent}': choose one of "
            f"{', '.join(OPPONENT_STAGES)}, or the ID of a model in the registry"
        )
        raise typer.Exit(1)
    except Exception as e:
        print_error(f"Failed to load opponent '{opponent}': {e}")
        raise typer.Exit(1)


def _room_settings(config_path: Path | None) -> RoomSettings:
    """The room settings of --config's training configuration, or exit."""
    if config_path is None:
        return RoomSettings()
    try:
        return OrchestratorConfig.from_yaml(config_path).game_config.room_settings
    except Exception as e:
        print_error(f"Cannot read the room settings of {config_path}: {e}")
        raise typer.Exit(1) from None


def _cause_shares(causes: list[str | None]) -> str:
    """The share of the episodes each cause decided, in one line.

    Draws, and free-for-alls won without a kill, have no cause.
    """
    episodes = max(len(causes), 1)
    return ", ".join(
        f"{cause} {causes.count(cause) / episodes:.1%}"
        for cause in ("arrow", "stomp", "other")
    )


def _opponent_seats(opponent: str, num_opponents: int | None) -> list[str]:
    """Who plays each opponent seat, from --opponent and --num-opponents, or exit."""
    names = [name.strip() for name in opponent.split(",")]
    if any(not name for name in names):
        print_error(f"--opponent has an empty name: '{opponent}'")
        raise typer.Exit(1)
    if len(names) == 1:
        return names * (num_opponents or 1)
    if len(names) > MAX_OPPONENTS:
        print_error(
            f"--opponent names {len(names)} opponents, at most {MAX_OPPONENTS} fit"
        )
        raise typer.Exit(1)
    if num_opponents is not None and num_opponents != len(names):
        print_error(
            f"--opponent names {len(names)} opponents but --num-opponents is "
            f"{num_opponents}"
        )
        raise typer.Exit(1)
    return names


def _model_decision_steps(
    model_id: str, decision_ticks: int, ticks_per_step: int, decision_steps: int | None
) -> int:
    """The server steps per decision a registry model plays at, or exit.

    It plays at the interval its metadata records, which ticks_per_step must
    divide; --decision-steps is for a checkpoint only.
    """
    if decision_steps is not None:
        print_error(
            f"--decision-steps is for a checkpoint path; {model_id} plays at the "
            f"interval it records, {decision_ticks} ticks"
        )
        raise typer.Exit(1)
    if not fits_step(decision_ticks, ticks_per_step):
        print_error(
            str(DecisionIntervalError(model_id, decision_ticks, ticks_per_step))
        )
        raise typer.Exit(1)
    return decision_ticks // ticks_per_step


def _checkpoint_decision_steps(decision_steps: int | None, ticks_per_step: int) -> int:
    """The server steps per decision a checkpoint plays at, or exit.

    Nothing records a checkpoint's interval, so it is --decision-steps (default
    1), whose decision may not exceed MAX_TICKS_PER_STEP ticks.
    """
    steps = decision_steps or 1
    if ticks_per_step * steps > MAX_TICKS_PER_STEP:
        print_error(
            f"--decision-steps {steps} at --ticks-per-step {ticks_per_step} is a "
            f"decision every {ticks_per_step * steps} ticks, above the "
            f"{MAX_TICKS_PER_STEP} (1 s) a model can be trained at"
        )
        raise typer.Exit(1)
    return steps


@app.command("evaluate")
def evaluate_model(
    model_id: Annotated[
        str,
        typer.Argument(
            help="Model ID to evaluate, or the path of an SB3 checkpoint (.zip)"
        ),
    ],
    episodes: Annotated[
        int,
        typer.Option(
            "--episodes", "-e", min=1, help="Number of one-life evaluation episodes"
        ),
    ] = 100,
    server_url: Annotated[
        str,
        typer.Option(
            "--server",
            "-s",
            help="Game server URL (the server needs TRAINING_STEP_API_ENABLED=true)",
        ),
    ] = DEFAULT_HTTP_URL,
    registry_path: Annotated[
        str,
        typer.Option("--registry", "-r", help="Path to model registry"),
    ] = DEFAULT_REGISTRY_PATH,
    max_steps: Annotated[
        int,
        typer.Option("--max-steps", min=1, help="Maximum server steps per episode"),
    ] = 750,
    ticks_per_step: Annotated[
        int,
        typer.Option(
            "--ticks-per-step",
            min=1,
            max=MAX_TICKS_PER_STEP,
            help="20 ms ticks per server step",
        ),
    ] = DEFAULT_TICKS_PER_STEP,
    decision_steps: Annotated[
        int | None,
        typer.Option(
            "--decision-steps",
            min=1,
            max=MAX_TICKS_PER_STEP,
            help="Server steps per decision of a checkpoint (default 1). A registry "
            "model plays at the interval it records, which --ticks-per-step must "
            "divide",
        ),
    ] = None,
    seed: Annotated[
        int | None,
        typer.Option(
            "--seed",
            min=0,
            help="Seed for the rooms, the opponent and the sampled actions",
        ),
    ] = None,
    opponent: Annotated[
        str,
        typer.Option(
            "--opponent",
            "-o",
            help=f"Opponent: {' or '.join(OPPONENT_STAGES)}, or a registry model's ID. "
            "A comma-separated list names one opponent per seat of a free-for-all, "
            "e.g. ppo_gen_001,ppo_gen_002",
        ),
    ] = "stationary",
    num_opponents: Annotated[
        int | None,
        typer.Option(
            "--num-opponents",
            min=1,
            max=MAX_OPPONENTS,
            help="Opponents in each room (default: 1, or as many as --opponent "
            "lists). With more than one it is a free-for-all, which the last one "
            "standing wins",
        ),
    ] = None,
    num_envs: Annotated[
        int,
        typer.Option(
            "--num-envs",
            "-n",
            min=1,
            help="Evaluation rooms played together (episodes are shared evenly)",
        ),
    ] = 4,
    config_path: Annotated[
        Path | None,
        typer.Option(
            "--config",
            "-c",
            help="Training configuration whose room settings the rooms are created "
            "with (game_config: maps, items, sudden death, disabled features); "
            "default: the default map with none of them",
        ),
    ] = None,
) -> None:
    """Evaluate a model on the stepped environment against a stage or a model.

    Plays one-life episodes, sampling actions from the policy. Prints the
    wins, losses and draws, the win rate and the decisive win rate (draws left
    out) with their 95% Wilson intervals, the wins and losses by arrow and by
    stomp, the losses to a death nobody was credited with (other), a
    free-for-all's wins without a kill, the share of the episodes each cause
    decided, the trades, the agent's shots, catches, dashes, and arrow and item
    pickups per episode, and kills, deaths and rewards.

    --config takes the room settings of a training configuration, so a model
    is evaluated on the maps, items and hazards it trained on.

    A registry model plays at the decision interval its metadata records, in
    steps of --ticks-per-step, which must divide it; a checkpoint plays every
    --decision-steps server steps. Opponent models play at their own intervals.
    The interval played at is printed.

    Examples:
        uv run python -m bot.cli model evaluate ppo_gen_003 --episodes 100
        uv run python -m bot.cli model evaluate ppo_gen_003 --opponent rule_based
        uv run python -m bot.cli model evaluate ppo_gen_003 --opponent ppo_gen_000
        uv run python -m bot.cli model evaluate ppo_gen_003 --opponent ppo_gen_000 --num-opponents 2
        uv run python -m bot.cli model evaluate ppo_gen_003 --opponent ppo_gen_001,ppo_gen_002
        uv run python -m bot.cli model evaluate .training_runs/abc123/checkpoints/checkpoint_2000000.zip
        uv run python -m bot.cli model evaluate checkpoint_2000000.zip --decision-steps 3
        uv run python -m bot.cli model evaluate ppo_gen_003 --opponent rule_based --config config/training.yaml
    """
    room_settings = _room_settings(config_path)
    seats = _opponent_seats(opponent, num_opponents)
    num_opponents = len(seats)
    opponent_players = [
        _evaluation_opponent(
            name, registry_path, None if seed is None else seed + seat, ticks_per_step
        )
        for seat, name in enumerate(seats)
    ]

    checkpoint = Path(model_id)
    try:
        if checkpoint.is_file():
            if not is_sb3_checkpoint(checkpoint):
                print_error(
                    f"Checkpoint {checkpoint} predates the SB3 format and cannot "
                    "be evaluated"
                )
                raise typer.Exit(1)
            steps_per_decision = _checkpoint_decision_steps(
                decision_steps, ticks_per_step
            )
            check_checkpoint_spaces(checkpoint)
            model = PPO.load(checkpoint, device="cpu", seed=seed)
        elif checkpoint.suffix == ".zip" or "/" in model_id or "\\" in model_id:
            # Model IDs hold neither, so this was meant as a path.
            print_error(f"Checkpoint not found: {model_id}")
            raise typer.Exit(1)
        else:
            registry = get_registry(registry_path)
            model, metadata = registry.get_sb3_model(model_id, device="cpu", seed=seed)
            steps_per_decision = _model_decision_steps(
                model_id, metadata.decision_ticks, ticks_per_step, decision_steps
            )
    except typer.Exit:
        raise
    except ModelNotFoundError:
        print_error(f"Model '{model_id}' not found in registry")
        raise typer.Exit(1)
    except Exception as e:
        print_error(f"Failed to load model: {e}")
        raise typer.Exit(1)

    console.print(f"[bold]Evaluating:[/bold] {model_id}")
    console.print(f"[bold]Steps trained:[/bold] {model.num_timesteps:,}")
    console.print(
        f"[bold]Decision interval:[/bold] "
        f"{TICK_MS * ticks_per_step * steps_per_decision} ms "
        f"({steps_per_decision} x {ticks_per_step} ticks)"
    )
    console.print(f"[bold]Opponent:[/bold] {seats_label(seats)}")
    console.print(f"[bold]Room settings:[/bold] {room_settings.describe()}")
    console.print(f"[bold]Episodes:[/bold] {episodes}")
    console.print()

    env = SteppedVecEnv(
        num_envs=min(num_envs, episodes),
        http_url=server_url,
        seed=seed,
        ticks_per_step=ticks_per_step,
        decision_steps=steps_per_decision,
        max_episode_steps=max_steps,
        termination_config=(
            TerminationConfig.one_life(max_steps)
            if num_opponents == 1
            else TerminationConfig.last_one_standing(num_opponents, max_steps)
        ),
        opponent=opponent_players[0],
        extra_opponents=opponent_players[1:],
        room_settings=room_settings,
        room_name_prefix="Evaluation",
        player_name="EvalBot",
    )
    try:
        with console.status("[cyan]Running evaluation..."):
            result = run_policy_episodes(model, env, episodes)
    except Exception as e:
        print_error(f"Evaluation failed: {e}")
        raise typer.Exit(1)
    finally:
        env.close()

    metrics = result.summary()
    play = result.play_counts()

    from rich.table import Table

    table = Table(title="Evaluation Results")
    table.add_column("Metric", style="bold")
    table.add_column("Value", justify="right", style="cyan")

    table.add_row("Episodes", str(metrics["episodes"]))
    table.add_row("Wins", str(metrics["wins"]))
    table.add_row("Losses", str(metrics["losses"]))
    table.add_row("Draws", str(metrics["draws"]))
    table.add_row("Win Rate", f"{metrics['win_rate']:.3f}")
    table.add_row(
        "Win Rate 95% CI",
        f"{metrics['win_rate_low']:.3f} to {metrics['win_rate_high']:.3f}",
    )
    table.add_row("Decisive Win Rate", f"{metrics['decisive_win_rate']:.3f}")
    table.add_row(
        "Decisive Win Rate 95% CI",
        f"{metrics['decisive_win_rate_low']:.3f} to "
        f"{metrics['decisive_win_rate_high']:.3f}",
    )
    table.add_row("Wins by Arrow", str(play.wins_by_arrow))
    table.add_row("Wins by Stomp", str(play.wins_by_stomp))
    if num_opponents > 1:
        table.add_row("Wins without a Kill", str(play.wins_without_kill))
    table.add_row("Losses by Arrow", str(play.losses_by_arrow))
    table.add_row("Losses by Stomp", str(play.losses_by_stomp))
    table.add_row("Losses by Other", str(play.losses_by_other))
    table.add_row("Cause Shares", _cause_shares(result.causes))
    table.add_row("Trades", str(play.trades))
    table.add_row("Avg Shots", f"{play.avg_shots:.2f}")
    table.add_row("Avg Catches", f"{play.avg_catches:.2f}")
    table.add_row("Avg Dashes", f"{play.avg_dashes:.2f}")
    table.add_row("Avg Arrow Pickups", f"{play.avg_arrow_pickups:.2f}")
    table.add_row("Avg Item Pickups", f"{play.avg_item_pickups:.2f}")
    table.add_row("Kills", str(metrics["total_kills"]))
    table.add_row("Deaths", str(metrics["total_deaths"]))
    table.add_row("Avg Kills", f"{metrics['avg_kills']:.2f}")
    table.add_row("Avg Deaths", f"{metrics['avg_deaths']:.2f}")
    table.add_row("K/D Ratio", f"{metrics['kd_ratio']:.2f}")
    table.add_row("Avg Reward", f"{metrics['avg_reward']:.2f}")
    table.add_row("Std Reward", f"{metrics['std_reward']:.2f}")
    table.add_row("Avg Episode Length", f"{metrics['avg_length']:.1f}")

    console.print(table)


GATE_EXIT_PASS = 0
GATE_EXIT_FAIL = 1
GATE_EXIT_ERROR = 2


def _gate_error(message: str) -> typer.Exit:
    """Print a gate error, and the exit for it."""
    print_plain_error(message)
    return typer.Exit(GATE_EXIT_ERROR)


def _gate_table(results: list[CellResult], not_run: list[GateCell]) -> Table:
    """The gate's cells: each one run, then each one not run."""
    table = Table(title="Champion Gate")
    table.add_column("Cell", style="bold", no_wrap=True)
    table.add_column("Opponents")
    for name in ("Episodes", "Wins", "Losses", "Draws"):
        table.add_column(name, justify="right")
    table.add_column("Rate", justify="right")
    table.add_column("Lower Bound", justify="right")
    table.add_column("Threshold", justify="right")
    table.add_column("Result")
    styles = {"pass": "green", "fail": "red", "skipped": "yellow"}
    for result in results:
        cell = result.cell
        table.add_row(
            cell.name,
            evaluation_label(cell.opponents, ITSELF if cell.team else None),
            str(result.episodes),
            str(result.wins),
            str(result.losses),
            str(result.draws),
            f"{result.rate:.3f} {cell.rate_kind}",
            f"{result.lower_bound:.3f}",
            f"{cell.threshold:.2f}",
            f"[{styles[result.outcome]}]{result.outcome}[/{styles[result.outcome]}]",
        )
    for cell in not_run:
        table.add_row(
            cell.name,
            evaluation_label(cell.opponents, ITSELF if cell.team else None),
            "" if cell.episodes is None else str(cell.episodes),
            "",
            "",
            "",
            cell.rate_kind,
            "",
            f"{cell.threshold:.2f}",
            "not run",
        )
    return table


@app.command("gate")
def gate_model(
    model_id: Annotated[str, typer.Argument(help="Registry ID of the model to gate")],
    config_path: Annotated[
        Path,
        typer.Option(
            "--config",
            "-c",
            help="Gate config (YAML): thresholds, episodes, scenarios, rooms",
        ),
    ],
    registry_path: Annotated[
        str,
        typer.Option("--registry", "-r", help="Path to model registry"),
    ] = DEFAULT_REGISTRY_PATH,
    previous: Annotated[
        str,
        typer.Option(
            "--previous",
            "-p",
            help="The previous champions' IDs, newest first, comma-separated (at "
            "most 3); none for champion 0",
        ),
    ] = "",
    server_url: Annotated[
        str,
        typer.Option(
            "--server",
            "-s",
            help="Game server URL (the server needs TRAINING_STEP_API_ENABLED=true)",
        ),
    ] = DEFAULT_HTTP_URL,
    report_path: Annotated[
        Path | None,
        typer.Option("--report", help="Write the cells and the result as JSON here"),
    ] = None,
) -> None:
    """Run the champion gate on a model: the cells it must all pass to become the
    next champion.

    Plays the rule-based cell, then against the previous champions (newest
    first) the previous, older, crowd and mixed crowd cells, then judges the main
    cell's episodes per map and per switch. Each cell compares the 95% Wilson
    lower bound of its rate with its threshold; the gate stops at the first cell
    that fails. Prints every cell, and the cells not run. Records nothing in the
    registry.

    Exits 0 when the gate passes, 1 when it fails and 2 on an error.

    Examples:
        uv run python -m bot.cli model gate ppo_gen_005 --config gate.yaml
        uv run python -m bot.cli model gate ppo_gen_005 --previous ppo_gen_004,ppo_gen_003 --config gate.yaml --report gate.json
    """
    config, previous_ids = _gate_inputs(config_path, model_id, previous)
    gate, player = _set_up_gate(
        registry_path, model_id, previous_ids, config, server_url
    )
    _print_gate_header(model_id, previous_ids, config, gate, player)
    try:
        result = gate.run(model_id, previous_ids, on_cell=_print_cell_progress)
    except Exception as e:
        raise _gate_error(f"The gate failed to run: {e}") from None

    console.print()
    console.print(_gate_table(result.cells, result.not_run))
    if report_path is not None:
        _write_gate_report(report_path, result)
    if result.passed:
        console.print(f"[bold green]Gate passed:[/bold green] {model_id}")
        raise typer.Exit(GATE_EXIT_PASS)
    failed = result.cells[-1].cell.name
    console.print(f"[bold red]Gate failed:[/bold red] {model_id}, at the {failed} cell")
    raise typer.Exit(GATE_EXIT_FAIL)


def _gate_inputs(
    config_path: Path, model_id: str, previous: str
) -> tuple[GateConfig, list[str]]:
    """The gate config and the previous champions' IDs, or exit 2."""
    try:
        config = load_gate_config(config_path)
    except (GateConfigError, OSError) as e:
        raise _gate_error(f"Cannot read the gate config: {e}") from None
    previous_ids = [p.strip() for p in previous.split(",")] if previous else []
    try:
        check_previous(model_id, previous_ids)
    except ValueError as e:
        raise _gate_error(f"--previous: {e}") from None
    return config, previous_ids


def _set_up_gate(
    registry_path: str,
    model_id: str,
    previous_ids: list[str],
    config: GateConfig,
    server_url: str,
) -> tuple[ChampionGate, EnvCellPlayer]:
    """Load the models and read the server's maps, before any room is created,
    or exit 2."""
    try:
        player = load_gate_player(
            get_registry(registry_path),
            model_id,
            previous_ids,
            config,
            server_url,
            SteppedVecEnv,
        )
    except ModelNotFoundError as e:
        raise _gate_error(str(e)) from None
    except Exception as e:
        raise _gate_error(f"Cannot load the models: {e}") from None
    try:
        layouts = server_layouts(server_url, SteppedVecEnv)
        return ChampionGate(config, layouts, player), player
    except Exception as e:
        raise _gate_error(f"Cannot set up the gate: {e}") from None


def _print_gate_header(
    model_id: str,
    previous_ids: list[str],
    config: GateConfig,
    gate: ChampionGate,
    player: EnvCellPlayer,
) -> None:
    """What the gate plays: the models, the interval and the scenarios."""
    console.print(f"[bold]Gating:[/bold] {model_id}")
    console.print(
        f"[bold]Previous champions:[/bold] {', '.join(previous_ids) or 'none (champion 0)'}"
    )
    console.print(
        f"[bold]Decision interval:[/bold] "
        f"{TICK_MS * config.ticks_per_step * player.decision_steps} ms "
        f"({player.decision_steps} x {config.ticks_per_step} ticks)"
    )
    console.print(
        f"[bold]Scenarios:[/bold] {sum(len(s) for s in gate.scenarios.values())} "
        f"on {len(gate.maps)} maps ({', '.join(gate.maps)})"
    )
    console.print()


def _print_cell_progress(result: CellResult) -> None:
    """One line for a cell as it is judged."""
    console.print(
        f"  {result.cell.name}: {result.outcome} (lower bound "
        f"{result.lower_bound:.3f}, threshold {result.cell.threshold:.2f}, "
        f"{result.episodes} episodes)"
    )


def _write_gate_report(report_path: Path, result: GateResult) -> None:
    """Write the gate's result as JSON, or exit 2."""
    try:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(result.to_dict(), indent=2) + "\n")
    except OSError as e:
        raise _gate_error(f"Cannot write the report: {e}") from None


BALANCE_EXIT_BALANCED = 0
BALANCE_EXIT_UNBALANCED = 1
BALANCE_EXIT_ERROR = 2

_VERDICT_STYLES = {
    "on_target": "green",
    "too_high": "red",
    "too_low": "red",
    "inconclusive": "yellow",
}


@app.command("balance")
def balance_command(
    config_path: Annotated[
        Path,
        typer.Option(
            "--config",
            "-c",
            help="Balance config (YAML): targets, tolerance, episodes, scenarios, "
            "rooms",
        ),
    ],
    registry_path: Annotated[
        str,
        typer.Option("--registry", "-r", help="Path to the champions registry"),
    ] = DEFAULT_REGISTRY_PATH,
    easy: Annotated[
        str | None,
        typer.Option("--easy", help="The easy champion to play (default: the newest)"),
    ] = None,
    medium: Annotated[
        str | None,
        typer.Option(
            "--medium", help="The medium champion to play (default: the newest)"
        ),
    ] = None,
    hard: Annotated[
        str | None,
        typer.Option("--hard", help="The hard champion to play (default: the newest)"),
    ] = None,
    server_url: Annotated[
        str,
        typer.Option(
            "--server",
            "-s",
            help="Game server URL (the server needs TRAINING_STEP_API_ENABLED=true)",
        ),
    ] = DEFAULT_HTTP_URL,
    report_path: Annotated[
        Path | None,
        typer.Option(
            "--report",
            help="Write the pairings, signals and recommendations as JSON here",
        ),
    ] = None,
) -> None:
    """Play the easy, medium and hard champions against each other and say which
    difficulties to change.

    Plays the configured pairings 1v1 (medium-easy, hard-medium, hard-easy),
    each from both sides, and compares the 95% Wilson interval of the harder
    bot's decisive win rate with the pairing's band: on_target, too_high,
    too_low or inconclusive. An episode goes to the bot alive when the other
    died; both dying in one step, and the step limit, are draws. Prints each
    pairing as it ends, then a table, each difficulty's signal and what to do
    next: train or downgrade a difficulty, raise episodes, or nothing. Starts no
    training and records nothing in the registry.

    Each difficulty plays its newest champion in the registry, or the one its
    option names.

    Exits 0 when every pairing is on target, 1 otherwise and 2 on an error.

    Examples:
        uv run python -m bot.cli model balance --config config/balance.yaml --registry runs/champions
        uv run python -m bot.cli model balance --config config/balance.yaml --registry runs/champions --medium ppo_gen_004 --report balance.json
    """
    config = _balance_config(config_path)
    registry = get_registry(registry_path)
    try:
        models = select_models(
            registry,
            config.pairings(),
            {"easy": easy, "medium": medium, "hard": hard},
        )
    except BalanceError as e:
        raise _balance_error(str(e)) from None
    evaluation = _set_up_balance(registry, models, config, server_url)
    _print_balance_header(models, config, evaluation)
    try:
        result = evaluation.run(on_pairing=_print_pairing_progress)
    except Exception as e:
        raise _balance_error(f"The balance evaluation failed: {e}") from None

    console.print()
    console.print(_balance_table(result.pairings))
    _print_balance_judgement(result)
    if report_path is not None:
        _write_balance_report(report_path, result)
    raise typer.Exit(
        BALANCE_EXIT_BALANCED if result.balanced else BALANCE_EXIT_UNBALANCED
    )


def _balance_error(message: str) -> typer.Exit:
    """Print a balance evaluation error, and the exit for it."""
    print_plain_error(message)
    return typer.Exit(BALANCE_EXIT_ERROR)


def _balance_config(config_path: Path) -> BalanceConfig:
    """The balance config, or exit 2."""
    try:
        return load_balance_config(config_path)
    except (BalanceConfigError, OSError) as e:
        raise _balance_error(f"Cannot read the balance config: {e}") from None


def _set_up_balance(
    registry: ModelRegistry,
    models: dict[Difficulty, BalanceModel],
    config: BalanceConfig,
    server_url: str,
) -> BalanceEvaluation:
    """Load the champions and read the server's maps, before any room is
    created, or exit 2."""
    try:
        player = load_balance_player(
            registry, models, config, server_url, SteppedVecEnv
        )
    except Exception as e:
        raise _balance_error(f"Cannot load the champions: {e}") from None
    try:
        layouts = server_layouts(server_url, SteppedVecEnv)
        return BalanceEvaluation(config, layouts, models, player)
    except Exception as e:
        raise _balance_error(f"Cannot set up the balance evaluation: {e}") from None


def _print_balance_header(
    models: dict[Difficulty, BalanceModel],
    config: BalanceConfig,
    evaluation: BalanceEvaluation,
) -> None:
    """What the evaluation plays: the champions, the pairings and the scenarios."""
    for difficulty in played_difficulties(config.pairings()):
        model = models[difficulty]
        console.print(
            f"[bold]{difficulty.capitalize()}:[/bold] {model.model_id} (champion "
            f"{model.champion}, a decision every {TICK_MS * model.decision_ticks} ms)"
        )
    console.print(
        f"[bold]Pairings:[/bold] "
        f"{', '.join(f'{p.name} {p.target:.2f}' for p in config.pairings())}, "
        f"+/- {config.tolerance:.2f}"
    )
    console.print(
        f"[bold]Episodes:[/bold] {config.episodes} per pairing, "
        f"{config.episodes // 2} from each side"
    )
    console.print(
        f"[bold]Scenarios:[/bold] "
        f"{sum(len(s) for s in evaluation.scenarios.values())} on "
        f"{len(evaluation.maps)} maps ({', '.join(evaluation.maps)})"
    )
    console.print()


def _print_pairing_progress(result: PairingResult) -> None:
    """One line for a pairing as it ends."""
    low, high = result.interval
    console.print(
        f"  {result.pairing.name}: {result.verdict} (rate {result.rate:.3f}, "
        f"interval {low:.3f} to {high:.3f}, target {result.pairing.target:.2f}, "
        f"{result.wins} wins, {result.losses} losses, {result.draws} draws)"
    )


def _balance_table(results: list[PairingResult]) -> Table:
    """Every pairing's counts, rate, interval, target and verdict."""
    table = Table(title="Balance Evaluation")
    table.add_column("Pairing", style="bold", no_wrap=True)
    table.add_column("Models")
    for name in ("Episodes", "Wins", "Losses", "Draws", "Rate"):
        table.add_column(name, justify="right")
    table.add_column("Interval", justify="right")
    table.add_column("Target", justify="right")
    table.add_column("Verdict")
    for result in results:
        low, high = result.interval
        style = _VERDICT_STYLES[result.verdict]
        table.add_row(
            result.pairing.name,
            f"{result.harder_model} vs {result.easier_model}",
            str(result.episodes),
            str(result.wins),
            str(result.losses),
            str(result.draws),
            f"{result.rate:.3f}",
            f"{low:.3f} to {high:.3f}",
            f"{result.pairing.target:.2f} +/- {result.pairing.tolerance:.2f}",
            f"[{style}]{result.verdict}[/{style}]",
        )
    return table


def _print_balance_judgement(result: BalanceResult) -> None:
    """The signals, the recommendation and the next step."""
    console.print(
        "[bold]Signals:[/bold] "
        + ", ".join(f"{d} {s:+.2f}" for d, s in result.signals.items())
        + " (positive: too strong, negative: too weak)"
    )
    recommendation = result.recommendation
    if recommendation.contradictory:
        console.print(
            "[bold]Recommendation:[/bold] no single change: the pairings "
            "contradict each other"
        )
    for action in recommendation.actions:
        label = "Alternative" if action.alternative else "Recommendation"
        console.print(f"[bold]{label}:[/bold] {action.describe()}")
    console.print(f"[bold]Next:[/bold] {result.next_step()}")


def _write_balance_report(report_path: Path, result: BalanceResult) -> None:
    """Write the evaluation's result as JSON, or exit 2."""
    try:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(result.to_dict(), indent=2) + "\n")
    except OSError as e:
        raise _balance_error(f"Cannot write the report: {e}") from None


@app.command("hiding-test")
def hiding_test_command(
    model_id: Annotated[str, typer.Argument(help="Registry ID of the model to test")],
    group: Annotated[
        list[str] | None,
        typer.Option(
            "--group",
            "-g",
            help="Input group to hide, repeatable (default: every group); one of "
            f"{', '.join(INPUT_GROUPS)}. nothing, the baseline, is always played",
        ),
    ] = None,
    episodes: Annotated[
        int,
        typer.Option("--episodes", "-e", help="Matches per group, at least 1"),
    ] = DEFAULT_EPISODES,
    num_envs: Annotated[
        int,
        typer.Option("--num-envs", "-n", min=1, help="The most rooms played at once"),
    ] = DEFAULT_NUM_ENVS,
    seed: Annotated[
        int,
        typer.Option(
            "--seed",
            min=0,
            help="Seed for the scenarios, the rooms and the sampled actions",
        ),
    ] = 0,
    item_drop_interval_sec: Annotated[
        int | None,
        typer.Option(
            "--item-drop-interval-sec",
            min=1,
            max=MAX_ITEM_DROP_INTERVAL_SEC,
            help="Seconds between an item taken and the next one (default: the "
            "server's 10)",
        ),
    ] = None,
    registry_path: Annotated[
        str,
        typer.Option("--registry", "-r", help="Path to model registry"),
    ] = DEFAULT_REGISTRY_PATH,
    server_url: Annotated[
        str,
        typer.Option(
            "--server",
            "-s",
            help="Game server URL (the server needs TRAINING_STEP_API_ENABLED=true)",
        ),
    ] = DEFAULT_HTTP_URL,
    report_path: Annotated[
        Path | None,
        typer.Option("--report", help="Write the settings and the table as JSON here"),
    ] = None,
) -> None:
    """Show which inputs a model uses: play it against itself with one input group
    of its observation hidden at a time.

    Plays one-life 1v1 matches on every map and scenario against an unmodified copy
    of the model. Per input group, prints the decisive win rate with its 95% Wilson
    interval, its difference from the row that hides nothing with Newcombe's 95%
    interval, and how much the mechanics came up. A group whose difference lies
    below 0 is one the model uses; one whose interval holds 0 may still be used.
    Records nothing in the registry.

    Examples:
        uv run python -m bot.cli model hiding-test ppo_gen_002 --registry models
        uv run python -m bot.cli model hiding-test ppo_gen_002 --registry models --group items --group powers --report hiding.json
    """
    if episodes < 1:
        # Checked here because typer's own message leaves out the value.
        raise _hiding_test_error(f"--episodes must be at least 1, got {episodes}")
    config = HidingTestConfig(
        episodes=episodes,
        num_envs=num_envs,
        seed=seed,
        item_drop_interval_sec=item_drop_interval_sec,
    )
    try:
        groups = select_groups(group or [])
    except ValueError as e:
        raise _hiding_test_error(str(e)) from None
    test = _set_up_hiding_test(registry_path, model_id, config, server_url)
    _print_hiding_test_header(test, groups)
    try:
        rows = test.run(groups, on_row=_print_group_progress)
    except Exception as e:
        raise _hiding_test_error(f"The hiding test failed: {e}") from None

    console.print()
    console.print(_hiding_test_table(rows))
    console.print(_mechanics_table(rows))
    if report_path is not None:
        _write_hiding_test_report(report_path, test, rows)


def _hiding_test_error(message: str) -> typer.Exit:
    """Print a hiding test error, and the exit for it."""
    print_plain_error(message)
    return typer.Exit(1)


def _set_up_hiding_test(
    registry_path: str, model_id: str, config: HidingTestConfig, server_url: str
) -> HidingTest:
    """Load the model and read the server's maps, before any room is created, or
    exit."""
    try:
        model = load_hiding_test_model(get_registry(registry_path), model_id, config)
    except ModelNotFoundError as e:
        raise _hiding_test_error(str(e)) from None
    except Exception as e:
        raise _hiding_test_error(f"Cannot load the model: {e}") from None
    try:
        layouts = server_layouts(server_url, SteppedVecEnv)
        return HidingTest(config, layouts, model, server_url, SteppedVecEnv)
    except Exception as e:
        raise _hiding_test_error(f"Cannot set up the hiding test: {e}") from None


def _print_hiding_test_header(test: HidingTest, groups: list[str]) -> None:
    """What the test plays: the model, the groups and the scenarios."""
    config = test.config
    steps = test.model.decision_steps
    interval = config.item_drop_interval_sec
    console.print(f"[bold]Hiding test:[/bold] {test.model.model_id} against itself")
    console.print(f"[bold]Groups:[/bold] {', '.join(groups)}")
    console.print(
        f"[bold]Decision interval:[/bold] "
        f"{TICK_MS * config.ticks_per_step * steps} ms "
        f"({steps} x {config.ticks_per_step} ticks)"
    )
    console.print(f"[bold]Matches:[/bold] {config.episodes} per group")
    console.print(f"[bold]Seed:[/bold] {config.seed}")
    console.print(
        f"[bold]Item drop interval:[/bold] "
        f"{'the server default' if interval is None else f'{interval} s'}"
    )
    console.print(
        f"[bold]Scenarios:[/bold] {sum(len(s) for s in test.scenarios.values())} "
        f"on {len(test.scenarios)} maps ({', '.join(test.scenarios)})"
    )
    console.print()


def _print_group_progress(row: GroupRow) -> None:
    """One line for a group as its matches end."""
    result = row.result
    console.print(
        f"  {result.group}: {result.wins} wins, {result.losses} losses, "
        f"{result.draws} draws"
    )


def _hiding_test_table(rows: list[GroupRow]) -> Table:
    """Every group's win rate and its difference from `nothing`. It fits in 80
    columns, the width of redirected output, so that no number is cut short."""
    table = Table(
        title="Hiding Test",
        caption="Decisive win rate against an unmodified copy in %, and its "
        "difference from hiding nothing in points, with 95% intervals",
        pad_edge=False,
    )
    table.add_column("Hidden", style="bold", no_wrap=True)
    for name in (
        "Matches",
        "Win\nRate",
        "Interval",
        "Difference",
        "Difference\nInterval",
    ):
        table.add_column(name, justify="right")
    for row in rows:
        result = row.result
        low, high = result.interval
        difference, difference_interval = "", ""
        if row.difference is not None and row.difference_interval is not None:
            difference = f"{100 * row.difference:+.1f}"
            difference_interval = " to ".join(
                f"{100 * bound:+.1f}" for bound in row.difference_interval
            )
        table.add_row(
            result.group,
            str(result.matches),
            f"{100 * result.rate:.1f}",
            f"{100 * low:.1f} to {100 * high:.1f}",
            difference,
            difference_interval,
        )
    return table


def _mechanics_table(rows: list[GroupRow]) -> Table:
    """How long every group's matches were and how much the mechanics came up."""
    table = Table(
        title="How Much the Mechanics Came Up",
        caption="Item in Room and Item Held are shares of the model's decisions",
    )
    table.add_column("Hidden", style="bold", no_wrap=True)
    for name in (
        "Median\nMatch",
        "At Step\nLimit",
        "Pickups\n/min",
        "Item in\nRoom",
        "Item\nHeld",
    ):
        table.add_column(name, justify="right")
    for row in rows:
        result = row.result
        table.add_row(
            result.group,
            f"{result.median_match_sec:.1f} s",
            f"{result.step_limit_share:.1%}",
            f"{result.item_pickups_per_min:.2f}",
            f"{result.item_in_room_share:.1%}",
            f"{result.item_held_share:.1%}",
        )
    return table


def _write_hiding_test_report(
    report_path: Path, test: HidingTest, rows: list[GroupRow]
) -> None:
    """Write the run as JSON, or exit."""
    try:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(test.report(rows), indent=2) + "\n")
    except OSError as e:
        raise _hiding_test_error(f"Cannot write the report: {e}") from None


@app.command("delete")
def delete_model(
    model_id: Annotated[
        str,
        typer.Argument(help="Model ID to delete"),
    ],
    registry_path: Annotated[
        str,
        typer.Option("--registry", "-r", help="Path to model registry"),
    ] = DEFAULT_REGISTRY_PATH,
    force: Annotated[
        bool,
        typer.Option("--force", "-f", help="Skip confirmation"),
    ] = False,
) -> None:
    """Delete a model from the registry.

    Examples:
        uv run python -m bot.cli model delete ppo_gen_000
        uv run python -m bot.cli model delete ppo_gen_000 --force
    """
    try:
        registry = get_registry(registry_path)
        metadata = registry.get_metadata(model_id)
    except ModelNotFoundError:
        print_error(f"Model '{model_id}' not found in registry")
        raise typer.Exit(1)

    if not force:
        console.print(f"[bold]Model:[/bold] {model_id}")
        console.print(f"[bold]Generation:[/bold] {metadata.generation}")
        console.print(
            f"[bold]K/D Ratio:[/bold] {metadata.training_metrics.kills_deaths_ratio:.2f}"
        )
        console.print()

        confirm = typer.confirm("Are you sure you want to delete this model?")
        if not confirm:
            console.print("Cancelled")
            return

    if registry.delete_model(model_id):
        print_success(f"Model '{model_id}' deleted")
    else:
        print_error(f"Failed to delete model '{model_id}'")
        raise typer.Exit(1)


@app.command("export")
def export_model(
    model_id: Annotated[
        str,
        typer.Argument(help="Model ID to export"),
    ],
    output: Annotated[
        Path,
        typer.Option("--output", "-o", help="Output file path"),
    ],
    registry_path: Annotated[
        str,
        typer.Option("--registry", "-r", help="Path to model registry"),
    ] = DEFAULT_REGISTRY_PATH,
) -> None:
    """Export a model to a standalone checkpoint file.

    Examples:
        uv run python -m bot.cli model export ppo_gen_003 --output exported_model.zip
    """
    import shutil

    try:
        registry = get_registry(registry_path)
        metadata = registry.get_metadata(model_id)
    except ModelNotFoundError:
        print_error(f"Model '{model_id}' not found in registry")
        raise typer.Exit(1)

    # Get the checkpoint path from the registry
    source_path = Path(registry_path) / metadata.checkpoint_path

    if not source_path.exists():
        print_error(f"Checkpoint file not found: {source_path}")
        raise typer.Exit(1)

    # Copy to output location
    output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_path, output)

    print_success(f"Model exported to {output}")


@app.command("copy")
def copy_model(
    model_id: Annotated[
        str,
        typer.Argument(help="Model ID to copy"),
    ],
    target_path: Annotated[
        str,
        typer.Option("--to", "-t", help="Path to the registry to copy it to"),
    ],
    registry_path: Annotated[
        str,
        typer.Option("--registry", "-r", help="Path to model registry"),
    ] = DEFAULT_REGISTRY_PATH,
) -> None:
    """Copy a model to another registry, under the same ID.

    Examples:
        uv run python -m bot.cli model copy ppo_gen_003 --registry ./model_registry --to ./models
    """
    try:
        get_registry(registry_path).copy_model(model_id, get_registry(target_path))
    except ModelNotFoundError:
        print_error(f"Model '{model_id}' not found in registry")
        raise typer.Exit(1)
    except Exception as e:
        print_error(f"Failed to copy model: {e}")
        raise typer.Exit(1)

    print_success(f"Model '{model_id}' copied to {target_path}")
