"""Run the champion pipeline for one difficulty: champion after champion.

A challenger run (a lineup trainer run) of the difficulty named by --difficulty
trains until a snapshot passes the champion gate, which is promoted into
<out>/champions/ with its difficulty and number, and the next run starts from it.
The lineage ends after its champions per lineage, or when a run spends its budget
without a pass. The code is `bot.training.champion_pipeline`; this script only
parses the arguments.

Usage, from bot2/, against a server with TRAINING_STEP_API_ENABLED=true:

    uv run python scripts/train_pipeline.py config/pipeline.yaml --difficulty easy \\
        --url http://localhost:<port> --out checkpoints/pipeline

The difficulty must be one the config lists. Runs of different difficulties may
share --out at the same time, each against its own game server: they share its
champions registry, and each keeps its state, lock and STOP file in
<out>/<difficulty>/. A file named STOP there stops that difficulty's current run,
which saves a checkpoint, and its pipeline after it. Remove it and continue with
--resume. Raise the config's recipe_version when the settings its models are trained
with change: a lineage refuses changed settings under the same version.

Exits 0 when the lineage has its champion 0, 1 when it ended without one, 2 on an
error in the config, the arguments or the output directory, and 3 when stopped.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("config", type=Path, help="The pipeline config (YAML)")
    parser.add_argument(
        "--difficulty",
        required=True,
        choices=("easy", "medium", "hard"),
        help="The difficulty whose lineage this run trains; the config must list it",
    )
    parser.add_argument(
        "--url",
        required=True,
        action="append",
        help="Game server's base URL; repeat it to share the workers over several "
        "servers, each of which holds at most 256 rooms",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="The pipelines' directory: the champions registry, and each "
        "difficulty's state, lock, STOP file and runs",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue the difficulty's lineage in --out, its current run from its "
        "newest checkpoint",
    )
    parser.add_argument("--device", default="auto", help="Torch device of the learner")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    # Every evaluation step is a request.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    import torch

    from bot.training.champion_pipeline import (
        ChampionPipeline,
        PipelineConfigError,
        PipelineExit,
        PipelineLockedError,
        PipelineStateError,
        PromotionError,
        lineup_trainer_factory,
        load_pipeline_config,
    )
    from bot.training.lineups.spec import LineupSpecError
    from bot.training.lineups.trainer import CommittedRegistryError

    # The worker processes are the parallelism.
    torch.set_num_threads(2)
    try:
        config = load_pipeline_config(args.config)
    except (OSError, PipelineConfigError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return int(PipelineExit.ERROR)
    try:
        pipeline = ChampionPipeline(
            config,
            args.out,
            lineup_trainer_factory(args.url, args.device),
            difficulty=args.difficulty,
            resume=args.resume,
        )
    except PipelineConfigError as e:
        print(f"Error: {args.config}: {e}", file=sys.stderr)
        return int(PipelineExit.ERROR)
    try:
        code = pipeline.run()
    except (
        OSError,
        PromotionError,
        PipelineLockedError,
        PipelineStateError,
        LineupSpecError,
        CommittedRegistryError,
    ) as e:
        print(f"Error: {e}", file=sys.stderr)
        return int(PipelineExit.ERROR)
    lineage = pipeline.lineage
    champions = ", ".join(lineage.champions) or "none"
    print(
        f"{pipeline.name}: champions {champions}; {lineage.end or 'not ended'}",
        flush=True,
    )
    return int(code)


if __name__ == "__main__":
    sys.exit(main())
