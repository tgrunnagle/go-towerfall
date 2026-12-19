"""Run the champion pipeline: champion after champion, for each difficulty in turn.

For each difficulty of the config, in order, a challenger run (a lineup trainer run)
trains until a snapshot passes the champion gate, which is promoted into
<out>/champions/ with its difficulty and number, and the next run starts from it. A
lineage ends after its champions per lineage, or when a run spends its budget
without a pass. The code is `bot.training.champion_pipeline`; this script only
parses the arguments.

Usage, from bot2/, against a server with TRAINING_STEP_API_ENABLED=true:

    uv run python scripts/train_pipeline.py config/pipeline.yaml \\
        --url http://localhost:<port> --out checkpoints/pipeline

A file named STOP in --out stops the current run, which saves a checkpoint, and the
pipeline after it. Remove it and continue with --resume.

Exits 0 when every lineage has its champion 0, 1 when one does not, 2 on an error in
the config, the arguments or the output directory, and 3 when stopped.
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
    parser.add_argument("--url", required=True, help="Game server's base URL")
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="The pipeline's directory: its state, champions and runs",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue the pipeline in --out, its current run from its newest "
        "checkpoint",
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
    pipeline = ChampionPipeline(
        config,
        args.out,
        lineup_trainer_factory(args.url, args.device),
        resume=args.resume,
    )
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
    for difficulty in config.difficulties:
        lineage = pipeline.state.lineages.get(difficulty.name)
        if lineage is None:
            continue
        champions = ", ".join(lineage.champions) or "none"
        print(
            f"{difficulty.name}: champions {champions}; {lineage.end or 'not ended'}",
            flush=True,
        )
    return int(code)


if __name__ == "__main__":
    sys.exit(main())
