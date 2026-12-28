"""Run a lineup spec: train one policy on many lineups' rooms, registering snapshots.

Each lineup's rooms are stepped in a worker process of its own, against frozen
models, the rule-based bots and the run's own snapshots. At the first update
boundary at or after each multiple of the spec's snapshot interval, the learner is
evaluated and registered in the run's registry as its next generation. The code is
`bot.training.lineups`; this script only parses the arguments.

A spec without init_model_id starts from a new network of its `network` instead,
and its registry may be empty. A spec with a `gate` runs the champion gate at each
snapshot in place of the evaluations, writes its report to <out>/gates/, and stops
at the first snapshot that passes.

Usage, from bot2/, against a server with TRAINING_STEP_API_ENABLED=true, with a
registry that holds the spec's starting model, if it has one, and the models its
lineups name, such as one that `bot train start` trained into (the run registers
its snapshots there):

    uv run python scripts/train_lineups.py <spec>.yaml \\
        --url http://localhost:<port> --registry ./lineup_registry \\
        --out checkpoints/run1

It saves a checkpoint in --out when it stops: at the spec's stop step (or
--stop-after), once a file named STOP is there, at a snapshot that passes its gate,
on Ctrl+C and on an error. It prints how it ended. Continue with --resume
<checkpoint>.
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
    parser.add_argument("spec", type=Path, help="The lineup spec (YAML)")
    parser.add_argument(
        "--url",
        required=True,
        action="append",
        help="Game server's base URL; repeat it to share the workers over several "
        "servers, each of which holds at most 256 rooms",
    )
    parser.add_argument(
        "--registry",
        type=Path,
        required=True,
        help="The run's registry, holding the spec's starting model; not models/",
    )
    parser.add_argument("--out", type=Path, required=True, help="Checkpoint directory")
    parser.add_argument(
        "--init-model-id", help="Registry model to start from, in place of the spec's"
    )
    parser.add_argument(
        "--stop-after",
        type=int,
        help="Steps to train from the starting model's steps, in place of the "
        "spec's stop step",
    )
    parser.add_argument(
        "--resume", type=Path, help="Checkpoint of this run to continue"
    )
    parser.add_argument("--device", default="auto", help="Torch device of the learner")
    args = parser.parse_args()
    if args.stop_after is not None and args.stop_after < 1:
        parser.error(f"--stop-after must be at least 1, got {args.stop_after}")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    # Every evaluation step is a request.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    import torch

    from bot.training.lineups.spec import LineupSpecError, load_spec
    from bot.training.lineups.trainer import CommittedRegistryError, LineupTrainer

    # The worker processes are the parallelism.
    torch.set_num_threads(2)
    try:
        trainer = LineupTrainer(
            load_spec(args.spec),
            registry_path=args.registry,
            out_dir=args.out,
            server_url=args.url,
            init_model_id=args.init_model_id,
            stop_after=args.stop_after,
            resume=args.resume,
            device=args.device,
        )
        result = trainer.run()
    except (LineupSpecError, CommittedRegistryError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 2
    snapshots = ", ".join(m.model_id for m in result.snapshots) or "none"
    print(f"Snapshots registered: {snapshots}", flush=True)
    if result.passed is not None:
        ended = f"{result.passed.model_id} passed its gate"
    elif result.stopped:
        ended = "a STOP file"
    elif result.interrupted:
        ended = "Ctrl+C"
    else:
        ended = "the stop step"
    print(f"Stopped at: {ended}", flush=True)
    print(f"Saved {result.checkpoint}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
