"""Generate evaluation data comparing VRPTW routing models."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

try:
    import numpy  # noqa: F401
except ImportError:
    sys.stderr.write("NumPy is required for VRPTW evaluation. Please install numpy.\n")
    raise SystemExit(2)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
MODEL2_ROOT = REPO_ROOT / "MODEL2"
if MODEL2_ROOT.exists() and str(MODEL2_ROOT) not in sys.path:
    sys.path.insert(0, str(MODEL2_ROOT))

from evaluation import EvaluationConfig, evaluate_checkpoints, write_comparison_csv


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("MODEL2/Dateset"),
        help="Root directory containing VRPTW benchmark instances.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Checkpoint to evaluate (defaults to config.default_checkpoint).",
    )
    parser.add_argument(
        "--max-tasks",
        type=int,
        default=64,
        help="Maximum tasks per evaluation batch.",
    )
    parser.add_argument(
        "--min-tasks",
        type=int,
        default=4,
        help="Minimum tasks per evaluation batch.",
    )
    parser.add_argument(
        "--batch-limit",
        type=int,
        default=None,
        help="Optional cap on batches per scenario (for quicker runs).",
    )
    parser.add_argument(
        "--shuffle-seed",
        type=int,
        default=11,
        help="Seed controlling batch shuffling.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("output_files/vrptw_eval_results.csv"),
        help="Destination CSV file for evaluation data.",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=Path("MODEL2/trained_models"),
        help="Directory containing checkpoints.",
    )
    parser.add_argument(
        "--default-checkpoint",
        type=str,
        default="vrptw_dqn.pt",
        help="Filename of the default checkpoint within --checkpoint-dir.",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        help="Logging level (DEBUG, INFO, WARNING, ERROR).",
    )
    parser.add_argument(
        "--skip-baseline",
        action="store_true",
        help="Skip nearest-neighbor baseline comparison.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(list(argv) if argv is not None else sys.argv[1:])

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    try:
        import torch  # noqa: F401
    except ImportError:
        logging.error("PyTorch is required to evaluate the VRPTW DQN planner. Please install torch.")
        return 2

    dataset_root = args.dataset_root.expanduser().resolve()
    if not dataset_root.exists():
        logging.error("Dataset root %s does not exist", dataset_root)
        return 1

    config = EvaluationConfig(
        dataset_root=str(dataset_root),
        max_tasks=args.max_tasks,
        min_tasks=args.min_tasks,
        shuffle_seed=args.shuffle_seed,
        batch_limit=args.batch_limit,
        checkpoint_dir=str(args.checkpoint_dir.expanduser().resolve()),
        default_checkpoint=args.default_checkpoint,
    )

    checkpoint_map = None
    if args.checkpoint is not None:
        checkpoint_map = {args.checkpoint.name: args.checkpoint.expanduser().resolve()}

    logging.info("Generating VRPTW evaluation data using dataset %s", dataset_root)
    records = evaluate_checkpoints(
        config,
        checkpoints=checkpoint_map,
        include_baseline=not args.skip_baseline,
    )

    output_path = args.output.expanduser().resolve()
    write_comparison_csv(output_path, records)
    logging.info("Evaluation data saved to %s (%d records)", output_path, len(records))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
