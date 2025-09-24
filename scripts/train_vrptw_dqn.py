"""Command-line training entry point for the VRPTW DQN route planner."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

try:  # Ensure required heavy dependencies exist before importing project modules.
    import numpy  # noqa: F401
except ImportError:
    sys.stderr.write("NumPy is required to train the VRPTW planner. Please install numpy.\n")
    raise SystemExit(2)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
MODEL2_ROOT = REPO_ROOT / "MODEL2"
if MODEL2_ROOT.exists() and str(MODEL2_ROOT) not in sys.path:
    sys.path.insert(0, str(MODEL2_ROOT))

from rl.training import RLTrainingConfig, train_on_dataset


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("MODEL2/Dateset"),
        help="Root directory containing VRPTW scenario files.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=10,
        help="Number of passes over the dataset.",
    )
    parser.add_argument(
        "--max-tasks",
        type=int,
        default=64,
        help="Maximum tasks per vehicle episode during training.",
    )
    parser.add_argument(
        "--min-tasks",
        type=int,
        default=4,
        help="Minimum tasks required to trigger a training episode.",
    )
    parser.add_argument(
        "--shuffle-seed",
        type=int,
        default=42,
        help="Base seed used when shuffling tasks for each epoch.",
    )
    parser.add_argument(
        "--save-every",
        type=int,
        default=1,
        help="Epoch interval for checkpointing.",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=Path("MODEL2/trained_models"),
        help="Directory to store checkpoints.",
    )
    parser.add_argument(
        "--checkpoint-name",
        type=str,
        default="vrptw_dqn.pt",
        help="Checkpoint filename.",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=None,
        help="Optional discount factor override.",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=None,
        help="Optional learning rate override.",
    )
    parser.add_argument(
        "--hidden-size",
        type=int,
        default=None,
        help="Optional hidden layer size override.",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        help="Logging level (DEBUG, INFO, WARNING, ERROR).",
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
    except ImportError:  # pragma: no cover - torch is optional during tests
        logging.error("PyTorch is required to train the VRPTW DQN planner. Please install torch.")
        return 2

    dataset_root = args.dataset_root.expanduser().resolve()
    if not dataset_root.exists():
        logging.error("Dataset root %s does not exist", dataset_root)
        return 1

    config = RLTrainingConfig(
        dataset_root=str(dataset_root),
        epochs=args.epochs,
        max_tasks=args.max_tasks,
        min_tasks=args.min_tasks,
        shuffle_seed=args.shuffle_seed,
        save_every=args.save_every,
        checkpoint_dir=str(args.checkpoint_dir.expanduser().resolve()),
        checkpoint_name=args.checkpoint_name,
        gamma=args.gamma,
        learning_rate=args.learning_rate,
        hidden_size=args.hidden_size,
    )

    def _log_metrics(metrics):
        logging.info(
            "epoch=%d episodes=%d mean_reward=%.3f median_reward=%.3f max_reward=%.3f",
            metrics.epoch,
            metrics.episodes,
            metrics.mean_reward,
            metrics.median_reward,
            metrics.max_reward,
        )

    logging.info("Starting training across VRPTW scenarios under %s", dataset_root)
    planner, history = train_on_dataset(config, progress_callback=_log_metrics)

    logging.info(
        "Training completed: %d epochs, final checkpoint stored at %s/%s",
        len(history),
        config.checkpoint_dir,
        config.checkpoint_name,
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
