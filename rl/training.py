"""Training utilities for the VRPTW DQN route planner."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, median
from typing import Callable, List, Optional, Tuple

from MODEL2.rl_route_planner import DQNRoutePlanner, build_default_planner
from vrptw.dataset import build_capacity_limited_batches, load_instances

LOGGER = logging.getLogger(__name__)


@dataclass
class RLTrainingConfig:
    """Configuration for training across a VRPTW dataset."""

    dataset_root: str
    epochs: int = 5
    max_tasks: int = 64
    min_tasks: int = 4
    shuffle_seed: int = 42
    save_every: int = 1
    checkpoint_dir: str = "MODEL2/trained_models"
    checkpoint_name: str = "vrptw_dqn.pt"
    gamma: float | None = None
    learning_rate: float | None = None
    hidden_size: int | None = None


@dataclass
class EpochMetrics:
    """Aggregated statistics for a training epoch."""

    epoch: int
    episodes: int
    rewards: List[float]

    @property
    def mean_reward(self) -> float:
        return mean(self.rewards) if self.rewards else 0.0

    @property
    def median_reward(self) -> float:
        return median(self.rewards) if self.rewards else 0.0

    @property
    def max_reward(self) -> float:
        return max(self.rewards) if self.rewards else 0.0

    @property
    def min_reward(self) -> float:
        return min(self.rewards) if self.rewards else 0.0


def _prepare_planner(config: RLTrainingConfig, max_tasks: int) -> DQNRoutePlanner:
    planner_config_overrides = {}
    if config.gamma is not None:
        planner_config_overrides["gamma"] = config.gamma
    if config.learning_rate is not None:
        planner_config_overrides["learning_rate"] = config.learning_rate
    if config.hidden_size is not None:
        planner_config_overrides["hidden_size"] = config.hidden_size

    _, planner = build_default_planner(max_tasks=max_tasks)
    for key, value in planner_config_overrides.items():
        setattr(planner.config, key, value)
    return planner


def train_on_dataset(
    training_config: RLTrainingConfig,
    *,
    progress_callback: Optional[Callable[[EpochMetrics], None]] = None,
) -> Tuple[DQNRoutePlanner, List[EpochMetrics]]:
    """Train the DQN route planner across every VRPTW scenario."""

    instances = load_instances(Path(training_config.dataset_root)).copy()
    planner = _prepare_planner(training_config, training_config.max_tasks)

    history: List[EpochMetrics] = []

    for epoch in range(1, training_config.epochs + 1):
        epoch_rewards: List[float] = []
        for instance in instances:
            batches = build_capacity_limited_batches(
                instance.customers,
                instance.capacity,
                training_config.max_tasks,
                shuffle_seed=training_config.shuffle_seed + epoch,
            )
            if not batches:
                LOGGER.debug("Instance %s produced no viable batches; skipping", instance.name)
                continue
            for batch in batches:
                if len(batch) < training_config.min_tasks:
                    continue
                reward = planner.train_episode(
                    batch,
                    instance.capacity,
                    instance.depot.x_coordinate,
                    instance.depot.y_coordinate,
                )
                epoch_rewards.append(reward)
        metrics = EpochMetrics(epoch=epoch, episodes=len(epoch_rewards), rewards=epoch_rewards)
        if progress_callback:
            progress_callback(metrics)
        if training_config.save_every and epoch % training_config.save_every == 0:
            save_path = Path(training_config.checkpoint_dir) / training_config.checkpoint_name
            save_path.parent.mkdir(parents=True, exist_ok=True)
            planner.save(str(save_path))
        history.append(metrics)

    # Final checkpoint to ensure latest weights are persisted.
    save_path = Path(training_config.checkpoint_dir) / training_config.checkpoint_name
    save_path.parent.mkdir(parents=True, exist_ok=True)
    planner.save(str(save_path))

    return planner, history


__all__ = [
    "RLTrainingConfig",
    "EpochMetrics",
    "train_on_dataset",
]
