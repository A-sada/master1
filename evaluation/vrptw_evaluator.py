"""Evaluation routines for comparing VRPTW routing models."""

from __future__ import annotations

import csv
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional, Sequence

from MODEL2.classes import Task
from MODEL2.rl_route_planner import DQNRoutePlanner, build_default_planner
from evaluation.vrptw_metrics import compute_route_metrics, route_feasible
from vrptw.dataset import VRPTWInstance, build_capacity_limited_batches, load_instances

LOGGER = logging.getLogger(__name__)


@dataclass
class EvaluationConfig:
    """Parameters controlling VRPTW evaluation dataset generation."""

    dataset_root: str
    max_tasks: int = 64
    min_tasks: int = 4
    shuffle_seed: int = 7
    batch_limit: Optional[int] = None
    checkpoint_dir: str = "MODEL2/trained_models"
    default_checkpoint: str = "vrptw_dqn.pt"


@dataclass
class EvaluationRecord:
    """Single evaluation outcome for a given scenario and model."""

    model_label: str
    scenario: str
    batch_index: int
    stops: int
    total_distance: float
    total_travel: float
    total_wait: float
    total_service: float
    total_lateness: float
    total_slack: float
    reward: float
    unassigned_tasks: int
    feasible: bool


BaselinePlanner = Callable[[Sequence[Task], Task, float], List[Task]]


def _load_planner(checkpoint_path: Optional[Path], max_tasks: int) -> DQNRoutePlanner:
    env, planner = build_default_planner(max_tasks=max_tasks, checkpoint_path=None, load_if_exists=False)
    if checkpoint_path is not None and checkpoint_path.is_file():
        planner.load(str(checkpoint_path))
        LOGGER.info("Loaded checkpoint %s", checkpoint_path)
    else:
        LOGGER.warning("Checkpoint %s not found; using untrained weights", checkpoint_path)
    return planner


def _evaluate_planner(
    label: str,
    planner: DQNRoutePlanner,
    instances: List[VRPTWInstance],
    config: EvaluationConfig,
) -> Iterator[EvaluationRecord]:
    for instance in instances:
        batches = build_capacity_limited_batches(
            instance.customers,
            instance.capacity,
            config.max_tasks,
            shuffle_seed=config.shuffle_seed,
        )
        if not batches:
            LOGGER.debug("Instance %s skipped: no batches", instance.name)
            continue
        limited_batches = batches[: config.batch_limit] if config.batch_limit else batches
        for batch_index, batch in enumerate(limited_batches):
            if len(batch) < config.min_tasks:
                continue
            route, info = planner.plan_route(
                batch,
                instance.capacity,
                instance.depot.x_coordinate,
                instance.depot.y_coordinate,
                greedy=True,
            )
            executed_count = len(route)
            unassigned = int(info.get("unassigned_tasks", 0)) if info else 0
            if unassigned and unassigned < executed_count:
                executed_count -= unassigned
            executed_route = route[:executed_count]
            metrics = compute_route_metrics(executed_route, instance.depot)
            yield EvaluationRecord(
                model_label=label,
                scenario=instance.name,
                batch_index=batch_index,
                stops=metrics.stops,
                total_distance=metrics.total_distance,
                total_travel=metrics.total_travel_time,
                total_wait=metrics.total_wait_time,
                total_service=metrics.total_service_time,
                total_lateness=metrics.total_lateness,
                total_slack=metrics.total_slack,
                reward=info.get("total_reward", 0.0),
                unassigned_tasks=unassigned,
                feasible=route_feasible(executed_route, instance.capacity),
            )


def _nearest_neighbor_baseline(tasks: Sequence[Task], depot: Task, capacity: float) -> List[Task]:
    remaining = list(tasks)
    route: List[Task] = []
    current_x, current_y = depot.x_coordinate, depot.y_coordinate
    while remaining:
        nearest = min(
            remaining,
            key=lambda t: (t.ready_time, (t.x_coordinate - current_x) ** 2 + (t.y_coordinate - current_y) ** 2),
        )
        route.append(nearest)
        remaining.remove(nearest)
        current_x, current_y = nearest.x_coordinate, nearest.y_coordinate
    return route


def _evaluate_baseline(
    label: str,
    baseline: BaselinePlanner,
    instances: List[VRPTWInstance],
    config: EvaluationConfig,
) -> Iterator[EvaluationRecord]:
    for instance in instances:
        batches = build_capacity_limited_batches(
            instance.customers,
            instance.capacity,
            config.max_tasks,
            shuffle_seed=config.shuffle_seed,
        )
        if not batches:
            continue
        limited_batches = batches[: config.batch_limit] if config.batch_limit else batches
        for batch_index, batch in enumerate(limited_batches):
            if len(batch) < config.min_tasks:
                continue
            route = baseline(batch, instance.depot, instance.capacity)
            metrics = compute_route_metrics(route, instance.depot)
            yield EvaluationRecord(
                model_label=label,
                scenario=instance.name,
                batch_index=batch_index,
                stops=metrics.stops,
                total_distance=metrics.total_distance,
                total_travel=metrics.total_travel_time,
                total_wait=metrics.total_wait_time,
                total_service=metrics.total_service_time,
                total_lateness=metrics.total_lateness,
                total_slack=metrics.total_slack,
                reward=float("nan"),
                unassigned_tasks=0,
                feasible=route_feasible(route, instance.capacity),
            )


def evaluate_checkpoints(
    config: EvaluationConfig,
    *,
    checkpoints: Optional[Dict[str, Path]] = None,
    include_baseline: bool = True,
) -> List[EvaluationRecord]:
    instances = load_instances(Path(config.dataset_root))
    records: List[EvaluationRecord] = []

    checkpoint_map = checkpoints or {
        config.default_checkpoint: Path(config.checkpoint_dir) / config.default_checkpoint
    }

    for label, path in checkpoint_map.items():
        planner = _load_planner(path, config.max_tasks)
        records.extend(_evaluate_planner(label, planner, instances, config))

    if include_baseline:
        records.extend(
            _evaluate_baseline("nearest_neighbor", _nearest_neighbor_baseline, instances, config)
        )

    return records


def generate_comparison_dataframe(records: Sequence[EvaluationRecord]) -> List[Dict[str, object]]:
    """Convert evaluation records into a serialisable list of dictionaries."""

    dataset: List[Dict[str, object]] = []
    for record in records:
        dataset.append(
            {
                "model": record.model_label,
                "scenario": record.scenario,
                "batch_index": record.batch_index,
                "stops": record.stops,
                "total_distance": record.total_distance,
                "total_travel": record.total_travel,
                "total_wait": record.total_wait,
                "total_service": record.total_service,
                "total_lateness": record.total_lateness,
                "total_slack": record.total_slack,
                "reward": record.reward,
                "unassigned_tasks": record.unassigned_tasks,
                "feasible": record.feasible,
            }
        )
    return dataset


def write_comparison_csv(path: Path, records: Sequence[EvaluationRecord]) -> None:
    """Persist evaluation results to a CSV file."""

    dataset = generate_comparison_dataframe(records)
    if not dataset:
        LOGGER.warning("No evaluation records available; skipping CSV write")
        return
    fieldnames = list(dataset[0].keys())
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(dataset)


__all__ = [
    "EvaluationConfig",
    "EvaluationRecord",
    "evaluate_checkpoints",
    "generate_comparison_dataframe",
    "write_comparison_csv",
]
