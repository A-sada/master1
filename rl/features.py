"""Feature engineering utilities for RL-based routing."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from MODEL2.classes import Task
from routing.heuristics import min_insertion_cost_heur

ENABLE_RL_FEATURE_EXT = os.environ.get("ENABLE_RL_FEATURE_EXT", "").lower() in {
    "1",
    "true",
    "yes",
}

CURRENT_NODE_LABEL = "__current__"


@dataclass(frozen=True)
class RoutingData:
    """Container describing the current routing context for feature building."""

    tasks: Mapping[int, Task]
    travel_matrix: Mapping[Any, Mapping[Any, float]]
    time_windows: Mapping[int, tuple[float, float]]
    service_times: Mapping[int, float]
    task_demand: Mapping[int, float]
    start_node: Any
    start_time: float
    waiting_penalty: float
    late_penalty: float
    capacity: float
    remaining_capacity: float
    time_scale: float
    distance_scale: float
    depot_coord: tuple[float, float]


def _wait_ratio(arrival: float, ready: float, scale: float) -> float:
    scale = max(scale, 1.0)
    return max(0.0, ready - arrival) / scale


def _normalise(value: float, scale: float) -> float:
    return value / max(scale, 1.0)


def _nearest_depot_distance(task: Task, depot_coord: tuple[float, float]) -> float:
    return math.hypot(task.x_coordinate - depot_coord[0], task.y_coordinate - depot_coord[1])


def _safe_min_insertion_cost(
    route: Sequence[int],
    candidate: int,
    data: RoutingData,
) -> float:
    """Return a normalised min-insertion delta or a large sentinel on failure."""

    if candidate not in data.travel_matrix:
        return float(np.finfo(np.float32).max)

    effective_route = [node for node in route if node in data.time_windows]
    capacity_state = {"start_node": data.start_node}
    delta_cost, _, feasible = min_insertion_cost_heur(
        effective_route,
        candidate,
        data.travel_matrix,
        data.time_windows,
        data.service_times,
        start_time=data.start_time,
        capacity_state=capacity_state,
        task_demand=data.task_demand,
    )
    if not feasible or not math.isfinite(delta_cost):
        return float(np.finfo(np.float32).max)
    return _normalise(delta_cost, data.distance_scale)


def build_candidate_features(
    state_vec: np.ndarray,
    route: Sequence[int],
    candidate_task: int,
    data: RoutingData,
) -> np.ndarray:
    """Assemble the candidate feature vector with optional extensions."""

    # state_vec is part of the public hook signature for future augmentations.
    if candidate_task not in data.tasks:
        raise KeyError(f"Candidate task {candidate_task!r} missing from routing data")

    task = data.tasks[candidate_task]
    travel_from_current = data.travel_matrix[data.start_node][candidate_task]
    arrival_time = data.start_time + travel_from_current
    start_service = max(arrival_time, task.ready_time)
    finish_time = start_service + task.service_time
    slack = task.due_date - finish_time
    window_width = task.due_date - task.ready_time

    base_features = [
        task.weight / max(data.capacity, 1.0),
        _normalise(task.ready_time, data.time_scale),
        _normalise(task.due_date, data.time_scale),
        _normalise(task.service_time, data.time_scale),
        _normalise(travel_from_current, data.distance_scale),
        _wait_ratio(arrival_time, task.ready_time, data.time_scale),
        _normalise(slack, data.time_scale),
        _normalise(window_width, data.time_scale),
    ]

    if not ENABLE_RL_FEATURE_EXT:
        return np.asarray(base_features, dtype=np.float32)

    min_insertion = _safe_min_insertion_cost(route, candidate_task, data)
    extended = base_features + [
        min_insertion,
        slack,
        window_width,
        _nearest_depot_distance(task, data.depot_coord),
    ]
    return np.asarray(extended, dtype=np.float32)
