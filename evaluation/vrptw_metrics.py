"""Metrics helpers for evaluating VRPTW routes."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from MODEL2.classes import Task


@dataclass(frozen=True)
class RouteMetrics:
    """Aggregate measurements describing a constructed route."""

    total_distance: float
    total_travel_time: float
    total_wait_time: float
    total_service_time: float
    total_lateness: float
    total_slack: float
    stops: int


def _euclidean(ax: float, ay: float, bx: float, by: float) -> float:
    return math.hypot(ax - bx, ay - by)


def compute_route_metrics(route: Sequence[Task], depot: Task) -> RouteMetrics:
    """Compute key VRPTW metrics for an ordered route."""

    current_x, current_y = depot.x_coordinate, depot.y_coordinate
    current_time = 0.0
    total_distance = 0.0
    total_travel = 0.0
    total_wait = 0.0
    total_service = 0.0
    total_lateness = 0.0
    total_slack = 0.0

    for task in route:
        travel = _euclidean(current_x, current_y, task.x_coordinate, task.y_coordinate)
        arrival = current_time + travel
        wait = max(0.0, task.ready_time - arrival)
        start_service = arrival + wait
        finish = start_service + task.service_time
        slack = max(0.0, task.due_date - finish)
        lateness = max(0.0, finish - task.due_date)

        total_distance += travel
        total_travel += travel
        total_wait += wait
        total_service += task.service_time
        total_slack += slack
        total_lateness += lateness

        current_x, current_y = task.x_coordinate, task.y_coordinate
        current_time = finish

    # Return to depot
    total_distance += _euclidean(current_x, current_y, depot.x_coordinate, depot.y_coordinate)

    return RouteMetrics(
        total_distance=total_distance,
        total_travel_time=total_travel,
        total_wait_time=total_wait,
        total_service_time=total_service,
        total_lateness=total_lateness,
        total_slack=total_slack,
        stops=len(route),
    )


def route_feasible(route: Sequence[Task], capacity: float) -> bool:
    """Check whether the cumulative demand stays within vehicle capacity."""

    total_demand = sum(task.weight for task in route)
    return total_demand <= capacity + 1e-6
