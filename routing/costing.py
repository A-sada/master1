"""Utility functions for evaluating VRPTW route costs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import logging

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class RouteEvaluation:
    """Container for the result of route cost evaluation.

    Attributes:
        cost: Total cost including travel and penalties.
        feasible: Whether the route satisfies capacity and time window constraints.
        arrival_times: Arrival times at each stop.
        start_times: Service start times at each stop (after waiting).
    """

    cost: float
    feasible: bool
    arrival_times: Sequence[float]
    start_times: Sequence[float]


def _resolve_travel_time(
    travel_matrix: Mapping[Any, Mapping[Any, float]] | Sequence[Sequence[float]],
    origin: Any,
    destination: Any,
) -> float:
    """Return the travel time/distance between two nodes.

    The helper supports both dictionary-of-dictionaries matrices and
    list-of-lists indexed by integers.
    """

    if isinstance(travel_matrix, Mapping):
        return travel_matrix[origin][destination]
    if isinstance(origin, int) and isinstance(destination, int):
        return travel_matrix[origin][destination]
    raise KeyError(f"Unsupported key types for travel matrix: {origin!r}, {destination!r}")


def evaluate_route_cost(
    route: Sequence[Any],
    travel_matrix: Mapping[Any, Mapping[Any, float]] | Sequence[Sequence[float]],
    time_windows: Mapping[Any, tuple[float, float]],
    service_times: Mapping[Any, float],
    start_node: Any,
    start_time: float = 0.0,
    waiting_penalty_per_min: float = 0.1,
    late_penalty_per_min: float = 5.0,
) -> RouteEvaluation:
    """Compute the total cost of a route and its feasibility.

    Args:
        route: Ordered sequence of task identifiers to visit.
        travel_matrix: Travel time/distance matrix supporting dict-of-dict or
            list-of-lists indexing.
        time_windows: Mapping of task -> (ready_time, due_time).
        service_times: Mapping of task -> service duration.
        start_node: Identifier of the depot or current node at the beginning.
        start_time: Departure time from the start node.
        waiting_penalty_per_min: Penalty per minute spent waiting.
        late_penalty_per_min: Penalty per minute of tardiness.

    Returns:
        RouteEvaluation with total cost, feasibility and timing details.
    """

    arrival_times: list[float] = []
    start_times: list[float] = []
    total_cost = 0.0
    current_node = start_node
    current_time = start_time
    feasible = True

    for task in route:
        travel_time = _resolve_travel_time(travel_matrix, current_node, task)
        current_time += travel_time
        arrival_times.append(current_time)

        ready_time, due_time = time_windows[task]
        start_service = max(current_time, ready_time)
        wait_time = start_service - current_time
        if wait_time > 0:
            total_cost += wait_time * waiting_penalty_per_min
            LOGGER.debug("Waiting %.2f units before task %s", wait_time, task)
        tardiness = max(0.0, start_service - due_time)
        if tardiness > 0:
            feasible = False
            total_cost += tardiness * late_penalty_per_min
            LOGGER.debug(
                "Tardiness %.2f units at task %s (due %.2f, start %.2f)",
                tardiness,
                task,
                due_time,
                start_service,
            )
        start_times.append(start_service)
        total_cost += travel_time

        service_time = service_times.get(task, 0.0)
        current_time = start_service + service_time
        current_node = task

    LOGGER.debug(
        "Route evaluation completed: cost=%.2f, feasible=%s", total_cost, feasible
    )
    return RouteEvaluation(total_cost, feasible, arrival_times, start_times)
