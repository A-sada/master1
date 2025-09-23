"""Heuristic utilities for vehicle routing problems."""

from __future__ import annotations

import logging
from typing import Any, Mapping, Sequence

from .costing import RouteEvaluation, evaluate_route_cost

LOGGER = logging.getLogger(__name__)


def _extract_penalties(
    capacity_state: Mapping[str, float] | None,
    default_waiting: float,
    default_late: float,
) -> tuple[float, float]:
    """Return waiting and lateness penalties based on the capacity state input."""

    waiting_penalty = default_waiting
    late_penalty = default_late
    if capacity_state is not None:
        waiting_penalty = capacity_state.get("waiting_penalty", waiting_penalty)
        late_penalty = capacity_state.get("late_penalty", late_penalty)
    return waiting_penalty, late_penalty


def _check_capacity_feasibility(
    route: Sequence[Any],
    task: Any,
    capacity_state: Mapping[str, float] | None,
    task_demand: Mapping[Any, float] | None,
) -> bool:
    """Determine if the insertion keeps the cumulative demand within capacity."""

    if capacity_state is None or task_demand is None:
        return True
    capacity = capacity_state.get("capacity")
    if capacity is None:
        return True
    current_load = capacity_state.get("current_load", 0.0)
    route_demand = sum(task_demand.get(stop, 0.0) for stop in route)
    total_load = current_load + route_demand
    LOGGER.debug(
        "Capacity evaluation: current=%.2f, route=%.2f, task=%.2f, capacity=%.2f",
        current_load,
        route_demand,
        task_demand.get(task, 0.0),
        capacity,
    )
    return total_load <= capacity + 1e-9


def min_insertion_cost_heur(
    route: Sequence[Any],
    task: Any,
    travel_matrix: Mapping[Any, Mapping[Any, float]] | Sequence[Sequence[float]],
    time_windows: Mapping[Any, tuple[float, float]],
    service_times: Mapping[Any, float],
    start_time: float = 0.0,
    capacity_state: Mapping[str, float] | None = None,
    task_demand: Mapping[Any, float] | None = None,
) -> tuple[float, int, bool]:
    """Return the minimal insertion cost delta for a task within a route.

    Args:
        route: Sequence of task identifiers for the current route.
        task: Task identifier to be inserted.
        travel_matrix: Travel time/distance matrix.
        time_windows: Mapping of task -> (ready, due).
        service_times: Mapping of task -> service durations.
        start_time: Start time from the depot/current position.
        capacity_state: Optional mapping containing keys "capacity", "current_load",
            and optional penalty overrides "waiting_penalty" / "late_penalty".
        task_demand: Optional mapping of task -> demand values.

    Returns:
        Tuple of (min_delta_cost, best_position, feasible). If no feasible insertion
        exists, the feasible flag is False and best_position is -1.
    """

    waiting_penalty, late_penalty = _extract_penalties(
        capacity_state, default_waiting=0.1, default_late=5.0
    )
    start_node = capacity_state.get("start_node", 0) if capacity_state else 0

    base_eval: RouteEvaluation = evaluate_route_cost(
        route,
        travel_matrix,
        time_windows,
        service_times,
        start_node,
        start_time,
        waiting_penalty,
        late_penalty,
    )

    best_delta = float("inf")
    best_position = -1
    any_feasible = False

    for position in range(len(route) + 1):
        new_route = list(route)
        new_route.insert(position, task)

        if not _check_capacity_feasibility(new_route, task, capacity_state, task_demand):
            LOGGER.debug("Insertion at %d infeasible due to capacity", position)
            continue

        eval_result = evaluate_route_cost(
            new_route,
            travel_matrix,
            time_windows,
            service_times,
            start_node,
            start_time,
            waiting_penalty,
            late_penalty,
        )
        delta_cost = eval_result.cost - base_eval.cost
        LOGGER.debug(
            "Insertion at %d yields cost %.2f (delta %.2f, feasible=%s)",
            position,
            eval_result.cost,
            delta_cost,
            eval_result.feasible,
        )

        if eval_result.feasible:
            any_feasible = True
            if delta_cost < best_delta:
                best_delta = delta_cost
                best_position = position

    if not any_feasible:
        return float("inf"), -1, False

    return best_delta, best_position, True
