"""Local search post-optimisation heuristics for VRPTW routes."""

from __future__ import annotations

import logging
from typing import Any, Mapping, Sequence

from .costing import RouteEvaluation, evaluate_route_cost

LOGGER = logging.getLogger(__name__)

DEFAULT_START_NODE = 0
DEFAULT_START_TIME = 0.0
DEFAULT_WAITING_PENALTY = 0.1
DEFAULT_LATE_PENALTY = 5.0
_EPSILON = 1e-9


def _evaluate_route(
    route: Sequence[Any],
    travel_matrix: Mapping[Any, Mapping[Any, float]] | Sequence[Sequence[float]],
    time_windows: Mapping[Any, tuple[float, float]],
    service_times: Mapping[Any, float],
) -> RouteEvaluation:
    """Evaluate a route using the shared costing utility."""

    return evaluate_route_cost(
        route,
        travel_matrix,
        time_windows,
        service_times,
        start_node=DEFAULT_START_NODE,
        start_time=DEFAULT_START_TIME,
        waiting_penalty_per_min=DEFAULT_WAITING_PENALTY,
        late_penalty_per_min=DEFAULT_LATE_PENALTY,
    )


def _search_two_opt(
    route: Sequence[Any],
    travel_matrix: Mapping[Any, Mapping[Any, float]] | Sequence[Sequence[float]],
    time_windows: Mapping[Any, tuple[float, float]],
    service_times: Mapping[Any, float],
    current_cost: float,
) -> tuple[Sequence[Any] | None, RouteEvaluation | None]:
    """Return the best feasible two-opt neighbour if it improves the cost."""

    n = len(route)
    if n < 2:
        return None, None

    best_route: Sequence[Any] | None = None
    best_eval: RouteEvaluation | None = None

    for i in range(n - 1):
        for j in range(i + 1, n):
            candidate = list(route)
            candidate[i : j + 1] = reversed(candidate[i : j + 1])
            eval_result = _evaluate_route(
                candidate, travel_matrix, time_windows, service_times
            )
            if not eval_result.feasible:
                continue
            if eval_result.cost + _EPSILON < current_cost and (
                best_eval is None or eval_result.cost < best_eval.cost - _EPSILON
            ):
                best_route = candidate
                best_eval = eval_result
    return best_route, best_eval


def _search_or_opt(
    route: Sequence[Any],
    travel_matrix: Mapping[Any, Mapping[Any, float]] | Sequence[Sequence[float]],
    time_windows: Mapping[Any, tuple[float, float]],
    service_times: Mapping[Any, float],
    current_cost: float,
    segment_length: int,
) -> tuple[Sequence[Any] | None, RouteEvaluation | None]:
    """Try moving contiguous segments of length `segment_length`."""

    n = len(route)
    if segment_length <= 0 or segment_length >= n + 1:
        return None, None

    best_route: Sequence[Any] | None = None
    best_eval: RouteEvaluation | None = None

    for start in range(n - segment_length + 1):
        segment = route[start : start + segment_length]
        remainder = list(route[:start]) + list(route[start + segment_length :])
        for insert_pos in range(len(remainder) + 1):
            if insert_pos == start:
                continue
            candidate = remainder[:insert_pos] + list(segment) + remainder[insert_pos:]
            eval_result = _evaluate_route(
                candidate, travel_matrix, time_windows, service_times
            )
            if not eval_result.feasible:
                continue
            if eval_result.cost + _EPSILON < current_cost and (
                best_eval is None or eval_result.cost < best_eval.cost - _EPSILON
            ):
                best_route = candidate
                best_eval = eval_result
    return best_route, best_eval


def _search_relocate(
    route: Sequence[Any],
    travel_matrix: Mapping[Any, Mapping[Any, float]] | Sequence[Sequence[float]],
    time_windows: Mapping[Any, tuple[float, float]],
    service_times: Mapping[Any, float],
    current_cost: float,
) -> tuple[Sequence[Any] | None, RouteEvaluation | None]:
    """Evaluate relocate moves (single node moves)."""

    n = len(route)
    if n < 2:
        return None, None

    best_route: Sequence[Any] | None = None
    best_eval: RouteEvaluation | None = None

    for idx in range(n):
        node = route[idx]
        remainder = list(route[:idx]) + list(route[idx + 1 :])
        for insert_pos in range(len(remainder) + 1):
            if insert_pos == idx:
                continue
            candidate = remainder[:insert_pos] + [node] + remainder[insert_pos:]
            eval_result = _evaluate_route(
                candidate, travel_matrix, time_windows, service_times
            )
            if not eval_result.feasible:
                continue
            if eval_result.cost + _EPSILON < current_cost and (
                best_eval is None or eval_result.cost < best_eval.cost - _EPSILON
            ):
                best_route = candidate
                best_eval = eval_result
    return best_route, best_eval


def _search_swap(
    route: Sequence[Any],
    travel_matrix: Mapping[Any, Mapping[Any, float]] | Sequence[Sequence[float]],
    time_windows: Mapping[Any, tuple[float, float]],
    service_times: Mapping[Any, float],
    current_cost: float,
) -> tuple[Sequence[Any] | None, RouteEvaluation | None]:
    """Evaluate pairwise swaps between route positions."""

    n = len(route)
    if n < 2:
        return None, None

    best_route: Sequence[Any] | None = None
    best_eval: RouteEvaluation | None = None

    for i in range(n - 1):
        for j in range(i + 1, n):
            candidate = list(route)
            candidate[i], candidate[j] = candidate[j], candidate[i]
            eval_result = _evaluate_route(
                candidate, travel_matrix, time_windows, service_times
            )
            if not eval_result.feasible:
                continue
            if eval_result.cost + _EPSILON < current_cost and (
                best_eval is None or eval_result.cost < best_eval.cost - _EPSILON
            ):
                best_route = candidate
                best_eval = eval_result
    return best_route, best_eval


def local_search_post_opt(
    route: Sequence[int],
    travel_matrix: Mapping[Any, Mapping[Any, float]] | Sequence[Sequence[float]],
    time_windows: Mapping[Any, tuple[float, float]],
    service_times: Mapping[Any, float],
    iters: int = 20,
) -> list[int]:
    """Apply lightweight local search moves to refine an RL-produced route.

    The routine cycles through 2-opt, Or-opt (segments of length 1 and 2),
    relocate, and swap moves. Improvements are accepted only when they reduce
    the penalised travel cost and maintain feasibility with respect to time
    windows. Search stops early if no operator provides an improvement or the
    iteration budget is exhausted.
    """

    if iters <= 0:
        return list(route)

    working_route = list(route)
    current_eval = _evaluate_route(
        working_route, travel_matrix, time_windows, service_times
    )

    if not current_eval.feasible:
        LOGGER.debug("Initial route infeasible, attempting repairs via local search")

    operators = (
        ("2-opt", _search_two_opt),
        ("or-opt-1", lambda *args: _search_or_opt(*args, segment_length=1)),
        ("or-opt-2", lambda *args: _search_or_opt(*args, segment_length=2)),
        ("relocate", _search_relocate),
        ("swap", _search_swap),
    )

    for iteration in range(1, iters + 1):
        improved = False
        for op_name, op_func in operators:
            candidate_route, candidate_eval = op_func(
                working_route,
                travel_matrix,
                time_windows,
                service_times,
                current_eval.cost,
            )
            if candidate_route is None or candidate_eval is None:
                continue
            LOGGER.debug(
                "Iteration %d: %s improved cost %.4f -> %.4f",
                iteration,
                op_name,
                current_eval.cost,
                candidate_eval.cost,
            )
            working_route = list(candidate_route)
            current_eval = candidate_eval
            improved = True
            break
        if not improved:
            break
    return working_route
