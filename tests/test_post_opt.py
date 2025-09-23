"""Unit tests for the post-optimisation local search heuristics."""

from __future__ import annotations

import os
import sys

import pytest

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from routing.costing import evaluate_route_cost
from routing.post_opt import local_search_post_opt


@pytest.fixture()
def vrptw_data() -> dict[str, object]:
    """Provide a modest VRPTW instance for local search testing."""

    travel = {
        0: {0: 0.0, 1: 2.0, 2: 9.0, 3: 10.0, 4: 12.0, 5: 14.0},
        1: {0: 2.0, 1: 0.0, 2: 4.0, 3: 15.0, 4: 11.0, 5: 13.0},
        2: {0: 9.0, 1: 4.0, 2: 0.0, 3: 8.0, 4: 6.0, 5: 7.0},
        3: {0: 10.0, 1: 15.0, 2: 8.0, 3: 0.0, 4: 3.0, 5: 5.0},
        4: {0: 12.0, 1: 11.0, 2: 6.0, 3: 3.0, 4: 0.0, 5: 2.0},
        5: {0: 14.0, 1: 13.0, 2: 7.0, 3: 5.0, 4: 2.0, 5: 0.0},
    }
    time_windows = {node: (0.0, 100.0) for node in range(1, 6)}
    service_times = {node: 0.0 for node in range(1, 6)}
    return {
        "travel": travel,
        "time_windows": time_windows,
        "service_times": service_times,
    }


def test_local_search_non_increasing_cost(vrptw_data: dict[str, object]):
    """The post-optimiser should never worsen the penalised travel cost."""

    route = [1, 3, 2, 4, 5]
    improved = local_search_post_opt(
        route,
        vrptw_data["travel"],
        vrptw_data["time_windows"],
        vrptw_data["service_times"],
        iters=10,
    )

    base_eval = evaluate_route_cost(
        route,
        vrptw_data["travel"],
        vrptw_data["time_windows"],
        vrptw_data["service_times"],
        start_node=0,
    )
    improved_eval = evaluate_route_cost(
        improved,
        vrptw_data["travel"],
        vrptw_data["time_windows"],
        vrptw_data["service_times"],
        start_node=0,
    )

    assert improved_eval.feasible
    assert improved_eval.cost <= base_eval.cost + 1e-6
    assert improved_eval.cost < base_eval.cost


def test_local_search_respects_iteration_limit(vrptw_data: dict[str, object]):
    """Zero iterations should leave the route unchanged."""

    route = [1, 3, 2, 4, 5]
    result = local_search_post_opt(
        route,
        vrptw_data["travel"],
        vrptw_data["time_windows"],
        vrptw_data["service_times"],
        iters=0,
    )
    assert result == route
