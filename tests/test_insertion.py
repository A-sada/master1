"""Unit tests for the min insertion cost heuristic."""

from __future__ import annotations

import os
import sys
from typing import Mapping

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import pytest

from routing.heuristics import min_insertion_cost_heur


@pytest.fixture
def base_data() -> dict[str, Mapping]:
    """Provide a simple VRPTW fixture with depot node 0."""

    travel = {
        0: {0: 0.0, 1: 10.0, 2: 12.0, 3: 8.0},
        1: {0: 10.0, 1: 0.0, 2: 6.0, 3: 5.0},
        2: {0: 12.0, 1: 6.0, 2: 0.0, 3: 7.0},
        3: {0: 8.0, 1: 5.0, 2: 7.0, 3: 0.0},
    }
    time_windows = {
        1: (0.0, 100.0),
        2: (0.0, 100.0),
        3: (0.0, 50.0),
    }
    service_times = {1: 5.0, 2: 5.0, 3: 5.0}
    demands = {1: 1.0, 2: 1.5, 3: 2.5}

    return {
        "travel": travel,
        "time_windows": time_windows,
        "service_times": service_times,
        "demands": demands,
    }


def test_insertion_into_empty_route(base_data: dict[str, Mapping]):
    """Inserting into an empty route should give finite delta and position 0."""

    delta, position, feasible = min_insertion_cost_heur(
        route=[],
        task=1,
        travel_matrix=base_data["travel"],
        time_windows=base_data["time_windows"],
        service_times=base_data["service_times"],
    )
    assert feasible
    assert position == 0
    assert delta == pytest.approx(base_data["travel"][0][1])


def test_insertion_best_position(base_data: dict[str, Mapping]):
    """Ensure the heuristic finds the cheapest feasible position."""

    route = [1, 2]
    delta, position, feasible = min_insertion_cost_heur(
        route=route,
        task=3,
        travel_matrix=base_data["travel"],
        time_windows=base_data["time_windows"],
        service_times=base_data["service_times"],
    )
    assert feasible
    assert position == 0
    assert delta == pytest.approx(3.0)


def test_insertion_capacity_block(base_data: dict[str, Mapping]):
    """Capacity violation should mark insertion as infeasible."""

    capacity_state = {"capacity": 4.0, "current_load": 1.0}
    delta, position, feasible = min_insertion_cost_heur(
        route=[1],
        task=3,
        travel_matrix=base_data["travel"],
        time_windows=base_data["time_windows"],
        service_times=base_data["service_times"],
        capacity_state=capacity_state,
        task_demand=base_data["demands"],
    )
    assert not feasible
    assert position == -1
    assert delta == float("inf")


def test_insertion_time_window_infeasible(base_data: dict[str, Mapping]):
    """Inserting outside of time window returns infeasible."""

    time_windows = dict(base_data["time_windows"])
    time_windows[3] = (0.0, 5.0)  # very tight
    delta, position, feasible = min_insertion_cost_heur(
        route=[1, 2],
        task=3,
        travel_matrix=base_data["travel"],
        time_windows=time_windows,
        service_times=base_data["service_times"],
    )
    assert not feasible
    assert position == -1
    assert delta == float("inf")


def test_insertion_with_waiting_penalty_override(base_data: dict[str, Mapping]):
    """Overriding penalties through capacity state should affect delta."""

    capacity_state = {"waiting_penalty": 1.0, "late_penalty": 10.0}
    time_windows = dict(base_data["time_windows"])
    time_windows[2] = (40.0, 120.0)

    default_delta, _, _ = min_insertion_cost_heur(
        route=[1],
        task=2,
        travel_matrix=base_data["travel"],
        time_windows=time_windows,
        service_times=base_data["service_times"],
    )
    delta, _, feasible = min_insertion_cost_heur(
        route=[1],
        task=2,
        travel_matrix=base_data["travel"],
        time_windows=time_windows,
        service_times=base_data["service_times"],
        capacity_state=capacity_state,
    )
    assert feasible
    assert delta > default_delta
