import math
from typing import Iterable, Sequence

from Strategy_Vehicle_ver1 import Vehicle
from negmas import SAOMechanism
from negotiation.offer import Offer
from VRPTW_functions import euclidean_distance


_P_MIN = 0.35
_WEIGHTS = (0.8, -0.6, 0.5, -0.3)
_BIAS = 0.1


def _sigmoid(value: float) -> float:
    return 1.0 / (1.0 + math.exp(-value))


def _capacity_slack(vehicle: Vehicle, incoming: Sequence, outgoing: Sequence) -> float:
    incoming_weight = sum(getattr(task, "weight", 0.0) for task in incoming if task is not None)
    outgoing_weight = sum(getattr(task, "weight", 0.0) for task in outgoing if task is not None)
    projected_load = vehicle.current_weight - outgoing_weight + incoming_weight
    slack = max(0.0, vehicle.max_weight - projected_load)
    return slack / max(vehicle.max_weight, 1.0)


def _estimate_insertion_cost(vehicle: Vehicle, incoming: Sequence, outgoing: Sequence) -> float:
    retained_route = [task for task in vehicle.tasks if task not in outgoing]
    if not incoming:
        return 0.0
    if not retained_route:
        retained_route = [task for task in vehicle.tasks if task is not None]
    if not retained_route:
        return 0.0
    total = 0.0
    for task in incoming:
        if task is None:
            continue
        nearest = min(
            euclidean_distance(task, other)
            for other in retained_route
            if other is not None and other is not task
        ) if retained_route else 0.0
        total += nearest
    avg = total / max(len([t for t in incoming if t is not None]), 1)
    return min(avg / 50.0, 2.0)


def _time_window_overlap(vehicle: Vehicle, incoming: Sequence, outgoing: Sequence) -> float:
    active_tasks = [task for task in vehicle.tasks if task not in outgoing and task is not None]
    if not incoming:
        return 0.5
    if not active_tasks:
        active_tasks = [task for task in vehicle.tasks if task is not None]
    if not active_tasks:
        return 0.5
    avg_ready = sum(getattr(task, "ready_time", 0.0) for task in active_tasks) / len(active_tasks)
    avg_due = sum(getattr(task, "due_date", avg_ready) for task in active_tasks) / len(active_tasks)
    overlaps = []
    for task in incoming:
        if task is None:
            continue
        ready = getattr(task, "ready_time", avg_ready)
        due = getattr(task, "due_date", avg_due)
        window = max(0.0, min(due, avg_due) - max(ready, avg_ready))
        duration = max(due - ready, 1.0)
        overlaps.append(window / duration)
    if not overlaps:
        return 0.5
    return sum(overlaps) / len(overlaps)


def _distance_score(vehicle: Vehicle, incoming: Sequence) -> float:
    if not incoming:
        return 0.3
    depot_x = getattr(vehicle, "dep_x", 0.0)
    depot_y = getattr(vehicle, "dep_y", 0.0)
    distances = []
    for task in incoming:
        if task is None:
            continue
        distance = math.hypot(
            depot_x - getattr(task, "x_coordinate", depot_x),
            depot_y - getattr(task, "y_coordinate", depot_y),
        )
        distances.append(distance)
    if not distances:
        return 0.3
    avg_distance = sum(distances) / len(distances)
    return min(avg_distance / 100.0, 2.0)


def accept_prob(vehicle_b: Vehicle, incoming: Sequence, outgoing: Sequence) -> float:
    features = (
        _capacity_slack(vehicle_b, incoming, outgoing),
        _estimate_insertion_cost(vehicle_b, incoming, outgoing),
        _time_window_overlap(vehicle_b, incoming, outgoing),
        _distance_score(vehicle_b, incoming),
    )
    linear = sum(w * x for w, x in zip(_WEIGHTS, features)) + _BIAS
    return _sigmoid(linear)


def _score_outcome(vehicle_b: Vehicle, task_a, task_b):
    incoming = [task_a] if task_a is not None else []
    outgoing = [task_b] if task_b is not None else []
    probability = accept_prob(vehicle_b, incoming, outgoing)
    data = {"taskA": task_a, "taskB": task_b, "accept_prob": probability}
    return probability, data


def _filter_outcomes(vehicle_b: Vehicle, outcomes: Iterable[dict]) -> list[dict]:
    scored = [_score_outcome(vehicle_b, item.get("taskA"), item.get("taskB")) for item in outcomes]
    if not scored:
        return []
    filtered = [data for prob, data in scored if prob >= _P_MIN]
    if filtered:
        return filtered
    best_prob, best_data = max(scored, key=lambda pair: pair[0])
    return [best_data]


def Nego1(vehicleA, vehicleB, NegA, NegB):
    raw_outcomes = (
        {"taskA": taskA, "taskB": taskB}
        for taskA in vehicleA.tasks
        for taskB in vehicleB.tasks + [None]
    )
    outcomes = _filter_outcomes(vehicleB, raw_outcomes)

    mechanism = SAOMechanism(
        outcomes=outcomes,
        n_steps=40,
    )
    mechanism.add(NegA)
    mechanism.add(NegB)
    result = mechanism.run()
    return result
