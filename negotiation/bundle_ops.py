from copy import deepcopy
from typing import Iterable, Any, Tuple, Optional, Sequence, Callable

from negotiation.offer import Offer

TravelTimeFn = Callable[[Any, Any], float]


class SwapFail(Exception):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def _remove_tasks(route: Sequence[Any], tasks: Iterable[Any]) -> Sequence[Any]:
    updated = list(route)
    for task in tasks:
        if task is None:
            continue
        try:
            updated.remove(task)
        except ValueError as exc:
            raise SwapFail("missing_task") from exc
    return updated


def _best_insertion_point(route: Sequence[Any], task: Any, depot: Any, travel_time_fn: TravelTimeFn) -> int:
    if task is None:
        return len(route)
    current_best = None
    best_index = len(route)
    prev = depot
    for idx in range(len(route) + 1):
        next_task = route[idx] if idx < len(route) else depot
        delta = (
            travel_time_fn(prev, task)
            + travel_time_fn(task, next_task)
            - travel_time_fn(prev, next_task)
        )
        if current_best is None or delta < current_best:
            current_best = delta
            best_index = idx
        if idx < len(route):
            prev = route[idx]
    return best_index


def _insert_tasks(route: Sequence[Any], tasks: Iterable[Any], depot: Any, travel_time_fn: TravelTimeFn) -> Sequence[Any]:
    updated = list(route)
    for task in tasks:
        if task is None:
            continue
        insert_at = _best_insertion_point(updated, task, depot, travel_time_fn)
        updated.insert(insert_at, task)
    return updated


def simulate_swap(
    route_a: Sequence[Any],
    route_b: Sequence[Any],
    offer: Offer,
    travel_time_fn: TravelTimeFn,
    depot_a: Any,
    depot_b: Any,
) -> Tuple[Optional[Sequence[Any]], Optional[Sequence[Any]], str]:
    try:
        after_remove_a = _remove_tasks(route_a, offer.bundle_A)
        after_remove_b = _remove_tasks(route_b, offer.bundle_B)
        final_a = _insert_tasks(after_remove_a, offer.bundle_B, depot_a, travel_time_fn)
        final_b = _insert_tasks(after_remove_b, offer.bundle_A, depot_b, travel_time_fn)
    except SwapFail as exc:
        return None, None, exc.reason
    return final_a, final_b, "ok"


def apply_swap_atomic(vehicle_a, vehicle_b, offer: Offer, travel_time_fn: TravelTimeFn, depot_a: Any, depot_b: Any):
    new_route_a, new_route_b, reason = simulate_swap(
        vehicle_a.tasks,
        vehicle_b.tasks,
        offer,
        travel_time_fn,
        depot_a,
        depot_b,
    )
    if reason != "ok":
        return False, reason
    vehicle_a.tasks = list(new_route_a or [])
    vehicle_b.tasks = list(new_route_b or [])
    if hasattr(vehicle_a, "current_weight"):
        vehicle_a.current_weight = sum(getattr(task, "weight", 0) for task in vehicle_a.tasks)
    if hasattr(vehicle_b, "current_weight"):
        vehicle_b.current_weight = sum(getattr(task, "weight", 0) for task in vehicle_b.tasks)
    return True, "applied"
