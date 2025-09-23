from __future__ import annotations

from typing import Callable, Iterable, Optional, Sequence, Tuple


TaskType = object
TravelTimeFn = Callable[[TaskType, TaskType], float]


def format_feasibility_entry(feasible: Optional[bool], reason: Optional[str]) -> Optional[str]:
    if feasible is None:
        return None
    if feasible:
        return "True" if not reason else f"True:{reason}"
    if reason:
        return f"False:{reason}"
    return "False"


def feasible(
    route: Sequence[TaskType],
    remove_tasks: Optional[Iterable[TaskType]] = None,
    add_tasks: Optional[Iterable[TaskType]] = None,
    *,
    capacity: Optional[float] = None,
    current_load: Optional[float] = None,
    depot: Optional[TaskType] = None,
    travel_time_fn: Optional[TravelTimeFn] = None,
    start_time: float = 0.0,
    time_windows: Optional[dict] = None,
    service_times: Optional[dict] = None,
) -> Tuple[bool, Optional[str]]:
    if travel_time_fn is None:
        raise ValueError("travel_time_fn must be provided")

    remove_list = [task for task in (remove_tasks or []) if task is not None]
    add_list = [task for task in (add_tasks or []) if task is not None]

    base_route: list[TaskType] = []
    removed_weight = 0.0
    remaining_remove = list(remove_list)
    for task in route or []:
        if remaining_remove and task in remaining_remove:
            removed_weight += getattr(task, "weight", 0.0)
            remaining_remove.remove(task)
        else:
            base_route.append(task)

    added_weight = sum(getattr(task, "weight", 0.0) for task in add_list)
    if capacity is not None and current_load is not None:
        new_load = current_load - removed_weight + added_weight
        if new_load > capacity + 1e-9:
            return False, "capacity"

    if not _is_route_feasible(base_route, depot, travel_time_fn, start_time, time_windows, service_times):
        return False, "time_window"

    working_route = list(base_route)
    for task in add_list:
        inserted = False
        for idx in range(len(working_route) + 1):
            candidate = working_route[:idx] + [task] + working_route[idx:]
            if _is_route_feasible(candidate, depot, travel_time_fn, start_time, time_windows, service_times):
                working_route = candidate
                inserted = True
                break
        if not inserted:
            return False, "insertion_fail"

    return True, None


def feasible_both_sides(
    route_a: Sequence[TaskType],
    route_b: Sequence[TaskType],
    *,
    remove_from_a: Optional[Iterable[TaskType]] = None,
    add_to_a: Optional[Iterable[TaskType]] = None,
    remove_from_b: Optional[Iterable[TaskType]] = None,
    add_to_b: Optional[Iterable[TaskType]] = None,
    capacity_a: Optional[float] = None,
    capacity_b: Optional[float] = None,
    current_load_a: Optional[float] = None,
    current_load_b: Optional[float] = None,
    depot_a: Optional[TaskType] = None,
    depot_b: Optional[TaskType] = None,
    travel_time_fn: Optional[TravelTimeFn] = None,
    start_time_a: float = 0.0,
    start_time_b: float = 0.0,
    time_windows_a: Optional[dict] = None,
    time_windows_b: Optional[dict] = None,
    service_times_a: Optional[dict] = None,
    service_times_b: Optional[dict] = None,
) -> Tuple[bool, Optional[str], Optional[str]]:
    if travel_time_fn is None:
        raise ValueError("travel_time_fn must be provided")

    ok_a, reason_a = feasible(
        route_a,
        remove_from_a,
        add_to_a,
        capacity=capacity_a,
        current_load=current_load_a,
        depot=depot_a,
        travel_time_fn=travel_time_fn,
        start_time=start_time_a,
        time_windows=time_windows_a,
        service_times=service_times_a,
    )
    ok_b, reason_b = feasible(
        route_b,
        remove_from_b,
        add_to_b,
        capacity=capacity_b,
        current_load=current_load_b,
        depot=depot_b,
        travel_time_fn=travel_time_fn,
        start_time=start_time_b,
        time_windows=time_windows_b,
        service_times=service_times_b,
    )
    return ok_a and ok_b, reason_a, reason_b


def _is_route_feasible(
    route: Sequence[TaskType],
    depot: Optional[TaskType],
    travel_time_fn: TravelTimeFn,
    start_time: float,
    time_windows: Optional[dict],
    service_times: Optional[dict],
) -> bool:
    current = depot
    current_time = start_time

    for task in route:
        travel = travel_time_fn(current, task) if current is not None else 0.0
        current_time += travel
        ready, due = _get_time_window(task, time_windows)
        if current_time < ready:
            current_time = ready
        service_duration = _get_service_time(task, service_times)
        if current_time > due + 1e-9:
            return False
        current_time += service_duration
        current = task

    return True


def _get_time_window(task: TaskType, overrides: Optional[dict]) -> Tuple[float, float]:
    if overrides and getattr(task, "id", None) in overrides:
        return overrides[getattr(task, "id")]
    ready = getattr(task, "ready_time", 0.0)
    due = getattr(task, "due_date", float("inf"))
    return ready, due


def _get_service_time(task: TaskType, overrides: Optional[dict]) -> float:
    if overrides and getattr(task, "id", None) in overrides:
        return overrides[getattr(task, "id")]
    return getattr(task, "service_time", 0.0)
