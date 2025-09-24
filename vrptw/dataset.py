"""Dataset utilities for VRPTW benchmark instances."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence

from MODEL2.classes import Task

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class VRPTWInstance:
    """Parsed VRPTW instance describing depot, capacity, and customers."""

    name: str
    vehicle_count: int
    capacity: float
    depot: Task
    customers: List[Task]
    source_path: Path


def _strip_lines(path: Path) -> List[str]:
    raw = path.read_text(encoding="utf-8", errors="ignore")
    stripped = [line.strip() for line in raw.splitlines() if line.strip()]
    return stripped


def _extract_vehicle_info(lines: Sequence[str]) -> tuple[int, float]:
    vehicle_count = None
    capacity = None
    for idx, line in enumerate(lines):
        upper = line.upper()
        if "VEHICLE" in upper:
            probe_idx = idx + 1
            while probe_idx < len(lines):
                tokens = lines[probe_idx].split()
                if len(tokens) >= 2 and tokens[0].replace(".", "", 1).isdigit():
                    vehicle_count = int(float(tokens[0]))
                    capacity = float(tokens[1])
                    break
                probe_idx += 1
            break
    if vehicle_count is None or capacity is None:
        raise ValueError("Could not locate vehicle count and capacity in VRPTW file")
    return vehicle_count, capacity


def _find_customer_start(lines: Sequence[str]) -> int:
    start_idx = None
    for idx, line in enumerate(lines):
        if line.upper().startswith("CUSTOMER"):
            probe_idx = idx + 1
            while probe_idx < len(lines):
                tokens = lines[probe_idx].split()
                if tokens and tokens[0].lstrip("+-").isdigit():
                    start_idx = probe_idx
                    break
                probe_idx += 1
            if start_idx is not None:
                break
    if start_idx is None:
        raise ValueError("Could not locate customer section in VRPTW file")
    return start_idx


def parse_instance(path: Path) -> VRPTWInstance:
    """Parse a VRPTW benchmark file into an instance description."""

    lines = _strip_lines(path)
    if not lines:
        raise ValueError(f"VRPTW file {path} is empty")

    name = lines[0]
    vehicle_count, capacity = _extract_vehicle_info(lines)
    customer_start = _find_customer_start(lines)

    depot = None
    customers: List[Task] = []

    scenario_id = path.stem

    for line in lines[customer_start:]:
        tokens = line.split()
        if len(tokens) < 7:
            continue
        try:
            cust_id = int(float(tokens[0]))
            x_coord = float(tokens[1])
            y_coord = float(tokens[2])
            demand = float(tokens[3])
            ready_time = float(tokens[4])
            due_date = float(tokens[5])
            service_time = float(tokens[6])
        except ValueError as exc:  # pragma: no cover - defensive guard
            LOGGER.debug("Skipping malformed line '%s' in %s: %s", line, path, exc)
            continue
        task = Task(
            cust_id,
            x_coord,
            y_coord,
            demand,
            ready_time,
            due_date,
            service_time,
        )
        setattr(task, "scenario_id", scenario_id)
        if cust_id == 0:
            depot = task
        else:
            customers.append(task)

    if depot is None:
        raise ValueError(f"VRPTW file {path} does not define depot (customer 0)")

    return VRPTWInstance(
        name=name,
        vehicle_count=vehicle_count,
        capacity=capacity,
        depot=depot,
        customers=customers,
        source_path=path,
    )


def discover_instances(root: Path) -> List[Path]:
    """Return all candidate instance files beneath the root directory."""

    if not root.exists():
        raise FileNotFoundError(root)
    candidates = sorted(
        path
        for path in root.rglob("*.txt")
        if path.is_file()
    )
    return candidates


def load_instances(root: Path) -> List[VRPTWInstance]:
    """Load and parse every VRPTW instance underneath the given root."""

    instances: List[VRPTWInstance] = []
    for path in discover_instances(root):
        try:
            instance = parse_instance(path)
        except Exception as exc:
            LOGGER.warning("Failed to parse %s: %s", path, exc)
            continue
        instances.append(instance)
    if not instances:
        raise ValueError(f"No VRPTW instances found under {root}")
    return instances


def clone_task(task: Task) -> Task:
    """Create a fresh copy of a task to avoid shared mutable state."""

    clone = Task(
        task.id,
        task.x_coordinate,
        task.y_coordinate,
        task.weight,
        task.ready_time,
        task.due_date,
        task.service_time,
    )
    if hasattr(task, "scenario_id"):
        setattr(clone, "scenario_id", getattr(task, "scenario_id"))
    return clone


def build_capacity_limited_batches(
    tasks: Sequence[Task],
    capacity: float,
    max_tasks: int,
    *,
    shuffle_seed: int | None = None,
) -> List[List[Task]]:
    """Group tasks into batches that fit within capacity and length constraints."""

    import random

    scenario_ids = {
        getattr(task, "scenario_id")
        for task in tasks
        if hasattr(task, "scenario_id")
    }
    if len(scenario_ids) > 1:
        raise ValueError("Tasks from multiple VRPTW scenarios cannot be batched together.")

    candidates = [clone_task(task) for task in tasks if task.weight <= capacity]
    if not candidates:
        return []
    rng = random.Random(shuffle_seed)
    rng.shuffle(candidates)

    batches: List[List[Task]] = []
    current: List[Task] = []
    current_load = 0.0
    for task in candidates:
        task_load = float(task.weight)
        if current and (len(current) >= max_tasks or current_load + task_load > capacity):
            batches.append(current)
            current = []
            current_load = 0.0
        if task_load > capacity:
            continue
        current.append(task)
        current_load += task_load
    if current:
        batches.append(current)
    return batches


__all__ = [
    "VRPTWInstance",
    "parse_instance",
    "discover_instances",
    "load_instances",
    "clone_task",
    "build_capacity_limited_batches",
]
