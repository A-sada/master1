"""Utilities for generating negotiation swap bundles."""

from __future__ import annotations

from itertools import combinations
from typing import Iterable, Iterator, Mapping, Sequence

import config
from negotiation.offer import Offer


def _iter_combinations(pool: Sequence, size: int) -> Iterator[tuple]:
    if size == 0:
        yield tuple()
        return
    yield from combinations(pool, size)


def generate_swap_bundles(
    tasks_a: Sequence,
    tasks_b: Sequence,
    *,
    max_a_size: int = 2,
    max_b_size: int = 2,
    allow_empty_side: bool = True,
    base_meta: Mapping | None = None,
) -> list[Offer]:
    """Return possible swap bundles for two vehicles.

    The helper respects ``config.MULTI_TASK_TRADE`` as a kill switch. When the flag
    is ``False`` only singleton exchanges are generated (one task from at most one
    side) so the negotiation stays compatible with the legacy 1↔1 flow.
    """

    tasks_a_list = list(tasks_a)
    tasks_b_list = list(tasks_b)
    meta = dict(base_meta or {})
    bundles: list[Offer] = []

    if not config.MULTI_TASK_TRADE:
        allowed_pairs = ((1, 0), (0, 1), (1, 1))
        for a_size, b_size in allowed_pairs:
            if a_size > len(tasks_a_list) or b_size > len(tasks_b_list):
                continue
            for bundle_a in _iter_combinations(tasks_a_list, a_size):
                for bundle_b in _iter_combinations(tasks_b_list, b_size):
                    bundles.append(Offer(bundle_A=bundle_a, bundle_B=bundle_b, meta=meta))
        return bundles

    min_a = 0 if allow_empty_side else 1
    min_b = 0 if allow_empty_side else 1

    max_a = min(max_a_size, len(tasks_a_list))
    max_b = min(max_b_size, len(tasks_b_list))

    for a_size in range(min_a, max_a + 1):
        for b_size in range(min_b, max_b + 1):
            if a_size == 0 and b_size == 0:
                continue
            for bundle_a in _iter_combinations(tasks_a_list, a_size):
                for bundle_b in _iter_combinations(tasks_b_list, b_size):
                    bundles.append(Offer(bundle_A=bundle_a, bundle_B=bundle_b, meta=meta))

    return bundles

