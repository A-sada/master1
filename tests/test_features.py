"""Tests for candidate feature extension hooks."""

from __future__ import annotations

import os
import sys
from typing import List

import pytest

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

MODEL2_ROOT = os.path.join(PROJECT_ROOT, "MODEL2")
if MODEL2_ROOT not in sys.path:
    sys.path.insert(0, MODEL2_ROOT)

from MODEL2.classes import Task
from MODEL2.rl_route_planner import PlannerConfig, VRPTWRoutingEnv
from rl import features as feature_utils


def _build_tasks() -> List[Task]:
    return [
        Task(1, 1.0, 0.0, 1.0, 0.0, 100.0, 0.0),
        Task(2, 0.0, 1.0, 1.0, 0.0, 100.0, 0.0),
    ]


def test_candidate_features_shape_legacy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(feature_utils, "ENABLE_RL_FEATURE_EXT", False)

    env = VRPTWRoutingEnv(PlannerConfig(max_tasks=10))
    _, candidates = env.reset(_build_tasks(), capacity=10.0, dep_x=0.0, dep_y=0.0)

    assert candidates.shape[1] == env.action_dim == 8


def test_candidate_features_extension(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(feature_utils, "ENABLE_RL_FEATURE_EXT", True)

    env = VRPTWRoutingEnv(PlannerConfig(max_tasks=10))
    _, candidates = env.reset(_build_tasks(), capacity=10.0, dep_x=0.0, dep_y=0.0)

    assert candidates.shape[1] == env.action_dim == 12
    first = candidates[0]
    min_insert, slack_raw, tw_width, depot_dist = first[-4:]

    assert pytest.approx(min_insert, rel=1e-5) == pytest.approx(1.0 / (2.0**0.5), rel=1e-5)
    assert pytest.approx(slack_raw, rel=1e-5) == 99.0
    assert pytest.approx(tw_width, rel=1e-5) == 100.0
    assert pytest.approx(depot_dist, rel=1e-5) == 1.0
