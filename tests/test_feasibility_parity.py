"""Parity tests between negotiation responses and contract signing outcomes."""

from __future__ import annotations

import enum
import os
import sys
import types
from typing import Iterable

import pytest


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

MODEL2_ROOT = os.path.join(PROJECT_ROOT, "MODEL2")
if MODEL2_ROOT not in sys.path:
    sys.path.insert(0, MODEL2_ROOT)


def _ensure_negmas_stub() -> None:
    try:
        import negmas  # type: ignore  # noqa: F401
        return
    except ModuleNotFoundError:
        pass

    # Minimal stub so the negotiation agents can be imported without the real
    # ``negmas`` dependency installed on the CI environment.
    stub = types.ModuleType("negmas")

    class _DummyBase:
        def __init__(self, *args, **kwargs):
            return

    class ResponseType(enum.Enum):
        ACCEPT_OFFER = "ACCEPT"
        REJECT_OFFER = "REJECT"
        END_NEGOTIATION = "END"

    class SAOState:
        def __init__(self, step: int | None = None):
            self.step = step

    stub.AspirationNegotiator = _DummyBase
    stub.SAONegotiator = _DummyBase
    stub.ResponseType = ResponseType
    stub.SAOMechanism = _DummyBase
    stub.Issue = _DummyBase
    stub.Agent = _DummyBase

    sys.modules["negmas"] = stub

    negotiators_mod = types.ModuleType("negmas.negotiators")
    negotiators_mod.Controller = _DummyBase
    sys.modules["negmas.negotiators"] = negotiators_mod

    outcomes_mod = types.ModuleType("negmas.outcomes")
    class Outcome:  # noqa: D401 - simple placeholder
        """Stand-in for negmas outcome objects."""

        def __init__(self, *args, **kwargs):
            return

    outcomes_mod.Outcome = Outcome
    sys.modules["negmas.outcomes"] = outcomes_mod

    preferences_pkg = types.ModuleType("negmas.preferences")
    sys.modules["negmas.preferences"] = preferences_pkg

    base_ufun_mod = types.ModuleType("negmas.preferences.base_ufun")
    class BaseUtilityFunction:  # noqa: D401 - simple placeholder
        """Stand-in for negmas utility functions."""

        def __init__(self, *args, **kwargs):
            return

    base_ufun_mod.BaseUtilityFunction = BaseUtilityFunction
    sys.modules["negmas.preferences.base_ufun"] = base_ufun_mod

    pref_mod = types.ModuleType("negmas.preferences.preferences")
    class Preferences:  # noqa: D401 - simple placeholder
        """Stand-in for negmas preference objects."""

        def __init__(self, *args, **kwargs):
            return

    pref_mod.Preferences = Preferences
    sys.modules["negmas.preferences.preferences"] = pref_mod

    sao_mod = types.ModuleType("negmas.sao")
    sao_mod.SAOState = SAOState
    sys.modules["negmas.sao"] = sao_mod

    sao_common_mod = types.ModuleType("negmas.sao.common")
    sao_common_mod.ResponseType = ResponseType
    sys.modules["negmas.sao.common"] = sao_common_mod

    situated_mod = types.ModuleType("negmas.situated")
    situated_mod.Agent = _DummyBase
    sys.modules["negmas.situated"] = situated_mod


_ensure_negmas_stub()


from classes import Agree, Balletin, Task  # noqa: E402
from negotiation.offer import Offer  # noqa: E402

from MODEL2.Strategy_Vehicle_ver1 import Vehicle  # noqa: E402
from MODEL2.Vehicle_Negotiatior import ResponseType, VehicleNegotiator  # noqa: E402
import config  # noqa: E402


def _make_board() -> Balletin:
    board = Balletin(using=False, time_board=None, area_board=None, X=100, n=1, zones=[])
    board.n_steps = 0
    board.max_steps = 5
    board.dep_x = 0.0
    board.dep_y = 0.0
    return board


def _make_task(idx: int, *, x: float, y: float, weight: float = 1.0) -> Task:
    return Task(idx, x, y, weight, 0.0, 100.0, 0.0)


def _make_vehicle(vehicle_id: str, tasks: Iterable[Task], board: Balletin, *, max_weight: float = 10.0) -> Vehicle:
    vehicle = Vehicle(vehicle_id, max_weight=max_weight, dep_x=0.0, dep_y=0.0)
    vehicle.set_balletin(board)
    vehicle.tasks = list(tasks)
    vehicle.first_step()
    return vehicle


def _make_negotiator(vehicle: Vehicle, partner_vehicle: Vehicle, step: int = 1) -> VehicleNegotiator:
    negotiator = vehicle.make_neg_agent(step=step, negotiation_id="unit", offer_log_path=None)
    negotiator.tasks = list(vehicle.tasks)
    negotiator.current_weight = vehicle.current_weight
    negotiator.max_weight = vehicle.max_weight
    negotiator.arrival_time_list = list(vehicle.arrival_time_list)
    negotiator.negotiation_partner_id = partner_vehicle.id
    return negotiator


@pytest.fixture(autouse=True)
def _reset_config(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "SAFE_TRADE_ON_ZERO", False)


def test_accept_response_matches_contract_signing() -> None:
    board = _make_board()
    task_a = _make_task(1, x=10.0, y=0.0)
    task_b = _make_task(2, x=0.0, y=10.0)

    vehicle_a = _make_vehicle("A", [task_a], board)
    vehicle_b = _make_vehicle("B", [task_b], board)

    negotiator_a = _make_negotiator(vehicle_a, vehicle_b)
    negotiator_b = _make_negotiator(vehicle_b, vehicle_a)

    negotiator_a.partner_negotiator = negotiator_b
    negotiator_b.partner_negotiator = negotiator_a

    offer = Offer(bundle_A=(task_a,), bundle_B=(task_b,), meta={})

    response = negotiator_b.respond(state=None, offer=offer, source="pytest")
    assert response == ResponseType.ACCEPT_OFFER

    agreement = Agree(vehicle_a, vehicle_b, task_a, task_b)
    signed_a = vehicle_a.sign_contracts([agreement])
    signed_b = vehicle_b.sign_contracts([agreement])

    assert agreement in signed_a
    assert agreement in signed_b


def test_reject_response_blocks_contract() -> None:
    board = _make_board()
    task_a = _make_task(10, x=5.0, y=5.0)
    task_b = _make_task(11, x=-5.0, y=-5.0)
    bogus = _make_task(999, x=100.0, y=100.0)

    vehicle_a = _make_vehicle("A", [task_a], board)
    vehicle_b = _make_vehicle("B", [task_b], board)

    negotiator_a = _make_negotiator(vehicle_a, vehicle_b)
    negotiator_b = _make_negotiator(vehicle_b, vehicle_a)

    negotiator_a.partner_negotiator = negotiator_b
    negotiator_b.partner_negotiator = negotiator_a

    infeasible_offer = Offer(bundle_A=(bogus,), bundle_B=tuple(), meta={})

    response = negotiator_b.respond(state=None, offer=infeasible_offer, source="pytest")
    assert response == ResponseType.REJECT_OFFER

    agreement = Agree(vehicle_a, vehicle_b, bogus, None)
    assert agreement not in vehicle_a.sign_contracts([agreement])
    assert agreement not in vehicle_b.sign_contracts([agreement])


def test_capacity_violation_rejected_by_both_layers() -> None:
    board = _make_board()
    task_a = _make_task(21, x=6.0, y=0.0, weight=1.0)
    task_b = _make_task(22, x=0.0, y=6.0, weight=1.0)

    vehicle_a = _make_vehicle("A", [task_a], board, max_weight=2.0)
    vehicle_b = _make_vehicle("B", [task_b], board, max_weight=1.0)

    negotiator_a = _make_negotiator(vehicle_a, vehicle_b)
    negotiator_b = _make_negotiator(vehicle_b, vehicle_a)

    negotiator_a.partner_negotiator = negotiator_b
    negotiator_b.partner_negotiator = negotiator_a

    transfer_offer = Offer(bundle_A=(task_a,), bundle_B=tuple(), meta={})

    response = negotiator_b.respond(state=None, offer=transfer_offer, source="pytest")
    assert response == ResponseType.REJECT_OFFER

    agreement = Agree(vehicle_a, vehicle_b, task_a, None)
    assert agreement not in vehicle_b.sign_contracts([agreement])

