"""A map over scanned states reads states that carry a host value.

A tensor of records with a ``D.List`` field has no tensor form, so it is a
tuple of host values. A comprehension that selects its entries by its
index, such as a ``map`` over the states a ``scan`` returns, is evaluated an
index at a time, as a ``fold`` over the same states is.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.testing import run_module

_STATES = """\
import std.data as D

record St {count : Int, pending : D.List[Real], emitted : Bool}
record Plain {count : Int, emitted : Bool}

define step(state : St) : St !{} =
    let pending <- D.append(state.pending, D.Cons(real(state.count), D.Nil))
    let next : St = {count = state.count + 1, pending = pending, emitted = state.count % 2 == 0}
    return next

define plain_step(state : Plain) : Plain !{} =
    let next : Plain = {count = state.count + 1, emitted = state.count % 2 == 0}
    return next

define states_of[Event : Nat]() : St[Fin Event] !{} =
    let start : St = {count = 0, pending = D.Nil, emitted = false}
    let steps = for i : Fin Event. int(i)
    scan(steps, start, state -> k -> step(state))

define plain_states_of[Event : Nat]() : Plain[Fin Event] !{} =
    let start : Plain = {count = 0, emitted = false}
    let steps = for i : Fin Event. int(i)
    scan(steps, start, state -> k -> plain_step(state))

define folded_count() : Real !{} =
    let states <- states_of[4]()
    fold(states, 0.0, total -> s -> select(s.emitted, total + 1.0, total))

define emitted_count() : Real !{} =
    let states <- states_of[4]()
    let emitted = map(states, s -> s.emitted)
    return sum(real(emitted))

define plain_count() : Real !{} =
    let states <- plain_states_of[4]()
    let emitted = map(states, s -> s.emitted)
    return sum(real(emitted))

test "a fold reads the scanned states of a state that carries a list" [numbers=float64] =
    expect folded_count() == 2.0 within 1e-12

test "a map reads the scanned states of a state without a list" [numbers=float64] =
    expect plain_count() == 2.0 within 1e-12

test "a map reads the scanned states of a state that carries a list" [numbers=float64] =
    expect emitted_count() == 2.0 within 1e-12
"""


@pytest.fixture(scope="module")
def statuses(tmp_path_factory: pytest.TempPathFactory) -> dict[str, str]:
    """Run the module's tests once.

    Parameters
    ----------
    tmp_path_factory : pytest.TempPathFactory
        The temporary directory factory.

    Returns
    -------
    dict[str, str]
        Each test's status, with its detail when it did not pass.
    """
    root: Path = tmp_path_factory.mktemp("states")
    path = root / "states.qvr"
    path.write_text(_STATES)
    report = run_module(path, roots=(root,))
    assert not report.error, report.error
    return {
        result.name: result.status
        if result.status == "passed"
        else f"{result.status}: {result.detail}"
        for result in report.results
    }


@pytest.mark.parametrize(
    "name",
    [
        "a fold reads the scanned states of a state that carries a list",
        "a map reads the scanned states of a state without a list",
        "a map reads the scanned states of a state that carries a list",
    ],
)
def test_scanned_states_are_read(statuses: dict[str, str], name: str) -> None:
    assert statuses[name] == "passed"
