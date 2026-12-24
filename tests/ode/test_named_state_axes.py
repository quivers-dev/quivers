"""Integrating a state indexed by a finite type, the times axis first.

``odeint`` and ``sdeint`` return the state at every requested time, as the
type ``S[Fin m]``: for a state ``Real[A]`` the rows are ``Real[Fin m, A]``,
the times axis first and the state's axes after it, in the order the state
writes them. A computation declared to return that type returns the path
directly, whether ``A`` is an enumerated object, an index sort, or the
alphabet of a module parameter.
"""

from __future__ import annotations

import math

import pytest
import torch

from quivers._values import HeldValue
from quivers.dsl import loads
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec import render_static

TOLERANCE = 1e-8
"""The integrator runs at rtol 1e-10 and atol 1e-12; the paths are pinned
against the closed form exp(-t) at this tolerance."""

OBJECT_STATE = """object Component : {n, v}

define decay(t : Real, x : Real[Component]) : Real[Component] !{} =
    return 0.0 - x

define path(times : Real[Fin 3]) : Real[Fin 3, Component] !{} =
    let start = for k : Component. 1.0
    return odeint(decay, start, times, method="tsit5", rtol=1e-10, atol=1e-12)

define run() : Real[Fin 3, Component] !{} =
    path([0.0, 1.0, 2.0])

define second_row() : Real !{} =
    let p <- path([0.0, 1.0, 2.0])
    return p[1, Component.n]
"""

PARAMETER_STATE = """signature Model
    alphabet Component
    define rest() : Real[Component] !{}

module Pair : Model
    export object Component : {n, v}
    export define rest() : Real[Component] !{} =
        return for k : Component. 1.0

define path[m : Nat](module M : Model, times : Real[Fin m]) : Real[Fin m, M.Component] !{} =
    let start <- M.rest()
    let p = odeint(decay, start, times, method="tsit5", rtol=1e-10, atol=1e-12)
    return p
where
    define decay(t : Real, x : Real[M.Component]) : Real[M.Component] !{} =
        return 0.0 - x

define run() : Real[Fin 3, Pair.Component] !{} =
    path[3](Pair, [0.0, 1.0, 2.0])
"""

STOCHASTIC_STATE = """object Component : {n, v}

define drift(t : Real, x : Real[Component]) : Real[Component] !{} =
    return 0.0 - x

define volatility(t : Real, x : Real[Component]) : Real[Component] !{} =
    return 0.0 * x + 0.5

define path(times : Real[Fin 3], z : Real[Fin 2, Component]) : Real[Fin 3, Component] !{} =
    let start = for k : Component. 1.0
    return sdeint(drift, volatility, start, times, z)
"""


def _path(value: HeldValue) -> torch.Tensor:
    assert isinstance(value, torch.Tensor)
    return value


def _decay() -> torch.Tensor:
    column = torch.tensor([math.exp(-t) for t in (0.0, 1.0, 2.0)], dtype=torch.float64)
    return column.unsqueeze(1).expand(3, 2)


@pytest.mark.parametrize("source", [OBJECT_STATE, PARAMETER_STATE])
def test_odeint_returns_the_times_axis_before_a_named_state_axis(source: str) -> None:
    program = loads(source)
    torch.testing.assert_close(
        _path(program.run("run").value), _decay(), rtol=0.0, atol=TOLERANCE
    )
    assert program.qiec is not None
    run = next(item for item in program.qiec.computations if item.name == "run")
    rendered = render_static(run.type.result)
    assert rendered.startswith("Real[Fin 3, ") and "Component" in rendered


def test_the_path_is_read_by_a_time_and_a_symbol() -> None:
    program = loads(OBJECT_STATE)
    value = _path(program.run("second_row").value)
    assert abs(value.item() - math.exp(-1.0)) < TOLERANCE


def test_the_state_axis_first_is_another_type() -> None:
    with pytest.raises(QiecDiagnosticError, match="write the transpose"):
        loads(
            OBJECT_STATE.replace(
                "define path(times : Real[Fin 3]) : Real[Fin 3, Component]",
                "define path(times : Real[Fin 3]) : Real[Component, Fin 3]",
            )
        )


def test_sdeint_returns_the_times_axis_before_a_named_state_axis() -> None:
    program = loads(STOCHASTIC_STATE)
    assert program.qiec is not None
    path = next(item for item in program.qiec.computations if item.name == "path")
    assert render_static(path.type.result) == "Real[Fin 3, Component]"
    times = torch.tensor([0.0, 1.0, 2.0], dtype=torch.float64)
    z = torch.tensor([[0.5, -1.0], [2.0, 0.25]], dtype=torch.float64)
    labeled = {
        "dims": ["Fin 2", "Component"],
        "coords": {"Fin 2": [0, 1], "Component": ["Component.n", "Component.v"]},
        "data": z.tolist(),
    }
    rows = _path(program.run("path", times, labeled).value)
    # one Euler-Maruyama step per unit interval: x + (0 - x) h + 0.5 sqrt(h) z
    expected = torch.empty(3, 2, dtype=torch.float64)
    expected[0] = 1.0
    for step in range(2):
        drift = 0.0 - expected[step]
        expected[step + 1] = (
            expected[step] + drift * 1.0 + 0.5 * math.sqrt(1.0) * z[step]
        )
    torch.testing.assert_close(rows, expected, rtol=0.0, atol=1e-12)
