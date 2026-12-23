"""Programs over a binder-sized state, and the chains that scan them.

A program's static binder sizes the comprehensions its lets build, as it
sizes its objects. A marginalized chain's cell over `Real n` reads and
returns one object, wherever each `Real n` is written. And when such a
chain cannot be elaborated, a define that calls the program reports the
program's own reason, not that the program is an unknown computation.
"""

from __future__ import annotations

import pytest

from quivers.dsl import loads
from quivers.dsl.compiler._prelude import CompileError
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError

_TABULATED = """\
object Trial : FinSet 1

program law[n : Nat](scale : Real) : Trial -> Real n
    let mean = for i : Fin n. 0.0
    let x : Real n <- sample Normal(loc=mean, scale=scale)
    return x

define run() : Real[Fin 2] !{random} =
    law[2](1.0)
"""

_CHAIN = """\
import std.weights as weights

instance score : Score

object Entry : Real 1

program cell[n : Nat](entry, previous) : Entry * Real n -> Real n
    let spread = for i : Fin n, j : Fin n. select(i == j, 1.0, 0.0)
    let location = LOCATION
    marginalize state : Real n <- MultivariateNormal(loc=location, scale_tril=spread)
        let level = state[0]
        observe residual <- Normal(loc=level, scale=1.0)
    return state

define chain = scan(cell, init=start)

program law[n : Nat](start : Real[Fin n]) : Entry -> Real n
    let path <- apply chain [start]
    return start

define weighed(entries : Real[Fin 3, Fin 1], residual : Real[Fin 3]) : Real[Fin 2] * LogWeight !{} =
    handle score with weights.weigh in
        law[2](entries, [0.0, 0.0], residual)
"""


def _refusal(source: str) -> str:
    """The message a source that fails to compile reports.

    Parameters
    ----------
    source : str
        The source.

    Returns
    -------
    str
        The message.
    """
    with pytest.raises((CompileError, QiecDiagnosticError)) as refused:
        loads(source)
    return str(refused.value)


def test_a_let_comprehension_is_sized_by_the_program_binder() -> None:
    assert loads(_TABULATED).qiec is not None


def test_a_cell_over_a_binder_sized_state_reads_and_returns_one_object() -> None:
    message = _refusal(_CHAIN.replace("LOCATION", "previous"))
    assert "another object than the previous state" not in message
    assert "not a real space of literal width" in message


def test_a_call_of_a_program_the_chain_refuses_reports_the_program_gap() -> None:
    shifted = "for i : Fin n. previous[max(int(i) - 1, 0)]"
    message = _refusal(_CHAIN.replace("LOCATION", shifted))
    assert "unknown computation" not in message
    assert "affine in the previous state" in message
