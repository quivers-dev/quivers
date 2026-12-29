"""What one computation names and reads is its own, whatever stands beside it."""

from __future__ import annotations

import pytest

from quivers.dsl import loads
from quivers.qiec import NamedComputation
from quivers.qiec.serialization import fingerprint

COLORS = "object C : {p, q, r}\nobject Out : Real 1\n"

CHOICE = """
define choice(v : Real[C]) : C !{} =
    let y = argmax(v)
    return y
"""

CHOOSER = """
program chooser(v : Real[C]) : C -> FinSet 3
    let y = argmax(v)
    return y
"""

KEPT = """
define kept(y : Fin 3) : Fin 3 !{} =
    return y
"""


def _computation(source: str, name: str) -> NamedComputation:
    """Load a source and find one of its computations.

    Parameters
    ----------
    source : str
        The QVR source.
    name : str
        The computation's name.

    Returns
    -------
    NamedComputation
        The checked computation.
    """
    core = loads(source).qiec
    assert core is not None
    return next(item for item in core.computations if item.name == name)


@pytest.mark.parametrize("beside", [CHOICE, CHOOSER], ids=["define", "program"])
def test_a_parameter_named_as_another_body_s_binder_is_itself(beside: str) -> None:
    # the binder of `choice` holds a position of type `Fin 3`, which the
    # name reads as the element there; `kept` takes a position and returns it
    alone = _computation(COLORS + KEPT, "kept")
    after = _computation(COLORS + beside + KEPT, "kept")
    assert fingerprint(after) == fingerprint(alone)


MAPPED = """
define mapped(v : Real[C]) : Real[C] !{} =
    return map(softmax(v), x -> x + 1.0)
"""

POSITIONED = """
program positioned(y : Fin 3, w : Real[Fin 3]) : C -> Out
    let read = w[y]
    return read
"""

APPLIED = """
define applied(f : Real -> Real, x : Real) : Real !{} =
    let y <- f(x)
    return y
"""

SHIFTED = """
define shifted(x : Real) : Real !{} =
    let y <- applied(z -> z + x, x)
    return y
"""

MEASURED = """
define tagged(f : (C + Bool) -> Int, x : C + Bool) : Int !{} =
    let y <- f(x)
    return y

define measured(c : C + Bool) : Int !{} =
    let y <- tagged(case { inj[0](a) => 1, inj[1](b) => 2 }, c)
    return y
"""

SPLIT = """
define base() : <a : Real> -> Real !{} =
    return case { a(x) => x }

define split() : <a : Real, b : Real> -> Real !{} =
    let on_a <- base()
    return on_a ++ case { b(x) => 2.0 * x }
"""

DESTRUCTURED = """
family Pair : Type
    constructor Two : Real, Real -> Pair

define doubled(x : Real) : Pair !{} =
    return Two(x, x)

define total(x : Real) : Real !{} =
    let Two(a, b) <- doubled(x)
    return a + b
"""


@pytest.mark.parametrize(
    ("source", "name"),
    [
        (APPLIED + SHIFTED, "shifted"),
        (MEASURED, "measured"),
        (SPLIT, "split"),
        (DESTRUCTURED, "total"),
    ],
    ids=["function", "sum case", "variant split", "destructuring"],
)
def test_a_generated_name_holds_no_line(source: str, name: str) -> None:
    here = _computation(COLORS + source, name)
    below = _computation(COLORS + "\n\n\n" + source, name)
    assert fingerprint(below) == fingerprint(here)


SAMPLED = """
program sampled(v : Real[C]) : C -> FinSet 3
    let shift <- sample Normal(loc=0.0, scale=1.0)
    let moved = map(softmax(v), x -> x + shift)
    let y = argmax(moved)
    return y
"""


def test_a_computation_numbers_its_own_locals() -> None:
    core = loads(COLORS + SAMPLED).qiec
    assert core is not None
    assert "__map_source_1" in str(core.computations)
    alone = _computation(COLORS + MAPPED, "mapped")
    after = _computation(COLORS + SAMPLED + MAPPED, "mapped")
    assert "__map_source_1" in str(alone.body)
    assert fingerprint(after) == fingerprint(alone)


def test_a_program_reads_its_own_binders() -> None:
    alone = _computation(COLORS + POSITIONED, "positioned")
    after = _computation(COLORS + CHOOSER + POSITIONED, "positioned")
    assert fingerprint(after) == fingerprint(alone)
