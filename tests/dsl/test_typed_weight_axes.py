"""Indexed relation weights are typed by the objects their axes range over.

A weight ``w[x, y]`` with ``x`` over the enumerated object ``Sigma`` and
``y`` over ``Alpha`` is a field of ``R.Weights`` of type
``Real[Alpha, Sigma]``: one axis per object, as a finite type, in the
canonical axis order (named axes sorted by their types' spelling), and an
axis over a range of integers stays positional. ``R.Counts`` has the same
shapes. The engine reads the same slots whatever the layout, so every
query agrees with the scalar arithmetic of the arcs.
"""

from __future__ import annotations

from functools import cache

import pytest
import torch

from quivers.dsl import loads
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec import QiecModule, render_static
from quivers.qiec.entries import invoke_entry

_EMIT = {
    ("a", "p"): 0.1,
    ("a", "q"): 0.3,
    ("a", "r"): 0.5,
    ("b", "p"): 0.2,
    ("b", "q"): 0.4,
    ("b", "r"): 0.6,
}

_SOURCE = """import std.strings as S

object Sigma : {a, b}
object Alpha : {p, q, r}

relation pair [algebra=markov]
    input Sigma
    output Alpha
    state s
    initial s [weight=1.0]
    for x in Sigma, y in Alpha
        arc s -> s [labels=(x, y), weight=emit[x, y]]
    final s [weight=1.0]

relation steps [algebra=markov]
    input Sigma
    output Sigma
    state s
    initial s [weight=1.0]
    for k in 0..2, x in Sigma
        arc s -> s [labels=(x, x), weight=keep[k, x]]
    final s [weight=1.0]

export define one(x : String, y : String) : Real !{} =
    let lim <- S.limits()
    let w : pair.Weights = {emit = [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]}
    pair.weight(pair.tape0(x), pair.tape1(y), w, lim)

export define emitted(x : String, y : String) : Real[Alpha, Sigma] !{} =
    let lim <- S.limits()
    let w : pair.Weights = {emit = [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]}
    let c <- pair.expected_counts(pair.tape0(x), pair.tape1(y), w, lim)
    return c.emit

export define q_after_b(x : String, y : String) : Real !{} =
    let c <- emitted(x, y)
    return c[Alpha.q, Sigma.b]

export define kept(x : String) : Real !{} =
    let lim <- S.limits()
    let w : steps.Weights = {keep = [[0.5, 0.6], [0.1, 0.2]]}
    steps.weight(steps.tape0(x), steps.tape1(x), w, lim)
"""


@cache
def _module() -> QiecModule:
    module = loads(_SOURCE).qiec
    assert module is not None
    return module


@pytest.mark.parametrize(("x", "y"), sorted(_EMIT))
def test_each_entry_weighs_its_arc(x, y):
    value = invoke_entry(_module(), "one", (x, y)).value
    assert isinstance(value, torch.Tensor)
    assert value.item() == pytest.approx(_EMIT[x, y], rel=1e-12)


def test_counts_are_typed_by_the_objects_in_canonical_order():
    value = invoke_entry(_module(), "emitted", ("b", "q")).value
    assert isinstance(value, torch.Tensor)
    assert value.tolist() == [[0.0, 0.0], [0.0, 1.0], [0.0, 0.0]]
    one = invoke_entry(_module(), "q_after_b", ("b", "q")).value
    assert isinstance(one, torch.Tensor) and one.item() == 1.0
    emitted = next(item for item in _module().computations if item.name == "emitted")
    assert render_static(emitted.type.result) == "Real[Alpha, Sigma]"


def test_a_range_axis_stays_positional_after_the_object_axes():
    # keep[k, x] is Real[Sigma, Fin 2]: the object axis first, so the
    # row of `a` is [0.5, 0.6] and the row of `b` is [0.1, 0.2]
    value = invoke_entry(_module(), "kept", ("ab",)).value
    assert isinstance(value, torch.Tensor)
    expected = (0.5 + 0.6) * (0.1 + 0.2)
    assert value.item() == pytest.approx(expected, rel=1e-12)


def test_a_positional_weights_literal_is_refused_by_its_field_type():
    source = _SOURCE.replace(
        "    let w : pair.Weights = {emit = [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]}\n"
        "    pair.weight(",
        "    let w = {emit = [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]}\n    pair.weight(",
        1,
    )
    assert source != _SOURCE
    with pytest.raises(QiecDiagnosticError, match=r"Real\[Alpha, Sigma\]"):
        loads(source)
