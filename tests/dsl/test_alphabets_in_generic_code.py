"""Enumerated axes and alphabets as values in generic code.

The symbols of an enumerated object are values of its type: bare where a
value of the object is expected (against a binder over it, or as an index
of its axis), or qualified anywhere. An ``alphabet`` signature item is
matched by an enumerated object or by an index sort of constructors
without arguments. A functor body may form a variant over its parameters'
alphabets, use it as an axis, branch on a binder over it with a case
function, and select by injections of binders; each application is
resolved with the alphabets' symbols. Each test checks a value against a
hand-computed result or proves what is refused.
"""

from __future__ import annotations

import pytest
import torch

from quivers.dsl import loads
from quivers.dsl.modules import ModuleError
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError

_LAG_BASIS = """\
import std.data as D

signature LagBasis
    alphabet Component
    family Parameters : Type
    define valid(p : Parameters) : Bool !{}
    define values(p : Parameters, lag : Real) : Real[Component] !{}
    define integrals(p : Parameters, lag : Real) : Real[Component] !{}

module Tents
    COMPONENT
    export family Parameters : Type = Real
    export define valid(p : Parameters) : Bool !{} =
        return p > 0.0
    export define values(p : Parameters, lag : Real) : Real[Component] !{} =
        return for c : Component. max(0.0, 1.0 - abs(lag - p * select(c == EARLY, 1.0, 2.0)) / p)
    export define integrals(p : Parameters, lag : Real) : Real[Component] !{} =
        return for c : Component. 0.0

define encode[n : Nat](module B : LagBasis, p : B.Parameters, onsets : D.List[Real * Real], times : Real[Fin n]) : Real[Fin n, B.Component] !{} =
    traverse(times, t -> row(onsets, t))
where
    define row(es : D.List[Real * Real], t : Real) : Real[B.Component] !{} =
        case es
            D.Nil =>
                return for c : B.Component. 0.0
            D.Cons((at, x), rest) =>
                let here <- B.values(p, t - at)
                let tail <- row(rest, t)
                return tail + x * here

define main() : Real !{} =
    let x <- encode[2](Tents, 0.1, D.Cons((0.0, 2.0), D.Cons((0.1, 4.0), D.Nil)), [0.1, 0.2])
    return sum(x[1])
"""

_PARTS = """\
signature Part
    alphabet Component
    define rest() : Real[Component] !{}

module Flow : Part
    export object Component : {s, f}
    export define rest() : Real[Component] !{} =
        return [0.0, 1.0]

module Venous : Part
    export object Component : {v, q, w}
    export define rest() : Real[Component] !{} =
        return [1.0, 1.0, 2.0]
"""

_COMPOSE = """\
signature Coupling
    alphabet Component
    define rest() : Real[Component] !{}
    define rates(x : Real[Component], drive : Real) : Real[Component] !{}
    define inflow(x : Real[Component]) : Real !{}

signature Balloon
    alphabet Component
    define rest() : Real[Component] !{}
    define rates(x : Real[Component], inflow : Real) : Real[Component] !{}

module Compose(C : Coupling, B : Balloon)
    export family Component : Type = <coupled : C.Component, venous : B.Component>
    export define size() : Real !{} =
        return sum over k : Component. 1.0
    export define rest() : Real[Component] !{} =
        let rc <- C.rest()
        let rb <- B.rest()
        let pick = case { coupled(c) => rc[c], venous(v) => rb[v] }
        return for k : Component. pick(k)
    export define rates(x : Real[Component], drive : Real) : Real[Component] !{} =
        let xc = for c : C.Component. x[<coupled = c>]
        let xb = for v : B.Component. x[<venous = v>]
        let f <- C.inflow(xc)
        let dc <- C.rates(xc, drive)
        let db <- B.rates(xb, f)
        let pick = case { coupled(c) => dc[c], venous(v) => db[v] }
        return for k : Component. pick(k)

module Flow : Coupling
    export object Component : {signal, flow}
    export define rest() : Real[Component] !{} =
        return for c : Component. select(c == flow, 1.0, 0.0)
    export define rates(x : Real[Component], drive : Real) : Real[Component] !{} =
        return for c : Component. select(c == signal, drive - x[signal], x[signal])
    export define inflow(x : Real[Component]) : Real !{} =
        return x[flow]

module Windkessel : Balloon
    export object Component : {volume, deoxy}
    export define rest() : Real[Component] !{} =
        return for v : Component. 1.0
    export define rates(x : Real[Component], inflow : Real) : Real[Component] !{} =
        return for v : Component. inflow - x[v]

module Classic = Compose(Flow, Windkessel)
"""


def _main(source: str) -> float:
    """Load a program and run its ``main``."""
    value = loads(source).run("main", seed=0).value
    assert isinstance(value, torch.Tensor)
    return float(value)


def _tents(component: str, early: str) -> str:
    return _LAG_BASIS.replace("COMPONENT", component).replace("EARLY", early)


@pytest.mark.parametrize(
    ("component", "early"),
    [
        ("export object Component : {early, late}", "early"),
        ("export object Component : {early, late}", "Component.early"),
        ("export index Component = Early | Late", "Early"),
    ],
)
def test_a_lag_basis_names_its_symbols_and_runs_generically(
    component: str, early: str
) -> None:
    # at t = 0.2 the onset at 0.0 (weight 2) is on the late tent's peak and
    # the onset at 0.1 (weight 4) on the early tent's, so the row sums to 6
    assert _main(_tents(component, early)) == pytest.approx(6.0, abs=1e-12)


def test_a_bare_symbol_selects_an_axis_of_its_object() -> None:
    source = """\
object Component : {early, late}

define main() : Real !{} =
    let v : Real[Component] = [0.25, 0.75]
    return v[late] + 10.0 * v[Component.early]
"""
    assert _main(source) == pytest.approx(3.25, abs=1e-12)


def test_a_symbol_of_two_axes_must_be_qualified() -> None:
    source = """\
object A : {x, y}
object B : {x, z}

define main() : Real !{} =
    let t : Real[A, B] = [[1.0, 2.0], [3.0, 4.0]]
    return sum(t[x])
"""
    with pytest.raises(QiecDiagnosticError, match="symbol of more than one"):
        loads(source)


def test_a_symbol_is_not_a_member_of_its_module() -> None:
    source = _tents("export object Component : {early, late}", "Tents.early")
    with pytest.raises(ModuleError, match="exports no 'early'"):
        loads(source)


def test_a_variant_over_two_abstract_alphabets_has_the_sum_of_their_sizes() -> None:
    source = (
        _PARTS
        + """
module Compose(C : Part, B : Part)
    export family Component : Type = <coupled : C.Component, venous : B.Component>
    export define size() : Real !{} =
        return sum over b : Component. 1.0

module Both = Compose(Flow, Venous)

define main() : Real !{} =
    Both.size()
"""
    )
    assert _main(source) == 5.0


def test_a_family_over_two_abstract_alphabets_has_the_sum_of_their_sizes() -> None:
    source = (
        _PARTS
        + """
module Compose(C : Part, B : Part)
    export family Component : Type
        constructor Coupled : C.Component -> Component
        constructor Vein : B.Component -> Component
    export define size() : Real !{} =
        return sum over b : Component. 1.0

module Both = Compose(Flow, Venous)

define main() : Real !{} =
    Both.size()
"""
    )
    assert _main(source) == 5.0


def test_a_family_over_enumerated_objects_is_an_axis() -> None:
    source = """\
object P : {p1, p2}
object Q : {q1, q2, q3}
family Both : Type
    constructor L : P -> Both
    constructor R : Q -> Both

define main() : Real !{} =
    return sum over b : Both. 1.0
"""
    assert _main(source) == 5.0


def test_compose_builds_and_reads_the_variant_state() -> None:
    source = (
        _COMPOSE
        + """
define main() : Real !{} =
    let r <- Classic.rest()
    let d <- Classic.rates(r, 2.0)
    let n <- Classic.size()
    return n * 1000.0 + (sum over k : Classic.Component. d[k] * 10.0) + (sum over k : Classic.Component. r[k])
"""
    )
    # rest = [0, 1 | 1, 1]; inflow 1; rates = [2 - 0, 0 | 1 - 1, 1 - 1]
    assert _main(source) == pytest.approx(4000.0 + 20.0 + 3.0, abs=1e-12)


def test_compose_lays_out_alternatives_in_order() -> None:
    source = (
        _COMPOSE
        + """
define main() : Real !{} =
    let r <- Classic.rest()
    return r[<coupled = Flow.Component.flow>] * 1.0 + r[<venous = Windkessel.Component.deoxy>] * 10.0 + r[<coupled = Flow.Component.signal>] * 100.0
"""
    )
    assert _main(source) == pytest.approx(11.0, abs=1e-12)


def test_a_case_function_on_a_concrete_variant_binder() -> None:
    source = """\
object Flow : {s, f}
object Venous : {v, q, w}
family Component : Type = <coupled : Flow, venous : Venous>

define main() : Real !{} =
    let a : Real[Flow] = [1.0, 2.0]
    let b : Real[Venous] = [3.0, 4.0, 5.0]
    let pick = case { coupled(c) => a[c], venous(v) => b[v] }
    let r = for k : Component. pick(k)
    let s = for v : Venous. r[<venous = v>]
    return r[<coupled = Flow.f>] * 100.0 + s[Venous.q] * 10.0 + sum over k : Component. r[k]
"""
    assert _main(source) == pytest.approx(200.0 + 40.0 + 15.0, abs=1e-12)


def test_a_case_function_needs_every_alternative() -> None:
    source = """\
object Flow : {s, f}
object Venous : {v, q, w}
family Component : Type = <coupled : Flow, venous : Venous>

define main() : Real !{} =
    let a : Real[Flow] = [1.0, 2.0]
    let pick = case { coupled(c) => a[c] }
    return sum over k : Component. pick(k)
"""
    with pytest.raises(QiecDiagnosticError, match="no branch for venous"):
        loads(source)


def test_a_case_function_reads_only_a_variant_binder() -> None:
    source = """\
object Flow : {s, f}

define main() : Real !{} =
    let pick = case { coupled(c) => 1.0 }
    return sum over k : Flow. pick(k)
"""
    with pytest.raises(QiecDiagnosticError, match="reads the alternative of a variant"):
        loads(source)


def test_axes_of_two_abstract_alphabets_are_distinct() -> None:
    source = (
        _PARTS
        + """
module Swap(C : Part, B : Part)
    export define wrong() : Real !{} =
        let rc <- C.rest()
        return sum over v : B.Component. rc[v]

module Applied = Swap(Flow, Venous)
"""
    )
    with pytest.raises(QiecDiagnosticError) as caught:
        loads(source)
    assert caught.value.code == "qiec-axis"
    assert caught.value.message == (
        "B.Component is not a free axis of this tensor's axes [C.Component]"
    )


def test_an_abstract_alphabet_binder_compares_only_with_binders() -> None:
    source = (
        _PARTS
        + """
module Pick(C : Part)
    export define first() : Real !{} =
        let rc <- C.rest()
        return sum over c : C.Component. select(c == C.Component.s, rc[c], 0.0)

module Applied = Pick(Flow)
"""
    )
    with pytest.raises(QiecDiagnosticError) as caught:
        loads(source)
    assert caught.value.code == "qiec-axis"
    assert (
        "is an abstract alphabet, whose symbols are not known" in caught.value.message
    )


def test_an_alphabet_is_not_matched_by_a_type_without_symbols() -> None:
    source = """\
signature Basis
    alphabet Component

module Tents : Basis
    export family Component : Type = Real
"""
    with pytest.raises(ModuleError, match="'Component' is a family") as caught:
        loads(source)
    assert caught.value.diagnostic.code == "signature-mismatch"


def test_an_alphabet_is_not_matched_by_a_recursive_index_sort() -> None:
    source = """\
signature Basis
    alphabet Component

module Tents : Basis
    export index Component = Leaf | Node(Component)
"""
    with pytest.raises(ModuleError, match="must enumerate its symbols") as caught:
        loads(source)
    assert caught.value.diagnostic.code == "signature-mismatch"


def test_an_index_sort_matching_an_alphabet_keeps_its_decoding_promise() -> None:
    source = """\
signature Basis
    alphabet Component [decoding = unique]

module Tents : Basis
    export index Component = A | AB | B
"""
    with pytest.raises(ModuleError, match="uniquely decodable") as caught:
        loads(source)
    assert caught.value.diagnostic.code == "signature-mismatch"


def test_traverse_lays_its_result_out_canonically() -> None:
    source = """\
object Component : {early, late}

define row(t : Real) : Real[Component] !{} =
    return for c : Component. select(c == early, t, 10.0 * t)

define table(times : Real[Fin 2]) : Real[Fin 2, Component] !{} =
    traverse(times, t -> row(t))

define main() : Real !{} =
    let x <- table([1.0, 2.0])
    return x[late, 1] + x[early, 0]
"""
    assert _main(source) == pytest.approx(21.0, abs=1e-12)
