"""A tabulation's binder read as a plain value.

A binder over an abstract alphabet is an element of the alphabet, as a
binder over ``Fin e`` or a closed named type is an element of its type:
``for c : A. c`` is the identity tabulation at ``A[A]``, and the element
can be selected by, taken the position of, or passed on. A binder over a
finite index sort is a value of the type the sort names, by the same rule
(``tests/dsl/test_index_sort_values.py``). ``qvr check``, ``qvr test`` and
a build agree, and no generated name reaches a diagnostic.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from quivers.cli import main
from quivers.dsl import loads, parse
from quivers.dsl.qiec_lowering import _Elaborator, kept_or_prepared_source
from quivers.qiec import CheckContext
from quivers.qiec.canonical import tensor_type
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec.elimination import nodes
from quivers.qiec.terms import (
    ConditionalValue,
    ConstructorValue,
    Gather,
    TensorValue,
    LetBinding,
    LetValue,
    Local,
    Ordinal,
    Value,
    Var,
)
from quivers.qiec.types import INT, NAT, IndexLiteral, TypeExpr, fin_type

BASIS = """signature Basis
    alphabet Component
    define values(lag : Real) : Real[Component] !{}

module Triple : Basis
    export object Component : {first, second, third}
    export define values(lag : Real) : Real[Component] !{} =
        return [lag, 2.0 * lag, 3.0 * lag]
"""

FUNCTOR = (
    BASIS
    + """
module Count(R : Basis)
    export define size() : Int !{} =
        return length(for c : R.Component. c)
    export define positions() : Int[R.Component] !{} =
        let all = for c : R.Component. c
        return for c : R.Component. int(all[c])
    export define total() : Real !{} =
        let v <- R.values(1.0)
        let all = for c : R.Component. c
        return sum over c : R.Component. v[all[c]]

module Counted = Count(Triple)

define main() : Real !{} =
    let n <- Counted.size()
    let p <- Counted.positions()
    let s <- Counted.total()
    return real(n) * 100.0 + real(p[Triple.Component.third]) * 10.0 + s

define counts_three() : Bool !{} =
    let n <- Counted.size()
    return n == 3

test "a binder over an abstract alphabet is an element of it" =
    expect counts_three()
"""
)

ASCRIBED = (
    BASIS
    + """
signature Counter
    define size() : Int !{}

module Count(R : Basis) : Counter
    export define size() : Int !{} =
        return length(for c : R.Component. c)

module Counted = Count(Triple)

define main() : Real !{} =
    let n <- Counted.size()
    return real(n)

define counts_three() : Bool !{} =
    let n <- Counted.size()
    return n == 3

test "a binder over an abstract alphabet is an element of it" =
    expect counts_three()
"""
)

PAYLOAD = """signature Part
    alphabet Component

module Flow : Part
    export object Component : {s, f}

module Venous : Part
    export object Component : {v, q, w}

module Compose(C : Part, B : Part)
    export family Component : Type = <coupled : C.Component, venous : B.Component>
    export define picked() : Int[Component] !{} =
        let tc = for c : C.Component. 100 + int(c)
        let tb = for v : B.Component. 200 + int(v)
        let all_c = for c : C.Component. c
        let all_v = for v : B.Component. v
        let pick = case { coupled(c) => tc[all_c[c]], venous(v) => tb[all_v[v]] }
        return for k : Component. pick(k)

module Classic = Compose(Flow, Venous)

define main() : Real !{} =
    let p <- Classic.picked()
    return real(p[<coupled = Flow.Component.f>]) * 1000.0 + real(p[<venous = Venous.Component.w>])
"""

CONCRETE = """object Color : {red, green, blue}

define main() : Real !{} =
    let all = for c : Color. c
    let p = for c : Color. int(all[c])
    return real(length(all)) * 10.0 + real(p[Color.blue])
"""

INDEX_SORT_REDUCED = """index Dir = Fwd | Bwd

define directions() : Int !{} =
    return sum over d : Dir. select(d == Fwd, 1, 0)

define held() : Int !{} =
    let xs = for e : Dir. 3
    return sum over d : Dir. xs[d] + int(d)
"""


def _main(source: str) -> float:
    """Run a module's ``main``.

    Parameters
    ----------
    source : str
        The module.

    Returns
    -------
    float
        Its value.
    """
    value = loads(source).run("main").value
    assert isinstance(value, torch.Tensor)
    return float(value)


def test_a_binder_over_an_abstract_alphabet_is_an_element_of_it_in_a_functor() -> None:
    # three symbols, the third at position 2, entries 1 + 2 + 3
    assert _main(FUNCTOR) == pytest.approx(300.0 + 20.0 + 6.0)


def test_a_binder_over_an_abstract_alphabet_is_an_element_under_ascription() -> None:
    assert _main(ASCRIBED) == pytest.approx(3.0)


def test_a_case_branch_payload_over_an_abstract_alphabet_is_an_element_of_it() -> None:
    assert _main(PAYLOAD) == pytest.approx(101.0 * 1000.0 + 202.0)


def test_a_binder_over_a_concrete_alphabet_is_an_element_of_it() -> None:
    assert _main(CONCRETE) == pytest.approx(32.0)


@pytest.mark.parametrize("source", [FUNCTOR, ASCRIBED], ids=["functor", "ascribed"])
def test_check_and_test_agree_on_a_binder_over_an_abstract_alphabet(
    source: str, tmp_path: Path
) -> None:
    module = tmp_path / "binder.qvr"
    module.write_text(source)
    assert main(["check", str(module)]) == 0
    assert main(["test", str(module), "--no-cache"]) == 0


def test_a_binder_over_an_index_sort_still_selects_compares_and_has_a_position() -> (
    None
):
    program = loads(INDEX_SORT_REDUCED)
    assert int(program.run("directions").value) == 1  # type: ignore[arg-type]
    assert int(program.run("held").value) == 3 + 3 + 0 + 1  # type: ignore[arg-type]


VARYING_TABULATION = """object Flow : {s, f}
family Box : Type
    constructor box : Flow -> Box

define main() : Int !{} =
    let all = for k : Flow. k
    let boxed = for k : Flow. {x = k}
    let e = for k : Flow. BODY
    return sum over k : Flow. e[k]
"""

VARYING_PAYLOAD = """object Flow : {s, f}
object Other : {a}
family Box : Type
    constructor box : Flow -> Box
family Either : Type = <left : Flow, right : Other>

define main() : Int !{} =
    let all = for k : Flow. k
    let boxed = for k : Flow. {x = k}
    let pick = case { left(k) => BODY, right(o) => 0 }
    let e = for v : Either. pick(v)
    return sum over v : Either. e[v]
"""

VARYING_FUNCTOR = """signature Part
    alphabet Flow

module Two : Part
    export object Flow : {s, f}

module Use(P : Part)
    family Box : Type
        constructor box : P.Flow -> Box
    export define run() : Int !{} =
        let all = for k : P.Flow. k
        let boxed = for k : P.Flow. {x = k}
        let e = for k : P.Flow. BODY
        return sum over k : P.Flow. e[k]

module Used = Use(Two)

define main() : Int !{} =
    let n <- Used.run()
    return n
"""

VARYING_SOURCES = {
    "tabulation": (VARYING_TABULATION, 8),
    "payload": (VARYING_PAYLOAD, 10),
    "functor": (VARYING_FUNCTOR, 13),
}


def _varying(inspection: str) -> str:
    """The refusal of an inspection of a value that varies with ``k``.

    Parameters
    ----------
    inspection : str
        ``"position"`` or ``"comparison"``.

    Returns
    -------
    str
        The diagnostic's message.
    """
    return (
        f"this {inspection} reads the structure of a value built from k, which "
        "varies with k across the positions k ranges over, and the value is built "
        "by a form whose position is not computed from its parts, so a "
        "tabulation or a case does not hold it at every position at once; read k "
        "itself: its position is int(k), and it compares with == directly"
    )


@pytest.mark.parametrize("path", sorted(VARYING_SOURCES))
@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ("int({x = k}.x)", 1),
        ("int((k, true))", 4),
        ("int({x = k, y = true})", 4),
        ("int(box(k))", 1),
        ("sum over j : Fin 2. int({x = k}.x)", 2),
        ("int(from_int[FLOW](int(k)))", 1),
        ("int(all[{x = k}.x])", 1),
        ("int(all[from_int[FLOW](int(k))])", 1),
    ],
    ids=[
        "record-field",
        "product",
        "record",
        "constructor-field",
        "nested-tabulation",
        "from-int",
        "selection-by-field",
        "selection-by-from-int",
    ],
)
def test_a_position_of_a_value_that_varies_with_a_binder_is_computed(
    path: str, body: str, expected: int
) -> None:
    template, _ = VARYING_SOURCES[path]
    source = template.replace("BODY", body).replace(
        "FLOW", "P.Flow" if path == "functor" else "Flow"
    )
    # Positions of the two elements are 0 and 1. Appending a true field
    # makes those mixed-radix positions 1 and 3.
    assert int(loads(source).run("main").value) == expected


@pytest.mark.parametrize("path", ["tabulation", "payload"])
def test_a_comparison_of_a_value_that_varies_with_a_binder_uses_its_position(
    path: str,
) -> None:
    template, _ = VARYING_SOURCES[path]
    source = template.replace("BODY", "select({x = k}.x == Flow.f, 1, 0)")
    assert int(loads(source).run("main").value) == 1


@pytest.mark.parametrize("path", sorted(VARYING_SOURCES))
@pytest.mark.parametrize(
    ("body", "tabulation", "payload"),
    [
        ("int(k)", 1, 1),
        ("int(all[k])", 1, 1),
        ("int(boxed[k].x)", 1, 1),
        ("int(from_int[FLOW](1))", 2, 2),
    ],
    ids=["position", "tabulated", "tabulated-field", "from-int-constant"],
)
def test_a_position_read_where_the_binder_is_stays_accepted(
    path: str, body: str, tabulation: int, payload: int
) -> None:
    template, _ = VARYING_SOURCES[path]
    source = template.replace("BODY", body).replace(
        "FLOW", "P.Flow" if path == "functor" else "Flow"
    )
    value = loads(source).run("main").value
    assert int(value) == (payload if path == "payload" else tabulation)  # type: ignore[arg-type]


@pytest.mark.parametrize("path", ["tabulation", "payload"])
def test_a_binder_compared_with_a_constructor_stays_accepted(path: str) -> None:
    template, _ = VARYING_SOURCES[path]
    source = template.replace("BODY", "select(k == Flow.f, 1, 0)")
    assert int(loads(source).run("main").value) == 1  # type: ignore[arg-type]


def test_check_and_test_agree_on_a_position_of_a_varying_value(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    module = tmp_path / "varying.qvr"
    module.write_text(VARYING_FUNCTOR.replace("BODY", "int({x = k}.x)"))
    assert main(["check", str(module)]) == 0
    assert main(["test", str(module), "--no-cache"]) == 0
    capsys.readouterr()
    module.write_text(VARYING_FUNCTOR.replace("BODY", "int(select(int(k) == 0, k, k))"))
    for command in (["check", str(module)], ["test", str(module), "--no-cache"]):
        assert main(command) == 1
        output = capsys.readouterr()
        text = output.out + output.err
        assert "select" in text
        assert "__axis_" not in text


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ("int({x = k}.x)", 3),
        ("int({x = k, y = true}.x)", 3),
        ("sum over j : Fin 2. int({x = k}.x)", 6),
    ],
    ids=["record-field", "record", "nested-tabulation"],
)
def test_a_position_of_a_value_whose_elements_differ_only_in_number_stays_accepted(
    body: str, expected: int
) -> None:
    source = (
        "define main() : Int !{} =\n"
        f"    let e = for k : Fin 3. {body}\n"
        "    return sum over k : Fin 3. e[k]\n"
    )
    assert int(loads(source).run("main").value) == expected  # type: ignore[arg-type]


def _probe() -> tuple[_Elaborator, ConstructorValue, ConstructorValue]:
    """Lower two explicit named elements before probing bindings built in QIEC."""
    source = kept_or_prepared_source(
        parse(
            "object Flow : {s, f}\ndefine both() : Flow[Flow] !{} =\n    return [Flow.s, Flow.f]\n"
        ),
        module_name="main",
        file_path="main.qvr",
    )
    elaborator = _Elaborator(source)
    module = elaborator.elaborate()
    first, second = (
        node for node in nodes(module) if isinstance(node, ConstructorValue)
    )
    return elaborator, first, second


def _position(probe: _Elaborator, value: Value, axis: TypeExpr) -> Ordinal:
    """A position of a value, registered as an inspection site.

    Parameters
    ----------
    probe : _Elaborator
        The probe whose sites it is registered in.
    value : Value
        The value.
    axis : TypeExpr
        Its type.

    Returns
    -------
    Ordinal
        The position.
    """
    node = Ordinal(value=value, axis=axis, result_type=INT)
    probe._inspection_sites[id(node)] = "the position"
    return node


@pytest.mark.parametrize("reads_binder", [True, False])
def test_a_binding_of_a_value_that_varies_carries_the_variation_to_its_reads(
    reads_binder: bool,
) -> None:
    probe, first, second = _probe()
    flow = first.result_type
    binder = Local(name="k_held", type=flow)
    held = Local(name="held", type=flow)
    body = LetValue(
        bindings=(
            LetBinding(binder=held, value=Var(local=binder) if reads_binder else first),
        ),
        body=_position(probe, Var(local=held), flow),
        result_type=INT,
    )
    index = Var(local=Local(name="k_index", type=INT))
    result = probe._positional_inspections(
        body, {}, {"k_held": ("k", index)}, CheckContext(), ()
    )
    if reads_binder:
        assert result == index
    else:
        assert result == body


@pytest.mark.parametrize("reads_position", [True, False])
def test_a_binding_of_a_binders_position_carries_it_to_a_choice_that_reads_it(
    reads_position: bool,
) -> None:
    probe, first, second = _probe()
    flow = first.result_type
    index = Local(name="k_index", type=INT)
    other = Local(name="other", type=INT)
    held = Local(name="p", type=INT)
    choice = ConditionalValue(
        condition=probe._primitive(
            "eq_int", (Var(local=held), probe._int(0)), probe.statements[0], ()
        ),
        then=first,
        otherwise=second,
        result_type=flow,
    )
    body = LetValue(
        bindings=(
            LetBinding(
                binder=held, value=Var(local=index if reads_position else other)
            ),
        ),
        body=_position(probe, choice, flow),
        result_type=INT,
    )
    result = probe._positional_inspections(
        body, {"k_index": "k"}, {}, CheckContext(), ()
    )
    if reads_position:
        assert isinstance(result, LetValue)
        assert result.bindings == body.bindings
        assert isinstance(result.body, ConditionalValue)
        assert result.body.condition == choice.condition
        assert result.body.result_type == INT
    else:
        assert result == body


@pytest.mark.parametrize("uniform", [True, False])
def test_a_position_at_a_type_of_uniform_elements_reads_no_structure(
    uniform: bool,
) -> None:
    # the position of a Fin value is a number at every position, whatever
    # the value is computed from; only a type whose elements differ in
    # structure makes taking a position an inspection of the structure
    probe, first, _ = _probe()
    flow = first.result_type
    axis = fin_type(IndexLiteral(value=2, sort=NAT)) if uniform else flow
    binder = Local(name="k_held", type=axis)
    body = _position(probe, Var(local=binder), axis)
    index = Var(local=Local(name="k_index", type=INT))
    result = probe._positional_inspections(
        body, {}, {"k_held": ("k", index)}, CheckContext(), ()
    )
    assert result == (body if uniform else index)


@pytest.mark.parametrize("inspection", ["position", "comparison"])
def test_unsupported_varying_selections_are_still_located_at_the_inspection(
    inspection: str,
) -> None:
    probe, first, _ = _probe()
    flow = first.result_type
    binder = Var(local=Local(name="k_held", type=flow))
    index = Var(local=Local(name="k_index", type=INT))
    # Gathering from a table that still holds the decoded binder has no
    # positional rule. This differs from gathering by a rewritten position.
    table = TensorValue(
        items=(binder,),
        result_type=tensor_type(flow, (IndexLiteral(value=1, sort=NAT),)),
    )
    value = Gather(value=table, index=probe._int(0), result_type=flow)
    site = parse("object Flow : {s, f}\n").statements[0]
    body = (
        Ordinal(value=value, axis=flow, result_type=INT)
        if inspection == "position"
        else probe._primitive("structural_equal", (value, binder), site, ())
    )
    probe._inspection_sites[id(body)] = site
    with pytest.raises(QiecDiagnosticError) as raised:
        probe._positional_inspections(
            body, {}, {"k_held": ("k", index)}, CheckContext(), ()
        )
    assert raised.value.code == "qiec-axis"
    assert raised.value.line == site.line
    assert raised.value.message == _varying(inspection)
    assert "__axis_" not in str(raised.value)


ABSTRACT_PAYLOAD = """\
signature Part
    alphabet Flow

module Two : Part
    export object Flow : {s, f}

module Use(P : Part)
    family Either : Type = <left : P.Flow, right : P.Flow>
    export define run() : Int !{} =
        let pick = case { left(k) => k, right(k) => k }
        let e = for v : Either. pick(v)
        return sum over v : Either. int(e[v])

module Used = Use(Two)

define main() : Int !{} =
    let n <- Used.run()
    return n
"""


def test_a_payload_over_an_abstract_alphabet_is_an_element_of_it_in_a_functor() -> None:
    # each branch returns its payload, an element of the abstract alphabet,
    # so the table holds s, f, s, f and their positions sum to 2
    assert int(loads(ABSTRACT_PAYLOAD).run("main").value) == 2  # type: ignore[arg-type]
