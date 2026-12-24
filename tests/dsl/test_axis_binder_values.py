"""A tabulation's binder read as a plain value.

A binder over an abstract alphabet is an element of the alphabet, as a
binder over ``Fin e`` or a closed named type is an element of its type:
``for c : A. c`` is the identity tabulation at ``A[A]``, and the element
can be selected by, taken the position of, or passed on. A binder over an
index sort selects and compares positions, but the sort's constructors are
static, so it has no value type: reading it as a value is refused where it
is written, the binder spelled as written. ``qvr check``, ``qvr test`` and
a build agree, and no generated name reaches a diagnostic.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from quivers.cli import main
from quivers.dsl import loads
from quivers.dsl._axis_elaboration import _AxisElaboration
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec.elimination import nodes
from quivers.qiec.terms import (
    ConditionalValue,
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

INDEX_SORT = """index Dir = Fwd | Bwd

define directions() : Int !{} =
    return length(for d : Dir. d)
"""

INDEX_SORT_REDUCED = """index Dir = Fwd | Bwd

define directions() : Int !{} =
    return sum over d : Dir. select(d == Fwd, 1, 0)

define held() : Int !{} =
    let xs = for e : Dir. 3
    return sum over d : Dir. xs[d] + int(d) + d
"""

INDEX_SORT_LINE_COL = (4, 22)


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


def _unread(binder: str, sort: str = "Dir", constructors: str = "Fwd, Bwd") -> str:
    """The refusal of a binder over an index sort read as a value.

    Parameters
    ----------
    binder : str
        The binder as written.
    sort : str
        The index sort.
    constructors : str
        Its constructors, in order.

    Returns
    -------
    str
        The diagnostic's message.
    """
    return (
        f"{binder} ranges over the index sort {sort}, which has no value type, so "
        f"{binder} is not a value; take its position with int({binder}), select "
        f"along {sort} with it, as in xs[{binder}], or compare it with another "
        f"binder over {sort} or with one of its constructors {constructors}"
    )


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


def test_a_binder_over_an_index_sort_read_as_a_value_is_refused_where_written() -> None:
    with pytest.raises(QiecDiagnosticError) as raised:
        loads(INDEX_SORT)
    diagnostic = raised.value
    assert diagnostic.code == "qiec-axis"
    assert (diagnostic.line, diagnostic.column) == INDEX_SORT_LINE_COL
    assert diagnostic.message == _unread("d")


def test_check_and_test_agree_on_a_binder_over_an_index_sort(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    module = tmp_path / "directions.qvr"
    module.write_text(INDEX_SORT)
    assert main(["check", str(module)]) == 1
    checked = capsys.readouterr()
    assert main(["test", str(module), "--no-cache"]) == 1
    tested = capsys.readouterr()
    for output in (checked, tested):
        text = output.out + output.err
        assert _unread("d") in text
        assert "__axis_" not in text


def test_a_binder_over_an_index_sort_still_selects_compares_and_has_a_position() -> (
    None
):
    with pytest.raises(QiecDiagnosticError) as raised:
        loads(INDEX_SORT_REDUCED)
    # the last summand reads ``d`` as a value; everything before it is a
    # selection, a position, or a comparison
    assert raised.value.message == _unread("d")
    assert raised.value.line == 8
    allowed = INDEX_SORT_REDUCED.replace(" + d\n", "\n")
    program = loads(allowed)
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
        "varies with k across the positions k ranges over, and a tabulation or a "
        "case does not hold such a value at every position at once; read k "
        "itself: its position is int(k), and it compares with == directly"
    )


@pytest.mark.parametrize("path", sorted(VARYING_SOURCES))
@pytest.mark.parametrize(
    "body",
    [
        "int({x = k}.x)",
        "int((k, true))",
        "int({x = k, y = true})",
        "int(box(k))",
        "sum over j : Fin 2. int({x = k}.x)",
        "int(from_int[FLOW](int(k)))",
        "int(all[{x = k}.x])",
        "int(all[from_int[FLOW](int(k))])",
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
def test_a_position_of_a_value_that_varies_with_a_binder_is_refused(
    path: str, body: str
) -> None:
    template, line = VARYING_SOURCES[path]
    source = template.replace("BODY", body).replace(
        "FLOW", "P.Flow" if path == "functor" else "Flow"
    )
    with pytest.raises(QiecDiagnosticError) as raised:
        loads(source)
    diagnostic = raised.value
    assert diagnostic.code == "qiec-axis"
    assert diagnostic.line == line
    assert diagnostic.message == _varying("position")
    assert "__axis_" not in str(raised.value)


@pytest.mark.parametrize("path", ["tabulation", "payload"])
def test_a_comparison_of_a_value_that_varies_with_a_binder_is_refused(
    path: str,
) -> None:
    template, line = VARYING_SOURCES[path]
    source = template.replace("BODY", "select({x = k}.x == Flow.f, 1, 0)")
    with pytest.raises(QiecDiagnosticError) as raised:
        loads(source)
    assert raised.value.code == "qiec-axis"
    assert raised.value.line == line
    assert raised.value.message == _varying("comparison")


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
    assert main(["check", str(module)]) == 1
    checked = capsys.readouterr()
    assert main(["test", str(module), "--no-cache"]) == 1
    tested = capsys.readouterr()
    for output in (checked, tested):
        text = output.out + output.err
        assert _varying("position") in text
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


class _Refused(Exception):
    """The refusal the rule raised, with its site and message."""


class _RuleProbe:
    """The varying-inspection rule, run over a hand-built body.

    Every surface route reaches the rule with the binder's own decode as
    the varying value, so the rule's propagation through a binding of the
    body is checked over kernel terms built directly.
    """

    _uniform_element = _AxisElaboration._uniform_element
    _refuse_varying_inspections = _AxisElaboration._refuse_varying_inspections

    def __init__(self) -> None:
        self._inspection_sites: dict[int, object] = {}

    def _fail(self, node: object, message: str, *, code: str) -> None:
        raise _Refused(node, message, code)


def _flow_decode() -> ConditionalValue:
    """The decode of a binder over a two-symbol object, as the lowering builds it.

    Returns
    -------
    ConditionalValue
        The choice between the object's two elements.
    """
    module = loads(
        "object Flow : {s, f}\n\n"
        "define main() : Int !{} =\n"
        "    let e = for k : Flow. k\n"
        "    return length(e)\n"
    ).qiec
    return next(node for node in nodes(module) if isinstance(node, ConditionalValue))


def _position(probe: _RuleProbe, value: Value, axis: TypeExpr) -> Ordinal:
    """A position of a value, registered as an inspection site.

    Parameters
    ----------
    probe : _RuleProbe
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
    decode = _flow_decode()
    flow = decode.result_type
    binder = Local(name="k_held", type=flow)
    held = Local(name="held", type=flow)
    probe = _RuleProbe()
    body = LetValue(
        bindings=(
            LetBinding(
                binder=held, value=Var(local=binder) if reads_binder else decode.then
            ),
        ),
        body=_position(probe, Var(local=held), flow),
        result_type=INT,
    )
    if reads_binder:
        with pytest.raises(_Refused) as raised:
            probe._refuse_varying_inspections(body, {}, {"k_held": "k"})
        site, message, code = raised.value.args
        assert (site, code) == ("the position", "qiec-axis")
        assert message == _varying("position")
    else:
        probe._refuse_varying_inspections(body, {}, {"k_held": "k"})


@pytest.mark.parametrize("reads_position", [True, False])
def test_a_binding_of_a_binders_position_carries_it_to_a_choice_that_reads_it(
    reads_position: bool,
) -> None:
    decode = _flow_decode()
    flow = decode.result_type
    index = Local(name="k_index", type=INT)
    other = Local(name="other", type=INT)
    held = Local(name="p", type=INT)
    probe = _RuleProbe()
    choice = ConditionalValue(
        condition=Var(local=held),
        then=decode.then,
        otherwise=decode.otherwise,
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
    if reads_position:
        with pytest.raises(_Refused) as raised:
            probe._refuse_varying_inspections(body, {"k_index": "k"}, {})
        assert raised.value.args[1] == _varying("position")
    else:
        probe._refuse_varying_inspections(body, {"k_index": "k"}, {})


@pytest.mark.parametrize("uniform", [True, False])
def test_a_position_at_a_type_of_uniform_elements_reads_no_structure(
    uniform: bool,
) -> None:
    # the position of a Fin value is a number at every position, whatever
    # the value is computed from; only a type whose elements differ in
    # structure makes taking a position an inspection of the structure
    flow = _flow_decode().result_type
    axis = fin_type(IndexLiteral(value=2, sort=NAT)) if uniform else flow
    binder = Local(name="k_held", type=axis)
    probe = _RuleProbe()
    body = _position(probe, Var(local=binder), axis)
    if uniform:
        probe._refuse_varying_inspections(body, {}, {"k_held": "k"})
    else:
        with pytest.raises(_Refused):
            probe._refuse_varying_inspections(body, {}, {"k_held": "k"})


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
