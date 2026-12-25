"""A kernel's draw is read at the kernel's codomain, from the family's record.

A kernel ``k : A -> B ~ F`` draws values of ``B``. A family whose record
names a class count is read at a finite set of as many elements: its draw
is an element of ``Fin K``, held as the same position. A family of reals or
complex numbers is read at a coordinate space of that number type. The
readings that convert a draw are tested in ``test_kernel_conversions``. A
family with no reading at its codomain is refused at the declaration,
naming the reading it would need. Each refusal has a control that differs
from it only in the refused part.
"""

from __future__ import annotations

import pytest
import torch

from quivers.dsl import loads
from quivers.dsl.parser import parse
from quivers.dsl.program_elaboration import (
    CODOMAIN_DRAW_OBSERVER,
    ELEMENT_PARAMETER_OBSERVER,
    CodomainDraw,
    ElementParameter,
)
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.dsl.qiec_lowering import lower_qvr_to_qiec
from quivers.qiec import (
    INT,
    REAL,
    CheckContext,
    DistributionValue,
    KernelError,
    KernelRegistry,
    Local,
    Var,
    family,
    infer_value,
    sampleable_type,
    tensor_type,
)
from quivers.qiec.checking import read_as_classes
from quivers.qiec.families import FAMILIES
from quivers.qiec.identifiers import SourceOrigin
from quivers.qiec.kinds import NAT
from quivers.qiec.program_runtime import run_program
from quivers.qiec.types import (
    BOOL,
    IndexLiteral,
    TypeApplication,
    TypeExpr,
    fin_type,
)


def _fin(count: int) -> TypeExpr:
    """``Fin count``."""
    return fin_type(IndexLiteral(value=count, sort=NAT))


_HEAD = (
    "object In : Real 2\n"
    "object Out : FinSet 4\n"
    "object Three : FinSet 3\n"
    "object Codes : Int\n"
    "object Two : FinSet 2\n"
    "object Line : Real 1\n"
)


def _program(kernel: str, codomain: str, body: str = "") -> str:
    return (
        _HEAD
        + kernel
        + f"program prog : In -> {codomain}\n"
        + "    let x <- sample kernel\n"
        + body
        + "    return x\n"
        + "export prog\n"
    )


_CLASSES = "morphism kernel : In -> Out ~ Categorical\n"


def _refused(source: str) -> QiecDiagnosticError:
    with pytest.raises(QiecDiagnosticError) as raised:
        loads(source)
    return raised.value


def test_the_class_count_is_the_record_s() -> None:
    """The table is the registry's: only Categorical names a class count."""
    assert {name for name, record in FAMILIES.items() if record.class_count} == {
        "Categorical"
    }
    assert FAMILIES["Categorical"].class_count == ("probs", "logits")


def test_a_class_kernel_s_draw_is_returned_at_its_codomain() -> None:
    loads(_program(_CLASSES, "Out"))


def test_a_class_kernel_s_draw_is_an_element_of_fin_k() -> None:
    """The draw is `Fin 4`: not an `Int`, and not an element of a set of three."""
    error = _refused(_program(_CLASSES, "Codes"))
    assert "returns 'x' of type Fin 4 at its codomain `Codes` (`Int`)" in str(error)
    error = _refused(_program(_CLASSES, "Three"))
    assert error.message == (
        "program 'prog' returns 'x' of type Fin 4, whose elements are the 4 "
        "values of Fin 4, at its codomain `Three` (`Fin 3`), a finite set of 3 "
        "elements"
    )


def test_the_position_of_an_inline_class_draw_is_an_integer() -> None:
    loads(
        _HEAD
        + "program prog : In -> Codes\n"
        + "    let x <- sample Categorical(probs=[0.25, 0.25, 0.25, 0.25])\n"
        + "    let position = int(x)\n"
        + "    return position\n"
        + "export prog\n"
    )


def test_the_reading_holds_the_same_position() -> None:
    """The draw's held value is the int64 position, before and after reading."""
    module = lower_qvr_to_qiec(parse(_program(_CLASSES, "Out")))
    run = run_program(
        module,
        "prog",
        data={
            "in": (0.3, -0.2),
            "kernel_param_weight": tuple((0.0, 0.0) for _ in range(4)),
            "kernel_param_bias": (0.0, 0.0, 0.0, 0.0),
        },
        sites={"x": 2},
    )
    assert run.log_joint == pytest.approx(float(torch.log(torch.tensor(0.25))))


def test_a_literal_class_vector_has_one_entry_per_element() -> None:
    kernel = "morphism kernel : In -> Out ~ Categorical(probs={})\n"
    loads(_program(kernel.format("[0.25, 0.25, 0.25, 0.25]"), "Out"))
    error = _refused(_program(kernel.format("[0.5, 0.5]"), "Out"))
    assert error.message == (
        "morphism 'kernel' draws among 2 classes of Categorical probs, but its "
        "codomain 'Out' has 4 elements; give one entry per element"
    )
    assert (error.line, error.column) == (7, 42)


_QUARTER = "[0.25, 0.25, 0.25, 0.25]"


@pytest.mark.parametrize(
    "nested",
    [
        f"[{_QUARTER}, {_QUARTER}]",
        "[[0.5, 0.5], [0.5, 0.5], [0.5, 0.5], [0.5, 0.5]]",
        f"[{_QUARTER}, {_QUARTER}, {_QUARTER}, {_QUARTER}]",
    ],
    ids=["fewer-rows", "rows-as-many-as-elements", "square"],
)
def test_a_literal_class_argument_is_one_vector(nested: str) -> None:
    """A nested list is refused as nested, not counted by its rows.

    The second case has as many rows as `Out` has elements, so counting
    rows would accept it while each row holds two classes.
    """
    kernel = "morphism kernel : In -> Out ~ Categorical(probs={})\n"
    loads(_program(kernel.format(_QUARTER), "Out"))
    error = _refused(_program(kernel.format(nested), "Out"))
    assert error.message == (
        "morphism 'kernel' gives Categorical probs a nested list; a kernel's "
        "probs is one vector, with an entry per element of its codomain 'Out'"
    )
    assert (error.line, error.column) == (7, 42)


_ORIGIN = SourceOrigin(
    module="readings",
    structural_path=("test",),
    role="distribution",
    source_protocol="test",
)
_PROBS = Local(name="probs", type=tensor_type(REAL, (IndexLiteral(value=2, sort=NAT),)))


def _two_classes(claim: TypeExpr) -> DistributionValue:
    return DistributionValue(
        family=family("Categorical").id,
        name="Categorical",
        arguments=(("probs", Var(local=_PROBS)),),
        result_type=sampleable_type(claim),
        origin=_ORIGIN,
    )


def test_the_checker_holds_a_class_claim_to_its_arguments_count() -> None:
    """A draw claims `Fin K` from its codomain; the checker reads `K` from `probs`."""
    context = CheckContext().extend(_PROBS)
    two = fin_type(IndexLiteral(value=2, sort=NAT))
    assert infer_value(_two_classes(INT), KernelRegistry(), context) == sampleable_type(
        INT
    )
    assert infer_value(_two_classes(two), KernelRegistry(), context) == sampleable_type(
        two
    )
    with pytest.raises(KernelError) as raised:
        infer_value(
            _two_classes(fin_type(IndexLiteral(value=3, sort=NAT))),
            KernelRegistry(),
            context,
        )
    assert str(raised.value) == (
        "family 'Categorical' produces Sampleable[Int], not the claimed "
        "Sampleable[Fin 3]"
    )


def test_integer_positions_are_read_as_classes() -> None:
    three = IndexLiteral(value=3, sort=NAT)
    rows = IndexLiteral(value=2, sort=NAT)
    assert read_as_classes(sampleable_type(INT), three) == sampleable_type(
        fin_type(three)
    )
    assert read_as_classes(
        sampleable_type(tensor_type(INT, (rows,))), three
    ) == sampleable_type(tensor_type(fin_type(three), (rows,)))
    with pytest.raises(ValueError, match="is not a Sampleable of integer positions"):
        read_as_classes(sampleable_type(REAL), three)


def test_a_finite_family_is_read_at_a_set_of_its_own_size() -> None:
    error = _refused(_program("morphism kernel : In -> Three ~ Bernoulli\n", "Three"))
    assert error.message == (
        "kernel 'kernel' draws from Bernoulli, whose 2 values are read in Bool's "
        "order as the elements of a finite set of 2 elements, but its codomain "
        "'Three' has 3 elements; declare the codomain with 2 elements"
    )
    assert error.line == 7


def test_a_truth_value_has_no_reading_at_a_coordinate_space() -> None:
    error = _refused(_program("morphism kernel : In -> Line ~ Bernoulli\n", "Line"))
    assert error.message == (
        "kernel 'kernel' draws from Bernoulli, whose samples are Bool values, at "
        "the coordinate space 'Line'; reading them as coordinates needs an "
        "embedding of Bool into Real, which the numeric tower does not give. "
        "Declare the codomain as an object of Bool values"
    )
    assert error.line == 7


def test_a_real_family_is_read_at_a_coordinate_space() -> None:
    """Control: the same declaration with a family of reals."""
    loads(_program("morphism kernel : In -> Line ~ Gamma\n", "Line"))


def test_a_count_family_has_no_reading_at_a_finite_set() -> None:
    error = _refused(_program("morphism kernel : In -> Out ~ Poisson\n", "Out"))
    assert error.message.startswith(
        "kernel 'kernel' draws from Poisson, whose samples are Int values, at the "
        "finite set 'Out'; a finite set does not hold Int values"
    )


def test_a_declaration_is_refused_though_no_program_draws_from_it() -> None:
    """The reading is checked once, at the declaration."""
    error = _refused(
        _HEAD
        + "morphism kernel : In -> Line ~ Bernoulli\n"
        + "program prog : In -> Line\n"
        + "    let x <- sample Normal(loc=0.0, scale=1.0)\n"
        + "    return x\n"
        + "export prog\n"
    )
    assert error.line == 7


def test_each_retyped_draw_is_reported_to_the_codomain_draw_observer() -> None:
    seen: list[CodomainDraw] = []
    token = CODOMAIN_DRAW_OBSERVER.set(seen.append)
    try:
        loads(_program(_CLASSES, "Out"))
    finally:
        CODOMAIN_DRAW_OBSERVER.reset(token)
    assert seen == [
        CodomainDraw(
            program="prog",
            binder="x",
            step_line=9,
            step_col=4,
            binder_line=None,
            binder_col=None,
            kind="sample",
            morphism="kernel",
            element=INT,
            read=_fin(4),
            extent=4,
        )
    ]


@pytest.mark.parametrize(
    ("family", "codomain", "element", "read"),
    [("Bernoulli", "Two", BOOL, _fin(2)), ("Poisson", "Line", INT, REAL)],
)
def test_a_converted_draw_is_reported_with_its_family_s_element(
    family: str, codomain: str, element: TypeExpr, read: TypeExpr
) -> None:
    seen: list[CodomainDraw] = []
    token = CODOMAIN_DRAW_OBSERVER.set(seen.append)
    try:
        loads(_program(f"morphism kernel : In -> {codomain} ~ {family}\n", codomain))
    finally:
        CODOMAIN_DRAW_OBSERVER.reset(token)
    assert [(draw.binder, draw.element, draw.read, draw.extent) for draw in seen] == [
        ("x", element, read, 2 if codomain == "Two" else None)
    ]


def test_a_draw_that_keeps_its_type_is_not_reported() -> None:
    seen: list[CodomainDraw] = []
    token = CODOMAIN_DRAW_OBSERVER.set(seen.append)
    try:
        loads(_program("morphism kernel : In -> Line ~ Gamma\n", "Line"))
    finally:
        CODOMAIN_DRAW_OBSERVER.reset(token)
    assert seen == []


CLASS_STEPS = """\
object State : {low, high}
object Codes : FinSet 3
object Trial : FinSet 4
object Out : Real 1
program p(s, c, w) : State * Codes * Out -> Out
    let q = [0.2, 0.8]
    let x <- sample Categorical(probs=[0.2, 0.3, 0.5])
    marginalize z : State <- Categorical(probs=q)
        observe y : Trial <- Categorical(probs=q)
    return w
export p
"""


def test_every_step_that_draws_a_class_is_reported() -> None:
    seen: list[CodomainDraw] = []
    token = CODOMAIN_DRAW_OBSERVER.set(seen.append)
    try:
        loads(CLASS_STEPS)
    finally:
        CODOMAIN_DRAW_OBSERVER.reset(token)
    assert [
        (d.kind, d.binder, d.step_line, str(d.element), d.extent) for d in seen
    ] == [
        ("sample", "x", 7, str(INT), 3),
        ("marginalize", "z", 8, str(INT), 2),
        ("observe", "y", 9, str(INT), 2),
    ]
    sampled, marginalized, observed = (draw.read for draw in seen)
    assert sampled == _fin(3)
    assert observed == _fin(2)
    assert isinstance(marginalized, TypeApplication)
    assert marginalized.constructor.name == "State"


def test_each_parameter_at_a_finite_object_is_reported() -> None:
    seen: list[ElementParameter] = []
    token = ELEMENT_PARAMETER_OBSERVER.set(seen.append)
    try:
        loads(CLASS_STEPS)
    finally:
        ELEMENT_PARAMETER_OBSERVER.reset(token)
    assert [(item.program, item.name, item.line, item.col) for item in seen] == [
        ("p", "s", 5, 0),
        ("p", "c", 5, 0),
    ]
    assert isinstance(seen[0].type, TypeApplication)
    assert seen[0].type.constructor.name == "State"
    assert seen[1].type == _fin(3)
