"""A kernel's draw is read at the kernel's codomain, from the family's record.

A kernel ``k : A -> B ~ F`` draws values of ``B``. A family whose record
names a class count is read at a finite set of as many elements: its draw
is an element of ``Fin K``, held as the same position. A family of reals or
complex numbers is read at a coordinate space of that number type. A
family with no reading at its codomain is refused at the declaration,
naming the reading it would need. Each refusal has a control that differs
from it only in the refused part.
"""

from __future__ import annotations

import pytest
import torch

from quivers.dsl import loads
from quivers.dsl.parser import parse
from quivers.dsl.program_elaboration import CLASS_DRAW_OBSERVER, ClassDraw
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.dsl.qiec_lowering import lower_qvr_to_qiec
from quivers.qiec.families import FAMILIES
from quivers.qiec.program_runtime import run_program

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


def test_an_inline_class_draw_keeps_its_integer_type() -> None:
    """Control: a class drawn in a program step is an `Int`."""
    loads(
        _HEAD
        + "program prog : In -> Codes\n"
        + "    let x <- sample Categorical(probs=[0.25, 0.25, 0.25, 0.25])\n"
        + "    return x\n"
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


def test_a_finite_family_has_no_reading_at_a_finite_set() -> None:
    error = _refused(_program("morphism kernel : In -> Two ~ Bernoulli\n", "Two"))
    assert error.message.startswith(
        "kernel 'kernel' draws from Bernoulli, whose samples are Bool values, at "
        "the finite set 'Two'; reading them as its elements needs Bool's order on "
        "its 2 values, which a kernel does not have"
    )
    assert error.line == 7


def test_a_count_family_has_no_reading_at_a_coordinate_space() -> None:
    error = _refused(_program("morphism kernel : In -> Line ~ Poisson\n", "Line"))
    assert error.message.startswith(
        "kernel 'kernel' draws from Poisson, whose samples are Int values, at the "
        "coordinate space 'Line'; reading them as coordinates needs an embedding "
        "of Int into Real, which a kernel does not have"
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
        + "morphism kernel : In -> Line ~ Poisson\n"
        + "program prog : In -> Line\n"
        + "    let x <- sample Normal(loc=0.0, scale=1.0)\n"
        + "    return x\n"
        + "export prog\n"
    )
    assert error.line == 7


def test_each_retyped_draw_is_reported_to_the_class_draw_observer() -> None:
    seen: list[ClassDraw] = []
    token = CLASS_DRAW_OBSERVER.set(seen.append)
    try:
        loads(_program(_CLASSES, "Out"))
    finally:
        CLASS_DRAW_OBSERVER.reset(token)
    assert seen == [
        ClassDraw(
            program="prog",
            binder="x",
            step_line=9,
            step_col=4,
            binder_line=None,
            binder_col=None,
            morphism="kernel",
            extent=4,
        )
    ]


def test_a_draw_that_keeps_its_type_is_not_reported() -> None:
    """Control: an inline class draw and a real kernel are not retyped."""
    seen: list[ClassDraw] = []
    token = CLASS_DRAW_OBSERVER.set(seen.append)
    try:
        loads(
            _HEAD
            + "program prog : In -> Codes\n"
            + "    let x <- sample Categorical(probs=[0.25, 0.25, 0.25, 0.25])\n"
            + "    return x\n"
            + "export prog\n"
        )
        loads(_program("morphism kernel : In -> Line ~ Gamma\n", "Line"))
    finally:
        CLASS_DRAW_OBSERVER.reset(token)
    assert seen == []
