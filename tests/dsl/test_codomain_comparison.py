"""A program's returned values are compared with its codomain.

A coordinate space `Real N` or `Complex N` holds vectors of `N` numbers of
its coordinate type, plates leading; an object declared by a declared type
holds exactly that type's values, plates leading, a builtin value type
(`object Flags : Bool`) included. A value that does not fit is refused at
the program, and each refusal below has an accepted control that
differs from it only in the compared property.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch

from quivers.dsl import loads, parse
from quivers.dsl.compiler import Compiler
from quivers.dsl.compiler._checked_lowerings import using_checked_lowerings
from quivers.dsl.loading import check_past_codomains
from quivers.dsl.modules import interpret_source
from quivers.dsl.program_elaboration import (
    CODOMAIN_OBSERVER,
    CodomainFactor,
    CodomainRefusal,
)
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.dsl.qiec_lowering import CheckedQvrQiec
from quivers.qiec.types import render_static

_HEAD = "object Row : FinSet 4\nobject Class : FinSet 3\nobject Dim : FinSet 3\n"

_SHAPE = """family Shape : Type
    constructor Circle : Real -> Shape
    constructor Rect : Real, Real -> Shape

object Shapes : Shape

"""

_CLASS_CODES = (
    "    let z : Row <- sample Categorical(probs=[0.2, 0.3, 0.5])\n    return z\n"
)
_SCALAR = "    let x <- sample Normal(loc=0.0, scale=1.0)\n    return x\n"
_VECTOR = "    let x <- sample Normal(loc=0.0, scale=1.0) [over=Dim]\n    return x\n"
_COVARIANCE = (
    "    let sigma <- sample Wishart(df=4.0, scale_tril=[[1.0, 0.0, 0.0], "
    "[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]) [over=[Dim, Dim]]\n    return sigma\n"
)
_COMPLEX = (
    "    let mu = [complex(0.0, 1.0), complex(1.0, -0.5), complex(0.0, 0.0)]\n"
    "    let z <- sample ComplexNormal(loc=mu, covariance_matrix=[[2.0, 0.5, 0.0], "
    "[0.5, 1.0, 0.0], [0.0, 0.0, 1.0]]) [over=Dim]\n    return z\n"
)


def _program(objects: str, codomain: str, body: str, params: str = "") -> str:
    return (
        _HEAD
        + objects
        + f"\nprogram p{params} : Row -> {codomain}\n"
        + body
        + "\nexport p\n"
    )


def _refusal(source: str, code: str = "qiec-program") -> str:
    with pytest.raises(QiecDiagnosticError) as raised:
        loads(source)
    assert raised.value.code == code
    return raised.value.message


@pytest.mark.parametrize(
    ("objects", "codomain", "body", "params"),
    [
        ("", "Class", _CLASS_CODES, ""),
        ("object Val : Real 1\n", "Val", _SCALAR, ""),
        (
            "object Val : Real 1\n",
            "Val",
            _SCALAR.replace("let x <-", "let x : Row <-"),
            "",
        ),
        ("object V : Real 3\n", "V", _VECTOR, ""),
        ("object V : Real 3\n", "V", _VECTOR.replace("let x <-", "let x : Row <-"), ""),
        ("object V : Real 3\n", "V", _COVARIANCE, ""),
        ("object C : Complex 3\n", "C", _COMPLEX, ""),
        (
            "object Val : Real 1\n",
            "Val * Class",
            "    let x <- sample Normal(loc=0.0, scale=1.0)\n"
            "    let z <- sample Categorical(probs=[0.2, 0.3, 0.5])\n"
            "    return (x, z)\n",
            "",
        ),
        (_SHAPE, "Shapes", "    return s\n", "(s : Shape)"),
    ],
    ids=[
        "class-codes-at-their-finite-set",
        "scalar-at-width-one",
        "plated-scalars-at-width-one",
        "vector-at-its-width",
        "plated-vectors-at-their-width",
        "covariance-at-its-width",
        "complex-vector-at-complex-width",
        "one-factor-per-name",
        "declared-type-value-at-its-object",
    ],
)
def test_a_value_of_the_codomain_is_returned(
    objects: str, codomain: str, body: str, params: str
) -> None:
    """Each control returns values its codomain holds."""
    loads(_program(objects, codomain, body, params))


def test_class_codes_are_not_real_coordinates() -> None:
    """Finite class codes at `Real 1` are refused, naming both types."""
    message = _refusal(_program("object Val : Real 1\n", "Val", _CLASS_CODES))
    assert message == (
        "program 'p' returns 'z' of type (Fin 3)[Fin 4] at its codomain `Val` "
        "(`Real[Fin 1]`), whose values are single numbers (`Real`, or "
        "`Real[Fin 1]`, over any plates); return such a value, or declare the "
        "codomain as an object of the returned values"
    )


_FLAG = "    let b <- sample Bernoulli(probs=0.3)\n    return b\n"
_PLATED_FLAGS = "    let b : Row <- sample Bernoulli(probs=0.3)\n    return b\n"
_REAL = "    let x <- sample Normal(loc=0.0, scale=1.0)\n    return x\n"
_PLATED_REALS = "    let x : Row <- sample Normal(loc=0.0, scale=1.0)\n    return x\n"


@pytest.mark.parametrize(
    ("body", "type_"),
    [(_FLAG, "Bool"), (_PLATED_FLAGS, "Bool[Fin 4]")],
    ids=["one-flag", "a-flag-per-row"],
)
def test_the_value_type_refuses_flags_at_real_coordinates(
    body: str, type_: str
) -> None:
    """Truth values are not real numbers, with a plate or without one."""
    message = _refusal(_program("object Val : Real 1\n", "Val", body))
    assert message.startswith(
        f"program 'p' returns 'b' of type {type_} at its codomain `Val` "
        "(`Real[Fin 1]`), whose values are single numbers"
    )


@pytest.mark.parametrize(
    ("declared", "one", "per_row"),
    [("Real 1", _REAL, _PLATED_REALS), ("Bool", _FLAG, _PLATED_FLAGS)],
    ids=["reals", "flags"],
)
def test_a_plate_of_values_fits_where_one_value_does(
    declared: str, one: str, per_row: str
) -> None:
    """A draw per row is a table of the codomain's values, so it fits."""
    for body in (one, per_row):
        loads(_program(f"object Val : {declared}\n", "Val", body))


def test_a_vector_of_another_width_is_refused() -> None:
    """Three coordinates do not fit `Real 2`; the control is `Real 3`."""
    message = _refusal(_program("object V : Real 2\n", "V", _VECTOR))
    assert message == (
        "program 'p' returns 'x' of type Real[Fin 3] at its codomain `V` "
        "(`Real[Fin 2]`), whose values are vectors of 2 entries (`Real[Fin 2]`, "
        "over any plates); return such a value, or declare the codomain as an "
        "object of the returned values"
    )


def test_a_covariance_of_another_width_is_refused() -> None:
    """The square-matrix reading sizes by the width; a mismatch is refused."""
    message = _refusal(_program("object V : Real 2\n", "V", _COVARIANCE))
    assert "returns 'sigma' of type Real[Fin 3, Fin 3]" in message
    assert "vectors of 2 entries" in message


def test_complex_numbers_are_not_real_coordinates() -> None:
    """A complex vector at `Real 3` is refused; at `Complex 3` it fits."""
    message = _refusal(_program("object V : Real 3\n", "V", _COMPLEX))
    assert "returns 'z' of type Complex[Fin 3] at its codomain `V` (`Real[Fin 3]`)" in (
        message
    )


def test_real_numbers_are_not_complex_coordinates() -> None:
    """A real vector at `Complex 3` is refused."""
    message = _refusal(_program("object C : Complex 3\n", "C", _VECTOR))
    assert "returns 'x' of type Real[Fin 3] at its codomain `C` (`Complex[Fin 3]`)" in (
        message
    )


def test_several_names_need_a_factor_each() -> None:
    """Two names at a codomain of one factor are refused."""
    message = _refusal(
        _program(
            "object Val : Real 1\n",
            "Val",
            "    let x <- sample Normal(loc=0.0, scale=1.0)\n"
            "    let y <- sample Normal(loc=0.0, scale=1.0)\n"
            "    return (x, y)\n",
        )
    )
    assert message == (
        "program 'p' returns 2 values (x, y) at its codomain `Val` "
        "(`Real[Fin 1]`), which holds one value; declare a product codomain "
        "with one factor per returned value"
    )


def test_each_factor_is_compared_with_its_own_name() -> None:
    """Swapping the factors of a product codomain is refused."""
    message = _refusal(
        _program(
            "object Val : Real 1\n",
            "Class * Val",
            "    let x <- sample Normal(loc=0.0, scale=1.0)\n"
            "    let z <- sample Categorical(probs=[0.2, 0.3, 0.5])\n"
            "    return (x, z)\n",
        )
    )
    assert message.startswith(
        "program 'p' returns 'x' of type Real at its codomain `Class` (`Fin 3`)"
    )


def test_a_declared_type_object_holds_only_that_type() -> None:
    """A real number returned at `Shapes` is refused by type equality."""
    message = _refusal(_program(_SHAPE, "Shapes", "    return r\n", "(r : Real)"))
    assert message == (
        "program 'p' returns 'r' of type Real at its codomain `Shapes` "
        "(`Shape`), whose values are values of `Shape`; return such a value, or "
        "declare the codomain as an object of the returned values"
    )


def test_an_object_of_no_type_is_refused() -> None:
    """An object declared by a name that is neither object nor type."""
    message = _refusal(
        _program("object Nope : Nowhere\n", "Nope", _SCALAR), "qiec-unbound"
    )
    assert message.startswith(
        "an object declared by 'Nowhere' denotes the values of a type, but "
        "'Nowhere' names neither an object nor a type"
    )


def test_a_type_is_the_codomain_of_its_values() -> None:
    """A type named in a signature is the object of its values, compared."""
    family = _SHAPE.replace("object Shapes : Shape\n", "")
    loads(_HEAD + family + "program p(s : Shape) : Row -> Shape\n    return s\n")
    message = _refusal(
        _HEAD + family + "program p(r : Real) : Row -> Shape\n    return r\n"
    )
    assert message == (
        "program 'p' returns 'r' of type Real at its codomain `Shape` "
        "(`Shape`), whose values are values of `Shape`; return such a value, or "
        "declare the codomain as an object of the returned values"
    )


def test_an_object_is_not_a_type() -> None:
    """`Shapes` stands where objects stand, not in a binder's type."""
    with pytest.raises(QiecDiagnosticError) as raised:
        loads(_HEAD + _SHAPE + "define f(s : Shapes) : Real !{} =\n    return 1.0\n")
    assert "unknown or unsaturated type 'Shapes'" in raised.value.message


def test_no_plate_ranges_over_a_value_set() -> None:
    """The values of `Shape` hold reals, so they are not finitely many."""
    with pytest.raises(QiecDiagnosticError) as raised:
        loads(
            _program(
                _SHAPE,
                "Row",
                "    let x : Shapes <- sample Normal(loc=0.0, scale=1.0)\n    return x\n",
            )
        )
    assert raised.value.code == "qiec-axis"
    assert raised.value.message == (
        "Real cannot index a tensor axis: its values are not finitely many"
    )


@pytest.mark.parametrize("width", [2, 3])
def test_data_sized_axes_take_the_codomain_width(width: int) -> None:
    """A returned vector whose extents only data would size takes the width.

    The location vector and the square scale factor of a multivariate
    normal returned at `Real N` are sized `N`, so the program's inputs are
    typed by its codomain. `Real 1` holds tables of single numbers, and
    leaves the axes to the data (`test_open_widths`).
    """
    source = (
        "object Row : FinSet 4\n"
        f"object V : Real {width}\n\n"
        "program p : Row -> V\n"
        "    let x <- sample MultivariateNormal(loc=mu, scale_tril=L)\n"
        "    return x\n\nexport p\n"
    )
    compiler = Compiler(parse(source))
    compiler.compile()
    assert compiler.qiec_module is not None
    (program,) = (
        computation
        for computation in compiler.qiec_module.computations
        if computation.name == "p"
    )
    inputs = {item.name: render_static(item.type) for item in program.parameters}
    assert inputs == {
        "mu": f"Real[Fin {width}]",
        "L": f"Real[Fin {width}, Fin {width}]",
    }
    assert render_static(program.type.result) == f"Real[Fin {width}]"


_GENERIC = (
    "object Row : FinSet 3\nobject Out : Real 1\n\n"
    "program sub[A : Type](x : A) : Row -> Out\n    return x\n\n"
)


def _instance_refusal(source: str) -> QiecDiagnosticError:
    with pytest.raises(QiecDiagnosticError) as raised:
        loads(source)
    assert raised.value.code == "qiec-program"
    assert raised.value.message.startswith("program 'sub', instantiated here, returns ")
    return raised.value


def test_a_generic_return_is_compared_where_it_is_instantiated() -> None:
    """An exported generic program is not refused before it is instantiated."""
    loads(_GENERIC + "export sub\n")


def test_an_instance_in_a_program_body_is_compared_at_the_draw() -> None:
    """`sub[Real]` fits `Real 1`; `sub[Bool]` is refused at its draw."""
    body = "program main : Row -> Out\n    let y <- program sub[{}]({})\n    return y\n\nexport main\n"
    loads(_GENERIC + body.format("Real", "2.0"))
    error = _instance_refusal(_GENERIC + body.format("Bool", "true"))
    assert "returns 'y' of type Bool at its codomain `Out` (`Real[Fin 1]`)" in (
        error.message
    )
    assert error.line == 8


def test_a_top_level_application_is_compared() -> None:
    """`define applied = sub[Bool](flag)` is refused at the application."""
    loads(_GENERIC + "define applied = sub[Real](value)\nexport applied\n")
    error = _instance_refusal(
        _GENERIC + "define applied = sub[Bool](flag)\nexport applied\n"
    )
    assert "of type Bool at its codomain `Out`" in error.message
    assert error.line == 7


def test_a_host_application_is_compared() -> None:
    """The host fixing `A` compares the instance as a draw does."""
    module = loads(_GENERIC + "export sub\n")
    module.sub(A="Real")
    with pytest.raises(QiecDiagnosticError) as raised:
        module.sub(A="Bool")
    assert raised.value.message.startswith(
        "program 'sub', instantiated here, returns 'x' of type Bool at its codomain `Out`"
    )


def _drawn_at_a_parameter(codomain: str) -> str:
    """Three programs over a type, each drawing the last at its own parameter."""
    return (
        "object Row : FinSet 3\n\n"
        f"program inner[A : Type](x : A) : Row -> {codomain}\n    return x\n\n"
        f"program middle[B : Type](y : B) : Row -> {codomain}\n"
        "    let v <- program inner[B](y)\n    return v\n\n"
        f"program outer[C : Type](z : C) : Row -> {codomain}\n"
        "    let w <- program middle[C](z)\n    return w\n\n"
    )


_USER = (
    "program main(given : {0}) : Row -> {1}\n"
    "    let r <- program outer[{0}](given)\n    return r\n\nexport main\n"
)


@pytest.mark.parametrize(
    ("codomain", "argument", "given"),
    [
        ("Real 1", "Real", 2.5),
        ("Real 3", "Real[Fin 3]", [1.0, -2.0, 0.5]),
        ("Row", "Fin 3", 2),
        ("Bool", "Bool", True),
    ],
    ids=["line", "vector", "finite", "bool"],
)
def test_a_program_drawn_at_a_type_parameter_returns_its_value(
    codomain: str, argument: str, given: float | int | bool | list[float]
) -> None:
    """The value passes through every program that is generic in its type."""
    module = loads(_drawn_at_a_parameter(codomain) + _USER.format(argument, codomain))
    returned = module.run("main", data={"given": given}).value
    assert torch.as_tensor(returned).tolist() == given


@pytest.mark.parametrize(
    ("codomain", "argument", "written"),
    [
        ("Real 1", "Bool", "`Real[Fin 1]`"),
        ("Row", "Real", "`Row`"),
        ("Row", "Fin 4", "`Row`"),
        ("Bool", "Int", "`Bool`"),
    ],
)
def test_a_program_drawn_at_a_type_parameter_is_compared_at_each_instance(
    codomain: str, argument: str, written: str
) -> None:
    """The programs are accepted, and an instance that does not fit is refused."""
    generic = _drawn_at_a_parameter(codomain)
    loads(generic + "export outer\n")
    for use in (
        _USER.format(argument, codomain),
        f"define applied = outer[{argument}](given)\nexport applied\n",
    ):
        message = _refusal(generic + use)
        assert message.startswith("program 'inner', instantiated here, returns ")
        assert f"at its codomain {written}" in message


def test_a_host_application_reaches_a_program_drawn_at_its_parameter() -> None:
    module = loads(_drawn_at_a_parameter("Real 1") + "export outer\n")
    module.outer(C="Real")
    with pytest.raises(QiecDiagnosticError) as raised:
        module.outer(C="Bool")
    assert "of type Bool at its codomain `Real[Fin 1]`" in raised.value.message


def test_a_draw_at_a_type_parameter_compares_its_determined_factors() -> None:
    """A factor the caller's parameter does not reach is compared at the draw."""
    source = (
        "object Row : FinSet 3\n\n"
        "program pair[A : Type, D : Type](x : A, k : D) : Row -> Real 1 * Real 1\n"
        "    return (x, k)\n\n"
        "program outer[B : Type](z : B, k : {0}) : Row -> Real 1 * Real 1\n"
        "    let (x, y) <- program pair[B, {0}](z, k)\n    return (x, y)\n\n"
        "export outer\n"
    )
    loads(source.format("Real"))
    message = _refusal(source.format("Bool"))
    assert message.startswith("program 'pair', instantiated here, returns 'y' of type ")


def test_a_codomain_over_the_parameter_is_compared_in_the_drawing_program() -> None:
    """`Opt[A]` at `A = B` is `Opt[B]`, which holds `Some(x)` for every `B`."""
    source = (
        "object Row : FinSet 3\n\n"
        "family Opt[A : Type] : Type\n"
        "    constructor None : Opt[A]\n    constructor Some : A -> Opt[A]\n\n"
        "program wrap[A : Type](x : A) : Row -> Opt[A]\n"
        "    let v = Some(x)\n    return v\n\n"
        "program outer[B : Type](z : B) : Row -> {}\n"
        "    let w <- program wrap[B](z)\n    return w\n\nexport outer\n"
    )
    loads(source.format("Opt[B]"))
    assert "at its codomain `Opt[Opt[B]]`" in _refusal(source.format("Opt[Opt[B]]"))


def test_the_determined_factors_of_a_generic_return_are_compared_at_once() -> None:
    """Only the binder-typed factor waits; a wrong determined one is refused."""
    source = (
        "object Row : FinSet 3\nobject Out : Real 1\nobject V : Real 2\n\n"
        "program sub[A : Type](x : A, k : Real[Fin {}]) : Row -> Out * V\n"
        "    return (x, k)\n\nexport sub\n"
    )
    loads(source.format(2))
    message = _refusal(source.format(3))
    assert message.startswith(
        "program 'sub' returns 'k' of type Real[Fin 3] at its codomain `V`"
    )


_PAIR = (
    "object Val : Real 1\n\n"
    "program sub : Row -> Val * Class\n"
    "    let x <- sample Normal(loc=0.0, scale=1.0)\n"
    "    let z <- sample Categorical(probs=[0.2, 0.3, 0.5])\n"
    "    return (x, z)\n\n"
)


def test_one_product_value_gives_each_factor_its_component() -> None:
    """A name bound to a pair is returned at a product codomain."""
    main = "program main : Row -> {}\n    let y <- program sub()\n    return y\n\nexport main\n"
    loads(_HEAD + _PAIR + main.format("Val * Class"))
    message = _refusal(_HEAD + _PAIR + main.format("Class * Val"))
    assert message.startswith(
        "program 'main' returns component 0 of 'y' of type Real at its codomain `Class`"
    )


def test_a_value_count_matching_no_factor_count_is_refused() -> None:
    """One real at a codomain of two compared factors."""
    message = _refusal(
        _program("object Val : Real 1\nobject V : Real 2\n", "Val * V", _SCALAR)
    )
    assert message == (
        "program 'p' returns 1 value(s) (x) of type(s) Real at a codomain of 2 "
        "factors; return one value per factor, or one product with a component "
        "per factor"
    )


@pytest.mark.parametrize(
    ("declared", "body", "params"),
    [
        ("Bool", "    return flag\n", "(flag : Bool)"),
        (
            "Bool",
            "    let u <- sample Uniform(low=0.0, high=1.0) [over=Row]\n"
            "    let f = u > 0.5\n    return f\n",
            "",
        ),
        ("Int", "    return n\n", "(n : Nat)"),
        (
            "LogWeight",
            "    let x <- sample Normal(loc=0.0, scale=1.0) [over=Row]\n"
            "    let w = weight(x)\n    return w\n",
            "",
        ),
    ],
    ids=["a-flag", "plated-flags", "a-count", "plated-weights"],
)
def test_an_object_of_a_builtin_type_holds_its_values(
    declared: str, body: str, params: str
) -> None:
    loads(_program(f"object Values : {declared}\n", "Values", body, params))


def test_an_object_of_a_builtin_type_holds_only_its_values() -> None:
    """A real number returned at an object of `Bool` is refused."""
    message = _refusal(
        _program("object Flags : Bool\n", "Flags", "    return r\n", "(r : Real)")
    )
    assert message == (
        "program 'p' returns 'r' of type Real at its codomain `Flags` "
        "(`Bool`), whose values are values of `Bool`; return such a value, or "
        "declare the codomain as an object of the returned values"
    )


_SCALAR_OBJECTS = (
    "object Out : Real 1\nobject Flags : Bool\nobject Counts : Int\n"
    "object Words : String\nobject Weights : LogWeight\nobject Units : Unit\n"
)
"""An object declared by each builtin value type, and a coordinate space."""

_HOLDS = {
    "Flags": "Bool",
    "Counts": "Int",
    "Words": "String",
    "Weights": "LogWeight",
    "Units": "Unit",
    "Out": "Real",
}
"""Each codomain and the type of the values it holds."""

_HELD = {"Nat": "Int"}
"""A runtime `Nat` parameter is held as an `Int`."""


@pytest.mark.parametrize("codomain", list(_HOLDS))
@pytest.mark.parametrize(
    "parameter", ["Int", "Real", "Bool", "Nat", "String", "LogWeight", "Unit"]
)
def test_a_scalar_is_returned_only_at_a_codomain_of_its_type(
    codomain: str, parameter: str
) -> None:
    """Every scalar type against every scalar codomain, by one rule.

    A returned value fits a codomain exactly when the type it is held at is
    the type the codomain holds; each refused pair has, in the same row,
    the accepted pair that returns the codomain's own type.
    """
    source = _program(_SCALAR_OBJECTS, codomain, "    return w\n", f"(w : {parameter})")
    held = _HELD.get(parameter, parameter)
    if held == _HOLDS[codomain]:
        loads(source)
        return
    message = _refusal(source)
    assert message.startswith(
        f"program 'p' returns 'w' of type {held} at its codomain `{codomain}`"
    )


@pytest.mark.parametrize("builtin", ["Bool", "Unit", "Int", "String", "LogWeight"])
@pytest.mark.parametrize("declared", [False, True])
def test_a_builtin_value_type_is_the_codomain_of_its_values(
    builtin: str, declared: bool
) -> None:
    """`Row -> Bool` and `Row -> Flags` with `object Flags : Bool` agree.

    Each holds the values of the type and refuses a value of another.
    """
    codomain = "Values" if declared else builtin
    objects = "object Row : Real 1\n" + f"object Values : {builtin}\n" * declared
    header = f") : Row -> {codomain}\n    return w\n"
    loads(f"{objects}program p(w : {builtin}{header}")
    message = _refusal(f"{objects}program p(w : Real{header}")
    assert message.startswith(
        f"program 'p' returns 'w' of type Real at its codomain `{codomain}`"
    )


@pytest.mark.parametrize("builtin", ["Bool", "Unit", "Int", "String", "LogWeight"])
def test_a_builtin_value_type_is_a_domain(builtin: str) -> None:
    """A program reads its entry at a builtin value type named bare."""
    loads(
        f"object Row : Real 1\nprogram p(r : Real) : {builtin} -> Row\n    return r\n"
    )


def test_an_operation_type_names_builtin_value_types() -> None:
    """`Bool` and `Unit` in an effect operation's type are types, not objects."""
    loads(
        "effect Cell\n    read : Bool\n    write : Bool -> Unit\n\ninstance cell : Cell\n\n"
        "define flip() : Unit !{cell} =\n"
        "    let b <- perform cell.read()\n"
        "    perform cell.write(not b)\n"
    )


def _observed(source: str) -> list[CodomainFactor]:
    records: list[CodomainFactor] = []
    token = CODOMAIN_OBSERVER.set(records.append)
    try:
        loads(source)
    finally:
        CODOMAIN_OBSERVER.reset(token)
    return records


def test_the_observer_sees_each_compared_factor() -> None:
    """Each factor is reported with the value it receives."""
    source = (
        _HEAD
        + "object Val : Real 1\nobject Flags : Bool\n\n"
        + "program p(flag : Bool) : Row -> Val * Class * Flags\n"
        + "    let x <- sample Normal(loc=0.0, scale=1.0)\n"
        + "    let z <- sample Categorical(probs=[0.2, 0.3, 0.5])\n"
        + "    return (x, z, flag)\n\nexport p\n"
    )
    records = _observed(source)
    assert [
        (
            item.program,
            item.program_line,
            item.position,
            item.factor_line,
            item.object_name,
            item.returned,
            item.returned_type,
            item.element,
            item.coordinate,
            item.number,
            item.fits,
        )
        for item in records
    ] == [
        ("p", 7, 0, 7, "Val", "x", "Real", ("Real",), "Real", 1, True),
        ("p", 7, 1, 7, "Class", "z", "Fin 3", ("Fin",), None, None, True),
        ("p", 7, 2, 7, "Flags", "flag", "Bool", ("Bool",), None, None, True),
    ]
    assert [item.returned_type_written for item in records] == [None, None, None]
    assert [item.finite for item in records] == [False, True, False]


def test_the_observer_sees_a_refused_factor_before_the_refusal() -> None:
    records: list[CodomainFactor] = []
    token = CODOMAIN_OBSERVER.set(records.append)
    try:
        with pytest.raises(QiecDiagnosticError):
            loads(_program(_SHAPE, "Shapes", "    return r\n", "(r : Real)"))
    finally:
        CODOMAIN_OBSERVER.reset(token)
    assert [(item.object_name, item.element, item.fits) for item in records] == [
        ("Shapes", ("Real",), False)
    ]


def test_the_observer_names_a_declared_element_as_written() -> None:
    (record,) = _observed(_program(_SHAPE, "Shapes", "    return s\n", "(s : Shape)"))
    assert (record.element, record.returned_type_written, record.fits) == (
        ("declared",),
        "Shape",
        True,
    )


def test_the_observer_sees_every_factor_of_a_miscounted_return() -> None:
    records: list[CodomainFactor] = []
    token = CODOMAIN_OBSERVER.set(records.append)
    try:
        with pytest.raises(QiecDiagnosticError):
            loads(
                _program(
                    "object Val : Real 1\n",
                    "Val",
                    "    let x <- sample Normal(loc=0.0, scale=1.0)\n"
                    "    let y <- sample Normal(loc=0.0, scale=1.0)\n"
                    "    return (x, y)\n",
                )
            )
    finally:
        CODOMAIN_OBSERVER.reset(token)
    assert [(item.returned, item.element, item.fits) for item in records] == [
        ("x, y", ("Real", "Real"), False)
    ]


def test_a_generic_return_is_not_observed_at_its_declaration() -> None:
    assert _observed(_GENERIC + "export sub\n") == []


@pytest.mark.parametrize("record", [False, True])
def test_a_finite_result_is_distinct_from_a_plate_of_other_values(record: bool) -> None:
    """A one-point object holds neither a real nor a pair of reals."""
    source = (
        """object Point : FinSet 1
export record Pair {a : Real, b : Real}

define pair(u : Real, v : Real) : Pair !{} =
    return {a = u, b = v}

program paired() : Point -> Point
    let u <- sample Normal(loc=0.0, scale=1.0)
    let p <- pair(u, u)
    return """
        + ("p" if record else "u")
        + "\n"
    )
    message = _refusal(source)
    assert "Point" in message and "Fin 1" in message
    assert ("{a : Real, b : Real}" if record else "Real") in message
    valid = source.replace("-> Point", "-> Pair" if record else "-> Real 1")
    assert loads(valid).run("paired", seed=0).value is not None


def test_finite_results_distinguish_equal_sized_alphabets() -> None:
    """Cardinality alone does not identify the returned alphabet."""
    source = """object Left : {a, b}
object Right : {c, d}

program copy(x) : Left -> Left
    return x
"""
    loads(source)
    message = _refusal(source.replace("-> Left", "-> Right"))
    assert "Left" in message and "Right" in message


_FINITE_MISMATCHES = {
    "a real": ("Row", _SCALAR, ""),
    "a plate of reals": ("Row", _SCALAR.replace("let x <-", "let x : Row <-"), ""),
    "a vector": ("Dim", _VECTOR, ""),
    "simplex weights": (
        "Class",
        "    let x <- sample Dirichlet(concentration=[1.0, 1.0, 1.0])\n    return x\n",
        "",
    ),
    "a truth value": ("Row", "    return b\n", "(b : Bool)"),
    "a number": ("Row", "    return k\n", "(k : Int)"),
    "elements of another size": ("Row", _CLASS_CODES, ""),
    "two values": ("Row", "    return (b, k)\n", "(b : Bool, k : Int)"),
    "the second value": (
        "Class * Class",
        _CLASS_CODES[:-13] + "    return (z, b)\n",
        "(b : Bool)",
    ),
}


@pytest.mark.parametrize("case", _FINITE_MISMATCHES)
def test_no_way_of_checking_accepts_a_value_its_finite_codomain_does_not_hold(
    case: str,
) -> None:
    """Asking for every refusal postpones the refusal and never drops it."""
    codomain, body, params = _FINITE_MISMATCHES[case]
    source = _program("", codomain, body, params)
    assert CODOMAIN_OBSERVER.get() is None
    message = _refusal(source)
    refusals: list[CodomainRefusal] = []
    with pytest.raises(QiecDiagnosticError) as raised:
        _checked_past(source, refusals)
    assert raised.value.message == message
    assert [item.error.message for item in refusals] == [message]
    assert _refusal(source) == message


def _checked_past(source: str, refusals: list[CodomainRefusal]) -> None:
    check_past_codomains(
        interpret_source(source), refusals, module_name="source", file_path="<source>"
    )


def test_every_misfit_of_a_module_is_listed_and_the_first_is_raised() -> None:
    source = (
        _HEAD
        + "program p : Row -> Row\n"
        + _SCALAR
        + "program q : Row -> Class\n"
        + _CLASS_CODES
        + "program r(b : Bool) : Row -> Class\n    return b\n"
    )
    refusals: list[CodomainRefusal] = []
    with pytest.raises(QiecDiagnosticError) as raised:
        _checked_past(source, refusals)
    assert [
        [(factor.program, factor.finite, factor.fits) for factor in item.factors]
        for item in refusals
    ] == [[("p", True, False)], [("r", True, False)]]
    assert raised.value is refusals[0].error


class _Kept:
    """A provider that keeps every lowering made for it, by key."""

    def __init__(self) -> None:
        self.lowerings: dict[str, CheckedQvrQiec] = {}

    def lowered(self, key: str, lower: Callable[[], CheckedQvrQiec]) -> CheckedQvrQiec:
        if key not in self.lowerings:
            self.lowerings[key] = lower()
        return self.lowerings[key]


def test_a_lowering_made_past_a_refusal_is_not_kept() -> None:
    """A command's cache cannot serve a program the compiler refuses."""
    source = _program("", "Row", _SCALAR)
    kept = _Kept()
    with using_checked_lowerings(kept):
        with pytest.raises(QiecDiagnosticError):
            _checked_past(source, [])
        assert kept.lowerings == {}
        _refusal(source)
        assert kept.lowerings == {}
        loads(_program("", "Class", _CLASS_CODES))
        assert kept.lowerings


def test_a_later_error_is_raised_where_it_occurs() -> None:
    source = (
        _HEAD
        + "program p : Row -> Row\n"
        + _SCALAR
        + "define f(x : Real) : Bool !{} =\n    return x\n"
    )
    refusals: list[CodomainRefusal] = []
    with pytest.raises(QiecDiagnosticError) as raised:
        _checked_past(source, refusals)
    assert raised.value.code != "qiec-program"
    assert len(refusals) <= 1


def test_a_program_that_fits_passes_with_no_refusal() -> None:
    refusals: list[CodomainRefusal] = []
    _checked_past(_program("", "Class", _CLASS_CODES), refusals)
    assert refusals == []
