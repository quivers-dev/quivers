"""A module that matches a signature with laws is checked as a model of them.

A signature's ``equations`` are a theory over its families, the other types
its computations take and return, and its computations, those of its
nested modules included. Each law whose carriers are finite is checked at
every assignment, and a failing law is refused with the law, the
assignment, and both sides' values; a law over a carrier that is not
finite, or over a computation generic in static binders, is owed as
assumed. ``qvr check`` and ``qvr test`` run the same check as loading.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.cli.check import check_file
from quivers.dsl import check_signature_laws, loads
from quivers.dsl.modules import interpret_source
from quivers.dsl.modules import ModuleError
from quivers.testing import run_module

MONOID = """\
signature Monoid
    family T : Type
    define unit() : T !{}
    define plus(x : T, y : T) : T !{}
    equations
        left_unit : plus(unit, x) = x
        right_unit : plus(x, unit) = x

family Two : Type
    constructor Zero : Two
    constructor One : Two
"""

XOR = """
module Xor : Monoid
    export family T : Type = Two
    export define unit() : Two !{} =
        return Zero
    export define plus(x : Two, y : Two) : Two !{} =
        case x motive => Two
            Zero =>
                return y
            One =>
                case y motive => Two
                    Zero =>
                        return One
                    One =>
                        return Zero
"""


def test_a_lawful_finite_module_is_checked() -> None:
    source = MONOID + XOR
    program = loads(source)
    assert program.qiec is not None
    reports = check_signature_laws(interpret_source(source), program.qiec)
    assert [(r.instance, r.law, r.status) for r in reports] == [
        ("main.Xor", "left_unit", "checked"),
        ("main.Xor", "right_unit", "checked"),
    ]


def test_a_failing_law_is_refused_with_its_assignment() -> None:
    broken = XOR.replace(
        "export define unit() : Two !{} =\n        return Zero",
        "export define unit() : Two !{} =\n        return One",
    )
    with pytest.raises(ModuleError) as caught:
        loads(MONOID + broken)
    assert caught.value.code == "signature-mismatch"
    message = str(caught.value)
    assert "does not satisfy the laws of signature main.Monoid" in message
    assert "violates the law 'left_unit' at x = Zero" in message
    assert "the left side is One and the right side is Zero" in message


def test_an_infinite_carrier_owes_its_laws_as_assumed() -> None:
    source = (
        MONOID
        + """
module Sum : Monoid
    export family T : Type = Int
    export define unit() : Int !{} =
        return 0
    export define plus(x : Int, y : Int) : Int !{} =
        return x + y
"""
    )
    program = loads(source)
    assert program.qiec is not None
    reports = check_signature_laws(interpret_source(source), program.qiec)
    assert [(r.instance, r.law, r.status, r.reason) for r in reports] == [
        (
            "main.Sum",
            law,
            "assumed",
            "'Int' is not Bool, Unit, or a data family of the module",
        )
        for law in ("left_unit", "right_unit")
    ]


TOGGLE = """\
signature Toggle
    family T : Type
    define flip(x : T, b : Bool) : T !{}
    define scale(x : T, w : Real) : T !{}
    equations
        involutive : flip(flip(x, b), b) = x
        idempotent : scale(scale(x, w), w) = scale(x, w)

family Two : Type
    constructor Zero : Two
    constructor One : Two

module Xor : Toggle
    export family T : Type = Two
    export define flip(x : Two, b : Bool) : Two !{} =
        if b then
            case x motive => Two
                Zero =>
                    return One
                One =>
                    return Zero
        else
            return x
    export define scale(x : Two, w : Real) : Two !{} =
        return x
"""

BROKEN_TOGGLE = TOGGLE.replace(
    """            case x motive => Two
                Zero =>
                    return One
                One =>
                    return Zero""",
    "            return One",
)

FIXED_SIZE = """\
signature Nesting
    family Base : Type
    family Extended : Type
    define base_rate(p : Base, state : Real[Fin 2]) : Real[Fin 2] !{}
    define extended_rate(p : Extended, state : Real[Fin 2]) : Real[Fin 2] !{}
    define restrict(p : Base) : Extended !{}
    equations
        restricted_rate : extended_rate(restrict(p), state) = base_rate(p, state)

record Linear {dynamics : Real[Fin 2, Fin 2]}
record Bilinear {dynamics : Real[Fin 2, Fin 2], change : Real[Fin 2, Fin 2]}

module LinearInBilinear : Nesting
    export family Base : Type = Linear
    export family Extended : Type = Bilinear
    export define base_rate(p : Base, state : Real[Fin 2]) : Real[Fin 2] !{} =
        return matmul(p.dynamics, state)
    export define extended_rate(p : Extended, state : Real[Fin 2]) : Real[Fin 2] !{} =
        return matmul(p.dynamics + p.change, state)
    export define restrict(p : Base) : Extended !{} =
        return {dynamics = p.dynamics, change = 0.0 * p.dynamics}
"""

STATE_EQUATION = """\
signature StateEquation
    family Coupling[State : Nat, Input : Nat] : Type
    define rate[State : Nat, Input : Nat](p : Coupling[State, Input], state : Real[Fin State], input : Real[Fin Input]) : Real[Fin State] !{}

module Linear : StateEquation
    export family Coupling[State : Nat, Input : Nat] : Type = {dynamics : Real[Fin State, Fin State], drive : Real[Fin State, Fin Input]}
    export define rate[State : Nat, Input : Nat](p : Coupling[State, Input], state : Real[Fin State], input : Real[Fin Input]) : Real[Fin State] !{} =
        return matmul(p.dynamics, state) + matmul(p.drive, input)

module Bilinear : StateEquation
    export family Coupling[State : Nat, Input : Nat] : Type = {dynamics : Real[Fin State, Fin State], drive : Real[Fin State, Fin Input], input_changes : Real[Fin Input, Fin State, Fin State]}
    export define rate[State : Nat, Input : Nat](p : Coupling[State, Input], state : Real[Fin State], input : Real[Fin Input]) : Real[Fin State] !{} =
        let response = matmul(p.input_changes, state)
        return matmul(p.dynamics, state) + matmul(p.drive, input) + matmul(input, response)
"""

INDEXED = (
    STATE_EQUATION
    + """
signature Nesting
    family Base[State : Nat, Input : Nat] : Type
    family Extended[State : Nat, Input : Nat] : Type
    family Point[State : Nat] : Type
    family Drive[Input : Nat] : Type
    define base_rate[State : Nat, Input : Nat](p : Base[State, Input], state : Point[State], input : Drive[Input]) : Point[State] !{}
    define extended_rate[State : Nat, Input : Nat](p : Extended[State, Input], state : Point[State], input : Drive[Input]) : Point[State] !{}
    define restrict[State : Nat, Input : Nat](p : Base[State, Input]) : Extended[State, Input] !{}
    equations
        restricted_rate : extended_rate(restrict(p), state, input) = base_rate(p, state, input)

module LinearInBilinear : Nesting
    export family Base[State : Nat, Input : Nat] : Type = Linear.Coupling[State, Input]
    export family Extended[State : Nat, Input : Nat] : Type = Bilinear.Coupling[State, Input]
    export family Point[State : Nat] : Type = Real[Fin State]
    export family Drive[Input : Nat] : Type = Real[Fin Input]
    export define base_rate[State : Nat, Input : Nat](p : Base[State, Input], state : Point[State], input : Drive[Input]) : Point[State] !{} =
        Linear.rate[State, Input](p, state, input)
    export define extended_rate[State : Nat, Input : Nat](p : Extended[State, Input], state : Point[State], input : Drive[Input]) : Point[State] !{} =
        Bilinear.rate[State, Input](p, state, input)
    export define restrict[State : Nat, Input : Nat](p : Base[State, Input]) : Extended[State, Input] !{} =
        let zero = for k : Fin Input, i : Fin State, j : Fin State. 0.0
        return {dynamics = p.dynamics, drive = p.drive, input_changes = zero}
"""
)

NESTED = (
    STATE_EQUATION
    + """
signature Nesting
    module Base : StateEquation
    module Extended : StateEquation
    define restrict[State : Nat, Input : Nat](p : Base.Coupling[State, Input]) : Extended.Coupling[State, Input] !{}
    equations
        restricted_rate : Extended.rate(restrict(p), x, u) = Base.rate(p, x, u)

module LinearInBilinear : Nesting
    export module Base = Linear
    export module Extended = Bilinear
    export define restrict[State : Nat, Input : Nat](p : Linear.Coupling[State, Input]) : Bilinear.Coupling[State, Input] !{} =
        let zero = for k : Fin Input, i : Fin State, j : Fin State. 0.0
        return {dynamics = p.dynamics, drive = p.drive, input_changes = zero}
"""
)


def _reports(source: str) -> list[tuple[str, str, str]]:
    """Load a source and report each of its laws.

    Parameters
    ----------
    source : str
        The module.

    Returns
    -------
    list[tuple[str, str, str]]
        Each law's name, status, and reason, in report order.
    """
    program = loads(source)
    assert program.qiec is not None
    return [
        (report.law, report.status, report.reason)
        for report in check_signature_laws(interpret_source(source), program.qiec)
    ]


def _check_errors(source: str, tmp_path: Path) -> list[tuple[str, str]]:
    """Run ``qvr check`` on a source written to a file.

    Parameters
    ----------
    source : str
        The module.
    tmp_path : Path
        The directory to write it in.

    Returns
    -------
    list[tuple[str, str]]
        Each error diagnostic's code and message.
    """
    path = tmp_path / "main.qvr"
    path.write_text(source)
    return [
        (diagnostic.code, diagnostic.message)
        for diagnostic in check_file(path)
        if diagnostic.severity == "error"
    ]


def test_a_law_over_a_finite_argument_that_is_no_family_is_checked() -> None:
    assert _reports(TOGGLE)[0] == ("involutive", "checked", "")


def test_a_law_over_a_real_argument_is_assumed_beside_a_checked_one() -> None:
    assert _reports(TOGGLE)[1] == (
        "idempotent",
        "assumed",
        "the type Real does not have finitely many values",
    )


def test_a_failing_law_over_a_finite_argument_that_is_no_family_is_refused() -> None:
    with pytest.raises(ModuleError) as caught:
        loads(BROKEN_TOGGLE)
    assert caught.value.code == "signature-mismatch"
    assert caught.value.diagnostic.message == (
        "module main.Xor does not satisfy the laws of signature main.Toggle: "
        "model 'main.Xor' of 'main.Toggle' violates the law 'involutive' at "
        "b = true, x = Zero: the left side is One and the right side is Zero"
    )


def test_an_ill_sorted_law_over_an_argument_that_is_no_family_is_refused() -> None:
    with pytest.raises(ModuleError) as caught:
        loads(
            TOGGLE.replace(
                "involutive : flip(flip(x, b), b) = x", "involutive : flip(x, x) = x"
            )
        )
    assert caught.value.code == "signature-mismatch"
    assert caught.value.diagnostic.message == (
        "module main.Xor does not satisfy the laws of signature main.Toggle: "
        "theory 'main.Toggle', law 'involutive': equation 'involutive': x has "
        "sort 'T' where 'Bool' is required"
    )


def test_a_sort_standing_for_two_types_is_assumed_and_named() -> None:
    source = """\
signature Mix
    family T : Type
    define f(x : T, v : Real) : T !{}
    define g(x : T, v : Real[Fin 2]) : T !{}
    equations
        swap : f(g(x, v), w) = g(f(x, w), v)

family Two : Type
    constructor Zero : Two
    constructor One : Two

module Keep : Mix
    export family T : Type = Two
    export define f(x : Two, v : Real) : Two !{} =
        return x
    export define g(x : Two, v : Real[Fin 2]) : Two !{} =
        return x
"""
    assert _reports(source) == [
        (
            "swap",
            "assumed",
            "the sort 'Real' stands for both Real and Real[Fin 2], so it is a "
            "family of types rather than one closed type",
        )
    ]


def test_a_law_over_fixed_size_tensor_arguments_loads_as_assumed() -> None:
    assert _reports(FIXED_SIZE) == [
        (
            "restricted_rate",
            "assumed",
            "'Linear' is not Bool, Unit, or a data family of the module",
        )
    ]


def test_a_law_over_computations_with_static_binders_loads_as_assumed() -> None:
    assert _reports(INDEXED) == [
        (
            "restricted_rate",
            "assumed",
            "operation 'base_rate' is generic over its static binders State, "
            "Input, so its carriers are families of types over them rather than "
            "closed types",
        )
    ]


def test_a_law_over_nested_modules_computations_loads_as_assumed() -> None:
    assert _reports(NESTED) == [
        (
            "restricted_rate",
            "assumed",
            "operation 'restrict' is generic over its static binders State, "
            "Input, so its carriers are families of types over them rather than "
            "closed types",
        )
    ]


@pytest.mark.parametrize("source", [TOGGLE, FIXED_SIZE, INDEXED, NESTED])
def test_check_accepts_what_loading_accepts(source: str, tmp_path: Path) -> None:
    assert _check_errors(source, tmp_path) == []


def test_check_refuses_the_failing_law_loading_refuses(tmp_path: Path) -> None:
    assert _check_errors(BROKEN_TOGGLE, tmp_path) == [
        (
            "signature-mismatch",
            "module main.Xor does not satisfy the laws of signature main.Toggle: "
            "model 'main.Xor' of 'main.Toggle' violates the law 'involutive' at "
            "b = true, x = Zero: the left side is One and the right side is Zero",
        )
    ]


_TESTED = """
define go() : Two !{} =
    Xor.plus(Zero, One)

test "runs" =
    expect go() == One
"""


def test_qvr_test_runs_the_tests_of_a_lawful_module(tmp_path: Path) -> None:
    path = tmp_path / "main.qvr"
    path.write_text(MONOID + XOR + _TESTED)
    report = run_module(path, roots=(tmp_path,))
    assert not report.error
    assert [(result.name, result.status) for result in report.results] == [
        ("runs", "passed")
    ]


def test_qvr_test_refuses_the_failing_law_loading_refuses(tmp_path: Path) -> None:
    broken = XOR.replace(
        "export define unit() : Two !{} =\n        return Zero",
        "export define unit() : Two !{} =\n        return One",
    )
    path = tmp_path / "main.qvr"
    path.write_text(MONOID + broken + _TESTED)
    report = run_module(path, roots=(tmp_path,))
    assert report.results == ()
    assert report.error
    assert "signature-mismatch" in report.error
    assert "violates the law 'left_unit' at x = Zero" in report.error
