"""A module that matches a signature with laws is checked as a model of them.

A signature's ``equations`` are a theory over its families, the other types
its computations take and return, and its computations, those of its
nested modules included. Each law whose carriers are closed finite types
is checked at every assignment, and a failing law is refused with the law,
the assignment, and both sides' values. Any other law, over an infinite
carrier, a sort that stands for more than one type, or a computation
generic in static binders, is tested at the module: typed there, its free
``Nat`` binders instantiated at small sizes, and both sides evaluated in
exact numbers at generated values. A failing tested law is refused with the
instantiation, the shrunk assignment and both sides; a law that can be
neither checked nor tested is refused with the reason and the remedy, a
`property` test. ``qvr check``, ``qvr test`` and `check_signature_laws`
reach the same decision as loading.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.cli.check import check_file
from quivers.dsl import check_signature_laws, loads
from quivers.dsl.modules import interpret_source
from quivers.dsl.modules import ModuleError
from quivers.qiec.canonical import tensor_type
from quivers.qiec.numbers import NumberDomain
from quivers.qiec.types import BOOL, INT, NAT, IndexLiteral, product_type
from quivers.testing import check_module, load_program, run_module
from quivers.testing.generators import generator_for
from quivers.testing.terms import RunSettings, TermEvaluator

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
    assert [(r.instance, r.law) for r in reports] == [
        ("main.Xor", "left_unit"),
        ("main.Xor", "right_unit"),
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


SUM = (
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


TOGGLE = """\
signature Toggle
    family T : Type
    define flip(x : T, b : Bool) : T !{}
    equations
        involutive : flip(flip(x, b), b) = x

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
"""

SHIFT = """\
signature Shift
    define f(x : Real) : Real !{}
    equations
        fixed : f(x) = x

module Off : Shift
    export define f(x : Real) : Real !{} =
        return x + 1.0
"""

MIX = """\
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

FALSE_NESTED = NESTED.replace(
    "let zero = for k : Fin Input, i : Fin State, j : Fin State. 0.0",
    "let zero = for k : Fin Input, i : Fin State, j : Fin State. 1.0",
)

SUM_ONE = SUM.replace(
    "export define unit() : Int !{} =\n        return 0",
    "export define unit() : Int !{} =\n        return 1",
)

TWO_TYPES = """\
signature Mix
    define f(x : Real, v : Real) : Real !{}
    define g(x : Real, v : Real[Fin 2]) : Real !{}
    equations
        same : f(x, v) = g(x, v)

module Keep : Mix
    export define f(x : Real, v : Real) : Real !{} =
        return x
    export define g(x : Real, v : Real[Fin 2]) : Real !{} =
        return x
"""

TYPE_BINDER = """\
signature Ident
    define ident[A : Type](x : A) : A !{}
    equations
        fixed : ident(x) = x

module Same : Ident
    export define ident[A : Type](x : A) : A !{} =
        return x
"""

ILL_TYPED = """\
signature Grow
    define grow(x : Real[Fin 2]) : Real[Fin 3] !{}
    equations
        fixed : grow(x) = x

module Pad : Grow
    export define grow(x : Real[Fin 2]) : Real[Fin 3] !{} =
        return [x[0], x[1], 0.0]
"""

FUNCTION_ARGUMENT = """\
signature Apply
    define apply(f : Real -> Real !{}, x : Real) : Real !{}
    equations
        fixed : apply(f, x) = apply(f, x)

module Run : Apply
    export define apply(f : Real -> Real !{}, x : Real) : Real !{} =
        f(x)
"""

INEXACT = """\
signature Grow
    define grow(x : Real) : Real !{}
    equations
        fixed : grow(x) = grow(x)

module Exp : Grow
    export define grow(x : Real) : Real !{} =
        return exp(x)
"""

EFFECTFUL = """\
instance random : Random

signature Noisy
    define bump(x : Real) : Real !{random}
    equations
        fixed : bump(x) = bump(x)

module Bump : Noisy
    export define bump(x : Real) : Real !{random} =
        let y <- perform random.sample[Real](site("y"), Normal(loc=x, scale=1.0))
        return y
"""

PARTIAL = """\
signature Inv
    define inv(x : Real) : Real !{}
    equations
        involutive : inv(inv(x)) = x

module Div : Inv
    export define inv(x : Real) : Real !{} =
        return 1.0 / x
"""

_SIZES = tuple(
    f"State={state}, Input={input_}" for state in (1, 2, 3) for input_ in (1, 2, 3)
)

TESTED = [
    pytest.param(SUM, ["left_unit", "right_unit"], 100, (), id="integer-carrier"),
    pytest.param(MIX, ["swap"], 100, (), id="sort-standing-for-two-types"),
    pytest.param(FIXED_SIZE, ["restricted_rate"], 100, (), id="fixed-size-tensors"),
    pytest.param(INDEXED, ["restricted_rate"], 99, _SIZES, id="static-binders"),
    pytest.param(NESTED, ["restricted_rate"], 99, _SIZES, id="true-nesting-law"),
]
"""True laws the check cannot decide, tested at the module: the source, its
laws, the assignments each is evaluated at, and the instantiations."""

FALSE = [
    pytest.param(
        SUM_ONE,
        "module main.Sum does not satisfy the laws of signature main.Monoid: law "
        "'left_unit' fails at x = 0 (seed 0): the left side is 1 and the right side "
        "is 0",
        id="integer-carrier",
    ),
    pytest.param(
        SHIFT,
        "module main.Off does not satisfy the laws of signature main.Shift: law "
        "'fixed' fails at x = 0 (seed 0): the left side is 1 and the right side is 0",
        id="false-law-over-reals",
    ),
    pytest.param(
        FALSE_NESTED,
        "module main.LinearInBilinear does not satisfy the laws of signature "
        "main.Nesting: law 'restricted_rate' fails at State=1, Input=1; p = {drive "
        "= ((0)), dynamics = ((0))}, x = (1), u = (1) (seed 0): the left side is (1) "
        "and the right side is (0)",
        id="false-nesting-law",
    ),
    pytest.param(
        PARTIAL,
        "module main.Div does not satisfy the laws of signature main.Inv: law "
        "'involutive' fails at x = 0 (seed 0): the left side fails: computation "
        "'main.Div:inv' failed: primitive 'div_real' failed: div_real divides by zero",
        id="side-undefined-at-a-value",
    ),
]
"""False laws the check cannot decide, refused with a shrunk counterexample."""

UNVERIFIABLE = [
    pytest.param(
        TWO_TYPES,
        "same",
        "main.Mix",
        "main.Keep",
        "it is not well typed at the instance: its variable 'v' stands for both "
        "Real and Real[Fin 2]",
        id="variable-of-two-types",
    ),
    pytest.param(
        TYPE_BINDER,
        "fixed",
        "main.Ident",
        "main.Same",
        "it applies 'ident', whose static binder A the law's types leave open, and "
        "which is not a natural number, so no size instantiates it",
        id="open-type-binder",
    ),
    pytest.param(
        ILL_TYPED,
        "fixed",
        "main.Grow",
        "main.Pad",
        "it is not well typed at the instance: its left side has type Real[Fin 3] "
        "and its right side Real[Fin 2]",
        id="sides-of-two-types",
    ),
    pytest.param(
        FUNCTION_ARGUMENT,
        "fixed",
        "main.Apply",
        "main.Run",
        "its variable 'f' has type Real -> Real, whose values are not generated (no "
        "values are generated for the type Real -> Real)",
        id="function-variable",
    ),
    pytest.param(
        INEXACT,
        "fixed",
        "main.Grow",
        "main.Exp",
        "its left side has no exact value: computation 'main.Exp:grow' failed: "
        "primitive 'exp' failed: exact rational arithmetic refuses 'exp': the "
        "rational numbers are not closed under it",
        id="no-exact-value",
    ),
    pytest.param(
        EFFECTFUL,
        "fixed",
        "main.Noisy",
        "main.Bump",
        "it applies 'bump', which performs effects, and a law relates pure "
        "computations",
        id="effectful-operation",
    ),
]
"""Laws that can be neither checked nor tested, with the reason."""


def _unverifiable(law: str, signature: str, instance: str, reason: str) -> str:
    """The refusal of a law the check cannot establish.

    Parameters
    ----------
    law : str
        The law.
    signature : str
        Its signature.
    instance : str
        The matching module.
    reason : str
        Why it can be neither checked nor tested.

    Returns
    -------
    str
        The diagnostic's message.
    """
    return (
        f"law {law!r} of signature {signature} cannot be checked in module "
        f"{instance}: {reason}. A law is checked at every assignment of carriers "
        "whose values can be listed, and tested at generated values otherwise; "
        "state this one as a `property` over the module's computations, which "
        "`qvr test` runs at the values and numbers it declares"
    )


def _reports(source: str) -> list[str]:
    """Load a source and report each of its laws.

    Parameters
    ----------
    source : str
        The module.

    Returns
    -------
    list[str]
        Each checked law's name, in report order.
    """
    program = loads(source)
    assert program.qiec is not None
    return [
        report.law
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
    assert _reports(TOGGLE) == ["involutive"]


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


@pytest.mark.parametrize(
    ("source", "law", "signature", "instance", "reason"), UNVERIFIABLE
)
def test_a_law_the_check_cannot_establish_is_refused_where_it_is_owed(
    source: str, law: str, signature: str, instance: str, reason: str
) -> None:
    with pytest.raises(ModuleError) as caught:
        loads(source)
    assert caught.value.code == "signature-mismatch"
    assert caught.value.diagnostic.message == _unverifiable(
        law, signature, instance, reason
    )
    assert caught.value.diagnostic.location.line > 0


@pytest.mark.parametrize(
    ("source", "law", "signature", "instance", "reason"), UNVERIFIABLE
)
def test_check_signature_laws_refuses_what_loading_refuses(
    source: str, law: str, signature: str, instance: str, reason: str, tmp_path: Path
) -> None:
    path = tmp_path / "main.qvr"
    path.write_text(source)
    flat = load_program(path, roots=(tmp_path,))
    checked = check_module(flat.module, str(path))
    with pytest.raises(ModuleError) as caught:
        check_signature_laws(flat, checked.checked)
    assert caught.value.diagnostic.message == _unverifiable(
        law, signature, instance, reason
    )


@pytest.mark.parametrize(
    ("source", "law", "signature", "instance", "reason"), UNVERIFIABLE
)
def test_check_refuses_what_loading_refuses(
    source: str, law: str, signature: str, instance: str, reason: str, tmp_path: Path
) -> None:
    assert _check_errors(source, tmp_path) == [
        ("signature-mismatch", _unverifiable(law, signature, instance, reason))
    ]


def test_check_accepts_a_module_whose_finite_laws_hold(tmp_path: Path) -> None:
    assert _check_errors(MONOID + XOR, tmp_path) == []
    assert _check_errors(TOGGLE, tmp_path) == []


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


_NESTING_PROPERTY = """
define widen[State : Nat, Input : Nat](p : Linear.Coupling[State, Input]) : Bilinear.Coupling[State, Input] !{} =
    let zero = for k : Fin Input, i : Fin State, j : Fin State. 0.0
    return {dynamics = p.dynamics, drive = p.drive, input_changes = zero}

define nested(z0 : Int, u : Int, a : Int, c : Int) : Bool !{} =
    let p : Linear.Coupling[1, 1] = {dynamics = [[real(a)]], drive = [[real(c)]]}
    let q <- widen[1, 1](p)
    let x <- Linear.rate[1, 1](p, [real(z0)], [real(u)])
    let y <- Bilinear.rate[1, 1](q, [real(z0)], [real(u)])
    return x[0] == y[0]

property "the bilinear model restricts to the linear one" [numbers=float64, cases=20, seed=3, size=6] forall (z0 : Int, u : Int, a : Int, c : Int) =
    expect nested(z0, u, a, c)
"""


def test_qvr_test_reports_a_tested_nesting_law_and_runs_the_tests(
    tmp_path: Path,
) -> None:
    path = tmp_path / "main.qvr"
    path.write_text(NESTED + _NESTING_PROPERTY)
    report = run_module(path, roots=(tmp_path,))
    assert not report.error
    assert [(law.law, law.status, law.cases, law.seed) for law in report.laws] == [
        ("restricted_rate", "tested", 99, 0)
    ]
    assert report.laws[0].instantiations == _SIZES
    assert [(result.name, result.status) for result in report.results] == [
        ("the bilinear model restricts to the linear one", "passed")
    ]


def test_qvr_test_refuses_a_false_nesting_law_with_its_counterexample(
    tmp_path: Path,
) -> None:
    path = tmp_path / "main.qvr"
    path.write_text(FALSE_NESTED + _NESTING_PROPERTY)
    report = run_module(path, roots=(tmp_path,))
    assert report.results == ()
    assert "law 'restricted_rate' fails at State=1, Input=1; p = " in report.error


def test_the_nesting_law_stated_as_a_property_runs(tmp_path: Path) -> None:
    path = tmp_path / "main.qvr"
    path.write_text(STATE_EQUATION + _NESTING_PROPERTY)
    report = run_module(path, roots=(tmp_path,))
    assert not report.error
    assert [(result.name, result.status) for result in report.results] == [
        ("the bilinear model restricts to the linear one", "passed")
    ]


def test_the_property_fails_a_restriction_that_breaks_the_nesting(
    tmp_path: Path,
) -> None:
    path = tmp_path / "main.qvr"
    path.write_text(
        STATE_EQUATION
        + _NESTING_PROPERTY.replace("j : Fin State. 0.0", "j : Fin State. 1.0")
    )
    report = run_module(path, roots=(tmp_path,))
    assert not report.error
    assert [(result.name, result.status) for result in report.results] == [
        ("the bilinear model restricts to the linear one", "failed")
    ]


@pytest.mark.parametrize(("source", "laws", "cases", "instantiations"), TESTED)
def test_a_true_law_the_check_cannot_decide_is_tested_at_the_module(
    source: str, laws: list[str], cases: int, instantiations: tuple[str, ...]
) -> None:
    program = loads(source)
    assert program.qiec is not None
    reports = check_signature_laws(interpret_source(source), program.qiec)
    assert [report.law for report in reports] == laws
    for report in reports:
        assert report.status == "tested"
        assert report.cases == cases
        assert not report.exhaustive
        assert report.seed == 0
        assert report.instantiations == instantiations


def test_a_finite_law_is_reported_as_checked() -> None:
    program = loads(TOGGLE)
    assert program.qiec is not None
    (report,) = check_signature_laws(interpret_source(TOGGLE), program.qiec)
    assert (report.status, report.exhaustive, report.seed) == ("checked", True, None)


@pytest.mark.parametrize(("source", "message"), FALSE)
def test_a_false_law_the_check_cannot_decide_is_refused_with_a_counterexample(
    source: str, message: str
) -> None:
    with pytest.raises(ModuleError) as caught:
        loads(source)
    assert caught.value.code == "signature-mismatch"
    assert caught.value.diagnostic.message == message
    assert caught.value.diagnostic.location.line > 0


@pytest.mark.parametrize(("source", "message"), FALSE)
def test_check_and_qvr_test_refuse_the_false_law_loading_refuses(
    source: str, message: str, tmp_path: Path
) -> None:
    assert _check_errors(source, tmp_path) == [("signature-mismatch", message)]
    path = tmp_path / "main.qvr"
    path.write_text(source + _TESTED_FALSE)
    report = run_module(path, roots=(tmp_path,))
    assert report.results == ()
    assert message in report.error


_TESTED_FALSE = """
test "runs" =
    expect true
"""


def test_a_tested_law_reports_the_same_cases_at_every_load() -> None:
    reports = []
    for _ in range(2):
        program = loads(SUM)
        assert program.qiec is not None
        reports.append(check_signature_laws(interpret_source(SUM), program.qiec))
    assert reports[0] == reports[1]


UNIT_FAMILY = """\
signature Constant
    family Params : Type
    define value(p : Params) : Int !{}
    define same(p : Params) : Params !{}
    equations
        stable : value(same(p)) = value(p)
        fixed : same(p) = p

module One : Constant
    export family Params : Type = PARAMS
    export define value(p : Params) : Int !{} =
        return 1
    export define same(p : Params) : Params !{} =
        return p
"""


@pytest.mark.parametrize(
    "carrier",
    [
        "Unit",
        "Unit * Bool",
        "(Unit * Bool) * Unit",
        "Unit[Fin 2]",
        "Unit[Fin 2, Fin 2]",
        "(Bool * Unit)[Fin 2, Fin 1]",
        "{left : Unit, right : Bool * Unit}",
        "Option[Unit]",
        "Seq[Unit]",
        "Cell",
    ],
)
def test_a_law_ranges_over_a_carrier_with_unit_parts(carrier: str) -> None:
    """Every value drawn for a carrier is one the module's computations accept."""
    source = UNIT_FAMILY.replace("PARAMS", carrier)
    if carrier.startswith("Option"):
        source = source.replace(
            "module One",
            "family Option[A : Type] : Type\n"
            "    constructor None : Option[A]\n"
            "    constructor Some : A -> Option[A]\n\n"
            "module One",
        )
    if carrier == "Cell":
        source = source.replace(
            "module One",
            "family Cell : Type\n"
            "    constructor Full : Unit, Bool -> Cell\n\n"
            "module One",
        )
    if carrier.startswith("Seq"):
        source = source.replace(
            "module One",
            "family Seq[A : Type] : Type\n"
            "    constructor Nil : Seq[A]\n"
            "    constructor Cons : A, Seq[A] -> Seq[A]\n\n"
            "module One",
        )
    program = loads(source)
    assert program.qiec is not None
    reports = check_signature_laws(interpret_source(source), program.qiec)
    assert [report.law for report in reports] == ["stable", "fixed"]


def test_a_false_law_at_the_unit_value_is_refused() -> None:
    """The unit value is compared by the law, not only passed."""
    source = """\
signature Fixed
    family Params : Type
    define value(p : Params) : Int !{}
    define zero() : Int !{}
    equations
        nothing : value(p) = zero

module One : Fixed
    export family Params : Type = Unit
    export define value(p : Params) : Int !{} =
        return 1
    export define zero() : Int !{} =
        return 0
"""
    with pytest.raises(ModuleError, match=r"'nothing' fails at p = unit .*side is 1"):
        loads(source)


def test_a_property_ranges_over_and_returns_the_unit_value(tmp_path: Path) -> None:
    """A test passes the unit value to a computation and reads one back."""
    path = tmp_path / "unit.qvr"
    path.write_text(
        """\
define echo(p : Unit, b : Bool) : Unit * Bool !{} =
    return (p, b)

define same(p : Unit) : Unit !{} =
    return p

property "returned" forall (p : Unit, b : Bool) =
    expect same(p) == p
    expect echo(p, b) == (unit, b)

property "listed" forall (p : Unit in [unit]) =
    expect same(p) == unit
    expect p == unit
"""
    )
    report = run_module(path)
    assert report.error == ""
    assert [(r.status, r.message) for r in report.results] == [("passed", "")] * 2


def test_a_tensor_of_pairs_shrinks_entry_by_entry() -> None:
    """Shrinking keeps a tensor's shape when its entries are themselves tuples."""
    module = loads(MONOID + XOR).qiec
    assert module is not None
    evaluator = TermEvaluator(
        module, RunSettings(numbers=NumberDomain.exact(), fuel=1_000, seed=0)
    )
    pairs = tensor_type(
        product_type(INT, BOOL),
        tuple(IndexLiteral(value=2, sort=NAT) for _ in range(2)),
    )
    generator = generator_for(pairs, evaluator)
    zero = (0, False)
    candidates = list(generator.shrink((((1, False), zero), (zero, (0, True)))))
    assert ((zero, zero), (zero, (0, True))) in candidates
    assert (((1, False), zero), (zero, zero)) in candidates
    for rows in candidates:
        assert isinstance(rows, tuple)
        assert [len(row) for row in rows if isinstance(row, tuple)] == [2, 2]
