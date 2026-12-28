"""The laws of a signature relate value expressions.

A law's sides are read and evaluated as the sides of an ``expect`` are, at
every assignment of the law's variables that its guard admits, and up to
its tolerance where it states one. A bare name that is a declaration in
scope is that declaration and never a variable, and a computation is
applied by a call. A law with a guard or a tolerance is another judgment
than the equality of its sides, so it never stands for one: not as an
equation of the signature's theory, and not where a module known by its
signature alone owes the equality.
"""

from __future__ import annotations

import pytest

from quivers.dsl import check_signature_laws, loads
from quivers.dsl.emit import module_to_source
from quivers.dsl.loading import LawReport
from quivers.dsl.modules import ModuleError, interpret_source
from quivers.dsl.modules.signature_laws import (
    LawName,
    SignatureLawText,
    implies,
    theory_equation,
)
from quivers.dsl.ast_nodes import LawDecl, SignatureDecl
from quivers.dsl.parser import parse

CLOCK = """\
signature Clock
    family Time : Type
    define before(s : Time, t : Time) : Bool !{{}}
    define start() : Time !{{}}
    define later(t : Time, by : Real) : Time !{{}}
    define seconds(t : Time) : Real !{{}}
    equations
        law : {law}

module Seconds : Clock
    export family Time : Type = Real
    export define before(s : Real, t : Real) : Bool !{{}} =
        return s <= t
    export define start() : Real !{{}} =
        return 0.0
    export define later(t : Real, by : Real) : Real !{{}} =
        return t + by
    export define seconds(t : Real) : Real !{{}} =
        return t
"""


def _reports(source: str) -> tuple[LawReport, ...]:
    program = loads(source)
    assert program.qiec is not None
    return check_signature_laws(interpret_source(source), program.qiec)


def _refusal(source: str) -> str:
    with pytest.raises(ModuleError) as caught:
        loads(source)
    assert caught.value.code == "signature-mismatch"
    return caught.value.diagnostic.message


@pytest.mark.parametrize(
    "law",
    [
        "before(t, t) = true",
        "seconds(later(t, 2.0)) = seconds(t) + 2.0",
        "seconds(later(by = x, t = t)) - x = seconds(t)",
        "sum([seconds(s), seconds(t)]) = seconds(t) + seconds(s)",
        "before(s, t) || before(t, s) = true",
        "not before(s, t) = select(before(s, t), false, true)",
        "select(before(s, t), true, false) = before(s, t)",
        "seconds(t) = seconds(t) when seconds(t) > 0.0",
        "before(r, t) = true when before(r, s) && before(s, t)",
        "1.0 / seconds(t) * seconds(t) = 1.0 when seconds(t) != 0.0",
        "seconds(later(t, x)) = x + seconds(t) within 0.0",
        "exp(seconds(t)) * exp(-seconds(t)) = 1.0 within 1.0e-9",
    ],
)
def test_a_law_over_value_expressions_is_tested_at_the_module(law: str) -> None:
    (report,) = _reports(CLOCK.format(law=law))
    assert (report.status, report.cases, report.exhaustive) == ("tested", 100, False)


def test_a_law_without_variables_is_decided_by_its_one_assignment() -> None:
    (report,) = _reports(CLOCK.format(law="seconds(start()) + 1.0 = 1.0"))
    assert (report.status, report.cases) == ("checked", 0)


@pytest.mark.parametrize(
    ("law", "found"),
    [
        (
            "seconds(later(t, 2.0)) = seconds(t) + 3.0",
            "fails at t = 0 (seed 0): the left side is 2 and the right side is 3",
        ),
        (
            "seconds(t) = 0.0 when seconds(t) > 3.0",
            "fails at t = 4 (seed 0): the left side is 4 and the right side is 0",
        ),
        (
            "seconds(start()) = 1.0",
            "fails (seed 0): the left side is 0 and the right side is 1",
        ),
        (
            "seconds(later(t, 0.5)) = seconds(t) within 0.25",
            "fails at t = 0 (seed 0): the left side is 0.5 and the right side is 0.0, "
            "which differ by more than 1/4",
        ),
    ],
)
def test_a_false_law_names_its_assignment_and_both_values(law: str, found: str) -> None:
    assert f"law 'law' {found}" in _refusal(CLOCK.format(law=law))


@pytest.mark.parametrize(
    ("law", "reason"),
    [
        (
            "seconds(t) = seconds(t) when seconds(t) > 1.0e30",
            "its guard admits none of the 1000 assignments drawn, so nothing was "
            "tested",
        ),
        (
            "seconds(t) = seconds(t) when seconds(t)",
            "its guard is 0, and a guard is a truth value",
        ),
        (
            "seconds(t) = seconds(t) within -1.0",
            "its tolerance is -1, and a tolerance is a number that is not below zero",
        ),
        (
            "seconds(t) = seconds(t) within true",
            "its tolerance is true, and a tolerance is a number",
        ),
        (
            "exp(seconds(t)) = exp(seconds(t))",
            "A law over such a function holds up to a tolerance, which the law states "
            "after its sides, as in `within 1.0e-9`",
        ),
        (
            "x + 1.0 = 1.0 + x",
            "its variable 'x' is no argument of any operation, so it has no type at "
            "the instance",
        ),
        (
            "seconds(t, t) = 1.0",
            "it applies 'seconds' to 2 arguments, and it takes 1 (t)",
        ),
        (
            "seconds(true) = 1.0",
            "its application of 'seconds' takes Real for 't', given Bool",
        ),
        (
            "before(t, t) = 1",
            "its term `1` has type Int where Bool is required",
        ),
    ],
)
def test_a_law_that_cannot_be_tested_is_refused_with_the_reason(
    law: str, reason: str
) -> None:
    message = _refusal(CLOCK.format(law=law))
    assert (
        "law 'law' of signature Clock cannot be checked in module Seconds: " in message
    )
    assert reason in message


ANCHORED = """\
signature Anchored
    family Parameters : Type
    define valid(p : Parameters) : Bool !{}
    define low(p : Parameters) : Real !{}
    define integral(p : Parameters, lag : Real) : Real !{}
    equations
        anchored : integral(p, low(p)) = 0.0 when valid(p) within 1.0e-9

module Gamma : Anchored
    export family Parameters : Type = {shape : Real, scale : Real}
    export define valid(p : Parameters) : Bool !{} =
        return p.scale > 0.0 && p.shape > 0.0
    export define low(p : Parameters) : Real !{} =
        return 0.0
    export define integral(p : Parameters, lag : Real) : Real !{} =
        return gammainc(p.shape, max(0.0, lag / p.scale))
"""

AT_REST = """\
signature AtRest
    family Parameters : Type
    define valid(p : Parameters) : Bool !{}
    define rest_rate(p : Parameters) : Real !{}
    equations
        stationary : rest_rate(p) = 0.0 when valid(p) within 1.0e-9

module Outflow : AtRest
    export family Parameters : Type = {transit : Real, stiffness : Real}
    export define valid(p : Parameters) : Bool !{} =
        return p.transit > 0.0 && p.stiffness > 0.0
    export define rest_rate(p : Parameters) : Real !{} =
        let outflow = exp(log(1.0) / p.stiffness)
        return (1.0 - outflow) / p.transit
"""


@pytest.mark.parametrize("source", [ANCHORED, AT_REST], ids=["anchor", "rest"])
def test_a_law_of_a_record_is_tested_at_its_valid_values(source: str) -> None:
    """Both laws hold for positive parameters and divide by one that may be zero."""
    (report,) = _reports(source)
    assert report.status == "tested"
    assert report.cases > 0


@pytest.mark.parametrize(
    ("source", "old", "new", "fragment"),
    [
        (ANCHORED, " when valid(p)", "", "divides by zero"),
        (AT_REST, " when valid(p)", "", "divides by zero"),
        (ANCHORED, "return p.scale > 0.0 && p.shape > 0.0", "return true", "zero"),
        (ANCHORED, " within 1.0e-9", "", "within"),
        (AT_REST, " within 1.0e-9", "", "within"),
        (ANCHORED, "max(0.0, lag / p.scale)", "1.0 + lag / p.scale", "anchored"),
        (AT_REST, "log(1.0)", "log(2.0)", "stationary"),
    ],
)
def test_a_law_of_a_record_is_refused_without_its_guard_or_tolerance(
    source: str, old: str, new: str, fragment: str
) -> None:
    """Dropping the guard reaches an invalid value, dropping the tolerance asks
    for exact arithmetic, and a wrong implementation fails at a valid value."""
    assert old in source
    assert fragment in _refusal(source.replace(old, new))


LOGIC = """\
signature Logic
    family V : Type
    define leq(a : V, b : V) : Bool !{{}}
    define meet(a : V, b : V) : V !{{}}
    equations
        law : {law}

module Classical : Logic
    export family V : Type = Bool
    export define leq(a : Bool, b : Bool) : Bool !{{}} =
        return not a || b
    export define meet(a : Bool, b : Bool) : Bool !{{}} =
        return {meet}
"""


def test_a_guarded_law_over_a_finite_carrier_is_checked_at_every_assignment() -> None:
    law = "leq(c, meet(a, b)) = true when leq(c, a) && leq(c, b)"
    (report,) = _reports(LOGIC.format(law=law, meet="a && b"))
    assert (report.status, report.exhaustive) == ("checked", True)
    assert "fails at c = true, a = true, b = true" in _refusal(
        LOGIC.format(law=law, meet="a && not b")
    )


def test_a_finite_law_whose_guard_never_holds_is_vacuous() -> None:
    law = "meet(a, a) = a when leq(a, a) && not leq(a, a)"
    (report,) = _reports(LOGIC.format(law=law, meet="false"))
    assert (report.status, report.cases) == ("checked", 0)


def test_a_tolerant_law_is_never_reported_as_decided() -> None:
    law = "meet(a, a) = a within 0.0"
    (report,) = _reports(LOGIC.format(law=law, meet="a && b"))
    assert (report.status, report.exhaustive, report.within) == ("tested", True, "0.0")


BARE = """\
family Bit : Type
    constructor On : Bit

define outer() : Int !{{}} =
    return 3

signature Scalar
    family S : Type
    define one() : S !{{}}

signature Pointed
    module Scalars : Scalar
    family M : Type
    define unit() : M !{{}}
    define zero() : M !{{}}
    define plus(a : M, b : M) : M !{{}}
    equations
        law : {law}
"""


@pytest.mark.parametrize(
    ("law", "column", "name", "call"),
    [
        ("plus(zero, x) = x", 19, "zero", "zero()"),
        ("plus(x, plus(x, zero)) = x", 30, "zero", "zero()"),
        ("x = zero", 18, "zero", "zero()"),
        ("plus(x, x) = x when x == zero", 39, "zero", "zero()"),
        ("plus(x, x) = x within zero", 36, "zero", "zero()"),
        ("plus(unit, x) = x", 19, "unit", "unit()"),
        ("plus(Scalars.one, x) = x", 19, "Scalars.one", "Scalars.one()"),
        ("plus(plus, x) = x", 19, "plus", "plus(..., ...)"),
        ("plus(outer, x) = x", 19, "outer", "outer()"),
    ],
)
def test_a_bare_computation_is_no_variable_of_a_law(
    law: str, column: int, name: str, call: str
) -> None:
    with pytest.raises(ModuleError) as caught:
        loads(BARE.format(law=law))
    diagnostic = caught.value.diagnostic
    assert caught.value.code == "signature-item"
    assert (diagnostic.location.line, diagnostic.location.column) == (18, column)
    assert diagnostic.message == (
        f"law 'law' writes {name!r} as a value, and {name!r} is a computation in "
        f"scope, so it is no variable of the law; call it, `{call}`, or give the "
        "variable another name"
    )


@pytest.mark.parametrize(
    ("law", "name", "kind"),
    [
        ("plus(M, M) = M", "M", "family"),
        ("plus(Scalar, x) = x", "Scalar", "signature"),
    ],
)
def test_a_law_reads_no_value_from_a_declaration_without_one(
    law: str, name: str, kind: str
) -> None:
    with pytest.raises(ModuleError) as caught:
        loads(BARE.format(law=law))
    assert caught.value.code == "signature-item"
    assert f"a law reads {name!r} as a value, and it names a {kind}" in str(
        caught.value
    )


MAPPED = """\
signature Mapped
    family M : Type
    define twice(f : M -> M !{}, a : M) : M !{}
    define step(a : M) : M !{}
    equations
        law : twice(step, a) = step(step(a))

module Counts : Mapped
    export family M : Type = Int
    export define twice(f : Int -> Int !{}, a : Int) : Int !{} =
        let b <- f(a)
        f(b)
    export define step(a : Int) : Int !{} =
        return a + 1
"""


def test_a_computation_is_passed_where_a_parameter_is_a_function() -> None:
    (report,) = _reports(MAPPED)
    assert (report.status, report.cases) == ("tested", 100)
    assert "law 'law' fails at a = " in _refusal(
        MAPPED.replace("        f(b)\n", "        return b\n")
    )


OWING = """\
signature Exact
    family K : Type
    define f(x : K) : Real !{{}}
    equations
        same : {owed}

signature Stated
    family K : Type
    define f(x : K) : Real !{{}}
    equations
        same : {stated}

define use(module A : Exact, x : A.K) : Real !{{}} =
    A.f(x)

define pass(module B : Stated, x : B.K) : Real !{{}} =
    use(B, x)

module One : Stated
    export family K : Type = Real
    export define f(x : Real) : Real !{{}} =
        return 1.0

define run() : Real !{{}} =
    pass(One, 2.0)
"""


@pytest.mark.parametrize(
    ("owed", "stated"),
    [
        ("f(x) = 1.0", "f(x) = 1.0 within 0.5"),
        ("f(x) = f(y)", "f(x) = f(y) within 0.5"),
        ("f(x) = f(y)", "f(x) = f(y) when f(x) == f(y)"),
        ("f(x) = 1.0 within 0.25", "f(x) = 1.0 within 0.5"),
        ("f(x) = 1.0 within f(x)", "f(x) = 1.0"),
        ("f(x) = 1.0 within -1.0", "f(x) = 1.0"),
        ("f(x) = 1.0 within 0.5", "f(x) = 2.0"),
        ("f(x) = 1.0 within 0.5", "f(x) = 1.0 when f(x) > 0.0"),
        ("f(x) = f(y) when f(x) > 0.0", "f(x) = f(y) when f(x) > 1.0"),
    ],
)
def test_a_weaker_law_never_carries_the_law_owed(owed: str, stated: str) -> None:
    message = _refusal(OWING.format(owed=owed, stated=stated))
    assert "it owes the law 'same' of Exact" in message
    assert "whose laws neither state nor imply it" in message


@pytest.mark.parametrize(
    ("owed", "stated"),
    [
        ("f(x) = 1.0 within 0.5", "1.0 = f(y) within 0.5"),
        ("f(x) = f(y) when f(x) > 0.0", "f(b) = f(a) when f(b) > 0.0"),
        ("f(x) = f(y) when f(x) > 0.0", "f(b) = f(a) when f(a) > 0.0"),
        ("f(x) = 1.0 within f(x)", "f(y) = 1.0 within f(y)"),
        ("f(x) = 1.0 within 0.5", "f(y) = 1.0"),
        ("f(x) = 1.0 within 0.0", "1.0 = f(y)"),
        ("f(x) = 1.0 within 0.5", "f(x) = 1.0 within 0.25"),
        ("f(x) = f(y) when f(x) > 0.0", "f(x) = f(y)"),
        ("f(x) = 1.0 when f(x) > 0.0 within 0.5", "f(x) = 1.0"),
    ],
)
def test_a_law_at_least_as_strong_carries_the_law_owed(owed: str, stated: str) -> None:
    loads(OWING.format(owed=owed, stated=stated))


def _law(text: str) -> SignatureLawText:
    module = parse(CLOCK.format(law=text).split("\nmodule")[0])
    signature = module.statements[0]
    assert isinstance(signature, SignatureDecl)
    return SignatureLawText(
        law=signature.equations[0],
        names=(
            LawName(name="seconds", value="seconds", role="computation"),
            LawName(name="later", value="later", role="computation"),
        ),
    )


@pytest.mark.parametrize(
    "suffix", [" within 1.0e-9", " within 0.0", " when seconds(t) > 0.0"]
)
def test_only_an_equality_is_an_equation_of_a_theory(suffix: str) -> None:
    exact = "seconds(later(t, x)) = seconds(t)"
    operations = ("seconds", "later")
    assert theory_equation(_law(exact), operations) is not None
    assert theory_equation(_law(exact + suffix), operations) is None
    assert implies(_law(exact), _law(exact + suffix))
    assert not implies(_law(exact + suffix), _law(exact))


@pytest.mark.parametrize(
    "text",
    [
        "seconds(t) = 2.0 * (seconds(t) - 1.0) + 2.0 - seconds(t)",
        "before(r, t) = true when before(r, s) && before(s, t)",
        "seconds(t) = 1.0 when seconds(t) > 0.0 within 0.001 * seconds(t)",
        "seconds(later(t = s, by = 1.0)) = 0.0 within 10.0",
    ],
)
def test_a_law_is_written_back_as_it_reads(text: str) -> None:
    module = parse(CLOCK.format(law=text).split("\nmodule")[0])
    again = parse(module_to_source(module))
    first, second = module.statements[0], again.statements[0]
    assert isinstance(first, SignatureDecl) and isinstance(second, SignatureDecl)
    law, reread = first.equations[0], second.equations[0]
    assert isinstance(law, LawDecl)
    assert module_to_source(again) == module_to_source(module)
    assert (law.guard is None, law.tolerance is None) == (
        reread.guard is None,
        reread.tolerance is None,
    )
