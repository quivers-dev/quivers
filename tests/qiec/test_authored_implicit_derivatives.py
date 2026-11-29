from fractions import Fraction as Q

import pytest

from quivers.dsl import Compiler, ParseError, QiecDiagnosticError, parse
from quivers.dsl.ast_nodes import QiecImplicitDerivativeDecl
from quivers.dsl.emit import module_to_source
from quivers.qiec import (
    ExactImplicitGradient,
    ImplicitRootError,
    JvpBoundaryError,
    JvpLimit,
    JvpUnsupported,
    dumps,
    exact_gradient,
    exact_implicit_gradient,
)
from quivers.transpile import transpile


_SOURCE = """
define solution(a : Real, b : Real) : Real !{} =
    return b / (1.0 - a)

define residual(z : Real, a : Real, b : Real) : Real !{} =
    return (1.0 - a) * z - b

define guarded(z : Real, a : Real, b : Real) : Real !{} =
    let unused = b / b
    return (1.0 - a) * z - b

define singular(z : Real, a : Real, b : Real) : Real !{} =
    let difference = (1.0 - a) * z - b
    return difference * difference

define boundary(z : Real, a : Real, b : Real) : Real !{} =
    if (1.0 - a) * z - b > 0.0 then
        return 2.0 * ((1.0 - a) * z - b)
    else
        return (1.0 - a) * z - b

define constant(a : Real, b : Real) : Real !{} =
    return 2.0
"""
_CLAIM = "effect_law checked_root [primal=solution, residual=residual]\n"
_POINT = (Q(1, 2), Q(1))


def _compiler(claim: str = _CLAIM) -> Compiler:
    return Compiler(
        parse(_SOURCE + claim), module_name="checked-root", file_path="root.qvr"
    )


@pytest.mark.parametrize(
    "point",
    (_POINT, (Q(3, 2), Q(-3)), (1 - Q(1, 2**64), Q(1)), (Q(0), Q(0))),
)
def test_binds_actual_primal_and_matches_independent_quotient_oracle(point):
    compiler = _compiler()
    module = compiler.qiec_module
    assert module is not None
    identities = {item.name: item.id for item in module.computations}
    a, b = point
    state_partial = 1 - a
    expected = ExactImplicitGradient(
        b / state_partial, (b / state_partial**2, 1 / state_partial), state_partial
    )
    result = compiler.authored_implicit_gradient("checked_root", point)
    assert result.solution == expected
    assert result.arguments == point
    assert (result.primal, result.residual) == (
        identities["solution"],
        identities["residual"],
    )
    assert result.identity.domain_polynomial == (((0, 0), Q(-1)), ((1, 0), Q(1)))
    assert not result.identity.difference_numerator
    assert result.identity.counterexample is None
    ordinary = exact_gradient(module, "solution", point)
    assert (ordinary.value, ordinary.gradient) == (expected.value, expected.gradient)


def test_rejects_a_pointwise_root_with_a_different_source_derivative():
    compiler = _compiler(_CLAIM.replace("primal=solution", "primal=constant"))
    module = compiler.qiec_module
    assert module is not None
    correct = _compiler().authored_implicit_gradient("checked_root", _POINT)
    ordinary = exact_gradient(module, "constant", _POINT)
    assert ordinary.value == correct.solution.value == 2
    assert exact_implicit_gradient(module, "residual", ordinary.value, _POINT) == (
        correct.solution
    )
    assert ordinary.gradient == (0, 0) != correct.solution.gradient
    with pytest.raises(ImplicitRootError, match=r"false at \(0, 0\).*equals 2"):
        compiler.authored_implicit_gradient("checked_root", _POINT)


def test_strict_guards_and_regular_residual_are_independent_requirements():
    compiler = _compiler(_CLAIM.replace("residual=residual", "residual=guarded"))
    proof = compiler.authored_implicit_gradient("checked_root", _POINT)
    assert proof.identity.domain_polynomial == (((0, 1), Q(-1)), ((1, 1), Q(1)))
    with pytest.raises(JvpUnsupported, match="division by zero"):
        compiler.authored_implicit_gradient("checked_root", (0, 0))
    with pytest.raises(JvpUnsupported, match="division by zero"):
        _compiler().authored_implicit_gradient("checked_root", (1, 1))

    singular = _compiler(_CLAIM.replace("residual=residual", "residual=singular"))
    with pytest.raises(ImplicitRootError, match="state derivative is zero"):
        singular.authored_implicit_gradient("checked_root", _POINT)

    boundary = _compiler(_CLAIM.replace("residual=residual", "residual=boundary"))
    with pytest.raises(JvpBoundaryError, match="equality"):
        boundary.authored_implicit_gradient("checked_root", _POINT)


def test_resolution_and_source_round_trip_preserve_wire_and_target_emission():
    parsed = parse(_SOURCE + _CLAIM)
    assert isinstance(parsed.statements[-1], QiecImplicitDerivativeDecl)
    serialized_source = module_to_source(parsed)
    assert _CLAIM.strip() in serialized_source
    round_trip = Compiler(
        parse(serialized_source), module_name="checked-root", file_path="root.qvr"
    )
    compiler = _compiler()
    plain = _compiler("")
    assert compiler.qiec_module is not None and plain.qiec_module is not None
    assert dumps(compiler.qiec_module) == dumps(plain.qiec_module)
    assert transpile(parsed, target="pyro") == transpile(parse(_SOURCE), target="pyro")
    assert round_trip.authored_implicit_gradient("checked_root", _POINT) == (
        compiler.authored_implicit_gradient("checked_root", _POINT)
    )


def test_rechecks_changed_source_bodies_with_the_same_nominal_names():
    compiler = _compiler()
    original = compiler.authored_implicit_gradient("checked_root", _POINT)
    changed_source = _SOURCE.replace(
        "return b / (1.0 - a)",
        "return b / (1.0 - a) + (b - 1.0) * (b - 1.0)",
    )
    changed = Compiler(
        parse(changed_source + _CLAIM), module_name="checked-root", file_path="root.qvr"
    )
    assert changed.qiec_module is not None
    primal = next(n for n in changed.qiec_module.computations if n.name == "solution")
    assert primal.id == original.primal
    at_point = exact_gradient(changed.qiec_module, "solution", _POINT)
    assert (at_point.value, at_point.gradient) == (
        original.solution.value,
        original.solution.gradient,
    )
    with pytest.raises(ImplicitRootError, match="implicit root identity is false"):
        changed.authored_implicit_gradient("checked_root", _POINT)


@pytest.mark.parametrize(
    ("claim", "diagnostic"),
    (
        ("[residual=residual]", "needs only primal and residual"),
        ("[primal=solution, residual=residual, jvp=solution]", "needs only primal"),
        ('[primal=solution, residual="residual"]', "identifier"),
        ("[primal=solution, residual=residual, residual=singular]", "duplicate"),
    ),
)
def test_malformed_implicit_claims_are_source_errors(claim, diagnostic):
    with pytest.raises(ParseError, match=diagnostic):
        parse(_SOURCE + f"effect_law checked_root {claim}\n")


@pytest.mark.parametrize(
    ("claim", "diagnostic"),
    (
        (_CLAIM.replace("primal=solution", "primal=missing"), "unknown primal"),
        (_CLAIM.replace("residual=residual", "residual=missing"), "unknown residual"),
        (_CLAIM.replace("residual=residual", "residual=constant"), "needs the root"),
        (_CLAIM * 2, "already declared"),
    ),
)
def test_unowned_or_incorrectly_typed_claims_refuse_during_lowering(claim, diagnostic):
    compiler = _compiler(claim)
    with pytest.raises(QiecDiagnosticError, match=diagnostic) as caught:
        _ = compiler.qiec_module
    assert caught.value.code == "qiec-effect-implicit-derivative"
    assert caught.value.file == "root.qvr" and caught.value.line > 0
    with pytest.raises(QiecDiagnosticError, match=diagnostic):
        transpile(parse(_SOURCE + claim), target="pyro")


def test_arithmetic_and_evaluation_budgets_and_missing_claim_refuse():
    compiler = _compiler()
    with pytest.raises(JvpLimit, match="work"):
        compiler.authored_implicit_gradient("checked_root", _POINT, max_work=1)
    with pytest.raises(JvpLimit, match="budget of 1 steps"):
        compiler.authored_implicit_gradient("checked_root", _POINT, fuel=1)
    with pytest.raises(ValueError, match="unknown authored implicit derivative"):
        compiler.authored_implicit_gradient("missing", _POINT)
    with pytest.raises(ValueError, match="arity"):
        compiler.authored_implicit_gradient("checked_root", (1,))
