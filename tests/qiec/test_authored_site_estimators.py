"""Check source-only estimator assignments against actual nominal QIEC draws."""

from fractions import Fraction
from random import Random

import pytest

from quivers.dsl import Compiler, ParseError, parse
from quivers.dsl.ast_nodes import QiecSiteEstimatorDecl
from quivers.dsl.emit import module_to_source
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec import (
    ExactJvp,
    JvpUnsupported,
    SiteEstimator,
    check_rational_derivative_rule,
    dumps,
    loads,
    plan_bernoulli_gradient,
    plan_mixed_site_gradient,
)
from quivers.transpile import _entry, transpile

_SOURCE = """\
instance random : Random

define objective(p : Real, m : Real, s : Real) : Real !{random} =
    let x <- perform random.sample[Real](site("noise"), Normal(loc=m, scale=s))
    let bit <- perform random.sample[Bool](site("coin"), Bernoulli(probs=p))
    if bit then
        return p + x
    else
        return p
"""
_PROGRAM = """\
object Obs : FinSet 4

program public_model : Obs -> Obs
    let x <- sample Normal(loc=0.0, scale=1.0)
    return x

export public_model
"""
_TWIN = """\
define sibling(p : Real) : Real !{random} =
    let bit <- perform random.sample[Bool](site("coin"), Bernoulli(probs=p))
    if bit then
        return 1.0
    else
        return 0.0
"""
_COIN = (
    'effect_law finite_choice [computation=objective, site="coin", estimator=score]\n'
)
_NOISE = 'effect_law location_noise [computation=objective, site="noise", estimator=reparam]\n'
_DECLARATIONS = _NOISE + _COIN
_POINT = (Fraction(1, 4), 2, 1)
_DIRECTION = (Fraction(1, 2), 1, 1)


def _compiler(source: str) -> Compiler:
    return Compiler(
        parse(source),
        module_name="authored-estimators",
        file_path="estimators.qvr",
    )


def _plan(compiler: Compiler, point=_POINT, policies=None):
    module = compiler.qiec_module
    assert module is not None
    owner = next(item for item in module.computations if item.name == "objective")
    return plan_mixed_site_gradient(
        module,
        owner.id,
        point,
        _DIRECTION,
        compiler.authored_site_estimators("objective")
        if policies is None
        else policies,
    )


def test_source_policies_change_the_actual_script_but_keep_the_expectation():
    source = _SOURCE + _DECLARATIONS
    compiler = _compiler(source)
    alternate = _compiler(source.replace("estimator=score", "estimator=enumerate"))
    undeclared = _compiler(_SOURCE)
    assert dumps(compiler.qiec_module) == dumps(alternate.qiec_module)
    assert dumps(compiler.qiec_module) == dumps(undeclared.qiec_module)

    parsed = parse(source)
    statement = parsed.statements[-1]
    assert isinstance(statement, QiecSiteEstimatorDecl)
    assert (statement.computation, statement.site, statement.estimator) == (
        "objective",
        "coin",
        "score",
    )
    emitted = module_to_source(parsed)
    assert _COIN.strip() in emitted
    policies = compiler.authored_site_estimators("objective")
    assert _compiler(emitted).authored_site_estimators("objective") == policies
    assert tuple(loads(dumps(policy)) for policy in policies) == policies

    plan = _plan(compiler)
    enumerated = _plan(alternate)
    assert plan.exact == enumerated.exact == ExactJvp(Fraction(3, 4), Fraction(7, 4))
    normal, coin = policies
    assert normal == SiteEstimator(
        site=plan.normal_visits[0].visit.site, estimator="reparam"
    )
    assert coin == SiteEstimator(site=plan.finite.visits[0].site, estimator="score")
    fixed, enumerated_fixed = plan.at_noise((1,)), enumerated.at_noise((1,))
    assert (
        fixed.exact == enumerated_fixed.exact == ExactJvp(Fraction(1), Fraction(5, 2))
    )

    rows = (
        (False, Fraction(3, 4), Fraction(1, 4), Fraction(1, 3)),
        (True, Fraction(1, 4), Fraction(13, 4), Fraction(9)),
    )
    for bit, mass, value, tangent in rows:
        seed = next(
            seed for seed in range(100) if (Random(seed).randrange(4) == 0) is bit
        )
        sampled = fixed.sample(seed=seed)
        (draw,) = sampled.draws
        assert draw.visit.address == (str(coin.site), (), ()) and draw.choice is bit
        assert (draw.visit.probability if bit else 1 - draw.visit.probability) == mass
        assert (sampled.value, sampled.tangent) == (value, tangent)
        changed = enumerated_fixed.sample(seed=seed)
        assert changed.draws == ()
        assert (changed.value, changed.tangent) == (Fraction(1), Fraction(5, 2))
    assert sum(mass * tangent for _, mass, _, tangent in rows) == fixed.exact.tangent


def test_lexical_owner_keeps_identical_labels_distinct():
    sibling = _COIN.replace("computation=objective", "computation=sibling")
    compiler = _compiler(_SOURCE + _TWIN + _NOISE + sibling)
    (noise,) = compiler.authored_site_estimators("objective")
    (foreign,) = compiler.authored_site_estimators("sibling")
    right = _compiler(_SOURCE + _TWIN + _DECLARATIONS)
    assert foreign.site != right.authored_site_estimators("objective")[1].site
    with pytest.raises(
        JvpUnsupported, match="missing finite estimator for reached site"
    ):
        _plan(compiler)
    with pytest.raises(
        JvpUnsupported, match="missing finite estimator for reached site"
    ):
        _plan(compiler, policies=(noise, foreign))
    with pytest.raises(ValueError, match="unknown authored site-estimator computation"):
        compiler.authored_site_estimators("absent")


def test_public_target_checks_source_assignments_and_preserves_bytes(monkeypatch):
    source = _SOURCE + _PROGRAM
    original = transpile(parse(source), target="pyro")
    assert b"def model" in original
    assert transpile(parse(source + _DECLARATIONS), target="pyro") == original

    def unexpected(*_args, **_kwargs):
        pytest.fail("invalid assignment reached the emitter")

    monkeypatch.setattr(_entry, "_emit_target", unexpected)
    altered = _DECLARATIONS.replace('site="coin"', 'site="foreign"')
    with pytest.raises(QiecDiagnosticError, match="names no literal site") as caught:
        transpile(parse(source + altered), target="pyro")
    assert caught.value.code == "qiec-site-estimator"


def test_site_implicit_and_rational_modes_share_one_public_module():
    scalars = """\
define square(x : Real) : Real !{} =
    return x * x

define square_push(x : Real, dx : Real) : Real !{} =
    return 2.0 * x * dx

define square_residual(z : Real, x : Real) : Real !{} =
    return z - x * x
"""
    implicit = "effect_law square_root [primal=square, residual=square_residual]\n"
    rational = "effect_law square_rule [primal=square, jvp=square_push]\n"
    source = _SOURCE + scalars + _PROGRAM
    authored = parse(source + _NOISE + implicit + _COIN + rational)
    assert transpile(authored, target="pyro") == transpile(parse(source), target="pyro")

    round_trip = _compiler(module_to_source(authored))
    module = round_trip.qiec_module
    assert module is not None
    assert _plan(round_trip).exact == ExactJvp(Fraction(3, 4), Fraction(7, 4))
    implicit_check = round_trip.authored_implicit_gradient("square_root", (3,))
    assert (implicit_check.solution.value, implicit_check.solution.gradient) == (
        9,
        (6,),
    )
    rule = round_trip.authored_derivative_rule("square_rule")
    assert check_rational_derivative_rule(module, rule).certified


def test_a_helper_policy_retains_distinct_call_addresses():
    source = """\
define summed(p : Real) : Real !{random} =
    let a <- sibling(p)
    let b <- sibling(p)
    return a + b
"""
    assignment = _COIN.replace("computation=objective", "computation=sibling")
    compiler = _compiler(_SOURCE + _TWIN + source + assignment)
    with pytest.raises(QiecDiagnosticError, match="names no literal site"):
        _ = _compiler(
            _SOURCE + _TWIN + source + assignment.replace("sibling", "summed")
        ).qiec_module
    module = compiler.qiec_module
    assert module is not None
    assert compiler.authored_site_estimators("summed") == ()
    (policy,) = compiler.authored_site_estimators("sibling")
    owner = next(item for item in module.computations if item.name == "summed")
    plan = plan_bernoulli_gradient(module, owner.id, (Fraction(1, 4),), (1,), (policy,))
    assert plan.exact == ExactJvp(Fraction(1, 2), Fraction(2))
    assert {visit.site for visit in plan.visits} == {policy.site}
    assert {visit.address for visit in plan.visits} == {
        (str(policy.site), (("call", "sibling#1"),), ()),
        (str(policy.site), (("call", "sibling#2"),), ()),
    }


@pytest.mark.parametrize(
    ("point", "diagnostic"),
    (
        ((0, 2, 1), "strictly between zero and one"),
        ((Fraction(1, 4), 2, 0), "strictly positive"),
    ),
)
def test_ordinary_kernel_refuses_unsupported_support(point, diagnostic):
    with pytest.raises(JvpUnsupported, match=diagnostic):
        _plan(_compiler(_SOURCE + _DECLARATIONS), point=point)


@pytest.mark.parametrize(
    ("source", "diagnostic"),
    (
        (_SOURCE + _COIN * 2, "is already declared"),
        (
            _SOURCE + _COIN + _COIN.replace("finite_choice", "other_choice"),
            "repeats the policy",
        ),
        (
            _SOURCE.replace('site("noise")', 'site("coin")') + _COIN,
            "has ambiguous site",
        ),
        (
            _SOURCE + _COIN.replace('site="coin"', 'site="missing"'),
            "names no literal site",
        ),
        (
            _SOURCE + _COIN.replace("computation=objective", "computation=missing"),
            "unknown authored computation",
        ),
        (
            _SOURCE + _COIN.replace("estimator=score", "estimator=absent"),
            "unsupported method",
        ),
        (
            _SOURCE + _COIN.replace("estimator=score", "estimator=reparam"),
            "cannot use 'reparam' at 'coin'",
        ),
    ),
)
def test_bad_source_assignments_are_rejected_at_compilation(source, diagnostic):
    with pytest.raises(QiecDiagnosticError, match=diagnostic) as caught:
        _ = _compiler(source).qiec_module
    assert caught.value.code == "qiec-site-estimator" and caught.value.line > 0


@pytest.mark.parametrize(
    ("suffix", "diagnostic"),
    (
        (_COIN.replace('site="coin"', "site=coin"), "needs a literal label"),
        (
            _COIN.replace(", estimator=score", ""),
            "needs computation, site, and estimator",
        ),
        (
            _COIN.replace("estimator=score", "estimator=score, estimator=measure"),
            "duplicate effect law option",
        ),
        (
            _COIN.replace("estimator=score", "estimator=score, method=rational"),
            "no other options",
        ),
    ),
)
def test_malformed_assignments_fail_the_surface_check(suffix, diagnostic):
    with pytest.raises(ParseError, match=diagnostic):
        _compiler(_SOURCE + suffix)


@pytest.mark.parametrize(
    ("extra", "diagnostic"),
    (
        ("primal=objective, residual=objective", "needs only primal and residual"),
        ("primal=objective, jvp=objective", "no other options"),
        (
            "interchange=[run_left, run_right]",
            "estimator needs computation, site, and estimator",
        ),
    ),
)
def test_site_assignments_cannot_mix_options_from_another_declaration(
    extra, diagnostic
):
    suffix = _COIN.replace("estimator=score", f"estimator=score, {extra}")
    with pytest.raises(ParseError, match=diagnostic):
        _compiler(_SOURCE + suffix)
