"""Check the native Normal likelihood-ratio action against fixed-draw oracles."""

from fractions import Fraction
from math import log

import pytest

from quivers.dsl import Compiler, parse
from quivers.dsl.emit import module_to_source
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec import (
    EMPTY_ROW,
    RANDOM_SAMPLE,
    ExactJvp,
    Handle,
    JvpBoundaryError,
    JvpLimit,
    JvpUnsupported,
    RuntimeConfiguration,
    RuntimeSelection,
    SiteEstimator,
    SiteId,
    dumps,
    host_value,
    plan_normal_score,
    run_named,
)

_SOURCE = """\
instance random : Random

handler replayed for Random : Real -> Real [coverage=total, implementation=foreign]
    sample resumes 1

define normal_draw(m : Real, s : Real) : Real !{random} =
    perform random.sample[Real](site("draw"), Normal(loc=m, scale=s))

define objective(m : Real, s : Real, a : Real) : Real !{random} =
    let x <- normal_draw(m, s)
    return a * x * x + m * x + s

define regular_branch(m : Real, s : Real) : Real !{random} =
    let x <- normal_draw(m, s)
    if m > 0.0 then
        return (x * x) / (m + 1.0)
    else
        return x / 2.0

define unsafe_guard(m : Real, s : Real) : Real !{random} =
    let x <- normal_draw(m, s)
    if m * x > 0.0 then
        return 1.0
    else
        return 0.0

define unsafe_payoff(m : Real, s : Real) : Real !{random} =
    let x <- normal_draw(m, s)
    return 1.0 / x

define reaches_no_draw(m : Real, s : Real) : Real !{random} =
    if m > 0.0 then
        normal_draw(m, s)
    else
        return m

define reaches_twice(m : Real, s : Real) : Real !{random} =
    let x <- normal_draw(m, s)
    let y <- normal_draw(m, s)
    return x + y

define wrong_support(m : Real, s : Real) : Real !{random} =
    perform random.sample[Real](site("uniform"), Uniform(low=m, high=s))
"""
_ASSIGNMENT = 'effect_law normal_density [computation=normal_draw, site="draw", estimator=score]\n'


def _compiler(source):
    return Compiler(parse(source), module_name="normal-score-test")


@pytest.fixture(scope="module")
def compiler():
    return _compiler(_SOURCE + _ASSIGNMENT)


def _plan(compiler, name, point, direction, **limits):
    module = compiler.qiec_module
    assert module is not None
    owner = next(item for item in module.computations if item.name == name)
    policies = compiler.authored_site_estimators("normal_draw")
    return plan_normal_score(module, owner.id, point, direction, policies, **limits)


def test_normal_score_pointwise_uses_fixed_draw_density_and_full_payoff(compiler):
    m, s, a = point = (Fraction(3, 2), Fraction(5, 4), Fraction(-2, 3))
    dm, ds, da = direction = (Fraction(-1, 2), Fraction(2, 3), Fraction(3, 4))
    plan = _plan(compiler, "objective", point, direction)
    (policy,) = compiler.authored_site_estimators("normal_draw")
    assert plan.visit.site == policy.site
    assert plan.derivative_semantics.kind == "estimator"
    assert plan.derivative_semantics.estimators == (policy,)
    assert plan.derivative_semantics.bias.tag == "unbiased"
    assert plan.domination.name == "normal-polynomial-domination"
    assert plan.visit.address == (str(policy.site), (("call", "normal_draw#1"),), ())
    assert (plan.visit.scale, plan.visit.scale_tangent) == (s, ds)

    def expected_payoff(step):
        loc, scale, coefficient = m + step * dm, s + step * ds, a + step * da
        return coefficient * (loc * loc + scale * scale) + loc * loc + scale

    # This four-point exact derivative applies to the cubic analytic mean.
    h = Fraction(1, 10)
    mean_derivative = (
        8 * (expected_payoff(h) - expected_payoff(-h))
        - (expected_payoff(2 * h) - expected_payoff(-2 * h))
    ) / (12 * h)
    assert plan.exact == ExactJvp(expected_payoff(0), mean_derivative)
    for z in (-2, 0, Fraction(1, 2), 3):
        x = m + s * z
        value = a * x * x + m * x + s
        direct = da * x * x + dm * x + ds
        derivative_log_density = dm * (x - m) / (s * s) + ds * (
            (x - m) ** 2 / (s**3) - 1 / s
        )
        action = plan.at_noise(z)
        assert action == ExactJvp(value, direct + value * derivative_log_density)

        def log_density(step):
            location = float(m) + step * float(dm)
            scale = float(s) + step * float(ds)
            return -log(scale) - (float(x) - location) ** 2 / (2 * scale * scale)

        epsilon = 1e-5
        numeric_score = (log_density(epsilon) - log_density(-epsilon)) / (2 * epsilon)
        assert float(action.tangent) == pytest.approx(
            float(direct + value * numeric_score)
        )


def test_compiled_authoring_and_native_replay_keep_the_original_request(compiler):
    module = compiler.qiec_module
    assert module is not None
    assert dumps(module) == dumps(_compiler(_SOURCE).qiec_module)
    emitted = module_to_source(parse(_SOURCE + _ASSIGNMENT))
    assert _ASSIGNMENT.strip() in emitted
    assert _compiler(emitted).authored_site_estimators("normal_draw") == (
        compiler.authored_site_estimators("normal_draw")
    )

    plan = _plan(compiler, "objective", (2, 3, -1), (1, -2, 3))
    handler = next(item for item in module.handlers if item.name == "replayed")
    owner = next(item for item in module.computations if item.name == "objective")
    bound = owner.with_(
        type=owner.type.with_(effects=EMPTY_ROW),
        body=Handle(
            instance=owner.type.effects.entries[0].instance,
            handler=handler.id,
            computation=owner.body,
        ),
    )
    replayable = module.with_(
        computations=tuple(
            bound if item is owner else item for item in module.computations
        )
    )
    for x in (-4, 2, 5):
        runtime = RuntimeConfiguration(
            selections=(
                RuntimeSelection(
                    provider="core",
                    options={
                        "handlers": {
                            "replayed": {
                                "kind": "replay",
                                "policy": "clamp-no-score",
                                "values": {"draw": float(x)},
                            }
                        }
                    },
                ),
            )
        )
        result = run_named(replayable, "objective", (2, 3, -1), runtime=runtime)
        (request,) = (
            event
            for event in result.trace
            if event.event == "operation.requested"
            and event.detail["operation"] == str(RANDOM_SAMPLE)
        )
        assert request.detail["address"] == plan.visit.address
        assert host_value(result.value) == plan.at_noise(Fraction(x - 2, 3)).value


def test_regular_coefficients_stay_in_fragment_but_boundary_is_refused(compiler):
    plan = _plan(compiler, "regular_branch", (2, 3), (1, 2))
    assert plan.exact == ExactJvp(Fraction(13, 3), Fraction(35, 9))
    with pytest.raises(JvpBoundaryError, match="equality boundary"):
        _plan(compiler, "regular_branch", (0, 3), (0, 1))


def test_target_refusal_does_not_change_the_native_score_licence(compiler):
    plan = _plan(compiler, "objective", (2, 3, -1), (1, -2, 3))
    report = compiler.effect_plan("objective").check_target("stan")
    assert report.computation == plan.computation
    assert report.projection is None and report.refusals
    assert report.external_derivative.missing == ("target export refused",)


@pytest.mark.parametrize(
    ("name", "point", "message"),
    (
        ("objective", (1, 0, 2), "strictly positive"),
        ("objective", (1, -1, 2), "strictly positive"),
        ("unsafe_guard", (0, 1), "noise-dependent comparison"),
        ("unsafe_payoff", (0, 1), "noise-independent divisor"),
        ("wrong_support", (0, 1), "unplated Normal"),
        ("reaches_no_draw", (-1, 1), "needs one reached draw"),
    ),
)
def test_score_refuses_unlicensed_support_and_continuations(
    compiler, name, point, message
):
    with pytest.raises(JvpUnsupported, match=message):
        _plan(compiler, name, point, (1,) * len(point))


def test_an_authored_score_policy_cannot_license_an_arbitrary_density():
    changed = _ASSIGNMENT.replace("normal_draw", "wrong_support").replace(
        'site="draw"', 'site="uniform"'
    )
    with pytest.raises(QiecDiagnosticError, match="cannot use 'score' at 'uniform'"):
        _ = _compiler(_SOURCE + changed).qiec_module


def test_score_requires_an_explicit_policy_and_bounds_its_source_run(compiler):
    module = compiler.qiec_module
    assert module is not None
    owner = next(item for item in module.computations if item.name == "objective")
    (score,) = compiler.authored_site_estimators("normal_draw")
    call = (module, owner.id, (1, 1, 1), (1, 1, 1))
    for policies in ((), (score.with_(estimator="reparam"),), (score, score)):
        with pytest.raises(JvpUnsupported, match="exactly one explicit score policy"):
            plan_normal_score(*call, policies)
    with pytest.raises(JvpUnsupported, match="missing score estimator"):
        plan_normal_score(
            *call, (SiteEstimator(site=SiteId.derive("other"), estimator="score"),)
        )
    with pytest.raises(JvpLimit, match="1 noise coordinates"):
        _plan(compiler, "reaches_twice", (1, 1), (1, 1))
    with pytest.raises(JvpLimit, match="step budget of 1"):
        plan_normal_score(*call, (score,), fuel=1)
    plan = plan_normal_score(*call, (score,))
    assert plan_normal_score(*call, (score,), max_work=plan.polynomial_work) == plan
    with pytest.raises(JvpLimit, match="work limit"):
        plan_normal_score(*call, (score,), max_work=plan.polynomial_work - 1)
