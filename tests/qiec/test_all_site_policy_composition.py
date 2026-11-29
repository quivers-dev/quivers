"""Check all four unbiased policies in one authored addressed objective."""

from fractions import Fraction
from itertools import product
from math import prod

from quivers.dsl import Compiler, parse
from quivers.qiec import ExactJvp, audit_mixed_site_gradient_moments

_SOURCE = """\
instance random : Random

define indicator(bit : Bool) : Real !{} =
    if bit then
        return 1.0
    else
        return 0.0

define objective(p : Real, q : Real, r : Real, mean : Real, scale : Real) : Real !{random} =
    let x <- perform random.sample[Real](site("normal"), Normal(loc=mean, scale=scale))
    let a <- perform random.sample[Bool](site("a"), Bernoulli(probs=p))
    let b <- perform random.sample[Bool](site("b"), Bernoulli(probs=q))
    let c <- perform random.sample[Bool](site("c"), Bernoulli(probs=r))
    let u <- indicator(a)
    let v <- indicator(b)
    let w <- indicator(c)
    return x + 2.0 * u + 3.0 * v + 5.0 * w + 7.0 * u * v * w

effect_law gaussian [computation=objective, site="normal", estimator=reparam]
effect_law sum_a [computation=objective, site="a", estimator=enumerate]
effect_law score_b [computation=objective, site="b", estimator=score]
effect_law weak_c [computation=objective, site="c", estimator=measure]
"""
_POINT = (Fraction(2, 5), Fraction(1, 3), Fraction(3, 7), Fraction(1, 2), 2)
_DIRECTION = (1, -2, 3, -1, 4)


def _oracle(*, score_factor=1):
    """Integrate the 16 executable scripts and the common Normal analytically."""
    p, q, r, mean, scale = _POINT
    dp, dq, dr, dm, ds = _DIRECTION
    law = {}
    moments = [Fraction(0)] * 3
    weighted = [Fraction(0)] * 2
    for choices in product((False, True), repeat=4):
        probability = prod(
            prob if take else 1 - prob
            for take, prob in zip(choices, (q, r, q, r), strict=True)
        )
        values, slopes, noises = [], [], []
        for a, (b, c) in enumerate((choices[:2], choices[2:])):
            value = mean + 2 * a + 3 * b + 5 * c + 7 * a * b * c
            score = score_factor * dq / (q if b else q - 1)
            values.append(value)
            slopes.append(dm + dr * (5 + 7 * a * b) + score * value)
            noises.append(ds + score * scale)
        value = (1 - p) * values[0] + p * values[1]
        tangent = (1 - p) * slopes[0] + p * slopes[1] + dp * (values[1] - values[0])
        noise_tangent = (1 - p) * noises[0] + p * noises[1]
        law[choices] = probability, ExactJvp(value, tangent)
        weighted[0] += probability * value
        weighted[1] += probability * tangent
        moments[0] += probability * (value**2 + scale**2)
        moments[1] += probability * (tangent**2 + noise_tangent**2)
        moments[2] += probability * (value * tangent + scale * noise_tangent)
    v, d = weighted
    vv, dd, vd = moments
    assert sum(mass for mass, _ in law.values()) == 1
    return ExactJvp(v, d), (vv - v**2, dd - d**2, vd - v * d), law


def _audit(source):
    compiler = Compiler(parse(source), module_name="all-site-policies")
    module = compiler.qiec_module
    assert module is not None
    owner = next(item for item in module.computations if item.name == "objective")
    policies = compiler.authored_site_estimators("objective")
    assert tuple(p.estimator for p in policies) == (
        "reparam",
        "enumerate",
        "score",
        "measure",
    )
    return audit_mixed_site_gradient_moments(
        module, owner.id, _POINT, _DIRECTION, policies
    )


def test_all_unbiased_site_policies_share_one_checked_objective():
    audit = _audit(_SOURCE)
    expected, moments, law = _oracle()
    assert audit.mean == audit.source.exact == expected
    assert (audit.value_variance, audit.tangent_variance, audit.covariance) == moments
    assert audit.estimator_replays == 31 and audit.coefficient_replays == 32
    actual = {}
    for atom in audit.outcomes:
        keys = tuple(
            (choice.visit.estimator, choice.visit.prefix) for choice in atom.decisions
        )
        choices = tuple(choice.choice for choice in atom.decisions)
        b0, _, b1, _ = choices
        assert keys == (
            ("score", (False,)),
            ("measure", (False, b0)),
            ("score", (True,)),
            ("measure", (True, b1)),
        )
        assert choices not in actual
        actual[choices] = atom.probability, atom.estimate
    assert actual == law
    p, q, r, mean, _ = _POINT
    dp, dq, dr, dm, _ = _DIRECTION
    assert expected == ExactJvp(
        mean + 2 * p + 3 * q + 5 * r + 7 * p * q * r,
        dm + 2 * dp + 3 * dq + 5 * dr + 7 * (dp * q * r + p * dq * r + p * q * dr),
    )
    for numerator, factor in (("1.0 / 3.0", 0), ("2.0 * q - 1.0 / 3.0", 2)):
        mutant = _audit(
            _SOURCE.replace("Bernoulli(probs=q)", f"Bernoulli(probs={numerator})")
        )
        changed, _, _ = _oracle(score_factor=factor)
        assert mutant.mean == changed
        assert changed.value == expected.value and changed.tangent != expected.tangent
