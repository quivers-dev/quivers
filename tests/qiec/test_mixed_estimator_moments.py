"""Independent finite quadrature for addressed mixed estimators."""

from dataclasses import replace
from fractions import Fraction
from itertools import product
from math import prod

import pytest

from quivers.dsl import Compiler, parse
from quivers.qiec import (
    Bind,
    ExactJvp,
    If,
    JvpLimit,
    JvpUnsupported,
    Perform,
    SiteEstimator,
    audit_mixed_site_gradient_moments,
)
from quivers.qiec import mixed_estimator_moments
from quivers.qiec.bernoulli_estimators import _interpret

_SOURCE = """\
instance random : Random

define location(b : Bool, x : Real) : Real !{} =
    if b then
        return 2.0 * x
    else
        return x + 1.0

define mixed(p : Real, m : Real, s : Real, c : Real) : Real !{random} =
    let x <- perform random.sample[Real](site("x"), Normal(loc=m, scale=s))
    let b <- perform random.sample[Bool](site("b"), Bernoulli(probs=p))
    let loc <- location(b, x)
    let y <- perform random.sample[Real](site("y"), Normal(loc=loc, scale=c))
    if b then
        return y * y - x
    else
        return x * y + y
"""
_POINT = Fraction(2, 5), Fraction(1, 2), Fraction(3, 2), 1
_DIRECTION = (1, -1, 2, -2)
_QUADRATURE = (
    (-2, Fraction(1, 12)),
    (-1, Fraction(1, 6)),
    (0, Fraction(1, 2)),
    (1, Fraction(1, 6)),
    (2, Fraction(1, 12)),
)


def _source(source):
    module = Compiler(parse(source), module_name="mixed-estimator-moments").qiec_module
    assert module is not None
    owner = next(item for item in module.computations if item.name == "mixed")
    sites = []
    body = owner.body
    while isinstance(body, Bind):
        if isinstance(body.first, Perform):
            site = body.first.request.origin.static_site
            assert site is not None
            sites.append(site)
        body = body.then
    x, b, y = sites
    return module, owner.id, (x, b, y)


@pytest.fixture(scope="module")
def source():
    return _source(_SOURCE)


def _audit(source, method, **limits):
    module, owner, (x, b, y) = source
    policies = (
        SiteEstimator(site=x, estimator="reparam"),
        SiteEstimator(site=b, estimator=method),
        SiteEstimator(site=y, estimator="reparam"),
    )
    return audit_mixed_site_gradient_moments(
        module, owner, _POINT, _DIRECTION, policies, **limits
    )


def _leaf(flag, z, w):
    _, m, s, c = _POINT
    _, dm, ds, dc = _DIRECTION
    x, dx = m + s * z, dm + ds * z
    y = (2 * x if flag else x + 1) + c * w
    dy = (2 * dx if flag else dx) + dc * w
    if flag:
        return y * y - x, 2 * y * dy - dx
    return (x + 1) * y, dx * y + (x + 1) * dy


def _combine(method, choice, early, late, p=_POINT[0], dp=_DIRECTION[0]):
    (v0, d0), (v1, d1) = early, late
    if method == "enumerate":
        return (1 - p) * v0 + p * v1, (1 - p) * d0 + p * d1 + dp * (v1 - v0)
    v, d = late if choice else early
    if method == "measure":
        return v, d + dp * (v1 - v0)
    return v, d + v * dp / (p if choice else p - 1)


def _noise(coordinates, coupling):
    if coupling == "share-late":
        z, w = coordinates
        return (z, z), (w, w)
    if coupling == "split-early":
        z0, z1, w0, w1 = coordinates
        return (z0, z1), (w0, w1)
    z, w0, w1 = coordinates
    return (z, z), (w0, w1)


def _quadrature(method, coupling="source", actual=None):
    # Per-coordinate exact cubature through degree four. Multiplying it
    # across the independently allocated Gaussian coordinates suffices
    # for the squares and cross-products of the two quadratic actions.
    width = {"source": 3, "share-late": 2, "split-early": 4}[coupling]
    p = _POINT[0]
    atoms = (None,) if method == "enumerate" else (False, True)
    mean_v = mean_d = v2 = d2 = vd = Fraction(0)
    conditional = {}
    for choice in atoms:
        c_v = c_d = Fraction(0)
        mass = Fraction(1) if choice is None else p if choice else 1 - p
        for node in product(_QUADRATURE, repeat=width):
            coordinates, weights = zip(*node, strict=True)
            noise_mass = prod(weights)
            (z0, z1), (w0, w1) = _noise(coordinates, coupling)
            expected = _combine(
                method, choice, _leaf(False, z0, w0), _leaf(True, z1, w1)
            )
            v, d = expected if actual is None else actual(choice, z0, z1, w0, w1)
            assert (v, d) == expected
            c_v += noise_mass * v
            c_d += noise_mass * d
            weight = mass * noise_mass
            v2 += weight * v * v
            d2 += weight * d * d
            vd += weight * v * d
        conditional[choice] = mass, ExactJvp(c_v, c_d)
        mean_v += mass * c_v
        mean_d += mass * c_d
    return (
        conditional,
        ExactJvp(mean_v, mean_d),
        (v2 - mean_v * mean_v, d2 - mean_d * mean_d, vd - mean_v * mean_d),
    )


def _numeric(plan, values, choice):
    def pick(_visit):
        assert choice is not None
        return choice

    sampled = _interpret(plan.at_noise(values).tree, pick)
    return sampled.value, sampled.tangent


@pytest.mark.parametrize("method", ("enumerate", "score", "measure"))
def test_joint_gaussian_moments_match_independent_cubature(source, method):
    assert [
        sum(weight * (point**degree) for point, weight in _QUADRATURE)
        for degree in range(5)
    ] == [1, 0, 1, 0, 3]

    audit = _audit(source, method)
    plan = audit.source
    assert audit.module is source[0] and plan.finite.computation == source[1]
    assert audit.point == _POINT and audit.direction == _DIRECTION
    assert tuple(p.estimator for p in audit.policies) == ("reparam", method, "reparam")
    assert [row.prefix for row in plan.normal_visits] == [(), (False,), (True,)]
    assert plan.normal_visits[1].visit.address == plan.normal_visits[2].visit.address
    assert [path.coordinates for path in plan.normal_paths] == [(0, 1), (0, 2)]
    assert plan.finite.replays == 3
    assert audit.estimator_replays == (1 if method == "enumerate" else 3)
    assert audit.coefficient_replays > 0
    assert audit.degree_bound == 4

    def actual(choice, z0, z1, w0, w1):
        assert z0 == z1
        return _numeric(plan, (z0, w0, w1), choice)

    rows, mean, moments = _quadrature(method, actual=actual)
    observed = {
        (row.decisions[0].choice if row.decisions else None): (
            row.probability,
            row.estimate,
        )
        for row in audit.outcomes
    }
    assert observed == rows
    assert sum(row.probability for row in audit.outcomes) == 1
    assert audit.mean == audit.source.exact == mean
    assert (audit.value_variance, audit.tangent_variance, audit.covariance) == moments

    integrated_tangent_variance = sum(
        atom.probability * (atom.estimate.tangent - mean.tangent) ** 2
        for atom in audit.outcomes
    )
    assert audit.tangent_variance > integrated_tangent_variance


@pytest.mark.parametrize("coupling", ("share-late", "split-early"))
def test_execution_distinguishes_missed_and_shared_gaussian_occurrences(
    source, monkeypatch, coupling
):
    good = _audit(source, "measure")
    plan = good.source
    no, yes = plan.normal_paths
    if coupling == "share-late":
        mutant = replace(plan, normal_paths=(no, replace(yes, coordinates=(0, 1))))
        diagnostic = "coordinate disagrees with source history"
    else:
        mutant = replace(
            plan,
            normal_visits=(*plan.normal_visits, plan.normal_visits[0]),
            normal_paths=(no, replace(yes, coordinates=(3, 2))),
        )
        diagnostic = "coordinates repeat a source occurrence"

    def replay_mutant(choice, z0, z1, w0, w1):
        values = (z0, w0, w1, z1) if coupling == "split-early" else (z0, w0, w1)
        return _numeric(mutant, values, choice)

    _, mean, wrong = _quadrature("measure", coupling, replay_mutant)
    assert mean == good.mean
    assert wrong[1] != good.tangent_variance
    assert wrong[2] != good.covariance

    monkeypatch.setattr(
        mixed_estimator_moments, "plan_mixed_site_gradient", lambda *_a, **_k: mutant
    )
    with pytest.raises(RuntimeError, match=diagnostic):
        _audit(source, "measure")


def test_an_omitted_coefficient_tangent_fails_the_conditional_mean(source, monkeypatch):
    unchanged = mixed_estimator_moments._replay_coefficients

    def drop(tree, atom):
        pair = unchanged(tree, atom)
        return ExactJvp(pair.value, Fraction(0))

    monkeypatch.setattr(mixed_estimator_moments, "_replay_coefficients", drop)
    with pytest.raises(RuntimeError, match="conditional mean disagrees"):
        _audit(source, "score")


def test_source_and_second_moment_limits_are_independent(source):
    audit = _audit(source, "measure")
    assert _audit(source, "measure", max_moment_work=audit.moment_work) == audit
    with pytest.raises(JvpLimit, match="polynomial law work limit"):
        _audit(source, "measure", max_moment_work=audit.moment_work - 1)
    with pytest.raises(JvpLimit, match="product degree exceeds 3"):
        _audit(source, "measure", max_degree=3)
    with pytest.raises(JvpLimit, match="exceed 2 Normal coordinates"):
        _audit(source, "measure", max_coordinates=2)
    with pytest.raises(
        JvpLimit, match="mixed moment audit exceeds 1 complete estimator scripts"
    ):
        _audit(source, "measure", max_outcomes=1)
    with pytest.raises(JvpLimit, match="mixed enumeration exceeds 1 complete paths"):
        _audit(source, "measure", max_paths=1)
    with pytest.raises(JvpUnsupported, match="must be noise-independent"):
        _audit(
            _source(_SOURCE.replace("Bernoulli(probs=p)", "Bernoulli(probs=p + x)")),
            "measure",
        )


@pytest.fixture(scope="module")
def adaptive():
    module = Compiler(
        parse("""
instance random : Random

define adaptive(p : Real, q : Real, s : Real) : Real !{random} =
    let x <- perform random.sample[Real](site("x"), Normal(loc=0.0, scale=s))
    let first <- perform random.sample[Bool](site("first"), Bernoulli(probs=p))
    if first then
        let second <- perform random.sample[Bool](site("second"), Bernoulli(probs=q))
        if second then
            return 2.0 * x
        else
            return -x
    else
        return 3.0 * x
""")
    ).qiec_module
    assert module is not None
    (owner,) = module.computations
    first = owner.body
    assert isinstance(first, Bind) and isinstance(first.then, Bind)
    choice = first.then.then
    assert isinstance(choice, If) and isinstance(choice.then, Bind)
    sites = (first.first, first.then.first, choice.then.first)
    assert all(isinstance(site, Perform) for site in sites)
    return module, owner.id, tuple(site.request.origin.static_site for site in sites)


@pytest.mark.parametrize(
    ("outer", "inner"), product(("enumerate", "score", "measure"), repeat=2)
)
def test_adaptive_gaussian_estimator_preserves_actual_variable_length_scripts(
    adaptive, outer, inner
):
    module, owner, sites = adaptive
    p, q, s = Fraction(2, 5), Fraction(1, 3), 2
    dp, dq, ds = 1, -2, 3
    methods = ("reparam", outer, inner)
    policies = tuple(
        SiteEstimator(site=site, estimator=method)
        for site, method in zip(sites, methods, strict=True)
    )
    audit = audit_mixed_site_gradient_moments(
        module, owner, (p, q, s), (dp, dq, ds), policies
    )
    assert audit.source.finite.paths == 3 and audit.source.finite.replays == 5
    assert audit.mean == ExactJvp(Fraction(0), Fraction(0))
    script_law = {}
    v2 = d2 = vd = Fraction(0)
    for first in (None,) if outer == "enumerate" else (False, True):
        skip = outer == "score" and first is False
        for second in (None,) if skip or inner == "enumerate" else (False, True):
            choices = tuple(choice for choice in (first, second) if choice is not None)
            mass = (1 if first is None else p if first else 1 - p) * (
                1 if second is None else q if second else 1 - q
            )
            # At fixed finite choices the entire estimate is a coefficient
            # times one common standard Normal. E[Z]=0 and E[Z**2]=1.
            low = 3 * s, 3 * ds
            high = (
                (0, 0)
                if skip
                else _combine(inner, second, (-s, -ds), (2 * s, 2 * ds), q, dq)
            )
            v, d = _combine(outer, first, low, high, p, dp)
            script_law[choices] = mass
            v2 += mass * v * v
            d2 += mass * d * d
            vd += mass * v * d
    assert sum(script_law.values()) == 1
    assert {
        tuple(choice.choice for choice in atom.decisions): atom.probability
        for atom in audit.outcomes
    } == script_law
    assert audit.estimator_replays == 2 * len(script_law) - 1
    assert audit.coefficient_replays == len(script_law)
    assert (audit.value_variance, audit.tangent_variance, audit.covariance) == (
        v2,
        d2,
        vd,
    )
