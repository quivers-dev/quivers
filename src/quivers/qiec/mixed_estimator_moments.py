"""Exact moments of a finite script with its independent Gaussian inputs."""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction

from quivers.qiec.bernoulli_estimators import (
    BernoulliVisit,
    _assemble_finite_tree,
    _interpret,
    _Tree,
)
from quivers.qiec.contracts import SiteEstimator
from quivers.qiec.differentiation import ExactJvp, JvpLimit, _bound, _fraction
from quivers.qiec.finite_estimator_moments import (
    BernoulliEstimatorOutcome,
    _estimator_outcomes,
)
from quivers.qiec.identifiers import ComputationId
from quivers.qiec.laws import _validate_limit
from quivers.qiec.mixed_site_gradients import (
    MixedSiteGradientPlan,
    plan_mixed_site_gradient,
)
from quivers.qiec.module import QiecModule
from quivers.qiec.normal_pathwise import _gaussian_expectation
from quivers.qiec.polynomial_laws import (
    PolynomialLawLimit,
    _MAX_DEGREE,
    _Polynomial,
    _PolynomialRing,
)

_ZERO = ExactJvp(Fraction(0), Fraction(0))


@dataclass(frozen=True, slots=True)
class MixedSiteGradientMoments:
    """Joint moments of the at-noise estimator under independent Normals.

    Parameters
    ----------
    module : QiecModule
        The checked source.
    source : MixedSiteGradientPlan
        Its checked finite tree and canonical table of independent standard
        Normal coordinates. A common source prefix has one shared
        coordinate for each Normal request in it.
    point, direction : tuple[Fraction, ...]
        The supplied parameter point and direction in source order.
    policies : tuple[SiteEstimator, ...]
        The source's explicit finite and Normal policies.
    mean : ExactJvp
        The expected value and derivative over both kinds of randomness.
    value_variance, tangent_variance : Fraction
        The population variances of the primal and directional estimates.
    covariance : Fraction
        Their signed covariance.
    outcomes : tuple[BernoulliEstimatorOutcome, ...]
        The ordered finite scripts and their exact probabilities. The
        estimate at each script is its conditional mean over the Normal
        coordinates.
    degree_bound : int
        Twice the largest degree in either leaf polynomial, bounding
        every formed moment product.
    moment_work : int
        Charged tree, rebasing, product and Gaussian integration work.
        Source polynomial work has a separate budget and meter.
    estimator_replays : int
        The finite interpreter runs used to enumerate actual scripts,
        including suspensions at unresolved choices.
    coefficient_replays : int
        The additional scalar interpreter runs used to lift the complete
        scripts to polynomials.
    """

    module: QiecModule = field(repr=False)
    source: MixedSiteGradientPlan = field(repr=False)
    point: tuple[Fraction, ...]
    direction: tuple[Fraction, ...]
    policies: tuple[SiteEstimator, ...]
    mean: ExactJvp
    value_variance: Fraction
    tangent_variance: Fraction
    covariance: Fraction
    outcomes: tuple[BernoulliEstimatorOutcome, ...]
    degree_bound: int
    moment_work: int
    estimator_replays: int
    coefficient_replays: int


type _TraceCoefficients = dict[tuple[int, ...], dict[tuple[bool, ...], ExactJvp]]


def _coordinate_coefficients(
    source: MixedSiteGradientPlan, ring: _PolynomialRing, max_degree: int
) -> tuple[_TraceCoefficients, int]:
    """Index the checked leaf coefficients by global Gaussian monomial.

    Parameters
    ----------
    source : MixedSiteGradientPlan
        The original finite histories and their scheduled noise coordinates.
    ring : _PolynomialRing
        The global coordinate width and moment work meter.
    max_degree : int
        The permitted total degree of a moment product.

    Returns
    -------
    tuple
        The coefficient pairs by monomial and leaf, and the degree bound.

    Raises
    ------
    JvpLimit
        If the upper bound on product degree exceeds the limit.
    RuntimeError
        If the planned coordinates fail their source identity checks.
    """
    width = len(source.normal_visits)
    ring.spend(width)
    keys = {(item.prefix, item.visit.address) for item in source.normal_visits}
    if len(keys) != width:
        raise RuntimeError("mixed moment Normal coordinates repeat a source occurrence")
    by_power: _TraceCoefficients = {}
    used: set[int] = set()
    degree = 0
    for path in source.normal_paths:
        ring.spend(len(path.coordinates) + 1)
        if len(set(path.coordinates)) != len(path.coordinates):
            raise RuntimeError("mixed moment Normal coordinates repeat within a path")
        for index, visit in zip(path.coordinates, path.normal.visits, strict=True):
            if not 0 <= index < width:
                raise RuntimeError("mixed moment Normal coordinate is out of scope")
            used.add(index)
            planned = source.normal_visits[index]
            if (
                planned.visit != visit
                or path.prefix[: len(planned.prefix)] != planned.prefix
            ):
                raise RuntimeError(
                    "mixed moment Normal coordinate disagrees with source history"
                )
        primal, tangent = dict(path.normal.primal), dict(path.normal.tangent)
        for local in sorted(primal.keys() | tangent.keys()):
            ring.spend(1 + width + len(local))
            degree = max(degree, 2 * sum(local))
            if degree > max_degree:
                raise JvpLimit(f"mixed moment product degree exceeds {max_degree}")
            powers: list[int] = list(ring.zero)
            for index, power in zip(path.coordinates, local, strict=True):
                powers[index] = power
            by_power.setdefault(tuple(powers), {})[path.prefix] = ExactJvp(
                primal.get(local, Fraction(0)), tangent.get(local, Fraction(0))
            )
    if len(used) != width:
        raise RuntimeError(
            "mixed moment Normal coordinate table includes an unused entry"
        )
    return by_power, degree


def _replay_coefficients(tree: _Tree, atom: BernoulliEstimatorOutcome) -> ExactJvp:
    """Run the ordinary finite interpreter on one column of coefficients.

    Parameters
    ----------
    tree : _Tree
        The original control tree with scalar coefficients at its leaves.
    atom : BernoulliEstimatorOutcome
        A complete script from the original integrated interpreter.

    Returns
    -------
    ExactJvp
        The resulting primal and tangent coefficients.

    Raises
    ------
    RuntimeError
        If coefficient replay does not follow the same addressed decisions.
    """
    script = iter(atom.decisions)

    def choose(visit: BernoulliVisit) -> bool:
        """Read the next nominal decision while replaying the script.

        Parameters
        ----------
        visit : BernoulliVisit
            The current interpreter request.

        Returns
        -------
        bool
            Its checked choice.

        Raises
        ------
        RuntimeError
            If the interpreter requests a different choice.
        """
        decision = next(script, None)
        if decision is None or decision.visit != visit:
            raise RuntimeError("mixed moment coefficient replay changed a decision")
        return decision.choice

    result = _interpret(tree, choose)
    if next(script, None) is not None:
        raise RuntimeError("mixed moment coefficient replay omitted a decision")
    return ExactJvp(result.value, result.tangent)


def _gaussian_product(
    left: _Polynomial, right: _Polynomial, ring: _PolynomialRing
) -> Fraction:
    """Integrate one exact polynomial product under the checked noise law.

    Parameters
    ----------
    left, right : _Polynomial
        The two factors in common global Normal coordinates.
    ring : _PolynomialRing
        The polynomial ring and moment work meter.

    Returns
    -------
    Fraction
        The exact product expectation.
    """
    ring.spend(len(left) * len(right) * len(ring.zero))
    return _gaussian_expectation(ring.multiply(left, right), ring)


def audit_mixed_site_gradient_moments(
    module: QiecModule,
    computation: ComputationId,
    arguments: tuple[int | Fraction, ...],
    direction: tuple[int | Fraction, ...],
    policies: tuple[SiteEstimator, ...],
    *,
    max_paths: int = 4096,
    max_sites: int = 64,
    max_source_work: int = 250_000,
    fuel: int = 50_000,
    max_outcomes: int = 4096,
    max_coordinates: int = 128,
    max_degree: int = 64,
    max_moment_work: int = 250_000,
) -> MixedSiteGradientMoments:
    """Audit the finite and Gaussian randomness of a checked mixed estimator.

    The calculation concerns the estimator obtained by fixing the
    canonical Normal inputs with `at_noise` and running the declared
    finite policies, then averaging under independent standard Normals.
    It includes Gaussian variability at fixed finite choices. The
    integrated convenience sampler has already averaged out that noise.

    Each finite action is rational-linear in its leaf pairs since the
    checked probabilities and their tangents are noise-independent.
    Replaying the actual scalar interpreter on every monomial coefficient
    thus recovers the full polynomial action for each checked script.
    Gaussian moments give its conditional and joint moments exactly.

    Parameters
    ----------
    module : QiecModule
        The checked source module.
    computation : ComputationId
        The named entry on one nominal Random row.
    arguments, direction : tuple[int or Fraction, ...]
        Exact parameter point and tangent in parameter order.
    policies : tuple[SiteEstimator, ...]
        One explicit estimator policy per reached static site.
    max_paths, max_sites, max_source_work, fuel : int
        The source planner's path, per-path Normal, polynomial work and
        per-replay step limits.
    max_outcomes : int
        The maximum number of complete finite estimator scripts.
    max_coordinates : int
        The maximum total Normal coordinate width.
    max_degree : int
        The maximum bound on a moment product's total degree. At most
        half this value is allowed in any individual leaf term.
    max_moment_work : int
        Independent limit covering both finite and coefficient replays,
        tree construction, coordinate rebasing and Gaussian products.
        Each tree replay is conservatively charged its full node count.

    Returns
    -------
    MixedSiteGradientMoments
        The joint population moments with the checked law and work counts.

    Raises
    ------
    ValueError
        If a bound or exact input is malformed.
    JvpUnsupported
        If the checked source or policies leave the mixed fragment.
    JvpBoundaryError
        If a reached comparison hits an active equality boundary.
    JvpLimit
        If a source, estimator, degree, work or coefficient bound is exceeded.
    RuntimeError
        If symbolic replay disagrees with the checked source.
    """
    for name, limit in (
        ("max_outcomes", max_outcomes),
        ("max_coordinates", max_coordinates),
        ("max_degree", max_degree),
        ("max_moment_work", max_moment_work),
    ):
        _validate_limit(name, limit)
    if max_degree > _MAX_DEGREE:
        raise ValueError(f"mixed moment degree limit cannot exceed {_MAX_DEGREE}")
    point = tuple(map(_fraction, arguments))
    tangent = tuple(map(_fraction, direction))
    policies = tuple(policies)
    source = plan_mixed_site_gradient(
        module,
        computation,
        point,
        tangent,
        policies,
        max_paths=max_paths,
        max_sites=max_sites,
        max_work=max_source_work,
        fuel=fuel,
    )
    width = len(source.normal_visits)
    if width > max_coordinates:
        raise JvpLimit(f"mixed moments exceed {max_coordinates} Normal coordinates")
    if width > max_moment_work:
        raise JvpLimit("mixed moment work cannot cover its Normal coordinate width")
    ring = _PolynomialRing(width, max_moment_work)
    nodes = source.finite.replays

    def charge_replay() -> None:
        """Charge the maximum node visits of another finite replay."""
        ring.spend(nodes)

    try:
        coefficients, degree = _coordinate_coefficients(source, ring, max_degree)
        outcomes, replays, mean = _estimator_outcomes(
            source.finite,
            max_outcomes,
            audit="mixed moment audit",
            charge_replay=charge_replay,
        )
        by_script: list[tuple[_Polynomial, _Polynomial]] = [({}, {}) for _ in outcomes]
        branches = {visit.prefix: visit for visit in source.finite.visits}
        leaves = tuple(path.prefix for path in source.normal_paths)
        for powers, values in coefficients.items():
            ring.spend(nodes)
            records: dict[tuple[bool, ...], ExactJvp | BernoulliVisit] = {
                **branches,
                **{prefix: values.get(prefix, _ZERO) for prefix in leaves},
            }
            tree, _ = _assemble_finite_tree(records)
            for atom, (v, d) in zip(outcomes, by_script, strict=True):
                charge_replay()
                pair = _replay_coefficients(tree, atom)
                ring.accumulate(v, powers, pair.value)
                ring.accumulate(d, powers, pair.tangent)

        var_v = var_d = cov = Fraction(0)
        for atom, (v, d) in zip(outcomes, by_script, strict=True):
            conditional = ExactJvp(
                _gaussian_expectation(v, ring), _gaussian_expectation(d, ring)
            )
            if conditional != atom.estimate:
                raise RuntimeError(
                    "mixed moment conditional mean disagrees with the checked estimator"
                )
            v = ring.add(v, {ring.zero: mean.value}, sign=-1)
            d = ring.add(d, {ring.zero: mean.tangent}, sign=-1)
            p = atom.probability
            var_v += p * _gaussian_product(v, v, ring)
            var_d += p * _gaussian_product(d, d, ring)
            cov += p * _gaussian_product(v, d, ring)
            _bound(var_v, var_d, cov)
    except PolynomialLawLimit as error:
        raise JvpLimit(f"mixed moment expansion: {error}") from error

    return MixedSiteGradientMoments(
        module,
        source,
        point,
        tangent,
        policies,
        mean,
        var_v,
        var_d,
        cov,
        outcomes,
        degree,
        max_moment_work - ring.remaining,
        replays,
        len(outcomes) * len(coefficients),
    )


__all__ = ["MixedSiteGradientMoments", "audit_mixed_site_gradient_moments"]
