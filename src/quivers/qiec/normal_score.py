"""Locally dominated score derivatives for one scalar Normal draw."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from quivers.qiec._random_site_graph import (
    _check_first_order_graph,
    _random_computation,
)
from quivers.qiec.contracts import Condition, DerivativeSemantics, SiteEstimator
from quivers.qiec.differentiation import (
    ExactJvp,
    JvpLimit,
    JvpUnsupported,
    _bound,
    _fraction,
)
from quivers.qiec.evaluator import FuelExhaustedError
from quivers.qiec.identifiers import ComputationId, SiteId
from quivers.qiec.laws import _validate_limit
from quivers.qiec.module import QiecModule
from quivers.qiec.normal_pathwise import (
    NormalVisit,
    _check_request,
    _evaluate_terms,
    _gaussian_expectation,
    _NoiseDual,
    _NormalEvaluator,
    _Terms,
)
from quivers.qiec.polynomial_laws import (
    PolynomialLawLimit,
    _Polynomial,
    _PolynomialRing,
)


@dataclass(frozen=True, slots=True)
class NormalScorePlan:
    """The exact and pointwise actions of a checked single-draw score estimator.

    Parameters
    ----------
    computation : ComputationId
        The named source entry.
    exact : ExactJvp
        The exact expected return and its directional derivative.
    visit : NormalVisit
        The checked Normal occurrence, including its address and positive scale.
    primal, tangent : _Terms
        The return and score estimator as sparse polynomials of standard-normal
        noise. The tangent includes the direct derivative of the continuation.
    source_steps, polynomial_work : int
        The reference source steps and sparse arithmetic work used by the plan.
    """

    computation: ComputationId
    exact: ExactJvp
    visit: NormalVisit
    primal: _Terms
    tangent: _Terms
    source_steps: int
    polynomial_work: int

    @property
    def domination(self) -> Condition:
        """Record the established local Gaussian domination condition.

        Returns
        -------
        Condition
            The full-support and integrable derivative bound used by the score action.
        """
        return Condition(
            name="normal-polynomial-domination",
            statement=(
                "The draw has support R throughout a neighborhood with scale bounded "
                "away from zero. The payoff times the density and its directional "
                "derivative admit integrable polynomial times Gaussian bounds there."
            ),
        )

    @property
    def derivative_semantics(self) -> DerivativeSemantics:
        """Record the unbiased native action at the addressed score site.

        Returns
        -------
        DerivativeSemantics
            The checked score estimator for the site's nominal identity.
        """
        return DerivativeSemantics.estimated(
            SiteEstimator(site=self.visit.site, estimator="score")
        )

    def at_noise(self, noise: int | Fraction) -> ExactJvp:
        """Evaluate the return and score estimator at one fixed noise draw.

        Parameters
        ----------
        noise : int or Fraction
            A scalar coordinate in the standard-normal base space.

        Returns
        -------
        ExactJvp
            The return and one score estimate at that coordinate. The `exact`
            field integrates these actions against the standard normal law.

        Raises
        ------
        ValueError
            If the coordinate is invalid.
        JvpLimit
            If the coefficient bound is exceeded.
        """
        coordinate = _fraction(noise)
        _bound(coordinate)
        return ExactJvp(
            _evaluate_terms(self.primal, (coordinate,)),
            _evaluate_terms(self.tangent, (coordinate,)),
        )


def _score_log_density(
    ring: _PolynomialRing,
    location_tangent: Fraction,
    scale: Fraction,
    scale_tangent: Fraction,
    noise: _Polynomial,
) -> _Polynomial:
    """Differentiate the Normal log density at a fixed physical draw.

    Parameters
    ----------
    ring
        The checked polynomial operations and their remaining work budget.
    location_tangent
        The directional action of the Normal mean.
    scale
        The positive scale.
    scale_tangent
        The directional action of the scale.
    noise
        The standardized physical draw in the polynomial ring.

    Returns
    -------
    _Polynomial
        The likelihood-ratio contribution at the fixed draw.
    """
    centered_square = ring.add(
        ring.multiply(noise, noise), {ring.zero: Fraction(1)}, -1
    )
    return ring.add(
        ring.scale(noise, location_tangent / scale),
        ring.scale(centered_square, scale_tangent / scale),
    )


class _NormalScoreEvaluator(_NormalEvaluator):
    """Track the log-density derivative independently of the continuation."""

    _method = "score"
    log_density_tangent: _Polynomial | None = None

    def _draw_tangent(
        self,
        _site: SiteId,
        location: _NoiseDual,
        scale: Fraction,
        scale_tangent: Fraction,
        noise: _Polynomial,
    ) -> _Polynomial:
        """Hold the physical draw fixed and record its likelihood action.

        Parameters
        ----------
        _site
            The nominal draw whose fixed-noise action is being computed.
        location
            The polynomial location and its directional action.
        scale
            The positive scale of the draw.
        scale_tangent
            The directional action of the scale.
        noise
            The standard Normal coordinate as a polynomial.

        Returns
        -------
        _Polynomial
            The zero tangent of the fixed draw.
        """
        self.log_density_tangent = _score_log_density(
            self.ring, self.constant(location.tangent), scale, scale_tangent, noise
        )
        return {}


def plan_normal_score(
    module: QiecModule,
    computation: ComputationId,
    arguments: tuple[int | Fraction, ...],
    direction: tuple[int | Fraction, ...],
    policies: tuple[SiteEstimator, ...],
    *,
    max_work: int = 65_536,
    fuel: int = 65_536,
) -> NormalScorePlan:
    """License a scalar Normal score estimator at an exact input point.

    The single reached, unplated Normal draw has full real support at every
    positive scale. Comparisons must be locally stable and independent of the
    draw. The return and its fixed-draw derivative are polynomials of the drawn
    value whose coefficients are smooth in a neighborhood of the input. The
    location, scale and their derivatives are bounded on a smaller closed
    neighborhood where the scale is bounded away from zero. The payoff times
    the density and its parameter derivative thus admit polynomial times
    Gaussian envelopes with integrable tails on that neighborhood.

    Parameters
    ----------
    module : QiecModule
        The checked source module and its nominal requests.
    computation : ComputationId
        The scalar real entry with one Random instance.
    arguments, direction : tuple[int or Fraction, ...]
        The exact parameter point and directional tangent in source order.
    policies : tuple[SiteEstimator, ...]
        One explicit score policy for the reached static site.
    max_work : int
        Maximum sparse arithmetic and moment work.
    fuel : int
        Maximum reference steps for the source replay.

    Returns
    -------
    NormalScorePlan
        The exact expected JVP and the pointwise likelihood-ratio action.

    Raises
    ------
    ValueError
        If the entry, input vectors or resource bounds are invalid.
    JvpUnsupported
        If the source fails the score licence checks.
    JvpBoundaryError
        If a decision is at an input-dependent equality boundary.
    JvpLimit
        If the source needs a second coordinate or exceeds an execution bound.
    """
    _validate_limit("max_work", max_work)
    _validate_limit("fuel", fuel)
    registry, owner = _random_computation(module, computation, "Normal score")
    if not len(arguments) == len(direction) == len(owner.parameters):
        raise ValueError("arguments and direction must match the computation's arity")
    if len(policies) != 1 or policies[0].estimator != "score":
        raise JvpUnsupported(
            "Normal score estimation needs exactly one explicit score policy"
        )
    _check_first_order_graph(
        module, owner, "Normal score", _check_request, require_acyclic=True
    )
    ring = _PolynomialRing(1, max_work)
    evaluator = _NormalScoreEvaluator(module, fuel, ring, frozenset({policies[0].site}))
    environment = {
        parameter: evaluator.input(_fraction(value), _fraction(tangent), parameter=True)
        for parameter, value, tangent in zip(
            owner.parameters, arguments, direction, strict=True
        )
    }
    try:
        result = evaluator.evaluate_validated(owner.body, registry, environment)
        assert isinstance(result, _NoiseDual)
        if evaluator.log_density_tangent is None:
            raise JvpUnsupported("Normal score estimation needs one reached draw")
        tangent = ring.add(
            result.tangent, ring.multiply(result.primal, evaluator.log_density_tangent)
        )
        exact = ExactJvp(
            _gaussian_expectation(result.primal, ring),
            _gaussian_expectation(tangent, ring),
        )
    except FuelExhaustedError as error:
        raise JvpLimit(
            f"Normal score run exceeded its step budget of {fuel}"
        ) from error
    except PolynomialLawLimit as error:
        raise JvpLimit(f"Normal score expansion: {error}") from error
    return NormalScorePlan(
        computation,
        exact,
        evaluator.visits[0],
        tuple(sorted(result.primal.items())),
        tuple(sorted(tangent.items())),
        evaluator._steps,
        max_work - ring.remaining,
    )


__all__ = ["NormalScorePlan", "plan_normal_score"]
