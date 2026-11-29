"""Exact moments of the randomness used by a checked Bernoulli estimator."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from fractions import Fraction

from quivers.qiec.bernoulli_estimators import (
    BernoulliGradientPlan,
    BernoulliScoreDraw,
    BernoulliVisit,
    BernoulliWeakSelector,
    _interpret,
    plan_bernoulli_gradient,
)
from quivers.qiec.contracts import SiteEstimator
from quivers.qiec.differentiation import ExactJvp, JvpLimit, _bound, _fraction
from quivers.qiec.identifiers import ComputationId
from quivers.qiec.laws import _validate_limit
from quivers.qiec.module import QiecModule


@dataclass(frozen=True, slots=True)
class BernoulliEstimatorOutcome:
    """One atom of the stochastic estimator's finite execution law.

    Parameters
    ----------
    decisions : tuple[BernoulliScoreDraw or BernoulliWeakSelector, ...]
        The actual choices in interpreter order, with their original
        source addresses and source prefixes. An enumerated site makes
        no choice of its own.
    probability : Fraction
        The product of conditional masses along this complete script.
    estimate : ExactJvp
        The returned primal and directional estimates on this script.
    """

    decisions: tuple[BernoulliScoreDraw | BernoulliWeakSelector, ...]
    probability: Fraction
    estimate: ExactJvp


@dataclass(frozen=True, slots=True)
class FiniteBernoulliEstimatorMoments:
    """The exact joint moments of a checked estimator at a supplied point.

    Parameters
    ----------
    module : QiecModule
        The source used to build and check the estimator.
    source : BernoulliGradientPlan
        The addressed source tree and explicit policies. Its replay count
        concerns the construction of that tree.
    point, direction : tuple[Fraction, ...]
        The exact parameter point and direction in source order.
    mean : ExactJvp
        The two means of the enumerated estimator law, equal to the
        checked source expectation and its derivative.
    value_variance, tangent_variance : Fraction
        The population variances of the primal and directional estimates.
    covariance : Fraction
        The signed covariance of those two estimates.
    outcomes : tuple[BernoulliEstimatorOutcome, ...]
        All complete estimator scripts and their positive exact weights.
    estimator_replays : int
        The number of interpreter runs, including those that reached an
        unresolved choice. These runs use the already checked source tree.
    """

    module: QiecModule = field(repr=False)
    source: BernoulliGradientPlan = field(repr=False)
    point: tuple[Fraction, ...]
    direction: tuple[Fraction, ...]
    mean: ExactJvp
    value_variance: Fraction
    tangent_variance: Fraction
    covariance: Fraction
    outcomes: tuple[BernoulliEstimatorOutcome, ...]
    estimator_replays: int


class _NeedEstimatorChoice(Exception):
    """The next stochastic visit requires a new choice in the script.

    Parameters
    ----------
    visit : BernoulliVisit
        The stochastic occurrence reached by the interpreter.
    """

    def __init__(self, visit: BernoulliVisit) -> None:
        super().__init__(visit.address)
        self.visit = visit


def _estimator_outcomes(
    source: BernoulliGradientPlan,
    max_outcomes: int,
    *,
    audit: str,
    charge_replay: Callable[[], None] | None = None,
) -> tuple[tuple[BernoulliEstimatorOutcome, ...], int, ExactJvp]:
    """Enumerate the interpreter's outcomes with exact script masses.

    Parameters
    ----------
    source : BernoulliGradientPlan
        The finite source tree and its independently integrated mean.
    max_outcomes : int
        The maximum number of completed scripts.
    audit : str
        The audit to name if the script budget is exceeded.
    charge_replay : Callable or None
        A caller's work meter, charged before each interpreter run.

    Returns
    -------
    tuple
        The complete outcome law, measured interpreter replays and mean.

    Raises
    ------
    JvpLimit
        If the script budget or exact coefficient bound is exceeded.
    RuntimeError
        If choices are inconsistent with their script, a conditional
        mass is invalid, or the law disagrees with the source mean.
    """
    pending: list[tuple[tuple[bool, ...], Fraction]] = [((), Fraction(1))]
    outcomes: list[BernoulliEstimatorOutcome] = []
    replays = 0
    mass = value = tangent = Fraction(0)
    while pending:
        script, probability = pending.pop()
        decisions: list[BernoulliScoreDraw | BernoulliWeakSelector] = []

        def choose(visit: BernoulliVisit) -> bool:
            """Supply the recorded choice or suspend at the next visit.

            Parameters
            ----------
            visit : BernoulliVisit
                The next stochastic source occurrence.

            Returns
            -------
            bool
                The choice from the supplied script.

            Raises
            ------
            _NeedEstimatorChoice
                If the script ends before this visit.
            """
            position = len(decisions)
            if position == len(script):
                raise _NeedEstimatorChoice(visit)
            choice = script[position]
            if visit.estimator == "measure":
                decisions.append(BernoulliWeakSelector(visit, choice))
            else:
                decisions.append(BernoulliScoreDraw(visit, choice))
            return choice

        if charge_replay is not None:
            charge_replay()
        replays += 1
        try:
            estimate = _interpret(source.tree, choose)
        except _NeedEstimatorChoice as choice:
            if len(outcomes) + len(pending) + 2 > max_outcomes:
                raise JvpLimit(
                    f"{audit} exceeds {max_outcomes} complete estimator scripts"
                ) from None
            p = choice.visit.probability
            if not 0 < p < 1:
                raise RuntimeError(
                    "finite estimator requires positive conditional masses"
                )
            yes, no = probability * p, probability * (1 - p)
            _bound(yes, no)
            pending.extend((((*script, True), yes), ((*script, False), no)))
        else:
            if len(decisions) != len(script):
                raise RuntimeError(
                    "finite estimator did not consume its complete script"
                )
            stochastic = tuple(
                visit for visit in estimate.visits if visit.estimator != "enumerate"
            )
            if tuple(choice.visit for choice in decisions) != stochastic:
                raise RuntimeError(
                    "finite estimator choices disagree with reached visits"
                )
            raw = ExactJvp(estimate.value, estimate.tangent)
            outcomes.append(
                BernoulliEstimatorOutcome(tuple(decisions), probability, raw)
            )
            mass += probability
            value += probability * raw.value
            tangent += probability * raw.tangent
            _bound(mass, value, tangent)
    mean = ExactJvp(value, tangent)
    if mass != 1:
        raise RuntimeError("finite estimator outcome masses must sum to one")
    if mean != source.exact:
        raise RuntimeError("finite estimator mean disagrees with the checked source")
    return tuple(outcomes), replays, mean


def audit_bernoulli_gradient_moments(
    module: QiecModule,
    computation: ComputationId,
    arguments: tuple[int | Fraction, ...],
    direction: tuple[int | Fraction, ...],
    policies: tuple[SiteEstimator, ...],
    *,
    max_outcomes: int = 4096,
    max_paths: int = 4096,
    fuel: int = 50_000,
    omit_independent_cost: bool = False,
) -> FiniteBernoulliEstimatorMoments:
    """Audit the joint moments of a checked finite Bernoulli estimator.

    The source checker requires strictly interior Bernoulli probabilities,
    regular scalar arithmetic and explicit policies for all reached sites.
    The audit enumerates the score draws and weak selectors the sampler
    actually requests. Each request is a new conditional Bernoulli
    choice, including visits in virtual weak branches with the same
    static site. The report gives pointwise moments of this estimator
    law with finite exact arithmetic.

    Parameters
    ----------
    module : QiecModule
        The checked source of the scalar finite estimator.
    computation : ComputationId
        The named entry whose expected value is differentiated.
    arguments, direction : tuple[int or Fraction, ...]
        The exact parameter point and direction in source order.
    policies : tuple[SiteEstimator, ...]
        One policy for each static site reached anywhere in the source tree.
    max_outcomes : int
        The maximum number of complete estimator scripts.
    max_paths, fuel : int
        The independent source path bound and source replay step limit.
    omit_independent_cost : bool
        Request the checked single-site score omission in
        :func:`plan_bernoulli_gradient`. The moments then describe the
        estimator with that omission.

    Returns
    -------
    FiniteBernoulliEstimatorMoments
        The complete estimator law, its checked means and its moments.

    Raises
    ------
    ValueError
        If the point, direction, policies or budget have malformed values.
    JvpUnsupported
        If the source or policies leave the finite checked fragment.
    JvpBoundaryError
        If a reached comparison hits an active equality boundary.
    JvpLimit
        If a source, arithmetic or script bound is exceeded.
    RuntimeError
        If the enumerated law disagrees with the source or interpreter.
    """
    _validate_limit("max_outcomes", max_outcomes)
    point = tuple(map(_fraction, arguments))
    tangent = tuple(map(_fraction, direction))
    source = plan_bernoulli_gradient(
        module,
        computation,
        point,
        tangent,
        policies,
        max_paths=max_paths,
        fuel=fuel,
        omit_independent_cost=omit_independent_cost,
    )
    outcomes, replays, mean = _estimator_outcomes(
        source, max_outcomes, audit="Bernoulli moment audit"
    )
    variance_value = variance_tangent = covariance = Fraction(0)
    for outcome in outcomes:
        dv = outcome.estimate.value - mean.value
        dt = outcome.estimate.tangent - mean.tangent
        p = outcome.probability
        vv, vt, cv = p * dv * dv, p * dt * dt, p * dv * dt
        _bound(vv, vt, cv)
        variance_value += vv
        variance_tangent += vt
        covariance += cv
        _bound(variance_value, variance_tangent, covariance)
    return FiniteBernoulliEstimatorMoments(
        module,
        source,
        point,
        tangent,
        mean,
        variance_value,
        variance_tangent,
        covariance,
        outcomes,
        replays,
    )


__all__ = [
    "BernoulliEstimatorOutcome",
    "FiniteBernoulliEstimatorMoments",
    "audit_bernoulli_gradient_moments",
]
