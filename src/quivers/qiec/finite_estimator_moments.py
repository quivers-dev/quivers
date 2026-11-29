"""Exact moments of the randomness used by a checked Bernoulli estimator."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from fractions import Fraction
from random import Random

from quivers.qiec._finite_choices import _choose_position, _selector_probabilities
from quivers.qiec._random_site_graph import _Address

from quivers.qiec.bernoulli_estimators import (
    BernoulliGradientPlan,
    BernoulliScoreDraw,
    BernoulliVisit,
    BernoulliWeakSelector,
    _interpret,
    plan_bernoulli_gradient,
)
from quivers.qiec.contracts import DerivativeSemantics, SiteEstimator
from quivers.qiec.differentiation import (
    ExactJvp,
    JvpLimit,
    JvpUnsupported,
    _bound,
    _fraction,
)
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


@dataclass(frozen=True, slots=True)
class BernoulliChoiceKey:
    """Identify one stochastic estimator choice in the original source tree.

    Parameters
    ----------
    address : tuple
        The complete canonical request address.
    prefix : tuple of bool
        The preceding source choices at this visit. Two virtual arms may
        use the same request address at different source prefixes.
    """

    address: _Address
    prefix: tuple[bool, ...]

    def __post_init__(self) -> None:
        """Check the exact address and source-prefix carriers.

        Raises
        ------
        ValueError
            If an address or source-prefix token has an invalid type.
        """
        address = self.address
        if type(address) is not tuple or len(address) != 3:
            raise ValueError("a Bernoulli choice needs a canonical request address")
        site, frames, shots = address
        if (
            type(site) is not str
            or not site
            or type(frames) is not tuple
            or any(
                type(frame) is not tuple
                or len(frame) != 2
                or type(frame[0]) is not str
                or type(frame[1]) not in (str, int)
                for frame in frames
            )
            or type(shots) is not tuple
            or any(type(shot) is not int or shot < 0 for shot in shots)
        ):
            raise ValueError("a Bernoulli choice needs a canonical request address")
        if type(self.prefix) is not tuple or any(
            type(bit) is not bool for bit in self.prefix
        ):
            raise ValueError(
                "a Bernoulli choice source prefix must contain Boolean outcomes"
            )


@dataclass(frozen=True, slots=True)
class ConditionalBernoulliEstimatorOutcome:
    """One observation of the retained choices and its conditional action.

    Parameters
    ----------
    choices : tuple of bool or None
        The choices in the requested order. None records that the
        original script did not reach this stochastic occurrence.
    probability : Fraction
        The total probability of complete scripts with this observation.
    estimate : ExactJvp
        The exact conditional means of the original value and action.
    """

    choices: tuple[bool | None, ...]
    probability: Fraction
    estimate: ExactJvp


@dataclass(frozen=True, slots=True)
class FiniteConditionalBernoulliEstimator:
    """An exact conditional estimator law over checked addressed scripts.

    Parameters
    ----------
    source : FiniteBernoulliEstimatorMoments
        The original checked point, direction, policies and complete law.
    retained : tuple of BernoulliChoiceKey
        The ordering of the observed choice coordinates.
    outcomes : tuple of ConditionalBernoulliEstimatorOutcome
        The complete marginal law of retained observations.
    value_variance, tangent_variance : Fraction
        The population variances of the two conditional estimates.
    covariance : Fraction
        The signed covariance of those estimates.
    projection_work : int
        Retention positions, script choices, observation cells and
        normalization, moment and sampling rows charged after source auditing.
    selector_probabilities : tuple of Fraction
        The internal exact categorical sampler's sequential probabilities.
    """

    source: FiniteBernoulliEstimatorMoments = field(repr=False)
    retained: tuple[BernoulliChoiceKey, ...]
    outcomes: tuple[ConditionalBernoulliEstimatorOutcome, ...]
    value_variance: Fraction
    tangent_variance: Fraction
    covariance: Fraction
    projection_work: int
    selector_probabilities: tuple[Fraction, ...] = field(repr=False)

    @property
    def mean(self) -> ExactJvp:
        """Read the preserved joint mean at the checked point.

        Returns
        -------
        ExactJvp
            The original expected value and directional derivative.
        """
        return self.source.mean

    @property
    def semantics(self) -> DerivativeSemantics:
        """Report the original site policies and exact zero pointwise bias.

        Returns
        -------
        DerivativeSemantics
            An unbiased estimate of the original objective's derivative
            at this point and direction.
        """
        return DerivativeSemantics.estimated(*self.source.source.policies)

    def sample(
        self, *, seed: int | None = None
    ) -> ConditionalBernoulliEstimatorOutcome:
        """Draw a retained observation from its exact marginal law.

        Parameters
        ----------
        seed : int or None
            An optional seed for the exact categorical sampler.

        Returns
        -------
        ConditionalBernoulliEstimatorOutcome
            The observation, marginal probability and conditional action.
        """
        return self.outcomes[
            _choose_position(self.selector_probabilities, Random(seed))
        ]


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
    variance_value, variance_tangent, covariance = _moments(outcomes, mean)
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


def _moments(
    outcomes: tuple[
        BernoulliEstimatorOutcome | ConditionalBernoulliEstimatorOutcome, ...
    ],
    mean: ExactJvp,
) -> tuple[Fraction, Fraction, Fraction]:
    """Read two variances and a covariance from a positive exact atom law.

    Parameters
    ----------
    outcomes : tuple
        The finite atoms with their weighted actions.
    mean : ExactJvp
        The already checked joint mean.

    Returns
    -------
    tuple of Fraction
        The two variances and their signed covariance in order.
    """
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
    return variance_value, variance_tangent, covariance


def audit_conditioned_bernoulli_gradient(
    module: QiecModule,
    computation: ComputationId,
    arguments: tuple[int | Fraction, ...],
    direction: tuple[int | Fraction, ...],
    policies: tuple[SiteEstimator, ...],
    *,
    retain: tuple[BernoulliChoiceKey, ...],
    max_projection_work: int = 250_000,
    max_outcomes: int = 4096,
    max_paths: int = 4096,
    fuel: int = 50_000,
    omit_independent_cost: bool = False,
) -> FiniteConditionalBernoulliEstimator:
    """Condition a checked finite estimator on selected source choices.

    The original source and the mixed estimator are audited exactly. Two
    complete scripts have the same observation when each retained
    addressed choice has the same outcome or is absent in both. The new
    law gives each observation its total script probability and averages
    the original value and directional estimate within that observation.

    Both means are unchanged. The covariance reduction is positive
    semidefinite by the finite conditional variance identity, so the
    variance of every linear combination of the two estimates can only
    decrease. Conditional actions average the actual original gradient
    estimates. Differentiating a conditional value would in general
    require derivatives of its conditional law and answers a separate
    question.

    Parameters
    ----------
    module : QiecModule
        The checked source module.
    computation : ComputationId
        The ordinary scalar entry being differentiated.
    arguments, direction : tuple of int or Fraction
        The exact parameter point and directional inputs in source order.
    policies : tuple of SiteEstimator
        The checked policies for all reached source sites.
    retain : tuple of BernoulliChoiceKey
        Distinct original stochastic choices to keep, in observation order.
        Empty retention gives the deterministic unconditional mean.
    max_projection_work : int
        The bound on post-audit projection cells and row operations.
        This counts positions and rows, excluding exact rational bit
        work, address size and dictionary collision costs.
    max_outcomes, max_paths, fuel : int
        Bounds of the existing complete-script and checked-source audit.
    omit_independent_cost : bool
        Use the original audit's checked single-site score omission.

    Returns
    -------
    FiniteConditionalBernoulliEstimator
        The exact projected law and its preserved mean and covariance.

    Raises
    ------
    ValueError
        If retained keys, inputs or bounds are malformed.
    JvpUnsupported
        If retention names a choice outside the stochastic estimator law
        or the source leaves the checked fragment.
    JvpBoundaryError
        If the original source reaches a comparison boundary.
    JvpLimit
        If a source, script, arithmetic or projection limit is exceeded.
    RuntimeError
        If the checked scripts or derived law violate their invariants.
    """
    _validate_limit("max_projection_work", max_projection_work)
    if type(retain) is not tuple:
        raise ValueError("retention requires a tuple of checked Bernoulli choice keys")
    work = len(retain)
    if work > max_projection_work:
        raise JvpLimit("conditional Bernoulli projection work limit exhausted")
    if any(type(key) is not BernoulliChoiceKey for key in retain):
        raise ValueError("retention requires a tuple of checked Bernoulli choice keys")
    positions = {(key.address, key.prefix): index for index, key in enumerate(retain)}
    if len(positions) != len(retain):
        raise ValueError("retained Bernoulli choice keys must be distinct")

    source = audit_bernoulli_gradient_moments(
        module,
        computation,
        arguments,
        direction,
        policies,
        max_outcomes=max_outcomes,
        max_paths=max_paths,
        fuel=fuel,
        omit_independent_cost=omit_independent_cost,
    )
    seen: set[int] = set()
    masses: dict[tuple[bool | None, ...], tuple[Fraction, Fraction, Fraction]] = {}
    for outcome in source.outcomes:
        work += len(outcome.decisions) + len(retain) + 1
        if work > max_projection_work:
            raise JvpLimit("conditional Bernoulli projection work limit exhausted")
        observed: list[bool | None] = [None] * len(retain)
        for decision in outcome.decisions:
            index = positions.get((decision.visit.address, decision.visit.prefix))
            if index is None:
                continue
            if observed[index] is not None:
                raise RuntimeError(
                    "a retained choice occurs twice in one checked script"
                )
            observed[index] = decision.choice
            seen.add(index)
        key = tuple(observed)
        mass, value, action = masses.get(key, (Fraction(), Fraction(), Fraction()))
        p = outcome.probability
        total = (
            mass + p,
            value + p * outcome.estimate.value,
            action + p * outcome.estimate.tangent,
        )
        _bound(*total)
        masses[key] = total
    if len(seen) != len(retain):
        missing = next(key for i, key in enumerate(retain) if i not in seen)
        raise JvpUnsupported(
            f"retained choice is absent from the stochastic estimator law: {missing!r}"
        )

    work += 3 * len(masses)
    if work > max_projection_work:
        raise JvpLimit("conditional Bernoulli projection work limit exhausted")
    outcomes = []
    mass = value = action = Fraction()
    for key, (p, weighted_value, weighted_action) in masses.items():
        estimate = ExactJvp(weighted_value / p, weighted_action / p)
        mass += p
        value += p * estimate.value
        action += p * estimate.tangent
        _bound(mass, value, action, estimate.value, estimate.tangent)
        outcomes.append(ConditionalBernoulliEstimatorOutcome(key, p, estimate))
    if mass != 1 or ExactJvp(value, action) != source.mean:
        raise RuntimeError(
            "conditional Bernoulli projection did not preserve the checked mean"
        )
    rows = tuple(outcomes)
    vv, vt, cov = _moments(rows, source.mean)
    difference_vv, difference_vt, difference_cov = (
        source.value_variance - vv,
        source.tangent_variance - vt,
        source.covariance - cov,
    )
    _bound(difference_vv, difference_vt, difference_cov)
    if (
        min(difference_vv, difference_vt) < 0
        or difference_vv * difference_vt < difference_cov**2
    ):
        raise RuntimeError(
            "conditional Bernoulli covariance reduction is not positive semidefinite"
        )

    return FiniteConditionalBernoulliEstimator(
        source,
        retain,
        rows,
        vv,
        vt,
        cov,
        work,
        _selector_probabilities(tuple(row.probability for row in rows)),
    )


__all__ = [
    "BernoulliChoiceKey",
    "BernoulliEstimatorOutcome",
    "ConditionalBernoulliEstimatorOutcome",
    "FiniteBernoulliEstimatorMoments",
    "FiniteConditionalBernoulliEstimator",
    "audit_bernoulli_gradient_moments",
    "audit_conditioned_bernoulli_gradient",
]
