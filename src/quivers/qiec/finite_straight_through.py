"""Exact pointwise bias of one checked straight-through Bernoulli site."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from fractions import Fraction

from quivers.qiec.bernoulli_estimators import (
    BernoulliBranch,
    BernoulliGradientPlan,
    plan_bernoulli_gradient,
)
from quivers.qiec.contracts import (
    BiasBound,
    DerivativeSemantics,
    Rational,
    SiteEstimator,
    Unbiased,
)
from quivers.qiec.differentiation import (
    ExactJvp,
    JvpUnsupported,
    _bound,
    _fraction,
    exact_jvp,
)
from quivers.qiec.finite_estimator_moments import (
    BernoulliEstimatorOutcome,
    _estimator_outcomes,
)
from quivers.qiec.identifiers import ComputationId
from quivers.qiec.module import QiecModule


@dataclass(frozen=True, slots=True)
class FiniteStraightThroughBernoulliAudit:
    """The hard draw law and the pointwise bias of its declared surrogate.

    Parameters
    ----------
    module : QiecModule
        The checked module containing the source and the real extension.
    source : BernoulliGradientPlan
        The exact addressed source and its original hard draw sampler.
    policy : SiteEstimator
        The explicit straight-through policy for the source's draw.
    extension : str
        The closed scalar computation extending the Boolean branches.
    point, direction : tuple of Fraction
        The checked source point and direction in parameter order.
    mean : ExactJvp
        The exact mean value and mean straight-through derivative.
    signed_bias : Fraction
        The mean estimated tangent minus the exact source tangent.
    outcomes : tuple of BernoulliEstimatorOutcome
        The complete finite law of hard choices and surrogate tangents.
    """

    module: QiecModule = field(repr=False)
    source: BernoulliGradientPlan = field(repr=False)
    policy: SiteEstimator
    extension: str
    point: tuple[Fraction, ...]
    direction: tuple[Fraction, ...]
    mean: ExactJvp
    signed_bias: Fraction
    outcomes: tuple[BernoulliEstimatorOutcome, ...]

    @property
    def semantics(self) -> DerivativeSemantics:
        """Report the derivative semantics for this point and direction.

        Returns
        -------
        DerivativeSemantics
            The declared site policy and the exact absolute bias bound.
        """
        bias = (
            BiasBound(bound=Rational.of(abs(self.signed_bias)))
            if self.signed_bias
            else Unbiased()
        )
        return DerivativeSemantics.estimated(self.policy, bias=bias)

    def sample(self, *, seed: int | None = None) -> BernoulliEstimatorOutcome:
        """Draw from the original addressed law and return its audited atom.

        Parameters
        ----------
        seed : int or None
            An optional seed for the existing exact integer sampler.

        Returns
        -------
        BernoulliEstimatorOutcome
            The hard choice, its original occurrence and the surrogate action.
        """
        decisions = self.source.sample(seed=seed).draws
        return next(row for row in self.outcomes if row.decisions == decisions)


def audit_straight_through_bernoulli_gradient(
    module: QiecModule,
    computation: ComputationId,
    arguments: tuple[int | Fraction, ...],
    direction: tuple[int | Fraction, ...],
    policy: SiteEstimator,
    *,
    extension: str,
    fuel: int = 50_000,
) -> FiniteStraightThroughBernoulliAudit:
    """Audit one hard Bernoulli draw with a declared real extension.

    At each hard outcome, the extension receives that outcome as zero or
    one followed by the original source arguments. Its value and tangent
    at fixed choice must match the corresponding source leaf. The policy
    then passes the probability tangent to the extension's first input.
    The original source sampler still selects the hard outcome.

    Parameters
    ----------
    module : QiecModule
        The module owning both checked computations.
    computation : ComputationId
        The scalar source with one reached Bernoulli draw.
    arguments, direction : tuple of int or Fraction
        The point and directional seed of the source's parameters.
    policy : SiteEstimator
        The explicit straight-through policy naming the one source site.
    extension : str
        The closed real computation taking the extra first coordinate.
    fuel : int
        The ordinary reference step bound per source replay or extension
        evaluation. The audit enumerates two hard scripts and checks the
        extension twice for each outcome.

    Returns
    -------
    FiniteStraightThroughBernoulliAudit
        The original law, biased mean and exact signed pointwise bias.

    Raises
    ------
    ValueError
        If the policy or other inputs are malformed.
    JvpUnsupported
        If the source or extension leaves the checked scalar fragment,
        or the extension changes the fixed-choice value or tangent.
    JvpBoundaryError
        If a reached input-dependent comparison lies on its boundary.
    JvpLimit
        If source paths, fuel or the exact coefficient bound is exceeded.
    """
    if not isinstance(policy, SiteEstimator) or policy.estimator != "straight-through":
        raise ValueError("the audit requires an explicit straight-through site policy")
    point, seed = tuple(map(_fraction, arguments)), tuple(map(_fraction, direction))
    source = plan_bernoulli_gradient(
        module,
        computation,
        point,
        seed,
        (SiteEstimator(site=policy.site, estimator="score"),),
        max_paths=2,
        fuel=fuel,
    )
    tree = source.tree
    if (
        not isinstance(tree, BernoulliBranch)
        or not isinstance(tree.no, ExactJvp)
        or not isinstance(tree.yes, ExactJvp)
    ):
        raise JvpUnsupported("straight-through requires one reached Bernoulli draw")
    scripts, _, _ = _estimator_outcomes(source, 2, audit="straight-through audit")
    outcomes: list[BernoulliEstimatorOutcome] = []
    mean_tangent = Fraction(0)
    for script in scripts:
        (draw,) = script.decisions
        branch = tree.yes if draw.choice else tree.no
        extended_point = (int(draw.choice), *point)
        fixed = exact_jvp(module, extension, extended_point, (0, *seed), fuel=fuel)
        if fixed != branch:
            raise JvpUnsupported(
                "straight-through extension changes a fixed-choice value or tangent"
            )
        estimated = exact_jvp(
            module, extension, extended_point, (tree.visit.tangent, *seed), fuel=fuel
        )
        outcomes.append(
            replace(script, estimate=ExactJvp(branch.value, estimated.tangent))
        )
        mean_tangent += script.probability * estimated.tangent
        _bound(mean_tangent)
    bias = mean_tangent - source.exact.tangent
    _bound(bias)
    return FiniteStraightThroughBernoulliAudit(
        module,
        source,
        policy,
        extension,
        point,
        seed,
        ExactJvp(source.exact.value, mean_tangent),
        bias,
        tuple(outcomes),
    )


__all__ = [
    "FiniteStraightThroughBernoulliAudit",
    "audit_straight_through_bernoulli_gradient",
]
