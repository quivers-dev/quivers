"""A finite Bernoulli choice between a scalar return and a continuous Normal payoff."""

from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction

from quivers.qiec._random_site_graph import _random_computation
from quivers.qiec.bernoulli_estimators import (
    BernoulliGradientPlan,
    BernoulliVisit,
    _assemble_finite_tree,
    _check_request as _check_bernoulli,
)
from quivers.qiec.contracts import SiteEstimator
from quivers.qiec.differentiation import ExactJvp, JvpUnsupported, _bound
from quivers.qiec.identifiers import ComputationId
from quivers.qiec.laws import _validate_limit
from quivers.qiec.mixed_site_gradients import plan_mixed_site_gradient
from quivers.qiec.module import NamedComputation, QiecModule
from quivers.qiec.normal_pathwise import _check_request as _check_normal
from quivers.qiec.normal_piecewise_pathwise import (
    NormalPiecewisePathwisePlan,
    NormalTailMoment,
    plan_normal_piecewise_pathwise,
)
from quivers.qiec.terms import Bind, Call, If, Perform, Return, Var


@dataclass(frozen=True, slots=True)
class MixedPiecewisePathwisePlan:
    """A checked Bernoulli mixture with one continuous Normal payoff.

    Parameters
    ----------
    computation : ComputationId
        The actual mixed source entry.
    choice : BernoulliVisit
        Its single original addressed Bernoulli request and probability.
    active_when : bool
        The choice that invokes the Normal payoff.
    inactive : ExactJvp
        The other branch's scalar return and directional derivative.
    normal : NormalPiecewisePathwisePlan
        The certified called payoff with the Normal request's full address
        in this mixture.
    expected_value, expected_tangent : NormalTailMoment
        The integrated mixture mean and derivative in exact symbolic form.
    source_steps : int
        Reference steps for the finite replay up through the original Normal
        request and the inactive return. The separate affine proof uses its
        own work budget.
    """

    computation: ComputationId
    choice: BernoulliVisit
    active_when: bool
    inactive: ExactJvp
    normal: NormalPiecewisePathwisePlan
    expected_value: NormalTailMoment
    expected_tangent: NormalTailMoment
    source_steps: int

    def at_noise(self, noise: tuple[int | Fraction, ...]) -> BernoulliGradientPlan:
        """Apply the ordinary finite estimator at a fixed Normal coordinate.

        Parameters
        ----------
        noise : tuple of int or Fraction
            The one fixed standard Normal coordinate.

        Returns
        -------
        BernoulliGradientPlan
            The exact rational conditional expectation and finite estimator.

        Raises
        ------
        ValueError
            If the input lacks one exact Normal coordinate.
        JvpBoundaryError
            If the fixed noise reaches the Normal payoff boundary.
        JvpLimit
            If a coefficient exceeds its exact bound.
        """
        records = {
            (): self.choice,
            (self.active_when,): self.normal.at_noise(noise),
            (not self.active_when,): self.inactive,
        }
        tree, exact = _assemble_finite_tree(records)
        _bound(exact.value, exact.tangent)
        return BernoulliGradientPlan(
            self.computation,
            exact,
            (SiteEstimator(site=self.choice.site, estimator=self.choice.estimator),),
            (self.choice,),
            2,
            self.source_steps,
            tree,
        )


def _normal_branch(
    module: QiecModule, owner: NamedComputation
) -> tuple[bool, NamedComputation, Bind]:
    """Locate the original direct choice and its terminal Normal callee.

    Parameters
    ----------
    module : QiecModule
        The validated source with both computations.
    owner : NamedComputation
        The selected scalar entry on the nominal Random row.

    Returns
    -------
    tuple
        The active choice, its exact callee and the callee's first draw binding.

    Raises
    ------
    JvpUnsupported
        If the rooted graph leaves the bounded direct-call fragment.
    """
    body = owner.body
    if (
        not isinstance(body, Bind)
        or not isinstance(body.first, Perform)
        or not isinstance(branch := body.then, If)
        or branch.condition != Var(local=body.binder)
    ):
        raise JvpUnsupported(
            "mixed piecewise pathwise needs one direct Bernoulli guard"
        )
    instance = owner.type.effects.entries[0].instance
    _check_bernoulli(body.first.request, instance)
    if isinstance(branch.then, Call) and isinstance(branch.otherwise, Return):
        active_when, call = True, branch.then
    elif isinstance(branch.otherwise, Call) and isinstance(branch.then, Return):
        active_when, call = False, branch.otherwise
    else:
        raise JvpUnsupported(
            "mixed piecewise pathwise needs one terminal Normal call and one scalar return"
        )
    callee = next(item for item in module.computations if item.id == call.callee)
    draw = callee.body
    if (
        callee.id == owner.id
        or callee.type.effects != owner.type.effects
        or callee.telescope
        or not isinstance(draw, Bind)
        or not isinstance(draw.first, Perform)
    ):
        raise JvpUnsupported("mixed piecewise pathwise needs an original Normal callee")
    _check_normal(draw.first.request, instance)
    return active_when, callee, draw


def plan_mixed_piecewise_pathwise(
    module: QiecModule,
    computation: ComputationId,
    arguments: tuple[int | Fraction, ...],
    direction: tuple[int | Fraction, ...],
    policies: tuple[SiteEstimator, ...],
    *,
    max_work: int = 65_536,
    max_payoff_work: int = 65_536,
    fuel: int = 65_536,
) -> MixedPiecewisePathwisePlan:
    """License an addressed Bernoulli mixture of a continuous Normal payoff.

    A direct Bernoulli guard in the entry selects one terminal call to
    the checked one-draw piecewise-affine Normal fragment and one pure
    scalar return. The finite probability must be interior. The called
    payoff must agree on its two sides at the literal threshold. Its
    actual call operands determine the Normal location, positive scale,
    and their directional actions. The finite policies apply on
    fixed-noise tapes. The integrated result retains its analytic CDF
    and density terms.

    Parameters
    ----------
    module : QiecModule
        The checked source containing the branch and the actual named payoff.
    computation : ComputationId
        The selected scalar mixed entry with one nominal Random row.
    arguments, direction : tuple of int or Fraction
        Exact parameter values and a direction in the entry's parameter order.
    policies : tuple of SiteEstimator
        One finite policy for the original Bernoulli and one reparam policy
        for the original Normal.
    max_work : int
        The exact polynomial work budget for the finite prefix replay.
    max_payoff_work : int
        The separate polynomial certification budget for the payoff arms.
    fuel : int
        Maximum source steps in each finite prefix replay.

    Returns
    -------
    MixedPiecewisePathwisePlan
        The integrated symbolic result and exact finite fixed-tape action.

    Raises
    ------
    ValueError
        If the selected entry, input vectors, or limits are malformed.
    JvpUnsupported
        If the source, distribution, policy or continuity leaves the fragment.
    JvpLimit
        If replay, proof work, or exact coefficients exceed a bound.
    """
    _validate_limit("max_payoff_work", max_payoff_work)
    _, owner = _random_computation(module, computation, "mixed piecewise pathwise")
    active_when, callee, draw = _normal_branch(module, owner)
    # Stop analysis at the original draw to read the actual call's location,
    # scale and address. Certification below uses the original payoff arms.
    prefix_callee = callee.with_(
        body=draw.with_(then=Return(value=Var(local=draw.binder)))
    )
    prefix = module.with_(
        computations=tuple(
            prefix_callee if item.id == callee.id else item
            for item in module.computations
        )
    )
    probe = plan_mixed_site_gradient(
        prefix,
        computation,
        arguments,
        direction,
        policies,
        max_paths=2,
        max_sites=1,
        max_work=max_work,
        fuel=fuel,
    )
    (choice,) = probe.finite.visits
    (normal_visit,) = probe.normal_visits
    paths = {path.prefix[0]: path.normal for path in probe.normal_paths}
    live, inactive = paths[active_when], paths[not active_when].exact
    visit = normal_visit.visit
    assert normal_visit.prefix == (active_when,) and live.visits == (visit,)
    zero = Fraction()
    normal = plan_normal_piecewise_pathwise(
        module,
        callee.id,
        (dict(live.primal).get((0,), zero), visit.scale),
        (dict(live.tangent).get((0,), zero), visit.scale_tangent),
        tuple(policy for policy in policies if policy.site == visit.site),
        max_work=max_payoff_work,
    )
    assert normal.visit.site == visit.site
    normal = replace(normal, visit=visit)
    mean, tangent = normal.expected_value, normal.expected_tangent
    p = choice.probability if active_when else 1 - choice.probability
    dp = choice.tangent if active_when else -choice.tangent
    b, db = inactive.value, inactive.tangent
    expected = NormalTailMoment(
        mean.argument,
        (1 - p) * b + p * mean.constant,
        p * mean.cdf_coefficient,
        p * mean.density_coefficient,
    )
    derivative = NormalTailMoment(
        mean.argument,
        (1 - p) * db + p * tangent.constant + dp * (mean.constant - b),
        p * tangent.cdf_coefficient + dp * mean.cdf_coefficient,
        p * tangent.density_coefficient + dp * mean.density_coefficient,
    )
    _bound(
        expected.constant,
        expected.cdf_coefficient,
        expected.density_coefficient,
        derivative.constant,
        derivative.cdf_coefficient,
        derivative.density_coefficient,
    )
    return MixedPiecewisePathwisePlan(
        computation,
        choice,
        active_when,
        inactive,
        normal,
        expected,
        derivative,
        probe.finite.source_steps,
    )


__all__ = ["MixedPiecewisePathwisePlan", "plan_mixed_piecewise_pathwise"]
