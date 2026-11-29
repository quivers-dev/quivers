"""Check a variational default against a named Normal objective."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from quivers.qiec._random_site_graph import _random_computation
from quivers.qiec.checking import KernelRegistry
from quivers.qiec.contracts import DerivativeSemantics, SiteEstimator
from quivers.qiec.derivative_rules import _covers
from quivers.qiec.differentiation import JvpLimit, JvpUnsupported, _bound, _fraction
from quivers.qiec.effects import EMPTY_ROW
from quivers.qiec.evaluator import EvaluationError, FuelExhaustedError
from quivers.qiec.identifiers import ComputationId
from quivers.qiec.laws import _validate_limit
from quivers.qiec.module import NamedComputation, QiecModule
from quivers.qiec.normal_pathwise import (
    NormalPathwisePlan,
    _check_request,
    _normal_arguments,
    plan_normal_pathwise,
)
from quivers.qiec.polynomial_laws import PolynomialLawLimit, _PolynomialRing
from quivers.qiec.rational_laws import (
    RationalLawUnsupported,
    _Fraction,
    _RationalEvaluator,
)
from quivers.qiec.terms import Bind, Call, DistributionValue, Perform, Var
from quivers.qiec.types import REAL


@dataclass(frozen=True, slots=True)
class SharedScaleNormalElboPlan:
    """The checked single-particle negative ELBO and its native default.

    Parameters
    ----------
    payoff : ComputationId
        The original named continuation verified against the Normal log ratio.
    policy : SiteEstimator
        The reparameterization default bound to the original guide draw.
    pathwise : NormalPathwisePlan
        The exact integrated and fixed-noise actions of the actual source.
    payoff_work : int
        Exact symbolic operations charged while checking the payoff.
    """

    payoff: ComputationId
    policy: SiteEstimator
    pathwise: NormalPathwisePlan
    payoff_work: int

    @property
    def derivative_semantics(self) -> DerivativeSemantics:
        """Record the unbiased native action for the guide draw.

        Returns
        -------
        DerivativeSemantics
            The selected checked guide-site policy.
        """
        return DerivativeSemantics.estimated(self.policy)


def _check_payoff(
    module: QiecModule,
    registry: KernelRegistry,
    payoff: NamedComputation,
    max_work: int,
    fuel: int,
) -> int:
    """Verify the guarded payoff over the positive shared-scale domain.

    Parameters
    ----------
    module
        The checked owner of the payoff.
    registry
        The module's typed evaluator registry.
    payoff
        The named pure scalar payoff to compare with the Normal identity.
    max_work
        The exact polynomial work budget.
    fuel
        The evaluator step limit for the payoff.

    Returns
    -------
    int
        The polynomial work used by the identity check.

    Raises
    ------
    JvpUnsupported
        If an admitted draw makes the payoff undefined or gives a different value from the shared-scale Normal formula.
    JvpLimit
        If symbolic evaluation or the equality check exceeds its budget.
    """
    ring = _PolynomialRing(4, max_work)
    evaluator = _RationalEvaluator(module, ring, fuel)
    try:
        ring.spend(16)
        symbols = tuple(
            {tuple(int(i == j) for i in range(4)): Fraction(1)} for j in range(4)
        )
        environment = {
            parameter: evaluator.fraction(symbol, evaluator.one)
            for parameter, symbol in zip(payoff.parameters, symbols, strict=True)
        }
        actual = evaluator.evaluate_validated(payoff.body, registry, environment)
        assert isinstance(actual, _Fraction)
        model, guide, scale, draw = symbols
        if not _covers(ring, scale, evaluator.domain()):
            raise JvpUnsupported(
                "the ELBO payoff must be defined at every draw and positive shared scale"
            )
        x_model = ring.add(draw, model, -1)
        x_guide = ring.add(draw, guide, -1)
        numerator = ring.add(
            ring.multiply(x_model, x_model), ring.multiply(x_guide, x_guide), -1
        )
        denominator = ring.scale(ring.multiply(scale, scale), Fraction(2))
        if ring.add(
            ring.multiply(dict(actual.numerator), denominator),
            ring.multiply(numerator, dict(actual.denominator)),
            -1,
        ):
            raise JvpUnsupported("the named payoff differs from the negative ELBO")
    except (FuelExhaustedError, PolynomialLawLimit, RecursionError) as error:
        raise JvpLimit(f"the ELBO payoff check exceeded its budget: {error}") from error
    except (EvaluationError, RationalLawUnsupported) as error:
        raise JvpUnsupported(
            f"the ELBO payoff is outside guarded rational laws: {error}"
        ) from error
    return max_work - ring.remaining


def plan_shared_scale_normal_elbo(
    module: QiecModule,
    computation: ComputationId,
    arguments: tuple[int | Fraction, ...],
    direction: tuple[int | Fraction, ...],
    *,
    objective: object,
    policies: tuple[SiteEstimator, ...] = (),
    max_payoff_work: int = 65_536,
    max_work: int = 65_536,
    fuel: int = 65_536,
) -> SharedScaleNormalElboPlan:
    """Check the default estimate for a one-latent shared-scale Normal ELBO.

    The source has three Real inputs in model-location, guide-location,
    and shared-scale order. It draws from the guide and passes those inputs
    and the result to a pure named payoff. The reference rational checker
    verifies that the actual payoff equals the negative log-density ratio
    for every draw and positive scale. The Normal log normalizers cancel
    because the two scales are the same. The negative sign matches the
    existing minimization objective.

    Parameters
    ----------
    module : QiecModule
        The checked module owning the sample and payoff.
    computation : ComputationId
        The nominal source entry that draws from the guide.
    arguments, direction : tuple of int or Fraction
        The exact parameter point and direction in source order.
    objective : ELBO
        The existing one-particle ELBO with `Reparameterized`. The
        selector validates the nominal objective before using its policy.
    policies : tuple of SiteEstimator
        The entry's explicit policies, if any. Empty selects the objective's
        default. An explicit policy must agree with the configured estimator.
    max_payoff_work, max_work : int
        The independent budgets for symbolic checking and pathwise work.
    fuel : int
        The source step limit for each exact replay.

    Returns
    -------
    SharedScaleNormalElboPlan
        The checked native pathwise plan and the selected default policy.

    Raises
    ------
    ValueError
        If the inputs, entry or a resource bound are malformed.
    JvpUnsupported
        If the objective, guide draw, scale or payoff leaves the fragment.
    JvpLimit
        If a check exceeds a step, work or arithmetic bound.
    """
    from quivers.inference.estimators import Reparameterized
    from quivers.inference.objectives import ELBO

    _validate_limit("max_payoff_work", max_payoff_work)
    _validate_limit("max_work", max_work)
    _validate_limit("fuel", fuel)
    if (
        type(objective) is not ELBO
        or type(objective.estimator) is not Reparameterized
        or type(objective.num_particles) is not int
        or objective.num_particles != 1
        or objective.power != 0.0
    ):
        raise JvpUnsupported(
            "the checked default needs a one-particle reparameterized ELBO"
        )
    registry, owner = _random_computation(module, computation, "Normal ELBO")
    if len(owner.parameters) != 3:
        raise JvpUnsupported(
            "the Normal ELBO needs model location, guide location and shared scale"
        )
    if len(arguments) != 3 or len(direction) != 3:
        raise ValueError(
            "arguments and direction must match the three source parameters"
        )
    point, tangent = tuple(map(_fraction, arguments)), tuple(map(_fraction, direction))
    _bound(*point, *tangent)
    if point[2] <= 0:
        raise JvpUnsupported("the Normal ELBO shared scale must be strictly positive")

    body = owner.body
    if not isinstance(body, Bind) or not isinstance(body.first, Perform):
        raise JvpUnsupported("the Normal ELBO needs one original direct guide draw")
    request = body.first.request
    _check_request(request, owner.type.effects.entries[0].instance)
    if request.origin.relation != "preserve":
        raise JvpUnsupported("the Normal ELBO needs one original direct guide draw")
    _, distribution = request.arguments
    assert isinstance(distribution, DistributionValue)
    source_parameters = tuple(Var(local=parameter) for parameter in owner.parameters)
    if _normal_arguments(distribution) != source_parameters[1:]:
        raise JvpUnsupported(
            "the Normal ELBO must draw with the guide location and shared scale"
        )
    policy = SiteEstimator(site=request.origin.static_site, estimator="reparam")
    if policies and policies != (policy,):
        raise JvpUnsupported(
            "the explicit policy must reparameterize the original ELBO guide draw"
        )
    call = body.then
    if not isinstance(call, Call) or call.arguments != (
        *source_parameters,
        Var(local=body.binder),
    ):
        raise JvpUnsupported(
            "the Normal ELBO must pass the original inputs and draw to a named payoff"
        )
    payoff = next(item for item in module.computations if item.id == call.callee)
    if (
        payoff.telescope
        or payoff.type.effects != EMPTY_ROW
        or payoff.type.result != REAL
        or tuple(parameter.type for parameter in payoff.parameters) != (REAL,) * 4
    ):
        raise JvpUnsupported("the Normal ELBO payoff needs a pure four-Real signature")
    work = _check_payoff(module, registry, payoff, max_payoff_work, fuel)
    pathwise = plan_normal_pathwise(
        module,
        computation,
        point,
        tangent,
        (policy,),
        max_sites=1,
        max_work=max_work,
        fuel=fuel,
    )
    return SharedScaleNormalElboPlan(payoff.id, policy, pathwise, work)


__all__ = ["SharedScaleNormalElboPlan", "plan_shared_scale_normal_elbo"]
