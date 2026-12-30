"""Exact probability-coordinate bias of a checked scalar binary relaxation."""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction

from quivers.qiec._random_site_graph import _random_computation
from quivers.qiec.bernoulli_estimators import plan_bernoulli_gradient
from quivers.qiec.builtins import RANDOM, RANDOM_SAMPLE
from quivers.qiec.checking import KernelError
from quivers.qiec.contracts import (
    BiasBound,
    DerivativeSemantics,
    Rational,
    SiteEstimator,
    Unbiased,
)
from quivers.qiec.differentiation import (
    ExactJvp,
    JvpLimit,
    JvpUnsupported,
    _bound,
    _fraction,
)
from quivers.qiec.families import FAMILIES
from quivers.qiec.identifiers import ComputationId, SiteId
from quivers.qiec.laws import _validate_limit
from quivers.qiec.module import NamedComputation, QiecModule
from quivers.qiec.polynomial_laws import (
    PolynomialLawLimit,
    PolynomialLawUnsupported,
    check_polynomial_law,
)
from quivers.qiec.terms import (
    Bind,
    Call,
    DistributionValue,
    If,
    LiteralValue,
    Perform,
    SiteValue,
    Value,
    Var,
)
from quivers.qiec.types import BOOL, REAL, TypeExpr


@dataclass(frozen=True, slots=True)
class BinaryConcreteBiasAudit:
    """The exact local bias of a relaxed draw against its checked hard law.

    Parameters
    ----------
    module : QiecModule
        The checked module containing both draws and the shared loss.
    relaxed_computation, hard_computation, loss : ComputationId
        The nominal identities of the paired owners and shared loss.
    policy : SiteEstimator
        The explicit relaxation policy at the original relaxed site.
    hard_site : SiteId
        The original hard site checked by exact enumeration.
    probability, direction : Fraction
        The exact source probability and its directional seed.
    relaxed, hard : ExactJvp
        The two ideal expected returns and their directional derivatives.
    """

    module: QiecModule = field(repr=False)
    relaxed_computation: ComputationId
    hard_computation: ComputationId
    loss: ComputationId
    policy: SiteEstimator
    hard_site: SiteId
    probability: Fraction
    direction: Fraction
    relaxed: ExactJvp
    hard: ExactJvp

    @property
    def signed_bias(self) -> Fraction:
        """Return the signed difference for this point and direction.

        Returns
        -------
        Fraction
            The relaxed expected tangent minus the hard law's tangent.
        """
        return self.relaxed.tangent - self.hard.tangent

    @property
    def semantics(self) -> DerivativeSemantics:
        """Report the existing bias contract for this audit's point and direction.

        Returns
        -------
        DerivativeSemantics
            The relaxation policy and the exact local absolute bias.
            Zero here uses the canonical unbiased record for this direction.
        """
        magnitude = abs(self.signed_bias)
        bias = BiasBound(bound=Rational.of(magnitude)) if magnitude else Unbiased()
        return DerivativeSemantics.estimated(self.policy, bias=bias)


def _source_draw(
    module: QiecModule,
    computation: ComputationId,
    family: str,
    type_: TypeExpr,
) -> tuple[NamedComputation, Bind, DistributionValue, SiteId]:
    """Resolve the original scalar and nominal direct draw for one owner.

    Parameters
    ----------
    module : QiecModule
        The module containing the actual checked owner.
    computation : ComputationId
        The identity of the selected owner.
    family : str
        The registered distribution for this draw.
    type_ : TypeExpr
        The operation's exact element type.

    Returns
    -------
    tuple
        The owner, binding, distribution constructor and original site.

    Raises
    ------
    JvpUnsupported
        If the source is not the required direct one-draw shape.
    """
    _, owner = _random_computation(module, computation, family)
    body = owner.body
    if (
        len(owner.parameters) != 1
        or not isinstance(body, Bind)
        or not isinstance(body.first, Perform)
    ):
        raise JvpUnsupported(
            f"{family} bias audit requires one probability input and one direct draw"
        )
    request = body.first.request
    if (
        request.instance != owner.type.effects.entries[0].instance
        or request.effect != RANDOM
        or request.operation != RANDOM_SAMPLE
        or request.result_type != type_
        or request.static_arguments != (type_,)
    ):
        raise JvpUnsupported(
            f"{family} bias audit requires the original scalar Random.sample"
        )
    site, distribution = request.arguments
    if (
        not isinstance(site, SiteValue)
        or not isinstance(distribution, DistributionValue)
        or distribution.family != FAMILIES[family].id
        or distribution.name != family
        or not distribution.plate.empty
    ):
        raise JvpUnsupported(
            f"{family} bias audit requires its unplated nominal distribution"
        )
    origin = request.origin
    if (
        origin.dynamic_path
        or origin.resumption_path
        or origin.relation != "preserve"
        or origin.parents
    ):
        raise JvpUnsupported(f"{family} bias audit requires an original draw address")
    return owner, body, distribution, origin.static_site


def _real_literal(value: Value, expected: int) -> bool:
    """Check an exact literal real endpoint or temperature.

    Parameters
    ----------
    value : Value
        The checked source operand.
    expected : int
        The exact scalar expected at this position.

    Returns
    -------
    bool
        Whether the source is that literal at the nominal Real type.
    """
    return (
        isinstance(value, LiteralValue)
        and value.type == REAL
        and value.value == expected
    )


def audit_binary_concrete_bias(
    module: QiecModule,
    relaxed: ComputationId,
    hard: ComputationId,
    probability: int | Fraction,
    direction: int | Fraction,
    policy: SiteEstimator,
    *,
    max_work: int = 65_536,
    fuel: int = 50_000,
) -> BinaryConcreteBiasAudit:
    """Check a binary relaxation against the same loss on hard endpoints.

    The relaxed source passes the result of one unplated RelaxedBernoulli
    with literal temperature one and direct probability input to a closed
    unary polynomial with no named callees. The hard source uses the same
    probability coordinate
    and the same nominal loss at one for true and zero for false. Both
    requests are original scalar sites on the same declared Random instance.

    At probability one half, the ideal relaxed draw equals its uniform noise
    u and its probability derivative is 4u(1-u). Exact polynomial integration
    gives the relaxed expectation and tangent. The hard tangent is checked
    by the existing Bernoulli enumerator. The reported bias concerns this
    probability, direction and pair of checked objectives.

    Parameters
    ----------
    module : QiecModule
        The checked module containing the two owners and shared loss.
    relaxed, hard : ComputationId
        The selected original scalar computations.
    probability, direction : int or Fraction
        The probability point and its directional seed.
    policy : SiteEstimator
        An explicit `relaxation` policy at the relaxed draw's actual site.
    max_work : int
        The work limit passed to exact polynomial normalization.
    fuel : int
        The reference step limit per hard enumeration replay.

    Returns
    -------
    BinaryConcreteBiasAudit
        The ideal paired expectations and their signed directional bias.

    Raises
    ------
    ValueError
        If an input, policy or budget is malformed.
    JvpUnsupported
        If the sources, point or site leave the stated fragment.
    JvpLimit
        If a work, step or exact coefficient limit is exceeded.
    """
    _validate_limit("max_work", max_work)
    _validate_limit("fuel", fuel)
    point, seed = _fraction(probability), _fraction(direction)
    _bound(point, seed)
    if point != Fraction(1, 2):
        raise JvpUnsupported("binary relaxation bias requires probability 1/2")
    if not isinstance(policy, SiteEstimator) or policy.estimator != "relaxation":
        raise ValueError(
            "binary relaxation bias requires an explicit relaxation site policy"
        )

    soft_owner, soft, soft_dist, soft_site = _source_draw(
        module, relaxed, "RelaxedBernoulli", REAL
    )
    hard_owner, discrete, hard_dist, hard_site = _source_draw(
        module, hard, "Bernoulli", BOOL
    )
    if (
        soft_owner.type.effects != hard_owner.type.effects
        or soft_site == hard_site
        or policy.site != soft_site
    ):
        raise JvpUnsupported(
            "binary relaxation bias requires the paired original sites on the same Random instance"
        )
    if tuple(name for name, _ in soft_dist.arguments) != ("temperature", "probs"):
        raise JvpUnsupported(
            "RelaxedBernoulli must use literal temperature one and direct probs"
        )
    (_, temperature), (_, soft_probability) = soft_dist.arguments
    if not _real_literal(temperature, 1):
        raise JvpUnsupported("RelaxedBernoulli temperature must be literal Real one")
    if soft_probability != Var(
        local=soft_owner.parameters[0]
    ) or hard_dist.arguments != (("probs", Var(local=hard_owner.parameters[0])),):
        raise JvpUnsupported(
            "both Bernoulli draws must use their probability input directly as probs"
        )

    loss_call = soft.then
    if not isinstance(loss_call, Call) or loss_call.arguments != (
        Var(local=soft.binder),
    ):
        raise JvpUnsupported(
            "relaxed draw must be passed directly to the shared polynomial loss"
        )
    branch = discrete.then
    if (
        not isinstance(branch, If)
        or branch.condition != Var(local=discrete.binder)
        or not isinstance(branch.then, Call)
        or not isinstance(branch.otherwise, Call)
        or any(
            call.callee != loss_call.callee
            or len(call.arguments) != 1
            or not _real_literal(call.arguments[0], endpoint)
            for call, endpoint in ((branch.then, 1), (branch.otherwise, 0))
        )
    ):
        raise JvpUnsupported(
            "hard outcomes must call the same nominal loss at one and zero"
        )
    loss = next(item for item in module.computations if item.id == loss_call.callee)
    closed_loss = QiecModule(
        module=module.module,
        source_protocol=module.source_protocol,
        computations=(loss,),
        erasure=module.erasure,
    )
    try:
        normalized = check_polynomial_law(
            closed_loss, loss.name, loss.name, max_work=max_work
        )
    except PolynomialLawLimit as error:
        raise JvpLimit(f"binary relaxation loss proof: {error}") from error
    except (KernelError, PolynomialLawUnsupported) as error:
        raise JvpUnsupported(
            "shared binary relaxation loss must be a closed unary Real polynomial"
        ) from error

    primal = slope = Fraction()
    for (power,), coefficient in normalized.left:
        primal += coefficient / (power + 1)
        slope += Fraction(4 * power, (power + 1) * (power + 2)) * coefficient
        _bound(primal, slope)
    estimate = ExactJvp(primal, slope * seed)
    target = plan_bernoulli_gradient(
        module,
        hard,
        (point,),
        (seed,),
        (SiteEstimator(site=hard_site, estimator="enumerate"),),
        max_paths=2,
        fuel=fuel,
    ).exact
    _bound(estimate.tangent, estimate.tangent - target.tangent)
    return BinaryConcreteBiasAudit(
        module=module,
        relaxed_computation=relaxed,
        hard_computation=hard,
        loss=loss.id,
        policy=policy,
        hard_site=hard_site,
        probability=point,
        direction=seed,
        relaxed=estimate,
        hard=target,
    )


__all__ = ["BinaryConcreteBiasAudit", "audit_binary_concrete_bias"]
