"""Pathwise derivatives for one Normal draw and a checked affine boundary."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import erfc, exp, fsum, isfinite, pi, sqrt

from quivers.qiec._random_site_graph import _random_computation
from quivers.qiec.checking import KernelError
from quivers.qiec.contracts import SiteEstimator
from quivers.qiec.differentiation import (
    ExactJvp,
    JvpBoundaryError,
    JvpLimit,
    JvpUnsupported,
    _bound,
    _fraction,
)
from quivers.qiec.effects import EMPTY_ROW
from quivers.qiec.identifiers import ComputationId
from quivers.qiec.laws import _validate_limit
from quivers.qiec.module import NamedComputation, QiecModule
from quivers.qiec.normal_pathwise import NormalVisit, _check_request
from quivers.qiec.polynomial_laws import (
    PolynomialLawLimit,
    PolynomialLawUnsupported,
    check_polynomial_law,
)
from quivers.qiec.primitives import PRIMITIVES
from quivers.qiec.terms import (
    Bind,
    DistributionValue,
    If,
    LiteralValue,
    Local,
    Perform,
    PrimitiveApplication,
    Return,
    Var,
)
from quivers.qiec.types import REAL


@dataclass(frozen=True, slots=True)
class NormalTailMoment:
    """An exact rational combination of the standard Normal CDF and PDF.

    The expression is constant + cdf_coefficient * Phi(argument)
    + density_coefficient * phi(argument).

    Parameters
    ----------
    argument : Fraction
        The common argument of the standard Normal CDF and density.
    constant : Fraction
        The unweighted rational part.
    cdf_coefficient : Fraction
        The coefficient of the CDF.
    density_coefficient : Fraction
        The coefficient of the density.
    """

    argument: Fraction
    constant: Fraction
    cdf_coefficient: Fraction
    density_coefficient: Fraction

    def evaluate(self) -> float:
        """Evaluate the expression in binary64 working precision.

        Returns
        -------
        float
            The numerical value. Cancellation and underflow can occur.

        Raises
        ------
        JvpLimit
            If the argument, coefficients, or result exceed working range.
        """
        try:
            argument = float(self.argument)
            cdf = erfc(-argument / sqrt(2.0)) / 2.0
            density = exp(-argument * argument / 2.0) / sqrt(2.0 * pi)
            return fsum(
                (
                    float(self.constant),
                    float(self.cdf_coefficient) * cdf,
                    float(self.density_coefficient) * density,
                )
            )
        except OverflowError as error:
            raise JvpLimit(
                "Normal tail moment exceeds binary64 working range"
            ) from error


@dataclass(frozen=True, slots=True)
class NormalPiecewisePathwisePlan:
    """A checked affine payoff with one continuous boundary.

    Parameters
    ----------
    computation : ComputationId
        The actual checked source entry.
    visit : NormalVisit
        Its one addressed Normal draw and exact scale.
    location, location_tangent : Fraction
        The location and its directional derivative.
    threshold, boundary_value : Fraction
        The literal threshold and the proved common value of its two arms.
    lower_slope, upper_slope : Fraction
        The exact affine slopes below and above the threshold.
    expected_value, expected_tangent : NormalTailMoment
        The exact symbolic expected return and directional derivative.
    """

    computation: ComputationId
    visit: NormalVisit
    location: Fraction
    location_tangent: Fraction
    threshold: Fraction
    boundary_value: Fraction
    lower_slope: Fraction
    upper_slope: Fraction
    expected_value: NormalTailMoment
    expected_tangent: NormalTailMoment

    def at_noise(self, noise: tuple[int | Fraction, ...]) -> ExactJvp:
        """Evaluate the payoff and its directional action at one exact seed.

        Parameters
        ----------
        noise : tuple of int or Fraction
            The single fixed standard Normal coordinate.

        Returns
        -------
        ExactJvp
            The exact return and tangent of the reached affine arm.

        Raises
        ------
        ValueError
            If the noise vector or coefficient is malformed.
        JvpBoundaryError
            If the seed is exactly on the threshold.
        JvpLimit
            If an exact coefficient exceeds its size bound.
        """
        if len(noise) != 1:
            raise ValueError("a piecewise Normal plan needs one noise coordinate")
        (coordinate,) = map(_fraction, noise)
        _bound(coordinate)
        offset = self.location + self.visit.scale * coordinate - self.threshold
        if not offset:
            raise JvpBoundaryError("fixed Normal noise reaches the payoff boundary")
        slope = self.lower_slope if offset < 0 else self.upper_slope
        value = self.boundary_value + slope * offset
        tangent = slope * (
            self.location_tangent + self.visit.scale_tangent * coordinate
        )
        _bound(offset, value, tangent)
        return ExactJvp(value, tangent)


def _affine_arms(
    module: QiecModule,
    owner: NamedComputation,
    sample: Local,
    lower: Return,
    upper: Return,
    max_work: int,
) -> tuple[tuple[Fraction, Fraction], tuple[Fraction, Fraction]]:
    """Normalize the actual two returned expressions in the sample variable.

    Parameters
    ----------
    module : QiecModule
        The original validated source module.
    owner : NamedComputation
        The selected original computation.
    sample : Local
        The exact binder from the request in that source.
    lower, upper : Return
        The return terms from the selected comparison.
    max_work : int
        The existing polynomial proof work allowance.

    Returns
    -------
    tuple
        The intercept and slope of each arm in lower, upper order.

    Raises
    ------
    JvpUnsupported
        If an arm uses free parameters or falls outside affine arithmetic.
    JvpLimit
        If the polynomial proof exhausts its work or coefficient bound.
    """
    names = ("normalLowerArm", "normalUpperArm")
    # each temporary root reads the same actual binder and has no other free locals
    arms = QiecModule(
        module=module.module,
        source_protocol=module.source_protocol,
        computations=tuple(
            owner.with_(
                id=ComputationId.derive("normal-payoff-arm", str(owner.id), name),
                name=name,
                parameters=(sample,),
                body=body,
                type=owner.type.with_(effects=EMPTY_ROW),
            )
            for name, body in zip(names, (lower, upper), strict=True)
        ),
        erasure=module.erasure,
    )
    try:
        proof = check_polynomial_law(arms, *names, max_work=max_work)
    except PolynomialLawLimit as error:
        raise JvpLimit(f"Normal payoff proof: {error}") from error
    except (KernelError, PolynomialLawUnsupported) as error:
        raise JvpUnsupported(
            "Normal payoff arms must be pure affine expressions of the draw"
        ) from error
    lower_form, upper_form = dict(proof.left), dict(proof.right)
    if (lower_form.keys() | upper_form.keys()) - {(0,), (1,)}:
        raise JvpUnsupported("Normal payoff arms must be affine in the draw")
    zero = Fraction()
    return (
        (lower_form.get((0,), zero), lower_form.get((1,), zero)),
        (upper_form.get((0,), zero), upper_form.get((1,), zero)),
    )


def plan_normal_piecewise_pathwise(
    module: QiecModule,
    computation: ComputationId,
    arguments: tuple[int | Fraction, ...],
    direction: tuple[int | Fraction, ...],
    policies: tuple[SiteEstimator, ...],
    *,
    max_work: int = 65_536,
) -> NormalPiecewisePathwisePlan:
    """License a pathwise derivative for one continuous piecewise-affine payoff.

    The computation takes two Real parameters in location and positive scale
    order and uses them directly at one unplated Normal site. Its terminal
    greater-than test compares that draw with one finite literal. The two
    returned expressions use only the draw. Their exact polynomial normal
    forms must be affine and agree at the literal threshold.

    The shared boundary value makes the payoff Lipschitz. For fixed noise
    `z`, its directional difference quotient is bounded by the larger
    absolute slope times `abs(dloc) + abs(dscale) * abs(z)`. Its expected
    directional derivative is consequently the integral of its pathwise
    derivative. The two integrated results retain the analytic Normal
    density and CDF with exact rational coefficients.

    Parameters
    ----------
    module : QiecModule
        The source containing the actual nominal draw, guard and arms.
    computation : ComputationId
        The scalar entry being differentiated.
    arguments, direction : tuple of int or Fraction
        The exact location and scale and their two directional tangents.
    policies : tuple of SiteEstimator
        Exactly one explicit reparam policy for the actual source site.
    max_work : int
        The exact polynomial work budget for checking both arms.

    Returns
    -------
    NormalPiecewisePathwisePlan
        The checked boundary, exact symbolic mean and tangent, and
        fixed-noise action.

    Raises
    ------
    ValueError
        If the owner or the exact inputs are absent or malformed.
    JvpUnsupported
        If the source, site policy, scale, or continuity leaves this fragment.
    JvpLimit
        If the exact coefficients or proof work exceed a bound.
    """
    _validate_limit("max_work", max_work)
    _, owner = _random_computation(module, computation, "piecewise Normal pathwise")
    if len(owner.parameters) != 2:
        raise JvpUnsupported(
            "piecewise Normal pathwise needs location and scale inputs"
        )
    if len(arguments) != 2 or len(direction) != 2:
        raise ValueError("piecewise Normal arguments and direction must have arity two")
    location, scale = map(_fraction, arguments)
    dlocation, dscale = map(_fraction, direction)
    _bound(location, scale, dlocation, dscale)
    if scale <= 0:
        raise JvpUnsupported("piecewise Normal pathwise needs positive scale")
    body = owner.body
    if (
        not isinstance(body, Bind)
        or not isinstance(body.first, Perform)
        or not isinstance(branch := body.then, If)
        or not isinstance(branch.then, Return)
        or not isinstance(branch.otherwise, Return)
    ):
        raise JvpUnsupported(
            "piecewise Normal pathwise needs one draw and terminal test"
        )
    request = body.first.request
    _check_request(request, owner.type.effects.entries[0].instance)
    distribution = request.arguments[1]
    assert isinstance(distribution, DistributionValue)
    if tuple(value for _, value in distribution.arguments) != tuple(
        Var(local=parameter) for parameter in owner.parameters
    ):
        raise JvpUnsupported(
            "piecewise Normal draw must use its location and scale inputs"
        )
    origin = request.origin
    site = origin.static_site
    if (
        origin.dynamic_path
        or origin.resumption_path
        or origin.relation != "preserve"
        or origin.parents
    ):
        raise JvpUnsupported(
            "piecewise Normal pathwise needs one original draw address"
        )
    if (
        len(policies) != 1
        or policies[0].site != site
        or policies[0].estimator != "reparam"
    ):
        raise JvpUnsupported(
            "piecewise Normal pathwise needs reparam at the actual draw site"
        )
    condition = branch.condition
    if (
        not isinstance(condition, PrimitiveApplication)
        or condition.primitive != PRIMITIVES["gt_real"].id
        or condition.arguments[0] != Var(local=body.binder)
        or not isinstance(literal := condition.arguments[1], LiteralValue)
        or literal.type != REAL
        or not isinstance(literal.value, (int, float))
        or isinstance(literal.value, bool)
        or (isinstance(literal.value, float) and not isfinite(literal.value))
    ):
        raise JvpUnsupported(
            "piecewise Normal test must compare its draw to a Real literal"
        )
    threshold = Fraction(literal.value)
    _bound(threshold)
    (lower_intercept, lower_slope), (upper_intercept, upper_slope) = _affine_arms(
        module, owner, body.binder, branch.otherwise, branch.then, max_work
    )
    lower_value = lower_intercept + lower_slope * threshold
    upper_value = upper_intercept + upper_slope * threshold
    if lower_value != upper_value:
        raise JvpUnsupported(
            f"Normal payoff arms disagree at the boundary: {lower_value} != {upper_value}"
        )
    offset = location - threshold
    argument = offset / scale
    change = upper_slope - lower_slope
    mean = NormalTailMoment(
        argument, lower_value + lower_slope * offset, change * offset, change * scale
    )
    tangent = NormalTailMoment(
        argument, lower_slope * dlocation, change * dlocation, change * dscale
    )
    _bound(
        lower_value,
        argument,
        mean.constant,
        mean.cdf_coefficient,
        mean.density_coefficient,
        tangent.constant,
        tangent.cdf_coefficient,
        tangent.density_coefficient,
    )
    return NormalPiecewisePathwisePlan(
        owner.id,
        NormalVisit(site, origin.dynamic_key(), scale, dscale),
        location,
        dlocation,
        threshold,
        lower_value,
        lower_slope,
        upper_slope,
        mean,
        tangent,
    )


__all__ = [
    "NormalPiecewisePathwisePlan",
    "NormalTailMoment",
    "plan_normal_piecewise_pathwise",
]
