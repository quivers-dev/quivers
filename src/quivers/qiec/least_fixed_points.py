"""Exact derivatives of certified positive least fixed points of source maps."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import prod

from quivers.qiec.contracts import (
    SPECTRAL_RADIUS_BELOW_ONE,
    Condition,
    DerivativeSemantics,
)
from quivers.qiec.differentiation import (
    ImplicitRootError,
    JvpLimit,
    JvpUnsupported,
    _bound,
    _fraction,
    _ReverseEvaluator,
)
from quivers.qiec.identifiers import ComputationId
from quivers.qiec.laws import _validate_limit
from quivers.qiec.module import QiecModule, validate_module
from quivers.qiec.polynomial_laws import (
    PolynomialLawLimit,
    PolynomialLawUnsupported,
    _Normalizer,
    _Polynomial,
)

_LEAST_FIXED_POINT = DerivativeSemantics.implicit(
    Condition(
        name="positive-least-fixed-point",
        statement="The checked locally nonnegative polynomial map has this positive least fixed point.",
    ),
    SPECTRAL_RADIUS_BELOW_ONE,
)


@dataclass(frozen=True, slots=True)
class ExactLeastFixedPointGradient:
    """The verified least fixed point of a checked map and its local sensitivities.

    Parameters
    ----------
    components : tuple of ComputationId
        The actual named map components in state-coordinate order.
    state, arguments : tuple of Fraction
        The verified least state and the parameter point.
    gradient : tuple of tuple of Fraction
        The state Jacobian, with one row per state and one column per parameter.
    state_jacobian : tuple of tuple of Fraction
        The map's exact state derivative at the least state.
    spectral_bound : Fraction
        An upper bound below one on the state Jacobian's spectral radius.
    work : int
        Charged symbolic normalization, coefficient checking and linear solve
        work for this representation of the checked source. Native evaluation
        has its own step bound, and its reverse pass follows the local graph.
    """

    components: tuple[ComputationId, ...]
    state: tuple[Fraction, ...]
    arguments: tuple[Fraction, ...]
    gradient: tuple[tuple[Fraction, ...], ...]
    state_jacobian: tuple[tuple[Fraction, ...], ...]
    spectral_bound: Fraction
    work: int

    @property
    def semantics(self) -> DerivativeSemantics:
        """Report the checked hypotheses of the implicit derivative.

        Returns
        -------
        DerivativeSemantics
            The least-fixed-point and spectral hypotheses at the checked point.
        """
        return _LEAST_FIXED_POINT


def _check_coefficients(
    normalizer: _Normalizer,
    polynomial: _Polynomial,
    name: str,
    dimension: int,
    parameters: tuple[Fraction, ...],
) -> None:
    """Check that coefficients in state powers stay nonnegative nearby.

    Parameters
    ----------
    normalizer : _Normalizer
        The source polynomial interpreter and shared exact work meter.
    polynomial : _Polynomial
        The full normalized polynomial in states followed by parameters.
    name : str
        The checked component's name for a refusal.
    dimension : int
        The number of leading state variables.
    parameters : tuple of Fraction
        The exact coefficient evaluation point.

    Raises
    ------
    JvpUnsupported
        If a structurally nonzero coefficient is not positive at the point.
    """
    evaluated: dict[tuple[int, ...], Fraction] = {}
    for exponents, coefficient in polynomial.items():
        normalizer.spend(len(exponents) + 1)
        powers = exponents[:dimension]
        value = coefficient * prod(
            argument**exponent
            for argument, exponent in zip(
                parameters, exponents[dimension:], strict=True
            )
        )
        evaluated[powers] = evaluated.get(powers, Fraction()) + value
        _bound(value, evaluated[powers])
    normalizer.spend(len(evaluated))
    if any(coefficient <= 0 for coefficient in evaluated.values()):
        raise JvpUnsupported(
            f"`{name}` needs strictly positive or identically zero coefficients "
            "in its state powers"
        )


def _solve(
    meter: _Normalizer,
    jacobian: tuple[tuple[Fraction, ...], ...],
    parameters: tuple[tuple[Fraction, ...], ...],
) -> tuple[tuple[Fraction, ...], ...]:
    """Solve all exact sensitivity right-hand sides after the spectral check.

    Parameters
    ----------
    meter : _Normalizer
        The same work budget that authenticated the polynomials.
    jacobian : tuple of tuple of Fraction
        The state derivative, for which one minus the matrix is invertible.
    parameters : tuple of tuple of Fraction
        The parameter derivative at the same point.

    Returns
    -------
    tuple of tuple of Fraction
        The exact solution of the implicit derivative equation.

    Raises
    ------
    ImplicitRootError
        If the verified invertibility is violated in the system to solve.
    """
    dimension = len(jacobian)
    width = dimension + len(parameters[0])
    meter.spend(dimension * width)
    rows = [
        [*(int(i == j) - value for j, value in enumerate(record)), *partial]
        for i, (record, partial) in enumerate(zip(jacobian, parameters, strict=True))
    ]
    for column in range(dimension):
        meter.spend(dimension - column)
        pivot = next((i for i in range(column, dimension) if rows[i][column]), None)
        if pivot is None:
            raise ImplicitRootError(
                "the certified fixed point has a singular linear system"
            )
        rows[column], rows[pivot] = rows[pivot], rows[column]
        diagonal = rows[column][column]
        meter.spend(width - column)
        unit = [value / diagonal for value in rows[column][column:]]
        _bound(*unit)
        rows[column][column:] = unit
        meter.spend(dimension - 1)
        for i, row in enumerate(rows):
            coefficient = row[column]
            if i == column or not coefficient:
                continue
            meter.spend(2 * (width - column))
            reduction = [
                value - coefficient * basis
                for value, basis in zip(row[column:], unit, strict=True)
            ]
            _bound(*reduction)
            row[column:] = reduction
    return tuple(tuple(row[dimension:]) for row in rows)


def exact_least_fixed_point_gradient(
    module: QiecModule,
    components: tuple[ComputationId, ...],
    state: tuple[int | Fraction, ...],
    arguments: tuple[int | Fraction, ...],
    witness: tuple[int | Fraction, ...],
    *,
    max_work: int = 65_536,
    fuel: int = 65_536,
) -> ExactLeastFixedPointGradient:
    """Verify a source map's least fixed point and differentiate it exactly.

    The component computations are pure Real polynomials in the state
    coordinates followed by the shared parameters. Coefficients of
    state powers, considered as polynomials in the parameters, must be
    strictly positive at the point or structurally zero. The state is
    positive and must be an exact fixed point of the actual source. The
    positive witness establishes a strict componentwise inequality
    between the state Jacobian applied to the witness and the witness.

    This gives a monotone map on the nonnegative orthant and a contraction
    on the order interval from zero to the fixed point. The least fixed
    point is the given state. The strict conditions persist along its
    local regular branch, and the implicit Jacobian is the derivative
    of that branch.

    Parameters
    ----------
    module : QiecModule
        The checked ordinary source.
    components : tuple of ComputationId
        The nominal source computations, in state coordinate order.
    state, arguments : tuple of int or Fraction
        A candidate positive fixed point and exact parameter coordinates.
    witness : tuple of int or Fraction
        Positive weights for the exact spectral upper bound.
    max_work : int
        Bound on polynomial normalization, coefficient and linear algebra
        work in exact arithmetic operations. Validation and fraction bit
        costs are outside this count.
    fuel : int
        The reference machine step bound per native component evaluation.

    Returns
    -------
    ExactLeastFixedPointGradient
        The verified least point, exact implicit Jacobian and measured work.

    Raises
    ------
    ValueError
        If an input, identity, signature arity or bound is malformed.
    ImplicitRootError
        If the positive state or strict contraction certificate fails.
    JvpUnsupported
        If a checked computation leaves the locally monotone polynomial fragment.
    JvpLimit
        If normalization, exact evaluation or linear algebra exceeds a bound.
    """
    _validate_limit("max_work", max_work)
    _validate_limit("fuel", fuel)
    dimension = len(components)
    if not dimension or len(state) != dimension or len(witness) != dimension:
        raise ValueError(
            "component, state and witness dimensions must agree and be positive"
        )
    root = tuple(map(_fraction, state))
    point = tuple(map(_fraction, arguments))
    direction = tuple(map(_fraction, witness))
    _bound(*root, *point, *direction)
    if any(value <= 0 for value in root + direction):
        raise ImplicitRootError(
            "the fixed point and its spectral witness must be positive"
        )
    width = dimension + len(point)
    if width * width > max_work:
        raise JvpLimit("least fixed point polynomial work limit exhausted")
    registry = validate_module(module)
    named = {item.id: item for item in module.computations}
    normalizer = _Normalizer(module, width, max_work)
    normalizer.spend(width * width)
    formal = tuple(
        {tuple(int(i == j) for i in range(width)): Fraction(1)} for j in range(width)
    )
    rows = []
    try:
        for component, expected in zip(components, root, strict=True):
            item = named.get(component)
            if item is None or len(item.parameters) != width:
                raise ValueError(
                    "each component identity and positional signature must match the map"
                )
            normalizer.check_source(module, item.name, item.name)
            polynomial = normalizer.call(item, formal, frozenset())
            _check_coefficients(normalizer, polynomial, item.name, dimension, point)
            evaluator = _ReverseEvaluator(module, fuel)
            output = evaluator.run(item, registry, root + point, record=True)
            if output.value != expected:
                raise ImplicitRootError(
                    f"`{item.name}` does not fix the candidate state"
                )
            rows.append(evaluator.gradient(output, width))
        jacobian = tuple(row[:dimension] for row in rows)
        normalized = []
        normalizer.spend(dimension * (2 * dimension + 1))
        for row, weight in zip(jacobian, direction, strict=True):
            if any(value < 0 for value in row):
                raise ImplicitRootError(
                    "the state Jacobian violates certified monotonicity"
                )
            ratio = (
                sum((a * v for a, v in zip(row, direction, strict=True)), Fraction())
                / weight
            )
            _bound(ratio)
            normalized.append(ratio)
        spectral_bound = max(normalized)
        if spectral_bound >= 1:
            raise ImplicitRootError(
                "the state Jacobian does not strictly contract the positive witness"
            )
        gradient = _solve(normalizer, jacobian, tuple(row[dimension:] for row in rows))
    except PolynomialLawUnsupported as error:
        raise JvpUnsupported(str(error)) from error
    except PolynomialLawLimit as error:
        raise JvpLimit(str(error)) from error
    except RecursionError as error:
        raise JvpLimit(
            "least fixed point polynomial nesting limit exhausted"
        ) from error

    return ExactLeastFixedPointGradient(
        components,
        root,
        point,
        gradient,
        jacobian,
        spectral_bound,
        max_work - normalizer.remaining,
    )


__all__ = ["ExactLeastFixedPointGradient", "exact_least_fixed_point_gradient"]
