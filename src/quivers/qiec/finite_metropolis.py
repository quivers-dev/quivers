"""Exact directional derivatives of finite-step Metropolis--Hastings laws."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from quivers.qiec.differentiation import ExactJvp, JvpBoundaryError, JvpLimit


def _masses(entries: tuple[ExactJvp, ...], name: str, *, normalize: bool) -> None:
    """Validate pointwise conditions on a differentiable finite measure.

    Parameters
    ----------
    entries : tuple[ExactJvp, ...]
        The exact mass and directional action of every coordinate.
    name : str
        The input label used in diagnostics.
    normalize : bool
        Whether the input must have unit mass and zero total tangent.

    Raises
    ------
    ValueError
        If an entry is outside the admitted nonnegative measure domain,
        or the required normalization and its derivative fail.
    """
    for entry in entries:
        if not isinstance(entry, ExactJvp) or any(
            type(coordinate) not in (int, Fraction)
            for coordinate in (entry.value, entry.tangent)
        ):
            raise ValueError(f"{name} requires exact rational value/tangent pairs")
        if entry.value < 0 or (entry.value == 0 and entry.tangent != 0):
            raise ValueError(f"{name} leaves nonnegative mass at the supplied point")
    if normalize and (
        sum(entry.value for entry in entries) != 1
        or sum(entry.tangent for entry in entries) != 0
    ):
        raise ValueError(f"{name} requires unit mass and zero total tangent")


def _move(
    current: ExactJvp, proposed: ExactJvp, forward: ExactJvp, reverse: ExactJvp
) -> ExactJvp:
    """Differentiate the smaller of the two admissible off-diagonal masses.

    Parameters
    ----------
    current, proposed : ExactJvp
        Strictly positive target masses at the endpoints.
    forward, reverse : ExactJvp
        Forward and reverse proposal probabilities.

    Returns
    -------
    ExactJvp
        The off-diagonal transition mass and its directional derivative.

    Raises
    ------
    JvpBoundaryError
        If the two minimum branches have different slopes at equality.
    """
    ratio_mass = Fraction(proposed.value * reverse.value, current.value)
    if forward.value < ratio_mass:
        return ExactJvp(Fraction(forward.value), Fraction(forward.tangent))
    ratio_tangent = Fraction(
        proposed.tangent * reverse.value
        + proposed.value * reverse.tangent
        - ratio_mass * current.tangent,
        current.value,
    )
    if forward.value == ratio_mass and forward.tangent != ratio_tangent:
        raise JvpBoundaryError(
            "Metropolis acceptance tie has unequal directional slopes"
        )
    return ExactJvp(ratio_mass, ratio_tangent)


def finite_metropolis_jvp(
    initial: tuple[ExactJvp, ...],
    target: tuple[ExactJvp, ...],
    proposal: tuple[tuple[ExactJvp, ...], ...],
    *,
    steps: int,
    max_work: int = 65_536,
) -> tuple[ExactJvp, ...]:
    """Return the exact law and directional derivative after a fixed number of steps.

    Inputs give values and directional derivatives of differentiable
    curves through the point. The initial and proposal curves are
    normalized and nonnegative in a neighborhood. The target curve is
    positive and may be unnormalized. Equal acceptance values have a
    directional derivative when their directional slopes agree. The
    recurrence propagates both rejection and acceptance derivatives.

    Parameters
    ----------
    initial : tuple[ExactJvp, ...]
        The initial law and its tangent in finite-state order.
    target : tuple[ExactJvp, ...]
        The positive target masses and their tangents in the same order.
    proposal : tuple[tuple[ExactJvp, ...], ...]
        For each source state, its normalized proposal row and tangent.
    steps : int
        The exact number of transitions after initialization.
    max_work : int
        The maximum number of table positions for validation, transition
        construction and recurrence steps, measured as an arithmetic
        work bound independent of coefficient bit length.

    Returns
    -------
    tuple[ExactJvp, ...]
        One mass and tangent per state in the finite-step law.

    Raises
    ------
    ValueError
        If the dimensions, limits, or pointwise measure conditions fail.
    JvpBoundaryError
        If an acceptance tie has unequal slopes along the supplied direction.
    JvpLimit
        If the arithmetic work bound would be exceeded.
    """
    exact, _ = _finite_metropolis_law(
        initial, target, proposal, steps=steps, max_work=max_work, audit=False
    )
    return exact


def _acceptance_bias_row(
    transition: list[ExactJvp], proposals: tuple[ExactJvp, ...], diagonal: int
) -> list[Fraction]:
    """Compute a row's omitted acceptance tangent.

    Parameters
    ----------
    transition : list of ExactJvp
        The checked transition masses and exact tangents.
    proposals : tuple of ExactJvp
        The proposed destination masses and their tangents.
    diagonal : int
        The starting state in this row.

    Returns
    -------
    list of Fraction
        The detached tangent minus the exact tangent per destination.
        A zero proposal has zero tangent on the admitted support.
    """
    difference = [
        move.value * choice.tangent / choice.value - move.tangent
        if j != diagonal and choice.value != 0
        else Fraction(0)
        for j, (move, choice) in enumerate(zip(transition, proposals, strict=True))
    ]
    difference[diagonal] = -sum(difference, Fraction(0))
    return difference


def _finite_metropolis_law(
    initial: tuple[ExactJvp, ...],
    target: tuple[ExactJvp, ...],
    proposal: tuple[tuple[ExactJvp, ...], ...],
    *,
    steps: int,
    max_work: int,
    audit: bool,
) -> tuple[tuple[ExactJvp, ...], tuple[Fraction, ...]]:
    """Evaluate the finite law, optionally propagating its tangent difference.

    Parameters
    ----------
    initial, target, proposal : tuple
        The ordered initial, target and proposal mass jets.
    steps : int
        The number of transitions.
    max_work : int
        The bound on table positions for the selected calculation.
    audit : bool
        Whether to propagate the detached tangent minus the exact tangent.

    Returns
    -------
    tuple
        The exact finite law and the optional signed bias by state.

    Raises
    ------
    ValueError
        If the inputs fail the finite measure or bound checks.
    JvpBoundaryError
        If an acceptance tie has unequal slopes.
    JvpLimit
        If the table position bound is insufficient.
    """
    if type(steps) is not int or steps < 0:
        raise ValueError("Metropolis steps must be a nonnegative integer")
    if type(max_work) is not int or max_work < 1:
        raise ValueError("Metropolis max_work must be a positive integer")
    size = len(initial)
    if (
        size == 0
        or len(target) != size
        or len(proposal) != size
        or any(len(row) != size for row in proposal)
    ):
        raise ValueError("Metropolis inputs must share one nonempty finite state space")
    work = 2 * size + (1 + int(steps > 0) + steps) * size * size
    if audit:
        work += (int(steps > 0) + steps) * size * size
    if work > max_work:
        raise JvpLimit(
            f"Metropolis law needs {work} work positions, exceeding {max_work}"
        )
    _masses(initial, "initial law", normalize=True)
    _masses(target, "target", normalize=False)
    if any(entry.value == 0 for entry in target):
        raise ValueError("Metropolis target masses must all be strictly positive")
    for i, row in enumerate(proposal):
        _masses(row, f"proposal row {i}", normalize=True)

    state = tuple(ExactJvp(Fraction(m.value), Fraction(m.tangent)) for m in initial)
    bias = (Fraction(0),) * size if audit else ()
    if steps == 0:
        return state, bias
    transition: list[list[ExactJvp]] = []
    differences: list[list[Fraction]] = []
    zero = ExactJvp(Fraction(0), Fraction(0))
    for i, current in enumerate(target):
        row = [
            zero if i == j else _move(current, proposed, proposal[i][j], proposal[j][i])
            for j, proposed in enumerate(target)
        ]
        row[i] = ExactJvp(
            Fraction(1) - sum(entry.value for entry in row),
            -sum((entry.tangent for entry in row), Fraction(0)),
        )
        transition.append(row)
        if audit:
            differences.append(_acceptance_bias_row(row, proposal[i], i))
    for _ in range(steps):
        following: list[ExactJvp] = []
        following_bias: list[Fraction] = []
        for j, column in enumerate(zip(*transition, strict=True)):
            value, tangent = Fraction(0), Fraction(0)
            for mass, move in zip(state, column, strict=True):
                value += mass.value * move.value
                tangent += mass.tangent * move.value + mass.value * move.tangent
            following.append(ExactJvp(value, tangent))
            if audit:
                following_bias.append(
                    sum(
                        (
                            prior * move.value + mass.value * differences[i][j]
                            for i, (prior, mass, move) in enumerate(
                                zip(bias, state, column, strict=True)
                            )
                        ),
                        Fraction(0),
                    )
                )
        state = tuple(following)
        bias = tuple(following_bias)
    return state, bias


@dataclass(frozen=True, slots=True)
class MetropolisAcceptanceAudit:
    """The effects of detaching acceptance at one checked point and direction.

    Parameters
    ----------
    steps : int
        The exact number of transitions.
    exact : tuple of ExactJvp
        The finite law and exact tangent in the original state order.
    detached : tuple of ExactJvp
        The same law with only the initial and proposal derivatives.
    signed_bias : tuple of Fraction
        The detached tangent minus the exact tangent for each state.
    """

    steps: int
    exact: tuple[ExactJvp, ...]
    detached: tuple[ExactJvp, ...]
    signed_bias: tuple[Fraction, ...]


def audit_finite_metropolis_acceptance(
    initial: tuple[ExactJvp, ...],
    target: tuple[ExactJvp, ...],
    proposal: tuple[tuple[ExactJvp, ...], ...],
    *,
    steps: int,
    max_work: int = 65_536,
) -> MetropolisAcceptanceAudit:
    """Audit ignoring acceptance-coin tangents along a finite Metropolis law.

    The calculation retains the primal acceptance and rejection probabilities.
    It omits their tangents in the detached lane and retains the initial and
    direct proposal derivatives. It reports the resulting pointwise bias
    after the requested number of transitions.

    Parameters
    ----------
    initial, target, proposal : tuple
        The ordered exact mass and tangent inputs of `finite_metropolis_jvp`.
    steps : int
        The number of transitions after initialization.
    max_work : int
        Bound on table positions. At positive `steps`, the audit charges
        one extra state-pair table and one extra pass per step. This counts
        rational arithmetic positions independently of coefficient bit length.

    Returns
    -------
    MetropolisAcceptanceAudit
        The exact and detached lanes and their signed tangent difference.

    Raises
    ------
    ValueError
        If the inputs fail the finite measure or bound checks.
    JvpBoundaryError
        If an acceptance tie has unequal slopes.
    JvpLimit
        If the audit table position bound is insufficient.
    """
    exact, bias = _finite_metropolis_law(
        initial, target, proposal, steps=steps, max_work=max_work, audit=True
    )
    detached = tuple(
        ExactJvp(mass.value, mass.tangent + difference)
        for mass, difference in zip(exact, bias, strict=True)
    )
    return MetropolisAcceptanceAudit(steps, exact, detached, bias)


__all__ = [
    "MetropolisAcceptanceAudit",
    "audit_finite_metropolis_acceptance",
    "finite_metropolis_jvp",
]
