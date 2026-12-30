"""Points of the probability simplex, decided in the run's numbers.

A parameter whose registry constraint is ``simplex`` (the ``probs`` of
``Categorical``, ``Multinomial`` and ``OneHotCategorical``) takes a point of
the probability simplex: finite nonnegative entries whose sum is one. One
whose constraint is ``simplex_open`` (the ``probs`` of
``RelaxedOneHotCategorical``) takes a point of the simplex's interior, whose
entries are all positive: with a zero entry the law has no density. The sum
is held to one bound in both. A vector off the simplex is
refused; it is never divided by its sum. Unnormalized weights are given
as ``logits`` or normalized by the program.

The sum is compared with one in the run's numbers:

* **exact rationals**: the entries are fractions and their sum must equal
  one exactly;
* **floating point** with unit roundoff ``u`` (``2**-53`` for ``float64``,
  ``2**-24`` for ``float32``): the sum of the ``n`` entries must lie
  within ``bound(n, u)`` of one, with the bound derived below.

Derivation of the floating bound. Write ``gamma_k = k u / (1 - k u)``
[@higham2002accuracy, §3.1]. Take nonnegative weights ``w_1 .. w_n`` with
exact sum ``S`` and normalize them in precision ``u``: ``S^ = fl(sum w_i)``
in any order, then ``p_i = fl(w_i / S^)``. Recursive summation of
nonnegative terms gives ``S^ = sum w_i (1 + t_i)`` with ``|t_i| <=
gamma_(n-1)`` [@higham2002accuracy, §4.2], so ``S^ = S (1 + b)`` with
``|b| <= gamma_(n-1)``, and each quotient is ``p_i = (w_i / S^)(1 + d_i)``
with ``|d_i| <= u``, so ``sum p_i = S (1 + a) / S^`` with ``|a| <= u``.
Hence ``sum p_i = (1 + a) / (1 + b)``, and by Lemma 3.3 of
[@higham2002accuracy] (a quotient of a ``1 + theta_1`` by a ``1 +
theta_(n-1)``) ``|sum p_i - 1| <= gamma_(2n-1)`` for ``n >= 2``, and
``<= gamma_1`` for ``n = 1``. A softmax row is the case ``w_i =
fl(exp(x_i - max x))``: the rounding of each exponential cancels in the
quotient, so the same bound holds. A literal vector of decimals that sum
to one is the case ``w_i = p_i`` with one rounding each, within
``gamma_n``.

The check itself sums the entries in ``float64`` (exactly converted from
the run's dtype), in any order, which adds at most ``gamma_(n-1)`` of
``float64`` times the true sum. The accepted interval is therefore

``|fl64(sum p_i) - 1| <= gamma_(2n-1)(u) + gamma_(n-1)(2**-53) (1 + gamma_(2n-1)(u))``

so no vector normalized in the run's precision is refused, and a vector
whose sum differs from one by more than that is. For ``n = 3`` in
``float64`` the bound is about ``7.8e-16``; for a ``float32`` softmax row
of 280 entries it is about ``3.3e-5``.

References
----------
Higham, N. J. (2002). *Accuracy and Stability of Numerical Algorithms*,
2nd ed. SIAM. https://doi.org/10.1137/1.9780898718027
"""

from __future__ import annotations

import math
from fractions import Fraction

import torch

from quivers._domain_errors import ParameterDomainError
from quivers._positions import demand, depends_on_position
from quivers.core.exact import RationalTensor

SIMPLEX_SETS = {
    "simplex": "nonnegative",
    "simplex_open": "positive",
}
"""What each set of probability vectors asks of an entry, by the set's name."""

SIMPLEX_DESCRIPTIONS = {
    "simplex": "a point of the probability simplex",
    "simplex_open": "a point of the probability simplex with no zero entry",
}
"""What a member of each set is, for a diagnostic."""

_FLOAT64_ROUNDOFF = Fraction(1, 2**53)
"""The unit roundoff of the ``float64`` sum the check computes."""


def _gamma(roundings: int, roundoff: Fraction) -> Fraction:
    """Higham's bound on the relative error of a number of roundings.

    Parameters
    ----------
    roundings : int
        The number of roundings, ``k``.
    roundoff : Fraction
        The unit roundoff, ``u``.

    Returns
    -------
    Fraction
        ``k u / (1 - k u)``, exactly.

    Raises
    ------
    ValueError
        If ``k u`` is not below one, where no bound exists.
    """
    product = roundings * roundoff
    if product >= 1:
        raise ValueError(
            f"{roundings} roundings at unit roundoff {float(roundoff):.3g} "
            "leave no bound on the error"
        )
    return product / (1 - product)


def unit_roundoff(dtype: torch.dtype) -> Fraction:
    """The unit roundoff of a floating dtype.

    Parameters
    ----------
    dtype : torch.dtype
        A floating dtype.

    Returns
    -------
    Fraction
        Half the machine epsilon, exactly: ``2**-53`` for ``float64``,
        ``2**-24`` for ``float32``.

    Raises
    ------
    ValueError
        If the dtype is not floating.
    """
    if not dtype.is_floating_point:
        raise ValueError(f"{dtype} has no unit roundoff: it is not floating")
    return Fraction(torch.finfo(dtype).eps) / 2


def simplex_sum_bound(count: int, roundoff: Fraction) -> Fraction:
    """The largest distance from one the checked sum of a simplex point may have.

    Parameters
    ----------
    count : int
        The number of entries, ``n``.
    roundoff : Fraction
        The unit roundoff ``u`` of the numbers the point was computed in.

    Returns
    -------
    Fraction
        ``gamma_(2n-1)(u) + gamma_(n-1)(2**-53) (1 + gamma_(2n-1)(u))``,
        the module's derived bound for a ``float64`` sum of a vector
        normalized in precision ``u``.

    Raises
    ------
    ValueError
        If ``count`` is not positive, or the precision leaves no bound for
        that many entries.
    """
    if count < 1:
        raise ValueError("a simplex point has at least one entry")
    normalized = _gamma(max(2 * count - 1, 1), roundoff)
    return normalized + _gamma(count - 1, _FLOAT64_ROUNDOFF) * (1 + normalized)


def _off_simplex(
    family: str,
    parameter: str,
    constraint: str,
    total: Fraction | float | None,
    bound: str,
) -> ParameterDomainError:
    """The refusal of a vector off the simplex.

    Parameters
    ----------
    family : str
        The family.
    parameter : str
        The parameter.
    constraint : str
        The set, a name of `SIMPLEX_SETS`.
    total : Fraction or float or None
        The sum of the row furthest from one, or ``None`` for a check made
        once for every position of an evaluation at many, whose rows have
        no single sum to name.
    bound : str
        The tolerance, as text.

    Returns
    -------
    ParameterDomainError
        The error.
    """
    summed = (
        "the sum of its entries"
        if total is None
        else f"its entries sum to {total}, which"
    )
    return ParameterDomainError(
        f"{family} {parameter} must be {SIMPLEX_DESCRIPTIONS[constraint]}: "
        f"{summed} differs from one by more than {bound}; "
        f"pass unnormalized weights as logits, or divide them by their sum"
    )


def open_simplex(value: torch.Tensor) -> torch.Tensor:
    """Check whether each row can be scored in simplex coordinates.

    Parameters
    ----------
    value : torch.Tensor
        Observation vectors along the last axis.

    Returns
    -------
    torch.Tensor
        One Boolean per vector. Log ratios and stick breaking require
        strictly positive coordinates inside the simplex.
    """
    return (
        torch.isfinite(value).all(-1)
        & (value > 0).all(-1)
        & torch.distributions.constraints.simplex.check(value)
    )


def demand_simplex(
    value: torch.Tensor,
    family: str,
    parameter: str,
    precision: torch.dtype | None = None,
    constraint: str = "simplex",
) -> None:
    """Refuse a parameter that is not a point of the simplex on its last axis.

    Every row along the trailing axis must hold finite entries of the sign
    the set asks for, whose sum is one: exactly for exact rationals, within
    `simplex_sum_bound` of the value's dtype for floating numbers.

    Parameters
    ----------
    value : torch.Tensor
        The parameter, its entries on the trailing axis and any batch axes
        before it.
    family : str
        The family, for the diagnostic.
    parameter : str
        The parameter, for the diagnostic.
    precision : torch.dtype or None
        The floating dtype the vector was computed in, when a caller has
        since widened it; ``None`` reads the value's own dtype.
    constraint : str
        The set, a name of `SIMPLEX_SETS`.

    Raises
    ------
    ValueError
        If the value has no entries on a trailing axis, an entry is not a
        finite number of the sign the set asks for, or a row's sum is off the
        simplex.
    """
    if value.ndim < 1 or value.shape[-1] == 0:
        raise ParameterDomainError(
            f"{family} {parameter} needs a nonempty trailing axis"
        )
    sign = SIMPLEX_SETS[constraint]
    interior = sign == "positive"
    if isinstance(value, RationalTensor):
        entries = value.entries
        rows = entries.reshape(-1, entries.shape[-1])
        for row in rows:
            points: list[Fraction] = [Fraction(item) for item in row]
            if any(item < 0 or (interior and item == 0) for item in points):
                raise ParameterDomainError(
                    f"{family} {parameter} must have {sign} entries"
                )
            total = sum(points, Fraction(0))
            if total != 1:
                raise _off_simplex(family, parameter, constraint, total, "zero")
        return
    with torch.no_grad():
        detached = value.detach()
        demand(
            torch.isfinite(detached) & (detached > 0 if interior else detached >= 0),
            lambda: ParameterDomainError(
                f"{family} {parameter} must be {SIMPLEX_DESCRIPTIONS[constraint]}, "
                f"and has an entry that is not a finite {sign} number"
            ),
        )
        bound = simplex_sum_bound(
            int(detached.shape[-1]),
            unit_roundoff(detached.dtype if precision is None else precision),
        )
        # The bound rounded up, so that rounding it never refuses a point.
        tolerance = math.nextafter(float(bound), math.inf)
        totals = detached.to(torch.float64).sum(-1)
        distance = (totals - 1).abs()
        demand(
            distance <= tolerance,
            lambda: _off_simplex(
                family,
                parameter,
                constraint,
                None
                if depends_on_position(totals)
                else float(totals.reshape(-1)[int(distance.reshape(-1).argmax())]),
                f"{float(bound):.3g}",
            ),
        )


__all__: list[str] = []
