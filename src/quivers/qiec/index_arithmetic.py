"""Exact solution of natural-number tensor extents.

Sizes are polynomials in Nat variables. Affine equations are solved by exact
cancellation; a product is solved once all but one of its factors are known.
These helpers never introduce subtraction whose result has no representable
Nat proof.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import cast

from quivers.qiec.kinds import NAT
from quivers.qiec.types import (
    AxisExtent,
    IndexLiteral,
    IndexProduct,
    IndexSum,
    IndexTerm,
    IndexVariable,
    add_indices,
    index_variables,
    map_index_variables,
    render_static,
)


def _coefficients(term: IndexTerm) -> tuple[Counter[IndexVariable], int]:
    """Expose the canonical nonnegative affine coefficients of a Nat term.

    Parameters
    ----------
    term : IndexTerm
        Natural-number dimension expression.

    Returns
    -------
    tuple[Counter[IndexVariable], int]
        Nominal variable multiplicities and the constant part.

    Raises
    ------
    ValueError
        If the static index expression is not affine.
    """
    canonical = add_indices(term)
    if isinstance(canonical, IndexLiteral):
        return Counter(), int(canonical.value)
    if isinstance(canonical, IndexVariable):
        return Counter({canonical: 1}), 0
    if not _linear(canonical):
        raise ValueError(f"{render_static(term)} is not affine")
    assert isinstance(canonical, IndexSum)
    return (
        Counter(cast(tuple[IndexVariable, ...], canonical.terms)),
        canonical.constant,
    )


def _linear(term: IndexTerm) -> bool:
    """Whether a canonical Nat term is affine, a sum of variables and a constant.

    Parameters
    ----------
    term : IndexTerm
        A canonical Nat term.

    Returns
    -------
    bool
        False when it has a product of variables.
    """
    if isinstance(term, IndexProduct):
        return False
    if isinstance(term, IndexSum):
        return all(isinstance(summand, IndexVariable) for summand in term.terms)
    return True


def solve_index_equation(
    left: IndexTerm, right: IndexTerm, unknown: IndexVariable
) -> IndexTerm | None:
    """Solve a Nat equality when cancellation leaves a nonnegative affine term.

    Parameters
    ----------
    left, right : IndexTerm
        Natural-number terms equated by a checked shape relation.
    unknown : IndexVariable
        Nonrigid Nat variable to solve; every other variable remains symbolic.

    Returns
    -------
    IndexTerm or None
        The exact solution, or None when it requires unproved subtraction,
        nonintegral coefficients, or does not determine this variable.

    Raises
    ------
    TypeError
        If an argument is not Nat, or the unknown is a rigid skolem.
    """
    if unknown.sort != NAT or unknown.identity is not None:
        raise TypeError("only a nonrigid Nat variable may be solved")
    if not (_linear(add_indices(left)) and _linear(add_indices(right))):
        # equal products of sizes do not determine one factor by
        # cancellation; the equation is left to unification
        return None
    coefficients, constant = _coefficients(left)
    other, right_constant = _coefficients(right)
    coefficients.subtract(other)
    constant -= right_constant
    divisor = coefficients.pop(unknown, 0)
    if not divisor:
        return None
    numerator = -constant
    if numerator % divisor or numerator // divisor < 0:
        return None
    terms: list[IndexTerm] = [IndexLiteral(value=numerator // divisor, sort=NAT)]
    for variable, coefficient in coefficients.items():
        numerator = -coefficient
        if numerator % divisor or numerator // divisor < 0:
            return None
        terms.extend([variable] * (numerator // divisor))
    return add_indices(*terms)


def infer_index_extents(
    equations: Sequence[tuple[IndexTerm, int]],
    given: Mapping[str, int] | None = None,
) -> dict[str, int]:
    """Infer extents forced by exact affine shape equations.

    Parameters
    ----------
    equations : Sequence[tuple[IndexTerm, int]]
        A checked Nat dimension and the observed integer axis length.
    given : Mapping[str, int] or None
        Previously fixed nonnegative integer extents.

    Returns
    -------
    dict[str, int]
        Supplied and uniquely determined extents. Underdetermined variables
        remain absent; no equal-size or free-variable heuristic is applied.

    Raises
    ------
    TypeError
        If evidence is not an integer, a term is not Nat, or a rigid variable
        is used as a named extent.
    ValueError
        If evidence is negative, equations disagree, or a forced solution is
        negative or nonintegral.
    """
    known = dict(given or {})
    for name, value in known.items():
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"extent {name!r} must be an integer")
        if value < 0:
            raise ValueError(f"extent {name!r} must be nonnegative")
    for term, extent in equations:
        if isinstance(extent, bool) or not isinstance(extent, int):
            raise TypeError("observed shape extents must be integers")
        for variable in index_variables(add_indices(term)):
            if variable.identity is not None:
                raise TypeError("a rigid index cannot be inferred by its display name")
    # A product of sizes is solved once all but one of its factors are
    # known: the known factors are substituted, the equations that are then
    # affine are solved exactly, and the round repeats while it fixes more
    # extents. An equation still nonlinear leaves its variables absent.
    while True:
        affine = [
            (reduced, extent)
            for term, extent in equations
            if _linear(reduced := _substituted(term, known))
        ]
        solved = _infer_affine(affine, known)
        if solved == known:
            return solved
        known = solved


def _substituted(term: IndexTerm, known: Mapping[str, int]) -> IndexTerm:
    """A Nat term with its known extents put in.

    Parameters
    ----------
    term : IndexTerm
        A Nat term.
    known : Mapping[str, int]
        Extents fixed so far.

    Returns
    -------
    IndexTerm
        The canonical term with each known variable replaced by its value.
    """
    return map_index_variables(
        add_indices(term),
        lambda variable: (
            IndexLiteral(value=known[variable.name], sort=NAT)
            if variable.name in known
            else variable
        ),
    )


def _infer_affine(
    equations: Sequence[tuple[IndexTerm, int]], given: Mapping[str, int]
) -> dict[str, int]:
    """Infer extents forced by exact affine shape equations.

    Parameters
    ----------
    equations : Sequence[tuple[IndexTerm, int]]
        Affine Nat dimensions and the observed integer axis lengths.
    given : Mapping[str, int]
        Extents fixed so far, each a nonnegative integer.

    Returns
    -------
    dict[str, int]
        The given and the uniquely determined extents.

    Raises
    ------
    TypeError
        If evidence is not an integer or a rigid variable is used as a
        named extent.
    ValueError
        If evidence is negative, equations disagree, or a forced solution is
        negative or nonintegral.
    """
    known = dict(given)
    forms = []
    names: set[str] = set()
    for term, extent in equations:
        if isinstance(extent, bool) or not isinstance(extent, int):
            raise TypeError("observed shape extents must be integers")
        if extent < 0:
            raise ValueError("observed shape extents must be nonnegative")
        coefficients, constant = _coefficients(term)
        row = Counter()
        for variable, coefficient in coefficients.items():
            if variable.identity is not None:
                raise TypeError("a rigid index cannot be inferred by its display name")
            if variable.name in known:
                constant += coefficient * known[variable.name]
            else:
                row[variable.name] += coefficient
                names.add(variable.name)
        residual = extent - constant
        if residual < 0:
            raise ValueError(
                f"natural-number shape equation for {render_static(term)} has no nonnegative solution"
            )
        forms.append((row, residual))
        if residual == 0:
            # A sum of nonnegative terms can vanish only term by term.
            forms.extend((Counter({name: 1}), 0) for name in row)
    # Preserve the common one-variable path as linear-time integer checks.
    # Coupled rows then enter the same exact solver with these values fixed.
    for form, residual in forms:
        if len(form) != 1:
            continue
        name, coefficient = next(iter(form.items()))
        if residual % coefficient:
            raise ValueError(f"extent {name!r} has no nonnegative integer solution")
        value = residual // coefficient
        if name in known and known[name] != value:
            raise ValueError(f"inconsistent natural-number shape equations for {name}")
        known[name] = value
    columns = sorted(names - known.keys())
    forms = [
        (
            form,
            residual
            - sum(
                coefficient * known[name]
                for name, coefficient in form.items()
                if name in known
            ),
        )
        for form, residual in forms
    ]
    if not columns:
        if any(value for _, value in forms):
            raise ValueError(
                "inconsistent natural-number shape equations for closed dimensions"
            )
        return known
    rows = [
        [*(Fraction(form[name]) for name in columns), Fraction(value)]
        for form, value in forms
    ]
    pivots = []
    next_row = 0
    for column in range(len(columns)):
        pivot = next((i for i in range(next_row, len(rows)) if rows[i][column]), None)
        if pivot is None:
            continue
        rows[next_row], rows[pivot] = rows[pivot], rows[next_row]
        scale = rows[next_row][column]
        rows[next_row] = [value / scale for value in rows[next_row]]
        for i in range(len(rows)):
            if i != next_row and rows[i][column]:
                scale = rows[i][column]
                rows[i] = [
                    value - scale * basis
                    for value, basis in zip(rows[i], rows[next_row], strict=True)
                ]
        pivots.append((next_row, column))
        next_row += 1
    if any(not any(row[:-1]) and row[-1] for row in rows):
        raise ValueError(
            f"inconsistent natural-number shape equations for {', '.join(columns) or 'closed dimensions'}"
        )
    for row_index, column in pivots:
        row = rows[row_index]
        if any(value for j, value in enumerate(row[:-1]) if j != column):
            continue
        value = row[-1]
        if value.denominator != 1 or value < 0:
            raise ValueError(
                f"extent {columns[column]!r} has no nonnegative integer solution"
            )
        known[columns[column]] = int(value)
    return known


def solve_extent(
    left: IndexTerm, right: IndexTerm, unknown: IndexVariable
) -> IndexTerm | None:
    """Solve one extent equation for one open variable.

    An equation between Nat polynomials is solved by
    [`solve_index_equation`][quivers.qiec.index_arithmetic.solve_index_equation].
    A variable equated with an axis over a finite type is that axis, with the
    type it is over, since the arithmetic keeps an axis's size alone.
    An extent outside Nat arithmetic, such as the hidden cardinality of an
    abstract alphabet, admits no arithmetic: the equation determines the
    variable only when the variable is the whole other side.

    Parameters
    ----------
    left : IndexTerm
        One side.
    right : IndexTerm
        The other side.
    unknown : IndexVariable
        A nonrigid Nat variable to solve for.

    Returns
    -------
    IndexTerm or None
        The variable's value, or ``None`` when the equation does not
        determine it: the arithmetic leaves it open, or a side is outside
        Nat arithmetic and the other side is not the variable alone.

    Raises
    ------
    TypeError
        If the unknown is not a nonrigid Nat variable.
    """
    if unknown.sort != NAT or unknown.identity is not None:
        raise TypeError("only a nonrigid Nat variable may be solved")
    for side, other in ((left, right), (right, left)):
        if side == unknown and isinstance(other, AxisExtent):
            return other
    if _is_polynomial(left) and _is_polynomial(right):
        return solve_index_equation(left, right, unknown)
    if left == unknown:
        return right
    if right == unknown:
        return left
    return None


def _is_polynomial(term: IndexTerm) -> bool:
    """Whether Nat arithmetic can rewrite an extent.

    Parameters
    ----------
    term : IndexTerm
        The extent.

    Returns
    -------
    bool
        True for a Nat literal, variable, product, or sum.
    """
    if isinstance(term, (IndexProduct, IndexSum)):
        return True
    return isinstance(term, (IndexLiteral, IndexVariable)) and term.sort == NAT


__all__ = ["infer_index_extents", "solve_extent", "solve_index_equation"]
