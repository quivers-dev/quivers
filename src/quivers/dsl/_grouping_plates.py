"""When an observation's rows are the units of its marginalization's grouping object.

A grouped ``marginalize`` block sums its latent out once per unit of its
grouping object, and every observation inside it sends each of its rows to a
unit. An observation names that map with ``via``. An observation that names
none is indexed by the grouping object itself, so the map is the identity:
row ``r`` is unit ``r``, read row-major over the object's factors.

The identity exists exactly when the observation's plate *is* the grouping
object. Objects are compared by their nominal factors: an object declared as
a product of named objects (``object Cell : Item * Subj``) is the list of
those objects, a product written in place (``Item * Subj``) is the
concatenation of its factors' lists, and any other named object is itself.
Two objects of the same extent are not the same object, and neither are the
two orders of a product, whose rows the identity would send to the wrong
units. Both lowerings of a program call this one rule.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from quivers.dsl.ast_nodes import (
    ContinuousConstructor,
    DiscreteConstructor,
    ObjectExpr,
    ObjectProduct,
    TypeName,
)

#: The nominal factors of a declared object, by its name: the objects a
#: product of named objects is declared over, in order, and the object's own
#: name for any other object.
FactorsOf = Callable[[str], tuple[str, ...]]


def nominal_factors(expr: ObjectExpr, factors_of: FactorsOf) -> tuple[str, ...] | None:
    """The named objects an object expression is the product of, in order.

    Parameters
    ----------
    expr : ObjectExpr
        The expression: a declared object's name, or a product of them.
    factors_of : FactorsOf
        The nominal factors of each declared object.

    Returns
    -------
    tuple[str, ...] or None
        The factors, flattened left to right; ``None`` for an expression
        that names no object, such as a literal extent or ``FinSet 3``.
    """
    if isinstance(expr, TypeName):
        if expr.name.isdigit():
            return None
        return factors_of(expr.name)
    if isinstance(expr, ObjectProduct):
        factors: list[str] = []
        for component in expr.components:
            inner = nominal_factors(component, factors_of)
            if inner is None:
                return None
            factors.extend(inner)
        return tuple(factors)
    return None


def grouping_factors(objects: Sequence[str], factors_of: FactorsOf) -> tuple[str, ...]:
    """The nominal factors of a grouping object, the product of the objects it lists.

    Parameters
    ----------
    objects : Sequence[str]
        The objects of the block's ``over`` option, in order.
    factors_of : FactorsOf
        The nominal factors of each declared object.

    Returns
    -------
    tuple[str, ...]
        The factors, flattened left to right.
    """
    return tuple(factor for name in objects for factor in factors_of(name))


def reads_by_identity(
    plate: ObjectExpr, grouping: tuple[str, ...], factors_of: FactorsOf
) -> bool:
    """Whether an observation's plate is its block's grouping object.

    Parameters
    ----------
    plate : ObjectExpr
        The observation's plate annotation.
    grouping : tuple[str, ...]
        The grouping object's nominal factors.
    factors_of : FactorsOf
        The nominal factors of each declared object.

    Returns
    -------
    bool
        ``True`` when the two are the same product of the same objects in
        the same order, so the identity maps the rows to the units.
    """
    return nominal_factors(plate, factors_of) == grouping


def object_text(expr: ObjectExpr) -> str:
    """An object expression as it is written.

    Parameters
    ----------
    expr : ObjectExpr
        The expression.

    Returns
    -------
    str
        A name, the factors of a product joined by ``*``, or a
        constructor with its arguments.
    """
    if isinstance(expr, TypeName):
        return expr.name
    if isinstance(expr, ObjectProduct):
        return " * ".join(object_text(component) for component in expr.components)
    if isinstance(expr, DiscreteConstructor | ContinuousConstructor):
        return " ".join((expr.constructor, *expr.args))
    return expr.kind


def identity_refusal(response: str, plate: str, grouping: str) -> str:
    """The refusal of an observation with no index map whose plate is another object.

    Parameters
    ----------
    response : str
        The observed name.
    plate : str
        The plate as written.
    grouping : str
        The grouping object as written.

    Returns
    -------
    str
        The message.
    """
    return (
        f"observation {response!r} inside the marginalization grouped over "
        f"{grouping!r} is plated over {plate!r}, which is not the grouping "
        "object, and names no index map from its rows to the grouping object; "
        "an observation plated over the grouping object reads its rows by the "
        "identity, and any other plate needs its own via option, as in "
        "`observe r : N <- Normal(loc=mu[c], scale=1.0) [via=idx]`"
    )
