"""The factors of a program's input, one per named parameter.

A program over a product reads one tensor with its factors side by side on the
last axis.
"""

from __future__ import annotations

from quivers.continuous.spaces import ContinuousSpace, ProductSpace
from quivers.core.objects import ProductSet, SetObject


def component_widths(space: SetObject | ContinuousSpace) -> list[int]:
    """The number of coordinates of each factor of a space.

    Parameters
    ----------
    space : SetObject or ContinuousSpace
        The space, a product or a single factor.

    Returns
    -------
    list[int]
        A continuous factor's dimension, and one for a finite factor, whose
        coordinate is a position.
    """
    return [
        int(factor.dim) if isinstance(factor, ContinuousSpace) else 1
        for factor in components_of(space)
    ]


def component_continuity(space: SetObject | ContinuousSpace) -> list[bool]:
    """Whether each factor of a space is continuous.

    Parameters
    ----------
    space : SetObject or ContinuousSpace
        The space, a product or a single factor.

    Returns
    -------
    list[bool]
        ``True`` for a continuous factor and ``False`` for a finite one.
    """
    return [isinstance(factor, ContinuousSpace) for factor in components_of(space)]


def components_of(
    space: SetObject | ContinuousSpace,
) -> tuple[SetObject | ContinuousSpace, ...]:
    """The factors of a space.

    Parameters
    ----------
    space : SetObject or ContinuousSpace
        The space.

    Returns
    -------
    tuple[SetObject or ContinuousSpace, ...]
        A product's components, else the space alone.
    """
    if isinstance(space, ProductSet | ProductSpace):
        return tuple(space.components)
    return (space,)


__all__ = ["component_continuity", "component_widths", "components_of"]
