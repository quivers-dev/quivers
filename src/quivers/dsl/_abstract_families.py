"""Which declared families stand for an abstract item of a module.

The module system declares an abstract ``family X : Type`` of a functor
parameter or a sealed module, in the program that checks generic code, as a
family whose one constructor is a generated name no source can spell
(`ABSTRACT_CONSTRUCTOR` after the family's name). The constructor stands for
the constructors no client can know, so the family's constructor list is not
exhaustive: the family is open, and an axis it names is an abstract axis.
This module is the one place that reads the marker.
"""

from __future__ import annotations

from collections.abc import Container

from quivers.dsl.modules.elaborate import ABSTRACT_CONSTRUCTOR


def declares_abstract_family(family: str, constructors: Container[str]) -> bool:
    """Whether a family is the declaration of an abstract module item.

    Parameters
    ----------
    family : str
        The family's declared name.
    constructors : Container[str]
        The names of the constructors declared for it, or of every
        constructor in scope.

    Returns
    -------
    bool
        True when the family's generated abstract constructor is among
        them.
    """
    return family + ABSTRACT_CONSTRUCTOR in constructors


__all__ = ["declares_abstract_family"]
