"""A binder named ``true``, ``false`` or ``unit`` is refused where it is bound.

At v0.97.0 a program's ``return`` and the arguments of its draws took a
name there: ``program p(true : Real) : A -> B`` with ``return true``
returned its argument. They take any value expression now, in which the
word is the literal, so the program would return another value.
"""

from __future__ import annotations

from quivers.cli.migrations._features import Feature
from quivers.cli.migrations._literal_binders import (
    LITERAL_BINDERS,
    refuse_literal_binders,
)

__all__: list[str] = []

FEATURE = Feature(
    name="literal_binders",
    file_collectors=(refuse_literal_binders,),
    cuts=LITERAL_BINDERS,
)
