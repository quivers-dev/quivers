"""A binder named ``true``, ``false`` or ``unit`` is refused where it is bound.

v0.98.0 accepted the name and read the literal wherever it was written.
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
