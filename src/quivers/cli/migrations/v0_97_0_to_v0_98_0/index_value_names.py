"""A constraint that names an index value and a variable is refused there.

v0.97.0 read the name as the index value, and the constraint selected the
assignments at which it holds. The target would read the variable.
"""

from __future__ import annotations

from quivers.cli.migrations._features import Feature
from quivers.cli.migrations._index_value_names import (
    INDEX_VALUE_NAMES,
    index_value_refusal,
)
from quivers.cli.migrations.v0_97_0_to_v0_98_0._refusals import no_sites

__all__: list[str] = []

FEATURE = Feature(
    name="index_value_names",
    handles=("qiec-deduction",),
    unit_collectors=(index_value_refusal("v0.97.0 read the value"),),
    site_bound=no_sites,
    cuts=INDEX_VALUE_NAMES,
)
