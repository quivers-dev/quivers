"""A selection's indices are written in the order of the tensor's axes.

An index selects the first unselected axis of its type, and passes an
earlier unselected axis only when that axis is apart from the one it
selects. Over a functor parameter's abstract families, ``S.Rows`` and
``S.Cols`` may be one type once the functor is applied, so in
``m : Real[S.Rows, S.Cols]`` the selection ``m[c, r]``, with ``c : S.Cols``
and ``r : S.Rows``, is refused: ``c`` would pass the ``S.Rows`` axis.

v0.97.0 accepted such a selection and read it at each instance by the
types the instance gave the families: where the instance realized them
apart, each index read the axis of its type; where it realized them alike,
as ``Fin 2`` for both, the indices read the axes positionally. What a
released selection computed thus depended on the instance, and no one
selection in the generic body keeps every instance's reading, so the hop
refuses the file at the selection the compiler refuses, and the author
writes the indices in the order of the axes they must select.
"""

from __future__ import annotations

from quivers.cli.migrations._features import Feature, IdentityProbe
from quivers.cli.migrations.v0_97_0_to_v0_98_0._refusals import (
    NewRefusal,
    no_sites,
    refused_at,
)

__all__: list[str] = []

_REFUSAL = NewRefusal(
    kinds=("let_index",),
    requires=("indices",),
    codes=("qiec-axis",),
    change=(
        "a selection's indices now select the tensor's axes in written order, "
        "and v0.97.0 read this selection by the types each instance gave its "
        "axes, which differ by instance where two families are realized alike"
    ),
    remedy="write the indices in the order of the axes they must select",
)

FEATURE = Feature(
    name="selection_order",
    unit_collectors=(refused_at(_REFUSAL),),
    site_bound=no_sites,
    probes=(
        IdentityProbe(
            name="selection-in-axis-order",
            source=b"""signature Shape
    family Rows : Type
    family Cols : Type

module Sums(S : Shape)
    export define col_sums(m : Real[S.Rows, S.Cols]) : Real[S.Cols] !{} =
        return for c : S.Cols. sum over r : S.Rows. m[r, c]
""",
        ),
    ),
)
