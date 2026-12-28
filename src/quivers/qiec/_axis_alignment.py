"""Arguments of a draw laid out over the draw's axes.

A parameter of a draw over several axes varies along some of them. An argument
with every axis of the draw, in the draw's order, gives each entry its own
value, and one with none gives every entry the same. Any other argument is
written with the axes it reads explicit, so that no reader has to find them:
with ``u`` over the first axis of a draw over ``(N, C)``, the argument is

```text
for i : N, j : C. u[i]
```

whose binders are named by the draw's axes. The term is an ordinary value, so
every evaluator and every transpile target reads it as written. One that holds
its arguments as arrays reads the pairing off it
([`axis_alignment`][quivers.qiec._axis_alignment.axis_alignment]) and
permutes and expands the array instead of forming the entries.
"""

from __future__ import annotations

from collections.abc import Sequence

import didactic.api as dx

from quivers._values import OPAQUE_BY_VALUE
from quivers.qiec._models import QiecModel
from quivers.qiec.canonical import tensor_shape, tensor_type
from quivers.qiec.terms import (
    Comprehension,
    Gather,
    LetBinding,
    LetValue,
    Local,
    Value,
    Var,
)
from quivers.qiec.types import INT, IndexTerm, TypeExpr

_BINDER = "__site_axis_"
"""What names the binder over a draw's axis, before the axis's position."""

_SHARED = "__site_argument"
"""The local an argument that is not a local is read through."""


class AxisAlignment(QiecModel):
    """An argument and the axes of its draw that its leading axes are.

    Parameters
    ----------
    source
        The argument as its own axes hold it.
    positions
        For each leading axis of the source, the position of the draw's axis
        it is, the draw's outermost being ``0``. Any further axes of the
        source are the parameter's own.
    sizes
        The extent of each of the draw's axes.
    """

    source: Value = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    positions: tuple[int, ...] = ()
    sizes: tuple[IndexTerm, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )

    @property
    def layout(self) -> tuple[int | None, ...]:
        """The leading axis of the source that is each axis of the draw.

        Returns
        -------
        tuple[int | None, ...]
            One entry per axis of the draw, ``None`` for one the source does
            not vary along.
        """
        held = {place: axis for axis, place in enumerate(self.positions)}
        return tuple(held.get(place) for place in range(len(self.sizes)))


def lay_out(
    value: Value,
    type_: TypeExpr,
    positions: Sequence[int],
    sizes: Sequence[IndexTerm],
) -> Value:
    """Lay an argument out over the axes of its draw.

    Parameters
    ----------
    value : Value
        The argument.
    type_ : TypeExpr
        Its type, a tensor.
    positions : Sequence[int]
        For each of its leading axes, the position of the draw's axis it is.
    sizes : Sequence[IndexTerm]
        The extents of the draw's axes, outermost first.

    Returns
    -------
    Value
        The argument itself when its leading axes are all the draw's, in
        order, else its value at every entry of the draw.
    """
    last = len(sizes)
    if tuple(positions) == tuple(range(last)):
        return value
    shape = tensor_shape(type_)
    assert shape is not None
    element, held = shape
    if isinstance(value, Var):
        source, shared = value, None
    else:
        shared = Local(name=_SHARED, type=type_)
        source = Var(local=shared)
    binders = tuple(Local(name=f"{_BINDER}{axis}", type=INT) for axis in range(last))
    body: Value = source
    for taken, axis in enumerate(positions, start=1):
        rest = tuple(held[taken:])
        body = Gather(
            value=body,
            index=Var(local=binders[axis]),
            result_type=tensor_type(element, rest) if rest else element,
        )
    own = tuple(held[len(positions) :])
    for axis in reversed(range(last)):
        body = Comprehension(
            binder=binders[axis],
            extent=sizes[axis],
            body=body,
            result_type=tensor_type(element, (*sizes[axis:], *own)),
        )
    if shared is None:
        return body
    return LetValue(
        bindings=(LetBinding(binder=shared, value=value),),
        body=body,
        result_type=tensor_type(element, (*sizes, *own)),
    )


def axis_alignment(value: Value) -> AxisAlignment | None:
    """Read the pairing off an argument laid out over its draw's axes.

    Parameters
    ----------
    value : Value
        A draw's argument.

    Returns
    -------
    AxisAlignment | None
        The argument and the axes it varies along, or ``None`` for one
        [`lay_out`][quivers.qiec._axis_alignment.lay_out] did not lay
        out, which has every axis of its draw in order, or none.
    """
    shared: LetBinding | None = None
    if isinstance(value, LetValue):
        shared, *others = value.bindings
        if others or shared.binder.name != _SHARED:
            return None
        value = value.body
    if not isinstance(value, Comprehension) or not value.binder.name.startswith(
        _BINDER
    ):
        return None
    sizes: list[IndexTerm] = []
    while isinstance(value, Comprehension) and value.binder.name.startswith(_BINDER):
        sizes.append(value.extent)
        value = value.body
    positions: list[int] = []
    while (
        isinstance(value, Gather)
        and isinstance(value.index, Var)
        and value.index.local.name.startswith(_BINDER)
    ):
        positions.append(int(value.index.local.name.removeprefix(_BINDER)))
        value = value.value
    source = value if shared is None else shared.value
    return AxisAlignment(
        source=source, positions=tuple(reversed(positions)), sizes=tuple(sizes)
    )
