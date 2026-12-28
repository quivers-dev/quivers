"""A parameter is read along the axes of the objects it is declared over.

At v0.98.0 the axes of a draw's parameter were matched to the draw's by
their sizes, so that with two objects of one size a parameter could be read
along the wrong one, and tensors over two different objects of one size could
be combined entry by entry. The parameters of a law nested in another were
matched by their number of axes. The compiler now matches an axis by its object.
Every form keeps its spelling. A draw that was read along the wrong axis now
has the density its declarations state, which is the correction and has no
spelling that would keep the released value.

The compiler refuses three released forms, and so does the hop, at the step
the compiler refuses:

- a parameter over an object the draw does not name;
- a parameter over an axis no object names, where two of the draw's axes have
  its size;
- an elementwise operation on tensors over two different objects.

Which axis the author meant is not in the source, so no rewrite is made.
``reindex_axis[Fin A](x)`` reads ``x`` over the axis of ``A``.
"""

from __future__ import annotations

from quivers.cli.migrations._features import Cut, Feature, IdentityProbe
from quivers.cli.migrations.v0_97_0_to_v0_98_0._refusals import (
    NewRefusal,
    no_sites,
    refused_at,
)

__all__: list[str] = []

_REMEDY = (
    "declare the input over the object it ranges over, name that object in the "
    "draw's `over` clause, or read it over another with `reindex_axis`"
)

_OBJECTS = NewRefusal(
    kinds=(
        "let_step",
        "marginalize_step",
        "observe_step",
        "sample_step",
        "score_step",
    ),
    codes=("qiec-axis",),
    change=(
        "a parameter is now read along the axes of the objects it is declared "
        "over, and at v0.98.0 it was matched by size"
    ),
    remedy=_REMEDY,
)

_HEADER = b"""object N : FinSet 2
object C : FinSet 2
object T : FinSet 1
object R : Real 1

"""

FEATURE = Feature(
    name="axis_objects",
    unit_collectors=(refused_at(_OBJECTS),),
    site_bound=no_sites,
    probes=(
        IdentityProbe(
            name="own-axes",
            source=_HEADER
            + b"""program p(u : Real[Fin N], y : Real[Fin N, Fin C]) : T -> R
    let m = u * 2.0
    observe y : N <- Normal(loc=m, scale=1.0) [over=C]
    let r = sum(y)
    return r

export p
""",
        ),
    ),
    cuts=(
        Cut(
            name="joined-objects",
            source=_HEADER
            + b"""program p(u : Real[Fin N], v : Real[Fin C]) : T -> R
    let m = u + v
    let x : N <- sample Normal(loc=m, scale=1.0)
    let r = sum(x)
    return r

export p
""",
            line=7,
            column=5,
            replacement=_REMEDY,
        ),
        Cut(
            name="unnamed-object",
            source=_HEADER
            + b"""program p(v : Real[Fin C]) : T -> R
    let x : N <- sample Normal(loc=v, scale=1.0)
    let r = sum(x)
    return r

export p
""",
            line=7,
            column=5,
            replacement=_REMEDY,
        ),
        Cut(
            name="two-axes-of-one-size",
            source=_HEADER
            + b"""program p(v : Real[Fin 2]) : T -> R
    let x : N <- sample Normal(loc=v, scale=1.0) [over=C]
    let r = sum(x)
    return r

export p
""",
            line=7,
            column=5,
            replacement=_REMEDY,
        ),
    ),
)
